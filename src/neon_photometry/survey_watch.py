"""Local, non-destructive directory monitoring for closed survey visits.

No camera files are moved or changed. A durable ledger records only files the
science runner explicitly reports as processed, and never a failed attempt.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
import warnings
from typing import Any, Callable

import numpy as np
from astropy.io import fits

from .fitsio import FITS_SUFFIXES, infer_frame_type, observation_jd


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def _load_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def watch_config(value: dict) -> dict:
    """Validate monitor controls without requiring a reference for preview scans."""
    result = dict(value)
    if not str(value.get('input_dir', '')).strip() or not str(value.get('output_dir', '')).strip():
        raise ValueError('Choose the survey input and output directories.')
    source = Path(value['input_dir']).expanduser().resolve()
    output = Path(value['output_dir']).expanduser().resolve()
    if not source.is_dir():
        raise ValueError(f'Survey input directory does not exist: {source}')
    if source == output or source.is_relative_to(output):
        raise ValueError('Survey output must not contain the input directory. Use a separate folder or an output subfolder.')
    result.update(input_dir=str(source), output_dir=str(output))
    for key, default, minimum, maximum in (
        ('settle_seconds', 30, 1, 3600), ('visit_quiet_seconds', 180, 1, 86400),
        ('poll_seconds', 15, 1, 3600), ('group_gap_minutes', 20, .1, 1440),
        ('expected_frames', 3, 3, 1000), ('retry_seconds', 60, 1, 86400),
    ):
        number = float(value.get(key, default))
        if not math.isfinite(number) or not minimum <= number <= maximum:
            raise ValueError(f'{key} must be between {minimum:g} and {maximum:g}.')
        if key == 'expected_frames' and not number.is_integer():
            raise ValueError('Expected frames must be a whole number.')
        result[key] = int(number) if key == 'expected_frames' else number
    result['visit_quiet_seconds'] = max(result['visit_quiet_seconds'], result['settle_seconds'])
    for key in ('reference_paths', 'lights', 'darks', 'flats', 'dark_flats'):
        result[key] = [str(Path(p).expanduser().resolve()) for p in value.get(key, []) if str(p).strip()]
    return result


def _signature(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def _config_fingerprint(config: dict) -> str:
    ignored = {'lights', 'poll_seconds', 'settle_seconds', 'visit_quiet_seconds', 'retry_seconds'}
    payload = {key: value for key, value in config.items() if key not in ignored}
    inputs = [p for key in ('reference_paths', 'darks', 'flats', 'dark_flats') for p in config.get(key, [])]
    if config.get('photometric_catalog'):
        inputs.append(config['photometric_catalog'])
    payload['input_signatures'] = {}
    for name in inputs:
        try:
            payload['input_signatures'][name] = _signature(Path(name))
        except OSError:
            payload['input_signatures'][name] = None
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


class SurveyWatcher:
    def __init__(self, submit: Callable, runner: Callable, *, config_path: Path | None = None,
                 clock: Callable[[], float] = time.time):
        self.submit = submit
        self.runner = runner
        self.clock = clock
        self.config_path = config_path or Path(os.getenv('LOCALAPPDATA', str(Path.home()))) / 'NEON Astro' / 'survey_watch_config.json'
        self.config = _load_json(self.config_path)
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.observed: dict[str, dict] = {}
        self.ledger: dict = {}
        self.running_job = False
        self.enabled = False
        self.mode = 'watch'
        self.message = 'Watcher stopped. Saved settings do not start processing automatically.'
        self.pending: list[dict] = []
        self.last_result: dict | None = None
        self.last_scan: float | None = None
        self.last_cloud_pull = float('-inf')
        self.cloud_status: dict = {}

    def configure(self, value: dict) -> dict:
        config = watch_config(value)
        with self.lock:
            if self.enabled or self.running_job:
                raise ValueError('Stop the survey watcher and wait for its current job before changing settings.')
            if self.config.get('input_dir') != config['input_dir']:
                self.observed.clear()
            self.config = config
            self.ledger = _load_json(self._ledger_path())
            self.pending = []
            self.last_result = None
            _atomic_json(self.config_path, config)
        return config

    def _ledger_path(self) -> Path:
        return Path(self.config['output_dir']) / 'survey_watch_state.json'

    def _save_ledger(self) -> None:
        self.ledger['version'] = 1
        _atomic_json(self._ledger_path(), self.ledger)

    def snapshot(self) -> dict:
        with self.lock:
            result = self.last_result
            if result is None and self.config.get('output_dir'):
                manifest = _load_json(Path(self.config['output_dir']) / 'survey_manifest.json')
                if manifest:
                    result = dict(manifest, kind='survey', output_dir=self.config['output_dir'])
            return dict(enabled=self.enabled, running_job=self.running_job, mode=self.mode,
                        config=dict(self.config), message=self.message, pending=list(self.pending),
                        last_scan=self.last_scan, result=result, cloud=self.cloud_status)

    def _paths(self):
        root = Path(self.config['input_dir'])
        excluded = Path(self.config['output_dir'])
        references = set(self.config.get('reference_paths', []))
        explicit = set(self.config.get('lights', []))
        for directory, subdirs, names in os.walk(root):
            folder = Path(directory).resolve()
            if folder.is_relative_to(excluded) or any(name in names for name in (
                    'calibration_manifest.json', 'calibration_inputs.json', 'survey_manifest.json')):
                subdirs[:] = []
                continue
            for name in sorted(names):
                path = (folder / name).resolve()
                if path.suffix.lower() in FITS_SUFFIXES and str(path) not in references:
                    if not explicit or str(path) in explicit or infer_frame_type(path, fits.Header()) in ('dark', 'flat', 'dark_flat'):
                        yield path

    def _read_metadata(self, path: Path) -> dict:
        # Materialize every 2-D image to detect truncated data, not just a valid
        # header. A camera file that changes during the read is retried later.
        with warnings.catch_warnings():
            warnings.simplefilter('error', Warning)
            with fits.open(path, memmap=False, ignore_missing_end=False) as hdul:
                images = [hdu for hdu in hdul if int(hdu.header.get('NAXIS', 0)) == 2]
                if not images:
                    raise ValueError('No 2-D image')
                for hdu in images:
                    data = np.asarray(hdu.data)
                    if data.size != int(hdu.header['NAXIS1']) * int(hdu.header['NAXIS2']):
                        raise ValueError('Incomplete image data')
                header = hdul[0].header.copy()
                header.extend(images[0].header, update=True)
                return dict(path=str(path), frame_type=infer_frame_type(path, header),
                            filter_name=str(header.get('FILTER', 'Unspecified')).strip() or 'Unspecified',
                            jd=observation_jd(header), exposure=header.get('EXPTIME', header.get('EXPOSURE')))

    def scan(self) -> list[list[dict]]:
        now = self.clock()
        records = []
        pending = []
        unstable_lights = False
        calibrations = {'dark': [], 'flat': [], 'dark_flat': []}
        for path in self._paths():
            name = str(path)
            try:
                signature = _signature(path)
                entry = self.observed.get(name)
                if entry is None or entry['signature'] != signature:
                    entry = dict(signature=signature, changed=now, metadata=None)
                    self.observed[name] = entry
                if now - entry['changed'] < self.config['settle_seconds']:
                    if infer_frame_type(path, fits.Header()) not in calibrations or self.config.get('auto_calibration', True):
                        unstable_lights = True
                        pending.append(dict(path=name, reason='File settling'))
                    continue
                if entry['metadata'] is None:
                    metadata = self._read_metadata(path)
                    if signature != _signature(path):
                        entry['changed'] = now
                        raise ValueError('File changed during read')
                    entry['metadata'] = metadata
                metadata = entry['metadata']
                if metadata['frame_type'] in calibrations:
                    calibrations[metadata['frame_type']].append(name)
                    continue
                if metadata['frame_type'] != 'light':
                    continue
                if metadata['jd'] is None or not math.isfinite(metadata['jd']):
                    pending.append(dict(path=name, reason='Missing valid UTC exposure timing'))
                    continue
                records.append(dict(metadata, changed=entry['changed'], signature=signature))
            except (OSError, ValueError, TypeError, Warning) as exc:
                pending.append(dict(path=name, reason=f'Waiting for readable FITS: {exc}'))
                # A permanently broken file must not stall unrelated visits.
                # Newly arriving unknown files delay closure only for the quiet
                # interval while they may still be the final exposure in a visit.
                if now - self.observed.get(name, {}).get('changed', now) < self.config['visit_quiet_seconds']:
                    unstable_lights = True
        if self.config.get('auto_calibration', True):
            for frame_type, key in [('dark', 'darks'), ('flat', 'flats'), ('dark_flat', 'dark_flats')]:
                self.config[key] = sorted(calibrations[frame_type])
        groups: list[list[dict]] = []
        for record in sorted(records, key=lambda r: (r['filter_name'].casefold(), r['jd'])):
            if (not groups or groups[-1][-1]['filter_name'].casefold() != record['filter_name'].casefold()
                    or (record['jd'] - groups[-1][-1]['jd']) * 1440 > self.config['group_gap_minutes']):
                groups.append([])
            groups[-1].append(record)
        ready = []
        fingerprint = _config_fingerprint(self.config)
        done = self.ledger.get('processed', {})
        failures = self.ledger.get('failures', {})
        for group in groups:
            fresh = [r for r in group if done.get(r['path']) != dict(signature=r['signature'], config=fingerprint)]
            if not fresh:
                continue
            reason = None
            if len(group) < self.config['expected_frames']:
                reason = f"Incomplete visit: {len(group)}/{self.config['expected_frames']} exposures"
            elif unstable_lights or now - max(r['changed'] for r in group) < self.config['visit_quiet_seconds']:
                reason = 'Waiting for visit to close; late arrivals can still join'
            elif any(failures.get(r['path'], {}).get('retry_after', 0) > now for r in fresh):
                reason = 'Retry backoff after processing failure'
            if reason:
                pending.append(dict(paths=[r['path'] for r in group], filter_name=group[0]['filter_name'], reason=reason))
            else:
                ready.append(group)
        self.pending = pending
        self.last_scan = now
        return ready

    def tick(self) -> bool:
        with self.lock:
            if self.running_job:
                return False
            groups = self.scan()
            if not groups:
                self.message = 'Waiting for closed visits.' if self.pending else 'Up to date; waiting for new exposures.'
                return False
            records = [r for group in groups for r in group]
            config = dict(self.config, lights=[r['path'] for r in records])
            fingerprint = _config_fingerprint(config)
            self.running_job = True

        def runner(value, log, progress):
            try:
                result = self.runner(value, log, progress)
                processed = {str(Path(p).resolve()) for p in result.get('processed_paths', [])}
                self._finish(records, fingerprint, result, processed, None)
                return result
            except Exception as exc:
                self._finish(records, fingerprint, None, set(), str(exc))
                raise

        try:
            accepted = self.submit(config, runner, 'Survey difference imaging')
        except Exception:
            with self.lock:
                self.running_job = False
            raise
        with self.lock:
            if accepted:
                if self.running_job:
                    self.message = f'Processing {len(records)} exposures in {len(groups)} closed visit(s).'
            else:
                self.running_job = False
                self.message = 'Waiting for the active foreground job; survey frames remain queued.'
        return accepted

    def _finish(self, records, fingerprint, result, processed, error):
        with self.lock:
            done = self.ledger.setdefault('processed', {})
            failures = self.ledger.setdefault('failures', {})
            for record in records:
                path = record['path']
                if path in processed:
                    done[path] = dict(signature=record['signature'], config=fingerprint)
                    failures.pop(path, None)
                else:
                    attempts = failures.get(path, {}).get('attempts', 0) + 1
                    failures[path] = dict(attempts=attempts, retry_after=self.clock() + min(3600, self.config['retry_seconds'] * 2 ** min(attempts - 1, 6)),
                                          error=error or 'Runner did not report this frame as processed')
            self._save_ledger()
            self.running_job = False
            self.last_result = result
            self.message = ('Processing failed; files retained for retry: ' + error if error else
                            f'Processed {len(processed)}/{len(records)} exposures. No reports submitted.')

    def start(self, *, once: bool = False) -> dict:
        from .survey import validate_survey_config
        with self.lock:
            if self.enabled:
                return self.snapshot()
            if self.running_job:
                raise ValueError('A survey job is still running.')
            if self.thread is not None and self.thread.is_alive():
                raise ValueError('The previous watcher is stopping; try again in a moment.')
            self.config = watch_config(self.config)
            validate_survey_config(self.config)
            self.ledger = _load_json(self._ledger_path())
            self.stop_event.clear()
            self.enabled = True
            self.mode = 'once' if once else 'watch'
            self.message = 'Checking stable FITS files and waiting for visits to close.'

        def loop():
            submitted = False
            started = self.clock()
            try:
                while not self.stop_event.is_set():
                    if self.config.get('r2_enabled') and self.clock() - self.last_cloud_pull >= max(60, self.config['poll_seconds']):
                        self.last_cloud_pull = self.clock()
                        try:
                            from .cloud_sync import pull_once
                            cloud = pull_once(dict(self.config))
                        except Exception as exc:
                            cloud = {'errors': [str(exc)]}
                        with self.lock:
                            self.cloud_status = cloud
                    accepted = self.tick()
                    submitted = submitted or accepted
                    if once and submitted:
                        break
                    if once and self.clock() - started >= self.config['visit_quiet_seconds'] and not self.message.startswith('Waiting for the active'):
                        with self.lock:
                            self.message = 'No complete new visits ready. Incomplete or unreadable files remain pending; start the watcher to keep monitoring.'
                        break
                    if self.stop_event.wait(self.config['poll_seconds']):
                        break
            except Exception as exc:
                with self.lock:
                    self.message = f'Watcher stopped: {exc}'
            finally:
                with self.lock:
                    self.enabled = False
        self.thread = threading.Thread(target=loop, name='neon-survey-watch', daemon=True)
        self.thread.start()
        return self.snapshot()

    def stop(self) -> dict:
        self.stop_event.set()
        with self.lock:
            self.enabled = False
            self.message = ('Watcher stopped; the current science job will finish. Use Stop Active Job to cancel it.'
                            if self.running_job else 'Watcher stopped. Camera files are unchanged.')
        return self.snapshot()
