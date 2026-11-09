"""Private Cloudflare R2 handoff for completed FITS exposures.

Upload and download are copies. Neither side deletes or overwrites originals.
Only objects produced by this bridge (SHA-256 and relative-path metadata) are
downloaded. No cloud compute, public bucket or incoming server port is needed.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import threading
import time
from urllib.parse import quote, unquote, urlparse
import uuid
import warnings

import numpy as np
from astropy.io import fits

FITS_SUFFIXES = {'.fit', '.fits', '.fts'}
_LOCKS = {}
_LOCKS_GUARD = threading.Lock()


def _atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def _load(path):
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding='utf-8'))


def _hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _complete_fits(path):
    """Force the image bytes to be read; a header-only check misses truncation."""
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*truncated.*')
        with fits.open(path, memmap=False) as hdus:
            hdus.verify('exception')
            images = [hdu.data for hdu in hdus if hdu.data is not None and hdu.data.ndim == 2]
            if not images or not all(image.size and np.isfinite(image).any() for image in images):
                raise ValueError('No complete two-dimensional FITS image')


def _relative(value):
    if not isinstance(value, str) or not value or '\\' in value or '\x00' in value or ':' in value:
        raise ValueError('Unsafe cloud relative path')
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {'..', '.', ''} for part in value.split('/')):
        raise ValueError('Unsafe cloud relative path')
    # Avoid aliases, device paths and alternate streams on the Windows receiver.
    if any(part.endswith((' ', '.')) or re.match(r'^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)', part, re.I) for part in path.parts):
        raise ValueError('Unsupported Windows filename in cloud path')
    if path.suffix.lower() not in FITS_SUFFIXES:
        raise ValueError('Cloud bridge accepts FITS files only')
    return path


def validate_cloud_config(config):
    config = dict(config)
    endpoint = str(config.get('r2_endpoint', '')).rstrip('/')
    parsed = urlparse(endpoint)
    if (parsed.scheme != 'https' or parsed.username or parsed.password or parsed.port or parsed.path or parsed.query or parsed.fragment
        or not re.fullmatch(r'[a-fA-F0-9]{32}(?:\.(?:eu|us|fedramp))?\.r2\.cloudflarestorage\.com', parsed.hostname or '')):
        raise ValueError('Use the HTTPS R2 S3 endpoint without the bucket path')
    bucket = str(config.get('r2_bucket', '')).strip()
    if not re.fullmatch(r'[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]', bucket):
        raise ValueError('Enter a valid R2 bucket name')
    prefix = str(config.get('r2_prefix', 'm31/')).strip('/')
    if not prefix or any(p in {'.','..'} for p in prefix.split('/')) or '\\' in prefix:
        raise ValueError('Use a nonempty dedicated cloud prefix, such as m31/')
    raw_input = str(config.get('input_dir', '')).strip()
    if not raw_input:
        raise ValueError('Set the local capture/inbox directory')
    config.update(r2_endpoint=endpoint, r2_bucket=bucket, r2_prefix=prefix+'/', input_dir=str(Path(raw_input).resolve()))
    config['stable_seconds'] = max(10., float(config.get('stable_seconds', 45)))
    config['poll_seconds'] = max(15., float(config.get('poll_seconds', 60)))
    config['max_object_bytes'] = min(5*1024**3, max(2880, int(config.get('max_object_bytes', 2*1024**3))))
    return config


def _client(config):
    key, secret = os.environ.get('NEON_R2_ACCESS_KEY_ID'), os.environ.get('NEON_R2_SECRET_ACCESS_KEY')
    if not key or not secret:
        raise ValueError('Configure local NEON_R2_ACCESS_KEY_ID and NEON_R2_SECRET_ACCESS_KEY credentials first')
    try:
        import boto3
        from botocore.config import Config
    except ImportError as exc:
        raise ValueError('Install the optional cloud dependency: python -m pip install "boto3>=1.36"') from exc
    return boto3.client('s3', endpoint_url=config['r2_endpoint'], region_name='auto',
        aws_access_key_id=key, aws_secret_access_key=secret,
        config=Config(signature_version='s3v4', connect_timeout=10, read_timeout=60,
            retries={'max_attempts':3,'mode':'standard'}, s3={'addressing_style':'path'},
            request_checksum_calculation='when_required', response_checksum_validation='when_required'))


def _state_dir(config, direction):
    root = Path(config.get('output_dir') or Path(os.environ.get('LOCALAPPDATA', str(Path.home()))) / 'NEON' / 'cloud_bridge')
    identity = hashlib.sha256(json.dumps([config['input_dir'], config['r2_endpoint'], config['r2_bucket'], config['r2_prefix']]).encode()).hexdigest()[:16]
    path = root / ('r2_' + direction) / identity
    path.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def _operation_lock(directory):
    """OS file lock releases on process exit, including Windows crashes."""
    with _LOCKS_GUARD:
        thread_lock = _LOCKS.setdefault(str(directory), threading.Lock())
    if not thread_lock.acquire(blocking=False):
        raise ValueError('Another cloud transfer is already running')
    stream = None
    try:
        stream = (directory/'bridge.lock').open('a+b')
        stream.seek(0); stream.write(b'0'); stream.flush(); stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        if stream is not None:
            stream.close()
        thread_lock.release()


def _capture_files(root, output):
    if not root.is_dir():
        raise ValueError('Capture directory does not exist')
    for directory, subdirs, names in os.walk(root):
        current = Path(directory).resolve()
        if current == output or output in current.parents or any(marker in names for marker in ('calibration_manifest.json','calibration_inputs.json','survey_manifest.json','reference_manifest.json')):
            subdirs[:] = []
            continue
        subdirs[:] = [name for name in subdirs if not name.startswith('.') and not (current/name).is_symlink()]
        for name in names:
            path = current/name
            if path.suffix.lower() in FITS_SUFFIXES and not path.is_symlink():
                yield path


def upload_once(config, log=print, *, client=None, now=None):
    config = validate_cloud_config(config)
    root = Path(config['input_dir']); state_dir = _state_dir(config, 'upload')
    output = Path(config.get('output_dir') or state_dir).resolve()
    if output == root:
        raise ValueError('Uploader state/output directory must differ from the capture directory')
    client = client or _client(config)
    now = time.time() if now is None else float(now)
    stats = dict(uploaded=0, skipped=0, pending=0, errors=[])
    with _operation_lock(state_dir):
        state_path = state_dir/'ledger.json'; state = _load(state_path)
        records = state.setdefault('files', {})
        for path in _capture_files(root, output):
            relative = path.relative_to(root).as_posix()
            try:
                _relative(relative)
                stat = path.stat(); signature = [stat.st_size, stat.st_mtime_ns]
                item = records.get(relative, {})
                if item.get('signature') != signature:
                    item = records[relative] = dict(signature=signature, stable_since=now)
                if item.get('uploaded'):
                    stats['skipped'] += 1; continue
                if now-item['stable_since'] < config['stable_seconds']:
                    stats['pending'] += 1; continue
                if stat.st_size > config['max_object_bytes']:
                    raise ValueError('FITS exceeds configured maximum object size')
                _complete_fits(path)
                digest = _hash(path)
                after = path.stat()
                if [after.st_size, after.st_mtime_ns] != signature:
                    item.pop('stable_since', None); records.pop(relative, None)
                    stats['pending'] += 1; continue
                object_key = config['r2_prefix'] + 'objects/' + digest + '/' + relative
                # Content-addressed object names avoid replacing another night's
                # same-named exposure. SDK multipart completion is atomic at R2.
                client.upload_file(str(path), config['r2_bucket'], object_key,
                    ExtraArgs={'ContentType':'application/fits','Metadata':{'neon-sha256':digest,'neon-relative-path':quote(relative, safe=''),'neon-protocol':'1'}})
                after = path.stat()
                if [after.st_size, after.st_mtime_ns] != signature:
                    raise ValueError('Capture changed during upload; receiver checksum will reject it and uploader will retry')
                remote = client.head_object(Bucket=config['r2_bucket'], Key=object_key)
                if remote.get('ContentLength') != stat.st_size or remote.get('Metadata', {}).get('neon-sha256') != digest:
                    raise ValueError('Uploaded object verification failed')
                item.update(uploaded=True, sha256=digest, object_key=object_key)
                stats['uploaded'] += 1
                _atomic_json(state_path, state)
                log(f'R2 uploaded: {relative}')
            except Exception as exc:
                stats['errors'].append(f'{relative}: {type(exc).__name__}; retry after checking the file/connection')
        _atomic_json(state_path, state)
    return stats


def pull_once(config, log=print, *, client=None):
    config = validate_cloud_config(config)
    root = Path(config['input_dir']); root.mkdir(parents=True, exist_ok=True)
    state_dir = _state_dir(config, 'receive'); client = client or _client(config)
    stats = dict(downloaded=0, skipped=0, errors=[])
    with _operation_lock(state_dir):
        state_path = state_dir/'ledger.json'; state = _load(state_path)
        objects = state.setdefault('objects', {})
        paginator = client.get_paginator('list_objects_v2')
        for page in paginator.paginate(Bucket=config['r2_bucket'], Prefix=config['r2_prefix']+'objects/'):
            for record in page.get('Contents', []):
                key = record['Key']; signature = [record.get('ETag'), record.get('Size')]
                prior = objects.get(key, {})
                if prior.get('signature') == signature and Path(prior.get('local_path','')).is_file():
                    stats['skipped'] += 1; continue
                temporary = None
                try:
                    if not key.startswith(config['r2_prefix']+'objects/') or not 0 < record.get('Size', 0) <= config['max_object_bytes']:
                        raise ValueError('Invalid object size or prefix')
                    remote = client.head_object(Bucket=config['r2_bucket'], Key=key)
                    meta = remote.get('Metadata', {})
                    if meta.get('neon-protocol') != '1':
                        stats['skipped'] += 1; continue
                    digest = meta.get('neon-sha256', '')
                    if not re.fullmatch(r'[0-9a-f]{64}', digest):
                        raise ValueError('Missing valid SHA-256 metadata')
                    relative = _relative(unquote(meta.get('neon-relative-path', '')))
                    destination = (root / Path(*relative.parts)).resolve()
                    if root not in destination.parents:
                        raise ValueError('Cloud path escapes the configured inbox')
                    # Distinct content at the same capture filename is preserved.
                    if destination.exists() and _hash(destination) != digest:
                        destination = destination.with_name(destination.stem + '_' + digest[:12] + destination.suffix)
                    if destination.exists():
                        if _hash(destination) != digest:
                            raise ValueError('Local filename conflict; existing file retained')
                        stats['skipped'] += 1
                    else:
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        temporary = destination.with_name(destination.name + '.' + uuid.uuid4().hex + '.partial')
                        client.download_file(config['r2_bucket'], key, str(temporary))
                        if temporary.stat().st_size != remote['ContentLength'] or _hash(temporary) != digest:
                            raise ValueError('Downloaded size or SHA-256 mismatch; not released to the pipeline')
                        _complete_fits(temporary)
                        # Hard-link publication is atomic and refuses overwrite.
                        os.link(temporary, destination)
                        temporary.unlink(); temporary = None
                        stats['downloaded'] += 1
                        log(f'R2 received: {destination.relative_to(root)}')
                    objects[key] = dict(signature=signature, local_path=str(destination), sha256=digest)
                    _atomic_json(state_path, state)
                except Exception as exc:
                    stats['errors'].append(f'{key}: {type(exc).__name__}; object left pending, original files retained')
                finally:
                    if temporary is not None and temporary.exists():
                        temporary.unlink()
        _atomic_json(state_path, state)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('direction', choices=('upload', 'pull'))
    parser.add_argument('config', type=Path)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    config = validate_cloud_config(json.loads(args.config.read_text(encoding='utf-8-sig')))
    operation = upload_once if args.direction == 'upload' else pull_once
    while True:
        try:
            print(json.dumps(operation(config), indent=2), flush=True)
        except Exception as exc:
            print(f'Cloud bridge paused: {type(exc).__name__}: {exc}', flush=True)
            if not args.watch:
                raise SystemExit(1)
        if not args.watch:
            break
        try:
            threading.Event().wait(config['poll_seconds'])
        except KeyboardInterrupt:
            break


if __name__ == '__main__':
    main()
