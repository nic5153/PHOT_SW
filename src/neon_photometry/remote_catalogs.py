"""Read-only queries to a few approved astronomy catalogue services.

Used by the finder chart and star colours (Gaia DR3 and VSX through VizieR)
and by the transit tools (NASA Exoplanet Archive). Only the endpoints below are
contacted, and only coordinates, catalogue names or a planet name are sent:
never image pixels or local paths.
"""
from __future__ import annotations

from functools import partial
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, build_opener, HTTPRedirectHandler


ENDPOINTS = {
    'vizier': 'https://vizier.cds.unistra.fr/viz-bin/votable',
    # The same VizieR service mirrored at the CfA; used when the CDS one fails
    # (in Nov 2026 the CDS viz-bin URLs began answering 404).
    'vizier_cfa': 'https://vizier.cfa.harvard.edu/viz-bin/votable',
    # Gaia DR3 straight from the ESA archive (the mirror above has no Gaia rows),
    # and the same table at the AIP Potsdam archive when ESA is down. AIP's
    # synchronous mode stops queries after a few seconds, too short for a
    # field-wide cone, so it is asked through its asynchronous (job) mode.
    'gaia_esa': 'https://gea.esac.esa.int/tap-server/tap/sync',
    'gaia_aip': 'https://gaia.aip.de/tap/async',
    'exoplanet_archive': 'https://exoplanetarchive.ipac.caltech.edu/TAP/sync',
}
MIRRORS = {ENDPOINTS['vizier']: (ENDPOINTS['vizier_cfa'],)}
# Catalogues the CfA mirror actually serves rows for. For others it answers
# with an empty table, which must not be mistaken for "no source here".
MIRROR_SOURCES = {'B/vsx/vsx'}
GAIA_DR3 = 'I/355/gaiadr3'
GAIA_SERVICES = ('gaia_esa', 'gaia_aip')   # same gaiadr3.gaia_source table and ADQL, tried in order
ASYNC_SERVICES = {'gaia_aip'}               # TAP job (UWS) endpoints
ASYNC_LIMIT_SECONDS = 240.0
VOTABLE_ACCEPT = 'application/x-votable+xml, text/xml, */*'
# VizieR column names of Gaia DR3 and their ESA archive (ADQL) expressions.
GAIA_COLUMNS = {
    'Source': 'source_id', 'RA_ICRS': 'ra', 'DE_ICRS': 'dec', 'Gmag': 'phot_g_mean_mag',
    'e_Gmag': '1.0857362 * phot_g_mean_flux_error / phot_g_mean_flux', 'BPmag': 'phot_bp_mean_mag',
    'RPmag': 'phot_rp_mean_mag', 'BP-RP': 'bp_rp', 'pmRA': 'pmra', 'pmDE': 'pmdec', 'Plx': 'parallax',
    'VarFlag': 'phot_variable_flag',
}
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
USER_AGENT = 'NEON-photometry/1'


class _AstronomyRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urlparse(newurl)
        if parsed.scheme != 'https' or parsed.hostname != urlparse(req.full_url).hostname:
            raise ValueError('Astronomy service redirected to an unapproved host')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch(url, params, *, post=False, user_agent=USER_AGENT, timeout=12):
    """Query an approved astronomy service.

    Gaia DR3 cone searches written for VizieR are answered by the ESA Gaia
    archive (or, when it fails or answers with something other than a VOTable,
    such as its web page, the AIP copy of the same table), with VizieR's
    column names, so callers need no change. Another VizieR catalogue that
    fails (HTTP 404/5xx, unreachable) is retried on the CfA mirror only when
    the mirror holds its rows.
    """
    if url not in ENDPOINTS.values():
        raise ValueError('Unapproved astronomy endpoint')
    if url == ENDPOINTS['vizier'] and str(params.get('-source', '')) == GAIA_DR3:
        request = _gaia_adql(params)
        failure: Exception | None = None
        for service in GAIA_SERVICES:
            run = _fetch_tap_job if service in ASYNC_SERVICES else partial(_fetch_once, post=True)
            for attempt in range(2):
                try:
                    # AIP refuses (406) an Accept header that lists JSON first.
                    data = run(ENDPOINTS[service], request, user_agent=user_agent,
                               timeout=max(timeout, 30), accept=VOTABLE_ACCEPT)
                except HTTPError as exc:
                    failure = exc
                    # Busy (502-504): a few seconds later it usually works; anything else: next archive.
                    if exc.code not in (502, 503, 504) or attempt == 1:
                        break
                    time.sleep(3.0)
                except (URLError, TimeoutError, OSError) as exc:
                    failure = exc
                    break
                else:
                    if _is_votable(data):
                        return data
                    # In Nov 2026 the ESA TAP address began answering every query
                    # with its archive web page (HTTP 200, text/html): no table,
                    # so the next archive is asked instead.
                    failure = ValueError(f"{urlparse(ENDPOINTS[service]).hostname} answered with "
                                         f"{_response_kind(data)} instead of a VOTable")
                    break
        raise failure
    try:
        return _fetch_once(url, params, post=post, user_agent=user_agent, timeout=timeout)
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        if isinstance(exc, HTTPError) and not (exc.code == 404 or exc.code >= 500):
            raise
        if str(params.get('-source', '')) not in MIRROR_SOURCES:
            raise
        for mirror in MIRRORS.get(url, ()):
            try:
                return _fetch_once(mirror, params, post=post, user_agent=user_agent, timeout=timeout)
            except (HTTPError, URLError, TimeoutError, OSError):
                continue
        raise


def _is_votable(data: bytes) -> bool:
    """True when ``data`` is a VOTable document (possibly one reporting a query error)."""
    head = data[:4096].lstrip(b'\xef\xbb\xbf \t\r\n')
    return head.startswith(b'<') and b'<votable' in head.lower()


def _response_kind(data: bytes) -> str:
    head = data[:4096].lower()
    if b'<html' in head or b'<!doctype html' in head:
        return 'a web page'
    return 'an empty response' if not data.strip() else 'an unreadable response'


def _gaia_adql(params: dict) -> dict:
    """ESA archive TAP request equivalent to a VizieR Gaia DR3 cone query (-c, -c.rm/-c.rs, -out, -out.max, Gmag)."""
    ra, dec = (float(value) for value in str(params['-c']).replace('+', ' +').split())
    if '-c.rs' in params:
        radius = float(params['-c.rs']) / 3600.0
    else:
        radius = float(params.get('-c.rm', 1.0)) / 60.0
    requested = str(params.get('-out', '')).split()
    if not requested or '-out.all' in params:
        requested = list(GAIA_COLUMNS)
    columns = [f'{GAIA_COLUMNS[name]} AS "{name}"' for name in requested if name in GAIA_COLUMNS]
    if str(params.get('-out.add', '')) == '_r':
        columns.append(f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.10f}, {dec:.10f})) * 60 AS \"_r\"")
    where = f"1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.10f}, {dec:.10f}, {radius:.10f}))"
    limit = str(params.get('Gmag', '')).strip()
    if limit[:1] in '<>' and limit[1:].replace('.', '', 1).isdigit():
        where += f" AND phot_g_mean_mag {limit[0]} {float(limit[1:])}"
    top = int(params.get('-out.max', 10000))
    query = f"SELECT TOP {top} {', '.join(columns)} FROM gaiadr3.gaia_source WHERE {where} ORDER BY phot_g_mean_mag"
    return {'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'votable', 'QUERY': query}


def _fetch_once(url, params, *, post=False, user_agent=USER_AGENT, timeout=12,
                accept='application/json, application/x-votable+xml, text/xml'):
    encoded = urlencode(params).encode('utf-8')
    request = Request(url if post else url + '?' + encoded.decode(),
                      data=encoded if post else None,
                      headers={'User-Agent': user_agent, 'Accept': accept})
    with build_opener(_AstronomyRedirects()).open(request, timeout=timeout) as response:
        data = response.read(MAX_RESPONSE_BYTES + 1)
    if len(data) > MAX_RESPONSE_BYTES:
        raise ValueError('Astronomy response exceeded the local size limit')
    return data


def _fetch_tap_job(url, params, *, user_agent=USER_AGENT, timeout=30, accept=VOTABLE_ACCEPT,
                   limit=ASYNC_LIMIT_SECONDS, poll=3.0):
    """Run a TAP query as an asynchronous (UWS) job at ``url`` and return its result.

    The job is created and started in one POST (PHASE=RUN); the service
    answers with (or redirects to) the job, whose phase is polled until it
    completes. Redirects must stay on the same host.
    """
    opener = build_opener(_AstronomyRedirects())
    headers = {'User-Agent': user_agent, 'Accept': accept}
    base = url.rstrip('/')
    request = Request(base, data=urlencode({**params, 'PHASE': 'RUN'}).encode('utf-8'), headers=headers)
    with opener.open(request, timeout=timeout) as response:
        job = response.geturl().rstrip('/')
        description = response.read(MAX_RESPONSE_BYTES)
    if job == base:
        found = re.search(rb'<(?:\w+:)?jobId>([^<]+)</', description)
        if not found:
            raise ValueError('Astronomy service did not return a query job')
        job = f"{base}/{found.group(1).decode().strip()}"
    if not job.startswith(base + '/') or urlparse(job).hostname != urlparse(base).hostname:
        raise ValueError('Astronomy service returned a job on an unapproved address')
    deadline = time.monotonic() + limit
    while True:
        with opener.open(Request(job + '/phase', headers=headers), timeout=timeout) as response:
            phase = response.read(256).decode('utf-8', errors='replace').strip().upper()
        if phase == 'COMPLETED':
            break
        if phase in ('ERROR', 'ABORTED'):
            raise ValueError(f'Astronomy service query job ended with {phase}')
        if time.monotonic() > deadline:
            raise TimeoutError('Astronomy service query job did not finish in time')
        time.sleep(poll)
    with opener.open(Request(job + '/results/result', headers=headers), timeout=timeout) as response:
        data = response.read(MAX_RESPONSE_BYTES + 1)
    if len(data) > MAX_RESPONSE_BYTES:
        raise ValueError('Astronomy response exceeded the local size limit')
    return data
