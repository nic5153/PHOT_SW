"""Read-only, opt-in positional lookups for local survey review packets.

Only the named astronomy endpoints below are contacted. Image pixels, local
paths, model data and submissions are never sent. An empty cone is not proof
that an object is new or that a moving object has been ruled out.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, build_opener, HTTPRedirectHandler
import xml.etree.ElementTree as ET

import numpy as np
from astropy.coordinates import SkyCoord, FK5
from astropy import units as u
from astropy.io.votable import parse_single_table


ENDPOINTS = {
    'simbad': 'https://simbad.cds.unistra.fr/simbad/sim-tap/sync',
    'vizier': 'https://vizier.cds.unistra.fr/viz-bin/votable',
    'skybot': 'https://ssp.imcce.fr/webservices/skybot/api/conesearch.php',
    'tns': 'https://www.wis-tns.org/api/get/search',
    'exoplanet_archive': 'https://exoplanetarchive.ipac.caltech.edu/TAP/sync',
}
ALLOWED_HOSTS = {urlparse(v).hostname for v in ENDPOINTS.values()}
CATALOGS = {'vsx': 'B/vsx/vsx', 'gaia': 'I/355/gaiadr3', 'panstarrs': 'II/349/ps1'}
MAX_RESPONSE_BYTES = 8 * 1024 * 1024


class _AstronomyRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urlparse(newurl)
        if parsed.scheme != 'https' or parsed.hostname != urlparse(req.full_url).hostname:
            raise ValueError('Astronomy service redirected to an unapproved host')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch(url, params, *, post=False, user_agent='NEON-local-survey/1', timeout=12):
    if url not in ENDPOINTS.values():
        raise ValueError('Unapproved survey astronomy endpoint')
    encoded = urlencode(params).encode('utf-8')
    request = Request(url if post else url + '?' + encoded.decode(),
                      data=encoded if post else None,
                      headers={'User-Agent': user_agent, 'Accept': 'application/json, application/x-votable+xml, text/xml'})
    with build_opener(_AstronomyRedirects()).open(request, timeout=timeout) as response:
        data = response.read(MAX_RESPONSE_BYTES + 1)
    if len(data) > MAX_RESPONSE_BYTES:
        raise ValueError('Astronomy response exceeded the local size limit')
    return data


def _value(value):
    if np.ma.is_masked(value):
        return None
    if isinstance(value, bytes):
        return value.decode('utf-8', errors='replace')
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value if isinstance(value, (str, int, float, bool, type(None))) else str(value)


def _votable(data):
    root = ET.fromstring(data)
    overflow = False
    for item in root.iter():
        if item.tag.rsplit('}', 1)[-1] != 'INFO':
            continue
        name, value = item.attrib.get('name', '').upper(), item.attrib.get('value', '').upper()
        if name == 'QUERY_STATUS' and value == 'ERROR' or name in {'ERROR', 'ERROR_MESSAGE'}:
            raise ValueError('Astronomy service returned a query error')
        overflow |= name == 'QUERY_STATUS' and value == 'OVERFLOW'
    table = parse_single_table(BytesIO(data)).to_table()
    return [{name: _value(row[name]) for name in table.colnames} for row in table[:100]], overflow or len(table) > 100


def _skybot_rows(data):
    payload = json.loads(data)
    if isinstance(payload, dict):
        if str(payload.get('flag', '1')) not in {'1', '1.0'}:
            raise ValueError('SkyBoT could not complete the ephemeris query')
        payload = payload.get('result', payload.get('data'))
        if isinstance(payload, str):
            payload = json.loads(payload)
    if not isinstance(payload, list) or any(not isinstance(v, dict) for v in payload):
        raise ValueError('Unrecognized SkyBoT response; moving-object check remains incomplete')
    return payload[:100], len(payload) > 100


def manual_links(ra, dec, radius=10):
    position = f'{ra:.8f} {dec:+.8f}'
    links = {
        'simbad': 'https://simbad.cds.unistra.fr/simbad/sim-coo?' + urlencode({'Coord': position, 'Radius': radius, 'Radius.unit': 'arcsec'}),
        'tns': 'https://www.wis-tns.org/search?' + urlencode({'ra': ra, 'decl': dec, 'radius': radius, 'coords_unit': 'arcsec'}),
        'skybot': 'https://ssp.imcce.fr/webservices/skybot/',
        'cbat': 'https://www.cbat.eps.harvard.edu/unconf/tocp.html',
        'recent_reports': 'https://www.astronomerstelegram.org/',
        'aladin': 'https://aladin.cds.unistra.fr/AladinLite/?' + urlencode({'target': position, 'fov': 0.03}),
    }
    links.update({key: 'https://vizier.cds.unistra.fr/viz-bin/VizieR?' + urlencode({'-source': catalog, '-c': position, '-c.rs': radius}) for key, catalog in CATALOGS.items()})
    return links


def check_candidate_catalogs(candidate: dict, config: dict) -> dict:
    """Return honest lookup statuses, including missing credentials/failures.

    TNS uses search only and reads credentials from environment variables. The
    returned data never includes credentials. Read-only POSTs are TAP/search
    queries, never discovery reports.
    """
    ra, dec = float(candidate['ra_deg']), float(candidate['dec_deg'])
    radius = float(config.get('catalog_radius_arcsec', 10))
    if not all(map(math.isfinite, (ra, dec, radius))) or not 0 <= ra < 360 or not -90 <= dec <= 90 or not 1 <= radius <= 120:
        raise ValueError('Catalog checks need valid coordinates and a radius of 1–120 arcsec')
    links = manual_links(ra, dec, radius)
    services = ('simbad', 'vsx', 'gaia', 'panstarrs', 'tns', 'skybot', 'cbat', 'recent_reports')
    query = {'ra_deg': ra, 'dec_deg': dec, 'coordinate_frame': 'ICRS', 'radius_arcsec': radius}
    results = {key: dict(status='not_checked', matches=[], query=dict(query), link=links[key],
                        note='External astronomy checks are disabled.') for key in services}
    if not config.get('catalog_checks', False):
        return results
    results['cbat']['note'] = 'Review the current CBAT/TOCP page manually; no automated completeness claim.'
    results['recent_reports']['note'] = 'Review recent M31 nova/transient reports manually; catalogs can lag reports.'
    timeout = min(30., max(2., float(config.get('catalog_timeout_seconds', 12))))
    common_note = 'Positional neighbors only. A match is not an identification; no match does not establish novelty.'

    def lookup(service):
        result = dict(results[service])
        result['checked_utc'] = datetime.now(timezone.utc).isoformat()
        try:
            if service == 'simbad':
                adql = (f"SELECT TOP 100 main_id,ra,dec,otype FROM basic WHERE "
                        f"1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.10f},{dec:.10f},{radius/3600:.10f}))")
                rows, truncated = _votable(_fetch(ENDPOINTS['simbad'], {'request':'doQuery','lang':'adql','format':'votable','query':adql}, post=True, timeout=timeout))
            elif service in CATALOGS:
                rows, truncated = _votable(_fetch(ENDPOINTS['vizier'], {'-source':CATALOGS[service],'-c':f'{ra:.10f} {dec:+.10f}','-c.rs':radius,'-out.max':100,'-out.add':'_r','-out.all':''}, timeout=timeout))
                result['query']['catalog'] = CATALOGS[service]
                if service in {'gaia', 'panstarrs'}:
                    result['epoch_note'] = 'Catalog-epoch cone search. Inspect proper motion and epoch; photometric bands are not automatically interchangeable.'
            elif service == 'tns':
                key, bot, name = (os.environ.get(k) for k in ('NEON_TNS_API_KEY','NEON_TNS_BOT_ID','NEON_TNS_BOT_NAME'))
                if not key or not bot or not name:
                    result['note'] = 'TNS search needs NEON_TNS_API_KEY, NEON_TNS_BOT_ID and NEON_TNS_BOT_NAME; use the manual link meanwhile.'
                    return service, result
                marker = 'tns_marker' + json.dumps({'tns_id': int(bot), 'type':'bot', 'name':name}, separators=(',', ':'))
                data = {'ra':ra,'dec':dec,'radius':radius,'units':'arcsec','objname':'','internal_name':''}
                payload = json.loads(_fetch(ENDPOINTS['tns'], {'api_key':key,'data':json.dumps(data)}, post=True, user_agent=marker, timeout=timeout))
                if payload.get('id_code') != 200:
                    raise ValueError('TNS search returned an error; check bot credentials or service limits')
                rows = payload.get('data', {}).get('reply')
                if not isinstance(rows, list):
                    raise ValueError('Unrecognized TNS search response')
                truncated, rows = len(rows) > 100, rows[:100]
            else:
                jd = candidate.get('discovery', {}).get('jd')
                if jd is None or not math.isfinite(float(jd)):
                    result['note'] = 'A valid UTC midpoint JD is required for moving-object ephemerides.'
                    return service, result
                observer = str(config.get('observer_code') or '500').strip()
                if not re.fullmatch(r'[A-Za-z0-9]{3}', observer):
                    raise ValueError('Use a three-character IAU observatory code for SkyBoT')
                fk5 = SkyCoord(ra*u.deg, dec*u.deg, frame='icrs').transform_to(FK5(equinox='J2000'))
                moving_radius = max(60., radius)
                params = {'-ep':float(jd),'-ra':fk5.ra.deg,'-dec':fk5.dec.deg,'-rs':moving_radius,'-mime':'json','-output':'all','-observer':observer,'-filter':0,'-from':'NEON'}
                rows, truncated = _skybot_rows(_fetch(ENDPOINTS['skybot'], params, timeout=timeout))
                result['query'].update(jd_utc=float(jd), observer_code=observer, radius_arcsec=moving_radius, coordinate_frame='FK5 J2000')
                result['provisional'] = observer == '500'
                result['epoch_note'] = ('Geocentric query: provide your observatory code and assess parallax before ruling out a moving object.' if observer == '500' else 'Known-object ephemerides only; an unlisted moving object is still possible. Check measured inter-frame motion.')
            result.update(status='matched' if rows else 'no_match', matches=rows,
                          truncated=truncated, note=common_note)
            if truncated:
                result['note'] += ' Results were truncated; inspect the full service response.'
        except (OSError, HTTPError, URLError, ValueError, TypeError, KeyError, ET.ParseError) as exc:
            # Never retain request bodies, credentials or remote response bodies.
            result.update(status='error', note=f'{service} query failed ({type(exc).__name__}); retry or check manually.')
        return service, result

    with ThreadPoolExecutor(max_workers=3) as pool:
        results.update(pool.map(lookup, services[:6]))
    return results


def refresh_packet_catalogs(packet_path, config):
    """Refresh checks for a saved local packet and rebuild its review artifacts."""
    from .survey_packets import build_candidate_packet
    path = Path(packet_path).resolve()
    packet = json.loads(path.read_text(encoding='utf-8'))
    context = packet.get('packet_context', packet.get('context'))
    context_path = path if 'candidate' in packet and 'visit' in packet else path.parent/'packet_context.json'
    if context_path.is_file():
        context = json.loads(context_path.read_text(encoding='utf-8'))
    if not isinstance(context, dict) or 'candidate' not in context:
        raise ValueError('Choose a survey packet with saved review context')
    candidate = context['candidate']
    effective = dict(context.get('config', {}))
    effective.update({k:v for k,v in config.items() if k in {'catalog_checks','catalog_radius_arcsec','catalog_timeout_seconds','observer_code'}})
    candidate['external_checks'] = check_candidate_catalogs(candidate, effective)
    result = build_candidate_packet(candidate, context.get('visit', {}), context.get('reference', {}), effective, context_path.parent.parent)
    result['external_checks'] = candidate['external_checks']
    return result
