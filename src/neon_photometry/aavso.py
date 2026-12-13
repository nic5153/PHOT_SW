"""AAVSO Extended-format aperture photometry with explicit reference metadata.

Export is local only. No submission or authentication is performed.
"""
from pathlib import Path
from .alignment import ALIGNMENT_VERSION, FrameAlignment
import json
import re
from datetime import datetime
import numpy as np
from astropy.io import fits
from .fitsio import read_fits, observation_jd
from .imaging import infer_filter_name
from .photometry import aperture_flux_variance
from .transit_submission import SOFTWARE as SUBMISSION_SOFTWARE

FACTOR = 2.5 / np.log(10)
FILTERS = {'U','B','V','R','I','J','H','K','TG','TB','TR','CV','CR','SU','SG','SR','SI','SZ'}


def _text(value, name, limit=100):
    value = str(value or '').strip()
    if not value or len(value)>limit or not value.isascii() or any(c in value for c in ',\r\n#'):
        raise ValueError(f'{name} is required; use ASCII text without commas/newlines (maximum {limit} characters)')
    return value


def _number(value, name, positive=False):
    try:
        value=float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not np.isfinite(value) or (positive and value<=0):
        raise ValueError(f'{name} must be a finite '+('positive number' if positive else 'number'))
    return value


def aperture_with_error(image, raw, x, y, radius, inner, outer, gain, limit):
    h,w=image.shape
    if x-outer<0 or y-outer<0 or x+outer>=w or y+outer>=h:
        raise ValueError('Aperture/sky annulus touches image boundary')
    x0,x1=int(np.floor(x-outer)),int(np.ceil(x+outer))+1
    y0,y1=int(np.floor(y-outer)),int(np.ceil(y+outer))+1
    stamp=image[y0:y1,x0:x1]; raw_stamp=raw[y0:y1,x0:x1]
    yy,xx=np.indices(stamp.shape);distance=(xx+x0-x)**2+(yy+y0-y)**2
    ap=distance<=radius**2; ann=(distance>=inner**2)&(distance<=outer**2)
    if not np.all(np.isfinite(stamp[ap])) or not np.all(np.isfinite(raw_stamp[ap])) or np.any(raw_stamp[ap]>=limit):
        raise ValueError('Nonfinite or nonlinear/saturated star pixels')
    sky=stamp[ann & np.isfinite(stamp)]
    if sky.size < max(20,np.count_nonzero(ann)*0.8):
        raise ValueError('Insufficient valid sky annulus')
    for _ in range(3):
        center=np.median(sky);sigma=1.4826*np.median(np.abs(sky-center))
        if sigma<=0:break
        clipped=sky[np.abs(sky-center)<4*sigma]
        if clipped.size<20:break
        sky=clipped
    background=float(np.median(sky));n=int(np.count_nonzero(ap))
    flux=float(np.sum(stamp[ap]-background))
    if not np.isfinite(flux) or flux<=0:
        raise ValueError('Nonpositive stellar flux')
    # Empirical sky variance stands in for the sky, dark and read-noise terms.
    variance=aperture_flux_variance(flux,n,sky.size,gain,float(np.var(sky,ddof=1)))
    return flux,float(np.sqrt(max(variance,0)))


def export_aavso(config: dict, log=print, progress=lambda _:None) -> dict:
    observer=_text(config.get('observer_code'),'Observer code',10)
    target_name=_text(config.get('target_name'),'AAVSO target name',30)
    chart=_text(config.get('chart'),'AAVSO sequence/chart ID',20)
    report_filter=_text(config.get('report_filter'),'Reporting filter',5).upper()
    if report_filter not in FILTERS:raise ValueError('Choose an explicit supported AAVSO reporting filter')
    if not config.get('bandpass_confirmed'):raise ValueError('Confirm the reporting band and comparison magnitudes are appropriate for the actual filter')
    gain=_number(config.get('gain'),'Measured electrons/ADU',True)
    limit=_number(config.get('linearity_limit'),'Raw linearity limit ADU',True)
    radius,inner,outer=(_number(config.get(k),k,True) for k in ('aperture_radius','annulus_inner','annulus_outer'))
    if not radius<inner<outer:raise ValueError('Require aperture < inner annulus < outer annulus')
    target=dict(config['target']);comps=[dict(c) for c in config.get('comparisons',[])];check=dict(config.get('check_star') or {})
    if not comps:raise ValueError('At least one cataloged comparison star is required')
    for star in [target,*comps,check]:
        star['x']=_number(star.get('x'),'Star x');star['y']=_number(star.get('y'),'Star y')
    for star in [*comps,check]:
        star['label']=_text(star.get('label'),'Comparison/check ID',20)
        star['mag']=_number(star.get('mag'),'Catalog magnitude')
        star['mag_error']=_number(star.get('mag_error'),'Catalog magnitude uncertainty',True)
    all_stars=[target,*comps,check]
    for i,star in enumerate(all_stars):
        for other in all_stars[i+1:]:
            if np.hypot(star['x']-other['x'],star['y']-other['y'])<2*radius:
                raise ValueError('Target, comparison, and independent check apertures must not overlap')
    if len({s['label'] for s in [*comps,check]})!=len(comps)+1:
        raise ValueError('Comparison and check IDs must be distinct')
    output=Path(config['output_dir']);manifest_path=output/'calibration_manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('workflow_mode') not in ('variable_star','science'):
        raise ValueError('AAVSO stellar export requires the variable-star workflow')
    if not manifest.get('flats'):
        raise ValueError('Flat correction is missing. Diagnostic runs without flats are not enabled for AAVSO export')
    frames=[f for f in manifest.get('frames',[]) if f.get('included',True)]
    if not frames:raise ValueError('No reviewed frames available')
    chosen_filter=str(config.get('input_filter','')).strip()
    filters={str(f.get('filter_name','UNKNOWN')) for f in frames}
    if not chosen_filter:
        if len(filters)!=1:raise ValueError('Select one input filter for each submission file')
        chosen_filter=next(iter(filters))
    chosen_filter=_text(chosen_filter, "Input filter", 20)
    frames=[f for f in frames if str(f.get('filter_name','UNKNOWN'))==chosen_filter]
    if not frames:raise ValueError('No reviewed frames in selected filter')
    ref_flux=np.array([10**(-0.4*s['mag']) for s in comps]);ref_weights=ref_flux/ref_flux.sum()
    ensemble_mag=float(-2.5*np.log10(ref_flux.sum()))
    catalog_variance=float(np.sum((ref_weights*np.array([s['mag_error'] for s in comps]))**2))
    rows=[];rejected=[]
    for index,frame in enumerate(frames):
        try:
            # Measure calibrated but unresampled pixels; inverse registration preserves detector noise.
            calibrated=Path(frame['calibrated']);raw_path=Path(frame['source'])
            image,header=read_fits(calibrated);raw,_=read_fits(raw_path)
            if raw.shape!=image.shape:raise ValueError('Raw/calibrated dimensions differ')
            # The aligned header is the registration contract: it may carry
            # model terms the manifest summary does not.
            if not frame.get('aligned'):
                raise ValueError('Missing aligned frame; rerun calibration before precision export')
            aligned_header=fits.getheader(Path(frame['aligned']))
            if aligned_header.get('ALNVER') != ALIGNMENT_VERSION:
                raise ValueError('Missing flip-aware registration; rerun calibration before precision export')
            if 'ALNSDX' not in aligned_header or 'ALNSDY' not in aligned_header:
                raise ValueError('Missing registration shifts; rerun calibration before precision export')
            transform=FrameAlignment.from_header(aligned_header)
            if not transform.reliable:raise ValueError('Ambiguous registration')
            exposure=float(header.get('EXPTIME',header.get('EXPOSURE',0)))
            jd=observation_jd(header)
            if jd is None or not np.isfinite(jd) or exposure<=0:raise ValueError('Missing valid UTC time/exposure metadata')
            measurements=[aperture_with_error(image,raw,*transform.detector_position(s['x'],s['y'],image.shape),radius,inner,outer,gain,limit) for s in all_stars]
            flux,error=measurements[0];cf=sum(m[0] for m in measurements[1:-1]);ce2=sum(m[1]**2 for m in measurements[1:-1]);kf,ke=measurements[-1]
            mag=ensemble_mag-2.5*np.log10(flux/cf)
            err=float(np.sqrt(FACTOR**2*((error/flux)**2+ce2/cf**2)+catalog_variance))
            kmag=ensemble_mag-2.5*np.log10(kf/cf)
            kerr=float(np.sqrt(FACTOR**2*((ke/kf)**2+ce2/cf**2)+catalog_variance+check['mag_error']**2))
            rows.append(dict(jd=jd,mag=float(mag),error=err,check_mag=float(kmag),check_error=kerr,
                             cmag=float(-2.5*np.log10(cf/exposure)),kmag_inst=float(-2.5*np.log10(kf/exposure)),
                             airmass=header.get('AIRMASS'),frame=str(raw_path)))
        except (ValueError,OSError,KeyError) as exc:
            rejected.append({'frame':frame.get('source',frame.get('aligned')),'reason':str(exc)})
        progress((index+1)/len(frames)*0.9)
    if len(rows)<3:raise ValueError('Fewer than three valid target/comparison/check measurements remain: '+str(rejected[:3]))
    residuals=np.array([row['check_mag']-check['mag'] for row in rows])
    check_offset=float(np.median(residuals));check_scatter=float(1.4826*np.median(np.abs(residuals-check_offset)))
    statistical_check=float(np.median([row['check_error'] for row in rows]))
    floor=float(np.sqrt(max(0,check_scatter**2-statistical_check**2)))
    allowed=_number(config.get('max_check_scatter',0.05),'Maximum check-star scatter',True)
    issues=[]
    if check_scatter>allowed:issues.append('Check-star scatter exceeds the configured limit')
    if abs(check_offset)>max(allowed,3*statistical_check):issues.append('Check-star magnitude disagrees with the supplied reference')
    export_dir=output/'aavso';export_dir.mkdir(exist_ok=True)
    slug=re.sub(r'[^A-Za-z0-9_-]+','_',target_name)+'_'+report_filter+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    audit_path=export_dir/(slug+'_validation.json')
    audit={'status':'blocked' if issues else 'review_required','issues':issues,'check_offset':check_offset,'check_scatter':check_scatter,'extra_error_floor':floor,'accepted':len(rows),'rejected':rejected,'settings':config,'measurements':rows,
           'limitations':['Untransformed magnitudes (TRANS=NO)','Errors include estimated shot/sky noise, catalog error and a check-star scatter floor; detector/calibration systematics may remain','Observer must verify identification, bandpass, timing and check-star stability before submission']}
    audit_path.write_text(json.dumps(audit,indent=2),encoding='utf-8')
    if issues:
        log('AAVSO export blocked: '+'; '.join(issues))
        return {'aavso_report':None,'aavso_validation':str(audit_path),'status':'blocked','issues':issues}
    report_path=export_dir/(slug+'_extended.txt')
    lines=['#TYPE=EXTENDED',f'#OBSCODE={observer}',f'#SOFTWARE={SUBMISSION_SOFTWARE}','#DELIM=,','#DATE=JD','#OBSTYPE=CCD','#NAME,DATE,MAG,MERR,FILT,TRANS,MTYPE,CNAME,CMAG,KNAME,KMAG,AMASS,GROUP,CHART,NOTES']
    ensemble=len(comps)>1
    for row in sorted(rows,key=lambda row:row['jd']):
        uncertainty=float(np.hypot(row['error'],floor))
        try:
            air=float(row['airmass'])
            air=f'{air:.3f}' if np.isfinite(air) and air>=1 else 'na'
        except (TypeError, ValueError):
            air='na'
        notes=f'UTC midpoint; aperture; untransformed|KREFMAG={check["mag"]:.4f}|KREFERR={check["mag_error"]:.4f}|INPUTFILTER={chosen_filter}'
        if not ensemble:notes+=f'|CREFMAG={comps[0]["mag"]:.4f}|CREFERR={comps[0]["mag_error"]:.4f}'
        lines.append(','.join([target_name,f'{row["jd"]:.8f}',f'{row["mag"]:.4f}',f'{uncertainty:.6f}',report_filter,'NO','STD','ENSEMBLE' if ensemble else comps[0]['label'],'na' if ensemble else f'{row["cmag"]:.4f}',check['label'],f'{row["check_mag"] if ensemble else row["kmag_inst"]:.4f}',air,'na',chart,notes]))
    report_path.write_text('\n'.join(lines)+'\n',encoding='ascii')
    progress(1);log(f'AAVSO Extended report written for review: {report_path}')
    return {'aavso_report':str(report_path),'aavso_validation':str(audit_path),'status':'review_required','accepted':len(rows),'rejected_count':len(rejected),'check_scatter':check_scatter}
