"""Local comparison-star noise diagnostics; never fit or flatten the target."""
import numpy as np


def _scatter(values):
    values=np.asarray(values)
    values=values[np.isfinite(values)]
    return float(1.4826*np.median(np.abs(values-np.median(values)))) if len(values)>=3 else None


def comparison_noise_report(measurements, comparison_fluxes, labels):
    report = dict(status='unavailable', flux_method='aperture', target_modified=False, groups=[],
                  interpretation=('Comparison-star scatter estimates an empirical precision floor, not calibrated per-point error bars. '
                                  'Variable comparisons, brightness mismatch, short sequences and common systematics limit it. '
                                  'No target trend, transit or meridian-flip step is removed.'))
    if len(labels)<3:
        report['reason']='Select at least three comparison stars for leave-one-out noise checks.'
        return report
    flux=np.asarray(comparison_fluxes,dtype=float)
    if flux.shape!=(len(measurements),len(labels)):
        report['reason']='Per-comparison exposure measurements are unavailable.'
        return report
    groups={}
    for i,m in enumerate(measurements):
        groups.setdefault((m.filter_name,m.meridian_segment),[]).append(i)
    for (filter_name,segment),indexes in groups.items():
        f=flux[indexes]
        valid=np.all(np.isfinite(f)&(f>0),axis=1)
        if valid.sum()<12:
            continue
        f=f[valid]
        used=np.asarray(indexes)[valid]
        medians=np.median(f,axis=0)
        loo=f/(f.sum(axis=1)[:,None]-f)
        baselines=np.median(loo,axis=0)
        curves=loo/baselines-1
        scatters=np.asarray([_scatter(curves[:,j]) for j in range(len(labels))])
        target=np.asarray([measurements[i].target_aperture_flux for i in used])
        target=target[np.isfinite(target)&(target>0)]
        target_median=float(np.median(target)) if target.size else None
        similar=(medians>=target_median/2)&(medians<=target_median*2) if target_median else np.zeros(len(labels),bool)
        matched=bool(similar.sum()>=2)
        floor=float(np.median(scatters[similar] if matched else scatters))
        typical=float(np.median(scatters))
        peers=[dict(label=label,fractional_scatter=float(scatters[j]),median_flux=float(medians[j]),
                    raw_ratio_baseline=float(baselines[j]),
                    review=bool(scatters[j]>max(2*typical,typical+3*(_scatter(scatters) or 0))))
               for j,label in enumerate(labels)]
        times=np.asarray([measurements[i].jd if measurements[i].jd is not None else np.nan for i in used])
        time_deltas=np.diff(times)*86400
        positive=time_deltas[np.isfinite(time_deltas)&(time_deltas>0)]
        cadence=float(np.median(positive)) if positive.size else None
        # Do not bridge rejected exposures, observing gaps, filters or flips.
        gaps=np.diff(used)!=1
        if cadence:
            gaps |= ~np.isfinite(time_deltas) | (time_deltas<=0) | (time_deltas>2.5*cadence)
        runs=np.split(np.arange(len(used)),np.flatnonzero(gaps)+1)
        bins=[]
        for size in (4,8,16):
            averages=[]
            for run in runs:
                usable=run[:len(run)//size*size]
                if len(usable):
                    averages.extend(curves[usable].reshape(-1,size,len(labels)).mean(axis=1))
            if len(averages)<4:
                continue
            white=np.std(curves,axis=0,ddof=1)/np.sqrt(size)
            observed=np.std(averages,axis=0,ddof=1)
            beta=np.divide(observed,white,out=np.full_like(white,np.nan),where=white>0)
            finite=beta[np.isfinite(beta)]
            if finite.size:
                bins.append(dict(exposures_per_bin=size,bins=len(averages),
                                 seconds=size*cadence if cadence else None,
                                 median_beta=float(np.median(finite))))
        report['groups'].append(dict(filter_name=filter_name,meridian_segment=segment,exposures=int(valid.sum()),
            fractional_floor=floor,approx_mmag=1085.736*floor,brightness_matched=matched,
            status='review_comparisons' if any(p['review'] for p in peers) else 'diagnostic',
            comparisons=peers,time_bins=bins,
            note='Typical comparison precision; target brightness is not adequately bracketed.' if not matched else 'At least two comparisons are within a factor of two of target flux.'))
    if report['groups']:
        report['status']='diagnostic'
    else:
        report['reason']='Need at least 12 jointly valid exposures per filter and meridian segment.'
    return report
