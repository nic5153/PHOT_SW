"""Local, advisory frame-quality classifier trained only on explicit reviews."""
import json
import hashlib
import os
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

FEATURES = ('median_fwhm', 'background_std', 'background_median', 'detected_sources', 'stellar_flux', 'alignment_score')
VERSION = 1
MIN_CLASS = 10


def _features(frames):
    values = np.full((len(frames), len(FEATURES)), np.nan)
    groups = {}
    for i, frame in enumerate(frames):
        groups.setdefault((frame.get('filter_name'), frame.get('exposure')), []).append(i)
        metrics = frame.get('quality_metrics', {})
        for j, key in enumerate(FEATURES):
            value = frame.get(key) if key == 'alignment_score' else metrics.get(key)
            if value is not None and np.isfinite(value) and value > 0:
                values[i,j] = np.log(float(value))
    # Label-independent, within-filter/exposure reference; never use quality
    # flags, automatic exclusions, file names or the target's flux as features.
    for indexes in groups.values():
        for j in range(len(FEATURES)):
            valid = values[indexes,j]
            valid = valid[np.isfinite(valid)]
            if valid.size:
                values[indexes,j] -= np.median(valid)
    missing = ~np.isfinite(values)
    return np.column_stack([np.nan_to_num(values),missing.astype(float)])


def _fit(x, y):
    center = np.median(x,axis=0)
    scale = np.maximum(np.std(x,axis=0),.05)
    z = np.clip((x-center)/scale,-12,12)
    design = np.column_stack([np.ones(len(z)),z])
    counts = np.bincount(y.astype(int),minlength=2)
    weights = len(y)/(2*counts[y.astype(int)])
    def objective(beta):
        logits = design@beta
        loss = np.sum(weights*(np.logaddexp(0,logits)-y*logits)) + .5*np.sum(beta[1:]**2)
        gradient = design.T@(weights*(expit(logits)-y))
        gradient[1:] += beta[1:]
        return loss,gradient
    fit = minimize(objective,np.zeros(design.shape[1]),jac=True,method='L-BFGS-B')
    if not fit.success:
        raise ValueError(f'Quality model fitting failed: {fit.message}')
    return dict(center=center.tolist(),scale=scale.tolist(),coefficients=fit.x.tolist())


def _scores(x, model):
    z = np.clip((x-np.asarray(model['center']))/np.asarray(model['scale']),-12,12)
    beta = np.asarray(model['coefficients'])
    return expit(beta[0]+z@beta[1:])


def train_quality_model(frames):
    x = _features(frames)
    indexes = np.asarray([i for i,f in enumerate(frames) if f.get('review_decision') in ('keep','exclude')],dtype=int)
    y = np.asarray([frames[i]['review_decision']=='exclude' for i in indexes],dtype=int)
    counts = np.bincount(y,minlength=2)
    summary = dict(kept_labels=int(counts[0]), rejected_labels=int(counts[1]),
                   required_per_class=MIN_CLASS, model_type='regularized logistic regression',
                   advisory_only=True, status='needs_labels')
    if min(counts) < MIN_CLASS or len(indexes) < 30:
        summary['message'] = (f'Label at least {MIN_CLASS} good exposures Keep and {MIN_CLASS} poor exposures Reject '
                              f'(30 total). Current labels: {counts[0]} Keep, {counts[1]} Reject. '
                              'Automatic exclusions and unreviewed exposures are not training labels.')
        return None,summary
    # Consecutive held-out blocks, with a two-exposure gap at their boundaries.
    # This is within-session validation, not a claim of performance on new nights.
    predicted = np.full(len(indexes),np.nan)
    for holdout in np.array_split(np.arange(len(indexes)),5):
        first,last = indexes[holdout[0]], indexes[holdout[-1]]
        train = (indexes < first-2) | (indexes > last+2)
        if min(np.bincount(y[train],minlength=2)) < 3:
            continue
        model = _fit(x[indexes[train]],y[train])
        predicted[holdout] = _scores(x[indexes[holdout]],model)
    valid = np.isfinite(predicted)
    validation = dict(method='five chronological blocks; two-exposure purge',
                      held_out_count=int(valid.sum()),scope='current observing sequence only',
                      balanced_accuracy=None, reject_recall=None, keep_recall=None)
    if np.count_nonzero(valid & (y==0)) >= 3 and np.count_nonzero(valid & (y==1)) >= 3:
        reject_recall = float(np.mean(predicted[valid & (y==1)]>=.5))
        keep_recall = float(np.mean(predicted[valid & (y==0)]<.5))
        validation.update(reject_recall=reject_recall,keep_recall=keep_recall,
                          balanced_accuracy=(reject_recall+keep_recall)/2)
    model = dict(_fit(x[indexes],y),version=VERSION,features=list(FEATURES),training_count=len(indexes),validation=validation)
    summary.update(status='trained', validation=validation,
                   message='Local suggestions only. Scores are not calibrated probabilities; validate on another observing night before relying on generalization.')
    return model,summary


def predict_quality(frames, model):
    if model.get('version') != VERSION or model.get('features') != list(FEATURES):
        raise ValueError('Quality model schema changed; retrain from reviewed exposures')
    values = _scores(_features(frames),model)
    return {str(Path(frame['aligned']).resolve()): dict(reject_score=float(score),
                suggestion='review' if score >= .8 else 'likely_usable' if score <= .2 else 'uncertain')
            for frame,score in zip(frames,values)}


def _model_directory(output_dir):
    # The observing folder may be in OneDrive. Keep model weights and training
    # records in the application's local data directory, outside that folder.
    base = Path(os.environ.get('LOCALAPPDATA') or Path.home() / '.local' / 'share')
    run_key = hashlib.sha256(os.path.normcase(str(Path(output_dir).resolve())).encode()).hexdigest()[:24]
    return base / 'NEON' / 'quality_ai' / run_key


def quality_predictions(output_dir, frames):
    path = _model_directory(output_dir)/'quality_model.json'
    return predict_quality(frames,json.loads(path.read_text())) if path.exists() else {}


def train_reviewed_quality(output_dir, log=print, progress=lambda _:None):
    from .preprocessing import _load_calibration_manifest, _write_calibration_manifest
    root = Path(output_dir)
    manifest = _load_calibration_manifest(root)
    if not manifest or not manifest.get('frames'):
        raise ValueError('Prepare exposures and review their quality before training')
    progress(.1)
    frames=manifest['frames']
    model, summary = train_quality_model(frames)
    model_dir = _model_directory(root)
    model_dir.mkdir(parents=True, exist_ok=True)
    # Keep the original human decisions separately for audit/retraining.
    labels = [dict(aligned=f['aligned'],decision=f['review_decision'],quality_metrics=f.get('quality_metrics',{}))
              for f in frames if f.get('review_decision') in ('keep','exclude')]
    (model_dir/'quality_training_labels.json').write_text(json.dumps(labels,indent=2),encoding='utf-8')
    if model is not None:
        path=model_dir/'quality_model.json'
        path.write_text(json.dumps(model,indent=2),encoding='utf-8')
        summary.update(model_path=str(path.resolve()),predictions=predict_quality(frames,model))
    elif (model_dir/'quality_model.json').exists():
        summary['message'] += ' A previously trained model still exists; new training was not performed.'
    manifest['quality_ai']=summary
    progress(.9)
    _write_calibration_manifest(root,manifest)
    log(summary['message'])
    progress(1)
    return manifest
