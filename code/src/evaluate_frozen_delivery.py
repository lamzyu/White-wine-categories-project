"""Freeze delivered artifacts before test access, then evaluate without fitting."""
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator
from .data_io import ROOT, load_split_full, FEATURES, TARGET
from .evaluate import compute_metrics
from .predict import load_model


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out = ROOT / 'results/final_test/delivered_v2'
    out.mkdir(parents=True, exist_ok=False)
    rows = list(csv.DictReader((ROOT / 'results/verification/validation_comparison.csv').open(encoding='utf-8-sig')))
    watched = list((ROOT / 'results/models').rglob('*')) + list((ROOT / 'data/splits').glob('*')) + list((ROOT / 'results/final_test/frozen_v1').rglob('*'))
    before = {str(p.relative_to(ROOT)): digest(p) for p in watched if p.is_file()}
    entries = []
    for r in rows:
        folder = ROOT / 'results/models' / r['model_id'] / r['run_id']
        entries.append({**{k:r[k] for k in ['member','model_id','run_id','role']},
            'dropped_features':json.loads(r['dropped_features']), 'val_macro_f1':float(r['macro_f1']),
            'model_sha256':digest(folder / 'model.joblib')})
    selected = max((e for e in entries if e['role'] != 'baseline'), key=lambda e:e['val_macro_f1'])
    manifest = {'evaluation_id':'delivered_v2', 'frozen_at_utc':datetime.now(timezone.utc).isoformat(),
        'policy':'Original delivered artifacts only; no fit/refit; candidates fixed before test access. Test already used for frozen_v1; this is supplemental evaluation, not a new untouched holdout.',
        'selection_basis':'delivered validation macro_f1', 'selected_before_test':selected,
        'models':entries, 'protected_hashes':before}
    (out / 'frozen_models.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    # The manifest is on disk before any test features or labels are read.
    test = load_split_full('test'); X = test[FEATURES]; y = test[TARGET].astype(int)
    results=[]; predictions={'row_id':test['__row_id'].astype(int).tolist(),'y_true':y.tolist()}
    for e in entries:
        model=load_model(ROOT / 'results/models' / e['model_id'] / e['run_id'])
        pred=model.predict(X)
        assert np.array_equal(pred,model.predict(X))
        results.append({**e,**compute_metrics(y,pred)})
        predictions[e['model_id']+'/'+e['run_id']]=np.asarray(pred).astype(int).tolist()
    after={p:digest(ROOT / p) for p in before}
    assert before==after, 'Protected artifact changed'
    old=json.loads((ROOT / 'results/final_test/frozen_v1/results.json').read_text())
    repeats=[]
    for prior in old['models']:
        current=next(e for e in results if (e['model_id'],e['run_id'])==(prior['model_id'],prior['run_id']))
        assert current['confusion_matrix']==prior['confusion_matrix']
        assert abs(current['macro_f1']-prior['macro_f1'])<1e-12
        repeats.append(current['model_id'])
    (out / 'results.json').write_text(json.dumps({'evaluation_id':'delivered_v2','sample_count':len(y),
        'fit_called':False,'protected_hashes_unchanged':True,'prior_test_models_match':repeats,'models':results},ensure_ascii=False,indent=2))
    with (out / 'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['member','model_id','run_id','role','val_macro_f1','macro_f1','accuracy','macro_recall']
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(results)
    with (out / 'predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(predictions);w.writerows(zip(*predictions.values()))
    for e in results:print(e['model_id'],e['role'],f"val={e['val_macro_f1']:.6f} test={e['macro_f1']:.6f} acc={e['accuracy']:.6f}")
    print('PASS: no training; original hashes unchanged; four prior test results match.')

if __name__=='__main__':main()
