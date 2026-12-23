"""Reproduce every delivered candidate on train/val and audit saved artifacts.

python code/run.py verify
python code/run.py reproduce
No test.csv is opened. Original artifacts are never overwritten.
"""
from __future__ import annotations
import argparse
import builtins
from collections import Counter
from contextlib import contextmanager
import hashlib
import importlib
import itertools
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
from .data_io import ROOT, FEATURES, load_split, load_split_full
from .evaluate import compute_metrics
from .predict import load_model, predict_samples
from .result_contract import validate_result, write_json

SPECS = {
    "B": ("logistic_regression", "selected_v2"),
    "C": ("decision_tree", "selected_val_best_v1"),
    "D": ("random_forest", "rf_final"),
}
RESULTS = ROOT / "results"
MODELS = RESULTS / "models"


def dropped(row):
    for key in ("dropped_features", "deleted_features", "drop_features"):
        if key in row:
            value = row[key]
            return json.loads(value) if isinstance(value, str) else value
    raise ValueError("missing dropped features")


def selected_versions(member):
    record = json.loads((RESULTS / "experiments" / member / "selected_models.json").read_text())
    return record.get("versions", record.get("models"))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def block_test_reads():
    original_builtin, original_path = builtins.open, Path.open
    def check(path):
        if isinstance(path, (str, Path)) and Path(path).name == "test.csv":
            raise AssertionError("This workflow must not open test.csv")
    def builtin_open(path, *args, **kwargs):
        check(path)
        return original_builtin(path, *args, **kwargs)
    def path_open(path, *args, **kwargs):
        check(path)
        return original_path(path, *args, **kwargs)
    with patch("builtins.open", builtin_open), patch.object(Path, "open", path_open):
        yield


def metric_matches(actual, expected, prefix="", tolerance=1e-8):
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        assert abs(actual[key] - float(expected[prefix + key])) < tolerance, (key, actual[key], expected[prefix + key])


def audit(output):
    X_val, y_val = load_split("val")
    ids = load_split_full("val")["__row_id"].to_numpy()
    rows, per_class, cases, hashes = [], [], [], {}
    directories = [("E", "baseline", MODELS / "majority/baseline_v1")]
    for member, (model_id, _) in SPECS.items():
        for version in selected_versions(member):
            directories.append((member, version["role"], MODELS / model_id / version["run_id"]))
    for member, role, directory in directories:
        record = validate_result(directory)
        model = load_model(directory)
        saved = pd.read_csv(directory / "predictions.csv").set_index("__row_id").loc[ids]
        predicted = model.predict(X_val)
        assert np.array_equal(predicted, saved.y_pred.to_numpy()), directory
        actual = compute_metrics(y_val, predicted)
        metric_matches(actual, record)
        batch = predict_samples(directory, X_val.iloc[:3].to_dict("records"))
        single = predict_samples(directory, X_val.iloc[0].to_dict())
        assert [r["quality_grade"] for r in batch] == predicted[:3].tolist()
        assert single[0] == batch[0]
        # Exercise rejection on each actual submitted estimator.
        for bad in ({}, {**X_val.iloc[0].to_dict(), "alcohol": "10"}):
            try:
                predict_samples(directory, bad)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid input accepted")
        for f in directory.iterdir():
            hashes[str(f.relative_to(ROOT))] = file_hash(f)
        d = []
        if member in SPECS:
            version = next(v for v in selected_versions(member) if v["run_id"] == record["run_id"])
            d = dropped(version)
            base = json.loads((MODELS / record["model_id"] / SPECS[member][1] / "metrics.json").read_text())["macro_f1"]
        else:
            base = actual["macro_f1"]
        row = {"member": member, "model_id": record["model_id"], "run_id": record["run_id"], "role": role,
               "dropped_features": json.dumps(d), "n_features": 11-len(d),
               **{k: actual[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")},
               "delta_val_macro_f1": actual["macro_f1"]-base,
               "recall_high": actual["per_class"]["2"]["recall"], "fit_seconds": record.get("fit_seconds"),
               "val_predictions_match": True, "single_batch_match": True}
        rows.append(row)
        for c, values in actual["per_class"].items():
            per_class.append({"model_id": record["model_id"], "run_id": record["run_id"], "role": role,
                              "class_id": c, **values})
        if record["model_id"] == "random_forest" and role == "main":
            for correct in (True, False):
                idx = int(np.flatnonzero((predicted == y_val.to_numpy()) == correct)[0])
                sample = X_val.iloc[idx].to_dict()
                case = {"case": "correct" if correct else "incorrect", "split": "val",
                        "row_id": int(ids[idx]), "model_id": record["model_id"], "run_id": record["run_id"],
                        "y_true": int(y_val.iloc[idx]), "y_pred": int(predicted[idx]), "input": sample}
                cases.append(case)
                write_json(output / f"demo_{case['case']}_input.json", sample)
        print(f"verified {member}/{record['run_id']}: 397 predictions, F1={actual['macro_f1']:.6f}", flush=True)
    pd.DataFrame(rows).to_csv(output / "validation_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_class).to_csv(output / "per_class.csv", index=False, encoding="utf-8-sig")
    write_json(output / "verified_artifacts.json", {"model_count": len(rows), "test_csv_opened": False,
        "artifacts": hashes, "records": rows, "demo_cases": cases})
    return rows


def reproduce(output):
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    results, summaries = [], {}
    mismatches = []
    expected_sets = {frozenset(x) for n in (0,1,2) for x in itertools.combinations(FEATURES,n)}
    for member, (model_id, main_id) in SPECS.items():
        module = importlib.import_module(f"members.{member}")
        original = pd.read_csv(RESULTS / "experiments" / member / "experiments.csv", encoding="utf-8-sig")
        observed_sets = [frozenset(dropped(row)) for row in original.to_dict("records")]
        assert len(observed_sets) == 67 and set(observed_sets) == expected_sets
        main_row = next(row for row in original.to_dict("records") if not dropped(row))
        base = float(main_row["val_macro_f1"])
        candidates = []
        selected = {frozenset(dropped(v)):v for v in selected_versions(member)}
        member_start = len(results)
        for index, record in enumerate(original.to_dict("records"),1):
            deletion = dropped(record)
            model = module.build_model(FEATURES, deletion)
            start = perf_counter()
            model.fit(X_train, y_train)
            elapsed = perf_counter()-start
            train_pred, val_pred = model.predict(X_train), model.predict(X_val)
            tm, vm = compute_metrics(y_train,train_pred), compute_metrics(y_val,val_pred)
            
            try:
                metric_matches(vm,record,"val_")
            except AssertionError as exc:
                mismatches.append({"member": member, "experiment_id": record["experiment_id"], "deleted": deletion, "error": str(exc)})
            for key in ("accuracy","macro_f1"):
                if abs(tm[key]-float(record["train_"+key])) >= 1e-8:
                    mismatches.append({"member":member,"experiment_id":record["experiment_id"],"metric":"train_"+key,"actual":tm[key],"delivered":float(record["train_"+key])})
            for c in ("0","1","2"):
                for metric in ("recall","f1"):
                    key = f"val_{metric}_{c}" if f"val_{metric}_{c}" in record else f"val_{metric}_class_{c}"
                    if abs(vm['per_class'][c][metric]-float(record[key])) >= 1e-8:
                        mismatches.append({'member':member,'experiment_id':record['experiment_id'],'metric':key,'actual':vm['per_class'][c][metric],'delivered':float(record[key])})
            keyset = frozenset(deletion)
            if keyset in selected:
                directory = MODELS / model_id / selected[keyset]["run_id"]
                saved = pd.read_csv(directory/"predictions.csv").set_index("__row_id").loc[
                    load_split_full("val")["__row_id"]]
                if not np.array_equal(val_pred, saved.y_pred.to_numpy()):
                    mismatches.append({"member":member,"experiment_id":record["experiment_id"],"metric":"selected_model_prediction","different_samples":int(np.count_nonzero(val_pred!=saved.y_pred.to_numpy()))})
            row={"member":member,"experiment_id":record['experiment_id'],
                "dropped_features":json.dumps(deletion),"n_features":11-len(deletion),
                "train_macro_f1":tm['macro_f1'],"val_macro_f1":vm['macro_f1'],
                "val_macro_recall":vm['macro_recall'],"val_accuracy":vm['accuracy'],
                "delta_vs_delivered_main":vm['macro_f1']-base,"refit_seconds":elapsed,
                "matches_delivered_metrics":not any(m["member"]==member and m["experiment_id"]==record["experiment_id"] for m in mismatches)}
            results.append(row)
            if deletion: candidates.append(row)
            if index%10==0 or index==67:
                print(f"refit {member} {index}/67: checked",flush=True)
        local_main = next(r["val_macro_f1"] for r in results[member_start:] if r["dropped_features"]=="[]")
        for row in results[member_start:]:
            row["delta_vs_local_refit_main"] = row["val_macro_f1"]-local_main
        candidates.sort(key=lambda r:(-r['val_macro_f1'],-r['val_macro_recall'],-r['val_accuracy'],
                                     r['n_features'],tuple(sorted(json.loads(r['dropped_features'])))))
        expected_top=[frozenset(json.loads(r['dropped_features'])) for r in candidates[:2]]
        delivered_top=[frozenset(dropped(v)) for v in selected_versions(member) if v['role']!='main']
        top_match = expected_top==delivered_top
        if not top_match:
            mismatches.append({"member":member,"experiment_id":"ranking","actual_top2":[sorted(x) for x in expected_top],"delivered_top2":[sorted(x) for x in delivered_top]})
        deltas=[r['delta_val_macro_f1'] for r in candidates]
        local_main = next(r["val_macro_f1"] for r in results if r["member"]==member and r["dropped_features"]=="[]")
        local_deltas=[r["val_macro_f1"]-local_main for r in candidates]
        summaries[member]={"configurations":67,"improved_vs_delivered_main":sum(x>1e-12 for x in deltas),
                           "equal_vs_delivered_main":sum(abs(x)<=1e-12 for x in deltas),"worse_vs_delivered_main":sum(x< -1e-12 for x in deltas),
                           "local_main_val_macro_f1":local_main,"improved_vs_local_main":sum(x>1e-12 for x in local_deltas),
                           "equal_vs_local_main":sum(abs(x)<=1e-12 for x in local_deltas),"worse_vs_local_main":sum(x< -1e-12 for x in local_deltas),
                           "top2_match":top_match,"main_val_macro_f1":base}
        print(member,summaries[member],flush=True)
    pd.DataFrame(results).to_csv(output/'refit_201_configurations.csv',index=False,encoding='utf-8-sig')
    write_json(output/'refit_summary.json',summaries)
    write_json(output/'candidate_discrepancies.json',{'mismatches':mismatches,'count':len(mismatches)})
    return summaries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit",action="store_true")
    parser.add_argument("--output",type=Path,default=None)
    args=parser.parse_args()
    if args.refit and args.output is None:
        parser.error("重新训练必须通过 --output 指定独立目录，禁止覆盖正式 verification 记录")
    if args.output is None:
        args.output = RESULTS / "verification"
    if args.refit and args.output.resolve() == (RESULTS / "verification").resolve():
        parser.error("重新训练不能写入正式 verification 目录")
    args.output.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    with block_test_reads():
        rows=audit(args.output)
        summary=reproduce(args.output) if args.refit else {}
    discrepancies = json.loads((args.output/"candidate_discrepancies.json").read_text())["count"] if args.refit else 0
    write_json(args.output/'execution.json',{"passed":discrepancies==0,"artifact_verification_passed":True,"audit_completed":True,"refit_discrepancy_count":discrepancies,"saved_models_checked":len(rows),
        "refitted_configurations":201 if args.refit else 0,"test_csv_opened":False,
        "elapsed_seconds":perf_counter()-start,"refit_summary":summary})
    print('AUDIT COMPLETED' if discrepancies else 'PASS',args.output,flush=True)


if __name__=='__main__':
    main()
