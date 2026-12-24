"""Live demo: retrain the paper's GeNIS detectors, run them, explain alerts.

Uses the project's own research code (TabularPreprocessor, make_model,
predictive_metrics, TreeSHAP/LIME helpers and the alert evidence gate) with the
paper's seed-42 settings from config_recent.yaml. Results are compared against
the frozen paper outputs in outputs/recent2025 and written to
demo/data/live_results.json for the demo page. Nothing in outputs/recent2025 is
modified; fitted models go to outputs/live_demo/models/.

    .venv\\Scripts\\python.exe demo\\live_demo.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import yaml
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.xai_ids.benchmark import (TabularPreprocessor, explain_lime, extract_shap_vector,  # noqa: E402
                                   make_lime_explainer, make_model, predictive_metrics, sha256)
from src.xai_ids.transparency import _benchmark_context, evidence_decision, local_deletion_evidence  # noqa: E402

DATASET = "GeNIS2025"
PREPARED = ROOT / "data" / "prepared" / DATASET
FROZEN = ROOT / "outputs" / "recent2025"
MODELS_OUT = ROOT / "outputs" / "live_demo" / "models"
RESULT = ROOT / "demo" / "data" / "live_results.json"
K_VALUES = [1, 3, 5, 10]
FEED_ROWS = 400
FEED_COLUMNS = ["Proto", "Sport", "Dport", "Dur", "TotPkts", "TotBytes", "State"]


def say(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def json_value(value):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--random-trials", type=int, default=200, help="Random rankings per alert deletion test.")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "config_recent.yaml").read_text())
    seed = int(config["seed"])

    # 1. Same data as the paper: prepared files must hash to the frozen manifest.
    say("Step 1/5  Checking prepared GeNIS2025 data against the paper's frozen manifest")
    manifest = json.loads((FROZEN / "run_manifest.json").read_text())
    expected = manifest["sources"][DATASET]["prepared_files"]
    data_check = {}
    for name, info in expected.items():
        actual = sha256(PREPARED / name)
        data_check[name] = {"expected_sha256": info["sha256"], "actual_sha256": actual, "match": actual == info["sha256"]}
        say(f"          {name}: {'identical to paper input' if actual == info['sha256'] else 'DIFFERENT from paper input'}")
    provenance = json.loads((PREPARED / "provenance.json").read_text())
    features = provenance["features"]
    train = pd.read_parquet(PREPARED / "train.parquet")
    test = pd.read_parquet(PREPARED / "test.parquet")
    leaked = len(set(train.__group) & set(test.__group))
    say(f"          train={len(train):,} flows ({train.__group.nunique():,} connections), "
        f"test={len(test):,} flows ({test.__group.nunique():,} connections), shared connections={leaked}")

    preprocessor = TabularPreprocessor(features).fit(train)
    x_train, x_test = preprocessor.transform(train), preprocessor.transform(test)

    # Alerts to explain: the very records the paper explained for this dataset.
    frozen_shap = pd.read_csv(FROZEN / "contexts" / f"{DATASET}_multiclass_xgboost_42" / "TreeSHAP_attributions.csv")
    explained = frozen_shap.drop_duplicates("explanation_id")
    picks = []
    for label in ("bruteforce", "dos", "recon", "benign"):
        picks += explained[explained.actual_class.eq(label)].source_test_index.head(2).tolist()

    output = {"generated_utc": datetime.now(timezone.utc).isoformat(), "dataset": DATASET, "seed": seed,
              "config_models": config["models"], "data_check": data_check,
              "split": {"train_rows": len(train), "test_rows": len(test), "train_connections": int(train.__group.nunique()),
                        "test_connections": int(test.__group.nunique()), "shared_connections": leaked,
                        "features": len(features), "label_counts_test": test.Label.value_counts().to_dict()},
              "models": {}, "alerts": [], "feed": []}
    MODELS_OUT.mkdir(parents=True, exist_ok=True)

    for task in ("binary", "multiclass"):
        train_labels = np.where(train.Label.str.lower() == "benign", "Normal", "Attack") if task == "binary" else train.Label
        test_labels = np.where(test.Label.str.lower() == "benign", "Normal", "Attack") if task == "binary" else test.Label
        encoder = LabelEncoder().fit(train_labels)
        y_train, y_test = encoder.transform(train_labels), encoder.transform(test_labels)
        classes = encoder.classes_.tolist()
        for model_name in ("random_forest", "xgboost"):
            key = f"{DATASET}_{task}_{model_name}"
            # 2. Train with the paper's hyperparameters and seed.
            say(f"Step 2/5  Training {model_name} ({task}) on {len(train):,} flows x {len(features)} features")
            model = make_model(model_name, config["models"], seed, len(classes))
            weights = compute_sample_weight("balanced", y_train) if model_name == "xgboost" else None
            started = time.perf_counter()
            model.fit(x_train, y_train, sample_weight=weights)
            train_seconds = time.perf_counter() - started
            joblib.dump({"model": model, "preprocessor": preprocessor, "classes": classes, "dataset": DATASET,
                         "task": task, "seed": seed}, MODELS_OUT / f"{key}.joblib", compress=3)

            # 3. Run it on the held-out connections and compare to the paper.
            started = time.perf_counter()
            probabilities = model.predict_proba(x_test)
            predict_seconds = time.perf_counter() - started
            predicted = probabilities.argmax(axis=1)
            metrics, per_class, confusion = predictive_metrics(y_test, predicted, probabilities, classes)
            metrics["macro_f1_supported_classes"] = f1_score(y_test, predicted, labels=np.unique(y_test), average="macro", zero_division=0)
            frozen = pd.read_csv(FROZEN / "contexts" / f"{key}_42" / "predictive_metrics.csv").iloc[0]
            say(f"Step 3/5  {key}: trained in {train_seconds:.1f}s, scored {len(test):,} flows in {predict_seconds*1000:.0f} ms "
                f"-> macro-F1 {metrics['macro_f1_supported_classes']:.4f} (paper: {frozen.macro_f1_supported_classes:.4f})")
            output["models"][key] = {
                "task": task, "model": model_name, "classes": classes, "train_seconds": train_seconds,
                "predict_ms": predict_seconds * 1000, "flows_per_second": len(test) / predict_seconds,
                "metrics": {k: float(v) for k, v in metrics.items()}, "per_class": per_class,
                "confusion": confusion.tolist(),
                "paper": {"macro_f1_supported_classes": float(frozen.macro_f1_supported_classes),
                          "accuracy": float(frozen.accuracy)},
                "artifact": str((MODELS_OUT / f"{key}.joblib").relative_to(ROOT)),
            }
            if task == "multiclass" and model_name == "xgboost":
                rng = np.random.default_rng(seed)
                rows = np.sort(rng.choice(len(test), size=min(FEED_ROWS, len(test)), replace=False))
                for i in rows:
                    output["feed"].append({"row": int(i), "actual": str(test.Label.iloc[i]), "predicted": classes[predicted[i]],
                                           "confidence": float(probabilities[i, predicted[i]]),
                                           **{c: json_value(test[c].iloc[i]) for c in FEED_COLUMNS if c in test}})

            # 4. Explain the selected alerts with TreeSHAP and LIME, then 5. test the explanation.
            say(f"Step 4/5  Explaining {len(picks)} held-out flows with TreeSHAP and LIME")
            tree_explainer = shap.TreeExplainer(model)
            lime_explainer = make_lime_explainer(x_train, preprocessor, classes, seed)
            frozen_context = FROZEN / "contexts" / f"{key}_42"
            frozen_attr = {name: pd.read_csv(frozen_context / f"{name}_attributions.csv") for name in ("TreeSHAP", "LIME")}
            global_context = _benchmark_context(FROZEN, DATASET, task, model_name, seed)
            for index in picks:
                row = x_test[index]
                probs = probabilities[index]
                predicted_index = int(probs.argmax())
                started = time.perf_counter()
                shap_vector = extract_shap_vector(tree_explainer(row.reshape(1, -1), check_additivity=False), predicted_index)
                shap_ms = (time.perf_counter() - started) * 1000
                started = time.perf_counter()
                lime_vector = explain_lime(lime_explainer, row, model.predict_proba, predicted_index, len(features),
                                           config["evaluation"]["lime_samples"])
                lime_ms = (time.perf_counter() - started) * 1000
                evidence = {}
                for name, vector in (("TreeSHAP", shap_vector), ("LIME", lime_vector)):
                    evidence[name] = local_deletion_evidence(model, row, vector, predicted_index,
                                                             np.asarray(preprocessor.baseline_, dtype=float),
                                                             K_VALUES, args.random_trials, seed)
                tier, meaning = evidence_decision(global_context["global_random_control_passed"],
                                                  evidence["TreeSHAP"]["top_minus_random_lift"],
                                                  evidence["TreeSHAP"]["local_empirical_one_sided_p"])
                order = np.argsort(-np.abs(shap_vector))[:10]
                frozen_rows = frozen_attr["TreeSHAP"][frozen_attr["TreeSHAP"].source_test_index.eq(index)]
                frozen_top = frozen_rows.reindex(frozen_rows.attribution.abs().sort_values(ascending=False).index).feature.head(5).tolist()

                def top(vector):
                    ranked = np.argsort(-np.abs(vector))[:10]
                    return [{"feature": features[i], "attribution": float(vector[i]),
                             "value": json_value(test[features[i]].iloc[index])} for i in ranked]

                output["alerts"].append({
                    "context": key, "task": task, "model": model_name, "test_index": int(index),
                    "connection": str(test.__group.iloc[index]), "actual": str(test_labels[index]),
                    "predicted": classes[predicted_index], "confidence": float(probs[predicted_index]),
                    "probabilities": {c: float(p) for c, p in zip(classes, probs)},
                    "flow": {c: json_value(test[c].iloc[index]) for c in FEED_COLUMNS if c in test},
                    "TreeSHAP": top(shap_vector), "LIME": top(lime_vector),
                    "latency_ms": {"TreeSHAP": shap_ms, "LIME": lime_ms},
                    "deletion": {name: {"top": [d["probability_drop"] for d in ev["top_masking_details"]],
                                        "bottom": [d["probability_drop"] for d in ev["bottom_masking_details"]],
                                        "top_flipped": [d["prediction_flipped"] for d in ev["top_masking_details"]],
                                        "top_score": ev["top_deletion_score"], "random_mean": ev["random_mean_deletion_score"],
                                        "random_p95": ev["random_p95_deletion_score"], "lift": ev["top_minus_random_lift"],
                                        "p": ev["local_empirical_one_sided_p"]} for name, ev in evidence.items()},
                    "evidence_tier": tier, "evidence_meaning": meaning,
                    "paper_top5_shap": frozen_top,
                    "live_top5_shap": [features[i] for i in order[:5]],
                })
            tiers = [a["evidence_tier"] for a in output["alerts"] if a["context"] == key]
            say(f"Step 5/5  Deletion test vs {args.random_trials} random rankings: "
                f"{tiers.count('SUPPORTED_FOR_THIS_ALERT')}/{len(tiers)} alerts SUPPORTED, "
                f"{tiers.count('REVIEW_REQUIRED')} REVIEW_REQUIRED")

    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(output, indent=1, default=json_value), encoding="utf-8")
    say(f"Done. Live results: {RESULT.relative_to(ROOT)}; models: {MODELS_OUT.relative_to(ROOT)}")
    say("Rebuild the page with: .venv\\Scripts\\python.exe demo\\build_demo.py")


if __name__ == "__main__":
    main()
