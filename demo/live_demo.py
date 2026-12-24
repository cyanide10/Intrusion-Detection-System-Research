"""Live demo: retrain the paper's detectors, run them, explain alerts.

Uses the project's own research code (TabularPreprocessor, make_model,
predictive_metrics, TreeSHAP/LIME helpers and the alert evidence gate) with the
paper's seed-42 settings from config_recent.yaml, on GeNIS2025 and Gotham2025.
Results are compared against the frozen paper outputs in outputs/recent2025 and
written to demo/data/live_results.json for the demo page. Nothing in
outputs/recent2025 is modified; fitted models go to outputs/live_demo/models/.

    .venv\\Scripts\\python.exe demo\\live_demo.py
    .venv\\Scripts\\python.exe demo\\live_demo.py --dataset GeNIS2025
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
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
                                   make_lime_explainer, make_model, predictive_metrics, sha256, stratified_indices)
from src.xai_ids.transparency import (_benchmark_context, _ranking_scores, evidence_decision,  # noqa: E402
                                      local_deletion_evidence)

FROZEN = ROOT / "outputs" / "recent2025"
MODELS_OUT = ROOT / "outputs" / "live_demo" / "models"
RESULT = ROOT / "demo" / "data" / "live_results.json"
K_VALUES = [1, 3, 5, 10]
FEED_ROWS = 400
LIME_BACKGROUND = 5000  # same cap as evaluate_explainer in the paper's benchmark
DATASETS = {
    "GeNIS2025": {"unit": "flow", "alerts": 8,
                  "fields": ["Proto", "Sport", "Dport", "Dur", "TotPkts", "TotBytes", "State"]},
    "Gotham2025": {"unit": "packet", "alerts": 12,
                   "fields": ["frame.protocols", "frame.len", "ip.ttl", "tcp.srcport", "tcp.dstport",
                              "tcp.flags", "udp.srcport", "udp.dstport"]},
}
IP_PROTOCOLS = {1: "icmp", 6: "tcp", 17: "udp", 47: "gre"}


def say(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def json_value(value):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if np.isfinite(value) else None
    return str(value)


def endpoint(dataset: str, row: pd.Series) -> dict:
    """Protocol and ports in one shape for both datasets."""
    if dataset == "GeNIS2025":
        values = {"proto": row.get("Proto"), "sport": row.get("Sport"), "dport": row.get("Dport")}
    else:
        number = row.get("ip.proto")
        proto = None if pd.isna(number) else IP_PROTOCOLS.get(int(number), f"ip {int(number)}")
        side = "udp" if pd.isna(row.get("tcp.srcport")) else "tcp"
        values = {"proto": proto, "sport": row.get(f"{side}.srcport"), "dport": row.get(f"{side}.dstport")}
    for key in ("sport", "dport"):
        port = pd.to_numeric(values[key], errors="coerce")
        values[key] = None if pd.isna(port) else int(port)
    values["proto"] = json_value(values["proto"])
    return values


def choose_alerts(frozen_shap: pd.DataFrame, actual: np.ndarray, predicted: np.ndarray, count: int, seed: int) -> list[int]:
    """Records the paper explained (round-robin over classes, attacks first), then mistakes.

    Mistakes are the paper's own explained errors plus one record from each of the
    detector's largest remaining confusions, so the demo also shows failures.
    """
    explained = frozen_shap.drop_duplicates("explanation_id")
    correct = explained[explained.correct.eq(1)]
    queues = {label: group.source_test_index.tolist() for label, group in correct.groupby("actual_class")}
    order = sorted(queues, key=lambda name: (name.lower() in ("benign", "normal"), name))
    picks: list[int] = []
    while len(picks) < count and any(queues.values()):
        for label in order:
            if queues[label] and len(picks) < count:
                picks.append(int(queues[label].pop(0)))
    mistakes = [int(i) for i in explained[explained.correct.eq(0)].source_test_index]
    covered = {(actual[i], predicted[i]) for i in mistakes}
    wrong = np.flatnonzero(actual != predicted)
    rng = np.random.default_rng(seed)
    for pair, _ in Counter(zip(actual[wrong], predicted[wrong])).most_common(3):
        if pair not in covered:
            mistakes.append(int(rng.choice([i for i in wrong if (actual[i], predicted[i]) == pair])))
    return list(dict.fromkeys(picks + mistakes))


def random_curve(model, row, predicted_index, baseline, trials, seed) -> list[float]:
    """Mean confidence drop at each k for the same random rankings the gate uses."""
    rng = np.random.default_rng(seed)
    rankings = [rng.permutation(len(row)) for _ in range(trials)]
    _, details = _ranking_scores(model, row, predicted_index, baseline, rankings, K_VALUES)
    return [float(np.mean([trial[k]["probability_drop"] for trial in details])) for k in range(len(K_VALUES))]


def run_dataset(dataset: str, config: dict, manifest: dict, random_trials: int) -> dict:
    prepared = ROOT / "data" / "prepared" / dataset
    seed, spec = int(config["seed"]), DATASETS[dataset]
    unit = spec["unit"] + "s"
    started_utc = datetime.now(timezone.utc).isoformat()

    # 1. Same data as the paper: prepared files must hash to the frozen manifest.
    say(f"===== {dataset} =====")
    say("Step 1/5  Checking prepared data against the paper's frozen manifest")
    data_check = {}
    for name, info in manifest["sources"][dataset]["prepared_files"].items():
        actual_hash = sha256(prepared / name)
        match = actual_hash == info["sha256"]
        data_check[name] = {"expected_sha256": info["sha256"], "actual_sha256": actual_hash, "match": match}
        say(f"          {name}: {'identical to paper input' if match else 'DIFFERENT from paper input'}")
    features = json.loads((prepared / "provenance.json").read_text(encoding="utf-8"))["features"]
    train = pd.read_parquet(prepared / "train.parquet")
    test = pd.read_parquet(prepared / "test.parquet")
    leaked = len(set(train.__group) & set(test.__group))
    say(f"          train={len(train):,} {unit} ({train.__group.nunique():,} connections), "
        f"test={len(test):,} {unit} ({test.__group.nunique():,} connections), shared connections={leaked}")

    preprocessor = TabularPreprocessor(features).fit(train)
    x_train, x_test = preprocessor.transform(train), preprocessor.transform(test)
    baseline = np.asarray(preprocessor.baseline_, dtype=float)
    output = {"generated_utc": started_utc, "seed": seed, "unit": spec["unit"], "random_trials": random_trials,
              "data_check": data_check,
              "split": {"train_rows": len(train), "test_rows": len(test), "train_connections": int(train.__group.nunique()),
                        "test_connections": int(test.__group.nunique()), "shared_connections": leaked,
                        "features": len(features), "label_counts_test": test.Label.value_counts().to_dict()},
              "models": {}, "alerts": [], "feed": []}

    for task in ("binary", "multiclass"):
        binary = task == "binary"
        train_labels = np.where(train.Label.str.lower() == "benign", "Normal", "Attack") if binary else train.Label.to_numpy()
        test_labels = np.where(test.Label.str.lower() == "benign", "Normal", "Attack") if binary else test.Label.to_numpy()
        encoder = LabelEncoder().fit(train_labels)
        y_train, y_test = encoder.transform(train_labels), encoder.transform(test_labels)
        classes = encoder.classes_.tolist()
        for model_name in ("random_forest", "xgboost"):
            key = f"{dataset}_{task}_{model_name}"
            frozen_context = FROZEN / "contexts" / f"{key}_{seed}"
            # 2. Train with the paper's hyperparameters and seed.
            say(f"Step 2/5  Training {model_name} ({task}) on {len(train):,} {unit} x {len(features)} features")
            model = make_model(model_name, config["models"], seed, len(classes))
            weights = compute_sample_weight("balanced", y_train) if model_name == "xgboost" else None
            started = time.perf_counter()
            model.fit(x_train, y_train, sample_weight=weights)
            train_seconds = time.perf_counter() - started
            artifact = MODELS_OUT / f"{key}.joblib"
            joblib.dump({"model": model, "preprocessor": preprocessor, "classes": classes, "dataset": dataset,
                         "task": task, "seed": seed}, artifact, compress=3)

            # 3. Run it on the held-out connections and compare to the paper.
            started = time.perf_counter()
            probabilities = model.predict_proba(x_test)
            predict_seconds = time.perf_counter() - started
            predicted = probabilities.argmax(axis=1)
            predicted_labels = np.asarray(classes, dtype=object)[predicted]
            metrics, per_class, confusion = predictive_metrics(y_test, predicted, probabilities, classes)
            metrics["macro_f1_supported_classes"] = f1_score(y_test, predicted, labels=np.unique(y_test), average="macro", zero_division=0)
            frozen = pd.read_csv(frozen_context / "predictive_metrics.csv").iloc[0]
            say(f"Step 3/5  Trained in {train_seconds:.1f}s, scored {len(test):,} {unit} in {predict_seconds*1000:.0f} ms "
                f"-> macro-F1 {metrics['macro_f1_supported_classes']:.4f} (paper: {frozen.macro_f1_supported_classes:.4f})")
            output["models"][key] = {
                "task": task, "model": model_name, "classes": classes, "train_seconds": train_seconds,
                "predict_ms": predict_seconds * 1000, "rows_per_second": len(test) / predict_seconds,
                "metrics": {k: float(v) for k, v in metrics.items()}, "per_class": per_class,
                "confusion": confusion.tolist(),
                "paper": {"macro_f1_supported_classes": float(frozen.macro_f1_supported_classes),
                          "accuracy": float(frozen.accuracy)},
                "artifact": artifact.relative_to(ROOT).as_posix(),
            }
            if not binary and model_name == "xgboost":
                rng = np.random.default_rng(seed)
                for i in rng.choice(len(test), size=min(FEED_ROWS, len(test)), replace=False):
                    output["feed"].append({"row": int(i), "actual": str(test_labels[i]), "predicted": str(predicted_labels[i]),
                                           "confidence": float(probabilities[i, predicted[i]]),
                                           **endpoint(dataset, test.iloc[i])})

            # 4. Explain selected alerts with TreeSHAP and LIME, then 5. test the explanations.
            frozen_shap = pd.read_csv(frozen_context / "TreeSHAP_attributions.csv")
            picks = choose_alerts(frozen_shap, test_labels, predicted_labels, spec["alerts"], seed)
            say(f"Step 4/5  Explaining {len(picks)} held-out {unit} with TreeSHAP and LIME")
            tree_explainer = shap.TreeExplainer(model)
            background = stratified_indices(model.predict(x_train), min(LIME_BACKGROUND, len(x_train)), seed)
            lime_explainer = make_lime_explainer(x_train[background], preprocessor, classes, seed)
            lime_samples = config["evaluation"]["lime_samples"]
            # Untimed first calls, as in the paper's latency measurement.
            tree_explainer(x_test[picks[:1]], check_additivity=False)
            explain_lime(lime_explainer, x_test[picks[0]], model.predict_proba, int(predicted[picks[0]]), len(features), lime_samples)
            global_context = _benchmark_context(FROZEN, dataset, task, model_name, seed)
            tiers = Counter()
            for index in picks:
                row, probs, predicted_index = x_test[index], probabilities[index], int(predicted[index])
                started = time.perf_counter()
                shap_vector = extract_shap_vector(tree_explainer(row.reshape(1, -1), check_additivity=False), predicted_index)
                shap_ms = (time.perf_counter() - started) * 1000
                started = time.perf_counter()
                lime_vector = explain_lime(lime_explainer, row, model.predict_proba, predicted_index, len(features), lime_samples)
                lime_ms = (time.perf_counter() - started) * 1000
                evidence = {name: local_deletion_evidence(model, row, vector, predicted_index, baseline, K_VALUES, random_trials, seed)
                            for name, vector in (("TreeSHAP", shap_vector), ("LIME", lime_vector))}
                tier, meaning = evidence_decision(global_context["global_random_control_passed"],
                                                  evidence["TreeSHAP"]["top_minus_random_lift"],
                                                  evidence["TreeSHAP"]["local_empirical_one_sided_p"])
                tiers[tier] += 1
                saved = frozen_shap[frozen_shap.source_test_index.eq(index)]
                saved = saved.reindex(saved.attribution.abs().sort_values(ascending=False).index)
                raw = test.iloc[index]

                def top(vector):
                    return [{"feature": features[i], "attribution": float(vector[i]), "value": json_value(raw[features[i]])}
                            for i in np.argsort(-np.abs(vector))[:10]]

                output["alerts"].append({
                    "context": key, "task": task, "model": model_name, "test_index": index,
                    "connection": str(raw["__group"]), "actual": str(test_labels[index]),
                    "predicted": str(predicted_labels[index]), "confidence": float(probs[predicted_index]),
                    "probabilities": {c: float(p) for c, p in zip(classes, probs)},
                    "flow": {c: json_value(raw[c]) for c in spec["fields"] if c in test},
                    "TreeSHAP": top(shap_vector), "LIME": top(lime_vector),
                    "latency_ms": {"TreeSHAP": shap_ms, "LIME": lime_ms},
                    "random_curve": random_curve(model, row, predicted_index, baseline, random_trials, seed),
                    "deletion": {name: {"top": [d["probability_drop"] for d in ev["top_masking_details"]],
                                        "bottom": [d["probability_drop"] for d in ev["bottom_masking_details"]],
                                        "top_flipped": [d["prediction_flipped"] for d in ev["top_masking_details"]],
                                        "top_score": ev["top_deletion_score"], "random_mean": ev["random_mean_deletion_score"],
                                        "random_p95": ev["random_p95_deletion_score"], "lift": ev["top_minus_random_lift"],
                                        "p": ev["local_empirical_one_sided_p"]} for name, ev in evidence.items()},
                    "evidence_tier": tier, "evidence_meaning": meaning,
                    "paper_top5_shap": saved.feature.head(5).tolist(),
                    "live_top5_shap": [item["feature"] for item in top(shap_vector)[:5]],
                })
            say(f"Step 5/5  Deletion test vs {random_trials} random rankings: "
                f"{tiers['SUPPORTED_FOR_THIS_ALERT']}/{len(picks)} alerts SUPPORTED, {tiers['REVIEW_REQUIRED']} REVIEW_REQUIRED")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=list(DATASETS), help="Run one dataset; the other keeps its last live result.")
    parser.add_argument("--random-trials", type=int, default=200, help="Random rankings per alert deletion test.")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "config_recent.yaml").read_text())
    manifest = json.loads((FROZEN / "run_manifest.json").read_text())
    MODELS_OUT.mkdir(parents=True, exist_ok=True)

    results = {}
    if RESULT.exists():
        results = json.loads(RESULT.read_text(encoding="utf-8")).get("datasets", {})
    ran = 0
    for dataset in ([args.dataset] if args.dataset else DATASETS):
        if not (ROOT / "data" / "prepared" / dataset / "test.parquet").exists():
            say(f"Skipping {dataset}: data/prepared/{dataset} is missing (see README.md, dataset preparation).")
            continue
        results[dataset] = run_dataset(dataset, config, manifest, args.random_trials)
        ran += 1
    if not ran:
        raise SystemExit("No prepared dataset found, nothing was run.")
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    payload = {"datasets": {name: results[name] for name in DATASETS if name in results}}
    RESULT.write_text(json.dumps(payload, indent=1, allow_nan=False), encoding="utf-8")
    say(f"Done. Live results: {RESULT.relative_to(ROOT)}; models: {MODELS_OUT.relative_to(ROOT)}")
    say("Rebuild the page with: .venv\\Scripts\\python.exe demo\\build_demo.py")


if __name__ == "__main__":
    main()
