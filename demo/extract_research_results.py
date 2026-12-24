"""Collect the frozen research evidence the demo page displays.

Reads only saved outputs under outputs/recent2025 (no data or models needed)
and writes demo/data/research_results.json. Every number shown in the
"Research replay" and "Study results" sections of the demo comes from here.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "recent2025"
OUT = ROOT / "demo" / "data" / "research_results.json"
TOP_N = 10
RECORDS_PER_CONTEXT = 8


def records(rows):
    return json.loads(rows.to_json(orient="records"))


def context_alerts(context: Path) -> list[dict]:
    shap_frame = pd.read_csv(context / "TreeSHAP_attributions.csv")
    lime_frame = pd.read_csv(context / "LIME_attributions.csv")
    fidelity = pd.read_csv(context / "fidelity.csv", float_precision="round_trip")
    meta = shap_frame.drop_duplicates("explanation_id")[
        ["explanation_id", "source_test_index", "actual_class", "predicted_class", "correct", "confidence"]
    ]
    # Same deterministic pick each build: every error case first, then
    # round-robin across actual classes so the menu shows each label.
    errors = meta[meta.correct.eq(0)]
    chosen = list(errors.explanation_id[:3])
    by_class = {label: list(group.explanation_id) for label, group in meta[meta.correct.eq(1)].groupby("actual_class")}
    while len(chosen) < RECORDS_PER_CONTEXT and any(by_class.values()):
        for label in sorted(by_class, key=lambda name: (name.lower() in ("benign", "normal"), name)):
            if by_class[label] and len(chosen) < RECORDS_PER_CONTEXT:
                chosen.append(by_class[label].pop(0))
    alerts = []
    for explanation_id in chosen:
        row = meta[meta.explanation_id.eq(explanation_id)].iloc[0]
        item = {
            "explanation_id": int(explanation_id),
            "test_index": int(row.source_test_index),
            "actual": str(row.actual_class),
            "predicted": str(row.predicted_class),
            "correct": bool(row.correct),
            "confidence": float(row.confidence),
            "explanations": {},
            "deletion": {},
        }
        for name, frame in (("TreeSHAP", shap_frame), ("LIME", lime_frame)):
            values = frame[frame.explanation_id.eq(explanation_id)]
            values = values.reindex(values.attribution.abs().sort_values(ascending=False).index).head(TOP_N)
            item["explanations"][name] = [
                {"feature": str(f), "attribution": float(a)} for f, a in zip(values.feature, values.attribution)
            ]
            drops = fidelity[fidelity.explainer.eq(name) & fidelity.explanation_id.eq(explanation_id)]
            item["deletion"][name] = {
                control: {str(int(k)): float(v) for k, v in group.groupby("k").probability_drop.mean().items()}
                for control, group in drops.groupby("control")
            }
            item["connection_group_present"] = bool(len(drops))
        alerts.append(item)
    return alerts


def main() -> None:
    summary = json.loads((RESULTS / "summary.json").read_text())
    predictive = pd.read_csv(RESULTS / "predictive_metrics.csv")
    explanation = pd.read_csv(RESULTS / "explanation_summary.csv")
    paired = pd.read_csv(RESULTS / "paired_comparisons.csv")
    controls = pd.read_csv(RESULTS / "fidelity_control_tests.csv")
    baselines = pd.read_csv(RESULTS / "predictive_baselines.csv")
    confusion = pd.read_csv(RESULTS / "confusion_matrices.csv")
    per_class = pd.read_csv(RESULTS / "per_class_metrics.csv")
    masking = pd.read_csv(RESULTS / "extended" / "masking_baseline_ablation.csv")

    predictive_summary = (
        predictive.groupby(["dataset", "task", "model"])
        .agg(macro_f1=("macro_f1_supported_classes", "mean"), macro_f1_std=("macro_f1_supported_classes", "std"),
             accuracy=("accuracy", "mean"), training_seconds=("training_seconds", "mean"),
             train_rows=("train_rows", "first"), test_rows=("test_rows", "first"), features=("feature_count", "first"),
             fits=("seed", "count"))
        .reset_index()
    )
    seed42 = predictive[predictive.seed.eq(42)]

    contexts = {}
    for dataset in ("GeNIS2025", "Gotham2025"):
        for task in ("binary", "multiclass"):
            for model in ("random_forest", "xgboost"):
                key = f"{dataset}_{task}_{model}"
                folder = RESULTS / "contexts" / f"{key}_42"
                sel = lambda t: t[t.dataset.eq(dataset) & t.task.eq(task) & t.model.eq(model)]
                ctrl = sel(controls)
                ctrl = ctrl[ctrl.model_seed.eq(42) & ctrl.explainer.eq("TreeSHAP")].iloc[0]
                passed = bool(ctrl.holm_adjusted_p_all_contexts < 0.05 and ctrl.ci_low > 0)
                cm = sel(confusion)
                classes = list(dict.fromkeys(cm.actual_class))
                contexts[key] = {
                    "dataset": dataset, "task": task, "model": model,
                    "metrics_seed42": records(sel(seed42))[0],
                    "classes": classes,
                    "confusion": [[int(cm[(cm.actual_class == a) & (cm.predicted_class == p)]["count"].sum()) for p in classes] for a in classes],
                    "per_class": records(sel(per_class[per_class.seed.eq(42)])[["class", "precision", "recall", "f1", "support"]]),
                    "explanation_summary": records(sel(explanation[explanation.model_seed.eq(42)])),
                    "shap_control_passed": passed,
                    "shap_control": {"lift": float(ctrl.mean_lift_top_minus_random), "ci": [float(ctrl.ci_low), float(ctrl.ci_high)],
                                     "holm_p": float(ctrl.holm_adjusted_p_all_contexts), "groups": int(ctrl.n_pairs)},
                    "masking_reference": {str(k): float(v) for k, v in sel(masking).groupby("baseline").deletion_score.mean().items()},
                    "alerts": context_alerts(folder),
                }

    data = {
        "generated_from": "outputs/recent2025 (frozen primary study)",
        "sources": {name: {k: info[k] for k in ("source_rows", "sampled_rows", "feature_count", "train_rows", "test_rows",
                                                "training_groups", "testing_groups", "overlapping_groups", "test_labels", "training_labels")}
                    for name, info in summary["sources"].items()},
        "predictive_summary": records(predictive_summary),
        "baselines": records(baselines[["dataset", "task", "model", "macro_f1_supported_classes"]]),
        "explanation_summary": records(explanation),
        "paired": records(paired[["dataset", "task", "model", "model_seed", "n_pairs", "mean_difference_shap_minus_lime",
                                  "ci_low", "ci_high", "holm_adjusted_p_all_contexts"]]),
        "controls": records(controls[["dataset", "task", "model", "explainer", "model_seed", "n_pairs",
                                      "mean_lift_top_minus_random", "ci_low", "ci_high", "holm_adjusted_p_all_contexts"]]),
        "contexts": contexts,
    }
    pass_rule = lambda t: (t.ci_low > 0) & (t.holm_adjusted_p_all_contexts < 0.05)
    data["headline"] = {
        "predictive_fits": int(len(predictive)),
        "paired_contexts": int(len(paired)),
        "shap_beats_lime": int(pass_rule(paired).sum()),
        "shap_controls_passed": int(pass_rule(controls[controls.explainer.eq("TreeSHAP")]).sum()),
        "lime_controls_passed": int(pass_rule(controls[controls.explainer.eq("LIME")]).sum()),
        "diff_min": float(paired.mean_difference_shap_minus_lime.min()),
        "diff_max": float(paired.mean_difference_shap_minus_lime.max()),
        "shap_latency_ms": float(explanation[explanation.explainer.eq("TreeSHAP")].latency_median_ms.median()),
        "lime_latency_ms": float(explanation[explanation.explainer.eq("LIME")].latency_median_ms.median()),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1, allow_nan=False, default=lambda v: None), encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size/1024:.0f} KB); headline: {data['headline']}")


if __name__ == "__main__":
    main()
