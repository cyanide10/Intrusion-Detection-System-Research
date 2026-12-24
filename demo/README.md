# Demo: train it, run it, explain it, test the explanation

`IDS_XAI_Demo.html` is a single offline page (no internet needed) that walks an
audience through the research in four parts. Open it in any browser; press
**◐ Theme** for dark mode on a projector if needed.

## Files

| File | What it does |
|---|---|
| `live_demo.py` | Retrains the paper's four GeNIS detectors (seed 42, `config_recent.yaml` settings) with the project's own code, scores the held-out connections, explains 8 flows per detector with TreeSHAP and LIME, and runs the per-alert deletion test against 200 random rankings. Compares every metric with the frozen paper result. Writes `data/live_results.json` and models to `outputs/live_demo/models/`. Never touches `outputs/recent2025/`. |
| `extract_research_results.py` | Pulls the numbers the page shows from the frozen study in `outputs/recent2025/`. |
| `build_demo.py` | Runs the extractor and embeds both JSON files into `template.html` → `IDS_XAI_Demo.html`. |

## Run it before the presentation

```powershell
.\.venv\Scripts\python.exe demo\live_demo.py
.\.venv\Scripts\python.exe demo\build_demo.py
start demo\IDS_XAI_Demo.html
```

`live_demo.py` needs `data/prepared/GeNIS2025/` (see the main README:
download → `prepare_recent_datasets.py --datasets GeNIS2025`). It takes about
a minute; running it live in front of the audience works well. Without a live
run, the page still works from the paper's saved results.

## Suggested 8–10 minute script

1. **Problem (30 s).** ML detectors are accurate but opaque. An analyst needs
   to know *why* an alert fired, and whether that "why" is real.
2. **Pipeline (1 min).** Click through the seven steps; stress the
   connection-group split (no connection in both train and test).
3. **Part 1 · Train & run (2 min).** Run `live_demo.py` in a terminal, or show
   its log. On the page: data hashes identical to the paper, 0 shared
   connections, live macro-F1 next to the paper's value with "✔ reproduced",
   the confusion matrix, then press **▶ Start replay** to show the detector
   labelling held-out flows.
4. **Part 2 · Explain an alert (3 min).** Pick an attack flow (e.g. brute force
   or DoS). Read the prediction → compare TreeSHAP and LIME bars → the deletion
   curve: masking TreeSHAP's top features drops confidence far more than
   random masking, LIME's less so → the evidence tier card. Switch to a
   misclassified record or a Gotham detector to show **Review required**: the
   gate is not a rubber stamp.
5. **Part 3 · Study results (2 min).** The dot plot: all 24 intervals right of
   zero (TreeSHAP > LIME everywhere). Pass grid 24/24 vs 20/24. F1 chart:
   GeNIS is easy (even a depth-5 tree gets 0.99), Gotham multiclass is not.
   Masking reference chart: results depend on what "removing" a feature means.
6. **Part 4 · Link to paper + limits (1 min).** The claim table maps each
   manuscript claim to the demo section and the evidence file.
