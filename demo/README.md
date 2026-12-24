# Demo: train it, run it, explain it, test the explanation

`IDS_XAI_Demo.html` is a single offline page (no internet needed) that walks an
audience through the research in four parts. Open it in any browser; press
**◐ Theme** for dark mode on a projector if needed.

## Files

| File | What it does |
|---|---|
| `live_demo.py` | Retrains the paper's eight detectors, four each on GeNIS and Gotham (seed 42, `config_recent.yaml` settings), with the project's own code, scores the held-out connections, explains 8–15 records per detector with TreeSHAP and LIME (including some the model got wrong), and runs the per-alert deletion test against 200 random rankings. Compares every metric with the frozen paper result. Writes `data/live_results.json` and models to `outputs/live_demo/models/`. Never touches `outputs/recent2025/`. |
| `extract_research_results.py` | Pulls the numbers the page shows from the frozen study in `outputs/recent2025/`. |
| `build_demo.py` | Runs the extractor and embeds both JSON files into `template.html` → `IDS_XAI_Demo.html`. If Node is installed, it refuses to write a page whose script has a syntax error. |

## Run it before the presentation

```powershell
.\.venv\Scripts\python.exe demo\live_demo.py
.\.venv\Scripts\python.exe demo\build_demo.py
start demo\IDS_XAI_Demo.html
```

Both datasets together take under a minute. On stage, `--dataset GeNIS2025` or
`--dataset Gotham2025` runs just one (about 20 seconds) and keeps the other's
last result. Without a live run, the page still works from the paper's saved
results.

`live_demo.py` needs prepared data and skips a dataset that is missing. See the
main README for the commands. Rough sizes and times on the demo laptop:

| Dataset | Download | Unpacked | Preparation |
|---|---|---|---|
| GeNIS | 492 MB | stays zipped | a few minutes |
| Gotham | 466 MB of a 23.8 GB archive | about 7 GB | about 6 minutes |

Zenodo limits download speed; if a script stops with HTTP 429, wait a little and
run it again.

## Suggested 8–10 minute script

1. **Problem (30 s).** ML detectors are accurate but opaque. An analyst needs
   to know *why* an alert fired, and whether that "why" is real.
2. **Pipeline (1 min).** Click through the seven steps; stress the
   connection-group split (no connection in both train and test).
3. **Part 1 · Train & run (2 min).** Run `live_demo.py` in a terminal, or show
   its log. On the page: data hashes identical to the paper, 0 shared
   connections, live macro-F1 next to the paper's value with "✔ same". Then
   switch to **Gotham**: the model separates attack from normal almost
   perfectly but struggles to name some attacks. XGBoost never identifies
   Mirai C&C traffic, confusing it with generic C&C and TCP scans. Press
   **▶ Start replay**; mistakes show in red.
4. **Part 2 · Explain an alert (3 min).** Pick an attack flow (e.g. brute force
   or DoS). Read the prediction → compare TreeSHAP and LIME bars → the deletion
   curve: masking TreeSHAP's top features drops confidence far more than
   random masking, LIME's less so → the verdict card. Switch to a
   Gotham binary detector to show **Review required**: the gate is not a rubber
   stamp.
5. **Part 3 · Study results (2 min).** The dot plot: all 24 intervals right of
   zero (TreeSHAP > LIME everywhere). Pass grid 24/24 vs 20/24. F1 chart:
   GeNIS is easy (even a depth-5 tree gets 0.99), Gotham multiclass is not.
   Masking reference chart: results depend on what "removing" a feature means.
6. **Part 4 · Link to paper + limits (1 min).** The claim table maps each
   manuscript claim to the demo section and the evidence file.

## Likely question: "24/24 contexts pass, so why do so many Gotham alerts need review?"

They are two different tests. The study asks whether TreeSHAP beats random
features *on average* across connections; it does in 24/24 contexts, and in the
live run it beats the random average for all 55 Gotham alerts. The per-alert
gate is stricter: one alert must beat about 95% of 200 random rankings. Gotham
has only 13 features, so masking 10 of them hides 77% of the record and random
picks often do nearly as well (GeNIS has 69 features, so 10 is only 14%).
"Review required" means the evidence for that one explanation is not strong
enough, not that the detection is wrong.
