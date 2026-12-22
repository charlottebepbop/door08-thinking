"""Generate README.md and VIDEO_PLAN.md. Every number comes from results/*.csv and results/runs.jsonl."""
import json, os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
from checks import load_runs
runs = load_runs(os.path.join(R, "runs.jsonl"))
P = pd.read_csv(os.path.join(R, "paired.csv"))
table = open(os.path.join(R, "results_table.md")).read()
S = runs.groupby(["dataset", "setting"]).agg(total=("total_s", "mean"), fit=("fit_s", "mean"), n=("seed", "count")).reset_index()
off_t = S[S.setting == "off"].set_index("dataset").total
on_t = S[S.setting == "think-micro"].set_index("dataset").total
fit_on = S[S.setting == "think-micro"].set_index("dataset").fit
seeds = int(runs.groupby(["dataset", "setting"]).seed.count().min())
total_min = runs.total_s.sum() / 60
n_think = int((runs.setting != "off").sum())
cap_sum = int(runs[runs.setting != "off"].est_fit_cap_tokens.sum())
import numpy as np
rels = []
for ds, g in runs.groupby("dataset"):
    off = g[g.setting == "off"].set_index("seed"); on = g[g.setting == "think-micro"].set_index("seed")
    pm = "roc_auc" if g.task.iloc[0] == "classification" else "rmse"
    for s in off.index:
        d = on.loc[s, pm] - off.loc[s, pm]
        e = off.loc[s, pm] if pm == "rmse" else 1 - off.loc[s, pm]
        rels.append(100 * (-d if pm == "rmse" else d) / e)
rel_lo, rel_hi = min(rels), max(rels)
mult = P.set_index("dataset").runtime_multiple
rel = P.set_index("dataset").rel_error_reduction_pct
imp = P.set_index("dataset").seeds_improved
dss = list(P.dataset)
lo_mult, hi_mult = P.runtime_multiple.min(), P.runtime_multiple.max()
n_imp = int(P.seeds_improved.sum()); n_cells = int(P.seeds.sum())
mean_rel = P.rel_error_reduction_pct.mean()
bank_d = P.set_index('dataset').mean_improvement['bank-marketing']
min_tok = runs.groupby(['dataset','setting']).tokens_used_delta.min()
best = P.loc[P.rel_error_reduction_pct.idxmax()]
worst = P.loc[P.rel_error_reduction_pct.idxmin()]
acc = runs[runs.task == "classification"].groupby(["dataset", "setting"]).accuracy.mean().unstack()

readme = f"""# When is TabPFN-4 Thinking worth it? Door 8 entry

A small-data stress test of the TabPFN-4 Thinking switch. Three public datasets, {seeds} paired splits each, Thinking off against Thinking on (effort "micro").

## What it does

For each dataset it fits TabPFN-4 twice, once with Thinking off and once with Thinking on, on {seeds} different train/test splits.
Both settings see identical splits. It records the quality metric, the time of each phase and the API token usage, then draws a trade-off plot and a table.

Datasets (all public, downloaded without credentials). Rows per split range from 1,000 to 8,000:

- credit-g (OpenML 31): 1,000 rows (700 train, 300 test), binary classification.
- bank-marketing (OpenML 1461): 8,000 rows per split (5,000 train, 3,000 test), imbalanced binary classification. Feature V12 is call duration, which is only known after the call ends. It leaks the target, and I kept it, as the OpenML version ships it. Treat absolute AUC on this set as optimistic.
- California housing (scikit-learn download): 6,000 rows per split (4,000 train, 2,000 test), regression. Rows are block groups with spatial dependence, so random splits put close neighbours in train and test.

Main finding: Thinking improved {n_imp} of {n_cells} paired splits. The mean relative error reduction per dataset stayed under 1% ({', '.join(f'{d} {rel[d]:+.3f}%' for d in dss)}). California housing improved on all {imp['california-housing']} splits. The runtime cost was {lo_mult:.1f}x to {hi_mult:.1f}x. See the table and Limitations before drawing wider conclusions.

## Reproduce

### Offline, zero API calls (start here)

The raw runs are saved in results/runs.jsonl. Rebuilding the table, plot and docs from them needs no token and makes no API call:

    python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
    python analyze.py && python build_docs.py

Both scripts check that results/runs.jsonl holds exactly the 18 expected runs (3 datasets x 2 settings x 3 splits), each once. They exit with an error if a run is missing or duplicated.

### Full rerun (spends API tokens)

    export TABPFN_TOKEN=...   # your Prior Labs API token
    ./run.sh

The script runs all fits (cached in results/runs.jsonl, so a rerun only does missing work), then rebuilds the outputs. Delete results/runs.jsonl to redo every run. In the recorded run the summed wall-clock time of all fits and predictions was {total_min:.1f} minutes. The {n_think} Thinking fits had a documented cap of {cap_sum:,} tokens in total, so check your token budget first.

Environment variables: TABPFN_TOKEN (required for a full rerun only). No other keys are used.

Model selection: model_path="v4_default" with thinking_mode=False (off) or thinking_mode=True, thinking_effort="micro" (on), via tabpfn-client 0.11.2 or later. The Thinking metric is roc_auc for the two classification sets and rmse for regression, so Thinking optimises the same number this repo reports.

## Results

Metrics are mean ± sample standard deviation over {seeds} splits. Time is wall-clock on the client and includes upload and queueing. Primary metric: ROC AUC (higher is better) for classification, RMSE (lower is better) for regression.

Relative error reduction is the improvement divided by the error with Thinking off. Error is 1 - ROC AUC for classification and RMSE for regression.

{table}
Plot: results/pareto.png (left: relative error reduction against runtime multiple, one dot per split; right: runtime per setting).

![trade-off](results/pareto.png)

Reading the numbers:

- Splits improved: {', '.join(f'{d} {imp[d]} of {seeds}' for d in dss)}.
- Noise is measured as the standard deviation of the paired improvement (Thinking minus off on the same split), not the spread of the off scores.
- bank-marketing mean AUC change: {bank_d:+.6f}. That is effectively zero.
- Largest mean relative error reduction: {best.dataset}, {best.rel_error_reduction_pct:+.3f}%, at {best.runtime_multiple:.1f}x runtime. Smallest: {worst.dataset}, {worst.rel_error_reduction_pct:+.3f}%, at {worst.runtime_multiple:.1f}x runtime.
- Mean accuracy at a 0.5 threshold, off then on: {', '.join(f'{d} {acc.loc[d, "off"]:.4f} then {acc.loc[d, "think-micro"]:.4f}' for d in acc.index)}. Thinking targeted ROC AUC, so accuracy was not tuned.

## Rule of thumb (only what these runs support)

On small tabular data like these three sets, Thinking at micro effort gave small gains for a large time cost. It improved {n_imp} of {n_cells} splits, every mean relative gain was under 1%, and runtime rose {lo_mult:.1f}x to {hi_mult:.1f}x. Turn it on when a held-out comparison on your own data shows a gain worth that time.

The Prior Labs documentation says Thinking is strongest on data with more than 100,000 rows and on grouped or time-ordered data. These runs did not test that regime, so they neither confirm nor contradict it.

## Limitations

- Small samples: {seeds} splits per dataset. The paired improvement SD is descriptive. There is no significance test.
- Only effort "micro" was run. The micro fits finished in {fit_on.min():.0f} to {fit_on.max():.0f} seconds of fit time, well below the 5 minute micro budget. I did not test higher efforts.
- Datasets have 1,000 to 8,000 rows per split, no groups and no time column. bank-marketing keeps the V12 call-duration leak. California housing has spatial dependence. The regimes where the documentation expects the largest gains were not tested.
- Sequential execution: all Thinking-off runs went first, then all Thinking-on runs. Server load and network conditions could differ between the two blocks, which may bias the runtime ratio.
- Amortization: each run is one fit and one predict. A Thinking fit reused for many predictions would spread its fit time and cost, so the runtime multiple here is the worst case for a single prediction batch.
- Token cost: the table shows the documented micro fit cap ({cap_sum // n_think:,} tokens per Thinking fit) and the predict estimate. Thinking predict estimates are unverified, because the recorded run priced them with operation="predict". run_experiments.py now uses "thinking_predict" for future runs. The exact per-request charge is on the Prior Labs Usage page. Tokens are not converted to money.
- Account-wide usage deltas are contaminated. Other jobs shared the account during these runs, so the usage endpoint deltas are not per-run charges. Footnote only: the lowest delta seen per Thinking cell was {', '.join(f'{d} {int(min_tok[(d, "think-micro")]):,}' for d in dss)} tokens.
- The first credit-g Thinking prediction took longer than the later ones, which shows up as a large spread in its predict time. I kept it as recorded.
- Runtime includes network and queue time on my connection, so absolute seconds will vary elsewhere. The ratio should carry over better than the seconds.
- Accuracy uses a fixed 0.5 threshold. bank-marketing has a minority class near 12%, so ROC AUC is the primary metric there.

## Files

- datasets.py: dataset loading and splits.
- run_experiments.py: runs and caches every fit (spends API tokens).
- checks.py: the 18-run key guard used by analyze.py and build_docs.py.
- analyze.py: table and plots, offline.
- build_docs.py: regenerates this README and VIDEO_PLAN.md from the results files, offline.
- results/runs.jsonl: raw per-run records. results/summary.csv, results/paired.csv, results/results_table.md, results/pareto.png: derived.
"""
open(os.path.join(HERE, "README.md"), "w").write(readme)

vo = f"""# Video plan, about 2 minutes

Voiceover uses plain short sentences. Numbers come from results/results_table.md and results/paired.csv.

| Time | On screen | Voiceover |
|---|---|---|
| 0:00 to 0:15 | Title card: "Thinking on or off?" Then the Prior elves message from Door 8. | Elf Marzipan has a question. When is it worth switching TabPFN-4 Thinking on? I ran a test to find out. |
| 0:15 to 0:40 | README section "What it does" with the dataset list. Terminal showing ./run.sh start. | I used three public datasets of different types. Each ran with Thinking off and on, on {seeds} identical splits. For every run I recorded the score and what it cost. |
| 0:40 to 1:10 | Right half of results/pareto.png (runtime bars), then the results table runtime columns. | Thinking off takes {off_t.min():.1f} to {off_t.max():.1f} seconds per run. Thinking on takes {on_t.min():.0f} to {on_t.max():.0f} seconds. That is {lo_mult:.1f} to {hi_mult:.1f} times longer. |
| 1:10 to 1:30 | Left half of results/pareto.png. Point at the spread of the dots. | Now the gain. On the plot, a dot above zero means a lower error with Thinking. Across all splits, the change runs from {rel_lo:+.2f} to {rel_hi:+.2f} percent. |
| 1:30 to 1:45 | Results table, paired rows. Point at the splits improved column. | Credit-g improved on {imp['credit-g']} of {seeds} splits. Bank marketing improved on {imp['bank-marketing']} of {seeds}. California housing improved on {imp['california-housing']} of {seeds}. Every mean gain was under one percent of the error. |
| 1:45 to 2:00 | Rule of thumb section of the README. End card with the repo link. | My rule of thumb: on small data, Thinking bought little for the time, and switch it on only when a held-out test on your data shows a gain. The docs expect bigger wins on large and time-ordered data. I did not test that, and it is the next step. |

Notes for recording:

- Do not show the TABPFN_TOKEN value or any terminal history that contains it.
- Say "relative error reduction" once, then use "gain".
- Keep the claim to what the table shows: {n_imp} of {n_cells} splits improved, mean relative gain under 1%, at {lo_mult:.1f}x to {hi_mult:.1f}x runtime.
"""
open(os.path.join(HERE, "VIDEO_PLAN.md"), "w").write(vo)
print("docs written")
