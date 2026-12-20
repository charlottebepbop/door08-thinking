"""Generate README.md and VIDEO_PLAN.md. Every number comes from results/*.csv and results/runs.jsonl."""
import json, os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
runs = pd.DataFrame([json.loads(l) for l in open(os.path.join(R, "runs.jsonl"))])
P = pd.read_csv(os.path.join(R, "paired.csv"))
table = open(os.path.join(R, "results_table.md")).read()
S = runs.groupby(["dataset", "setting"]).agg(total=("total_s", "mean"), fit=("fit_s", "mean"), n=("seed", "count")).reset_index()
off_t = S[S.setting == "off"].set_index("dataset").total
on_t = S[S.setting == "think-micro"].set_index("dataset").total
fit_on = S[S.setting == "think-micro"].set_index("dataset").fit
seeds = int(runs.groupby(["dataset", "setting"]).seed.count().min())
n_clear = int((P.verdict != "no clear gain").sum())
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
best = P.loc[P.rel_error_reduction_pct.idxmax()]
worst = P.loc[P.rel_error_reduction_pct.idxmin()]
acc = runs[runs.task == "classification"].groupby(["dataset", "setting"]).accuracy.mean().unstack()

readme = f"""# When is TabPFN-4 Thinking worth it? Door 8 entry

## What it does

This repo measures what the Thinking switch of TabPFN-4 buys on three public datasets, and what it costs in time and tokens.
For each dataset it fits TabPFN-4 twice, once with Thinking off and once with Thinking on (effort "micro", the cheapest effort), on {seeds} different train/test splits.
Both settings see identical splits. It records the quality metric, the time of each phase and the API token usage, then draws a trade-off plot and a table.

Datasets (all public, downloaded without credentials):

- credit-g (OpenML 31): 1,000 rows, small, binary classification.
- bank-marketing (OpenML 1461): 5,000 train and 3,000 test rows sampled per split, imbalanced binary classification.
- California housing (scikit-learn download): 4,000 train and 2,000 test rows sampled per split, regression.

Main finding: on these three datasets Thinking cost {lo_mult:.1f}x to {hi_mult:.1f}x the runtime and gave no gain larger than the split-to-split noise. See the table and Limitations before drawing wider conclusions.

## How to run

One command, from this folder, with a TabPFN API token in the environment:

    export TABPFN_TOKEN=...   # your Prior Labs API token
    ./run.sh

The script creates a virtual environment, installs requirements, runs all fits (cached in results/runs.jsonl, so a rerun only does missing work), then writes results/results_table.md, results/pareto.png, README.md and VIDEO_PLAN.md.
Delete results/runs.jsonl to redo every run from scratch. In the recorded run the summed wall-clock time of all fits and predictions was {total_min:.1f} minutes. The {n_think} Thinking fits had a documented cap of {cap_sum:,} tokens in total, so check your remaining token budget first.

Environment variables: TABPFN_TOKEN (required). No other keys are used.

Model selection: model_path="v4_default" with thinking_mode=False (off) or thinking_mode=True, thinking_effort="micro" (on), via tabpfn-client 0.11.2 or later. The Thinking metric is roc_auc for the two classification sets and rmse for regression, so Thinking optimises the same number this repo reports.

## Results

Metrics are mean ± sample standard deviation over {seeds} splits. Time is wall-clock on the client and includes upload and queueing. Primary metric: ROC AUC (higher is better) for classification, RMSE (lower is better) for regression.

{table}
Plot: results/pareto.png (left: relative error reduction against runtime multiple, one dot per split; right: runtime per setting).

![trade-off](results/pareto.png)

Reading the numbers:

- Splits improved: {', '.join(f'{d} {imp[d]} of {seeds}' for d in dss)}.
- Largest mean relative error reduction: {best.dataset}, {best.rel_error_reduction_pct:+.2f}%, at {best.runtime_multiple:.1f}x runtime. Smallest: {worst.dataset}, {worst.rel_error_reduction_pct:+.2f}%, at {worst.runtime_multiple:.1f}x runtime.
- Mean accuracy at a 0.5 threshold, off then on: {', '.join(f'{d} {acc.loc[d, "off"]:.4f} then {acc.loc[d, "think-micro"]:.4f}' for d in acc.index)}. Thinking targeted ROC AUC, so accuracy was not tuned.
- Datasets where the verdict says "gain larger than split noise": {n_clear} of {len(P)}.

## Rule of thumb (only what these runs support)

Leave Thinking off by default on small tabular data with independent rows, like the three above. Here it multiplied the runtime by {lo_mult:.1f}x to {hi_mult:.1f}x, and the change in the target metric stayed inside the spread you get from re-splitting the data. Turn it on only after a held-out comparison on your own data shows a gain larger than that spread.

Cases where Thinking did not help: bank-marketing (relative error reduction {rel['bank-marketing']:+.2f}%), credit-g (gain on {imp['credit-g']} of {seeds} splits, accuracy went from {acc.loc['credit-g','off']:.4f} to {acc.loc['credit-g','think-micro']:.4f}), and California housing (gain on {imp['california-housing']} of {seeds} splits, and the gain is far below the split spread with Thinking off).

The Prior Labs documentation says Thinking is strongest on data with more than 100,000 rows and on grouped or time-ordered data. These runs did not test such data, so they neither confirm nor contradict it.

## Limitations

- Small samples: {seeds} splits per dataset and setting. The "gain larger than split noise" check requires every split to improve and the mean gain to exceed the standard deviation with Thinking off. It is a screen. It does not test significance.
- Only effort "micro" was run. The micro fits finished in {fit_on.min():.0f} to {fit_on.max():.0f} seconds of fit time, well below the 5 minute micro budget. The documentation says a fit that finishes before its limit is unlikely to improve with more effort. I did not test higher efforts here.
- Datasets are 1,000 to 6,000 rows with independent rows: no groups and no time column. I did not test the kinds of data where the documentation expects the largest gains.
- Token cost: the usage endpoint reports account-wide totals, and other jobs used the same account while these runs went. The last column of the table is the lowest account-wide change seen over the splits of one dataset and setting. It is an upper bound on the charge for one run, and the real charge may be lower. The column before it gives the documented cap for a micro fit and the predict estimate. The exact per-request charge is visible on the Prior Labs Usage page. Tokens are not converted to money, since this repo did not use a price per token.
- The first credit-g Thinking prediction took longer than the later ones, which shows up as a large spread in its predict time. I kept it as recorded.
- Runtime includes network and queue time on my connection, so absolute seconds will vary elsewhere. The ratio should carry over better than the seconds.
- Accuracy uses a fixed 0.5 threshold. The imbalanced bank-marketing set has a minority class near 12%, so accuracy is a weak measure there and ROC AUC is the primary metric.

## Files

- datasets.py: dataset loading and splits.
- run_experiments.py: runs and caches every fit.
- analyze.py: table and plots.
- build_docs.py: regenerates this README and VIDEO_PLAN.md from the results files.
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
| 1:30 to 1:45 | Results table, paired rows. Highlight the verdict column. | Credit-g improved on {imp['credit-g']} of {seeds} splits. Bank marketing improved on {imp['bank-marketing']} of {seeds}. California housing improved on {imp['california-housing']} of {seeds}. None of the gains was larger than the noise between splits. |
| 1:45 to 2:00 | Rule of thumb section of the README. End card with the repo link. | My rule of thumb: leave Thinking off on small tabular data, and switch it on only when a held-out test on your data shows a gain. The docs expect bigger wins on large and time-ordered data. I did not test that, and it is the next step. |

Notes for recording:

- Do not show the TABPFN_TOKEN value or any terminal history that contains it.
- Say "relative error reduction" once, then use "gain".
- Keep the claim to what the table shows: no clear gain on these three datasets.
"""
open(os.path.join(HERE, "VIDEO_PLAN.md"), "w").write(vo)
print("docs written")
