# When is TabPFN-4 Thinking worth it? Door 8 entry

## What it does

This repo measures what the Thinking switch of TabPFN-4 buys on three public datasets, and what it costs in time and tokens.
For each dataset it fits TabPFN-4 twice, once with Thinking off and once with Thinking on (effort "micro", the cheapest effort), on 3 different train/test splits.
Both settings see identical splits. It records the quality metric, the time of each phase and the API token usage, then draws a trade-off plot and a table.

Datasets (all public, downloaded without credentials):

- credit-g (OpenML 31): 1,000 rows, small, binary classification.
- bank-marketing (OpenML 1461): 5,000 train and 3,000 test rows sampled per split, imbalanced binary classification.
- California housing (scikit-learn download): 4,000 train and 2,000 test rows sampled per split, regression.

Main finding: on these three datasets Thinking cost 17.5x to 46.3x the runtime and gave no gain larger than the split-to-split noise. See the table and Limitations before drawing wider conclusions.

## How to run

One command, from this folder, with a TabPFN API token in the environment:

    export TABPFN_TOKEN=...   # your Prior Labs API token
    ./run.sh

The script creates a virtual environment, installs requirements, runs all fits (cached in results/runs.jsonl, so a rerun only does missing work), then writes results/results_table.md, results/pareto.png, README.md and VIDEO_PLAN.md.
Delete results/runs.jsonl to redo every run from scratch. In the recorded run the summed wall-clock time of all fits and predictions was 11.2 minutes. The 9 Thinking fits had a documented cap of 2,224,800 tokens in total, so check your remaining token budget first.

Environment variables: TABPFN_TOKEN (required). No other keys are used.

Model selection: model_path="v4_default" with thinking_mode=False (off) or thinking_mode=True, thinking_effort="micro" (on), via tabpfn-client 0.11.2 or later. The Thinking metric is roc_auc for the two classification sets and rmse for regression, so Thinking optimises the same number this repo reports.

## Results

Metrics are mean ± sample standard deviation over 3 splits. Time is wall-clock on the client and includes upload and queueing. Primary metric: ROC AUC (higher is better) for classification, RMSE (lower is better) for regression.

| Dataset | Setting | Train/test rows | Primary metric (mean ± sd) | Accuracy or R2 | Fit s | Predict s | Total s | Est. tokens (cap or predict) | Lowest account-wide token delta |
|---|---|---|---|---|---|---|---|---|---|
| credit-g | off | 700/300 | roc_auc 0.8099 ± 0.0045 | 0.7744 ± 0.0171 | 1.3 ± 0.2 | 0.8 ± 0.5 | 2.2 ± 0.4 | predict 12,000 | 12,000 |
| credit-g | think-micro | 700/300 | roc_auc 0.8115 ± 0.0067 | 0.7678 ± 0.0164 | 29.4 ± 0.3 | 7.7 ± 6.9 | 37.1 ± 7.2 | fit cap 247,200 + predict 12,000 | 29,054 |
| bank-marketing | off | 5000/3000 | roc_auc 0.9424 ± 0.0072 | 0.9144 ± 0.0068 | 1.4 ± 0.0 | 0.8 ± 0.0 | 2.3 ± 0.1 | predict 12,000 | 12,000 |
| bank-marketing | think-micro | 5000/3000 | roc_auc 0.9424 ± 0.0073 | 0.9120 ± 0.0072 | 99.8 ± 0.0 | 5.9 ± 0.7 | 105.7 ± 0.7 | fit cap 247,200 + predict 12,000 | 70,054 |
| california-housing | off | 4000/2000 | rmse 0.3932 ± 0.0282 | 0.8796 ± 0.0195 | 1.3 ± 0.0 | 0.6 ± 0.0 | 1.9 ± 0.0 | predict 12,000 | 12,000 |
| california-housing | think-micro | 4000/2000 | rmse 0.3916 ± 0.0277 | 0.8807 ± 0.0190 | 69.5 ± 0.1 | 5.4 ± 0.2 | 74.9 ± 0.2 | fit cap 247,200 + predict 12,000 | 56,389 |

| Dataset | Thinking setting | Metric | Mean improvement vs off | Seeds improved | Off seed sd | Rel. error reduction % | Runtime multiple | Verdict |
|---|---|---|---|---|---|---|---|---|
| credit-g | think-micro | roc_auc | +0.0017 | 2/3 | 0.0045 | +0.90 | 17.5x | no clear gain |
| bank-marketing | think-micro | roc_auc | -0.0000 | 2/3 | 0.0072 | +0.01 | 46.3x | no clear gain |
| california-housing | think-micro | rmse | +0.0017 | 3/3 | 0.0282 | +0.42 | 38.5x | no clear gain |

Plot: results/pareto.png (left: relative error reduction against runtime multiple, one dot per split; right: runtime per setting).

![trade-off](results/pareto.png)

Reading the numbers:

- Splits improved: credit-g 2 of 3, bank-marketing 2 of 3, california-housing 3 of 3.
- Largest mean relative error reduction: credit-g, +0.90%, at 17.5x runtime. Smallest: bank-marketing, +0.01%, at 46.3x runtime.
- Mean accuracy at a 0.5 threshold, off then on: bank-marketing 0.9144 then 0.9120, credit-g 0.7744 then 0.7678. Thinking targeted ROC AUC, so accuracy was not tuned.
- Datasets where the verdict says "gain larger than split noise": 0 of 3.

## Rule of thumb (only what these runs support)

Leave Thinking off by default on small tabular data with independent rows, like the three above. Here it multiplied the runtime by 17.5x to 46.3x, and the change in the target metric stayed inside the spread you get from re-splitting the data. Turn it on only after a held-out comparison on your own data shows a gain larger than that spread.

Cases where Thinking did not help: bank-marketing (relative error reduction +0.01%), credit-g (gain on 2 of 3 splits, accuracy went from 0.7744 to 0.7678), and California housing (gain on 3 of 3 splits, and the gain is far below the split spread with Thinking off).

The Prior Labs documentation says Thinking is strongest on data with more than 100,000 rows and on grouped or time-ordered data. These runs did not test such data, so they neither confirm nor contradict it.

## Limitations

- Small samples: 3 splits per dataset and setting. The "gain larger than split noise" check requires every split to improve and the mean gain to exceed the standard deviation with Thinking off. It is a screen. It does not test significance.
- Only effort "micro" was run. The micro fits finished in 29 to 100 seconds of fit time, well below the 5 minute micro budget. The documentation says a fit that finishes before its limit is unlikely to improve with more effort. I did not test higher efforts here.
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
