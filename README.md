# When is TabPFN-4 Thinking worth it? Door 8 entry

A small-data stress test of the TabPFN-4 Thinking switch. Three public datasets, 3 paired splits each, Thinking off against Thinking on (effort "micro").

## What it does

For each dataset it fits TabPFN-4 twice, once with Thinking off and once with Thinking on, on 3 different train/test splits.
Both settings see identical splits. It records the quality metric, the time of each phase and the API token usage, then draws a trade-off plot and a table.

Datasets (all public, downloaded without credentials). Rows per split range from 1,000 to 8,000:

- credit-g (OpenML 31): 1,000 rows (700 train, 300 test), binary classification.
- bank-marketing (OpenML 1461): 8,000 rows per split (5,000 train, 3,000 test), imbalanced binary classification. Feature V12 is call duration, which is only known after the call ends. It leaks the target, and I kept it, as the OpenML version ships it. Treat absolute AUC on this set as optimistic.
- California housing (scikit-learn download): 6,000 rows per split (4,000 train, 2,000 test), regression. Rows are block groups with spatial dependence, so random splits put close neighbours in train and test.

Main finding: Thinking improved 7 of 9 paired splits. The mean relative error reduction per dataset stayed under 1% (credit-g +0.899%, bank-marketing +0.006%, california-housing +0.424%). California housing improved on all 3 splits. The runtime cost was 17.5x to 46.3x. See the table and Limitations before drawing wider conclusions.

## Reproduce

### Offline, zero API calls (start here)

The raw runs are saved in results/runs.jsonl. Rebuilding the table, plot and docs from them needs no token and makes no API call:

    python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
    python analyze.py && python build_docs.py

Both scripts check that results/runs.jsonl holds exactly the 18 expected runs (3 datasets x 2 settings x 3 splits), each once. They exit with an error if a run is missing or duplicated.

### Full rerun (spends API tokens)

    export TABPFN_TOKEN=...   # your Prior Labs API token
    ./run.sh

The script runs all fits (cached in results/runs.jsonl, so a rerun only does missing work), then rebuilds the outputs. Delete results/runs.jsonl to redo every run. In the recorded run the summed wall-clock time of all fits and predictions was 11.2 minutes. The 9 Thinking fits had a documented cap of 2,224,800 tokens in total, so check your token budget first.

Environment variables: TABPFN_TOKEN (required for a full rerun only). No other keys are used.

Model selection: model_path="v4_default" with thinking_mode=False (off) or thinking_mode=True, thinking_effort="micro" (on), via tabpfn-client 0.11.2 or later. The Thinking metric is roc_auc for the two classification sets and rmse for regression, so Thinking optimises the same number this repo reports.

## Results

Metrics are mean ± sample standard deviation over 3 splits. Time is wall-clock on the client and includes upload and queueing. Primary metric: ROC AUC (higher is better) for classification, RMSE (lower is better) for regression.

Relative error reduction is the improvement divided by the error with Thinking off. Error is 1 - ROC AUC for classification and RMSE for regression.

| Dataset | Setting | Train/test rows | Primary metric (mean ± sd) | Accuracy or R2 | Fit s | Predict s | Total s | Est. tokens: fit cap + predict |
|---|---|---|---|---|---|---|---|---|
| credit-g | off | 700/300 | roc_auc 0.8099 ± 0.0045 | 0.7744 ± 0.0171 | 1.3 ± 0.2 | 0.8 ± 0.5 | 2.2 ± 0.4 | predict 12,000 |
| credit-g | think-micro | 700/300 | roc_auc 0.8115 ± 0.0067 | 0.7678 ± 0.0164 | 29.4 ± 0.3 | 7.7 ± 6.9 | 37.1 ± 7.2 | fit cap 247,200 + predict 12,000 (unverified) |
| bank-marketing | off | 5000/3000 | roc_auc 0.9424 ± 0.0072 | 0.9144 ± 0.0068 | 1.4 ± 0.0 | 0.8 ± 0.0 | 2.3 ± 0.1 | predict 12,000 |
| bank-marketing | think-micro | 5000/3000 | roc_auc 0.9424 ± 0.0073 | 0.9120 ± 0.0072 | 99.8 ± 0.0 | 5.9 ± 0.7 | 105.7 ± 0.7 | fit cap 247,200 + predict 12,000 (unverified) |
| california-housing | off | 4000/2000 | rmse 0.3932 ± 0.0282 | 0.8796 ± 0.0195 | 1.3 ± 0.0 | 0.6 ± 0.0 | 1.9 ± 0.0 | predict 12,000 |
| california-housing | think-micro | 4000/2000 | rmse 0.3916 ± 0.0277 | 0.8807 ± 0.0190 | 69.5 ± 0.1 | 5.4 ± 0.2 | 74.9 ± 0.2 | fit cap 247,200 + predict 12,000 (unverified) |

Thinking predict estimates are unverified. The recorded run priced every predict with operation="predict", not "thinking_predict".
Account-wide usage deltas are left out of this table because other jobs shared the account. See Limitations.

| Dataset | Thinking setting | Metric | Mean improvement vs off | Splits improved | SD of paired improvement | Mean rel. error reduction % | Runtime multiple (mean) |
|---|---|---|---|---|---|---|---|
| credit-g | think-micro | roc_auc | +0.001675 | 2/3 | 0.002196 | +0.899 | 17.5x |
| bank-marketing | think-micro | roc_auc | -0.000007 | 2/3 | 0.000133 | +0.006 | 46.3x |
| california-housing | think-micro | rmse | +0.001686 | 3/3 | 0.000763 | +0.424 | 38.5x |

Improvement is positive when Thinking is better (higher ROC AUC, lower RMSE). Relative error reduction = improvement / error with Thinking off, where error is 1 - ROC AUC for classification and RMSE for regression.

Plot: results/pareto.png (left: relative error reduction against runtime multiple, one dot per split; right: runtime per setting).

![trade-off](results/pareto.png)

Reading the numbers:

- Splits improved: credit-g 2 of 3, bank-marketing 2 of 3, california-housing 3 of 3.
- Noise is measured as the standard deviation of the paired improvement (Thinking minus off on the same split), not the spread of the off scores.
- bank-marketing mean AUC change: -0.000007. That is effectively zero.
- Largest mean relative error reduction: credit-g, +0.899%, at 17.5x runtime. Smallest: bank-marketing, +0.006%, at 46.3x runtime.
- Mean accuracy at a 0.5 threshold, off then on: bank-marketing 0.9144 then 0.9120, credit-g 0.7744 then 0.7678. Thinking targeted ROC AUC, so accuracy was not tuned.

## Rule of thumb (only what these runs support)

On small tabular data like these three sets, Thinking at micro effort gave small gains for a large time cost. It improved 7 of 9 splits, every mean relative gain was under 1%, and runtime rose 17.5x to 46.3x. Turn it on when a held-out comparison on your own data shows a gain worth that time.

The Prior Labs documentation says Thinking is strongest on data with more than 100,000 rows and on grouped or time-ordered data. These runs did not test that regime, so they neither confirm nor contradict it.

## Limitations

- Small samples: 3 splits per dataset. The paired improvement SD is descriptive. There is no significance test.
- Only effort "micro" was run. The micro fits finished in 29 to 100 seconds of fit time, well below the 5 minute micro budget. I did not test higher efforts.
- Datasets have 1,000 to 8,000 rows per split, no groups and no time column. bank-marketing keeps the V12 call-duration leak. California housing has spatial dependence. The regimes where the documentation expects the largest gains were not tested.
- Sequential execution: all Thinking-off runs went first, then all Thinking-on runs. Server load and network conditions could differ between the two blocks, which may bias the runtime ratio.
- Amortization: each run is one fit and one predict. A Thinking fit reused for many predictions would spread its fit time and cost, so the runtime multiple here is the worst case for a single prediction batch.
- Token cost: the table shows the documented micro fit cap (247,200 tokens per Thinking fit) and the predict estimate. Thinking predict estimates are unverified, because the recorded run priced them with operation="predict". run_experiments.py now uses "thinking_predict" for future runs. The exact per-request charge is on the Prior Labs Usage page. Tokens are not converted to money.
- Account-wide usage deltas are contaminated. Other jobs shared the account during these runs, so the usage endpoint deltas are not per-run charges. Footnote only: the lowest delta seen per Thinking cell was credit-g 29,054, bank-marketing 70,054, california-housing 56,389 tokens.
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
