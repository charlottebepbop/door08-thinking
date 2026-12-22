"""Build the results table and plots from results/runs.jsonl. Every number printed comes from the recorded runs."""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
from checks import load_runs
runs = load_runs(os.path.join(OUT, "runs.jsonl"))
PRIMARY = {"classification": "roc_auc", "regression": "rmse"}
LOWER_BETTER = {"roc_auc": False, "rmse": True}
ORDER = ["off", "think-micro", "think-mini"]
runs["primary"] = np.where(runs.task == "classification", runs.roc_auc, runs.rmse)
runs["primary_name"] = runs.task.map(PRIMARY)


def ms(x, d=4):
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1) if len(x) > 1 else float("nan")
    return f"{x.mean():.{d}f} ± {sd:.{d}f}"


rows = []
for ds, g in runs.groupby("dataset", sort=False):
    task = g.task.iloc[0]
    pm = PRIMARY[task]
    for st in [s for s in ORDER if s in set(g.setting)]:
        h = g[g.setting == st].sort_values("seed")
        r = dict(dataset=ds, setting=st, n_seeds=len(h), n_train=int(h.n_train.iloc[0]), n_test=int(h.n_test.iloc[0]),
                 n_features=int(h.n_features.iloc[0]), primary_metric=pm, primary=ms(h[pm]),
                 second=(ms(h.accuracy) if task == "classification" else ms(h.r2)),
                 fit_s=ms(h.fit_s, 1), predict_s=ms(h.predict_s, 1), total_s=ms(h.total_s, 1),
                 total_s_mean=h.total_s.mean(), primary_mean=h[pm].mean(),
                 tokens_min_delta=int(h.tokens_used_delta.min()), tokens_median_delta=int(h.tokens_used_delta.median()),
                 est_predict_tokens=int(h.est_predict_tokens.iloc[0]), est_fit_cap=int(h.est_fit_cap_tokens.iloc[0]))
        rows.append(r)
S = pd.DataFrame(rows)

# paired comparison on identical splits
paired = []
for ds, g in runs.groupby("dataset", sort=False):
    task = g.task.iloc[0]; pm = PRIMARY[task]
    off = g[g.setting == "off"].set_index("seed")
    for st in [s for s in ORDER[1:] if s in set(g.setting)]:
        on = g[g.setting == st].set_index("seed")
        seeds = sorted(set(off.index) & set(on.index))
        if not seeds: continue
        d = (on.loc[seeds, pm] - off.loc[seeds, pm]).to_numpy()
        improve = (-d if LOWER_BETTER[pm] else d)
        err_off = (off.loc[seeds, pm] if LOWER_BETTER[pm] else 1 - off.loc[seeds, pm]).to_numpy()
        rel = improve / err_off  # relative error reduction per seed
        slow = (on.loc[seeds, "total_s"] / off.loc[seeds, "total_s"]).to_numpy()
        paired.append(dict(dataset=ds, setting=st, metric=pm, seeds=len(seeds),
                           mean_improvement=improve.mean(), seeds_improved=int((improve > 0).sum()),
                           paired_improvement_sd=improve.std(ddof=1),
                           rel_error_reduction_pct=100 * rel.mean(), runtime_multiple=slow.mean(),
                           runtime_multiple_min=slow.min(), runtime_multiple_max=slow.max()))
P = pd.DataFrame(paired)

S.drop(columns=["total_s_mean", "primary_mean"]).to_csv(os.path.join(OUT, "summary.csv"), index=False)
P.to_csv(os.path.join(OUT, "paired.csv"), index=False)

lines = ["| Dataset | Setting | Train/test rows | Primary metric (mean ± sd) | Accuracy or R2 | Fit s | Predict s | Total s | Est. tokens: fit cap + predict |",
         "|---|---|---|---|---|---|---|---|---|"]
for _, r in S.iterrows():
    est = f"fit cap {r.est_fit_cap:,} + predict {r.est_predict_tokens:,} (unverified)" if r.est_fit_cap else f"predict {r.est_predict_tokens:,}"
    lines.append(f"| {r.dataset} | {r.setting} | {r.n_train}/{r.n_test} | {r.primary_metric} {r.primary} | {r.second} | {r.fit_s} | {r.predict_s} | {r.total_s} | {est} |")
lines += ["", "Thinking predict estimates are unverified. The recorded run priced every predict with operation=\"predict\", not \"thinking_predict\".",
          "Account-wide usage deltas are left out of this table because other jobs shared the account. See Limitations.",
          "", "| Dataset | Thinking setting | Metric | Mean improvement vs off | Splits improved | SD of paired improvement | Mean rel. error reduction % | Runtime multiple (mean) |", "|---|---|---|---|---|---|---|---|"]
for _, r in P.iterrows():
    lines.append(f"| {r.dataset} | {r.setting} | {r.metric} | {r.mean_improvement:+.6f} | {r.seeds_improved}/{r.seeds} | {r.paired_improvement_sd:.6f} | {r.rel_error_reduction_pct:+.3f} | {r.runtime_multiple:.1f}x |")
lines += ["", "Improvement is positive when Thinking is better (higher ROC AUC, lower RMSE). Relative error reduction = improvement / error with Thinking off, where error is 1 - ROC AUC for classification and RMSE for regression."]
open(os.path.join(OUT, "results_table.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# Plot 1 (pareto.png): gain from Thinking vs extra runtime, one dot per seed (paired on identical splits)
from matplotlib.ticker import ScalarFormatter
dcol = {}
palette = ["#d9531e", "#1f77b4", "#2ca02c", "#9467bd"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
ax = axes[0]
for k, ds in enumerate(runs.dataset.unique()):
    g = runs[runs.dataset == ds]; pm = PRIMARY[g.task.iloc[0]]
    off = g[g.setting == "off"].set_index("seed")
    for st in [s for s in ORDER[1:] if s in set(g.setting)]:
        on = g[g.setting == st].set_index("seed")
        seeds = sorted(set(off.index) & set(on.index))
        err_off = (off.loc[seeds, pm] if LOWER_BETTER[pm] else 1 - off.loc[seeds, pm]).to_numpy()
        diff = (on.loc[seeds, pm] - off.loc[seeds, pm]).to_numpy()
        rel = 100 * (-diff if LOWER_BETTER[pm] else diff) / err_off
        mult = (on.loc[seeds, "total_s"] / off.loc[seeds, "total_s"]).to_numpy()
        ax.scatter(mult, rel, color=palette[k], alpha=0.35, s=22)
        ax.scatter(mult.mean(), rel.mean(), color=palette[k], s=110, edgecolor="k", label=f"{ds} ({st}, mean of {len(seeds)})")
ax.axhline(0, color="k", lw=0.8)
ax.set_xscale("log"); ax.xaxis.set_major_formatter(ScalarFormatter()); ax.set_xticks([10, 20, 30, 50])
ax.set_xlabel("runtime multiple vs Thinking off (log scale)")
ax.set_ylabel("relative error reduction % (error = 1-AUC or RMSE)")
ax.set_title("Gain from Thinking vs extra compute (above 0 = better)")
ax.legend(fontsize=8, loc="best")

# Plot 2: absolute runtime per setting
ax = axes[1]
labels, offv, onv = [], [], []
for ds in runs.dataset.unique():
    g = runs[runs.dataset == ds]
    labels.append(ds); offv.append(g[g.setting == "off"].total_s.mean()); onv.append(g[g.setting == "think-micro"].total_s.mean())
x = np.arange(len(labels))
ax.bar(x - 0.2, offv, 0.4, label="Thinking off", color="#555555"); ax.bar(x + 0.2, onv, 0.4, label="Thinking on (micro)", color="#d9531e")
for xi, v in zip(x - 0.2, offv): ax.text(xi, v, f"{v:.1f}s", ha="center", va="bottom", fontsize=8)
for xi, v in zip(x + 0.2, onv): ax.text(xi, v, f"{v:.0f}s", ha="center", va="bottom", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel("mean total runtime per run, fit + predict (s)")
ax.set_title("What the extra thinking costs in time"); ax.legend()
plt.tight_layout(); plt.savefig(os.path.join(OUT, "pareto.png"), dpi=140)
print("saved", os.path.join(OUT, "pareto.png"))
