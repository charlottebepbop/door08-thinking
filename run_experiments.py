"""Run TabPFN-4 with Thinking off and on. Results are cached in results/runs.jsonl,
one line per (dataset, setting, seed). Re-running skips finished runs."""
import argparse, json, os, sys, time, re
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss, mean_squared_error, r2_score, mean_absolute_error
from tabpfn_client import TabPFNClassifier, TabPFNRegressor, estimate_cost
from tabpfn_client.client import ServiceClient
from tabpfn_client import get_access_token
from datasets import SPEC, load_split

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
RUNS = os.path.join(OUT, "runs.jsonl")
SETTINGS = {
    "off": dict(thinking_mode=False),
    "think-micro": dict(thinking_mode=True, thinking_effort="micro"),
    "think-mini": dict(thinking_mode=True, thinking_effort="mini"),
}


def done_keys():
    keys = set()
    if os.path.exists(RUNS):
        for line in open(RUNS):
            r = json.loads(line)
            keys.add((r["dataset"], r["setting"], r["seed"]))
    return keys


def usage_tokens():
    u = ServiceClient.get_api_usage(get_access_token())
    return u["monthly_tokens_used"], u["daily_tokens_used"]


def with_retry(fn, tries=3):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa
            msg = str(e)
            if "429" in msg and ("daily" in msg.lower() or "monthly" in msg.lower() or "token" in msg.lower()):
                raise  # token budget: do not retry
            if "429" in msg and i < tries - 1:
                m = re.search(r"Retry in (\d+)s", msg)
                time.sleep(int(m.group(1)) + 2 if m else 30 * (i + 1))
                continue
            raise


def run_one(dataset, setting, seed):
    spec = SPEC[dataset]
    Xtr, Xte, ytr, yte = load_split(dataset, seed)
    kw = dict(SETTINGS[setting])
    kw["model_path"] = "v4_default"
    kw["random_state"] = seed
    if kw.get("thinking_mode"):
        kw["thinking_metric"] = spec["metric"]
    is_clf = spec["task"] == "classification"
    model = (TabPFNClassifier if is_clf else TabPFNRegressor)(**kw)
    m0, d0 = usage_tokens()
    t0 = time.perf_counter()
    with_retry(lambda: model.fit(Xtr, ytr))
    t1 = time.perf_counter()
    if is_clf:
        proba = with_retry(lambda: model.predict_proba(Xte))
        t2 = time.perf_counter()
        p1 = proba[:, 1]
        metrics = dict(
            accuracy=float(accuracy_score(yte, (p1 > 0.5).astype(int))),
            roc_auc=float(roc_auc_score(yte, p1)),
            log_loss=float(log_loss(yte, proba)),
        )
    else:
        pred = with_retry(lambda: model.predict(Xte))
        t2 = time.perf_counter()
        metrics = dict(
            rmse=float(np.sqrt(mean_squared_error(yte, pred))),
            r2=float(r2_score(yte, pred)),
            mae=float(mean_absolute_error(yte, pred)),
        )
    time.sleep(3)  # let server-side usage accounting settle
    m1, d1 = usage_tokens()
    # Thinking models are priced with operation="thinking_predict". The recorded run (results/runs.jsonl)
    # used operation="predict" for every setting, so its Thinking predict estimates are unverified.
    est_pred = estimate_cost(
        Xtr, Xte, model_version="v4", n_estimators=4,
        operation="thinking_predict" if kw.get("thinking_mode") else "predict",
    ).estimated_cost
    est_fit_cap = (
        estimate_cost(Xtr, operation="thinking_fit", thinking_effort=kw["thinking_effort"], model_version="v4").estimated_cost
        if kw.get("thinking_mode") else 0
    )
    rec = dict(
        dataset=dataset, setting=setting, seed=seed, task=spec["task"],
        n_train=len(Xtr), n_test=len(Xte), n_features=Xtr.shape[1],
        fit_s=t1 - t0, predict_s=t2 - t1, total_s=t2 - t0,
        tokens_used_delta=m1 - m0, daily_delta=d1 - d0,
        est_predict_tokens=est_pred, est_fit_cap_tokens=est_fit_cap,
        thinking_metric=kw.get("thinking_metric"), **metrics,
        finished_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    )
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(SPEC))
    ap.add_argument("--settings", default="off,think-micro")
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    print("TABPFN_TOKEN:", "set" if os.environ.get("TABPFN_TOKEN") else "unset", flush=True)
    for setting in a.settings.split(","):
        for dataset in a.datasets.split(","):
            for seed in [int(s) for s in a.seeds.split(",")]:
                if (dataset, setting, seed) in done_keys():
                    print("cached", dataset, setting, seed, flush=True)
                    continue
                print("running", dataset, setting, seed, flush=True)
                try:
                    rec = run_one(dataset, setting, seed)
                except Exception as e:  # noqa
                    print("FAILED", dataset, setting, seed, type(e).__name__, str(e)[:400], flush=True)
                    if "429" in str(e):
                        print("STOP: token budget or rate limit reached", flush=True)
                        sys.exit(2)
                    continue
                with open(RUNS, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k in ("fit_s", "predict_s", "roc_auc", "accuracy", "rmse", "tokens_used_delta")}, flush=True)


if __name__ == "__main__":
    main()
