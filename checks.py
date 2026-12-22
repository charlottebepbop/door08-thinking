"""Guard: results/runs.jsonl must hold exactly the 18 expected runs, each once."""
import json, sys
import pandas as pd

DATASETS = ["credit-g", "bank-marketing", "california-housing"]
SETTINGS = ["off", "think-micro"]
SEEDS = [0, 1, 2]
EXPECTED = {(d, s, k) for d in DATASETS for s in SETTINGS for k in SEEDS}


def check_keys(records):
    keys = [(r["dataset"], r["setting"], int(r["seed"])) for r in records]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    missing = sorted(EXPECTED - set(keys))
    extra = sorted(set(keys) - EXPECTED)
    return missing, dup, extra


def load_runs(path):
    records = [json.loads(l) for l in open(path) if l.strip()]
    missing, dup, extra = check_keys(records)
    if missing or dup or extra:
        print(f"run key check failed: missing={missing} duplicated={dup} unexpected={extra}", file=sys.stderr)
        sys.exit(1)
    return pd.DataFrame(records)
