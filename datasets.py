"""Three public datasets, downloadable without credentials (OpenML)."""
import warnings
import numpy as np
import pandas as pd
import openml
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# name -> (OpenML id, task, train rows, test rows or None for a 70/30 split, thinking metric)
SPEC = {
    "credit-g": dict(openml_id=31, task="classification", n_train=None, n_test=None, metric="roc_auc"),
    "bank-marketing": dict(openml_id=1461, task="classification", n_train=5000, n_test=3000, metric="roc_auc"),
    "california-housing": dict(openml_id=None, task="regression", n_train=4000, n_test=2000, metric="rmse"),
}


def _load_full(name):
    spec = SPEC[name]
    if name == "california-housing":
        from sklearn.datasets import fetch_california_housing
        b = fetch_california_housing(as_frame=True, data_home="data_cache")
        return b.data, b.target
    d = openml.datasets.get_dataset(spec["openml_id"], download_qualities=False, download_features_meta_data=False)
    X, y, cat, _ = d.get_data(target=d.default_target_attribute)
    for c, is_cat in zip(X.columns, cat):
        if is_cat:
            X[c] = X[c].astype(str)
    # positive class = minority class
    vc = y.astype(str).value_counts()
    pos = vc.index[-1]
    return X, (y.astype(str) == pos).astype(int)


def load_split(name, seed):
    spec = SPEC[name]
    X, y = _load_full(name)
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y)).reset_index(drop=True)
    strat = y if spec["task"] == "classification" else None
    if spec["n_train"] is None:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=strat)
    else:
        n = spec["n_train"] + spec["n_test"]
        Xs, _, ys, _ = train_test_split(X, y, train_size=n, random_state=seed, stratify=strat)
        strat2 = ys if strat is not None else None
        Xtr, Xte, ytr, yte = train_test_split(Xs, ys, train_size=spec["n_train"], random_state=seed, stratify=strat2)
    return Xtr.reset_index(drop=True), Xte.reset_index(drop=True), ytr.to_numpy(), yte.to_numpy()
