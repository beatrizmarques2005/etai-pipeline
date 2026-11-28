"""Week 11 experiments: do the most unusual people reoffend more, and does outlier handling help?"""
import copy
import sys
import time

import numpy as np
import optuna
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold

from src.data import load_data
from src.evaluate import build_scorers, corrected_paired_test, cross_validate_pipeline
from src.model import build_pipeline
from src.preprocessing import (build_preprocessor, clean_dataset, drop_duplicate_rows, split_dev_test,
                               split_features_target, AnomalyScore)
from src.tuning import nested_cross_validate

# name -> overrides of config.yaml sections
SETTINGS = {
    "no outlier handling": {},
    "score: Isolation Forest": {"anomaly": {"method": "isolation_forest"}},
    "score: LOF k=20": {"anomaly": {"method": "lof", "n_neighbors": 20}},
    "score: LOF, k tuned (20-100)": {"anomaly": {"method": "lof"}, "tune_k": True},
    "drop 2% (Isolation Forest)": {"anomaly": {"drop": {"method": "isolation_forest", "fraction": 0.02}}},
    "drop 5% (Isolation Forest)": {"anomaly": {"drop": {"method": "isolation_forest", "fraction": 0.05}}},
    "drop 2% (LOF)": {"anomaly": {"drop": {"method": "lof", "fraction": 0.02}}},
    "cap at 1st/99th percentile": {"preprocessing": {"clip": {"enabled": True, "lower": 0.01, "upper": 0.99}}},
    "log1p on counts": {"preprocessing": {"log1p_counts": True}},
}


def load_dev(config: dict):
    """The development set exactly as main.py builds it (the test set stays locked)."""
    df = drop_duplicate_rows(clean_dataset(load_data(config["data"]["path"]), config["diagnostics"]),
                             config["diagnostics"].get("id_column"))
    X, y, extras = split_features_target(df, config["data"], config["preprocessing"].get("mnar_indicator_sources", []))
    X_dev, _, y_dev, _, extras_dev, _ = split_dev_test(X, y, extras, config["test_set"]["size"],
                                                        config["test_set"]["random_state"])
    return X_dev, y_dev, extras_dev


def top_anomaly_reoffence(X_dev, y_dev, config: dict, top: float = 0.05, k: int = 20) -> pd.DataFrame:
    """
    Reoffence rate of the `top` share most unusual people vs everyone else, per detector.
    Descriptive only: the detector is fitted on all development rows, never used as a model input here.
    """
    Z = build_preprocessor(config["preprocessing"]).fit_transform(X_dev, y_dev)
    rows = []
    for method in ["isolation_forest", "lof"]:
        score = AnomalyScore(method=method, n_neighbors=k, random_state=42).fit_transform(Z)[:, -1]
        flagged = score >= np.quantile(score, 1 - top)
        y = np.asarray(y_dev)
        rows.append({"detector": method, "flagged": int(flagged.sum()), "reoffend (top)": y[flagged].mean(),
                     "reoffend (rest)": y[~flagged].mean(),
                     "AUC of score alone": _auc(y, score)})
    return pd.DataFrame(rows)


def _auc(y, score):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, score)


def with_overrides(config: dict, overrides: dict) -> dict:
    cfg = copy.deepcopy(config)
    for section, values in overrides.items():
        if section == "tune_k":
            continue
        cfg[section] = {**(cfg.get(section) or {}), **values}
    return cfg


def run_setting(name: str, config: dict, X_dev, y_dev, tuned: bool = True, n_trials=None) -> tuple:
    """Nested CV (tuned) or plain CV (untuned) of one setting on the config's folds. Returns (row, fold scores)."""
    overrides = SETTINGS[name]
    cfg = with_overrides(config, overrides)
    cv_cfg = cfg["cv"]
    cv = StratifiedKFold(cv_cfg["n_splits"], shuffle=True, random_state=cv_cfg["random_state"])
    metric = cv_cfg["selection_metric"]
    scorers = build_scorers(cv_cfg["metrics"])
    sel = cfg["feature_selection"]
    pipe = build_pipeline(cfg["preprocessing"], cfg["model"], sel, anomaly_config=cfg.get("anomaly"))
    start = time.time()
    if tuned:
        tcfg = cfg["tuning"]
        space = dict(tcfg["search_spaces"][cfg["model"]["type"]])
        space.update(sel.get("search_space") or {})
        if overrides.get("tune_k"):
            space.update(cfg["anomaly"]["search_space"])
        inner = StratifiedKFold(tcfg["n_splits"], shuffle=True, random_state=tcfg["random_state"])
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        scores, _ = nested_cross_validate(pipe, X_dev, y_dev, cv, inner, scorers, metric, space,
                                          n_trials or tcfg["n_trials"], tcfg["random_state"])
    else:
        scores, _ = cross_validate_pipeline(pipe, X_dev, y_dev, cv, scorers, metric)
    row = {"setting": name, "tuned": tuned, "seconds": round(time.time() - start),
           **{f"{m}_mean": scores[m].mean() for m in cv_cfg["metrics"]},
           **{f"{m}_std": scores[m].std(ddof=1) for m in cv_cfg["metrics"]},
           **{f"fold_{i}": v for i, v in enumerate(scores["validation"], 1)}}
    if tuned and "anomaly__n_neighbors" in scores:
        row["chosen_k"] = str(list(scores["anomaly__n_neighbors"]))
    return row, scores


def compare_to_baseline(runs: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    """Corrected paired t-test of every setting against the first row (same folds)."""
    folds = [c for c in runs.columns if c.startswith("fold_")]
    base = runs.iloc[0][folds].astype(float)
    out = []
    for _, r in runs.iloc[1:].iterrows():
        t = corrected_paired_test(r[folds].astype(float), base, 1 / (n_splits - 1))
        out.append({"setting": r["setting"], "diff vs None": t["mean_diff"], "folds won": t["wins"], "p": t["p_value"]})
    return pd.DataFrame(out)


if __name__ == "__main__":
    # python -m src.outliers [tuned|untuned] [out.csv] [n_trials] [setting;setting;...]
    mode = sys.argv[1] if len(sys.argv) > 1 else "tuned"
    out_path = sys.argv[2] if len(sys.argv) > 2 else f"data/prerun/week11_{mode}.csv"
    n_trials = int(sys.argv[3]) if len(sys.argv) > 3 else None
    names = sys.argv[4].split(";") if len(sys.argv) > 4 else list(SETTINGS)
    config = yaml.safe_load(open("config.yaml"))
    X_dev, y_dev, _ = load_dev(config)
    rows = []
    for name in names:
        row, _ = run_setting(name, config, X_dev, y_dev, tuned=(mode == "tuned"), n_trials=n_trials)
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"{name:<32s} roc_auc {row['roc_auc_mean']:.3f} +- {row['roc_auc_std']:.3f}  ({row['seconds']} s)", flush=True)
