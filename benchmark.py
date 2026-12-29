"""Reproductible sur CPU. Les sorties agrégées seules sont versionnées."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from mesa import FEATURES, lire, table

ENDS = (7, 14, 21, 30)
CONFIG = dict(max_iter=80, max_leaf_nodes=15, min_samples_leaf=100,
              learning_rate=0.06, early_stopping=False, random_state=20)


def split(frame):
    train = frame.loc[frame.date + pd.Timedelta(days=30) < "2025-01-01"]
    test = frame.loc[frame.date.between("2025-01-01", "2025-12-31")].copy()
    return train, test


def expand(frame):
    """Chaque période observée jusqu'à la première réparation contribue une fois.

    Convention (a, b]. Une censure en cours d'intervalle sans événement
    ne prouve pas l'absence de réparation jusqu'à b.
    """
    periods = []
    for lo, hi in zip((0,) + ENDS[:-1], ENDS):
        event = frame.target.eq(1) & frame.duration.between(lo, hi, inclusive="right")
        keep = event | ((frame.duration > lo) & (frame.duration >= hi))
        part = frame.loc[keep, FEATURES].copy()
        part["end_day"] = hi
        part["event"] = event.loc[keep].astype("int8")
        periods.append(part)
    return pd.concat(periods, ignore_index=True)


def survival(hazards):
    return np.cumprod(1.0 - np.asarray(hazards), axis=1)


def fit_models(tr, te):
    times = {}
    te["rule"] = te.repair_90
    models = {
        "logistic": make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler(), LogisticRegression(max_iter=1000)),
        "boost": HistGradientBoostingClassifier(**CONFIG),
    }
    for name, model in models.items():
        tic = perf_counter()
        model.fit(tr[FEATURES], tr.target)
        times[name] = perf_counter() - tic
        te[name] = model.predict_proba(te[FEATURES])[:, 1]
    window_model = HistGradientBoostingClassifier(**CONFIG)
    inside = (tr.target.eq(1) & tr.duration.gt(7)).astype(int)
    tic = perf_counter()
    window_model.fit(tr[FEATURES], inside)
    times["direct_window"] = perf_counter() - tic
    te["direct_window"] = window_model.predict_proba(te[FEATURES])[:, 1]
    person_period = expand(tr)
    target = person_period.pop("event")
    model = HistGradientBoostingClassifier(**CONFIG)
    tic = perf_counter()
    model.fit(person_period, target)
    times["hazard"] = perf_counter() - tic
    hz = np.column_stack([model.predict_proba(te[FEATURES].assign(end_day=h))[:, 1]
                          for h in ENDS])
    for h, s in zip(ENDS, survival(hz).T):
        te[f"risk_{h}"] = 1 - s
    te["hazard"] = te.risk_30
    return times, len(person_period)


def evaluate(te, budgets=(.01, .05, .1, .2)):
    rows = []
    for day, part in te.groupby("date"):
        ties = np.random.default_rng(day.dayofyear).random(len(part))
        y = part.target.to_numpy()
        for name in ("rule", "logistic", "boost", "hazard"):
            score = part[name].to_numpy()
            order = np.lexsort((ties, -score))
            ap = average_precision_score(y, score) if y.sum() else np.nan
            brier = brier_score_loss(y, score) if name != "rule" else np.nan
            for b in budgets:
                k = int(np.ceil(len(y)*b))
                hits = int(y[order[:k]].sum())
                delayed = y.astype(bool) & (part.duration.to_numpy() > 7)
                useful = int(delayed[order[:k]].sum())
                rows.append(dict(date=day, model=name, budget=b, n=len(y), positives=y.sum(),
                                 k=k, hits=hits, hits_after_day7=useful,
                                 prevalence=y.mean(), ap=ap, brier=brier,
                                 precision=hits/k, recall=hits/y.sum() if y.sum() else np.nan))
    return pd.DataFrame(rows)


def lead_time(te):
    """Même budget, cible distincte. Un retour avant ou à J7 reste un négatif."""
    test = te.assign(window=te.risk_30 - te.risk_7)
    rows = []
    for day, part in test.groupby("date"):
        k = int(np.ceil(.05 * len(part)))
        tie = np.random.default_rng(day.dayofyear).random(len(part))
        y = (part.target.eq(1) & part.duration.gt(7)).to_numpy()
        for name in ("rule", "boost", "hazard", "window", "direct_window"):
            chosen = np.lexsort((tie, -part[name].to_numpy()))[:k]
            hits = int(y[chosen].sum())
            rows.append(dict(date=day, model=name, k=k, hits=hits,
                             positives=y.sum(), prevalence=y.mean(),
                             precision=hits/k, recall=hits/y.sum() if y.sum() else np.nan))
    return pd.DataFrame(rows)


def curves(te):
    """Survie empirique par fréquence passée, sans censure précoce connue."""
    data = {"day": np.arange(31)}
    for key, group in (("low", te[te.repair_90 <= 1]),
                       ("mid", te[te.repair_90 == 2]),
                       ("high", te[te.repair_90 >= 3])):
        data[key] = [1 - (group.target.eq(1) & group.duration.le(d)).mean()
                     for d in data["day"]]
        data[key + "_n"] = len(group)
    return pd.DataFrame(data)


def run(csv, out):
    out.mkdir(exist_ok=True, parents=True)
    d = lire(csv)
    x = table(d)
    tr, te = split(x)
    assert x.duplicated(["equipment_number", "date"]).sum() == 0
    assert tr.date.max() + pd.Timedelta(days=30) < te.date.min()
    with threadpool_limits(limits=2):
        times, n_periods = fit_models(tr, te)
    weekly = evaluate(te)
    summary = weekly.groupby(["model", "budget"])[
        ["prevalence", "precision", "recall", "ap", "brier"]].mean().reset_index()
    print(summary[summary.budget.eq(.05)].round(6).to_string(index=False))
    weekly.to_csv(out/"weekly.csv", index=False)
    lead_time(te).to_csv(out/"lead.csv", index=False)
    curves(te).to_csv(out/"curves.csv", index=False)
    summary.to_csv(out/"summary.csv", index=False)
    horizons = []
    for h in ENDS:
        y = (te.target.eq(1) & te.duration.le(h)).astype(int)
        risk = te[f"risk_{h}"]
        horizons.append(dict(days=h, observed=y.mean(), predicted=risk.mean(),
                             brier=brier_score_loss(y, risk)))
    pd.DataFrame(horizons).to_csv(out/"horizons.csv", index=False)
    # Histogramme de fiabilité sur des classes d’amplitude 0,1.
    cal = []
    for name in ("boost", "hazard"):
        for bucket, group in te.groupby(np.minimum((te[name]*10).astype(int), 9)):
            cal.append(dict(model=name, decile_start=bucket/10, n=len(group),
                            predicted=group[name].mean(), observed=group.target.mean()))
    pd.DataFrame(cal).to_csv(out/"calibration.csv", index=False)
    with csv.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    stats = dict(sha256=digest, python=platform.python_version(), sklearn=sklearn.__version__,
                 numpy=np.__version__, pandas=pd.__version__, fit_seconds=times, params=CONFIG,
                 n_train=len(tr), n_test=len(te), n_excluded=len(x)-len(tr)-len(te),
                 n_periods=n_periods, n_assets=te.equipment_number.nunique(),
                 train_end=str(tr.date.max().date()), test_start=str(te.date.min().date()),
                 test_end=str(te.date.max().date()), n_weeks=te.date.nunique())
    (out/"run.json").write_text(json.dumps(stats, indent=2)+"\n", encoding="utf-8")
    print(stats)
    return te


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/mesa.csv"))
    parser.add_argument("--out", type=Path, default=Path("runs/latest"))
    args = parser.parse_args()
    run(args.csv, args.out)
