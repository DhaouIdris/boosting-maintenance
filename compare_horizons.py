"""Comparaison temporelle du boosting direct sur une cohorte commune."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from benchmark import CONFIG
from mesa import FEATURES, lire, table

HORIZONS = (30, 60, 90)
LEADS = (0, 7)
START = pd.Timestamp("2025-01-01")
LAST_MONDAY = pd.Timestamp("2025-12-29")


def cohort(d):
    # Le dernier événement global ne garantit pas la présence de chaque véhicule.
    if d.repair_start_time.max() < LAST_MONDAY + pd.Timedelta(days=max(HORIZONS)):
        raise ValueError("Les données doivent couvrir les 90 jours suivant le dernier lundi.")
    x = table(d, horizon=max(HORIZONS))
    return common_split(x)


def common_split(x):
    cutoff = START - pd.Timedelta(days=max(HORIZONS))
    tr = x.loc[x.date < cutoff]
    te = x.loc[x.date.between(START, LAST_MONDAY)].reset_index(drop=True)
    return tr, te


def label(frame, lead, h):
    """Le plafond de 90 jours exige de vérifier target, même si duration vaut 90."""
    if not 0 <= lead < h <= max(HORIZONS):
        raise ValueError("Fenêtre invalide")
    return (frame.target.eq(1) & frame.duration.between(lead, h, inclusive="right")).astype(int)


def weekly_scores(te, y, scores, lead, h, name):
    """Un classement par lundi. Les scores et étiquettes suivent l'ordre de te."""
    rows = []
    for day, idx in te.groupby("date").indices.items():
        labels, score = y[idx], scores[idx]
        k = int(np.ceil(.05*len(idx)))
        tie = np.random.default_rng(day.dayofyear).random(len(idx))
        chosen = np.lexsort((tie, -score))[:k]
        hits = int(labels[chosen].sum())
        useful = int((labels[chosen] * (te.duration.to_numpy()[idx[chosen]] > 7)).sum())
        prevalence = labels.mean()
        precision = hits/k
        rows.append(dict(date=day, model=name, lead=lead, horizon=h, n=len(idx), k=k,
                         positives=labels.sum(), hits=hits, hits_after_day7=useful,
                         prevalence=prevalence, precision=precision,
                         recall=hits/labels.sum() if labels.sum() else np.nan,
                         lift=precision/prevalence if prevalence else np.nan,
                         ap=average_precision_score(labels, score) if prevalence else np.nan,
                         brier=np.mean((labels-score)**2) if name=="boost" else np.nan))
    return rows


def compare(tr, te):
    rows = []
    for lead in LEADS:
        for h in HORIZONS:
            y_train = label(tr, lead, h)
            y = label(te, lead, h).to_numpy()
            model = HistGradientBoostingClassifier(**CONFIG)
            model.fit(tr[FEATURES], y_train)
            scores = model.predict_proba(te[FEATURES])[:, 1]
            rows.extend(weekly_scores(te, y, scores, lead, h, "boost"))
            rows.extend(weekly_scores(te, y, te.repair_90.to_numpy(), lead, h, "rule"))
    return pd.DataFrame(rows)


def run(csv, out):
    tr, te = cohort(lire(csv))
    with threadpool_limits(limits=2):
        weekly = compare(tr, te)
    keys = ["model", "lead", "horizon"]
    summary = weekly.groupby(keys).agg(
        weeks=("date", "size"), slots=("k", "sum"), hits=("hits", "sum"),
        hits_after_day7=("hits_after_day7", "sum"), prevalence=("prevalence","mean"),
        precision=("precision","mean"), recall=("recall","mean"), lift=("lift","mean"),
        ap=("ap","mean"), brier=("brier","mean")).reset_index()
    out.mkdir(exist_ok=True, parents=True)
    weekly.to_csv(out/"horizon_weekly.csv", index=False)
    summary.to_csv(out/"horizon_comparison.csv", index=False)
    with csv.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    stats = dict(sha256=digest, end_train=str(tr.date.max().date()), n_train=len(tr),
                 n_test=len(te), test_mondays=te.date.nunique(), assets=te.equipment_number.nunique(),
                 horizons=HORIZONS, leads=LEADS, params=CONFIG)
    (out/"horizon_run.json").write_text(json.dumps(stats, indent=2)+"\n", encoding="utf-8")
    print(stats)
    print(summary.round(6).to_string(index=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/mesa.csv"))
    parser.add_argument("--out", type=Path, default=Path("runs/latest"))
    args = parser.parse_args()
    run(args.csv, args.out)
