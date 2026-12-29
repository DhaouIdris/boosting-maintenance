"""Mesa. Construire la cohorte du lundi et dater le premier retour en réparation."""

from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlencode
from shutil import copyfileobj
import pandas as pd
import numpy as np


COLS = ("work_order_id,equipment_number,job_type,repair_start_time,repair_end_time,"
        "reason_for_repair,work_class,meter_1_reading,repair_duration_days,"
        "work_order_status,work_location_abbreviation")
URL = "https://data.mesaaz.gov/resource/dxp5-uzjy.csv?" + urlencode(
    {"$limit": 500000, "$select": COLS})
ID = "equipment_number"
FEATURES = ["repair_30", "repair_90", "repair_180", "pm_180",
            "days_last_repair", "days_last_pm", "days_last_order", "last_duration"]


def lire(f):
    f = Path(f)
    if not f.exists():
        f.parent.mkdir(exist_ok=True, parents=True)
        print("Téléchargement depuis le portail de Mesa…")
        tmp = f.with_suffix(".part")
        with urlopen(URL, timeout=300) as r, tmp.open("wb") as w:
            copyfileobj(r, w)
        tmp.replace(f)
    d = pd.read_csv(f, dtype={ID: str}, usecols=COLS.split(","),
                    parse_dates=["repair_start_time", "repair_end_time"])
    if d[["work_order_id", ID, "repair_start_time", "job_type"]].isna().any().any():
        raise ValueError("Identifiants, dates de début et types obligatoires")
    if not set(d.job_type).issubset({"REPAIR", "PM"}):
        raise ValueError("Type inconnu")
    if len(d) >= 500000 or not d.work_order_id.is_unique:
        raise ValueError("Vérifier la limite API et les doublons avant de poursuivre.")
    if d.repair_start_time.max() < pd.Timestamp("2026-02-01"):
        raise ValueError("Historique insuffisant pour tester 2025.")
    print("Ordres", len(d), "identifiants distincts", d[ID].nunique())
    bad = d.repair_end_time < d.repair_start_time
    print("Dates inversées exclues", bad.sum())
    return d.loc[~bad].sort_values("repair_start_time")


def table(d, debut="2020-01-01", fin="2025-12-31", horizon=30):
    if horizon <= 0:
        raise ValueError("Horizon strictement positif requis")
    d = d.sort_values("repair_start_time", kind="stable")
    # Une entrée récente sert de proxy d'activité, faute de registre des sorties.
    dates = pd.date_range(debut, fin, freq="W-MON")
    J = pd.Timedelta(days=1)
    rows = []
    for ident, g in d.groupby(ID):
        start = (g.repair_start_time - dates[0]).to_numpy() / np.timedelta64(1, "D")
        end = (g.repair_end_time - dates[0]).to_numpy() / np.timedelta64(1, "D")
        end[np.isnan(end)] = np.inf
        isrep = g.job_type.eq("REPAIR").to_numpy()
        rep, pm = start[isrep], start[g.job_type.eq("PM").to_numpy()]
        t = ((dates - dates[0]) / J).to_numpy()
        i = np.searchsorted(start, t, side="right") - 1
        # À t, aucune intervention antérieure ne doit être encore ouverte.
        ok = (i >= 0) & (t-start[i] <= 180) & (np.maximum.accumulate(end)[i] <= t)
        if not ok.any():
            continue
        i, t = i[ok], t[ok]

        def count(a, window):
            return a.searchsorted(t, "right") - a.searchsorted(t-window, "right")

        def recency(a):
            return t - np.r_[np.nan, a][a.searchsorted(t, "right")]

        # Temps jusqu’au premier REPAIR strictement futur, censuré à l’horizon.
        nxt = np.r_[rep, np.inf][rep.searchsorted(t, "right")]
        y = nxt <= t + horizon
        duration = np.minimum(nxt - t, horizon)
        rows.append(pd.DataFrame({ID: ident, "date": dates[ok],
            "repair_30": count(rep, 30), "repair_90": count(rep, 90),
            "repair_180": count(rep, 180), "pm_180": count(pm, 180),
            "days_last_repair": recency(rep), "days_last_pm": recency(pm),
            "days_last_order": t-start[i], "last_duration": end[i]-start[i],
            "duration": duration, "target": y.astype(int)}))
    if not rows:
        raise ValueError("Cohorte vide")
    return pd.concat(rows, ignore_index=True)
