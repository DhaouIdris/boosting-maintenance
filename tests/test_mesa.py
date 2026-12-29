"""Tests unitaires sur des historiques fictifs, sans accès réseau."""
import unittest
import numpy as np
import pandas as pd

from benchmark import evaluate, expand, split, survival
from mesa import FEATURES, table

T = pd.Timestamp("2025-01-06")


def orders(rows):
    return pd.DataFrame([dict(equipment_number="0001", job_type=kind,
                              repair_start_time=T+pd.Timedelta(days=a),
                              repair_end_time=T+pd.Timedelta(days=b) if b is not None else pd.NaT)
                         for kind, a, b in rows])


def monday(rows):
    return table(orders(rows), T, T).iloc[0]


class TestMesa(unittest.TestCase):
    def test_exact_bounds(self):
        r = monday([("PM", -180, -179), ("REPAIR", -30, -29), ("REPAIR", 30, 31)])
        self.assertEqual((r.pm_180, r.repair_30, r.repair_90, r.target, r.duration),
                         (0, 0, 1, 1, 30))
        self.assertEqual(r.equipment_number, "0001")

    def test_future_only_changes_outcome(self):
        past = [("PM", -5, -4)]
        a = monday(past + [("PM", 2, 4), ("REPAIR", 31, 32)])
        b = monday(past + [("REPAIR", 5, 6)])
        pd.testing.assert_series_equal(a[FEATURES], b[FEATURES])
        self.assertEqual((a.target, b.target), (0, 1))

    def test_open_orders(self):
        for end in (None, 2):
            with self.assertRaisesRegex(ValueError, "vide"):
                monday([("REPAIR", -10, end), ("PM", -3, -1)])

    def test_inactive(self):
        with self.assertRaisesRegex(ValueError, "vide"):
            monday([("PM", -181, -180)])

    def test_risk_set_and_censoring(self):
        r = monday([("PM", -5, -4)])
        cases = [(7, 1, [1]), (9, 1, [0, 1]), (8, 0, [0]), (14, 0, [0, 0]),
                 (30, 1, [0, 0, 0, 1]), (30, 0, [0, 0, 0, 0])]
        for duration, event, expected in cases:
            f = pd.DataFrame([r]).assign(duration=duration, target=event)
            self.assertEqual(expand(f).event.tolist(), expected)

    def test_survival_product(self):
        curve = survival([[.1, .2, .15, .12]])
        np.testing.assert_allclose(curve[0], [.9, .72, .612, .53856])
        self.assertTrue((np.diff(curve) <= 0).all())

    def test_temporal_purge(self):
        frame = pd.DataFrame({"date": pd.to_datetime(["2024-11-25","2024-12-02","2025-01-06"])})
        tr, te = split(frame)
        self.assertEqual((len(tr), len(te)), (1, 1))

    def test_top_k(self):
        f = pd.DataFrame({"date": [T]*4, "target": [0,1,1,0], "duration": [30, 1, 12, 30]})
        for name in ("rule", "logistic", "boost", "hazard"):
            f[name] = [.1, .9, .8, .2]
        row = evaluate(f, budgets=(.5,)).iloc[0]
        self.assertEqual((row.hits, row.hits_after_day7, row.k), (2,1,2))


    def test_lead_score_uses_only_predicted_risks(self):
        from benchmark import lead_time
        f = pd.DataFrame({"date": [T]*2, "target": [1,1], "duration": [5, 15],
                          "rule": [5,1], "boost": [.9,.6], "hazard": [.9,.6],
                          "risk_7": [.8,.1], "risk_30": [.9,.6], "direct_window": [.1,.5]})
        r = lead_time(f).set_index("model")
        self.assertEqual((r.at["boost", "hits"], r.at["window", "hits"]), (0,1))
