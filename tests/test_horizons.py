"""Frontières temporelles et protocole commun aux trois horizons."""
import unittest
import numpy as np
import pandas as pd

from mesa import table, FEATURES
from compare_horizons import HORIZONS, cohort, common_split, label, weekly_scores


class HorizonTests(unittest.TestCase):
    def test_exact_boundaries_and_censored_followup(self):
        f = pd.DataFrame({"target": [1,1,1,1,1,0],
                          "duration": [7, 30, 30.1, 60, 90, 90]})
        self.assertEqual(label(f, 7, 30).tolist(), [0,1,0,0,0,0])
        self.assertEqual(label(f, 0, 60).tolist(), [1,1,1,1,0,0])
        self.assertEqual(label(f, 0, 90).tolist(), [1,1,1,1,1,0])
        with self.assertRaises(ValueError):
            label(f, 30, 30)

    def test_same_features_and_future_eligibility(self):
        t = pd.Timestamp("2025-01-06")
        f = pd.DataFrame({"equipment_number": ["05"]*3, "job_type": ["PM","REPAIR","REPAIR"],
                         "repair_start_time": [t + pd.Timedelta(days=i) for i in (-8, 60, 78)],
                         "repair_end_time": [t + pd.Timedelta(days=i) for i in (-7, 62, 79)]})
        views = [table(f, t, t, h) for h in HORIZONS]
        for frame in views:
            pd.testing.assert_frame_equal(frame[FEATURES], views[0][FEATURES])
        self.assertEqual([x.target.iloc[0] for x in views], [0, 1, 1])
        self.assertEqual(views[2].duration.iloc[0], 60)

    def test_purge_all_horizons(self):
        days = pd.to_datetime(["2024-09-30","2024-10-03","2024-12-30","2025-01-06"])
        tr, te = common_split(pd.DataFrame({"date": days}))
        self.assertEqual(tr.date.tolist(), [days[0]])
        self.assertEqual(te.date.tolist(), [days[-1]])

    def test_incomplete_study(self):
        with self.assertRaisesRegex(ValueError, "90 jours"):
            cohort(pd.DataFrame({"repair_start_time": [pd.Timestamp("2026-03-28")]}))

    def test_budget_and_lift(self):
        f = pd.DataFrame({"date": [pd.Timestamp("2025-01-06")]*3,
                          "duration": [2, 60, 90]})
        w = weekly_scores(f, np.array([0,1,0]), np.array([.1,.7,.2]), 7, 60, "boost")[0]
        self.assertEqual((w["k"], w["hits"], w["lift"]), (1,1,3))
