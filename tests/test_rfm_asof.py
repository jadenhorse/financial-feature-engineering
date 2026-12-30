import math
import unittest

from feature_engineering.behavioral import RFMFeatureGenerator


class TestRFMAsOf(unittest.TestCase):
    def setUp(self):
        self.gen = RFMFeatureGenerator(windows=[7, 30])
        self.ref = "2026-07-01"

    def test_future_events_cannot_change_any_feature(self):
        past = [{"date": "2026-06-30", "amount": 10},
                {"date": "2026-06-10", "amount": 20}]
        future = [{"date": "2026-07-02", "amount": 999},
                  {"date": "2026-08-15", "amount": 3000}]
        self.assertEqual(self.gen.compute_rfm(past + future, self.ref),
                         self.gen.compute_rfm(past, self.ref))

    def test_inclusive_reference_day_and_window_boundary(self):
        events = [{"date": "2026-06-23", "amount": 100},
                  {"date": "2026-07-01", "amount": 10},
                  {"date": "2026-06-24", "amount": 20}]
        f = self.gen.compute_rfm(events, self.ref)
        self.assertEqual(f["recency_days"], 0)
        self.assertEqual(f["frequency"], 3)
        self.assertEqual((f["freq_7d"], f["amt_7d"], f["amt_avg_7d"]), (2, 30, 15))
        self.assertEqual(f["amt_30d"], 130)
        self.assertAlmostEqual(f["monetary_decay"],
                               round(100 * math.exp(-.1 * 8 / 30)
                                     + 20 * math.exp(-.1 * 7 / 30) + 10, 2))

    def test_future_only_and_empty_share_full_schema(self):
        future = [{"date": "2026-07-02", "amount": 999}]
        empty = self.gen.compute_rfm([], self.ref)
        self.assertEqual(self.gen.compute_rfm(future, self.ref), empty)
        self.assertEqual(empty["recency_days"], -1)
        self.assertEqual(empty["freq_7d"], 0)
        self.assertEqual(empty["amt_avg_30d"], 0)
        present = self.gen.compute_rfm([{"date": self.ref, "amount": 10}], self.ref)
        self.assertEqual(set(empty), set(present))

    def test_batch_has_uniform_schema_for_all_users(self):
        result = self.gen.batch_compute({
            "past": [{"date": "2026-06-30", "amount": 5}],
            "future": [{"date": "2026-07-02", "amount": 99}],
            "empty": [],
        }, self.ref)
        self.assertEqual(set(result["past"]), set(result["empty"]))
        self.assertEqual(result["future"], result["empty"])

    def test_undated_events_rejected_not_imputed_to_cutoff(self):
        for event in ({}, {"date": None}, {"date": "2026-02-30"}):
            with self.subTest(event=event), self.assertRaisesRegex(ValueError, "valid YYYY-MM-DD"):
                self.gen.compute_rfm([event], self.ref)

    def test_invalid_asof_amount_is_rejected(self):
        for amount in (None, float("nan"), float("inf"), True, "5"):
            with self.subTest(amount=amount), self.assertRaisesRegex(ValueError, "finite numeric"):
                self.gen.compute_rfm([{"date": self.ref, "amount": amount}], self.ref)

    def test_future_amount_not_inspected_and_no_mutation(self):
        future = {"date": "2026-07-02", "amount": "unavailable"}
        past = {"date": self.ref, "amount": -7}
        events = [future, past]
        result = self.gen.compute_rfm(events, self.ref)
        self.assertEqual(result["monetary_total"], -7)
        self.assertEqual(events, [future, past])

    def test_invalid_configuration(self):
        for decay in (-1, float("inf"), float("nan"), True):
            with self.subTest(decay=decay), self.assertRaises(ValueError):
                RFMFeatureGenerator(decay_lambda=decay)
        for windows in ([0], [-1], [True], [0.5]):
            with self.subTest(windows=windows), self.assertRaises(ValueError):
                RFMFeatureGenerator(windows=windows)
