import math
import unittest

from feature_engineering.cross import (
    CrossFeatureEncoder, _bin_categorical, _bin_numeric, calculate_woe_iv,
)


class TestWOERegression(unittest.TestCase):
    def test_ties_preserve_all_records_and_iv(self):
        values = [1.0] * 40 + [2.0] * 40
        labels = [0] * 30 + [1] * 10 + [0] * 10 + [1] * 30
        bins = _bin_numeric(values, labels, 10, 30)
        self.assertEqual(sum(a + b for a, b in bins.values()), 80)
        self.assertEqual(list(bins.values()), [(30, 10), (10, 30)])
        mapping, iv = calculate_woe_iv(labels, values)
        self.assertEqual(mapping["[-inf, 2.0)"], round(math.log(3), 6))
        self.assertAlmostEqual(iv, math.log(3), places=6)

    def test_close_values_do_not_collide(self):
        bins = _bin_numeric([1.001, 1.002, 1.003, 1.004], [0, 1, 0, 1], 4, 1)
        self.assertEqual(len(bins), 4)
        self.assertEqual(sum(a + b for a, b in bins.values()), 4)

    def test_min_samples_and_max_bins(self):
        for size in range(1, 100):
            values = list(map(float, range(size)))
            bins = _bin_numeric(values, [i % 2 for i in range(size)], 7, 9)
            self.assertLessEqual(len(bins), 7)
            self.assertEqual(sum(a+b for a,b in bins.values()), size)
            if len(bins) > 1:
                self.assertTrue(all(a+b >= 9 for a,b in bins.values()))

    def test_numeric_missing(self):
        mapping, iv = calculate_woe_iv([0, 1, 0, 1], [1, 2, None, float("nan")], min_samples=1)
        self.assertIn("__missing__", mapping)
        self.assertEqual(mapping["__missing__"], 0)

    def test_invalid_settings_and_labels(self):
        for kwargs in ({"n_bins": 0}, {"min_samples": 0}, {"n_bins": 1.5}):
            with self.assertRaises(ValueError):
                calculate_woe_iv([0, 1], [1, 2], **kwargs)
        with self.assertRaises(ValueError):
            calculate_woe_iv([0, 2], [1, 2])

    def test_category_sentinel_does_not_collide(self):
        values = ["__other__"] * 30 + ["rare", "rare2"]
        labels = [0, 1] * 16
        bins = _bin_categorical(values, labels, 30)
        self.assertEqual(len(bins), 2)
        self.assertEqual(bins["__other__"], (1, 1))
        self.assertEqual(bins["\\__other__"], (15, 15))

    def test_numeric_looking_categories_and_cross_transform(self):
        data = ([{"grade": "1", "amount": 10, "label": 0}] * 30 +
                [{"grade": "1", "amount": 10, "label": 1}] * 10 +
                [{"grade": "11", "amount": 20, "label": 0}] * 10 +
                [{"grade": "11", "amount": 20, "label": 1}] * 30)
        encoder = CrossFeatureEncoder().fit(data, ["grade"], ["amount"])
        rs = encoder.transform([{"grade":"1","amount":10}, {"grade":"11","amount":20},
                                {"grade":"1","amount":20}, {"grade":"111","amount":10}])
        self.assertGreater(rs[0]["grade_woe"], 0)
        self.assertLess(rs[1]["grade_woe"], 0)
        self.assertGreater(rs[0]["grade_amount_woe"], 0)
        self.assertLess(rs[1]["grade_amount_woe"], 0)
        self.assertEqual(rs[2]["grade_amount_woe"], 0)
        self.assertEqual(rs[3]["grade_woe"], 0)

    def test_refit_removes_previous_features(self):
        data = [{"a":"x", "b":"p", "label":0}]*30+[{"a":"y", "b":"q", "label":1}]*30
        encoder = CrossFeatureEncoder().fit(data, ["a"], [])
        self.assertIn("a", encoder.get_iv_summary())
        encoder.fit(data, ["b"], [])
        self.assertNotIn("a", encoder.get_iv_summary())

    def test_atomic_fit_rejects_colliding_column_names(self):
        data = [{"a":"a", "b":1, "a_b":"k", "label":0}]*30+[
                {"a":"c", "b":2, "a_b":"q", "label":1}]*30
        with self.assertRaises(ValueError):
            CrossFeatureEncoder().fit(data, ["a", "a_b"], ["b"])
