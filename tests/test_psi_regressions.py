import math
import unittest

from feature_engineering.selector import FeatureSelector, compute_psi


class TestPSIRegression(unittest.TestCase):
    def test_constant_baseline_detects_both_directions(self):
        expected = [5.0] * 20
        manual = round(2 * (1 - .0001) * math.log(1 / .0001), 6)
        self.assertEqual(compute_psi(expected, [6.0] * 20), manual)
        self.assertEqual(compute_psi(expected, [4.0] * 20), manual)
        self.assertEqual(compute_psi(expected, expected), 0)

    def test_missing_bucket_denominator_and_all_missing_baseline(self):
        expected = [10.0] * 10
        actual = [10.0] * 5 + [None, float("nan"), float("inf"), -float("inf"), None]
        manual = round((.5 - 1) * math.log(.5 / 1)
                       + (.5 - .0001) * math.log(.5 / .0001), 6)
        self.assertEqual(compute_psi(expected, actual), manual)
        self.assertGreater(compute_psi([None] * 10, expected), 1)
        self.assertEqual(compute_psi([None] * 10, [float("nan")] * 10), 0)

    def test_missing_values_are_not_discarded_from_both_samples(self):
        expected = [1., 2., None, None]
        actual = [1., 2., float("nan"), float("nan")]
        self.assertEqual(compute_psi(expected, actual), 0)

    def test_nonconstant_reference_bins_remain_fixed(self):
        expected = [0, 1, 2, 3]
        actual = [-100, 2, 3, 100]
        # 2 bins: below 2, at least 2; reference=.5/.5, actual=.25/.75.
        known = round((.25 - .5) * math.log(.25 / .5)
                      + (.75 - .5) * math.log(.75 / .5), 6)
        self.assertEqual(compute_psi(expected, actual, n_bins=2), known)

    def test_large_values_and_deterministic_ties(self):
        self.assertGreater(compute_psi([1e30] * 10, [2e30] * 10), 1)
        expected = [0] * 99 + [1]
        self.assertGreater(compute_psi(expected, [1] * 100), 1)
        self.assertEqual(compute_psi(expected, list(reversed(expected))), 0)

    def test_empty_is_undefined_and_invalid_types_rejected(self):
        for expected, actual in (([], [1]), ([1], []), ([], [])):
            with self.assertRaisesRegex(ValueError, "nonempty"):
                compute_psi(expected, actual)
        for value in ("1", True, complex(1, 2)):
            with self.assertRaisesRegex(ValueError, "real numeric"):
                compute_psi([value], [1])
        for bins in (0, 1, -1, True, 2.5):
            with self.assertRaisesRegex(ValueError, "n_bins"):
                compute_psi([1], [1], bins)

    def test_selector_requires_valid_psi_when_provided(self):
        selector = FeatureSelector()
        self.assertEqual(selector.select({"a": .2}, psi_dict={}), [])
        self.assertEqual(selector.select({"a": .2}), ["a"])
        scores = {"a": .05, "b": -1, "c": -float("inf"), "d": float("nan"), "e": None}
        self.assertEqual(selector.filter_by_psi(scores), ["a"])
        for score in (-1, float("nan"), float("inf"), None, True):
            with self.assertRaises(ValueError):
                selector.psi_stability_level(score)
