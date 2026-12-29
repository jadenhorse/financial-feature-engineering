import unittest

from feature_engineering.temporal import TemporalFeatureGenerator
from feature_engineering.selector import FeatureSelector
from feature_engineering.run_example import demo


class TestRegressions(unittest.TestCase):
    def test_chronological_trend(self):
        gen = TemporalFeatureGenerator(windows=[3])
        self.assertEqual(gen.generate([100, 200, 300])["trend_3"], 100)
        self.assertEqual(gen.generate([300, 200, 100])["trend_3"], -100)
        self.assertEqual(gen.generate({3: 300, 1: 100, 2: 200})["trend_3"], 100)

    def test_discarded_feature_cannot_eliminate_another(self):
        corr = {"a": {"b": .9, "c": .9}, "b": {"c": .1}}
        self.assertEqual(FeatureSelector().remove_correlated(
            ["a", "b", "c"], corr, {"a": .3, "b": .5, "c": .2}
        ), ["b", "c"])

    def test_sparse_reverse_correlation(self):
        self.assertEqual(FeatureSelector().remove_correlated(
            ["a", "b"], {"b": {"a": -.9}}, {"a": .5, "b": .3}
        ), ["a"])

    def test_demo(self):
        result = demo()
        self.assertTrue(result["synthetic"])
        self.assertEqual(result["temporal"]["trend_3"], 100)
        self.assertEqual(result["psi"], 0)
