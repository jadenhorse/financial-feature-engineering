import json
from pathlib import Path
import unittest

from feature_engineering.run_example import report_demo


class TestExampleReport(unittest.TestCase):
    def test_sample_is_deterministic_and_matches_generated_report(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "sample_report.json"
        sample = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(sample, report_demo())
        self.assertTrue(sample["synthetic"])
        self.assertEqual(len(sample["feature_details"]), sample["summary"]["total_features"])

    def test_sample_aggregates_match_detail_rows(self):
        report = report_demo()
        details = report["feature_details"]
        summary = report["summary"]
        self.assertEqual(summary["avg_iv"], round(sum(x["iv"] for x in details) / len(details), 4))
        self.assertEqual(summary["stable_features"], sum(x["psi"] < .1 for x in details))
        self.assertEqual(summary["unstable_features"], sum(x["psi"] >= .25 for x in details))
        shift = next(x for x in details if x["name"] == "synthetic_constant_shift")
        self.assertEqual(shift["psi"], 18.418839)
