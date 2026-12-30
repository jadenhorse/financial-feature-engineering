"""Run a small reproducible demonstration with synthetic inputs only."""
import argparse
import json

from .temporal import TemporalFeatureGenerator
from .behavioral import RFMFeatureGenerator
from .cross import calculate_woe_iv
from .selector import compute_psi, FeatureSelector
from .report import FeatureReportGenerator


def demo():
    temporal = TemporalFeatureGenerator(windows=[1, 3]).generate([100, 200, 300])
    rfm = RFMFeatureGenerator().compute_rfm(
        [{"date": "2026-06-15", "amount": 100},
         {"date": "2026-06-20", "amount": 200}],
        reference_date="2026-07-01",
    )
    woe, iv = calculate_woe_iv([0, 0, 1, 0, 1, 1], ["A", "A", "A", "B", "B", "B"], min_samples=3)
    psi = compute_psi([1, 2, 3, 4] * 10, [1, 2, 3, 4] * 10, n_bins=4)
    return {"synthetic": True, "temporal": temporal, "rfm": rfm,
            "woe": woe, "iv": iv, "psi": psi,
            "selected": FeatureSelector().select({"category": iv}, psi_dict={"category": psi})}


def report_demo():
    """Generate an explicitly synthetic, deterministic IV/PSI report."""
    labels = [0, 0, 0, 1, 0, 1, 1, 1]
    reference = {
        "synthetic_separation": [1, 1, 1, 1, 2, 2, 2, 2],
        "synthetic_no_separation": [1, 2, 1, 2, 2, 1, 2, 1],
        "synthetic_constant_shift": [5] * 8,
    }
    observed = dict(reference, synthetic_constant_shift=[6] * 8)
    iv = {name: calculate_woe_iv(labels, values, min_samples=2)[1]
          for name, values in reference.items()}
    psi = {name: compute_psi(values, observed[name], n_bins=4)
           for name, values in reference.items()}
    report = FeatureReportGenerator().generate(
        iv, psi, feature_descriptions={
            "synthetic_separation": "Synthetic labels with different group proportions.",
            "synthetic_no_separation": "Synthetic labels with equal group proportions.",
            "synthetic_constant_shift": "Synthetic constant shifts from 5 to 6.",
        },
    )
    # Fixture timestamp, not the time of real data collection.
    report["report_time"] = "2026-01-01T00:00:00+00:00"
    return {"synthetic": True, "fixture": "Deterministic example; no customer data.", **report}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the synthetic feature engineering example.")
    parser.add_argument("--report", action="store_true", help="emit the reproducible synthetic IV/PSI report")
    args = parser.parse_args(argv)
    print(json.dumps(report_demo() if args.report else demo(), ensure_ascii=False,
                     indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
