"""Run a small reproducible demonstration with synthetic inputs only."""
import json

from .temporal import TemporalFeatureGenerator
from .behavioral import RFMFeatureGenerator
from .cross import calculate_woe_iv
from .selector import compute_psi, FeatureSelector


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


if __name__ == "__main__":
    print(json.dumps(demo(), ensure_ascii=False, indent=2))
