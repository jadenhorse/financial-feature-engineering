# Financial Feature Engineering Toolkit

**Lightweight, interpretable feature engineering for tabular financial data.**  
面向金融数据分析的轻量级可解释特征工程工具包。

Python 3.10+ · MIT · No runtime dependencies

This repository provides experimental Python utilities for computing time-series statistics, categorical cross-features, RFM behavior features, keyword-based text features, and IV/PSI-based diagnostics. It is intended for learning, prototyping and reproducible experiments, not automated lending decisions.

## Quick start / 快速开始

```bash
git clone https://github.com/jadenhorse/financial-feature-engineering.git
cd financial-feature-engineering
python -m feature_engineering.run_example
python -m unittest discover -s tests -v
```

The example uses synthetic data only and prints JSON. No API keys, real customer records or external datasets are needed. To install from the repository (not from PyPI):

```bash
python -m pip install .
financial-feature-demo
financial-feature-demo --report
```

The `--report` example generates [examples/sample_report.json](examples/sample_report.json)
from deterministic synthetic observations and labels. Its numbers are computed by the
toolkit and the timestamp is a fixture marker, not a real reporting date.
To regenerate the exact example from the checkout, run
`python -m feature_engineering.run_example --report > examples/sample_report.json`.

```python
from feature_engineering import TemporalFeatureGenerator

features = TemporalFeatureGenerator(windows=[3]).generate([100, 200, 300])
assert features["mean_3"] == 200
assert features["trend_3"] == 100
```

## What's included / 功能

| Module | Components |
|---|---|
| Temporal | Rolling monthly mean, sample standard deviation, extrema, trend, CV |
| Cross | Numeric WOE/IV bins and exact categorical/value interactions |
| Behavioral | Recency, frequency, monetary value (RFM) |
| Text | Domain keyword counts, TF-IDF and rule-based labels |
| Selector | IV filter, correlation pruning, PSI stability filter |
| Report | Descriptive summaries, text and JSON output |

Trend is calculated in chronological order, oldest to newest. For missing monthly observations, the slope describes the observed sequence, not calendar-time regression.

## RFM cutoff semantics / 行为特征时点

Pass an explicit `reference_date="YYYY-MM-DD"` when reproducing training or
evaluation samples. All events after that day are excluded from **every**
statistic (including decay, frequency and amounts). Day zero and the window
boundary (`0 <= age_days <= window`) are inclusive. Empty or future-only
histories use recency -1 and zero for every configured window, with the same
feature names as nonempty histories. Invalid or missing event dates and
non-finite or non-numeric amounts in the included history raise an error;
missing amount keys retain the previous zero default.

Dates alone cannot establish when an event was actually known. For
point-in-time model evaluation, also ensure the input reflects information
available by the cutoff (late-arriving records and intraday cutoffs must be
handled upstream). Recompute historical features and refit after upgrading
if a prior run included post-cutoff events.

## WOE / IV behavior

Numeric WOE uses non-overlapping, half-open interval bins with unbounded outer
edges. Equal values are kept together and every observation is counted.
The requested minimum sample size applies to finite numeric bins whenever the
sample size permits; the missing/non-finite bucket is reported separately.

Use `calculate_woe_iv(labels, values, categorical=True)` for numeric-looking
categorical labels. `CrossFeatureEncoder` fits categorical and exact category ×
value mappings on the training set, then applies exact matches to unlabeled rows.
Unseen values fall back to the learned small-category bucket (or neutral zero).
The exact-value cross is intentionally simple; it is not a continuous numeric
cross model. Refit on a new training set replaces the old mapping.

IV uses a small probability floor for zero counts. A single-class input returns
an empty mapping and zero IV. These are exploratory diagnostics; estimate
out-of-sample performance and calibration separately.

## PSI drift diagnostics / 稳定性监控

`compute_psi(expected, actual, n_bins=10)` compares two nonempty numeric
samples (reference and observed). Quantile cut points are learned only from the
reference data, repeated cut points are deduplicated, and ties are not split.
Constant reference samples use explicit below/equal/above groups to detect
shifts away from the constant. Missing values (`None`, NaN, +/- infinity)
use their own group and remain in both sample denominators. For an all-missing
reference sample, the available groups are finite and missing.

Empty samples now raise `ValueError` instead of returning an apparently stable
zero; invalid nonnumeric inputs also raise. The existing 0.0001 probability
floor is retained; updated binning can change scores, so recompute baselines
and revalidate thresholds before comparing old and new monitoring runs.
`FeatureSelector.select(..., psi_dict={})` now excludes features without an
available PSI score, whereas `psi_dict=None` explicitly skips PSI filtering.
Invalid or negative PSI values do not pass the filter.

PSI captures changes in binned empirical distributions; it cannot determine
causes or guarantee prediction stability. Quantile bins may hide changes
within a bin. Review sample size, missingness and model performance separately.

## Validation and limitations / 验证与限制

- The tests check implementation behavior on small, controlled examples; they do not establish real-world predictive accuracy or productivity gains.
- Fit transformations on training data only and independently evaluate held-out data. Check leakage, missing values, drift, fairness, calibration, and regulatory requirements before any real-world use.
- IV/PSI thresholds are configurable heuristics, not evidence of suitability for lending decisions.
- Do not upload identifiable customer data, proprietary employer material, or credentials. Use synthetic or appropriately licensed data for contributions.
- This toolkit is a work in progress and not production-certified.

## Contributing / 参与贡献

Small reproducible bug reports, focused regression tests and improvements to examples are welcome. Describe expected and actual behavior, include a minimal synthetic example, and run the tests above before submitting a change.

To verify a release locally, install build tools once (`python -m pip install "setuptools>=77" wheel`)
and run `python scripts/check_release.py`. This checks unit tests, builds a wheel with
package-index access disabled, installs it in a fresh virtual environment without
runtime dependencies, and verifies both installed synthetic examples outside the
source checkout. GitHub Actions runs the same checks on Python 3.10, 3.12 and 3.13.
Only the initial build-tool setup requires network access.

## License

[MIT](LICENSE)
