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

The example uses synthetic data only and prints JSON. No API keys, real customer records or external datasets are needed.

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
| Cross | Categorical/numeric interactions, WOE and IV |
| Behavioral | Recency, frequency, monetary value (RFM) |
| Text | Domain keyword counts, TF-IDF and rule-based labels |
| Selector | IV filter, correlation pruning, PSI stability filter |
| Report | Descriptive summaries, text and JSON output |

Trend is calculated in chronological order, oldest to newest. For missing monthly observations, the slope describes the observed sequence, not calendar-time regression.

## Validation and limitations / 验证与限制

- The tests check implementation behavior on small, controlled examples; they do not establish real-world predictive accuracy or productivity gains.
- Fit transformations on training data only and independently evaluate held-out data. Check leakage, missing values, drift, fairness, calibration, and regulatory requirements before any real-world use.
- IV/PSI thresholds are configurable heuristics, not evidence of suitability for lending decisions.
- Do not upload identifiable customer data, proprietary employer material, or credentials. Use synthetic or appropriately licensed data for contributions.
- This toolkit is a work in progress and not production-certified.

## Contributing / 参与贡献

Small reproducible bug reports, focused regression tests and improvements to examples are welcome. Describe expected and actual behavior, include a minimal synthetic example, and run the tests above before submitting a change.

## License

[MIT](LICENSE)
