"""
交叉特征编码器 — WOE/IV编码与特征交叉

提供WOE（Weight of Evidence）编码和IV（Information Value）评估，
支持类别变量与数值变量的自动交叉特征生成。
"""

import json
import math
from collections import defaultdict

_OTHER = "__other__"
_MISSING = "__missing__"


def _category_key(value):
    if value is None:
        return _MISSING
    key = str(value)
    # Reserve sentinel names without colliding with literal category names.
    return "\\" + key if key in {_OTHER, _MISSING} or key.startswith("\\") else key


def _pair_key(category, value):
    return json.dumps([_category_key(category), _category_key(value)],
                      ensure_ascii=False, separators=(",", ":"))


def _validate(labels, values, n_bins, min_samples):
    if len(labels) != len(values):
        raise ValueError("labels and values must have equal length")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("labels must contain only 0 and 1")
    for name, setting in (("n_bins", n_bins), ("min_samples", min_samples)):
        if not isinstance(setting, int) or isinstance(setting, bool) or setting < 1:
            raise ValueError(f"{name} must be a positive integer")


def _woe_from_bins(labels, bins):
    total_good = sum(y == 0 for y in labels)
    total_bad = sum(y == 1 for y in labels)
    if not total_good or not total_bad:
        return {}, 0.0
    if sum(a + b for a, b in bins.values()) != len(labels):
        raise ValueError("bin counts must conserve every observation")
    woe_dict, iv_total = {}, 0.0
    for key, (good, bad) in bins.items():
        good_rate = max(good / total_good, 0.0001)
        bad_rate = max(bad / total_bad, 0.0001)
        woe = math.log(good_rate / bad_rate)
        woe_dict[key] = round(woe, 6)
        iv_total += (good_rate - bad_rate) * woe
    return woe_dict, round(iv_total, 6)


def _as_numeric(values):
    result = []
    for value in values:
        if value is None:
            result.append(None)
            continue
        try:
            converted = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        result.append(converted if math.isfinite(converted) else None)
    return result


def calculate_woe_iv(
    labels: list[int],
    values: list,
    n_bins: int = 10,
    min_samples: int = 30,
    *,
    categorical: bool = False,
) -> tuple[dict, float]:
    """Estimate WOE/IV on binary training labels (0=good, 1=bad).

    Numeric bins are equal-frequency approximations that never split identical
    values. They are half-open intervals, with unbounded outer edges. Small
    samples are merged; missing/non-finite numeric values get a separate bin.
    Set categorical=True to treat numeric-looking categories as categories.
    A single-class input has undefined WOE and returns an empty mapping, 0 IV.
    """
    _validate(labels, values, n_bins, min_samples)
    numeric = None if categorical else _as_numeric(values)
    bins = (_bin_numeric(numeric, labels, n_bins, min_samples)
            if numeric is not None else _bin_categorical(values, labels, min_samples))
    return _woe_from_bins(labels, bins)


def _bin_numeric(values, labels, n_bins, min_samples):
    """Group all ties, then construct count-conserving ordered intervals."""
    groups = defaultdict(lambda: [0, 0])
    missing = [0, 0]
    for value, label in zip(values, labels):
        target = missing if value is None or not math.isfinite(value) else groups[value]
        target[int(label)] += 1
    sorted_groups = sorted(groups.items())
    total = sum(sum(counts) for _, counts in sorted_groups)
    target_size = max(min_samples, math.ceil(total / n_bins))
    bins, lower, consumed, current = {}, "-inf", 0, [0, 0]
    for i, (_, counts) in enumerate(sorted_groups):
        current[0] += counts[0]
        current[1] += counts[1]
        consumed += sum(counts)
        if (i + 1 < len(sorted_groups) and len(bins) < n_bins - 1
                and sum(current) >= target_size and total - consumed >= min_samples):
            upper = repr(sorted_groups[i + 1][0])
            bins[f"[{lower}, {upper})"] = tuple(current)
            lower, current = upper, [0, 0]
    if sum(current):
        bins[f"[{lower}, inf)"] = tuple(current)
    if sum(missing):
        bins[_MISSING] = tuple(missing)
    return bins


def _bin_categorical(values, labels, min_samples):
    bins = defaultdict(lambda: [0, 0])
    for value, label in zip(values, labels):
        bins[_category_key(value)][int(label)] += 1
    kept, other = {}, [0, 0]
    for key, counts in bins.items():
        if sum(counts) < min_samples:
            other[0] += counts[0]
            other[1] += counts[1]
        else:
            kept[key] = tuple(counts)
    if sum(other):
        kept[_OTHER] = tuple(other)
    return kept


class CrossFeatureEncoder:
    """Fit categorical and exact category × value WOE on training data only."""

    def __init__(self, min_iv: float = 0.02):
        self.min_iv = min_iv
        self.woe_mappings: dict[str, tuple[dict, float]] = {}
        self._feature_columns: dict[str, tuple[str, str | None]] = {}

    def fit(self, data, cat_cols, num_cols, label_col="label"):
        labels = [row[label_col] for row in data]
        mappings, columns, seen = {}, {}, set()

        def add(name, values, cat_col, num_col=None):
            if name in seen:
                raise ValueError(f"duplicate feature name: {name}")
            seen.add(name)
            woe, iv = calculate_woe_iv(labels, values, categorical=True)
            if woe and iv >= self.min_iv:
                mappings[name] = (woe, iv)
                columns[name] = (cat_col, num_col)

        for cat_col in cat_cols:
            cat_values = [row.get(cat_col, "") for row in data]
            add(cat_col, cat_values, cat_col)
            for num_col in num_cols:
                name = f"{cat_col}_{num_col}"
                values = [_pair_key(cat, row.get(num_col, 0))
                          for cat, row in zip(cat_values, data)]
                add(name, values, cat_col, num_col)

        # A fresh fit replaces learned mappings, including removed features.
        self.woe_mappings, self._feature_columns = mappings, columns
        return self

    def transform(self, data):
        result = []
        for row in data:
            transformed = dict(row)
            for name, (mapping, _) in self.woe_mappings.items():
                cat_col, num_col = self._feature_columns[name]
                category = row.get(cat_col, "")
                key = (_category_key(category) if num_col is None else
                       _category_key(_pair_key(category, row.get(num_col, 0))))
                transformed[f"{name}_woe"] = mapping.get(key, mapping.get(_OTHER, 0.0))
            result.append(transformed)
        return result

    def get_iv_summary(self) -> dict[str, float]:
        return {name: iv for name, (_, iv) in self.woe_mappings.items()}


def iv_strength(iv: float) -> str:
    """判断IV值的预测力强度"""
    if iv < 0.02:
        return "无预测力"
    elif iv < 0.1:
        return "弱预测力"
    elif iv < 0.3:
        return "中预测力"
    else:
        return "强预测力"
