"""
特征选择器 — 三阶段特征筛选

IV过滤 → 相关性去冗余 → PSI稳定性评估
确保上线特征的质量和可解释性。
"""

import math
from bisect import bisect_right
from numbers import Real
from typing import Optional


class FeatureSelector:
    """三阶段特征选择器"""

    def __init__(
        self,
        min_iv: float = 0.02,
        max_corr: float = 0.7,
        max_psi: float = 0.25,
    ):
        """
        Args:
            min_iv: IV最低阈值（默认0.02，弱预测力下限）
            max_corr: 最大允许相关系数（默认0.7）
            max_psi: 最大允许PSI值（默认0.25，稳定性阈值）
        """
        self.min_iv = min_iv
        self.max_corr = max_corr
        self.max_psi = max_psi

    def filter_by_iv(self, iv_dict: dict[str, float]) -> list[str]:
        """
        第一阶段：IV过滤

        Args:
            iv_dict: {特征名: IV值} 的字典

        Returns:
            通过IV过滤的特征名列表
        """
        return [name for name, iv in iv_dict.items() if iv >= self.min_iv]

    def remove_correlated(
        self,
        features: list[str],
        corr_matrix: dict[str, dict[str, float]],
        iv_dict: Optional[dict[str, float]] = None,
    ) -> list[str]:
        """
        第二阶段：相关性去冗余

        当两个特征相关性超过阈值时，保留IV更高的特征。

        Args:
            features: 待筛选的特征列表
            corr_matrix: 相关系数矩阵 {feat1: {feat2: corr}}
            iv_dict: IV值字典，用于决定保留哪个特征

        Returns:
            去冗余后的特征列表
        """
        # Highest-IV features win first. A discarded feature cannot
        # eliminate another candidate later in the scan.
        ranked = sorted(features, key=lambda f: -iv_dict.get(f, 0)) if iv_dict else features
        selected = []
        for candidate in ranked:
            if any(
                abs(corr_matrix.get(candidate, {}).get(
                    kept, corr_matrix.get(kept, {}).get(candidate, 0)
                )) > self.max_corr
                for kept in selected
            ):
                continue
            selected.append(candidate)

        # Preserve caller order for the returned subset.
        return [feature for feature in features if feature in selected]

    def filter_by_psi(
        self,
        psi_dict: dict[str, float],
        features: Optional[list[str]] = None,
    ) -> list[str]:
        """
        第三阶段：PSI稳定性过滤

        PSI < 0.1: 稳定
        0.1 <= PSI < 0.25: 轻微不稳定
        PSI >= 0.25: 不稳定，应移除

        Args:
            psi_dict: {特征名: PSI值} 的字典
            features: 待筛选的特征列表（默认使用psi_dict的所有key）

        Returns:
            通过PSI过滤的特征名列表
        """
        if features is None:
            features = list(psi_dict.keys())

        return [
            name for name in features
            if name in psi_dict and _valid_psi(psi_dict[name]) and psi_dict[name] < self.max_psi
        ]

    def select(
        self,
        iv_dict: dict[str, float],
        corr_matrix: Optional[dict[str, dict[str, float]]] = None,
        psi_dict: Optional[dict[str, float]] = None,
    ) -> list[str]:
        """
        完整三阶段特征选择

        Args:
            iv_dict: IV值字典
            corr_matrix: 相关系数矩阵（可选）
            psi_dict: PSI值字典（可选）

        Returns:
            最终选中的特征列表
        """
        # 阶段1: IV过滤
        selected = self.filter_by_iv(iv_dict)

        # 阶段2: 相关性去冗余
        if corr_matrix:
            selected = self.remove_correlated(selected, corr_matrix, iv_dict)

        # 阶段3: PSI稳定性
        if psi_dict is not None:
            selected = self.filter_by_psi(psi_dict, selected)

        return selected

    @staticmethod
    def psi_stability_level(psi: float) -> str:
        """判断PSI稳定性等级"""
        if not _valid_psi(psi):
            raise ValueError("PSI must be finite and nonnegative")
        if psi < 0.1:
            return "稳定"
        elif psi < 0.25:
            return "轻微不稳定"
        else:
            return "不稳定"


def _valid_psi(value):
    try:
        return (isinstance(value, Real) and not isinstance(value, bool)
                and math.isfinite(value) and value >= 0)
    except OverflowError:
        return False


def _psi_values(values):
    """Non-finite numeric values and None form an explicit missing bucket."""
    result = []
    for value in values:
        if value is None:
            result.append(None)
        elif isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("PSI inputs must be real numeric values or None")
        elif isinstance(value, int):
            result.append(value)
        else:
            try:
                result.append(value if math.isfinite(value) else None)
            except OverflowError:
                raise ValueError("PSI inputs exceed supported numeric range") from None
    return result


def compute_psi(
    expected: list[float | None],
    actual: list[float | None],
    n_bins: int = 10,
) -> float:
    """Compute PSI using baseline-only bins and a separate missing bucket.

    n_bins is the target number of quantile bins for nonconstant numeric data.
    Ties are never split. Constant baselines use below/equal/above buckets;
    all-missing baselines use a single finite bucket and a missing bucket.
    Empty samples are undefined (ValueError), not zero drift. The original
    0.0001 probability floor is retained for comparison with prior scores.
    """
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 2:
        raise ValueError("n_bins must be an integer of at least 2")
    expected, actual = _psi_values(expected), _psi_values(actual)
    if not expected or not actual:
        raise ValueError("PSI requires nonempty expected and actual samples")

    finite = sorted(v for v in expected if v is not None)
    if not finite:
        n_numeric = 1

        def numeric_bin(value):
            return 0
    elif finite[0] == finite[-1]:
        pivot = finite[0]
        n_numeric = 3

        def numeric_bin(value):
            return 0 if value < pivot else 2 if value > pivot else 1
    else:
        # Use only reference quantiles. No +/- epsilon endpoints that can round
        # back to the same value at large magnitudes. bisect covers both tails.
        # Bound iteration by sample size, so repeated cut points are not created.
        target = min(n_bins, len(finite))
        edges = sorted({finite[(len(finite) * i) // target]
                        for i in range(1, target)
                        if finite[(len(finite) * i) // target] > finite[0]})
        if not edges:
            # Heavy ties can put all requested quantiles at the minimum.
            edges = [finite[-1]]
        n_numeric = len(edges) + 1

        def numeric_bin(value):
            return bisect_right(edges, value)

    def proportions(values):
        counts = [0] * (n_numeric + 1)
        for value in values:
            counts[n_numeric if value is None else numeric_bin(value)] += 1
        return [count / len(values) for count in counts]

    # Keep all records, including missing values, in both denominators.
    exp_props, act_props = proportions(expected), proportions(actual)
    psi = 0.0
    for ep, ap in zip(exp_props, act_props):
        ep, ap = max(ep, 0.0001), max(ap, 0.0001)
        psi += (ap - ep) * math.log(ap / ep)
    return round(psi, 6)
