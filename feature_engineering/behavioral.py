"""
RFM特征生成器 — 行为序列特征

基于RFM（Recency/Frequency/Monetary）模型，
支持指数衰减加权和多窗口行为特征生成。
"""

import math
from datetime import datetime, date
from typing import Optional


class RFMFeatureGenerator:
    """RFM行为特征生成器 — 从用户行为日志中提取RFM及衍生特征"""

    def __init__(self, decay_lambda: float = 0.1, windows: Optional[list[int]] = None):
        """
        Args:
            decay_lambda: 时间衰减系数，越大衰减越快
            windows: 统计窗口列表（天数），默认[7, 30, 90, 180]
        """
        try:
            valid_decay = (isinstance(decay_lambda, (int, float))
                           and not isinstance(decay_lambda, bool)
                           and math.isfinite(decay_lambda) and decay_lambda >= 0)
        except OverflowError:
            valid_decay = False
        if not valid_decay:
            raise ValueError("decay_lambda must be finite and nonnegative")
        self.decay_lambda = decay_lambda
        self.windows = list(windows or [7, 30, 90, 180])
        if any(isinstance(w, bool) or not isinstance(w, int) or w <= 0 for w in self.windows):
            raise ValueError("windows must contain positive integer days")

    def compute_rfm(
        self,
        events: list[dict],
        reference_date: Optional[str] = None,
    ) -> dict:
        """
        计算单个用户的RFM特征

        Args:
            events: 行为事件列表，每个事件包含 date, amount 字段
            reference_date: 参考日期（默认今天），含当天且排除未来事件

        Returns:
            RFM特征字典
        """
        # The reference day is inclusive and must be evaluated before aggregating
        # any behavior; transactions after it would leak future information.
        ref = (datetime.strptime(reference_date, "%Y-%m-%d").date()
               if reference_date is not None else date.today())
        history = []
        for event in events:
            try:
                event_day = datetime.strptime(event["date"], "%Y-%m-%d").date()
            except (KeyError, TypeError, ValueError):
                raise ValueError("each event needs a valid YYYY-MM-DD date") from None
            age = (ref - event_day).days
            if age < 0:
                continue
            amount = event.get("amount", 0)
            try:
                valid = (isinstance(amount, (int, float)) and not isinstance(amount, bool)
                         and math.isfinite(amount))
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError("event amount must be finite numeric data")
            history.append((age, amount))
        if not history:
            return self._empty_rfm()

        history.sort(key=lambda record: record[0])
        recency = history[0][0]
        amounts = [amount for _, amount in history]
        frequency = len(history)
        monetary = sum(amounts)
        decay_amounts = [
            amount * math.exp(-self.decay_lambda * (age / 30))
            for age, amount in history
        ]

        decay_monetary = sum(decay_amounts)

        # 平均金额
        avg_amount = monetary / frequency if frequency > 0 else 0

        # 金额标准差
        if frequency > 1:
            variance = sum((a - avg_amount) ** 2 for a in amounts) / (frequency - 1)
            amount_std = math.sqrt(variance)
        else:
            amount_std = 0.0

        features = {
            "recency_days": recency,
            "frequency": frequency,
            "monetary_total": round(monetary, 2),
            "monetary_avg": round(avg_amount, 2),
            "monetary_std": round(amount_std, 2),
            "monetary_decay": round(decay_monetary, 2),
            "monetary_max": round(max(amounts), 2) if amounts else 0,
            "monetary_min": round(min(amounts), 2) if amounts else 0,
        }

        # 多窗口行为特征
        for window in self.windows:
            w_amounts = [amount for age, amount in history if age <= window]
            w_freq = len(w_amounts)
            w_total = sum(w_amounts)

            features[f"freq_{window}d"] = w_freq
            features[f"amt_{window}d"] = round(w_total, 2)
            features[f"amt_avg_{window}d"] = round(w_total / w_freq, 2) if w_freq > 0 else 0

        return features

    def batch_compute(
        self,
        user_events: dict[str, list[dict]],
        reference_date: Optional[str] = None,
    ) -> dict[str, dict]:
        """
        批量计算多用户RFM特征

        Args:
            user_events: {user_id: [events]} 的字典
            reference_date: 参考日期

        Returns:
            {user_id: {rfm_features}} 的字典
        """
        # Every user in a batch shares the same as-of day, even at midnight.
        ref = reference_date if reference_date is not None else date.today().isoformat()
        results = {}
        for user_id, events in user_events.items():
            results[user_id] = self.compute_rfm(events, ref)
        return results

    def _empty_rfm(self) -> dict:
        features = {
            "recency_days": -1,
            "frequency": 0,
            "monetary_total": 0.0,
            "monetary_avg": 0.0,
            "monetary_std": 0.0,
            "monetary_decay": 0.0,
            "monetary_max": 0.0,
            "monetary_min": 0.0,
        }
        for window in self.windows:
            features[f"freq_{window}d"] = 0
            features[f"amt_{window}d"] = 0.0
            features[f"amt_avg_{window}d"] = 0.0
        return features
