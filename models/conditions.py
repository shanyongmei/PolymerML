"""第 7 步。把已知条件接在第 6 步的聚合物向量之后。"""
import math

import torch
from torch import nn

from models.polymer import PolymerEncoder


def _positive(row, field):
    value = row.get(field)
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    number = float(value)
    if math.isnan(number):
        return None
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{field} 必须是有限正数")
    return number


def cooling_rate(row):
    """优先读取 K/h。确认整个区间的步数对应降温耗时后，才允许换算。"""
    rate = _positive(row, "cooling_rate_K_h")
    if rate is not None or row.get("cooling_mode") != "interval_average":
        return rate
    delta = _positive(row, "Tg降温间隔(K)")
    steps = _positive(row, "Tg每区间步数")
    dt = _positive(row, "time_step_fs")
    if None in (delta, steps, dt):
        return None
    return delta * 3.6e18 / (steps * dt)


def condition_batch(rows):
    """列顺序为 DP、平衡温度、平衡压力、降温速率。NaN 表示未知。"""
    if not rows:
        raise ValueError("条件批次不能为空")
    values = []
    for row in rows:
        dp = _positive(row, "聚合度DP")
        temp = _positive(row, "平衡温度(K)")
        pressure = _positive(row, "平衡压力(atm)")
        rate = cooling_rate(row)
        # 固定参考尺度避免依赖同批次的其他样品。
        values.append([
            math.log10(dp) if dp else math.nan,
            temp / 300 if temp else math.nan,
            math.log10(pressure) if pressure else math.nan,
            math.log10(rate) / 10 if rate else math.nan,
        ])
    return torch.tensor(values, dtype=torch.float32)


class ConditionedEncoder(nn.Module):
    def __init__(self, vocab_size, width=128, layers=4, dropout=0.1):
        super().__init__()
        self.structure = PolymerEncoder(vocab_size, width, layers, dropout)
        # 各条件附带一个已知标记。小型非线性层允许条件与结构相互作用。
        self.density = nn.Sequential(nn.Linear(width + 6, width), nn.SiLU())
        self.tg = nn.Sequential(nn.Linear(width + 4, width), nn.SiLU())

    def forward(self, tokens, weights, conditions):
        if conditions.shape != (weights.shape[0], 4) or torch.isinf(conditions).any():
            raise ValueError("每个样品需要四列条件，未知值用 NaN")
        out = self.structure(tokens, weights)
        h = out["polymer"]
        known = ~conditions.isnan()
        values = conditions.masked_fill(~known, 0).to(h.dtype)

        def combine(columns):
            return torch.cat([h, values[:, columns], known[:, columns].to(h.dtype)], dim=1)

        out["condition_mask"] = known
        out["density_features"] = self.density(combine([0, 1, 2]))
        out["tg_features"] = self.tg(combine([0, 3]))
        return out
