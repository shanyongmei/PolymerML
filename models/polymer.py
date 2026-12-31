"""第 6 步。按组成和相邻片段频率汇总共享化学编码器的输出。"""
import math

import torch
from torch import nn

from models.encoder import MultiScaleEncoder


def chain_stats(library, chains):
    """一个样品可包含多条链。只在各自链内统计相邻关系。"""
    return {key: freq for key, _, _, freq in library.count(chains)}


def polymer_batch(library, tokenizer, samples):
    """每个样品用字典表示，例如 {('A',): 2, ('B',): 3, ('A','B'): 1}。"""
    if not samples:
        raise ValueError("批次不能为空")
    # 每个非零片段在整个批次内只编码一次。
    index = {}
    for sample in samples:
        for key, value in sample.items():
            if not isinstance(key, tuple) or not 1 <= len(key) <= 3:
                raise ValueError("片段键应为包含 1 至 3 个单元名的元组")
            if not math.isfinite(value) or value < 0:
                raise ValueError("频率必须为有限非负数")
            if value > 0:
                index.setdefault(key, len(index))

    # 三行分别对应组成、二元组、三元组，每行独立归一化。
    weights = torch.zeros(len(samples), 3, len(index))
    for i, sample in enumerate(samples):
        for key, value in sample.items():
            if value > 0:
                weights[i, len(key) - 1, index[key]] = value
    totals = weights.sum(dim=2, keepdim=True)
    if (totals[:, 0] == 0).any() or not torch.isfinite(totals).all():
        raise ValueError("每个样品必须提供正的组成总量，各阶总量需有限")
    weights = weights / totals.masked_fill(totals == 0, 1)
    fragments = [library.get(key) for key in index]
    return dict(tokens=tokenizer.batch(fragments), weights=weights)


class PolymerEncoder(nn.Module):
    def __init__(self, vocab_size, width=128, layers=4, dropout=0.1):
        super().__init__()
        self.chemical = MultiScaleEncoder(vocab_size, width, layers, dropout=dropout)
        # 三个向量和三个是否提供该阶统计的标记。
        self.fuse = nn.Linear(3 * width + 3, width)

    def forward(self, tokens, weights):
        fragments = self.chemical(**tokens)["global"]
        levels = weights @ fragments  # [样品数, 3, 隐藏维度]
        present = weights.sum(dim=-1) > 0
        features = torch.cat([levels.flatten(1), present.to(levels.dtype)], dim=1)
        return dict(polymer=self.fuse(features), levels=levels, present=present)
