"""在编码器后面接一个小型回归头，每个均聚物输出一个标准化密度。"""
from torch import nn

from .encoder import SmilesEncoder


class DensityModel(nn.Module):
    def __init__(self, vocab_size, width=128, layers=4, dropout=0.1):
        super().__init__()
        self.encoder = SmilesEncoder(vocab_size, width, layers, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, ids):
        features = self.encoder(ids)  # [批大小, width]
        return self.head(features).squeeze(-1)  # [批大小]
