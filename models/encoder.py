"""单个重复单元的共享编码器。输入为分词器补零后的整数矩阵。"""
import torch
from torch import nn


class SmilesEncoder(nn.Module):
    def __init__(self, vocab_size, width=128, layers=4, max_length=128, dropout=0.1):
        super().__init__()
        self.token = nn.Embedding(vocab_size, width, padding_idx=0)
        self.position = nn.Embedding(max_length, width)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=4, dim_feedforward=4 * width,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        # PyTorch 会复制第一层，重新初始化各层矩阵以打破相同的初值。
        for weight in self.transformer.parameters():
            if weight.ndim > 1:
                nn.init.xavier_uniform_(weight)

    def forward(self, ids):
        # ids 的形状为 [批大小, 序列长度]。0 仅用于右侧填充。
        if ids.ndim != 2 or ids.size(1) > self.position.num_embeddings:
            raise ValueError("检查输入维度和最大序列长度")
        padding = ids.eq(0)
        if padding.all(dim=1).any():
            raise ValueError("每个重复单元至少需要一个有效 token")

        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.token(ids) + self.position(positions)
        x = self.transformer(x, src_key_padding_mask=padding)

        # 先去掉填充位置的贡献，再按每条序列的真实长度求平均。
        x = x.masked_fill(padding.unsqueeze(-1), 0)
        return x.sum(dim=1) / (~padding).sum(dim=1, keepdim=True)
