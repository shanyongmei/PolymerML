"""第 8 步。共享结构，按性质选择特征，每个有标签的任务单独建头。"""
import torch
from torch import nn

from models.conditions import ConditionedEncoder


class PropertyModel(nn.Module):
    def __init__(self, vocab_size, tasks, width=128, layers=4, dropout=0.1):
        super().__init__()
        self.encoder = ConditionedEncoder(vocab_size, width, layers, dropout)
        self.heads = nn.ModuleDict({
            task: nn.Sequential(nn.Linear(width, width // 2), nn.SiLU(),
                                nn.Linear(width // 2, 1))
            for task in tasks
        })

    def forward(self, **batch):
        x = self.encoder(**batch)
        # 光学性质先用结构向量，避免引入未经确认的测量条件。
        inputs = {"density": "density_features", "tg": "tg_features",
                  "nd": "polymer", "abbe": "polymer"}
        return {t: head(x[inputs[t]]).squeeze(-1) for t, head in self.heads.items()}


def weighted_loss(predictions, tasks, targets, weights):
    """每行只有一个有效标签。权重在整个训练集归一化，批内不再抵消。"""
    total = targets.new_zeros(())
    for task, pred in predictions.items():
        indices = [i for i, name in enumerate(tasks) if name == task]
        if indices:
            errors = nn.functional.smooth_l1_loss(pred[indices], targets[indices],
                                                  reduction="none")
            total = total + (errors * weights[indices]).sum()
    return total / len(tasks)
