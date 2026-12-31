"""用相同结构划分对照等权、全加权、仅密度加权。"""
import argparse
from pathlib import Path

import pandas as pd
import torch

from train_properties import train


def compare(csv, folder, seeds, epochs, device):
    folder = Path(folder)
    records = []
    for seed in seeds:
        reference = None
        for name, options in [("equal", {"uniform": True}), ("pc", {}),
                              ("partial", {"uniform_tasks": ["tg"]})]:
            path = folder / f"{name}_{seed}.pt"
            train(csv, path, small=True, seed=seed, epochs=epochs, device=device,
                  tasks=["density", "tg"], **options)
            data = pd.read_csv(path.with_suffix(".validation.csv"))
            keys = data[["task", "family", "actual", "source"]]
            if reference is not None and not keys.equals(reference):
                raise ValueError("验证样品不一致，停止比较")
            reference = keys
            history = pd.read_csv(path.with_suffix(".history.csv"))
            best = int(history.loc[history.normalized_mae.idxmin(), "epoch"])
            for task, group in data.groupby("task"):
                error = group.predicted - group.actual
                records.append(dict(seed=seed, method=name, epoch=best, task=task,
                                    n=len(group), mae=error.abs().mean(),
                                    baseline=(group.baseline - group.actual).abs().mean(),
                                    rmse=error.pow(2).mean() ** 0.5))
            pd.DataFrame(records).to_csv(folder / "results.csv", index=False)
    print(pd.DataFrame(records).groupby(["method", "task"])[["mae", "baseline"]].mean())


if __name__ == "__main__":
    torch.set_num_threads(min(4, torch.get_num_threads()))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv")
    p.add_argument("folder")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 123])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    compare(**vars(p.parse_args()))
