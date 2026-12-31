"""加载最优权重，按 CSV 原始顺序输出有训练标签的性质。"""
import argparse
from pathlib import Path

import pandas as pd
import torch

from confidence import TASKS
from train_properties import batches, load_model
from utils.property_data import encode_rows, make_batch


@torch.no_grad()
def predict(csv, checkpoint, output, batch_size=8, device="cpu"):
    path = Path(output)
    if batch_size < 1 or path.suffix != ".csv" or path.resolve() == Path(csv).resolve():
        raise ValueError("请选择新的 CSV 路径和正的批大小")
    model, tokenizer, state = load_model(checkpoint, device)
    frame = pd.read_csv(csv, encoding="utf-8-sig")
    if frame.empty:
        raise ValueError("没有样品")
    rows = frame.to_dict("records")
    library = encode_rows(rows)
    values = {t: [] for t in state["scales"]}
    unknown = 0
    for group in batches(rows, batch_size):
        batch = make_batch(library, tokenizer, group, device)
        unknown += batch["tokens"]["ids"].eq(tokenizer.ids["[UNK]"]).sum().item()
        pred = model(**batch)
        for task, (mean, sd) in state["scales"].items():
            values[task].extend((pred[task].double() * sd + mean).tolist())
    for task, result in values.items():
        frame["预测_" + TASKS[task][0]] = result
    if unknown:
        print("警告，批次内出现未知 Token", unknown)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return frame


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv")
    p.add_argument("checkpoint")
    p.add_argument("output")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cpu")
    predict(**vars(p.parse_args()))
