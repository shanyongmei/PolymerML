"""均聚物密度入门实验。仅适用于同一模拟协议下的小型 CSV。"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from confidence import TASKS, score, summarize
from models.density import DensityModel
from models.tokenizer import SmilesTokenizer


def read_samples(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    if "data_source" in df and not df["data_source"].eq("MD").all():
        raise ValueError("含实验数据时请用 --mode uniform 或 weighted")
    key, target = "单体1_SMILES", "平衡密度(g/cm³)"
    if not df["共聚类型"].eq("homo").all():
        raise ValueError("当前模型只能读取均聚物")
    if df[[key, target, "聚合度DP"]].isna().any().any():
        raise ValueError("结构、密度或 DP 缺失")
    df[key] = df[key].str.strip()
    for col in ["端基", "平衡温度(K)", "平衡压力(atm)", "力场", "电荷方法", "链数"]:
        if df[col].nunique(dropna=False) != 1:
            raise ValueError(f"{col} 不一致，请先按模拟协议分组")
    if df.groupby(key)["聚合度DP"].nunique().max() > 1:
        raise ValueError("同一结构有多个 DP，不能直接合并")
    # 先按原始 SMILES 取中位数，再划分，避免相同字符串跨集合。
    return df.groupby(key)[target].median()


def prepare_groups(path):
    """同一 SMILES 可以有多个来源或协议，保留各自的均值与分数。"""
    raw = pd.read_csv(path, encoding="utf-8-sig")
    if not raw["共聚类型"].eq("homo").all():
        raise ValueError("密度网络目前只支持均聚物")
    groups = summarize(raw, "density")
    if groups.groupby("单体1_SMILES")["聚合度DP"].nunique().max() > 1:
        raise ValueError("当前结构模型尚未接入 DP，请先固定同一结构的 DP")
    return score(groups, *TASKS["density"][1:])


def split_groups(groups, seed):
    # 同一原始结构的所有来源和重复记录始终在同一侧。
    keys = groups["单体1_SMILES"].drop_duplicates().sort_values().sample(frac=1, random_state=seed)
    cut = int(len(keys) * 0.8)
    if cut < 2:
        raise ValueError("至少需要 3 种不同结构")
    ordered = groups.set_index("单体1_SMILES").loc[keys]
    return ordered, int(ordered.index.isin(keys.iloc[:cut]).sum())


def training_weights(frame, exp_share=None):
    # 在整个训练集上归一化，避免某个 batch 中只有一个来源时权重抵消。
    w = torch.tensor(frame["weight"].values, dtype=torch.float32)
    if exp_share is not None:
        exp = torch.tensor(frame["data_source"].eq("EXP").values)
        if not 0 < exp_share < 1 or not exp.any() or exp.all():
            raise ValueError("--exp-share 需要训练集同时有 MD 和 EXP，且比例在 0 和 1 之间")
        w[exp] *= exp_share / w[exp].sum()
        w[~exp] *= (1 - exp_share) / w[~exp].sum()
    return w / w.mean()


def train(samples, output, epochs=30, seed=42, small=False, exp_share=None):
    torch.manual_seed(seed)
    if isinstance(samples, pd.Series):  # 保留原有的中位数基线
        samples = pd.DataFrame({"单体1_SMILES": samples.index, "mean": samples.values,
                                "weight": 1.0, "data_source": "MD"})
    ordered, cut = split_groups(samples, seed)
    weights = training_weights(ordered.iloc[:cut], exp_share)
    samples = ordered["mean"]
    if cut < 2 or epochs < 1:
        raise ValueError("至少需要 3 组结构和 1 轮训练")
    train_set, val_set = samples.iloc[:cut], samples.iloc[cut:]
    print(f"训练 {len(train_set)} 组，验证 {len(val_set)} 组")

    # 只用训练集确定词表、均值及标准差。
    tokenizer = SmilesTokenizer()
    tokenizer.fit(train_set.index)
    batch = tokenizer.batch_encode(samples.index)
    ids = torch.tensor(batch["input_ids"], dtype=torch.long)
    y = torch.tensor(samples.values, dtype=torch.float32)
    if not torch.isfinite(y).all() or (y <= 0).any():
        raise ValueError("密度必须为有限正数")
    mean, std = y[:cut].mean().item(), y[:cut].std().item()
    if std == 0:
        raise ValueError("训练集密度完全相同")
    target = (y - mean) / std
    print("验证集未知 token 数", ids[cut:].eq(tokenizer.token_to_id["[UNK]"]).sum().item())

    config = dict(vocab_size=len(tokenizer.vocab), width=64 if small else 128,
                  layers=2 if small else 4)
    model = DensityModel(**config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss_fn = nn.SmoothL1Loss(reduction="none")
    best = float("inf")
    Path(output).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(cut).split(16):
            pred = model(ids[idx])
            loss = (weights[idx] * loss_fn(pred, target[idx])).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # 验证时恢复 g/cm³，保留验证 MAE 最低的权重。
        model.eval()
        with torch.no_grad():
            pred = model(ids[cut:]) * std + mean
            mae = (pred - y[cut:]).abs().mean().item()
        if not torch.isfinite(torch.tensor(mae)):
            raise ValueError("验证误差非有限值，请检查数据或降低学习率")
        if mae < best:
            best = mae
            torch.save(dict(config=config, weights=model.state_dict(), vocab=tokenizer.vocab,
                            mean=mean, std=std, seed=seed, epoch=epoch, val_mae=mae), output)
        if epoch == 1 or epoch % 5 == 0:
            print(f"第 {epoch} 轮，验证 MAE {mae:.5f} g/cm³")
    print(f"最低验证 MAE {best:.5f} g/cm³，已保存至 {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--output", default="checkpoints/density.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--small", action="store_true", help="用 2 层、64 维模型快速调试")
    parser.add_argument("--mode", choices=["median", "uniform", "weighted"], default="median")
    parser.add_argument("--exp-share", type=float, help="固定实验来源的总权重比例")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.exp_share is not None and args.mode != "weighted":
        parser.error("--exp-share 仅用于 weighted 模式")
    if args.mode == "median":
        samples = read_samples(args.csv)
    else:
        samples = prepare_groups(args.csv)
        if args.mode == "uniform":
            samples["weight"] = 1.0
    train(samples, args.output, args.epochs, args.seed, args.small, args.exp_share)
