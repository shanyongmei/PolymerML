"""第 9、10 步。多任务监督训练、可信度加权和迁移。"""
import argparse
from pathlib import Path
from functools import lru_cache

import pandas as pd
import torch

from models.multiscale import MultiTokenizer
from models.properties import PropertyModel, weighted_loss
from utils.property_data import encode_rows, labeled_rows, make_batch, split


def prepare_targets(rows, uniform=False, uniform_tasks=()):
    """每个任务的总权重相同，任务内部按置信度分配。"""
    scales = {}
    tasks = sorted({r["task"] for r in rows})
    for t in tasks:
        group = [r for r in rows if r["task"] == t]
        y = torch.tensor([r["mean"] for r in group], dtype=torch.float64)
        center, scale = y.mean().item(), y.std(unbiased=False).item()
        if scale <= 0:
            raise ValueError(f"{t} 训练标签无变化，请增加样本或移除此任务")
        scales[t] = (center, scale)
        total = sum(r["weight"] for r in group)
        for r in group:
            r["target"] = (r["mean"] - center) / scale
            share = 1 / len(group) if uniform or t in uniform_tasks else r["weight"] / total
            r["loss_weight"] = share * len(rows) / len(tasks)
    return scales


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


@torch.no_grad()
def evaluate(model, tokenizer, library, rows, scales, size, device):
    model.eval()
    results = []
    for group in batches(rows, size):
        preds = model(**make_batch(library, tokenizer, group, device))
        for i, row in enumerate(group):
            t = row["task"]
            center, scale = scales[t]
            value = preds[t][i].item() * scale + center
            results.append(dict(task=t, source=row["data_source"], actual=row["mean"],
                                predicted=value, baseline=center, family=row["family"],
                                weight=row["weight"], n_eff=row["n_eff"]))
    table = pd.DataFrame(results)
    errors = (table.predicted - table.actual).abs()
    table["absolute_error"] = errors
    mae = errors.groupby(table.task).mean()
    criterion = sum(v / scales[t][1] for t, v in mae.items()) / len(mae)
    return criterion, mae, table


def load_model(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    tokenizer = MultiTokenizer.load(Path(path).with_suffix(".vocab.json"))
    if (tokenizer.vocab != state["vocab"] or tokenizer.rules != state["rules"]
            or tokenizer.merges != state["merges"]):
        raise ValueError("词表、规则与模型不匹配")
    model = PropertyModel(**state["config"])
    model.load_state_dict(state["model"])
    return model.to(device).eval(), tokenizer, state


def train(csv, output, epochs=10, batch_size=8, seed=42, small=False,
          uniform=False, pretrained=None, freeze=False, device="cpu",
          tasks=("density", "tg", "nd", "abbe"), lr=0.001, uniform_tasks=()):
    if epochs < 1 or batch_size < 1 or lr <= 0 or (freeze and not pretrained):
        raise ValueError("检查训练参数，冻结需要指定预训练权重")
    torch.manual_seed(seed)
    path = Path(output)
    if path.suffix != ".pt" or (pretrained and Path(pretrained).resolve() == path.resolve()):
        raise ValueError("请指定新的 .pt 文件，不要覆盖迁移源")
    rows = labeled_rows(pd.read_csv(csv, encoding="utf-8-sig"), list(dict.fromkeys(tasks)))
    library = encode_rows(rows)
    seen = set()
    if pretrained:
        source, tokenizer, state = load_model(pretrained)
        seen.update(state["seen"])
        width, layers = state["config"]["width"], state["config"]["layers"]
    else:
        width, layers = (64, 2) if small else (128, 4)
    training, validation = split(rows, seed, seen)
    scales = prepare_targets(training, uniform, uniform_tasks)
    for t in scales:
        if not any(r["task"] == t for r in validation):
            print("警告，验证集缺少该性质，无法评估", t)
    if any(r["task"] not in scales for r in validation):
        raise ValueError("存在只在验证集有标签的任务，请调整任务或划分")
    if not pretrained:
        keys = dict.fromkeys(k for r in training for k, v in r["sample"].items() if v > 0)
        tokenizer = MultiTokenizer().fit([library.get(k) for k in keys])
    # 词表已经固定，重复训练时复用分词结果。
    tokenizer.describe = lru_cache(maxsize=2048)(tokenizer.describe)
    config = dict(vocab_size=len(tokenizer.vocab), tasks=list(scales), width=width, layers=layers)
    model = PropertyModel(**config).to(device)
    if pretrained:
        model.encoder.load_state_dict(source.encoder.state_dict())
        if freeze:
            model.encoder.structure.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 保留实际进入损失的系数，便于检查异常标签。原始表不随模型写入。
    audit_columns = ["task", "family", "data_source", "records", "n_eff", "mean",
                     "sd", "uncertainty", "weight", "loss_weight", "聚合度DP",
                     "平衡温度(K)", "平衡压力(atm)", "cooling_rate_K_h"]
    audit = pd.DataFrame(training).reindex(columns=audit_columns)
    audit.to_csv(path.with_suffix(".training.csv"), index=False, encoding="utf-8-sig")
    best = float("inf")
    seen.update(r["family"] for r in rows)
    print("训练/验证标签数", len(training), len(validation), "任务", list(scales))
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        if freeze:
            model.encoder.structure.eval()
        order = [training[i] for i in torch.randperm(len(training)).tolist()]
        for group in batches(order, batch_size):
            pred = model(**make_batch(library, tokenizer, group, device))
            target = torch.tensor([r["target"] for r in group], device=device, dtype=torch.float32)
            weight = torch.tensor([r["loss_weight"] for r in group], device=device, dtype=torch.float32)
            loss = weighted_loss(pred, [r["task"] for r in group], target, weight)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()

        metric, mae, table = evaluate(model, tokenizer, library, validation, scales, batch_size, device)
        print(epoch, "验证 MAE", mae.round(5).to_dict(), flush=True)
        history.append(dict(epoch=epoch, normalized_mae=metric, **mae.to_dict()))
        if metric < best:
            best = metric
            tokenizer.save(path.with_suffix(".vocab.json"))
            torch.save(dict(config=config, model=model.state_dict(), scales=scales,
                            vocab=tokenizer.vocab, rules=tokenizer.rules, merges=tokenizer.merges,
                            epoch=epoch, seed=seed, seen=sorted(seen)), path)
            table.to_csv(path.with_suffix(".validation.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(history).to_csv(path.with_suffix(".history.csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    p.add_argument("csv")
    p.add_argument("output")
    p.add_argument("--tasks", nargs="+", choices=["density", "tg", "nd", "abbe"],
                   default=["density", "tg", "nd", "abbe"])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--small", action="store_true")
    p.add_argument("--uniform", action="store_true")
    p.add_argument("--uniform-tasks", nargs="+", default=[], choices=["density", "tg", "nd", "abbe"])
    p.add_argument("--pretrained")
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train(**vars(p.parse_args()))
