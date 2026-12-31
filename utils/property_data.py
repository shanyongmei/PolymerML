"""把 CSV 转成片段频率、物理条件和按性质独立汇总的标签。"""
import json
import math
import random
from functools import lru_cache

import pandas as pd
from rdkit import Chem

from confidence import TASKS, score, summarize
from models.conditions import condition_batch
from models.polymer import chain_stats, polymer_batch
from utils.fragment_builder import FragmentLibrary


@lru_cache(maxsize=100000)
def canonical(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"无法识别重复单元 {smiles}")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol)


def read_structure(row, library, codes):
    # 同一个批次里的 A 可以代表不同单体。用全局编号避免名称冲突。
    names = {}
    for i, name in enumerate("ABCD", 1):
        value = row.get(f"单体{i}_SMILES")
        if pd.notna(value) and str(value).strip():
            smiles = str(value).strip()
            names[name] = codes.setdefault(smiles, str(len(codes)))
            library.units[names[name]] = smiles
    if row.get("共聚类型") != "homo" and len(names) < 2:
        raise ValueError("共聚物需要至少两个重复单元")
    if "A" not in names:
        raise ValueError("缺少单体1_SMILES")

    def translate(code):
        name = code.removeprefix("!").removesuffix("*")
        if name not in names:
            raise ValueError(f"未定义单元 {code}")
        return code.replace(name, names[name])

    chains, stats = row.get("chains_json"), row.get("stats_json")
    if pd.notna(chains) and pd.notna(stats):
        raise ValueError("chains_json 和 stats_json 二选一")
    if pd.notna(chains):
        data = json.loads(chains)
        if not isinstance(data, list) or not data or not all(isinstance(c, list) and c for c in data):
            raise ValueError("chains_json 示例 [[\"A\",\"B\"]]")
        sample = chain_stats(library, [[translate(x) for x in chain] for chain in data])
    elif pd.notna(stats):
        # 键用空格分隔，保留 !B、B* 等方向和立构记号。
        sample = {tuple(translate(x) for x in k.split()): float(v)
                  for k, v in json.loads(stats).items()}
    elif row.get("共聚类型") == "homo" and len(names) == 1:
        mode = row.get("头尾朝向模式")
        if row.get("反向rev占比", 0) > 0 or (pd.notna(mode) and mode != "fwd_only"):
            raise ValueError("有方向变化时请提供 chains_json")
        dp = float(row["聚合度DP"])
        if not math.isfinite(dp) or dp < 1:
            raise ValueError("聚合度需至少为 1")
        sample = {(names["A"],) * k: 1.0 for k in range(1, min(3, int(dp)) + 1)}
    else:
        raise ValueError("共聚物请用 chains_json 提供链，或用 stats_json 提供统计")
    if not sample or any(not 1 <= len(k) <= 3 or not math.isfinite(v) or v < 0
                         for k, v in sample.items()):
        raise ValueError("需要一至三元组的有限非负频率")
    singles = {k[0] for k, v in sample.items() if len(k) == 1 and v > 0}
    used = {x for k, v in sample.items() if v > 0 for x in k}
    if not singles or not used <= singles:
        raise ValueError("请提供所有片段对应的单元组成")
    if {x.strip("!*") for x in singles} != set(names.values()):
        raise ValueError("请核对实际参与的单元及 SMILES 列")
    family = tuple(sorted({canonical(library.units[n]) for n in names.values()}))
    return sample, family


def encode_rows(rows):
    library = FragmentLibrary({})
    codes = {}
    for row in rows:
        row["sample"], row["family"] = read_structure(row, library, codes)
    return library


def labeled_rows(df, tasks):
    rows = []
    for task in tasks:
        col, prior, tau = TASKS[task]
        if col not in df or not df[col].notna().any():
            continue
        groups = score(summarize(df, task), prior, tau)
        groups["task"] = task
        rows.extend(groups.to_dict("records"))
    if not rows:
        raise ValueError("找不到所选任务的有效标签")
    return rows


def split(rows, seed, seen=()):
    # 预训练用过的结构不进入目标验证集。共聚物按单元组合分组。
    families = sorted({r["family"] for r in rows})
    available = sorted(set(families) - set(seen))
    random.Random(seed).shuffle(available)
    if len(families) < 3 or not available:
        raise ValueError("至少需要三种单元组合，并留出预训练未见过的验证组合")
    held = set(available[:max(1, math.ceil(len(families) / 5))])
    return ([r for r in rows if r["family"] not in held],
            [r for r in rows if r["family"] in held])


def make_batch(library, tokenizer, rows, device):
    data = polymer_batch(library, tokenizer, [r["sample"] for r in rows])
    return dict(tokens={k: v.to(device) for k, v in data["tokens"].items()},
                weights=data["weights"].to(device), conditions=condition_batch(rows).to(device))
