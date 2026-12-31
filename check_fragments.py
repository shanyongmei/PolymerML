"""用本地自建均聚物 CSV 做结构与前向检查。不会保存或上传数据。"""
import argparse
import csv

import torch
from rdkit import Chem

from models.encoder import MultiScaleEncoder
from models.multiscale import MultiTokenizer
from utils.fragment_builder import FragmentLibrary


def check(path):
    with open(path, encoding="utf-8-sig") as file:
        smiles = sorted({row["单体1_SMILES"].strip() for row in csv.DictReader(file)
                         if row["共聚类型"] == "homo"})
    lib = FragmentLibrary({str(i): s for i, s in enumerate(smiles)})
    fragments = [lib.get([str(i)] * k) for i in range(len(smiles)) for k in (1, 2, 3)]
    # 仅做覆盖率检查。正式训练时须先分组划分，词表只在训练集拟合。
    tokenizer = MultiTokenizer().fit(fragments)
    model = MultiScaleEncoder(len(tokenizer.vocab)).eval()
    longest = unknown = carbonate_links = 0
    with torch.no_grad():
        for start in range(0, len(fragments), 8):
            chunk = fragments[start:start + 8]
            batch = tokenizer.batch(chunk)
            longest = max(longest, batch["ids"].size(1))
            unknown += (batch["ids"] == tokenizer.ids["[UNK]"]).sum().item()
            output = model(**batch)
            if not all(torch.isfinite(output[k]).all() for k in ["global", "tokens", "joins"]):
                raise ValueError("隐藏向量存在非有限值")
            for f in chunk:
                mol = Chem.MolFromSmiles(f.smiles)
                groups = [idx for name, idx in tokenizer.describe(f)[2] if name == "group:carbonate"]
                for a, b in f.joins:
                    if mol.GetBondBetweenAtoms(a, b) is None:
                        raise ValueError("新键的原子索引映射错误")
                    carbonate_links += any(a in g and b in g for g in groups)
    print(f"单元 {len(smiles)}，片段 {len(fragments)}，最长输入 {longest}，未知词 {unknown}")
    print(f"位于完整碳酸酯基中的新键 {carbonate_links}/{sum(len(f.joins) for f in fragments)}")
    print(f"词表大小 {len(tokenizer.vocab)}，BPE 合并规则 {len(tokenizer.merges)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    torch.set_num_threads(2)
    check(parser.parse_args().csv)
