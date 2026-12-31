"""方案 B。保留完整 SMILES，再追加独立的官能团与 BPE Token。"""
import json
from collections import Counter
from pathlib import Path

import torch
from rdkit import Chem

from models.tokenizer import SmilesTokenizer, tokenize
from utils.functional_groups import compile_rules, find_groups, load_rules


def _merge(run, pair):
    """按从左到右的顺序合并相邻的两个片段，同时保留原子编号。"""
    out = []
    i = 0
    while i < len(run):
        name, atoms = run[i]
        if i + 1 < len(run) and (name, run[i + 1][0]) == pair:
            name += run[i + 1][0]
            atoms += run[i + 1][1]
            i += 1
        out.append((name, atoms))
        i += 1
    return out


def _analyze(fragment, queries):
    mol = Chem.MolFromSmiles(fragment.smiles)
    if mol is None:
        raise ValueError("片段 SMILES 无效")
    groups = find_groups(mol, queries)
    covered = {i for _, match in groups for i in match}
    tokens = tokenize(fragment.smiles)
    positions = [i for i, s in enumerate(tokens) if s[0].isalpha() or s[0] in "[*"]
    if len(positions) != mol.GetNumAtoms():
        raise ValueError("原子与 token 无法一一对应，请检查显式氢等特殊写法")

    # 只在未覆盖、连续且由单键相连的原子之间学习 BPE。
    # 遇到括号、环号、显式键符号、虚拟原子或手性标记就断开。
    runs, run = [], []
    for atom, pos in enumerate(positions):
        symbol = tokens[pos]
        if atom in covered or mol.GetAtomWithIdx(atom).GetAtomicNum() == 0 or "@" in symbol:
            run = []
            continue
        if run:
            bond = mol.GetBondBetweenAtoms(atom - 1, atom)
            if pos != positions[atom - 1] + 1 or not bond or bond.GetBondType() != Chem.BondType.SINGLE:
                run = []
        if not run:
            runs.append(run)
        run.append((symbol, (atom,)))
    return tokens, positions, groups, runs


class MultiTokenizer:
    def __init__(self, rules=None):
        self.rules = load_rules() if rules is None else rules
        self.queries = compile_rules(self.rules)
        self.base = SmilesTokenizer()
        self.merges = []
        self.vocab = []

    def fit(self, fragments, max_merges=64, min_count=2, max_atoms=6):
        """仅传入训练集片段。BPE 每轮选择出现次数最多的一对。"""
        fragments = list(fragments)
        if not fragments:
            raise ValueError("训练片段不能为空")
        self.base = SmilesTokenizer()
        self.base.fit(f.smiles for f in fragments)
        runs = [r for f in fragments for r in _analyze(f, self.queries)[3]]
        self.merges = []
        for _ in range(max_merges):
            counts = Counter((a, b) for run in runs
                             for (a, x), (b, y) in zip(run, run[1:])
                             if len(x) + len(y) <= max_atoms)
            if not counts:
                break
            pair = min(counts, key=lambda p: (-counts[p], p))
            if counts[pair] < min_count:
                break
            self.merges.append(pair)
            runs = [_merge(run, pair) for run in runs]
        self._build_vocab()
        return self

    def _build_vocab(self):
        names = ["group:" + name for name in self.rules]
        names += ["bpe:" + a + b for a, b in self.merges]
        self.vocab = list(dict.fromkeys(self.base.vocab + names))
        self.ids = {name: i for i, name in enumerate(self.vocab)}

    def save(self, path):
        data = dict(base=self.base.vocab, rules=self.rules, merges=self.merges)
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls(data["rules"])
        obj.base = SmilesTokenizer(data["base"])
        obj.merges = [tuple(pair) for pair in data["merges"]]
        obj._build_vocab()
        return obj

    def describe(self, fragment):
        """返回原始符号、原子在字符串中的位置、附加 token 及其成员原子。"""
        tokens, positions, groups, runs = _analyze(fragment, self.queries)
        extra = [("group:" + name, indices) for name, indices in groups]
        for run in runs:
            for pair in self.merges:
                run = _merge(run, pair)
            extra.extend(("bpe:" + name, atoms) for name, atoms in run if len(atoms) > 1)
        return tokens, positions, extra

    def batch(self, fragments, max_length=512):
        if not self.vocab or not fragments:
            raise ValueError("请先 fit 或 load，并传入非空片段列表")
        items = [self.describe(f) for f in fragments]
        length = max(len(t) + len(e) for t, _, e in items)
        if length > max_length:
            raise ValueError(f"需要 {length} 个 token，超过上限 {max_length}，未截断")
        size = len(items)
        ids = torch.zeros(size, length, dtype=torch.long)
        kinds = torch.zeros_like(ids)  # 0 填充，1 原始符号，2 官能团，3 BPE
        atoms = torch.zeros_like(ids, dtype=torch.bool)
        members = torch.zeros(size, length, length)
        joins = torch.zeros(size, max(len(f.joins) for f in fragments), length)
        for i, (tokens, positions, extra) in enumerate(items):
            ids[i, :len(tokens)] = torch.tensor([self.ids.get(t, self.ids["[UNK]"]) for t in tokens])
            kinds[i, :len(tokens)] = 1
            atoms[i, positions] = True
            for j, (name, indices) in enumerate(extra, start=len(tokens)):
                ids[i, j] = self.ids[name]
                kinds[i, j] = 2 if name.startswith("group:") else 3
                members[i, j, [positions[k] for k in indices]] = 1 / len(indices)
            for j, (a, b) in enumerate(fragments[i].joins):
                joins[i, j, [positions[a], positions[b]]] = 0.5
        return dict(ids=ids, kinds=kinds, atoms=atoms, members=members, joins=joins)
