"""返回 (子结构名称, 原子编号元组)。重叠或嵌套的匹配全部保留。"""
import json
from pathlib import Path

from rdkit import Chem

RULES = Path(__file__).resolve().parents[1] / "configs" / "functional_groups.json"


def compile_rules(patterns):
    queries = {name: Chem.MolFromSmarts(pattern) for name, pattern in patterns.items()}
    if any(query is None for query in queries.values()):
        raise ValueError("请检查 SMARTS 规则")
    return queries


def find_groups(mol, queries):
    return [(name, match) for name, query in queries.items()
            for match in mol.GetSubstructMatches(query)]


def load_rules():
    return json.loads(RULES.read_text(encoding="utf-8"))
