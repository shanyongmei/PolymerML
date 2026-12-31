"""按方向连接 1–3 个重复单元。! 和 * 只解析在单元名称上。"""
import json
from collections import Counter
from dataclasses import dataclass

from rdkit import Chem


@dataclass(frozen=True)
class Fragment:
    smiles: str
    # 新形成的键，两端编号对应重新读取 smiles 后的 RDKit 原子索引。
    joins: tuple = ()


def _unit(code, units, flip_sites):
    reverse, flip = code.startswith("!"), code.endswith("*")
    name = code.removeprefix("!").removesuffix("*")
    if not name or "!" in name or "*" in name or name not in units:
        raise ValueError(f"无效单元名 {code}")
    mol = Chem.MolFromSmiles(units[name])
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError(f"{name} 必须是单个有效分子")
    ports = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(ports) != 2 or any(a.GetDegree() != 1 or
            a.GetBonds()[0].GetBondType() != Chem.BondType.SINGLE for a in ports):
        raise ValueError(f"{name} 需要两个单键连接点")
    labels = [p.GetAtomMapNum() for p in ports]
    if sorted(labels) == [1, 2]:
        ports.sort(key=lambda p: p.GetAtomMapNum())
    elif labels != [0, 0]:
        raise ValueError("连接点应同时无编号或分别标记 1、2")
    if reverse:
        ports.reverse()

    if flip:
        sites = [a.GetIdx() for a in mol.GetAtoms() if a.GetChiralTag() in
                 (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)]
        chosen = flip_sites.get(name, sites if len(sites) == 1 else [])
        if not chosen or len(set(chosen)) != len(chosen) or not set(chosen) <= set(sites):
            raise ValueError(f"{name} 请明确指定需要反转的四面体中心，候选索引 {sites}")
        for idx in chosen:
            mol.GetAtomWithIdx(idx).InvertChirality()
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return mol, ports


def build_fragment(codes, units, flip_sites=None):
    """例如 build_fragment(['A', '!B*'], units)。避免拆开 PC-BPA 等长名称。"""
    if isinstance(codes, str) or not 1 <= len(codes) <= 3:
        raise ValueError("请传入含 1 至 3 个单元名的列表")
    combined = None
    for i, code in enumerate(codes):
        mol, (left, right) = _unit(code, units, flip_sites or {})
        # 相邻端口共享 10、11 等临时编号。两个外端口保留为 1、2。
        left.SetAtomMapNum(0 if i == 0 else 9 + i)
        right.SetAtomMapNum(0 if i == len(codes) - 1 else 10 + i)
        if i == 0:
            left.SetIntProp("outer", 1)
        if i == len(codes) - 1:
            right.SetIntProp("outer", 2)
        for atom in mol.GetAtoms():
            atom.SetIntProp("unit", i)
        combined = mol if combined is None else Chem.CombineMols(combined, mol)

    product = Chem.molzip(combined) if len(codes) > 1 else combined
    for atom in product.GetAtoms():
        if atom.HasProp("outer"):
            atom.SetAtomMapNum(atom.GetIntProp("outer"))
    Chem.SanitizeMol(product)
    Chem.AssignStereochemistry(product, cleanIt=True, force=True)
    smiles = Chem.MolToSmiles(product, isomericSmiles=True)
    # 规范 SMILES 的书写次序可能与拼接时不同，重新映射新键的两端。
    order = json.loads(product.GetProp("_smilesAtomOutputOrder"))
    index = {old: new for new, old in enumerate(order)}
    joins = []
    for bond in product.GetBonds():
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if a.GetIntProp("unit") != b.GetIntProp("unit"):
            if a.GetIntProp("unit") > b.GetIntProp("unit"):
                a, b = b, a
            joins.append((index[a.GetIdx()], index[b.GetIdx()]))
    if len(joins) != len(codes) - 1 or len(Chem.GetMolFrags(product)) != 1:
        raise ValueError(f"拼接失败 {codes}")
    return Fragment(smiles, tuple(joins))


class FragmentLibrary:
    """同一套单元定义共用一个内存缓存。按有方向的窗口建库。"""
    def __init__(self, units, flip_sites=None):
        self.units = dict(units)
        self.flip_sites = flip_sites
        self.cache = {}

    def get(self, codes):
        if isinstance(codes, str):
            raise ValueError("请传入单元列表")
        key = tuple(codes)
        if key not in self.cache:
            self.cache[key] = build_fragment(key, self.units, self.flip_sites)
        return self.cache[key]

    def count(self, chains):
        """每条链单独滑窗，每个阶数独立归一化，不跨链。"""
        counts = Counter()
        totals = Counter()
        for chain in chains:
            if isinstance(chain, str) or not chain:
                raise ValueError("每条链应是非空单元列表")
            for k in (1, 2, 3):
                for start in range(len(chain) - k + 1):
                    counts[tuple(chain[start:start+k])] += 1
                    totals[k] += 1
        return [(key, self.get(key), n, n / totals[len(key)]) for key, n in counts.items()]
