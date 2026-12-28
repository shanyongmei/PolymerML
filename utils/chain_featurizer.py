#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
聚合物多链结构信息提取工具类 (chain_featurizer.py)

完全对齐开题报告 4.3 节与附录 A 的多链窗口统计定义，并拆清三个独立层次：
1. 连接方向（Regio / Head-Tail）：非对称单元 fwd vs rev（B vs B*），统计 HT/TH/HH/TT
2. 单元固有构型（Unit Stereo）：自动从 P-SMILES 解析手性中心（@/@@）与顺反双键（/\）
3. 链上构型与立构规整度（Config & Tacticity）：可选传入逐单元 configs（如 R/S、cis/trans），
   有数据时输出 m/r 二元组与 mm/mr/rr 三元组频率（严格不跨链计数，合并 mr 与 rm）；
   无数据时显式标记 has_tacticity=False 并置为 None（绝不填 0 伪装成无规），便于模型 mask。

同时修复了非对称单元整链反转的等价合并逻辑：
- 物理反转 = 序列顺序反转 + 非对称单元同步翻转方向（fwd ↔ rev）
- 例：对称 A 与非对称 B 组成的 A|B（fwd, fwd）与 B*|A（rev, fwd）会被正确合并为同一片段；
  而 A|B（fwd, fwd）与 A|B*（fwd, rev）保持为不同片段。

可直接读取 batch_from_excel.py / pc_md_launcher.html 导出的 config.json。
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Any

from rdkit import Chem, rdBase

# SMILES 无构型占位值（不计入 m/r 立构统计）
_NO_CONFIG_VALUES = {"", "none", "na", "n/a", "achiral", "null", "unknown"}


@lru_cache(maxsize=4096)
def _parse_psmiles_stereo_cached(smiles: str) -> Tuple[bool, int, int]:
    if not smiles:
        return False, 0, 0
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False, 0, 0

    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    chiral_count = len(
        Chem.FindMolChiralCenters(
            mol, includeUnassigned=False, useLegacyImplementation=False
        )
    )
    ez_bond_count = sum(
        1
        for bond in mol.GetBonds()
        if bond.GetBondType() == Chem.BondType.DOUBLE
        and bond.GetStereo()
        not in (Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY)
    )
    return True, chiral_count, ez_bond_count


def parse_psmiles_stereo(psmiles: str) -> Dict[str, Any]:
    """基于 RDKit 从 P-SMILES 解析单元固有立体化学（手性中心与 E/Z 双键）。"""
    valid, chiral_count, ez_bond_count = _parse_psmiles_stereo_cached(
        (psmiles or "").strip()
    )
    return {
        "valid": valid,
        "chiral_count": chiral_count,
        "ez_bond_count": ez_bond_count,
        "ez_marker_count": ez_bond_count * 2,
        "has_stereo_markers": (chiral_count > 0) or (ez_bond_count > 0),
    }


@dataclass
class UnitSpec:
    """单个重复单元的规范化定义。"""
    code: str                         # 如 "PC-BPA"
    psmiles_fwd: str                  # 正向 P-SMILES
    psmiles_rev: Optional[str] = None # 非对称单元反向 P-SMILES
    sym: str = "sym"                  # "sym" | "asym"
    stereo: str = "无立构/对称"        # 元信息说明文本
    formula: str = ""
    molar_mass: Optional[float] = None

    @property
    def is_asym(self) -> bool:
        return self.sym == "asym"

    def stereo_profile(self) -> Dict[str, Any]:
        """综合 P-SMILES 标记与元信息返回单元固有构型画像。"""
        fwd_info = parse_psmiles_stereo(self.psmiles_fwd)
        rev_info = parse_psmiles_stereo(self.psmiles_rev) if self.psmiles_rev else None
        meta_text = (self.stereo or "").strip()
        meta_lower = meta_text.lower()
        has_stereo_meta = bool(meta_text) and not any(
            k in meta_lower
            for k in ("无立构", "无手性", "无构型", "none", "n/a", "achiral", "null", "unknown")
        )
        rev_chiral = rev_info["chiral_count"] if rev_info else 0
        rev_ez = rev_info["ez_bond_count"] if rev_info else 0
        rev_ez_markers = rev_info["ez_marker_count"] if rev_info else 0
        return {
            "code": self.code,
            "is_asym": self.is_asym,
            "chiral_count": max(fwd_info["chiral_count"], rev_chiral),
            "ez_bond_count": max(fwd_info["ez_bond_count"], rev_ez),
            "ez_marker_count": max(fwd_info["ez_marker_count"], rev_ez_markers),
            "has_stereo_markers": fwd_info["has_stereo_markers"] or bool(
                rev_info and rev_info["has_stereo_markers"]
            ),
            "has_stereo_meta": has_stereo_meta,
            "stereo_meta": meta_text,
        }


@dataclass
class ChainSpec:
    """单条聚合物链的索引序列、连接方向与可选逐单元构型标签。"""
    indices: List[int]                        # 对应 units 列表的下标
    orientations: Optional[List[str]] = None  # "fwd" | "rev"，缺省全 "fwd"
    configs: Optional[List[str]] = None       # 可选逐单元构型，如 ["R","S",...] 或 ["cis","trans",...]

    def normalized_orientations(self) -> List[str]:
        if self.orientations is None:
            return ["fwd"] * len(self.indices)
        if len(self.orientations) != len(self.indices):
            raise ValueError("orientations 长度必须与 indices 一致")
        invalid = [o for o in self.orientations if o not in ("fwd", "rev")]
        if invalid:
            raise ValueError(f"非法 orientations 值: {invalid}，仅支持 'fwd' / 'rev'")
        return list(self.orientations)

    def normalized_configs(self) -> Optional[List[Optional[str]]]:
        if self.configs is None:
            return None
        assert len(self.configs) == len(self.indices), "configs 长度必须与 indices 一致"
        norm: List[Optional[str]] = []
        for c in self.configs:
            if c is None:
                norm.append(None)
                continue
            s = str(c).strip()
            norm.append(None if s.lower() in _NO_CONFIG_VALUES else s)
        return norm


class ChainFeaturizer:
    """
    从单条或多条聚合物链提取结构化特征：
    - 组成与聚合度（W1、摩尔分数、DP 均值/标准差）
    - 等价合并后的 Dyad / Triad 频率分布（W2 / W3，支持非对称单元物理反转合并）
    - 单元固有构型（P-SMILES 自动解析 @/@@ 与 /\\）
    - 可选链上构型与立构规整度（config_freq、m/r 二元组、mm/mr/rr 三元组；无数据置 None）
    - Top-K 片段与长尾概率 p_rest
    - 链间统计涨落（异质二元组占比均值/标准差、平均游程长度、连接方向统计）
    """

    def __init__(self, sep: str = "|", top_k_dyad: int = 6, top_k_triad: int = 12):
        self.sep = sep
        self.top_k_dyad = top_k_dyad
        self.top_k_triad = top_k_triad

    @staticmethod
    def _flip_orient(orient: str) -> str:
        return "rev" if orient == "fwd" else "fwd"

    @staticmethod
    def _token_label(
        unit: UnitSpec,
        orient: str,
        use_stereo_orient: bool = True,
        config: Optional[str] = None,
        include_config_in_fragment: bool = False,
    ) -> str:
        """
        返回用于序列窗口统计的单元标签：
        - 仅在开启方向区分且为非对称单元反向连接时加 '*'
        - 仅在显式开启 include_config_in_fragment 且有构型标签时附加 '[cfg]'
        """
        base = f"{unit.code}*" if (use_stereo_orient and unit.is_asym and orient == "rev") else unit.code
        if include_config_in_fragment and config is not None:
            return f"{base}[{config}]"
        return base

    def _canonical_fragment(
        self,
        units: Sequence[UnitSpec],
        window_indices: Sequence[int],
        window_orients: Sequence[str],
        window_configs: Optional[Sequence[Optional[str]]] = None,
        use_stereo_orient: bool = True,
        include_config_in_fragment: bool = False,
    ) -> Tuple[str, ...]:
        """
        合并化学等价的正反片段：
        - 正向读取：按原顺序与原方向生成标签
        - 反向读取：逆序读取，并同步将非对称单元方向翻转（fwd ↔ rev）
        - 取二者字典序较小者作为规范代表
        """
        cfgs = window_configs if window_configs is not None else [None] * len(window_indices)
        fwd_labels = tuple(
            self._token_label(units[idx], ori, use_stereo_orient, cfg, include_config_in_fragment)
            for idx, ori, cfg in zip(window_indices, window_orients, cfgs)
        )
        rev_labels = tuple(
            self._token_label(
                units[idx],
                self._flip_orient(ori) if units[idx].is_asym else ori,
                use_stereo_orient,
                cfg,
                include_config_in_fragment,
            )
            for idx, ori, cfg in reversed(list(zip(window_indices, window_orients, cfgs)))
        )
        return fwd_labels if fwd_labels <= rev_labels else rev_labels

    def _top_k_pack(self, freq_map: Dict[str, float], top_k: int) -> Dict[str, Any]:
        """按频率降序、键名升序截取 Top-K，并显式返回长尾残余概率 p_rest。"""
        items = sorted(freq_map.items(), key=lambda x: (-x[1], x[0]))
        kept = items[:top_k]
        kept_sum = sum(v for _, v in kept)
        tail_prob = max(0.0, 1.0 - kept_sum)
        return {
            "top_k": top_k,
            "num_total_types": len(items),
            "num_kept": len(kept),
            "items": [{"key": k, "freq": round(v, 6)} for k, v in kept],
            "tail_prob": round(tail_prob, 6),
        }

    def _compute_run_lengths(self, seq: Sequence[int]) -> Dict[int, List[int]]:
        runs: Dict[int, List[int]] = {}
        if not seq:
            return runs
        cur, length = seq[0], 1
        for x in seq[1:]:
            if x == cur:
                length += 1
            else:
                runs.setdefault(cur, []).append(length)
                cur, length = x, 1
        runs.setdefault(cur, []).append(length)
        return runs

    @staticmethod
    def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
        if not vals:
            return 0.0, 0.0
        m = sum(vals) / len(vals)
        if len(vals) == 1:
            return m, 0.0
        var = sum((v - m) ** 2 for v in vals) / len(vals)
        return m, math.sqrt(var)

    def extract(
        self,
        units: Sequence[UnitSpec],
        chains: Sequence[ChainSpec],
        use_stereo_orient: bool = True,
        include_config_in_fragment: bool = False,
        order: str = "both",  # "dyad" | "triad" | "both"
    ) -> Dict[str, Any]:
        """提取完整的单链/多链聚合物特征字典。"""
        assert len(units) >= 1, "至少需要 1 个重复单元"
        assert len(chains) >= 1, "至少需要 1 条链"

        n_chains = len(chains)
        dp_list: List[int] = []
        w1 = 0
        w2 = 0
        w3 = 0

        monomer_counts: Counter = Counter()
        dyad_counts: Counter = Counter()
        triad_counts: Counter = Counter()
        orient_counts: Counter = Counter()  # fwd / rev 计数

        # 构型与立构规整度统计（仅在提供 configs 时有效）
        config_counts: Counter = Counter()
        tact_diad_counts: Counter = Counter()   # m / r
        tact_triad_counts: Counter = Counter()  # mm / mr / rr（rm 合并入 mr）
        per_chain_meso_frac: List[float] = []
        total_config_units = 0
        w2_tact = 0
        w3_tact = 0

        # 链间统计指标（用于衡量多链模拟盒内涨落）
        per_chain_hetero_frac: List[float] = []
        per_chain_molar_fracs: Dict[str, List[float]] = {u.code: [] for u in units}
        all_runs: Dict[int, List[int]] = {i: [] for i in range(len(units))}

        # 连接方式统计：HH / HT / TH / TT（仅在相邻单元有非对称单元时有区分意义）
        link_type_counts: Counter = Counter()

        for ch in chains:
            seq = ch.indices
            oris = ch.normalized_orientations()
            cfgs = ch.normalized_configs()
            L = len(seq)
            dp_list.append(L)
            w1 += L
            w2 += max(L - 1, 0)
            w3 += max(L - 2, 0)

            # 1) 单体计数（不区分正反向，用来算真实摩尔组成）
            c_mono = Counter(seq)
            for idx in seq:
                monomer_counts[units[idx].code] += 1
            for i, u in enumerate(units):
                per_chain_molar_fracs[u.code].append(c_mono[i] / L if L > 0 else 0.0)

            # 方向计数
            for idx, o in zip(seq, oris):
                if units[idx].is_asym:
                    orient_counts[o] += 1

            # 游程统计
            c_runs = self._compute_run_lengths(seq)
            for i, rlist in c_runs.items():
                all_runs[i].extend(rlist)

            # 2) Dyad 窗口（绝不跨链）
            c_hetero = 0
            for k in range(L - 1):
                if seq[k] != seq[k + 1]:
                    c_hetero += 1
                if order in ("dyad", "both"):
                    frag = self._canonical_fragment(
                        units,
                        seq[k : k + 2],
                        oris[k : k + 2],
                        cfgs[k : k + 2] if cfgs is not None else None,
                        use_stereo_orient=use_stereo_orient,
                        include_config_in_fragment=include_config_in_fragment,
                    )
                    dyad_counts[self.sep.join(frag)] += 1

                # 连接类型统计（HH/HT/TH/TT 仅对两个非对称单元有定义；
                # 对称单元方向无意义，混合连接单独记为 asym_sym）
                u1, u2 = units[seq[k]], units[seq[k + 1]]
                if u1.is_asym and u2.is_asym:
                    o1, o2 = oris[k], oris[k + 1]
                    if o1 == "fwd" and o2 == "fwd":
                        link_type_counts["HT"] += 1
                    elif o1 == "rev" and o2 == "rev":
                        link_type_counts["TH"] += 1
                    elif o1 == "fwd" and o2 == "rev":
                        link_type_counts["HH"] += 1
                    else:
                        link_type_counts["TT"] += 1
                elif u1.is_asym or u2.is_asym:
                    link_type_counts["asym_sym"] += 1
                else:
                    link_type_counts["sym_sym"] += 1

            if L > 1:
                per_chain_hetero_frac.append(c_hetero / (L - 1))

            # 3) Triad 窗口（绝不跨链）
            if order in ("triad", "both"):
                for k in range(L - 2):
                    frag = self._canonical_fragment(
                        units,
                        seq[k : k + 3],
                        oris[k : k + 3],
                        cfgs[k : k + 3] if cfgs is not None else None,
                        use_stereo_orient=use_stereo_orient,
                        include_config_in_fragment=include_config_in_fragment,
                    )
                    triad_counts[self.sep.join(frag)] += 1

            # 4) 构型与立构规整度统计（严格不跨链，且跳过缺省/无构型位置）
            if cfgs is not None:
                for c in cfgs:
                    if c is not None:
                        config_counts[c] += 1
                        total_config_units += 1

                c_tact_m = 0
                c_tact_total = 0
                for k in range(L - 1):
                    c1, c2 = cfgs[k], cfgs[k + 1]
                    if c1 is not None and c2 is not None:
                        rel = "m" if c1 == c2 else "r"
                        tact_diad_counts[rel] += 1
                        w2_tact += 1
                        c_tact_total += 1
                        if rel == "m":
                            c_tact_m += 1
                if c_tact_total > 0:
                    per_chain_meso_frac.append(c_tact_m / c_tact_total)

                for k in range(L - 2):
                    c1, c2, c3 = cfgs[k], cfgs[k + 1], cfgs[k + 2]
                    if c1 is not None and c2 is not None and c3 is not None:
                        r1 = "m" if c1 == c2 else "r"
                        r2 = "m" if c2 == c3 else "r"
                        tri = r1 + r2
                        if tri == "rm":
                            tri = "mr"  # 物理反转对称合并 mr 与 rm
                        tact_triad_counts[tri] += 1
                        w3_tact += 1

        # 归一化频率
        molar_frac = {
            u.code: round(monomer_counts[u.code] / w1, 6) if w1 > 0 else 0.0
            for u in units
        }
        dyad_freq = {k: v / w2 for k, v in dyad_counts.items()} if w2 > 0 else {}
        triad_freq = {k: v / w3 for k, v in triad_counts.items()} if w3 > 0 else {}

        dp_mean, dp_std = self._mean_std(dp_list)
        het_mean, het_std = self._mean_std(per_chain_hetero_frac)
        avg_run_lengths = {
            units[i].code: round(sum(r) / len(r), 4) if r else 0.0
            for i, r in all_runs.items()
        }
        comp_std = {
            code: round(self._mean_std(vals)[1], 6)
            for code, vals in per_chain_molar_fracs.items()
        }

        # 单元固有构型画像
        unit_stereo_profiles = {u.code: u.stereo_profile() for u in units}
        has_any_stereo_unit = any(
            p["has_stereo_markers"] or p["has_stereo_meta"]
            for p in unit_stereo_profiles.values()
        )

        # 立构统计汇总（无数据时置 None，避免下游误读为 0）
        has_unit_configs = total_config_units > 0
        config_freq = (
            {k: round(v / total_config_units, 6) for k, v in sorted(config_counts.items())}
            if has_unit_configs
            else None
        )
        has_tacticity = w2_tact > 0
        if has_tacticity:
            tact_diad_freq = {
                k: round(tact_diad_counts[k] / w2_tact, 6) for k in ("m", "r")
            }
            meso_mean, meso_std = self._mean_std(per_chain_meso_frac)
        else:
            tact_diad_freq = None
            meso_mean, meso_std = None, None

        if w3_tact > 0:
            tact_triad_freq = {
                k: round(tact_triad_counts[k] / w3_tact, 6) for k in ("mm", "mr", "rr")
            }
        else:
            tact_triad_freq = None

        # 唯一链数量（规范化整链反转、对称单元方向与 config 占位差异）
        unique_chain_keys = set()
        for ch in chains:
            unique_chain_keys.add(
                self._canonical_fragment(
                    units,
                    ch.indices,
                    ch.normalized_orientations(),
                    ch.normalized_configs(),
                    use_stereo_orient=True,
                    include_config_in_fragment=True,
                )
            )
        unique_chains = len(unique_chain_keys)

        link_freq = {
            k: round(v / w2, 6) for k, v in sorted(link_type_counts.items())
        } if w2 > 0 else {}

        out: Dict[str, Any] = {
            "summary": {
                "n_chains": n_chains,
                "unique_chain_sequences": unique_chains,
                "n_unit_types": len(units),
                "has_asymmetric_unit": any(u.is_asym for u in units),
                "has_any_stereo_unit": has_any_stereo_unit,
                "has_unit_configs": has_unit_configs,
                "has_tacticity": has_tacticity,
                "use_stereo_orient": use_stereo_orient,
                "include_config_in_fragment": include_config_in_fragment,
                "W1_total_units": w1,
                "W2_total_dyads": w2,
                "W3_total_triads": w3,
                "dp_mean": round(dp_mean, 4),
                "dp_std": round(dp_std, 4),
                "log_dp_mean": round(math.log(max(dp_mean, 1.0)), 6),
            },
            "composition": {
                "molar_fraction": molar_frac,
                "molar_fraction_chain_std": comp_std,
                "unit_counts_total": {u.code: monomer_counts[u.code] for u in units},
            },
            "link_stats": {
                "link_type_freq": link_freq,
                "asym_orientation_counts": dict(orient_counts),
            },
            "stereo_and_config": {
                "has_any_stereo_unit": has_any_stereo_unit,
                "unit_stereo_profiles": unit_stereo_profiles,
                "has_unit_configs": has_unit_configs,
                "config_freq": config_freq,
                "has_tacticity": has_tacticity,
                "tacticity": {
                    "W2_tacticity_diads": w2_tact,
                    "W3_tacticity_triads": w3_tact,
                    "diad_freq": tact_diad_freq,
                    "triad_freq": tact_triad_freq,
                    "meso_frac": round(meso_mean, 6) if meso_mean is not None else None,
                    "per_chain_meso_std": round(meso_std, 6) if meso_std is not None else None,
                },
            },
            "sequence_metrics": {
                "hetero_diad_mean": round(het_mean, 6),
                "hetero_diad_chain_std": round(het_std, 6),
                "avg_run_length": avg_run_lengths,
            },
            "units": [asdict(u) for u in units],
        }

        if order in ("dyad", "both"):
            out["dyad"] = {
                "freq": {k: round(v, 6) for k, v in sorted(dyad_freq.items(), key=lambda x: (-x[1], x[0]))},
                "top_k_pack": self._top_k_pack(dyad_freq, self.top_k_dyad),
            }
        if order in ("triad", "both"):
            out["triad"] = {
                "freq": {k: round(v, 6) for k, v in sorted(triad_freq.items(), key=lambda x: (-x[1], x[0]))},
                "top_k_pack": self._top_k_pack(triad_freq, self.top_k_triad),
            }

        return out

    def extract_from_config_json(
        self,
        config_path: str | Path,
        use_stereo_orient: bool = True,
        include_config_in_fragment: bool = False,
        order: str = "both",
    ) -> Dict[str, Any]:
        """直接从 batch_from_excel.py / pc_md_launcher.html 生成的 config.json 提取特征。"""
        data = json.loads(Path(config_path).read_text(encoding="utf-8"))
        units = [
            UnitSpec(
                code=u["code"],
                psmiles_fwd=u.get("psmiles_fwd", ""),
                psmiles_rev=u.get("psmiles_rev"),
                sym=u.get("symmetry", "sym"),
                stereo=u.get("stereo_info", "无立构/对称"),
                formula=u.get("formula", ""),
            )
            for u in data["repeating_units"]
        ]
        cp = data["chain_protocol"]
        if cp.get("chains"):
            chains = [
                ChainSpec(
                    indices=ch["indices"],
                    orientations=ch.get("orientations"),
                    configs=ch.get("configs"),
                )
                for ch in cp["chains"]
            ]
        else:
            n_ch = int(cp.get("chains_per_box", 1))
            single = ChainSpec(
                indices=cp["sequence_indices"],
                orientations=cp.get("sequence_orientations"),
                configs=cp.get("sequence_configs"),
            )
            chains = [single] * n_ch
        result = self.extract(
            units,
            chains,
            use_stereo_orient=use_stereo_orient,
            include_config_in_fragment=include_config_in_fragment,
            order=order,
        )
        result["sample_id"] = data.get("sample_id", "")
        result["sequence_type"] = cp.get("sequence_type", "")
        return result


# -----------------------------
# 自检单元测试
# -----------------------------
if __name__ == "__main__":
    import random

    featurizer = ChainFeaturizer(top_k_dyad=6, top_k_triad=6)

    # 测试 1：二元对称无规（10 条独立链）+ 整链反转不变性检查 + 无 configs 时置 None
    u_a = UnitSpec(code="A", psmiles_fwd="*Oc1ccc(C(C)(C)c2ccc(OC(=O)*)cc2)cc1", sym="sym")
    u_b = UnitSpec(code="B", psmiles_fwd="*Oc1ccc(C(C)(C)c2ccc(OC(=O)*)c(C)c2)cc1C", sym="sym")
    rng = random.Random(42)
    chains_10 = []
    for _ in range(10):
        seq = [0] * 14 + [1] * 14
        rng.shuffle(seq)
        chains_10.append(ChainSpec(indices=seq))

    f_fwd = featurizer.extract([u_a, u_b], chains_10)
    chains_rev = [ChainSpec(indices=list(reversed(ch.indices))) for ch in chains_10]
    f_rev = featurizer.extract([u_a, u_b], chains_rev)

    assert f_fwd["dyad"]["freq"] == f_rev["dyad"]["freq"], "Dyad 反转不变性失败！"
    assert f_fwd["triad"]["freq"] == f_rev["triad"]["freq"], "Triad 反转不变性失败！"
    assert f_fwd["stereo_and_config"]["has_tacticity"] is False
    assert f_fwd["stereo_and_config"]["tacticity"]["diad_freq"] is None
    assert f_fwd["stereo_and_config"]["tacticity"]["triad_freq"] is None
    print("[TEST 1 PASS] 二元对称 10 条独立链 | 反转不变性 OK | 无 configs 时立构置 None")

    # 测试 2：非对称单元整链反转不变性（验证已修复 fwd↔rev 同步翻转 bug）
    u_a2 = UnitSpec(code="A", psmiles_fwd="*A*", sym="sym")
    u_b2 = UnitSpec(
        code="B",
        psmiles_fwd="*O[C@@H]1CO[C@@H]2[C@H]1OC[C@H]2OC(=O)*",
        psmiles_rev="*C(=O)O[C@H]1CO[C@H]2[C@@H]1OC[C@@H]2O*",
        sym="asym",
        stereo="手性/非对称（异山梨醇型）",
    )
    asym_chains = [
        ChainSpec(indices=[0, 1, 0, 0, 1, 1], orientations=["fwd", "fwd", "fwd", "fwd", "fwd", "rev"]),
        ChainSpec(indices=[0, 1, 1, 0, 1], orientations=["fwd", "rev", "fwd", "fwd", "fwd"]),
    ]
    asym_rev = [
        ChainSpec(
            indices=list(reversed(ch.indices)),
            orientations=[
                ("rev" if o == "fwd" else "fwd") if [u_a2, u_b2][idx].is_asym else o
                for idx, o in reversed(list(zip(ch.indices, ch.normalized_orientations())))
            ],
        )
        for ch in asym_chains
    ]
    fa_fwd = featurizer.extract([u_a2, u_b2], asym_chains, use_stereo_orient=True)
    fa_rev = featurizer.extract([u_a2, u_b2], asym_rev, use_stereo_orient=True)
    assert fa_fwd["dyad"]["freq"] == fa_rev["dyad"]["freq"], f"非对称 Dyad 反转不一致: {fa_fwd['dyad']['freq']} vs {fa_rev['dyad']['freq']}"
    assert fa_fwd["triad"]["freq"] == fa_rev["triad"]["freq"], f"非对称 Triad 反转不一致: {fa_fwd['triad']['freq']} vs {fa_rev['triad']['freq']}"
    b_prof = fa_fwd["stereo_and_config"]["unit_stereo_profiles"]["B"]
    assert b_prof["chiral_count"] == 4 and b_prof["has_stereo_markers"] is True
    print(f"[TEST 2 PASS] 非对称手性链整链反转不变性 OK | B 手性中心数={b_prof['chiral_count']}")
    print("   Dyad 频率:", fa_fwd["dyad"]["freq"])
    print("   Triad 频率:", fa_fwd["triad"]["freq"])

    # 测试 3：顺反双键 SMILES 自动解析 + 链上立构规整度（m/r、mm/mr/rr）+ 反转不变性
    u_ch = UnitSpec(code="V", psmiles_fwd="*CC(/C=C\\C)*", sym="sym", stereo="含顺反双键")
    tact_chains = [
        ChainSpec(indices=[0] * 6, configs=["R", "R", "S", "S", "R", "S"]),
        ChainSpec(indices=[0] * 5, configs=["R", "S", "R", "R", "S"]),
    ]
    tact_rev = [
        ChainSpec(indices=list(reversed(ch.indices)), configs=list(reversed(ch.configs)))
        for ch in tact_chains
    ]
    ft_fwd = featurizer.extract([u_ch], tact_chains, include_config_in_fragment=True)
    ft_rev = featurizer.extract([u_ch], tact_rev, include_config_in_fragment=True)
    t_info = ft_fwd["stereo_and_config"]["tacticity"]
    v_prof = ft_fwd["stereo_and_config"]["unit_stereo_profiles"]["V"]
    assert v_prof["ez_bond_count"] == 1 and v_prof["ez_marker_count"] == 2
    assert t_info["diad_freq"] == ft_rev["stereo_and_config"]["tacticity"]["diad_freq"]
    assert t_info["triad_freq"] == ft_rev["stereo_and_config"]["tacticity"]["triad_freq"]
    assert abs(sum(t_info["diad_freq"].values()) - 1.0) < 1e-4
    assert abs(sum(t_info["triad_freq"].values()) - 1.0) < 1e-4
    print(f"[TEST 3 PASS] 立构规整度 m/r 与 mm/mr/rr OK | ez_bond_count={v_prof['ez_bond_count']}")
    print("   diad_freq :", t_info["diad_freq"], "| meso_frac =", t_info["meso_frac"])
    print("   triad_freq:", t_info["triad_freq"])

    # 测试 4：三元 Top-K 截断与长尾 p_rest 检查
    u_c = UnitSpec(code="C", psmiles_fwd="*C*", sym="sym")
    tri_chains = []
    for _ in range(10):
        seq = [0] * 10 + [1] * 10 + [2] * 10
        rng.shuffle(seq)
        tri_chains.append(ChainSpec(indices=seq))
    f_tri = featurizer.extract([u_a, u_b, u_c], tri_chains)
    pack = f_tri["triad"]["top_k_pack"]
    kept_sum = sum(x["freq"] for x in pack["items"])
    assert abs(kept_sum + pack["tail_prob"] - 1.0) < 1e-4, "Top-K + tail_prob 应为 1"
    print(f"[TEST 4 PASS] 三元 Triad 总类数={pack['num_total_types']} | 保留 Top-{pack['num_kept']} | tail_prob={pack['tail_prob']}")

    # 测试 5：对称方向归一化、混合连接类型与非法方向校验
    u_asym = UnitSpec(code="B", psmiles_fwd="*B*", psmiles_rev="*B_rev*", sym="asym")
    f_mix = featurizer.extract(
        [u_a2, u_asym],
        [
            ChainSpec([0, 1], ["fwd", "fwd"]),
            ChainSpec([0, 1], ["rev", "fwd"]),
            ChainSpec([1, 0], ["rev", "fwd"]),
        ],
        order="dyad",
    )
    assert f_mix["summary"]["unique_chain_sequences"] == 1
    assert f_mix["link_stats"]["link_type_freq"] == {"asym_sym": 1.0}
    for bad in ([], ["bad", "fwd"]):
        try:
            ChainSpec([0, 1], bad).normalized_orientations()
        except ValueError:
            pass
        else:
            raise AssertionError(f"非法 orientations 未报错: {bad}")
    print("[TEST 5 PASS] 对称方向归一化 / 混合连接 / 非法方向校验 OK")