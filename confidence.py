"""按性质和条件汇总重复记录。权重是训练系数，不是正确概率。"""
import argparse

import numpy as np
import pandas as pd

# 每个元组为原始列名、先验标准差、衰减尺度。仅为可调整的起点。
TASKS = {
    "density": ("平衡密度(g/cm³)", 0.005, 0.005),
    "tg": ("Tg_密度全温区(K)", 30.0, 20.0),
    "nd": ("nD", 0.005, 0.005),
    "abbe": ("Vd", 2.0, 2.0),
    "tg_window": ("Tg_ρ>=0.7ρ300(K)", 30.0, 20.0),
}
STRUCTURE = [
    "chains_json", "stats_json", "共聚类型", "单体1_SMILES", "单体2_SMILES", "单体3_SMILES", "单体4_SMILES",
    "单体1实际比例", "单体2实际比例", "单体3实际比例", "单体4实际比例",
    "端基", "聚合度DP", "链数", "头尾朝向模式", "立体化学具体说明", "拓扑类型", "立构规整度", "全盒链立构序列(R/S)",
    "全盒链序列(代码)", "全盒链朝向序列", "双键E/Z立构", "连接方式说明",
]
PROTOCOL = [
    "平衡温度(K)", "平衡压力(atm)", "力场", "力场版本", "电荷方法", "MD引擎版本",
    "控温方法", "控压方法", "平衡控压tau_p(ps)", "控温tau_t(ps)", "protocol_id",
]
THERMAL = [
    "Tg预设上限(K)", "Tg最低温(K)", "Tg降温间隔(K)", "Tg每区间步数",
    "降温控压tau_p(ps)", "time_step_fs", "cooling_rate_K_h", "heating_rate_K_h",
    "scan_direction", "scan_cycle", "tg_method", "cooling_mode",
]


def summarize(df, task):
    """已确认独立时填写 independent_id。同一条件下每个 ID 只贡献一次。"""
    target, _, _ = TASKS[task]
    df = df.dropna(subset=[target]).copy()
    if df.empty:
        raise ValueError(f"{target} 没有有效记录")
    if "data_source" not in df:
        df["data_source"] = "MD"  # 原始自建 MD 表
    if not df["data_source"].isin(["MD", "EXP"]).all():
        raise ValueError("data_source 仅接受 MD 或 EXP")
    df["单体1_SMILES"] = df["单体1_SMILES"].str.strip()
    if df[["单体1_SMILES", "聚合度DP", "共聚类型"]].isna().any().any():
        raise ValueError("请补全重复单元、DP 和共聚类型")
    if df["单体1_SMILES"].eq("").any():
        raise ValueError("重复单元不能为空")
    copoly = df["共聚类型"] != "homo"
    for field in ["chains_json", "stats_json"]:
        if field in df:
            copoly = copoly & df[field].isna()
    if copoly.any():
        for col in ["单体2_SMILES", "全盒链序列(代码)", "全盒链朝向序列"]:
            if col not in df or df.loc[copoly, col].isna().any():
                raise ValueError(f"共聚物缺少 {col}，无法确认序列相同")
    if not np.isfinite(df[target]).all() or (df[target] <= 0).any():
        raise ValueError("性质必须是有限正数，请先清理异常值")
    # 平衡密度在降温前测量，因此不按后续热历史拆组。
    fields = STRUCTURE + PROTOCOL + (THERMAL if task in ("tg", "tg_window") else [])
    keys = ["data_source"] + [c for c in fields if c in df]
    rows = []
    for values, group in df.groupby(keys, dropna=False, sort=True):
        y = group[target]
        known = "independent_id" in group and group["independent_id"].notna().all()
        if known:
            y = y.groupby(group["independent_id"]).mean()
        row = dict(zip(keys, values))
        row.update(records=len(group), n_eff=len(y) if known else 1,
                   mean=y.mean(), sd=y.std(), independent_ids=known)
        rows.append(row)
    return pd.DataFrame(rows)


def score(groups, prior_sd, tau, strength=4.0, md_base=0.6):
    """对每组计算方差收缩后的均值不确定性和相对分数。"""
    params = [prior_sd, tau, strength, md_base]
    if not np.isfinite(params).all() or min(params) <= 0 or md_base > 1:
        raise ValueError("参数须为有限正数，MD 基础权重不超过 1")
    out = groups.copy()
    n = out["n_eff"]
    variance = out["sd"].fillna(prior_sd) ** 2
    shrunk = ((n - 1) * variance + strength * prior_sd**2) / (n - 1 + strength)
    # 独立性未知时，观测波动只能提高噪声估计，不给重复次数奖励。
    unknown = ~out["independent_ids"]
    shrunk.loc[unknown] = variance.loc[unknown].clip(lower=prior_sd**2)
    out["uncertainty"] = np.sqrt(shrunk / n)
    base = out["data_source"].map({"MD": md_base, "EXP": 1.0})
    out["weight"] = base / (1 + (out["uncertainty"] / tau) ** 2)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--task", choices=TASKS, default="tg")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    groups = summarize(pd.read_csv(args.csv), args.task)
    result = score(groups, *TASKS[args.task][1:])
    result.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(result[["records", "n_eff", "sd", "weight"]].describe())
