# PolymerML

第一版用一个重复单元的 SMILES 估计均聚物的 MD 平衡密度。先用小模型跑通流程，再比较默认模型。两个配置都从随机权重训练，当前不包含共聚序列、DP、预训练或实验校正。

## 快速运行

在仓库根目录执行。测试环境为 Python 3.12、PyTorch 2.8 CPU、pandas 2.2。已有 PyTorch 环境可以直接运行测试。

```bash
python -m pip install "torch>=2.6" "pandas>=2.2"
python -m unittest discover -s tests -v
```

把本地 CSV 放到 data/pc.csv。下列两条训练命令分别保存权重，最后一条加载小模型预测一个重复单元的密度。

```bash
python train_density.py data/pc.csv --small --output checkpoints/small.pt
python train_density.py data/pc.csv --output checkpoints/density.pt
python predict_density.py checkpoints/small.pt "[*:1]Oc1ccc(C(C)(C)c2ccc(OC(=O)[*:2])cc2)cc1"
```

当前训练脚本使用 CPU，默认 30 轮、批量 16、划分和初始化种子 42。可用 --epochs 和 --seed 修改。请使用新的 --output 路径保留旧结果。权重包含词表、模型配置、训练集标签均值和标准差、最佳轮次及验证 MAE。只加载可信来源的权重。

## 建议阅读顺序

| 入口 | 主要操作 | 默认模型的输出 |
|---|---|---|
| [分词器](models/tokenizer.py) | 切分 SMILES，映射为编号并右侧补零，见[分词示例](TOKENIZER.md) | B × L |
| [编码器](models/encoder.py) | 词嵌入加位置嵌入，4 层双向自注意力，忽略填充后求均值 | B × 128 |
| [回归头](models/density.py) | 128 → 32 → 1，输出标准化密度 | B |
| [训练](train_density.py) | Smooth L1、AdamW、验证并保存最佳权重 | 一个 pt 文件 |
| [预测](predict_density.py) | 重建词表和网络，将输出换回原始单位 | g/cm³ |

B 是同一批的结构数，L 是补齐后的 token 数，最多 128。注意力层只在同一重复单元内部计算。小模型用 2 层、64 维，两个配置都用 4 个注意力头。预测脚本拒绝未知词，验证时则用 UNK 并报告数量。分词器不检查化学有效性。

## 数据与评估

CSV 采用 UTF-8，需包含以下字段。

- 共聚类型（只支持 homo）、单体1_SMILES、平衡密度(g/cm³)、聚合度DP。
- 端基、平衡温度(K)、平衡压力(atm)、力场、电荷方法、链数。

同一批数据应来自同一模拟协议。脚本检查上述条件列和组内 DP，一旦发生变化就停止。条件仅用于检查。只将 SMILES 输入网络，先按相同原始字符串取密度中位数，再按组随机分为约 80% 训练和 20% 验证。仅在训练集上补充词表、计算标准化参数。

最低验证 MAE 用来选训练轮次，不能替代独立测试。不同写法可能对应同一个化学结构。正式对比前需统一连接点与结构标识，固定外部测试集，并让不同模型使用相同划分。
