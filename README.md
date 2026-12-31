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

## 可选的重复性评分与训练加权

[confidence.py](confidence.py) 按性质汇总记录。用以下命令生成本地评分表。CSV 输出含结构信息，请勿上传私有数据。

```bash
python confidence.py data/pc.csv --task density --output density_scores.csv
python confidence.py data/pc.csv --task tg --output tg_scores.csv
python confidence.py data/pc.csv --task tg_window --output tg_window_scores.csv
```

三种任务分别对应平衡密度、全温区 Tg 和阈值温区 Tg。两种 Tg 分开评估。缺失标签只跳过对应任务。当前只训练密度，Tg 暂用于检查标签质量。

### 数据约定

- 原始 MD 表无需改动。混合来源时，每行 data_source 必须是 MD 或 EXP。相同原始结构的不同来源会进入同一训练或验证集合，但分别统计均值。
- independent_id 仅在能确认独立重复时填写。相同 ID 内先取平均。只要组内有 ID 缺失，就不给次数奖励。任务名、不同文件名或相同随机种子不能证明独立性。
- 同一组应保持结构、DP、链序列、朝向、立构及协议一致。程序按已提供的列分组，详见 STRUCTURE、PROTOCOL、THERMAL。缺失字段无法判别差异，额外条件请写在 protocol_id。共聚物评分要求实际链序列与朝向，不能用于当前均聚物密度网络。
- Tg 额外区分 cooling_rate_K_h、heating_rate_K_h、time_step_fs、scan_direction、scan_cycle、tg_method 等。速率统一用 K/h 的正值。若原表没有时间步长，程序不会猜测速率。平衡密度不使用之后的降温条件。

### 评分含义

records 是原始行数，n_eff 是计入次数奖励的独立记录数，sd 是组内样本标准差。已确认独立时，按 (n−1) 个自由度与 4 个先验自由度加权平均样本方差和先验方差，再除以 n 并开方得到 uncertainty。独立性未知时，uncertainty 取先验标准差与观测标准差的较大值。单条使用先验。未知组的 mean 和 sd 仅描述原始记录。

weight = 来源系数 / (1 + (uncertainty / tau)²)。默认 MD 取 0.6，EXP 取 1。密度的先验标准差和 tau 均取 0.005 g/cm³，Tg 分别取 30 K 和 20 K。这些都是试验参数，尚未校准，不代表真实准确率。正式实验应仅用训练数据估计各来源和性质的噪声尺度，另在验证集选参。

### 加权对照

使用原始 CSV 训练。默认 median 为旧版中位数基线。比较权重效果时使用下列两条命令，保持分组、标签均值、种子及网络一致。

```bash
python train_density.py data/pc.csv --mode uniform --small --output checkpoints/uniform.pt
python train_density.py data/pc.csv --mode weighted --small --output checkpoints/weighted.pt
```

程序在整个训练集上把权重归一到平均值 1，再按批计算逐样本 Smooth L1 加权均值。验证 MAE 始终等权。混合来源时可加 --exp-share 0.7，将实验组总权重固定为 70%，组内按重复性分配，此时固定来源系数相消。该模式要求训练集两种来源都有。相同来源的统一系数也会在单来源训练时抵消。

若同一结构存在多个条件组，验证按组等权，某些结构可能计入多次。当前模型只见 SMILES，来源和条件用于评分及分组，不能输出条件特异的预测。请先统一密度的温压和定义。混合验证指标不能替代独立实验集评估。
