# PolymerML

新版从[多性质训练说明](MULTITASK.md)开始。下面保留独立的密度基线以及多层级模型各步示例。

第一版用一个重复单元的 SMILES 估计均聚物的 MD 平衡密度。先用小模型跑通流程，再比较默认模型。两个配置都从随机权重训练，当前不包含共聚序列、DP、预训练或实验校正。

## 原版密度基线

在仓库根目录执行。测试环境为 Python 3.12、PyTorch 2.8 CPU、pandas 2.2。完整测试还需要 RDKit。

```bash
python -m pip install "torch>=2.6" "pandas>=2.2" rdkit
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

评分支持平衡密度、全温区 Tg、阈值温区 Tg、nD 和 Vd。新版多任务入口采用全温区 Tg。原版密度基线仅训练密度。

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

## 方案 B 的第 1 到 5 步

在仓库根目录运行 `python demo_fragments.py`。示例自带两种重复单元，不需要 CSV。原来的密度训练入口保持独立。

1. **构建片段**。按链分别统计长度为 1、2、3 的相邻窗口，各长度单独计算频率。示例 ABA 和 ABB 共有 AB、BA、AB、BB 四个二元窗口，AB 占 50%。AB 和 BA 分开计数，AB 只构建一次。RDKit 将 A 的右端和 B 的左端连接，记录新键两端的原子。
2. **识别官能团**。在拼好的 AB 上应用 configs/functional_groups.json 中的 SMARTS，保留跨连接处的完整官能团，允许碳酸酯基和羰基等匹配重叠。
3. **补充 BPE 片段**。仅在未受保护的连续单键原子间学习合并规则，保留原始 SMILES 符号。训练时只在训练集拟合词表和规则，用 save 和 load 复用。
4. **生成独立 Token**。原始符号、官能团、BPE 片段各占自己的位置。附加 Token 带有成员原子的平均嵌入，模型可以区分同一官能团在不同位置的出现。
5. **共享化学编码器**。三类 Token 一起进入同一个 4 层 Transformer。每个片段得到一个 128 维整体向量，另可单独取出每个官能团和连接位置的向量。输入上限为 512 个 Token，超长时报错。

以批次中的第 i 个片段为例，示例脚本中的 out 可按以下方式读取。

| 表达式 | 含义 |
| --- | --- |
| `out["global"][i]` | 对原始符号的上下文向量取平均 |
| `out["tokens"][i, out["group_mask"][i]]` | 每个官能团一行，换成 atom_mask 或 bpe_mask 可取对应类型 |
| `out["joins"][i, out["join_mask"][i]]` | 每条新键一行，取两端原子的上下文向量均值 |

### 输入约定和检查范围

- 目前支持两个端口、单键拼接的线性片段。建议明确标记 [*:1] 和 [*:2]，普通星号按输入顺序确定左右。单元代码中 !B 交换端口，B* 反转指定四面体立体中心，!B* 同时应用两项操作。多个中心时通过 flip_sites 指定原单元中从 0 开始的 RDKit 原子编号。构建成功不保证实际反应可行。
- 运行 `python check_fragments.py data/pc.csv` 检查自建 PC 表中共聚类型为 homo 的单体1_SMILES。该脚本在整批检查样本上拟合词表，只检查覆盖、连接和前向计算。
- 本示例使用随机初始化的模型。频率单独返回，尚未参与整链融合或性质预测。

## 第 6 步 组成与局部序列的融合

运行 `python demo_polymer.py`。示例中的两条链长度都是 6，A 和 B 各占一半。

| 序列 | 二元组频率 | 三元组频率 |
| --- | --- | --- |
| ABABAB | AB 60%，BA 40% | ABA、BAB 各 50% |
| AAABBB | AA 40%，AB 20%，BB 40% | AAA、AAB、ABB、BBB 各 25% |

在 models/polymer.py 中，所有化学片段共用第 5 步的编码器。同一批中每种片段只编码一次。频率直接参与向量加权，例如第一条链的二元组向量为 `0.6 × h(AB) + 0.4 × h(BA)`。三阶向量分别计算，拼上三个可用性标记，再用一层线性映射得到 128 维聚合物向量。反向传播可以更新共享编码器。

有多条真实链时，用 `chain_stats(library, [["A", "B"], ["B", "A"]])` 统计同一样品，链与链之间不连键。已知比例时可直接提供字典，例如 `{("A",): 2, ("B",): 2, ("C",): 6}`。每一阶需要提供该阶完整分布，未列出的项视为零，整阶省略表示未知。程序按阶归一化，不检查各阶是否能对应同一条真实链。

`levels` 保留各阶向量，`present` 标识哪些阶有数据，`polymer` 为融合结果。该表示无法区分前三阶频率完全相同的序列。第 6 步只生成结构表示。

## 第 7 步 按性质融合条件

运行 `python demo_conditions.py`。同一聚合物的结构只编码一次。使用 `condition_batch(rows)` 时，每条记录必须和 `polymer_batch` 的样品顺序一致。将两者传给 models/conditions.py 中的 ConditionedEncoder。

| 输出 | 输入条件 | 对应量 |
| --- | --- | --- |
| polymer | 无 | 第 6 步的结构向量 |
| density_features | 聚合度DP、平衡温度(K)、平衡压力(atm) | 降温前的平衡密度特征 |
| tg_features | 聚合度DP、cooling_rate_K_h | Tg 特征 |

四个条件按 DP、温度、压力、降温速率排序，分别使用 log10(DP)、T/300、log10(P)、log10(rate)/10。缺列、空字符串、None 和浮点 NaN 都表示未知。缺失位置填零，condition_mask 记录哪些条件已知。各分支把所需条件和对应标记拼到结构向量后，经线性层和 SiLU 得到 128 维特征。此处未加入性质回归头。

降温速率用正值 K/h。10 K/min 填 600。优先提供 cooling_rate_K_h。只有确认每个温区的有效耗时、希望使用区间平均速率时，才设置 cooling_mode 为 interval_average，并提供 time_step_fs。换算公式为 `Tg降温间隔(K) × 3.6e18 / (Tg每区间步数 × time_step_fs)`。若包含保温，区间平均速率和实际降温段速率可能不同。升温测量的速率应另存。平衡压力仅代表平衡阶段，因此此版没有把它当作 Tg 扫描压力。

示例仅检验条件输入是否进入相应分支。学习速率效应需要不同速率的观测，实验校准还需独立实验数据验证。
