# 第 8 到 10 步，训练和验证多性质模型

## 先跑一个小模型

在仓库根目录运行。下面三个命令分别安装依赖、训练和预测。若用 CPU 运行较慢，可以在终端设置 OMP_NUM_THREADS=2。

```bash
python -m pip install "torch>=2.6" "pandas>=2.2" rdkit
python train_properties.py data/pc.csv runs/pc.pt --small --epochs 10 --seed 42
python predict_properties.py data/new.csv runs/pc.pt runs/predictions.csv
```

默认自动选择可用的 CUDA 或 CPU。可指定 `--device cpu`。预测默认使用 CPU。小模型用 2 层、64 维，去掉 `--small` 后用 4 层、128 维。显存不足时先试 `--batch-size 2`。每次换实验请更换输出名。

## 输入表

保留 CSV 的中文表头和单位。建议先从自建均聚物汇总表开始，保留每条原始记录。每行需有共聚类型、单体1_SMILES、聚合度DP。数据来源 data_source 取 MD 或 EXP，整列缺失时默认 MD。不同实验方法、模拟方案用 protocol_id 区分。预测文件无需标签。

| 任务名 | CSV 标签列 | 预测头使用的特征 |
| --- | --- | --- |
| density | 平衡密度(g/cm³) | 结构、DP、平衡温度(K)、平衡压力(atm) |
| tg | Tg_密度全温区(K) | 结构、DP、cooling_rate_K_h |
| nd | nD | 结构 |
| abbe | Vd | 结构 |

第 8 步的每个预测头是两层全连接网络，中间用 SiLU。光学数据应先统一波长和测试条件。只训练有标签的性质，空白标签不计损失。单任务对照加 `--tasks tg`。训练集每项需有至少两个不同数值。以 K 为单位输入 Tg，降温速率用正的 K/h。未知条件留空，不能把未知速率填成 0。不同温区的 Tg 不要混在同一列。

### 共聚物和序列

A、B、C、D 对应单体1_SMILES 到单体4_SMILES。填实际参与的单元，每个单元要有两个端口。普通正向均聚物用 homo，程序按 DP 生成一到三元组。共聚物应在以下两列中选择一列填写。示例是单元格的内容，导出 CSV 时请让表格软件或 pandas 处理引号。

- `chains_json` 可填 `[["A","B","A"],["B","B","A"]]`。每条链单独计数，方向变化写成 !B，立体反转写成 B*。多立体中心需先提供明确的立体 SMILES。输入完整链时请核对 DP 与实际链长。
- `stats_json` 可填 `{"A":2,"B":2,"C":6}`，也可填 `{"A":1,"B":1,"A B":3,"B A":2}`。每个阶数独立归一化。未知阶数整阶省略，顺序 AB、BA 分开。程序不会从比例猜测邻接关系，也不强行解析含连字符的原始链名。

序列字段用于构造一至三元组。端基、力场等元数据可用于区分重复组，当前预测网络未直接编码这些字段。

## 第 9 步，可信度对照

```bash
python train_properties.py data/pc.csv runs/equal.pt --small --uniform
python train_properties.py data/pc.csv runs/partial.pt --small --uniform-tasks tg
```

默认按可信度加权，第一条全等权，第二条仅让 Tg 等权。每项性质独立汇总重复记录。确认独立的重复模拟才提供 independent_id。相同 ID 先取均值。没有可靠 ID 时有效次数取 1，波动大仍会降低权重。

[confidence.py](confidence.py) 中 EXP 基础系数为 1，MD 为 0.6，再根据均值的不确定性折减。nD 的先验标准差与衰减尺度暂取 0.005，Vd 均取 2。这些都是可调整的初值。训练时每项性质总权重相同，组内按相对分数分配。每个标签先用本任务训练集均值和标准差标准化，再计算加权 Smooth L1。可信度不作为网络输入，不能单靠权重消除 MD 系统偏差。

## 第 10 步，验证和迁移

先用有标签的源数据训练，再迁移同一套词表和编码器。目标数据重新估计标签尺度，回归头重新初始化。下面两条分别做整体微调和冻结结构主干的对照，冻结时条件层仍能学习。

```bash
python train_properties.py data/copolymer.csv runs/fine.pt --pretrained runs/pc.pt --lr 0.0001
python train_properties.py data/copolymer.csv runs/frozen.pt --pretrained runs/pc.pt --freeze
```

至少需要三种不同的单元组合。按去除原子映射后的规范 SMILES 组合分组，约 80% 训练、20% 验证。同一组合的配比、序列和重复记录留在同一侧。迁移验证排除源数据出现过的组合。不同组合仍可能共享单元。评估同一组合内部的序列效应需要另设专门划分。

| 训练输出 | 用途 |
| --- | --- |
| .pt 和 .vocab.json | 最优权重和对应词表，放在同一路径、保持同一前缀 |
| .training.csv | 核对分组均值、标准差、有效次数、原始分数及最终权重 |
| .history.csv | 每轮各性质原单位 MAE 和综合指标 |
| .validation.csv | 最优轮次的真实值、预测值、训练均值基线和绝对误差 |

按各任务验证 MAE 除以训练标准差后取平均，越小越好。验证按标签组等权，单个结构可能贡献多个条件组。验证集参与选轮次，论文报告还需独立测试集。预测过程只会输出本次训练过的性质，遇到未知 Token 会提示。运行 `python -m unittest discover -s tests` 可检查分组、梯度、模型重载及迁移。

## 复现三种权重的对照

```bash
python compare_properties.py data/pc.csv runs/comparison
```

默认用小模型、10 轮、随机种子 42、7、123。每个种子固定相同的划分和初始权重，对比 equal（两项等权）、pc（两项可信度加权）和 partial（仅密度加权）。检查验证记录是否一致后，输出 results.csv。baseline 是只用训练集该性质均值预测时的验证 MAE。想先快速检查流程可以加 `--seeds 42 --epochs 1`。
