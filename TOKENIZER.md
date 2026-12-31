# PolymerML 分词器

把本包解压到 PolymerML 根目录。分词器只用 Python 标准库，先运行示例，再运行测试。

```bash
python models/tokenizer.py
python -m unittest discover -s tests -p test_tokenizer.py -v
```

## 三步读懂

1. tokenize 按 SMILES 符号切分。Cl、Br、[*:1]、[*:2]、[C@@H]、%12 各占一个位置。保留原始连接点，不推断方向，也不判断化学有效性。
2. encode 用词表查编号。默认词表 48 项，其中 PAD=0、UNK=1、MASK=2、CLS=3、SEP=4。后三种预留给模型，不自动插入。
3. batch_encode 把短序列右侧补零。默认补到本批最长，指定 max_length 时补到指定长度，超长报错。

```python
from models.tokenizer import SmilesTokenizer, tokenize

t = SmilesTokenizer()
train = ["*CC*", "[*:1]CC(Cl)[*:2]", "*[C@@H](F)C*"]
t.fit(train)  # 只在训练集上扩充词表
t.save("vocab.json")
t = SmilesTokenizer.load("vocab.json")
print(tokenize(train[1]))
print(t.batch_encode(train))
```

每个重复单元单独编码。使用训练集构建一次词表后，将 vocab.json 与模型权重一起保存，验证、测试和推理直接加载。未见过的合法方括号项会编码为 UNK，不能无损还原。若数据含空白、非法字符或未支持的语法，请核对原字符串。当前未在 PI1M 和 PolyOmics 全量语料上验证覆盖率。

## 后续接入 PyTorch

```python
import torch
batch = t.batch_encode(train)
ids = torch.tensor(batch["input_ids"], dtype=torch.long)
padding_mask = ids.eq(0)  # 传给 TransformerEncoder 的 src_key_padding_mask，True 表示忽略
embedding = torch.nn.Embedding(len(t.vocab), 128, padding_idx=0)
x = embedding(ids)  # [批大小, 序列长度, 128]，后续还需加入位置编码
```

## 在本地仓库提交

确认新增文件后，在仓库根目录执行。下方命令使用单独分支。

```bash
git switch -c feat/smiles-tokenizer
git add models/tokenizer.py tests/test_tokenizer.py TOKENIZER.md
git commit -m "Add a simple polymer SMILES tokenizer and tests"
git push -u origin feat/smiles-tokenizer
```
