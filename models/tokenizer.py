"""聚合物 SMILES 分词。只做文本切分，不判断化学结构是否合法。"""
import json
import re
from pathlib import Path

# 先匹配完整的方括号原子、双字母元素和两位环号，再匹配单字符。
PATTERN = re.compile(r"\[[^\[\]\s]+\]|Br|Cl|%[0-9]{2}|[BCNOPSFIbcnops0-9*()=#$:/\\.+@-]")
SPECIAL = ["[PAD]", "[UNK]", "[MASK]", "[CLS]", "[SEP]"]
COMMON = ["*", "[*:1]", "[*:2]", "Br", "Cl", "[C@H]", "[C@@H]"]
COMMON += list("BCNOPSFIbcnops0123456789()=#$:/\\.+@-")


def tokenize(smiles):
    """把一个重复单元切成 token，遇到无法解析的字符直接提示。"""
    tokens = PATTERN.findall(smiles)
    if not tokens or "".join(tokens) != smiles or any(t in SPECIAL for t in tokens):
        raise ValueError(f"请检查 SMILES 是否为空、含空格或不支持的符号：{smiles!r}")
    return tokens


class SmilesTokenizer:
    def __init__(self, vocab=None):
        self.vocab = SPECIAL + COMMON if vocab is None else vocab
        self.token_to_id = {token: i for i, token in enumerate(self.vocab)}
        if self.vocab[:5] != SPECIAL or len(self.token_to_id) != len(self.vocab):
            raise ValueError("词表的特殊 token 顺序错误或存在重复项")

    def fit(self, train_smiles):
        """仅用训练集补充词表，例如 [NH+]、[13C]。建模型前完成。"""
        new = set()
        for smiles in train_smiles:
            new.update(tokenize(smiles))
        self.vocab.extend(sorted(new.difference(self.vocab)))
        self.token_to_id = {t: i for i, t in enumerate(self.vocab)}

    def encode(self, smiles):
        """返回一条变长 ID 序列。未知 token 使用 [UNK]。"""
        unk = self.token_to_id["[UNK]"]
        return [self.token_to_id.get(t, unk) for t in tokenize(smiles)]

    def batch_encode(self, smiles_list, max_length=None):
        """右侧补齐。attention_mask 中 1 表示有效位置，0 表示填充。"""
        rows = [self.encode(s) for s in smiles_list]
        longest = max(len(row) for row in rows)
        width = longest if max_length is None else max_length
        if longest > width:
            raise ValueError(f"最长序列有 {longest} 个 token，超过上限 {width}，未截断")

        ids, masks = [], []
        for row in rows:
            n = width - len(row)
            ids.append(row + [self.token_to_id["[PAD]"]] * n)
            masks.append([1] * len(row) + [0] * n)
        return {"input_ids": ids, "attention_mask": masks}

    def decode(self, ids):
        """忽略填充，保留 [UNK] 等标记，方便检查。"""
        return "".join(self.vocab[i] for i in ids if i != 0)

    def save(self, path):
        Path(path).write_text(json.dumps(self.vocab, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


if __name__ == "__main__":
    tokenizer = SmilesTokenizer()
    example = "[*:1]CC(Cl)[*:2]"
    print("分词结果", tokenize(example))
    print("数字编号", tokenizer.encode(example))
    print("批量输入", tokenizer.batch_encode([example, "*CC*"]))
