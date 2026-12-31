"""运行 python demo_fragments.py 查看实际连接、分词和模型输出。"""
import torch

from models.encoder import MultiScaleEncoder
from models.multiscale import MultiTokenizer
from utils.fragment_builder import FragmentLibrary


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(2)
    units = {
        "A": "[*:1]Oc1ccc(C(C)(C)c2ccc(OC(=O)[*:2])cc2)cc1",
        "B": "[*:1]OCCCCOC(=O)[*:2]",
    }
    library = FragmentLibrary(units)
    rows = library.count([["A", "B", "A"], ["A", "B", "B"]])
    fragments = [fragment for _, fragment, _, _ in rows]
    for key, fragment, count, freq in rows:
        print("".join(key), count, round(freq, 3), fragment.smiles)

    tokenizer = MultiTokenizer().fit(fragments)
    example = library.get(["A", "B"])
    tokens, positions, extra = tokenizer.describe(example)
    print("AB 原始符号", tokens)
    print("AB 附加 Token 与成员原子", extra)
    print("AB 新键两端原子", example.joins)

    model = MultiScaleEncoder(len(tokenizer.vocab)).eval()
    with torch.no_grad():
        out = model(**tokenizer.batch(fragments))
    print("整体向量", out["global"].shape)
    print("全部隐藏状态", out["tokens"].shape)
    for i, (key, _, _, _) in enumerate(rows):
        if key == ("A", "B"):
            for kind in ["atom", "group", "bpe"]:
                print(kind, out["tokens"][i, out[kind + "_mask"][i]].shape)
            print("AB 连接区域", out["joins"][i, out["join_mask"][i]].shape)
