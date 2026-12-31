"""同配比、同链长，改变排列顺序。运行 python demo_polymer.py。"""
import torch

from models.multiscale import MultiTokenizer
from models.polymer import PolymerEncoder, chain_stats, polymer_batch
from utils.fragment_builder import FragmentLibrary


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(2)
    library = FragmentLibrary({
        "A": "[*:1]Oc1ccc(C(C)(C)c2ccc(OC(=O)[*:2])cc2)cc1",
        "B": "[*:1]OCCCCOC(=O)[*:2]",
    })
    samples = []
    for sequence in ["ABABAB", "AAABBB"]:
        stats = chain_stats(library, [list(sequence)])
        samples.append(stats)
        print(sequence, {"".join(k): round(v, 3) for k, v in stats.items()})

    # 示例只展示数据流。正式训练时只用训练集构建词表。
    tokenizer = MultiTokenizer().fit(list(library.cache.values()))
    batch = polymer_batch(library, tokenizer, samples)
    model = PolymerEncoder(len(tokenizer.vocab)).eval()
    with torch.no_grad():
        out = model(**batch)
    for i, label in enumerate(["组成", "二元组", "三元组"]):
        same = torch.allclose(out["levels"][0, i], out["levels"][1, i])
        print(label, "相同" if same else "不同")
    print("聚合物向量形状", out["polymer"].shape)
    print("两个向量相同吗", torch.allclose(*out["polymer"]))
