"""同一条链，只改变降温速率或平衡温度。"""
import torch

from models.conditions import ConditionedEncoder, condition_batch
from models.multiscale import MultiTokenizer
from models.polymer import chain_stats, polymer_batch
from utils.fragment_builder import FragmentLibrary


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(2)
    library = FragmentLibrary({"A": "*CC*", "B": "*CO*"})
    sample = chain_stats(library, [list("ABABAB")])
    tokenizer = MultiTokenizer().fit(list(library.cache.values()))
    base = {"聚合度DP": 6, "平衡温度(K)": 300, "平衡压力(atm)": 1,
            "cooling_rate_K_h": 60}
    rows = [base, dict(base, cooling_rate_K_h=600),
            {**base, "平衡温度(K)": 320}, dict(base, cooling_rate_K_h=None)]
    batch = polymer_batch(library, tokenizer, [sample] * len(rows))
    model = ConditionedEncoder(len(tokenizer.vocab)).eval()
    with torch.no_grad():
        out = model(**batch, conditions=condition_batch(rows))
    print("已知条件 [DP, 平衡温度, 平衡压力, 降温速率]", out["condition_mask"].tolist())
    for i, change in enumerate(["降温 60 → 600 K/h", "平衡温度 300 → 320 K"], 1):
        print(change)
        for key in ["polymer", "density_features", "tg_features"]:
            print(key, "相同" if torch.allclose(out[key][0], out[key][i], atol=1e-6) else "变化")
