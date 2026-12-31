import unittest

import torch

from models.conditions import ConditionedEncoder, condition_batch, cooling_rate
from models.multiscale import MultiTokenizer
from models.polymer import chain_stats, polymer_batch
from utils.fragment_builder import FragmentLibrary


class ConditionTest(unittest.TestCase):
    def test_rate(self):
        row = {"Tg降温间隔(K)": 10, "Tg每区间步数": 16000}
        self.assertIsNone(cooling_rate(row))
        row["time_step_fs"] = 2
        self.assertIsNone(cooling_rate(row))
        row["cooling_mode"] = "interval_average"
        self.assertEqual(cooling_rate(row), 1.125e15)
        row["cooling_rate_K_h"] = "600"
        self.assertEqual(cooling_rate(row), 600)

    def test_missing(self):
        data = condition_batch([{}, {"聚合度DP": "", "平衡压力(atm)": 1,
                                     "cooling_rate_K_h": float("nan")}])
        self.assertTrue(data[0].isnan().all())
        self.assertEqual(data[1].isnan().tolist(), [True, True, False, True])
        self.assertEqual(data[1, 2].item(), 0)

    def test_invalid(self):
        for key, value in [("聚合度DP", 0), ("平衡温度(K)", -1),
                           ("平衡压力(atm)", float("inf")), ("cooling_rate_K_h", -10)]:
            with self.assertRaises(ValueError):
                condition_batch([{key: value}])

    def test_branches(self):
        torch.manual_seed(2)
        library = FragmentLibrary({"A": "*CC*"})
        sample = chain_stats(library, [list("AAA")])
        tok = MultiTokenizer().fit(list(library.cache.values()))
        base = {"聚合度DP": 3, "平衡温度(K)": 300, "平衡压力(atm)": 1,
                "cooling_rate_K_h": 60}
        rows = [base] + [{**base, k: v * 2} for k, v in base.items()] + [{}]
        batch = polymer_batch(library, tok, [sample] * len(rows))
        model = ConditionedEncoder(len(tok.vocab), width=16, layers=1).eval()
        out = model(**batch, conditions=condition_batch(rows))
        for key, changes in [("polymer", []), ("density_features", [1, 2, 3]),
                             ("tg_features", [1, 4])]:
            x = out[key]
            self.assertTrue(torch.isfinite(x).all())
            for i in range(1, 5):
                if i in changes:
                    self.assertFalse(torch.allclose(x[0], x[i], atol=1e-6))
                else:
                    torch.testing.assert_close(x[0], x[i], atol=1e-6, rtol=1e-5)
        (out["density_features"].sum() + out["tg_features"].sum()).backward()
        for p in model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        with self.assertRaises(ValueError):
            model(**batch, conditions=condition_batch([base]))
