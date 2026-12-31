import unittest

import pandas as pd
import torch

from confidence import summarize, score
from train_density import split_groups, training_weights


def example(values):
    return pd.DataFrame({"单体1_SMILES": "*CC*", "聚合度DP": 30, "共聚类型": "homo",
                         "Tg_密度全温区(K)": values, "平衡密度(g/cm³)": 1.1})


class ConfidenceTest(unittest.TestCase):
    def test_repeatability(self):
        def weight(values):
            df = example(values)
            df["independent_id"] = range(len(values))
            return score(summarize(df, "tg"), 30, 20).weight.item()
        self.assertGreater(weight([449, 451]), weight([400, 500]))
        self.assertGreater(weight([450] * 5), weight([450] * 2))
        self.assertAlmostEqual(weight([450]), 0.6 / (1 + 30**2 / 20**2))

    def test_unconfirmed_and_duplicates(self):
        df = example([450, 450, 450])
        self.assertEqual(summarize(df, "tg").n_eff.item(), 1)
        df["independent_id"] = ["first", "first", "second"]
        self.assertEqual(summarize(df, "tg").n_eff.item(), 2)

    def test_different_rates_and_tasks(self):
        df = example([460, 470])
        df["cooling_rate_K_h"] = [600, 1200]
        self.assertEqual(len(summarize(df, "tg")), 2)
        self.assertEqual(len(summarize(df, "density")), 1)

    def test_sequence_and_orientation(self):
        df = example([460, 470, 480])
        df["共聚类型"] = "binary"
        df["单体2_SMILES"] = "*CO*"
        df["全盒链序列(代码)"] = ["AB", "BA", "AB"]
        df["全盒链朝向序列"] = ["++", "++", "+-"]
        self.assertEqual(len(summarize(df, "tg")), 3)

    def test_sources_and_split(self):
        df = example([460, 470, 480, 490])
        df["单体1_SMILES"] = ["*CC*", "*CC*", "*CO*", "*CS*"]
        df["data_source"] = ["EXP", "MD", "MD", "MD"]
        groups = score(summarize(df, "tg"), 30, 20)
        self.assertEqual(len(groups), 4)
        w = training_weights(groups, 0.7)
        self.assertAlmostEqual(float(w[0] / w.sum()), 0.7, places=6)
        ordered, cut = split_groups(groups, 42)
        self.assertFalse(set(ordered.index[:cut]) & set(ordered.index[cut:]))
        with self.assertRaises(ValueError):
            training_weights(groups.iloc[1:], 0.7)

    def test_gradient(self):
        df = pd.DataFrame({"weight": [0.9, 0.1]})
        pred = torch.tensor([0.5, 0.5], requires_grad=True)
        loss = torch.nn.functional.smooth_l1_loss(pred, torch.zeros_like(pred), reduction="none")
        (training_weights(df) * loss).mean().backward()
        self.assertAlmostEqual(float(pred.grad[0] / pred.grad[1]), 9., places=5)
