import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from models.properties import weighted_loss
from predict_properties import predict
from train_properties import load_model, prepare_targets, train
from utils.property_data import encode_rows, labeled_rows, split


def example():
    return pd.DataFrame({
        "单体1_SMILES": ["*CC*", "*CO*", "*CS*", "*CCC*", "*CN*", "*CCCO*"],
        "共聚类型": "homo", "聚合度DP": 20, "平衡温度(K)": 300,
        "平衡密度(g/cm³)": [1, 1.1, 1.15, 1.2, 1.3, 1.33],
        "Tg_密度全温区(K)": [400, 410, 415, 420, 430, 500],
        "nD": [1.4, 1.41, 1.42, 1.43, 1.44, None],
        "Vd": [40, 41, 42, 43, 44, 45],
    })


class PropertyTests(unittest.TestCase):
    def test_source_and_missing(self):
        df = example()
        df["data_source"] = ["EXP", "MD", "MD", "MD", "MD", "MD"]
        rows = labeled_rows(df, ["nd", "tg"])
        self.assertEqual(len(rows), 11)
        prepare_targets(rows)
        nd = [r for r in rows if r["task"] == "nd"]
        self.assertAlmostEqual(sum(r["loss_weight"] for r in nd), 5.5)
        self.assertGreater(nd[0]["loss_weight"], nd[1]["loss_weight"])
        p = torch.tensor([0.5, 0.5, 0.5], requires_grad=True)
        q = p.detach().clone().requires_grad_()
        loss = weighted_loss({"nd": p, "tg": q}, ["nd", "nd", "tg"],
                             torch.zeros(3), torch.tensor([1., .25, 1.]))
        loss.backward()
        self.assertAlmostEqual(float(p.grad[0] / p.grad[1]), 4)
        self.assertEqual(p.grad[2], 0)
        self.assertEqual(q.grad[0], 0)

    def test_per_task_switch(self):
        df = example()
        df["data_source"] = ["EXP"] + ["MD"] * 5
        rows = labeled_rows(df, ["density", "tg"])
        prepare_targets(rows, uniform_tasks=["tg"])
        weights = {t: {r["loss_weight"] for r in rows if r["task"] == t}
                   for t in ["density", "tg"]}
        self.assertEqual(len(weights["tg"]), 1)
        self.assertEqual(len(weights["density"]), 2)

    def test_no_leakage(self):
        rows = labeled_rows(example(), ["density", "tg"])
        encode_rows(rows)
        train_rows, val = split(rows, 42)
        self.assertFalse({r["family"] for r in train_rows} & {r["family"] for r in val})
        with self.assertRaises(ValueError):
            split(rows, 42, [r["family"] for r in rows])

    def test_stats_and_chain(self):
        base = {"单体1_SMILES": "*CC*", "单体2_SMILES": "*CO*", "共聚类型": "binary"}
        rows = [dict(base, chains_json=json.dumps([["A", "B"]])),
                dict(base, stats_json=json.dumps({"A": .5, "B": .5, "A B": 1}))]
        encode_rows(rows)
        self.assertEqual(rows[0]["sample"], rows[1]["sample"])
        with self.assertRaises(ValueError):
            encode_rows([base])

    def test_transfer_and_reload(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            csv, checkpoint = path / "data.csv", path / "pre.pt"
            df = example()
            df.to_csv(csv, index=False)
            train(csv, checkpoint, epochs=1, small=True)
            output = predict(csv, checkpoint, path / "out.csv")
            self.assertEqual(len(output.filter(regex="^预测_").columns), 4)
            source, _, _ = load_model(checkpoint)
            df["单体2_SMILES"] = "*CCO*"
            df["共聚类型"] = "binary"
            df["chains_json"] = json.dumps([["A", "B"] * 10])
            df.to_csv(csv, index=False)
            target = path / "fine.pt"
            train(csv, target, pretrained=checkpoint, freeze=True, epochs=1, tasks=["tg"])
            model, _, _ = load_model(target)
            for a, b in zip(source.encoder.structure.parameters(), model.encoder.structure.parameters()):
                torch.testing.assert_close(a, b)
            result = predict(csv, target, path / "out2.csv")
            self.assertEqual(list(result.filter(regex="^预测_")), ["预测_Tg_密度全温区(K)"])
