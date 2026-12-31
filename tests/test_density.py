import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from models.density import DensityModel
from predict_density import predict
from train_density import read_samples, train


class DensityTest(unittest.TestCase):
    def test_padding(self):
        model = DensityModel(48).eval()
        ids = torch.tensor([[5, 13, 5]])
        padded = torch.tensor([[5, 13, 5, 0, 0], [5, 13, 13, 13, 5]])
        self.assertEqual(model.encoder(ids).shape, (1, 128))
        torch.testing.assert_close(model(ids), model(padded)[:1])
        with self.assertRaises(ValueError):
            model(torch.zeros((1, 3), dtype=torch.long))
        with self.assertRaises(ValueError):
            model(torch.ones((1, 129), dtype=torch.long))

    def test_gradient(self):
        model = DensityModel(48, width=64, layers=2)
        model(torch.tensor([[5, 13, 5]])).sum().backward()
        grad = model.encoder.token.weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad[13].abs().sum().item(), 0)
        self.assertEqual(grad[0].abs().sum().item(), 0)

    def test_grouping(self):
        df = pd.DataFrame({"单体1_SMILES": ["*CC*", "*CC*"], "平衡密度(g/cm³)": [1., 1.2],
                           "共聚类型": "homo", "聚合度DP": 20, "端基": "C", "平衡温度(K)": 300,
                           "平衡压力(atm)": 1, "力场": "test", "电荷方法": "test", "链数": 10})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.csv"
            df.to_csv(path, index=False)
            self.assertAlmostEqual(read_samples(path).item(), 1.1)
            df.loc[1, "聚合度DP"] = 30
            df.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                read_samples(path)

    def test_checkpoint(self):
        samples = pd.Series([1., 1.1, 1.2, 1.3], index=["*CC*", "*CO*", "*CN*", "*CS*"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            train(samples, path, epochs=1, small=True)
            value = predict(path, "*CO*")
            self.assertTrue(math.isfinite(value))
            self.assertEqual(value, predict(path, "*CO*"))
            with self.assertRaises(ValueError):
                predict(path, "*[13CH2]*")
