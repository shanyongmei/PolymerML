import unittest

import torch

from models.multiscale import MultiTokenizer
from models.polymer import PolymerEncoder, chain_stats, polymer_batch
from utils.fragment_builder import FragmentLibrary


class PolymerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        cls.lib = FragmentLibrary({"A": "*CC*", "B": "*CO*"})
        cls.samples = [chain_stats(cls.lib, [list(s)]) for s in
                       ["ABABAB", "AAABBB", "AABBA", "ABBAA"]]
        cls.tok = MultiTokenizer().fit(list(cls.lib.cache.values()))
        cls.model = PolymerEncoder(len(cls.tok.vocab), width=16, layers=1).eval()

    def batch(self, samples):
        return polymer_batch(self.lib, self.tok, samples)

    def test_sequence(self):
        out = self.model(**self.batch(self.samples))
        a, b, c, d = out["levels"]
        torch.testing.assert_close(a[0], b[0])
        self.assertFalse(torch.allclose(a[1], b[1]))
        torch.testing.assert_close(c[:2], d[:2])
        self.assertFalse(torch.allclose(c[2], d[2]))
        self.assertFalse(torch.allclose(out["polymer"][2], out["polymer"][3]))

    def test_ratios_and_missing(self):
        batch = self.batch([{("A",): 2, ("B",): 3}, {("B",): .6, ("A",): .4},
                            {("A",): 1}, {("A",): 1, ("A","A"): 1}, {("B",): 1}])
        self.assertEqual(len(batch["tokens"]["ids"]), 3)
        out = self.model(**batch)
        torch.testing.assert_close(out["polymer"][0], out["polymer"][1])
        self.assertEqual(out["present"].tolist(), [[True, False, False]] * 3 +
                         [[True, True, False], [True, False, False]])
        self.assertEqual(out["levels"][:3, 1:].count_nonzero().item(), 0)
        torch.testing.assert_close(out["levels"][0, 0],
                                   .4 * out["levels"][2, 0] + .6 * out["levels"][4, 0])

    def test_gradients(self):
        self.model.zero_grad()
        out = self.model(**self.batch(self.samples))
        out["polymer"].square().mean().backward()
        for param in [self.model.chemical.token.weight, self.model.fuse.weight]:
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().sum().item(), 0)

    def test_invalid(self):
        for sample in [{}, {("A",): 0}, {("A",): -1}, {("A",): float("nan")},
                       {("A","B"): 1}, {"AB": 1}]:
            with self.assertRaises(ValueError):
                self.batch([sample])
