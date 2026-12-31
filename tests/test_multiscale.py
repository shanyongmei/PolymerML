import tempfile
import unittest
from pathlib import Path

import torch
from rdkit import Chem

from models.encoder import MultiScaleEncoder
from models.multiscale import MultiTokenizer
from utils.fragment_builder import FragmentLibrary, build_fragment


class FragmentTests(unittest.TestCase):
    def setUp(self):
        self.units = {"A": "[*:1]OCCCCOC(=O)[*:2]", "B": "[*:1]OC(C)COC(=O)[*:2]"}
        self.lib = FragmentLibrary(self.units)
        self.fragments = [self.lib.get(["A"] * n) for n in [1, 2, 3]]
        self.tok = MultiTokenizer().fit(self.fragments)

    def test_actual_bonds_and_overlap(self):
        for k, f in enumerate(self.fragments):
            mol = Chem.MolFromSmiles(f.smiles)
            ports = sorted(a.GetAtomMapNum() for a in mol.GetAtoms() if not a.GetAtomicNum())
            self.assertEqual(ports, [1, 2])
            extra = self.tok.describe(f)[2]
            groups = [set(idx) for name, idx in extra if name == "group:carbonate"]
            self.assertEqual(len(groups), k)
            self.assertEqual(len(f.joins), k)
            for a, b in f.joins:
                self.assertTrue(mol.GetBondBetweenAtoms(a, b))
                self.assertTrue(any({a, b} <= group for group in groups))
            self.assertEqual(sum(name == "group:carbonyl" for name, _ in extra), k + 1)

    def test_orientation_and_flip(self):
        units = {"A": "[*:1][C@H](F)C[*:2]", "B": "[*:1]ON[*:2]"}
        for code, element in [("B", "O"), ("!B", "N")]:
            f = build_fragment(["A", code], units)
            mol = Chem.MolFromSmiles(f.smiles)
            self.assertEqual(mol.GetAtomWithIdx(f.joins[0][1]).GetSymbol(), element)
        a = build_fragment(["B", "A"], units)
        b = build_fragment(["B", "A*"], units)
        self.assertNotEqual(a.smiles, b.smiles)
        for f in (a, b):
            self.assertIn("@", f.smiles)
        self.assertIn("@", build_fragment(["!A*"], units).smiles)

    def test_explicit_centers(self):
        units = {"D": "[*:1][C@H](F)[C@H](Cl)[*:2]"}
        with self.assertRaises(ValueError):
            build_fragment(["D*"], units)
        self.assertNotEqual(build_fragment(["D*"], units, {"D": [1]}),
                            build_fragment(["D*"], units, {"D": [3]}))
        with self.assertRaises(ValueError):
            self.lib.get(["A*"])
        with self.assertRaises(ValueError):
            build_fragment(["X"], {"X": "CC"})

    def test_chain_boundaries(self):
        rows = self.lib.count([["A", "B"], ["B", "A"]])
        self.assertEqual([r[0] for r in rows if len(r[0]) == 2], [("A", "B"), ("B", "A")])
        self.assertTrue(all(len(r[0]) < 3 and r[3] == 0.5 for r in rows))
        self.assertIs(self.lib.get(["A"]), self.fragments[0])

    def test_bpe(self):
        for f in self.fragments:
            extra = self.tok.describe(f)[2]
            protected = {i for name, sites in extra if name.startswith("group:") for i in sites}
            pieces = [sites for name, sites in extra if name.startswith("bpe:")]
            self.assertTrue(pieces)
            self.assertTrue(all(not protected.intersection(x) for x in pieces))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tokens.json"
            self.tok.save(path)
            other = MultiTokenizer.load(path)
            self.assertEqual(other.vocab, self.tok.vocab)
            self.assertEqual(other.describe(self.fragments[-1]), self.tok.describe(self.fragments[-1]))
        with self.assertRaises(ValueError):
            self.tok.batch(self.fragments, max_length=5)

    def test_independent_tokens_and_padding(self):
        t = self.tok
        model = MultiScaleEncoder(len(t.vocab), width=32, layers=1).eval()
        batch = t.batch(self.fragments)
        out = model(**batch)
        self.assertEqual(out["join_mask"].sum(1).tolist(), [0, 1, 2])
        single = model(**t.batch(self.fragments[:1]))
        torch.testing.assert_close(out["global"][0], single["global"][0])
        self.assertEqual(single["joins"].shape, (1, 0, 32))
        self.assertTrue(torch.allclose(batch["members"].sum(-1), (batch["kinds"] > 1).float()))
        out["global"][:, 0].sum().backward()
        for name in ["group:carbonate", "bpe:CCCC"]:
            self.assertGreater(model.token.weight.grad[t.ids[name]].abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
