import tempfile
import unittest
from pathlib import Path

from models.tokenizer import SmilesTokenizer, tokenize


class TokenizerTest(unittest.TestCase):
    def test_atoms(self):
        self.assertEqual(tokenize("[*:1]C(Br)Cl"), ["[*:1]", "C", "(", "Br", ")", "Cl"])
        self.assertEqual(tokenize("*[C@@H](F)[*:2]"), ["*", "[C@@H]", "(", "F", ")", "[*:2]"])

    def test_rings_and_bonds(self):
        self.assertEqual(tokenize("C%12"), ["C", "%12"])
        s = r"F/C=C\F"
        self.assertEqual("".join(tokenize(s)), s)

    def test_padding(self):
        t = SmilesTokenizer()
        batch = t.batch_encode(["*C*", "*CC*"])
        self.assertEqual(batch["attention_mask"][0], [1, 1, 1, 0])
        self.assertEqual(batch["input_ids"][0][-1], 0)
        self.assertEqual(t.decode(batch["input_ids"][0]), "*C*")
        with self.assertRaises(ValueError):
            t.batch_encode(["*CC*"], max_length=3)

    def test_vocab(self):
        t = SmilesTokenizer()
        self.assertEqual(t.encode("[NH+]"), [1])
        t.fit(["*[NH+]C*", "*[13C]*"])
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "vocab.json"
            t.save(file)
            other = SmilesTokenizer.load(file)
            self.assertEqual(other.decode(t.encode("*[NH+]C*")), "*[NH+]C*")
            self.assertEqual(other.token_to_id, t.token_to_id)

    def test_invalid(self):
        for s in ["", "*C ?*", "[C", "[PAD]", "*C%1*"]:
            with self.assertRaises(ValueError):
                tokenize(s)
