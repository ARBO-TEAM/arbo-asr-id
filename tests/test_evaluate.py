import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate import corpus_error


class CorpusErrorTest(unittest.TestCase):
    def test_counts_edits_and_reference_units(self):
        pairs = [("selamat pagi", "selamat pagi", "id"), ("selamat pagi", "", "id"), ("", "extra", "id")]
        edits, units = corpus_error(pairs, normalise=False)
        self.assertEqual((edits, units), (3, 4))

    def test_normalisation_is_language_specific(self):
        edits, units = corpus_error([("Hello,  WORLD!", "hello world", "en")], normalise=True)
        self.assertEqual((edits, units), (0, 2))


if __name__ == "__main__":
    unittest.main()
