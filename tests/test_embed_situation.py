import math
import unittest

from retrieval.embed import StubEmbedder, dot, make_embedder, pack, unpack
from retrieval.pairing import Situation
from retrieval.situation import FORMATS, situation_text


class SituationTextTests(unittest.TestCase):
    S = Situation("where is my order", ("Customer: hi", "Shop: hello", "Customer: one more"), 0.0)

    def test_formats(self):
        self.assertEqual(situation_text(self.S, "with-context"), "Shop: hello | Customer: one more | Customer: where is my order")
        self.assertEqual(situation_text(self.S, "customer-first"), "Customer: where is my order | Customer: one more")
        self.assertEqual(situation_text(self.S, "customer-only"), "where is my order")

    def test_cap_and_unknown_format(self):
        self.assertLessEqual(len(situation_text(Situation("word " * 400, (), 0.0), cap=100)), 100)
        with self.assertRaises(ValueError):
            situation_text(self.S, "nope")

    def test_every_format_is_one_line(self):
        s = Situation("a\nb", ("Customer: c\nd",), 0.0)
        for fmt in FORMATS:
            self.assertNotIn("\n", situation_text(s, fmt))


class EmbedderTests(unittest.TestCase):
    def test_stub_is_deterministic_normalised_and_sized(self):
        e = StubEmbedder(128)
        a, b = e.embed(["where is my order", "where is my order"])
        self.assertEqual(a, b)
        self.assertEqual(len(a), 128)
        self.assertAlmostEqual(math.sqrt(dot(a, a)), 1.0)

    def test_similar_text_is_closer(self):
        e = StubEmbedder()
        q, near, far = e.embed(["where is my parcel", "where is my parcel please", "dishwasher safe mug"])
        self.assertGreater(dot(q, near), dot(q, far))

    def test_pack_roundtrip_is_float32(self):
        vec = [0.5, -0.25, 0.125]
        self.assertEqual(unpack(pack(vec)), vec)
        self.assertEqual(len(pack(vec)), 12)

    def test_make_embedder(self):
        self.assertEqual(make_embedder("stub:64").dim, 64)
        with self.assertRaises(ValueError):
            make_embedder("other")

    def test_sentence_transformers_is_optional(self):
        try:
            import sentence_transformers  # noqa: F401
        except ImportError:
            with self.assertRaises(RuntimeError):
                make_embedder("st:any-model")


if __name__ == "__main__":
    unittest.main()
