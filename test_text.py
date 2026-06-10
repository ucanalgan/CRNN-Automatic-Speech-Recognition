import unittest

import text


class TestTextCodec(unittest.TestCase):
    def test_roundtrip(self):
        s = "hello world"
        self.assertEqual(text.decode(text.encode(s), collapse=False), s)

    def test_normalize_strips_unknown(self):
        self.assertEqual(text.normalize_text("Héllo!!"), "hllo")

    def test_blank_is_zero(self):
        self.assertEqual(text.BLANK_IDX, 0)

    def test_ctc_collapse(self):
        # [h, h, h, blank, e, e, l, l, blank, l, o, o] -> "hello"
        h = text.char_to_idx["h"]
        e = text.char_to_idx["e"]
        l = text.char_to_idx["l"]
        o = text.char_to_idx["o"]
        b = text.BLANK_IDX
        path = [h, h, h, b, e, e, l, l, b, l, o, o]
        self.assertEqual(text.decode(path, collapse=True), "hello")


if __name__ == "__main__":
    unittest.main()
