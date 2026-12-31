"""Format, error bounds, precision and size checks. No SciPy or PyTorch required."""

import struct
import unittest

import numpy as np

from goodcover import FormatError, Model, compress, decompress, encode_checked, inspect, quality
from goodcover._binary import Reader, inflate, seal
from goodcover.codec import _HEADER, _pack, _unpack
from goodcover.model import Decoder


def basis_model(dim=5, rank=2, count=3, shift=0.0):
    offsets = np.arange(count, dtype=np.float32)[:, None] * np.ones((1, dim), np.float32)
    basis = np.tile(np.eye(rank, dim, dtype=np.float32), (count, 1, 1))
    return Model(Decoder(np.full(dim, shift), np.ones(dim), offsets, (basis,)))


class BitPlaneTests(unittest.TestCase):
    def test_all_widths_and_padding(self):
        rng = np.random.default_rng(123)
        for width in range(33):
            for n, d in [(1, 1), (15, 3), (32, 1), (257, 11)]:
                q = rng.integers(0, 2**width, (n, d), dtype=np.uint32)
                r = Reader(_pack(q, width))
                np.testing.assert_array_equal(q, _unpack(r, n, d, width))
                r.finish()

    def test_deflated_and_corrupt_planes(self):
        q = np.ones((500, 6), np.uint32)
        packed = _pack(q, 9)
        self.assertLess(len(packed), 100)
        np.testing.assert_array_equal(q, _unpack(Reader(packed), 500, 6, 9))
        for buf in [packed[:-1], bytes(6), b"\xff" * 4, packed[:-2] + b"aa"]:
            with self.assertRaises(FormatError):
                _unpack(Reader(buf), 500, 6, 9)
        with self.assertRaises(FormatError):
            inflate(packed[4:], 2)


class CodecTests(unittest.TestCase):
    def setUp(self):
        self.m = basis_model()
        self.x = np.random.default_rng(14).normal(size=(7, 11, 5))

    def test_all_shapes_dtypes_and_bounds(self):
        for shape in [(5,), (1, 5), (3, 4, 5), (1, 1, 6, 5), (3, 2, 1, 2, 5)]:
            a = np.resize(self.x, shape)
            for dtype in ["float16", ">f4", "float64", "int32"]:
                x = a.astype(dtype)
                data, stats = encode_checked(x, self.m, max_error=0.001)
                y = decompress(data)
                self.assertEqual(y.shape, shape)
                self.assertEqual(y.dtype.kind, "f")
                self.assertLessEqual(np.max(np.abs(x.astype(float) - y)), 0.001)
                self.assertEqual(stats["archive_bytes"], len(data))
                self.assertFalse(stats["model_required"])

    def test_multiple_blocks_preserve_vector_order_and_duplicates(self):
        m = basis_model(4, 4, 1)
        x = np.random.default_rng(33).normal(size=(16385, 4)).astype("f4")[::-1]
        x[-1] = x[0]
        data = compress(x, m, bits=16)
        y = decompress(data)
        self.assertLess(len(data), x.nbytes)
        np.testing.assert_allclose(x, y, atol=1e-4, rtol=0)
        self.assertEqual(inspect(data).rows, len(x))

    def test_constant_codes_and_single_chart(self):
        m = basis_model(2, 2, 1)
        for bits in (2, 7, 8, 10, 12, 16):
            x = np.full((137, 2), 2.0)
            data = compress(x, m, bits=bits, max_error=1e-10)
            np.testing.assert_array_equal(x, decompress(data))

    def test_external_decoder_match(self):
        data, stats = encode_checked(self.x, self.m, embed=False)
        self.assertTrue(inspect(data).model_required)
        self.assertEqual(stats["first_use_bytes"], len(data) + len(self.m.to_bytes()))
        with self.assertRaisesRegex(FormatError, "external"):
            decompress(data)
        with self.assertRaisesRegex(FormatError, "wrong model"):
            decompress(data, basis_model(shift=1.0))
        restored = decompress(data, Model.from_bytes(self.m.to_bytes()))
        np.testing.assert_array_equal(restored, decompress(compress(self.x, self.m)))

    def test_cannot_silently_lose_an_outlier_with_bound(self):
        x = self.x.copy()
        x[0, 0, -1] = -93871.24
        y = decompress(compress(x, self.m, bits=2, max_error=0.01))
        self.assertLessEqual(np.abs(x - y).max(), 0.01)
        with self.assertRaisesRegex(ValueError, "max_error"):
            compress(x, self.m, max_error=1e-30)

    def test_reject_bad_arguments(self):
        for x in [
            [],
            ["1", "2"],
            [1 + 1j],
            [np.nan] * 5,
            [np.inf] * 5,
            [1, 2],
            np.array([2**54] * 5),
            np.array([object()] * 5),
            np.zeros((0, 5)),
        ]:
            with self.assertRaises(ValueError):
                compress(x, self.m)
        for kwargs in [
            dict(bits=1),
            dict(bits=17),
            dict(bits=5.5),
            dict(max_error=0),
            dict(max_error=np.inf),
            dict(max_error=np.nan),
            dict(route="gate"),
            dict(route="unknown"),
            dict(columns=["bad"] * 5),
        ]:
            with self.assertRaises(ValueError):
                compress(self.x, self.m, **kwargs)

    def test_malformed_or_huge_records(self):
        good = compress(self.x, self.m)
        for damaged in [
            good[:8],
            good[:-2],
            b"NEW!" + good[4:],
            good[:-1] + bytes([good[-1] ^ 1]),
            seal(good[:-33]),
            seal(good[:-32] + b"x"),
        ]:
            with self.assertRaises(FormatError):
                decompress(damaged)
        with self.assertRaisesRegex(FormatError, "limit"):
            decompress(good, max_bytes=self.x.nbytes - 1)
        body = bytearray(good[:-32])
        struct.pack_into("<Q", body, struct.calcsize(_HEADER), 2**60)
        with self.assertRaisesRegex(FormatError, "limit"):
            decompress(seal(body))
        m = self.m.to_bytes()
        for bad in [b"", m[:-3], seal(m[:-33]), seal(m[:-32] + b"!")]:
            with self.assertRaises(FormatError):
                Model.from_bytes(bad)

    def test_quality_zero_and_nonzero_rows(self):
        scores = quality([[0, 0], [1, 0], [-1, 0]], [[1, 1], [1, 0], [1, 0]])
        self.assertEqual(scores["cosine_rows"], 2)
        self.assertEqual(scores["mean_cosine"], 0)
        self.assertEqual(scores["max_abs"], 2)
        self.assertIsNone(quality([[0]], [[0]])["relative_l2"])
        self.assertIsNone(quality([[0]], [[0]])["mean_cosine"])
        with self.assertRaises(ValueError):
            quality([[1, 0]], [[1], [0]])
