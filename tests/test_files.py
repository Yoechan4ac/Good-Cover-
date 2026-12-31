"""Public CLI, CSV schema, filesystem safety and portable round trips."""

import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from goodcover.arrays import atomic_output, read_array
from goodcover.cli import main
from goodcover.files import compress_file, decompress_file
from goodcover.model import Decoder, Model


class FileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "特徴 量"
        self.root.mkdir()
        self.src = self.root / "入力.npy"
        self.out = self.root / "arch.gcz"
        self.path = self.root / "net.gcm"
        self.restored = self.root / "復元.npy"
        self.x = np.random.default_rng(211).normal(size=(20, 10, 6)).astype("f4")
        np.save(self.src, self.x)
        self.dec = Decoder(
            np.zeros(6),
            np.ones(6),
            np.zeros((1, 6), np.float32),
            (np.eye(3, 6, dtype=np.float32)[None],),
        )
        self.path.write_bytes(Model(self.dec).to_bytes())

    def cli(self, *args, expected=0):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main([str(arg) for arg in args])
        self.assertEqual(expected, code, err.getvalue())
        if code:
            self.assertNotIn("Traceback", err.getvalue())
            return err.getvalue()
        return json.loads(out.getvalue())

    def test_cli_standalone_decompression_in_clean_process(self):
        report = self.root / "report.json"
        stats = self.cli(
            "compress",
            self.src,
            "-m",
            self.path,
            "-o",
            self.out,
            "--max-error",
            "0.02",
            "--report",
            report,
        )
        self.assertEqual(stats, json.loads(report.read_text(encoding="utf-8")))
        self.assertEqual(stats["archive_bytes"], self.out.stat().st_size)
        self.assertEqual(stats["input_file_bytes"], self.src.stat().st_size)
        self.assertEqual(self.cli("inspect", self.out)["shape"], list(self.x.shape))
        self.src.unlink()
        self.path.unlink()
        code = (
            "import sys;from goodcover.files import decompress_file;"
            "decompress_file(sys.argv[1],sys.argv[2]);"
            "assert 'torch' not in sys.modules and 'scipy' not in sys.modules"
        )
        subprocess.run(
            [sys.executable, "-c", code, str(self.out), str(self.restored)], check=True, timeout=60
        )
        y = np.load(self.restored, allow_pickle=False)
        self.assertEqual(y.dtype, self.x.dtype)
        np.testing.assert_allclose(self.x, y, atol=0.02, rtol=0)

    def test_external_required_and_wrong_dimensions(self):
        stats = self.cli("compress", self.src, "-m", self.path, "-o", self.out, "--external")
        self.assertEqual(stats["decoder_bytes"], 0)
        self.assertEqual(
            stats["first_use_bytes"], self.path.stat().st_size + self.out.stat().st_size
        )
        self.cli("decompress", self.out, "-o", self.restored, expected=1)
        self.assertFalse(self.restored.exists())
        self.cli("decompress", self.out, "-o", self.restored, "-m", self.path)
        self.assertGreater(self.cli("compare", self.src, self.restored)["max_abs"], 0)
        other = self.root / "wrong.npy"
        np.save(other, np.zeros((5, 4)))
        with self.assertRaisesRegex(ValueError, "expects 6"):
            compress_file(other, self.root / "b.gcz", self.path)

    def test_integer_size_accounting_and_lossless_warning(self):
        x = np.zeros((120, 6), dtype=np.uint8)
        np.save(self.src, x)
        report = compress_file(self.src, self.out, self.path, max_error=0.01)
        original = io.BytesIO()
        np.savez_compressed(original, data=x)
        self.assertEqual(report["lossless_npz_bytes"], len(original.getvalue()))
        self.assertTrue(any("lossless NPZ" in w for w in report["warnings"]))
        self.assertTrue(any("Integer" in w for w in report["warnings"]))
        self.assertEqual(report["source_dtype"], "uint8")
        self.assertEqual(report["array_bytes"], x.nbytes)
        self.assertEqual(report["decoded_bytes"], 8 * x.size)
        self.assertAlmostEqual(report["compression_ratio"], x.nbytes / self.out.stat().st_size)
        decompress_file(self.out, self.restored)
        y = np.load(self.restored, allow_pickle=False)
        np.testing.assert_array_equal(x, y)
        self.assertEqual(y.dtype, np.float64)

    def test_schema_warning_and_optional_baseline(self):
        self.path.write_bytes(Model(self.dec, columns=tuple("abcdef")).to_bytes())
        stats = self.cli("compress", self.src, "-m", self.path, "-o", self.out, "--skip-npz")
        self.assertNotIn("lossless_npz_bytes", stats)
        self.assertTrue(any("Unlabeled" in warning for warning in stats["warnings"]))
        self.assertTrue(any("Relative" in warning for warning in stats["warnings"]))
        self.assertEqual(stats["archive_bytes"], stats["first_use_bytes"])
        self.assertIsNone(self.cli("inspect", self.out)["columns"])
        with self.assertRaisesRegex(ValueError, "limit"):
            decompress_file(self.out, self.restored, max_bytes=self.x.nbytes - 1)
        self.assertFalse(self.restored.exists())

    def test_csv_header_schema_and_precision(self):
        src = self.root / "numbers.csv"
        dst = self.root / "restored.csv"
        cols = ("赤", "二,三", "c", "d", "e", "f")
        self.path.write_bytes(Model(self.dec, columns=cols).to_bytes())
        x = self.x.reshape(-1, 6)
        np.savetxt(
            src, x, delimiter=",", header='赤,"二,三",c,d,e,f', comments="", encoding="utf-8-sig"
        )
        stats = compress_file(src, self.out, self.path, header=True, max_error=0.01)
        decompress_file(self.out, dst)
        y, headers = read_array(dst, header=True)
        self.assertEqual(headers, cols)
        self.assertEqual(np.max(np.abs(y - x)), stats["max_abs"])
        self.assertLessEqual(self.cli("compare", src, dst, "--header")["max_abs"], 0.01)
        self.path.write_bytes(Model(self.dec, columns=cols[::-1]).to_bytes())
        with self.assertRaisesRegex(ValueError, "feature order"):
            compress_file(src, self.root / "b.gcz", self.path, header=True)

    def test_refuse_overwrite_and_clean_partial_writes(self):
        self.out.write_bytes(b"keep")
        self.cli("compress", self.src, "-m", self.path, "-o", self.out, expected=1)
        self.assertEqual(self.out.read_bytes(), b"keep")
        self.cli("compress", self.src, "-m", self.path, "-o", self.out, "--force")
        self.cli("decompress", self.out, "-o", self.out, "--force", expected=1)
        self.cli("decompress", self.out, "-o", self.root / "bad.csv", expected=1)
        self.assertFalse((self.root / "bad.csv").exists())
        with self.assertRaises(SystemExit) as error:
            self.cli("decompress", self.out, "-o", self.restored, "--report", self.restored)
        self.assertEqual(error.exception.code, 2)
        occupied = self.root / "log.json"
        occupied.write_text("{}")
        self.cli("decompress", self.out, "-o", self.restored, "--report", occupied, expected=1)
        self.assertFalse(self.restored.exists())
        with self.assertRaises(RuntimeError):
            with atomic_output(self.restored) as tmp:
                tmp.write_bytes(b"incomplete")
                raise RuntimeError("interrupted")
        self.assertFalse(self.restored.exists())
        self.assertFalse(tmp.exists())

    def test_reject_nonshrinking_and_invalid_csv(self):
        np.save(self.src, self.x[0, 0])
        self.cli(
            "compress", self.src, "-m", self.path, "-o", self.out, "--require-smaller", expected=1
        )
        self.assertFalse(self.out.exists())
        src = self.root / "bad.csv"
        src.write_text("1,2,3,#4\n2,3,4,5", encoding="utf-8")
        with self.assertRaises(ValueError):
            read_array(src)
        np.save(self.src, np.array([{"untrusted": True}], dtype=object))
        with self.assertRaises(ValueError):
            read_array(self.src)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "optional training")
    def test_cli_train(self):
        new = self.root / "train" / "net.gcm"
        stats = self.cli("train", self.src, "-o", new, "--latent", 2, "--charts", 5)
        self.assertEqual(stats["input_shape"], list(self.x.shape))
        self.assertEqual(self.cli("inspect", new)["latent"], 2)
        self.cli("compress", self.src, "-m", new, "-o", self.out)
        self.cli("decompress", self.out, "-o", self.restored)
        self.assertEqual(np.load(self.restored).shape, self.x.shape)
