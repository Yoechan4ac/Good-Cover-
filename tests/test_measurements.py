"""The published evidence can be checked without training or downloading data."""

import csv
import json
import unittest
from pathlib import Path

from benchmarks.summarize import summarize


class EvidenceTests(unittest.TestCase):
    def check_table(self, trials, summary, expected, combos):
        folder = Path(__file__).resolve().parents[1] / "benchmarks"
        with (folder / trials).open(encoding="utf-8", newline="") as f:
            raw = list(csv.DictReader(f))
        self.assertEqual(len(raw), expected)
        bounded = [r for r in raw if r["method"].endswith("-bounded")]
        self.assertEqual(len(bounded), expected * 3 // 10)
        self.assertTrue(all(float(r["max_error_limit"]) == 0.01 for r in bounded))
        with (folder / summary).open(encoding="utf-8", newline="") as f:
            table = list(csv.DictReader(f))
        self.assertEqual(len(table), combos)
        for actual, row in zip(summarize(raw), table, strict=True):
            self.assertEqual(row["runs"], "5")
            for key, value in actual.items():
                if isinstance(value, float):
                    self.assertAlmostEqual(float(row[key]), value, places=12)
                else:
                    self.assertEqual(row[key], str(value))
        return raw

    def test_aggregate_and_thresholds(self):
        self.check_table("measurements.csv", "summary.csv", 150, 30)

    def test_classification_counts_and_aggregates(self):
        rows = self.check_table("classification.csv", "classification_summary.csv", 50, 10)
        original = {}
        for row in rows:
            key = row["seed"]
            original.setdefault(key, row["original_accuracy"])
            self.assertEqual(original[key], row["original_accuracy"])
            n = int(row["rows"])
            changed = int(row["predictions_changed"])
            self.assertAlmostEqual(float(row["prediction_agreement"]), 1 - changed / n)
            delta = abs(float(row["original_accuracy"]) - float(row["restored_accuracy"]))
            self.assertLessEqual(delta, changed / n + 1e-12)
            if row["method"] == "npz-lossless":
                self.assertEqual(changed, 0)

    def test_sample_bytes_match_report(self):
        folder = Path(__file__).resolve().parents[1] / "benchmarks"
        train = json.loads((folder / "sample_training.json").read_text(encoding="utf-8"))
        compression = json.loads((folder / "sample_compression.json").read_text(encoding="utf-8"))
        for name in ("sample_settings.csv", "sample_external.csv"):
            with (folder / name).open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                n, size = int(row["array_bytes"]), int(row["archive_bytes"])
                extra = int(row["external_bytes"])
                self.assertAlmostEqual(float(row["first_use_ratio"]), n / (size + extra))
                self.assertAlmostEqual(float(row["ratio"]), n / size)
                if row["max_error"]:
                    self.assertLessEqual(float(row["max_abs"]), float(row["max_error"]))
                if name == "sample_external.csv":
                    self.assertEqual(extra, train["model_bytes"])
                    self.assertEqual(int(row["decoder_bytes"]), 0)
                elif row["bits"] == "10" and not row["max_error"]:
                    self.assertEqual(size, compression["archive_bytes"])
                    self.assertAlmostEqual(float(row["max_abs"]), compression["max_abs"])

    def test_inconsistent_evidence_is_rejected(self):
        directory = Path(__file__).resolve().parents[1] / "benchmarks"
        with (directory / "measurements.csv").open(encoding="utf-8") as f:
            record = next(row for row in csv.DictReader(f) if row["max_error_limit"])
        for broken in [dict(ratio="0.1"), dict(max_abs="0.5"), dict(recall_at_10="2")]:
            with self.assertRaises(ValueError):
                list(summarize([{**record, **broken}]))
        with self.assertRaises(ValueError):
            list(summarize([record, record]))
