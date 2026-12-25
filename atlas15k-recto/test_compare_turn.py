"""Offline regression checks for the published Reader V4 repeat."""
import contextlib
import csv
from decimal import Decimal
import io
import tempfile
import unittest
from pathlib import Path

import compare_turn


class Repeat(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "scores.csv"
        with compare_turn.REPEAT.open(newline="") as stream:
            self.rows = list(csv.DictReader(stream))

    def run_rows(self, rows):
        with self.path.open("w", newline="") as out:
            writer = csv.DictWriter(out, self.rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        with contextlib.redirect_stdout(io.StringIO()) as log:
            passed = compare_turn.compare(self.path)
        return passed, log.getvalue()

    def test_published_repeat_in_reverse_order(self):
        passed, output = self.run_rows(reversed(self.rows))
        self.assertTrue(passed)
        for value in ("299 matched patches, 598 scores", "median 0.0005, max 0.0049",
                      "52 scores on 47 patches", "including ties: 1", "0.563506 -> 0.745583",
                      "0.696665 -> 0.499871"):
            self.assertIn(value, output)

    def test_bad_rows(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                self.run_rows(rows)
        for field, value in (("scroll", "other"), ("mirrored", "?"), ("id", "missing"),
                             ("reader-v4_published", "nan"), ("reader-v4_other_side", "1.1")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.run_rows([{**self.rows[0], field: value}, *self.rows[1:]])

    def test_mean_tolerance_includes_boundary(self):
        field = "reader-v4_published"
        with compare_turn.ORIGINAL.open(newline="") as stream:
            rows = [{k: row[k] for k in self.rows[0]} for row in csv.DictReader(stream)]
        for row in rows:
            row[field] = str(Decimal(row[field]) + Decimal("0.002"))
        self.assertTrue(self.run_rows(rows)[0])
        rows[0][field] = str(Decimal(rows[0][field]) + Decimal("0.0001"))
        self.assertFalse(self.run_rows(rows)[0])

    def test_group_failure(self):
        changed = [{**row, "reader-v4_published": "0.0"} for row in self.rows]
        self.assertFalse(self.run_rows(changed)[0])
