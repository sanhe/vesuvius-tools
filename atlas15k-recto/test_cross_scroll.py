"""Offline checks for winding votes, class masks and the dated ATLAS tables."""
from collections import Counter
import contextlib
import io
import unittest

import numpy as np

import check_cross_scroll as check
from rebuild_windings import overlaps, windings


class CrossScroll(unittest.TestCase):
    def test_two_neighbours_and_reversed_normal(self):
        points = np.array([[10., 10., 10.]] * 2)
        normals = np.array([[0, 0, 1], [0, 0, -1]])
        cloud = {i: np.array([[10., 10., i * 10.]]) for i in (0, 1, 2)}
        _, votes = windings(points, normals, cloud)
        np.testing.assert_array_equal(votes, [1, -1])
        del cloud[2]
        _, votes = windings(points, normals, cloud)
        np.testing.assert_array_equal(votes, [0, 0])

    def test_limits(self):
        self.assertEqual(check.direction(100, 20, 16), 1)
        self.assertEqual(check.direction(100, 20, 4), 0)
        for args in [(95, 19, 19), (101, 20, 20), (100, 20, 15)]:
            self.assertIsNone(check.direction(*args))
        box = np.array([[0, 0, 0], [1, 1, 1]])
        self.assertTrue(overlaps(box, [box + 25]))
        self.assertFalse(overlaps(box, [box + 26]))

    def test_auc_with_ties(self):
        low, high = [100] + [0] * 255, [0] * 255 + [100]
        self.assertEqual(check.auc(low, low), .5)
        self.assertEqual(check.auc(high, low), 1)
        self.assertEqual(check.auc(low, high), 0)
        with self.assertRaises(ValueError):
            check.auc(low, [0] * 256)

    def test_supplement(self):
        atlas = {r["id"]: r for r in check.read(check.ROOT / "data/atlas15k_orientation.csv")}
        rows = check.read(check.DATA / "windings.csv")
        with contextlib.redirect_stdout(io.StringIO()):
            stats = check.geometry(rows, atlas)
        total = sum(stats.values(), Counter())
        self.assertEqual([total[k] for k in ("screened", "abstain", "excluded", "used", "agree")],
                         [2866, 2057, 13, 796, 791])
        self.assertEqual((stats["PHerc1545"]["missed"], stats["PHerc1545"]["extra"]), (3, 2))
        with self.assertRaises(ValueError):
            check.geometry(rows[1:] + rows[-1:], atlas)
        scores, counts = (check.read(check.DATA / name) for name in ("ink.csv", "counts.csv"))
        result = check.ink(scores, counts, atlas)
        self.assertNotIn(("A", "all", "flagged"), result)
        for test, action, n, gain in [("A", "forced", 3, -.368617), ("B", "flagged", 3, .275562),
                                      ("B", "forced", 7, -.250881), ("B", "rule", 10, .082669)]:
            pairs = result[test, "all", action]
            self.assertEqual(len(pairs), n)
            self.assertAlmostEqual(sum(b - a for a, b in pairs) / n, gain, delta=1e-6)
        with self.assertRaises(ValueError):
            check.ink(scores, counts[:-1], atlas)
        with self.assertRaises(ValueError):
            check.ink([dict(scores[0], turned="0.5"), *scores[1:]], counts, atlas)
