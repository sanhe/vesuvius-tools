"""Compare a complete Reader V4 score CSV with the archived 299-patch test."""
import argparse
import csv
from decimal import Decimal
from pathlib import Path

import numpy as np

from evaluate_turn import interval

DATA = Path(__file__).resolve().parent / "data"
ORIGINAL = DATA / "turn_test.csv"
REPEAT = DATA / "turn_test_v4_repeat.csv"
COLUMNS = ("reader-v4_published", "reader-v4_other_side")


def load_scores(path):
    rows = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["id"]
            if not key or key in rows:
                raise ValueError(f"{path}: missing or duplicate ID {key!r}")
            scores = tuple(Decimal(row[c]) for c in COLUMNS)
            if not all(v.is_finite() and 0 <= v <= 1 for v in scores):
                raise ValueError(f"{path}: invalid AUC for {key}")
            rows[key] = (row["scroll"], row["mirrored"]), scores
    return rows


def compare(path):
    old, new = load_scores(ORIGINAL), load_scores(path)
    if len(old) != 299 or old.keys() != new.keys():
        raise ValueError(f"Expected the 299 archived IDs, missing {len(old.keys() - new.keys())}, "
                         f"unexpected {len(new.keys() - old.keys())}")
    ids = sorted(old)
    for key in ids:
        if old[key][0] != new[key][0]:
            raise ValueError(f"Scroll or orientation changed for {key}")

    # Compare decimal values as stored so exactly 0.0015 does not count as larger.
    errors = np.array([[float(abs(a - b)) for a, b in zip(old[k][1], new[k][1])] for k in ids])
    before, after = (np.array([table[k][1] for k in ids], dtype=float) for table in (old, new))
    changed = np.sign(before[:, 1] - before[:, 0]) != np.sign(after[:, 1] - after[:, 0])
    large = errors > 0.0015
    print(f"{len(ids)} matched patches, {errors.size} scores")
    print(f"Absolute error vs archive: median {np.median(errors):.4f}, max {errors.max():.4f}")
    print(f"Above 0.0015: {large.sum()} scores on {large.any(axis=1).sum()} patches")
    print(f"Changes in sign of the turn effect, including ties: {changed.sum()}")

    scroll, flag = np.array([old[k][0] for k in ids]).T
    rng = np.random.default_rng(0)
    passed = True
    for value, label, size in (("1", "flagged", 108), ("0", "controls", 191)):
        group = flag == value
        if group.sum() != size:
            raise ValueError(f"Expected {size} {label}")
        # Keep the same bootstrap sequence as evaluate_turn.summary for V4 alone.
        for name in ("", *sorted(set(scroll))):
            mask = group if not name else group & (scroll == name)
            if not mask.any():
                continue
            mean = after[mask].mean(axis=0)
            drift = abs(mean - before[mask].mean(axis=0)).max()
            delta = after[mask, 1] - after[mask, 0]
            lo, hi = interval(delta, rng)
            print(f"{label} {name or 'all'} n={len(delta)}: {mean[0]:.6f} -> {mean[1]:.6f}, "
                  f"change {delta.mean():+.6f} [95% {lo:+.6f}, {hi:+.6f}], max mean drift {drift:.7f}")
            if not name:
                # Include the exact 0.002 boundary even when binary means round up.
                keys = [k for k, keep in zip(ids, group) if keep]
                for col in range(2):
                    total = sum(new[k][1][col] - old[k][1][col] for k in keys)
                    if abs(total) > Decimal("0.002") * size:
                        passed = False
                if (value == "1" and lo <= 0) or (value == "0" and hi >= 0):
                    passed = False
    return bool(passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, nargs="?", default=REPEAT,
                        help="V4 score CSV, defaults to the included repeat")
    args = parser.parse_args()
    try:
        ok = compare(args.scores)
    except (OSError, KeyError, ValueError, TypeError, ArithmeticError, csv.Error) as error:
        parser.exit(1, f"Invalid comparison: {error}\n")
    if not ok:
        parser.exit(1, "Group means or paired intervals outside the repeat criteria.\n")
    print("PASS: four group means within 0.002 and both intervals in the expected direction")
