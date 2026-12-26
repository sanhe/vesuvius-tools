"""Recompute the 26 December supplement from counts, offline with Python 3.11+."""
from collections import Counter, defaultdict
import csv
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "cross-scroll"
SCROLLS = ("PHerc0191", "PHerc0211", "PHerc0813", "PHerc0826", "PHerc1203", "PHerc1545")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def direction(points, pairs, inward):
    require(0 <= inward <= pairs <= points, "Inconsistent winding counts")
    if pairs < 20 or pairs * 5 < points or max(inward, pairs - inward) * 5 < 4 * pairs:
        return None
    return int(2 * inward > pairs)


def geometry(rows, atlas):
    expected = {key for key, r in atlas.items() if r["scroll"] in SCROLLS}
    require(len(rows) == len(expected) and {r["id"] for r in rows} == expected,
            "Missing, duplicate or unexpected grid")
    stats = defaultdict(Counter)
    for row in rows:
        key = row["id"]
        ref = atlas[key]
        count = stats[ref["scroll"]]
        count["screened"] += 1
        points, central, pairs, inward, overlap = (
            int(row[k]) for k in ("points", "central", "pairs", "inward", "overlap"))
        require(pairs <= central <= points and overlap in (0, 1), key)
        require(not ref["mesh"] or overlap, f"Missing mesh exclusion for {key}")
        mirrored = direction(points, pairs, inward)
        if mirrored is None:
            count["abstain"] += 1
        elif overlap:
            count["excluded"] += 1
        else:
            count["used"] += 1
            count["turn" if mirrored else "keep"] += 1
            if int(ref["mirrored"]) == mirrored:
                count["agree"] += 1
            else:
                count["missed" if mirrored else "extra"] += 1
                print(f"Disagreement: {key}, v1 cosine {ref['towards']}")
    return stats


def auc(positive, negative):
    """Probability that a positive outranks a negative, with half credit for ties."""
    require(len(positive) == len(negative) == 256 and min(positive + negative) >= 0,
            "Expected two nonnegative 8-bit histograms")
    require(min(sum(positive), sum(negative)) >= 100, "Insufficient class support")
    twice_wins = lower = 0
    for pos, neg in zip(positive, negative):
        twice_wins += pos * (2 * lower + neg)
        lower += neg
    return twice_wins / (2 * sum(positive) * lower)


def ink(rows, counts, atlas):
    hist = {}
    for r in counts:
        index = (r["test"], r["id"], r["order"], r["ink"])
        require(index not in hist, f"Duplicate histogram {index}")
        hist[index] = [int(r[str(i)]) for i in range(256)]

    seen = set()
    groups = defaultdict(list)
    for r in rows:
        test, key = r["test"], r["id"]
        require(test in ("A", "B") and (test, key) not in seen and key in atlas, key)
        seen.add((test, key))
        require(.4 <= float(r["coverage"]) <= 1, f"Invalid coverage {key}")
        if not r["published"] and not r["turned"]:
            continue
        scores = []
        sizes = []
        for order in ("published", "turned"):
            bins = [hist.pop((test, key, order, c), None) for c in ("1", "0")]
            require(None not in bins, f"Missing histogram {key}")
            sizes.append(tuple(map(sum, bins)))
            score = auc(*bins)
            require(isclose(score, float(r[order]), abs_tol=1e-12, rel_tol=0), f"AUC mismatch {key}")
            scores.append(score)
        require(sizes[0] == sizes[1], f"Different class counts {key}")
        before, other = scores
        flagged = atlas[key]["mirrored"] == "1"
        for scroll in (atlas[key]["scroll"], "all"):
            groups[test, scroll, "flagged" if flagged else "forced"].append((before, other))
            groups[test, scroll, "rule"].append((before, other if flagged else before))
    require(not hist, "Unmatched histograms")
    return groups


def main():
    atlas = {r["id"]: r for r in read(ROOT / "data/atlas15k_orientation.csv")}
    stats = geometry(read(DATA / "windings.csv"), atlas)
    print("Scroll      screened  abstain  overlap  used  keep-all  turn-all  agree  extra  missed")
    fields = "screened abstain excluded used keep turn agree extra missed".split()
    for name, count in [*stats.items(), ("all", sum(stats.values(), Counter()))]:
        print(f"{name:10}", *(f"{count[f]:7}" for f in fields))
    groups = ink(read(DATA / "ink.csv"), read(DATA / "counts.csv"), atlas)
    for (test, scroll, action), pairs in sorted(groups.items()):
        before, after = map(mean, zip(*pairs))
        print(f"{test} {scroll:10} {action:7} {len(pairs):2}  {before:.6f} -> {after:.6f}"
              f"  change {after - before:+.6f}  worse {sum(b < a for a, b in pairs)}")


if __name__ == "__main__":
    main()
