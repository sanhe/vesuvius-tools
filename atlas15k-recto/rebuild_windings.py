"""Recompute the six-scroll geometry table from ATLAS and local sheetwalk files."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import tifffile

import orient_atlas

ROOT = Path(__file__).resolve().parent
# Native L0 volume and winding count in sheetwalk scrolls-1.0.0.
SCROLLS = {
    "PHerc0191": ("20250821151635", 111),
    "PHerc0211": ("20250821151803", 94),
    "PHerc0813": ("20250821151723", 111),
    "PHerc0826": ("20250821151701", 77),
    "PHerc1203": ("20250820131727", 103),
    "PHerc1545": ("20250821151648", 92),
}


def load_cloud(folder, count):
    cloud = {}
    for number in range(1, count + 1):
        path = folder / f"w{number:03d}"
        scale = json.loads((path / "meta.json").read_text())["scale"]
        if not np.allclose(scale, 1 / 18):
            raise ValueError(f"Unexpected sheetwalk scale at {path}")
        xyz = np.stack([tifffile.imread(path / f"{c}.tif") for c in "xyz"], -1)
        good = (tifffile.imread(path / "confidence.tif") >= 80) & (xyz > 0).all(-1)
        if good.any():
            cloud[number] = xyz[good].astype(np.float32)
    return cloud


def windings(points, normals, cloud):
    """Return central winding IDs and signed votes. Zero means no usable match."""
    labels = np.concatenate([np.full(len(a), w, np.int16) for w, a in cloud.items()])
    tree = cKDTree(np.concatenate(list(cloud.values())))
    distance, index = tree.query(points, distance_upper_bound=15)
    near = np.flatnonzero(distance < 15)
    offset = tree.data[index[near]] - points[near]
    near = near[np.abs((offset * normals[near]).sum(1)) < 4]
    central = np.zeros(len(points), int)
    central[near] = labels[index[near]]
    del labels, tree

    signs = np.zeros((2, len(points)), np.int8)
    for side, step in enumerate((-1, 1)):
        for number, xyz in cloud.items():
            subset = near[central[near] + step == number]
            if not len(subset):
                continue
            distance, index = cKDTree(xyz).query(points[subset], distance_upper_bound=80)
            found = distance < 80
            ids = subset[found]
            projection = ((xyz[index[found]] - points[ids]) * normals[ids]).sum(1)
            good = (abs(projection) >= 8) & (abs(projection) >= .6 * distance[found])
            signs[side, ids[good]] = np.sign(projection[good])
    # The higher-numbered neighbour is outward. Count only opposite signs.
    return central, np.where(signs[0] * signs[1] == -1, signs[1], 0)


def overlaps(box, old_boxes):
    """Both boxes have a 12-voxel buffer in each direction."""
    low, high = box
    return any(np.all(low <= b + 24) and np.all(a <= high + 24) for a, b in old_boxes)


def rebuild(atlas, surfaces):
    import pyarrow.parquet as pq

    with (ROOT / "data/atlas15k_orientation.csv").open(newline="") as stream:
        old = {r["id"]: bool(r["mesh"]) for r in csv.DictReader(stream) if r["scroll"] in SCROLLS}
    boxes = {}
    for path in sorted(atlas.glob("*.parquet")):
        for row in pq.read_table(path, columns=["id", "box_min_xyz", "box_max_xyz"]).to_pylist():
            if row["id"] in old:
                boxes[row["id"]] = np.array([row["box_min_xyz"], row["box_max_xyz"]])
    frames = {s: {} for s in SCROLLS}
    for key, scan, grid in orient_atlas.patches(str(atlas), ids=old):
        scroll = key.split("-")[0]
        if f"/{scroll}/volumes/{SCROLLS[scroll][0]}-" not in scan or key in frames[scroll]:
            raise ValueError(f"Wrong scan or duplicate patch {key}")
        frames[scroll][key] = orient_atlas.frame(grid)
    if sum(map(len, frames.values())) != len(old):
        raise ValueError("Incomplete ATLAS input")

    for scroll, items in frames.items():
        keys = sorted(items)
        prior = [boxes[k] for k in keys if old[k]]
        cloud = load_cloud(surfaces / scroll / "windings", SCROLLS[scroll][1])
        points, normals = (np.concatenate(a) for a in zip(*(items[k] for k in keys)))
        mid, votes = windings(points, normals, cloud)
        del cloud
        start = 0
        for key in keys:
            count = len(items[key][0])
            region = slice(start, start + count)
            start += count
            yield [key, count, np.count_nonzero(mid[region]), np.count_nonzero(votes[region]),
                   np.sum(votes[region] < 0), int(overlaps(boxes[key], prior))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path, help="ATLAS directory containing Parquet files")
    parser.add_argument("surfaces", type=Path, help="parent of PHerc*/windings/")
    parser.add_argument("out", type=Path, help="new CSV path")
    args = parser.parse_args()
    rows = list(rebuild(args.atlas, args.surfaces))
    with args.out.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["id", "points", "central", "pairs", "inward", "overlap"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.out}")
