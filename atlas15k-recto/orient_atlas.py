"""Find and undo the mirrored grids of the ATLAS-15k surface patches.

usage: orient_atlas.py orient ATLAS_DIR SCROLL OUT.csv [--umbilicus FILE.json | --sample 200]
       orient_atlas.py export ATLAS_DIR ORIENTATION.csv OUT_DIR ID [ID ...]

A grid is mirrored when cross(columns, rows), in x y z, points to the scroll
axis. The published segment meshes, on which text reads the right way round, all
point away from it. On a mirrored grid the picture is flipped left to right and
the layers of a rendered stack run backwards.

orient writes one row per patch: mirrored (0 or 1), towards (cosine between the
grid normal and the way to the axis; near 0 means unsure) and ct (grey levels,
positive when the CT shows the gap on the side the normal points to; empty where
it was not measured). With --umbilicus, an axis file in the frame of the same scan,
the axis is read from it. Check the frame: the file of PHerc. 139 in the open
bucket belongs to the 2.399 um scan and needs that scan's transform.
Without it, the axis is fitted to the grid normals and to the CT on both sides of
up to --sample patches (200 by default), streamed at half resolution.
export writes patches as tifxyz folders with the mirrored ones turned, so that
one setting reads all of them from the written side.
ATLAS_DIR holds the parquet files of huggingface.co/datasets/Qualzz20/ATLAS-15k.
Needs numpy and pyarrow; for the fit also requests and torch; for export
also tifffile.
"""
import argparse, csv, glob, json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np

OFFSETS = np.array([-6, -4, 4, 6])
LOCAL = threading.local()


def session():
    """Connections to the open bucket. A busy server (503) is asked again, for up to half a minute."""
    import requests
    from urllib3.util import Retry
    again = Retry(total=5, backoff_factor=1, status_forcelist=[500, 502, 503, 504], raise_on_status=False)
    made = requests.Session()
    for scheme in ('https://', 'http://'):
        made.mount(scheme, requests.adapters.HTTPAdapter(pool_maxsize=12, max_retries=again))
    return made


def patches(atlas, scroll=None, ids=None):
    import pyarrow.parquet as pq
    for f in sorted(glob.glob(atlas + '/*.parquet')):
        file, start = pq.ParquetFile(f), 0
        names = file.read(columns=['id', 'scroll']).to_pylist()
        wanted = {i for i, r in enumerate(names) if (r['scroll'] == scroll if scroll else r['id'] in ids)}
        if not wanted:
            continue
        for batch in file.iter_batches(8, columns=['id', 'scan', 'x', 'y', 'z']):      # a few grids in memory at a time
            for i in range(batch.num_rows):
                if start + i in wanted:
                    lines = [batch.column(c)[i].values for c in 'xyz']
                    grid = np.stack([v.flatten().to_numpy(zero_copy_only=False).reshape(len(v), -1) for v in lines], -1)
                    yield batch.column('id')[i].as_py(), batch.column('scan')[i].as_py(), grid.astype(np.float32)
            start += batch.num_rows


def frame(grid, step=8):
    """Points and unit normals cross(columns, rows) on every STEP-th node."""
    grid = np.where((grid >= 0).all(-1, keepdims=True), grid, np.nan)
    s = step
    across = grid[s:-s, 2 * s:] - grid[s:-s, :-2 * s]
    down = grid[2 * s:, s:-s] - grid[:-2 * s, s:-s]
    normal, point = np.cross(across, down)[::s, ::s], grid[s:-s, s:-s][::s, ::s]
    with np.errstate(invalid='ignore', divide='ignore'):
        normal = normal / np.linalg.norm(normal, axis=-1, keepdims=True)
    good = np.isfinite(normal).all(-1) & np.isfinite(point).all(-1)
    return point[good], normal[good]


def gap_side(scan, point, normal):
    """CT 4 to 6 voxels behind the surface minus the CT in front of it."""
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = session()
    at = point[:, None] + OFFSETS[None, :, None] * normal[:, None]
    at = np.maximum(np.rint(at[..., ::-1] / 2 - .25).astype(int), 0)       # z y x at level 1
    chunk, value = at // 128, np.zeros(at.shape[:2], np.float32)
    root, found = scan.rstrip('/').rsplit('/', 1)[0] + '/1/', False
    for key in np.unique(chunk.reshape(-1, 3), axis=0):
        answer = LOCAL.session.get(root + '/'.join(map(str, key)), timeout=60)
        if answer.status_code == 404:          # absent from a sparse volume
            continue
        answer.raise_for_status()
        block = np.frombuffer(answer.content, np.uint8).reshape(3 * (128,))
        here = (chunk == key).all(-1)
        value[here] = block[tuple((at[here] - key * 128).T)]
        found = True
    if not found:                              # papyrus was traced here, so the scan has moved
        raise FileNotFoundError(f'no block of the scan around this patch: {root}')
    value = value.mean(0)
    return float(value[:2].mean() - value[2:].mean())


def fit_axis(centre, normal, ct):
    """Cosine to a piecewise linear axis that suits the normals and the CT."""
    import torch
    P, N = (torch.tensor(np.asarray(a), dtype=torch.float32) for a in (centre, normal[:, :2]))
    N = N / N.norm(dim=1, keepdim=True)
    seen = torch.tensor(np.isfinite(ct))
    vote = torch.tensor(np.tanh(np.nan_to_num(ct) / 6), dtype=torch.float32)
    knots = int(np.clip(len(P) // 60 + 2, 2, 8))
    t = (P[:, 2] - P[:, 2].min()) / (P[:, 2].max() + 1 - P[:, 2].min()) * (knots - 1)
    i = t.long().clamp(max=knots - 2)
    f, middle, spread, best = (t - i)[:, None], P[:, :2].median(0).values, P[:, :2].std(), None
    for start in np.ndindex(3, 3):
        A = (torch.tensor(start, dtype=torch.float32) - 1).mul(.7).repeat(knots, 1).requires_grad_(True)
        step = torch.optim.Adam([A], .05)
        for _ in range(300):
            way = middle + spread * (A[i] * (1 - f) + A[i + 1] * f) - P[:, :2]
            c = (N * way).sum(1) / (way.norm(dim=1) + 30)
            loss = -(c * vote)[seen].mean() - .15 * c.abs().mean() + .05 * ((A[1:] - A[:-1]) ** 2).mean()
            step.zero_grad(); loss.backward(); step.step()
        if best is None or loss.item() < best[0]:
            best = loss.item(), c.detach().numpy()
    return best[1]


def orient(atlas, scroll, out, umbilicus=None, sample=200):
    rows, jobs = [], []
    for name, scan, grid in patches(atlas, scroll):
        point, normal = frame(grid)
        if len(point) >= 10:
            rows.append((name, point.mean(0), normal.mean(0)))
            jobs.append((scan, point, normal))
    if not rows:
        sys.exit(f'no patch of {scroll} in {atlas}')
    names, centre, normal = [r[0] for r in rows], np.stack([r[1] for r in rows]), np.stack([r[2] for r in rows])
    ct = np.full(len(rows), np.nan)
    if umbilicus:
        with open(umbilicus) as f:
            axis = np.array(sorted([p['z'], p['x'], p['y']] for p in json.load(f)['control_points']), float)
        way = np.stack([np.interp(centre[:, 2], axis[:, 0], axis[:, k]) for k in (1, 2)], 1) - centre[:, :2]
        flat = normal[:, :2] / np.linalg.norm(normal[:, :2], axis=1, keepdims=True)
        towards = (flat * way).sum(1) / np.linalg.norm(way, axis=1)
    else:
        pick = np.random.default_rng(1).permutation(len(rows))[:sample]
        with ThreadPoolExecutor(32) as pool:
            ct[pick] = list(pool.map(lambda k: gap_side(*jobs[k]), pick))
        towards = fit_axis(centre, normal, ct)
    with open(out, 'w', newline='') as f:
        table = csv.writer(f)
        table.writerow(['id', 'mirrored', 'towards', 'ct'])
        for n, c, v in zip(names, towards, ct):
            table.writerow([n, int(c > 0), f'{c:.3f}', '' if np.isnan(v) else f'{v:.1f}'])
    clear = np.abs(ct) > 5
    print(f'{len(rows)} patches, {(towards > 0).sum()} mirrored, {(np.abs(towards) < .3).sum()} unsure; '
          + (f'the CT agrees on {((ct > 0) == (towards > 0))[clear].mean():.0%} of {clear.sum()} clear patches'
             if clear.any() else 'axis file used'))


def export(atlas, table, out, ids):
    import tifffile
    with open(table, newline='') as f:
        turned = {r['id']: r['mirrored'] == '1' for r in csv.DictReader(f)}
    for name, scan, grid in patches(atlas, ids=ids):
        grid = grid[:, ::-1] if turned[name] else grid
        folder = f'{out}/{name}.tifxyz'
        os.makedirs(folder, exist_ok=True)
        for k, c in enumerate('xyz'):
            tifffile.imwrite(f'{folder}/{c}.tif', np.ascontiguousarray(grid[..., k]))
        good = grid[(grid >= 0).all(-1)]
        with open(f'{folder}/meta.json', 'w') as f:
            json.dump({'type': 'seg', 'format': 'tifxyz', 'uuid': name, 'scale': [.5, .5],
                       'bbox': [good.min(0).tolist(), good.max(0).tolist()], 'scan': scan, 'turned': turned[name]}, f, indent=1)
        print(folder, 'turned' if turned[name] else 'as published')


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ask.add_subparsers(dest='what', required=True)
    o = sub.add_parser('orient')
    for a in ('atlas', 'scroll', 'out'):
        o.add_argument(a)
    axis = o.add_mutually_exclusive_group()
    axis.add_argument('--umbilicus')
    axis.add_argument('--sample', type=int, default=200)
    e = sub.add_parser('export')
    for a in ('atlas', 'table', 'out'):
        e.add_argument(a)
    e.add_argument('ids', nargs='+')
    a = vars(ask.parse_args())
    {'orient': orient, 'export': export}[a.pop('what')](**a)


if __name__ == '__main__':
    main()
