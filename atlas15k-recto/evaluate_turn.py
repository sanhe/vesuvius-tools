"""Measure what the turn gives: ink maps from both sides of a patch against published ink maps.

usage: evaluate_turn.py reference ATLAS_DIR REFERENCE.npz [--scroll NAME ...]
       evaluate_turn.py score ATLAS_DIR ORIENTATION.csv REFERENCE.npz OUT.csv CHECKPOINT ...

reference  finds the patches that lie on a published segment mesh and samples the
           published ink map of that segment (made from a scan at about 2.4 um) on
           their nodes. Downloads the meshes and maps of four scrolls, 200 MB,
           into segments/, and takes about 20 minutes.
score      reads each of these patches from the published side and from the other
           side, with every checkpoint, and writes the pixel ROC AUC of both to
           OUT.csv. Then it prints the means with a 95% bootstrap interval.
           If a patch fails or is missing, score finishes the other patches and
           exits with status 1. Any successful rows go to OUT.csv.partial.

The rules. They were written for this second test, after the scores of a first one
were known. README.md lists what changed.
  A patch lies on a mesh if at least 40% of its nodes are within 4 voxels of it.
  A patch counts if 2% to 98% of the matched nodes have ink, a reference above 0.5.
  Both maps are compared with the reference node by node, in the frame of the grid
  as published, so a picture that is only flipped is not punished for that.

Needs what ink_atlas.py needs, and for `reference` also pillow and imagecodecs.
"""
import argparse, csv, glob, io, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import ink_atlas
from orient_atlas import session

BUCKET = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
READ = 'PHerc0139', 'PHerc0814', 'PHerc0009B', 'PHerc0841'
NEAR, COVER, INK = 4, .4, (.02, .98)
MODELS = []


def listing(prefix):
    found, more, bucket = [], {}, session()
    while True:
        answer = bucket.get(BUCKET, params={'list-type': 2, 'prefix': prefix, 'delimiter': '/', **more}, timeout=60)
        answer.raise_for_status()                                          # an error page would read as an empty folder
        text = answer.text
        found += re.findall(r'<Key>(.*?)</Key>', text)
        found += [p for p in re.findall(r'<Prefix>(.*?)</Prefix>', text) if p != prefix]
        token = re.search(r'<NextContinuationToken>(.*?)<', text)
        if not token:
            return found
        more = {'continuation-token': token[1]}


def fetch(key):
    """A file of the bucket, kept in segments/."""
    path = 'segments/' + key.replace('/', '_')
    if not os.path.exists(path):
        answer = session().get(BUCKET + key, timeout=180)
        answer.raise_for_status()
        with open(path + '.part', 'wb') as f:
            f.write(answer.content)
        os.replace(path + '.part', path)
    with open(path, 'rb') as f:
        return io.BytesIO(f.read())


def segments(scroll, volume):
    """Meshes on the scan of the patches, with the ink map of the finer scan, for one scroll."""
    def one(folder):
        mesh = [k for k in listing(folder + 'mesh/') if f'-on-{volume}-' in k and '-t2' not in k]
        ink = [k for k in listing(folder + 'ink-detection/downsampled/') if 'canon' in k and re.search(r'-2\.(4|39)', k)]
        return (mesh[0], ink[0]) if mesh and ink else None
    folders = [k for k in listing(scroll + '/segments/') if k.endswith('/')]
    with ThreadPoolExecutor(12) as pool:
        return [s for s in pool.map(one, folders) if s]


def reference(scroll, atlas):
    """{patch id: reference ink from 0 to 1 on the nodes of the published grid, NaN where not matched}"""
    import imageio.v3 as iio
    import tifffile
    from scipy.ndimage import map_coordinates
    from scipy.spatial import cKDTree
    flat, volume = {}, None
    for name, scan, grid in ink_atlas.patches(atlas, dict.fromkeys(ids(atlas, scroll)), [scroll], None, lambda n: False):
        volume = scan.split('/volumes/')[1][:14]
        flat[name] = grid[..., ::-1]                                       # z, y, x to x, y, z
    low = {k: g[(g >= 0).all(-1)].min(0) for k, g in flat.items()}
    high = {k: g[(g >= 0).all(-1)].max(0) for k, g in flat.items()}
    best = {}
    for mesh_key, ink_key in segments(scroll, volume):
        mesh = np.stack([tifffile.imread(fetch(mesh_key + c + '.tif')) for c in 'xyz'], -1).astype(np.float32)
        ok = (mesh > 0).all(-1)
        near = [k for k in flat if (low[k] <= mesh[ok].max(0) + NEAR).all() and (high[k] >= mesh[ok].min(0) - NEAR).all()]
        if not near:
            continue
        ink = iio.imread(fetch(ink_key))
        ink = (ink if ink.ndim == 2 else ink[..., 0]).astype(np.float32) / 255
        holes = np.where(ok[..., None], mesh, np.nan)
        step = np.nanmedian(np.linalg.norm(np.diff(holes, axis=1), axis=-1))
        dense = max(1, round(step / 2.5))                                  # about 2.5 voxels a node
        coarse, at_node = cKDTree(mesh[ok]), np.argwhere(ok)
        for name in near:
            valid = (flat[name] >= 0).all(-1)
            point = flat[name][valid]
            away, _ = coarse.query(point[::7], distance_upper_bound=step * 1.5)
            if np.isfinite(away).mean() < COVER:
                continue
            nodes = at_node[coarse.query(point)[1]]
            a, b = np.maximum(nodes.min(0) - 2, 0), nodes.max(0) + 3
            part, whole = mesh[a[0]:b[0], a[1]:b[1]], ok[a[0]:b[0], a[1]:b[1]]
            at = np.meshgrid(*(np.arange(0, n - 1 + 1e-6, 1 / dense) for n in whole.shape), indexing='ij')
            full = map_coordinates(whole.astype(float), at, order=1) > .999
            if not full.any():
                continue
            fine = np.stack([map_coordinates(part[..., k], at, order=1)[full] for k in range(3)], -1)
            away, which = cKDTree(fine).query(point)
            cover = (away < NEAR).mean()
            if cover < COVER or name in best and best[name][0] >= cover:
                continue
            row, col = (np.stack([at[0][full], at[1][full]], -1)[which] + a).T
            value = map_coordinates(ink, [(row + .5) * ink.shape[0] / ok.shape[0] - .5,
                                          (col + .5) * ink.shape[1] / ok.shape[1] - .5], order=1, mode='nearest')
            out = np.full(valid.shape, np.nan, np.float16)
            out[valid] = np.where(away < NEAR, value, np.nan)
            best[name] = cover, out
    keep = {k: r for k, (_, r) in best.items() if INK[0] <= (r[np.isfinite(r)] > .5).mean() <= INK[1]}
    print(scroll, len(flat), 'patches,', len(best), 'on a mesh,', len(keep), 'with ink', flush=True)
    return keep


def ids(atlas, scroll):
    import pyarrow.parquet as pq
    rows = (r for f in glob.glob(atlas + '/*.parquet') for r in pq.read_table(f, columns=['id', 'scroll']).to_pylist())
    return [r['id'] for r in rows if r['scroll'] == scroll]


def auc(truth, score):
    from scipy.stats import rankdata
    n, m = truth.sum(), (~truth).sum()
    if not n or not m:
        raise ValueError('AUC needs both ink and background on the matched nodes')
    return (rankdata(score)[truth].sum() - n * (n + 1) / 2) / (n * m)


def start(*checkpoints):
    for c in checkpoints:
        ink_atlas.start(c)
        MODELS.append((ink_atlas.MODEL, ink_atlas.DEPTH))


def work(job, shift=2):
    """AUC from the published side and from the other side, for each model."""
    name, scan, grid, truth = job
    try:
        reach = max(d for _, d in MODELS) // 2 + shift
        stack, mask = ink_atlas.layers(scan, grid, range(-reach, reach + 1))
        known = np.isfinite(truth) & mask[::2, ::2]
        out = []
        for ink_atlas.MODEL, depth in MODELS:
            read = lambda s: stack[reach - depth // 2 + s:][:depth]
            published = ink_atlas.ink(read(shift))
            other = ink_atlas.ink(read(-shift)[::-1, :, ::-1])[:, ::-1]    # what the turned grid gives, laid back
            out += [auc(truth[known] > .5, m[::2, ::2][known]) for m in (published, other)]
        return name, out, None
    except Exception as error:                                             # one lost patch must not end the run
        return name, None, repr(error)[:200]


def interval(x, rng):
    return np.percentile(rng.choice(x, (10000, len(x))).mean(1), [2.5, 97.5])


def summary(rows, models):
    rng = np.random.default_rng(0)
    for side, what in (('1', 'mirrored'), ('0', 'not mirrored')):
        for model in models:
            for scroll in ('', *sorted({r['scroll'] for r in rows})):
                x = np.array([(float(r[model + '_published']), float(r[model + '_other_side'])) for r in rows
                              if r['mirrored'] == side and scroll in ('', r['scroll'])])
                if len(x):
                    low, high = interval(x[:, 1] - x[:, 0], rng)
                    print(f'{what:12} {model} {scroll or "all":10} {len(x):4}  published {x[:, 0].mean():.3f}  '
                          f'other side {x[:, 1].mean():.3f}  difference {low:+.3f} to {high:+.3f}')


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ask.add_subparsers(dest='what', required=True)
    r = sub.add_parser('reference')
    r.add_argument('atlas'); r.add_argument('out'); r.add_argument('--scroll', nargs='+', default=READ)
    s = sub.add_parser('score')
    for a in ('atlas', 'orientation', 'reference', 'out'):
        s.add_argument(a)
    s.add_argument('checkpoint', nargs='+'); s.add_argument('--workers', type=int, default=1)
    a = ask.parse_args()
    if a.what == 'reference':
        os.makedirs('segments', exist_ok=True)
        found = {}
        for scroll in a.scroll:
            found.update(reference(scroll, a.atlas))
        np.savez_compressed(a.out, **found)
        return
    models = [os.path.splitext(os.path.basename(c))[0] for c in a.checkpoint]
    if len(set(models)) < len(models):
        sys.exit(f'two models have the same file name, and their scores would mix: {", ".join(models)}. Rename one.')
    ink_atlas.check(a.checkpoint)
    with np.load(a.reference) as f:
        truth = dict(f)
    if not truth:
        sys.exit(f'No reference patches in {a.reference}.')
    side = ink_atlas.orientations(a.orientation)
    head = ['id', 'scroll', 'mirrored'] + [f'{m}_{x}' for m in models for x in ('published', 'other_side')]
    rows, begin = [], time.time()
    pending = set(truth)
    grids = ink_atlas.patches(a.atlas, dict.fromkeys(truth), None, truth.keys(), lambda n: n not in side)
    jobs = ((name, scan, grid, truth[name]) for name, scan, grid in grids)
    for k, (name, scores, error) in enumerate(ink_atlas.run(work, jobs, a.workers, start, a.checkpoint), 1):
        if name not in pending:
            sys.exit(f'Duplicate patch in the atlas: {name}')
        pending.remove(name)
        if k % 25 == 0:
            print(f'{k} of {len(truth)}, {time.time() - begin:.0f} s', flush=True)
        if error is not None:
            print(name, error, file=sys.stderr, flush=True)
        else:
            rows.append(dict(zip(head, [name, name.split('-')[0], side[name], *(f'{v:.4f}' for v in scores)])))
    for name in sorted(pending):
        print(name, 'missing from the atlas' if name in side else 'missing or invalid orientation', file=sys.stderr)
    if not rows:
        sys.exit(f'No patches scored out of {len(truth)}. No CSV written.')
    rows.sort(key=lambda r: r['id'])
    partial = a.out + '.partial'
    with open(partial, 'w', newline='') as f:
        w = csv.DictWriter(f, head, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    if len(rows) != len(truth):
        sys.exit(f'Incomplete scores. {len(rows)} of {len(truth)} patches scored. See {partial}.')
    os.replace(partial, a.out)
    print(f'{len(rows)} patches, {time.time() - begin:.0f} s')
    summary(rows, models)


if __name__ == '__main__':
    main()
