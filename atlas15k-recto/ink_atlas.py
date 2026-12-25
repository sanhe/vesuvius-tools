"""Read the ATLAS-15k surface patches for ink, all from the written side.

usage: ink_atlas.py ATLAS_DIR ORIENTATION.csv CHECKPOINT OUT_DIR
                    [--scroll NAME ...] [--id ID ...] [--shift 2] [--control] [--workers 1]

For every patch: turn the grid if ORIENTATION.csv calls it mirrored, stream the CT
around it from the open bucket, sample 17 layers along the normal and run a flat
ink model of the villa repository on them. The result is OUT_DIR/<id>.tif, 8 bit,
255 = ink, one pixel per voxel, on the grid that orient_atlas.py exports as tifxyz
(two pixels per node). 0 is also written where the patch has a hole.

--shift    moves the 17 layers by so many voxels, to the gap when positive.
--control  also reads the layers backwards and writes <id>.reversed.tif. Ink should
           vanish there. A shape that stays is texture.
--workers  processes, one core each. On an Apple M4 one took up to 9.6 GB of memory,
           so start with one and watch it.
Finished files are skipped, so a run can be stopped and resumed. OUT_DIR/settings.json
names the model, the shift and the table of sides, and a run with others stops there.
If any patch fails, the other patches are still processed. The command then exits
with status 1. Run it again with the same arguments to retry the missing maps.

A patch is about 4 x 3 mm. Models can draw clean strokes even on patches with
very little ink in the reference map. Use a map to choose where to grow a larger
surface. It does not prove a letter.

ATLAS_DIR holds the parquet files of huggingface.co/datasets/Qualzz20/ATLAS-15k.
CHECKPOINT was tested with Reader V4 and V3 (depth 17). Set VILLA to a clone of
github.com/ScrollPrize/villa, whose model code builds the network.
Needs numpy, scipy, pandas, pyarrow, requests, tifffile and torch, and for the
villa code einops, timm and pyyaml.
"""
import argparse, csv, glob, hashlib, json, os, sys, time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
import numpy as np
from orient_atlas import session

CHUNK = 128
CORNERS = [np.array(c) for c in np.ndindex(2, 2, 2)]
MODEL = DEPTH = FAST = None


def orientations(path):
    """Keep only known sides. Each command reports any selected patches without one."""
    with open(path, newline='') as f:
        return {r['id']: r['mirrored'] for r in csv.DictReader(f) if r['mirrored'] in ('0', '1')}


def patches(atlas, turned, scrolls, ids, skip):
    """Jobs from the parquet files, a few at a time, to keep memory low."""
    import pyarrow.parquet as pq
    for f in sorted(glob.glob(atlas + '/*.parquet')):
        source = pq.ParquetFile(f)
        head = source.read(columns=['id', 'scroll']).to_pylist()
        want = {r['id'] for r in head if (not ids or r['id'] in ids)
                and (not scrolls or r['scroll'] in scrolls) and not skip(r['id'])}
        if not want:
            continue
        for part in source.iter_batches(16, columns=['id', 'scan', 'x', 'y', 'z']):
            for r in part.to_pylist():
                if r['id'] in want:
                    grid = np.stack([np.array(r[c], np.float32) for c in 'zyx'], -1)
                    yield r['id'], r['scan'], grid[:, ::-1] if turned[r['id']] else grid


def layers(scan, grid, depths):
    """CT along the normal cross(columns, rows), one pixel per voxel, and the valid mask."""
    from scipy.ndimage import map_coordinates
    valid = (grid >= 0).all(-1)
    holes = np.where(valid[..., None], grid, np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        normal = np.cross(np.gradient(holes, axis=1), np.gradient(holes, axis=0))
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    good = valid & np.isfinite(normal).all(-1)          # a lone hole can still get a normal
    normal[~good], grid = 0, np.where(valid[..., None], grid, 0)
    h, w = valid.shape
    at = np.meshgrid(np.arange(2 * h - 1) / 2, np.arange(2 * w - 1) / 2, indexing='ij')
    fine = lambda a: np.stack([map_coordinates(a[..., k], at, order=1) for k in range(3)], -1)
    point, normal = fine(grid), fine(normal)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-9
    mask = map_coordinates(good.astype(np.float32), at, order=1) > .999
    out = np.zeros((len(depths), *mask.shape), np.uint8)
    if not mask.any():
        return out, mask
    line = [(point + d * normal)[mask] for d in depths]
    low = np.maximum(np.min([p.min(0) for p in line], 0).astype(int) - 1, 0)
    high = np.max([p.max(0) for p in line], 0).astype(int) + 3
    base = low // 16
    seen = np.zeros(high // 16 - base + 2, bool)
    for p in line[::4] + line[-1:]:
        seen[tuple((p // 16).astype(int).T - base[:, None])] = True
    cells = (np.argwhere(seen) + base) * 16
    need = sorted({tuple(k) for c in CORNERS for k in (np.maximum(cells - 6 + c * 28, 0) // CHUNK)})
    box, bucket = np.zeros(high - low, np.uint8), session()

    def fetch(key):
        """False for a block that is absent from a sparse volume. A refusal must fail."""
        answer = bucket.get(scan.rstrip('/') + '/' + '/'.join(map(str, key)), timeout=60)
        if answer.status_code == 404:
            return False
        answer.raise_for_status()
        start = np.array(key) * CHUNK
        a, b = np.maximum(low, start), np.minimum(high, start + CHUNK)
        if (a < b).all():
            tile = np.frombuffer(answer.content, np.uint8).reshape(3 * (CHUNK,))
            box[tuple(map(slice, a - low, b - low))] = tile[tuple(map(slice, a - start, b - start))]
        return True

    with ThreadPoolExecutor(12) as pool:
        if not any(list(pool.map(fetch, need))):        # papyrus was traced here, so the scan has moved
            raise FileNotFoundError(f'no block of the scan around this patch: {scan}')
    for layer, p in zip(out, line):
        layer[mask] = np.clip(map_coordinates(box, (p - low).T, order=1, output=np.float32) + .5, 0, 255)
    return out, mask


def model_code():
    return os.path.join(os.environ.get('VILLA', 'villa'), 'vesuvius/src')


def check(checkpoints):
    """Stop before any work if a model or its code is not there."""
    for path in checkpoints:
        if not os.path.isfile(path):
            sys.exit(f'no model at {path}')
    if not os.path.isdir(model_code() + '/vesuvius/ink_detection'):
        sys.exit(f'no model code in {model_code()}: set VILLA to a clone of github.com/ScrollPrize/villa')


def load(checkpoint):
    import torch
    sys.path.insert(0, model_code())
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.models.model import make_model
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = {k: v for k, v in saved['config'].items() if v is not None}
    if 'terms' in (config.get('loss') or {}):           # serves training only
        config['loss'] = {'terms': [{k: v for k, v in t.items() if k != 'target_channels'}
                                    for t in config['loss']['terms'] if t['name'] != 'BrierNNPULoss']}
    config = InkConfig.from_mapping(config)
    model = make_model(config)
    model.load_state_dict(saved['model'])
    return model.eval(), config.model.crop_size[0]


def ink(x):
    """Ink map of a stack of layers, padded to a multiple of 64 and standardised as in the villa code."""
    import torch
    h, w = x.shape[1:]
    top, left = (-h % 64) // 2, (-w % 64) // 2
    x = x.astype(np.float32)
    x = np.clip(x, *np.percentile(x, [1, 99]))
    middle = np.median(x)
    x = (x - middle) / max(1.4826 * np.median(np.abs(x - middle)), 1e-6)
    x = np.pad(x, ((0, 0), (top, -h % 64 - top), (left, -w % 64 - left)), mode='reflect')
    with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=FAST):
        y = MODEL(torch.from_numpy(x.copy()).float()[None, None])['ink'].float().sigmoid()[0, 0].numpy()
    return (y[top:top + h, left:left + w] * 255).astype(np.uint8)


def start(checkpoint):
    global MODEL, DEPTH, FAST
    import torch
    torch.set_num_threads(1)
    MODEL, DEPTH = load(checkpoint)
    FAST = 'amx_bf16' in (open('/proc/cpuinfo').read() if os.path.exists('/proc/cpuinfo') else '')


def run(work, jobs, workers, start, checkpoints):
    """Results as they come. If a worker cannot start or is killed the run ends; multiprocessing.Pool would wait for ever."""
    try:
        with ProcessPoolExecutor(workers, get_context('spawn'), start, checkpoints) as pool:
            waiting = set()
            for job in jobs:                            # a few grids in memory at a time
                waiting.add(pool.submit(work, job))
                if len(waiting) >= 2 * workers:
                    ready, waiting = wait(waiting, return_when=FIRST_COMPLETED)
                    yield from (r.result() for r in ready)
            while waiting:
                ready, waiting = wait(waiting, return_when=FIRST_COMPLETED)
                yield from (r.result() for r in ready)
    except BrokenProcessPool:
        sys.exit('A worker could not start or was killed. An error of the start is printed above. '
                 'If there is none, the memory ran out: use fewer --workers.')


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def settle(out, settings):
    """One folder holds the maps of one model, shift and table of sides."""
    path = f'{out}/settings.json'
    old = None
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
    if old != settings and glob.glob(glob.escape(out) + '/*.tif'):
        sys.exit(f'{out} holds maps made with {old or "unknown settings"}, not with {settings}. Name another folder.')
    with open(path + '.part', 'w') as f:
        json.dump(settings, f, indent=1)
    os.replace(path + '.part', path)


def save(path, image):
    """An interrupted write must not look like a finished file."""
    import tifffile
    tifffile.imwrite(path + '.part', image, compression='zlib')
    os.replace(path + '.part', path)


def work(job):
    name, scan, grid, out, shift, control = job
    try:
        half = DEPTH // 2
        reach = half + abs(shift)
        stack, mask = layers(scan, grid, range(-reach, reach + 1))
        if not mask.any():
            return name, 'no papyrus in the grid'
        read = lambda s: stack[reach - half + s:reach - half + s + DEPTH]
        if control and not os.path.exists(f'{out}/{name}.reversed.tif'):
            save(f'{out}/{name}.reversed.tif', ink(read(-shift)[::-1]) * mask)
        if not os.path.exists(f'{out}/{name}.tif'):
            save(f'{out}/{name}.tif', ink(read(shift)) * mask)
        return name, None
    except Exception as error:                          # one lost patch must not end the run
        return name, repr(error)[:200]


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ('atlas', 'orientation', 'checkpoint', 'out'):
        ask.add_argument(a)
    ask.add_argument('--scroll', nargs='+')
    ask.add_argument('--id', nargs='+')
    ask.add_argument('--shift', type=int, default=2)
    ask.add_argument('--control', action='store_true')
    ask.add_argument('--workers', type=int, default=1)
    a = ask.parse_args()
    check([a.checkpoint])
    turned = {name: side == '1' for name, side in orientations(a.orientation).items()}
    os.makedirs(a.out, exist_ok=True)
    settle(a.out, {'model': os.path.basename(a.checkpoint), 'model_sha256': digest(a.checkpoint), 'shift': a.shift,
                   'orientation_sha256': digest(a.orientation)})
    matched = set()

    def skip(name):
        matched.add(name)
        if name not in turned:
            return True
        return os.path.exists(f'{a.out}/{name}.tif') and (
            not a.control or os.path.exists(f'{a.out}/{name}.reversed.tif'))

    jobs = ((*j, a.out, a.shift, a.control) for j in patches(a.atlas, turned, a.scroll, a.id, skip))
    begin, done, failed = time.time(), 0, 0
    for name, error in run(work, jobs, a.workers, start, (a.checkpoint,)):
        if error is None:
            done += 1
        else:
            failed += 1
            print(name, error, file=sys.stderr, flush=True)
    if not matched:
        sys.exit(f'No matching patches in {a.atlas}. Check the atlas directory and filters.')
    for name in sorted(matched - turned.keys()):
        print(name, 'missing or invalid orientation', file=sys.stderr)
        failed += 1
    for name in sorted(set(a.id or []) - matched):
        print(name, 'not found in the selected patches', file=sys.stderr)
        failed += 1
    print(f'{done} patches read, {failed} failed, {time.time() - begin:.0f} s')
    if failed:
        sys.exit(f'Incomplete run ({failed} failed). Rerun to retry missing maps.')


if __name__ == '__main__':
    main()
