"""Offline test on a made-up scroll: python -m unittest discover atlas15k-recto"""
import csv, json, os, sys, tempfile, unittest
from unittest import mock
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_turn, ink_atlas
import orient_atlas as tool

AXIS = np.array([4000., 3500.])                                            # x, y


def patch(angle, z, radius, mirrored, size=60):
    """Grid of a cylinder around AXIS, two voxels a node, as rows (z) by columns (around)."""
    around = angle + (np.arange(size) - size / 2) * 2 / radius
    grid = np.stack([np.broadcast_to(AXIS[0] + radius * np.cos(around), (size, size)),
                     np.broadcast_to(AXIS[1] + radius * np.sin(around), (size, size)),
                     np.broadcast_to(z + 2. * np.arange(size)[:, None], (size, size))], -1)
    away = np.cross(grid[0, 1] - grid[0, 0], grid[1, 0] - grid[0, 0])[:2] @ (grid[0, 0, :2] - AXIS) > 0
    return (grid[:, ::-1] if away == mirrored else grid).astype(np.float32)


class Orient(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        rng = np.random.default_rng(0)
        self.truth, rows = {}, []
        for k in range(240):
            name, mirrored = f'P-{k:03d}', bool(rng.integers(2))
            grid = patch(rng.uniform(0, 2 * np.pi), rng.uniform(1000, 9000), rng.uniform(600, 2500), mirrored)
            if k == 0:
                grid[:5, :5] = -1                                          # a hole
            self.truth[name] = mirrored
            rows.append(dict(id=name, scroll='P', scan='https://example.org/volumes/1.zarr/0',
                             **{c: grid[..., i].tolist() for i, c in enumerate('xyz')}))
        self.grids = {r['id']: r for r in rows}
        pq.write_table(pa.Table.from_pylist(rows), self.path('train-0.parquet'))

    def path(self, name):
        return os.path.join(self.dir.name, name)

    def table(self):
        with open(self.path('out.csv'), newline='') as f:
            return {r['id']: r['mirrored'] == '1' for r in csv.DictReader(f)}

    def test_axis_file(self):
        with open(self.path('axis.json'), 'w') as f:
            json.dump({'control_points': [dict(x=AXIS[0], y=AXIS[1], z=z) for z in (0, 10000)]}, f)
        tool.orient(self.dir.name, 'P', self.path('out.csv'), self.path('axis.json'))
        self.assertEqual(self.table(), self.truth)

    def test_fitted_axis(self):
        """Without an axis file. The scan is replaced by a noisy one that is right on four patches of five."""
        rng = np.random.default_rng(1)

        def gap(scan, point, normal):
            outward = ((point[:, :2] - AXIS) * normal[:, :2]).sum(1).mean() > 0
            return (-12. if outward else 12.) * (1 if rng.random() < .8 else -1)
        with mock.patch.object(tool, 'gap_side', gap):
            tool.orient(self.dir.name, 'P', self.path('out.csv'))
        found = self.table()
        self.assertGreater(np.mean([found[k] == v for k, v in self.truth.items()]), .97)

    def test_export_turns_only_mirrored(self):
        with open(self.path('out.csv'), 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['id', 'mirrored']); w.writerows([k, int(v)] for k, v in self.truth.items())
        pick = [next(k for k, v in self.truth.items() if v is want) for want in (True, False)]
        tool.export(self.dir.name, self.path('out.csv'), self.path('tifxyz'), *pick)
        for name in pick:
            folder = self.path(f'tifxyz/{name}.tifxyz')
            grid = np.stack([tifffile.imread(f'{folder}/{c}.tif') for c in 'xyz'], -1)
            source = np.stack([np.array(self.grids[name][c], np.float32) for c in 'xyz'], -1)
            np.testing.assert_array_equal(grid, source[:, ::-1] if self.truth[name] else source)
            point, normal = tool.frame(grid)
            self.assertTrue((((point[:, :2] - AXIS) * normal[:, :2]).sum(1) > 0).all(), 'must point away from the axis')
            with open(f'{folder}/meta.json') as f:
                self.assertEqual(json.load(f)['turned'], self.truth[name])


class Turn(unittest.TestCase):
    def test_other_side_is_the_turned_grid(self):
        """Layers read backwards and flipped are the layers of the turned grid. evaluate_turn.py relies on it."""
        def chunk(self, url, timeout):
            key = np.array(url.split('/')[-3:], int)
            data = np.random.default_rng(key).integers(0, 256, 3 * (ink_atlas.CHUNK,), np.uint8)
            return mock.Mock(status_code=200, content=data.tobytes())
        row, col = np.meshgrid(np.arange(40.), np.arange(50.), indexing='ij')
        grid = np.stack([300 + 2 * row, 250 + 1.8 * col, 260 + .6 * col + .3 * row], -1).astype(np.float32)
        grid[5, 7] = -1                                                    # a hole
        with mock.patch('requests.Session.get', chunk):
            one, mask = ink_atlas.layers('https://example.org', grid, range(-4, 5))
            two, turned = ink_atlas.layers('https://example.org', grid[:, ::-1], range(-4, 5))
        self.assertTrue(mask.any())
        np.testing.assert_array_equal(mask[:, ::-1], turned)
        np.testing.assert_allclose(one[::-1, :, ::-1].astype(int), two.astype(int), atol=1)

    def test_failed_listing_is_not_an_empty_folder(self):
        import requests
        refused = requests.Response()
        refused.status_code, refused._content = 503, b'<Error><Code>SlowDown</Code></Error>'
        with mock.patch('requests.get', return_value=refused), self.assertRaises(requests.HTTPError):
            evaluate_turn.listing('PHerc0841/segments/')

    def test_auc(self):
        truth = np.array([0, 0, 1, 1], bool)
        self.assertEqual(evaluate_turn.auc(truth, np.array([1, 2, 3, 4])), 1)
        self.assertEqual(evaluate_turn.auc(truth, np.array([5, 5, 5, 5])), .5)
        self.assertEqual(evaluate_turn.auc(truth, np.array([1, 3, 2, 4])), .75)


if __name__ == '__main__':
    unittest.main()
