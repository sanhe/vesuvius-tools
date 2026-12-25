"""Offline test on a made-up scroll: python -m unittest discover atlas15k-recto"""
import contextlib, csv, http.server, io, json, os, subprocess, sys, tempfile, threading, unittest
from unittest import mock
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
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
            with mock.patch.object(tool, 'fit_axis', lambda centre, normal, ct: measured.append(np.isfinite(ct).sum()) or normal[:, 0]):
                measured = []
                for words in (['--sample', '7'], []):
                    with mock.patch('sys.argv', ['x', 'orient', self.dir.name, 'P', self.path('few.csv'), *words]):
                        tool.main()
        self.assertEqual(measured, [7, 200])
        found = self.table()
        self.assertGreater(np.mean([found[k] == v for k, v in self.truth.items()]), .97)

    def test_export_turns_only_mirrored(self):
        with open(self.path('out.csv'), 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['id', 'mirrored']); w.writerows([k, int(v)] for k, v in self.truth.items())
        pick = [next(k for k, v in self.truth.items() if v is want) for want in (True, False)]
        tool.export(self.dir.name, self.path('out.csv'), self.path('tifxyz'), pick)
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

    def test_layers_run_from_the_papyrus_to_the_axis(self):
        """On a grid that is not mirrored. VC3D renders the same order only with --flip-normals."""
        def chunk(self, url, timeout):
            _, y, x = (np.arange(128.) + 128 * int(k) for k in url.split('/')[-3:])
            away = np.hypot(x - AXIS[0], y[:, None] - AXIS[1])
            return mock.Mock(status_code=200, content=np.broadcast_to(np.clip(away - 800, 0, 255), 3 * (128,)).astype(np.uint8).tobytes())
        with mock.patch('requests.Session.get', chunk):
            stack, mask = ink_atlas.layers('https://example.org', patch(1, 1000, 900, False)[..., ::-1], range(-4, 5))
        np.testing.assert_allclose(np.diff(stack[:, mask].mean(1)), -1, atol=.2)              # layers are whole grey levels

    def test_failed_listing_is_not_an_empty_folder(self):
        import requests
        refused = requests.Response()
        refused.status_code, refused._content = 503, b'<Error><Code>SlowDown</Code></Error>'
        with mock.patch('requests.Session.get', return_value=refused), self.assertRaises(requests.HTTPError):
            evaluate_turn.listing('PHerc0841/segments/')

    def test_two_models_of_one_name_are_refused(self):
        with mock.patch('sys.argv', ['x', 'score', 'atlas', 'side.csv', 'ref.npz', 'out.csv', 'a/best.pth', 'b/best.pth']), \
                self.assertRaisesRegex(SystemExit, 'same file name'):
            evaluate_turn.main()

    def test_auc(self):
        truth = np.array([0, 0, 1, 1], bool)
        self.assertEqual(evaluate_turn.auc(truth, np.array([1, 2, 3, 4])), 1)
        self.assertEqual(evaluate_turn.auc(truth, np.array([5, 5, 5, 5])), .5)
        self.assertEqual(evaluate_turn.auc(truth, np.array([1, 3, 2, 4])), .75)


class Bucket(unittest.TestCase):
    """The scan server, played by a server on this machine."""
    def serve(self, *codes):
        """Answers with these codes, the last one for ever, and with a block of the value 7 on 200."""
        codes, self.asked = list(codes), []

        class Answer(http.server.BaseHTTPRequestHandler):
            def do_GET(answer):
                self.asked.append(answer.path)
                code = codes.pop(0) if len(codes) > 1 else codes[0]
                body = bytes([7]) * 128 ** 3 if code == 200 else b''
                answer.send_response(code)
                answer.send_header('Content-Length', str(len(body)))
                answer.end_headers()
                answer.wfile.write(body)

            def log_message(answer, *_):
                pass
        server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Answer)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        tool.LOCAL.__dict__.clear()
        return f'http://127.0.0.1:{server.server_port}/scan.zarr/0'

    def test_a_busy_server_is_asked_again(self):
        self.assertEqual(tool.session().get(self.serve(503, 200)).status_code, 200)
        self.assertEqual(len(self.asked), 2)

    def test_a_missing_scan_is_an_error(self):
        """An empty map of a scan that is not there would pass for blank papyrus."""
        grid = patch(0, 1000, 900, False)
        point, normal = tool.frame(grid)
        with self.assertRaises(FileNotFoundError):
            tool.gap_side(self.serve(404), point, normal)
        with self.assertRaises(FileNotFoundError):
            ink_atlas.layers(self.serve(404), grid[..., ::-1], range(3))

    def test_one_absent_block_is_not(self):
        stack, mask = ink_atlas.layers(self.serve(404, 200), patch(0, 1000, 900, False)[..., ::-1], range(3))
        self.assertGreater(len(self.asked), 1)
        self.assertEqual(stack.max(), 7)


class Ink(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.atlas('P-0')
        for name in ('one.pth', 'two.pth'):
            with open(self.path(name), 'w') as f:
                f.write(name)
        os.makedirs(self.path('villa/vesuvius/src/vesuvius/ink_detection'))

    def path(self, name):
        return os.path.join(self.dir.name, name)

    def atlas(self, *names):
        grid = patch(0, 1000, 900, False)
        coordinates = {c: grid[..., i].tolist() for i, c in enumerate('xyz')}
        rows = [dict(id=name, scroll='P', scan='https://example.org/volumes/1.zarr/0', **coordinates)
                for name in names]
        pq.write_table(pa.Table.from_pylist(rows), self.path('a.parquet'))
        with open(self.path('side.csv'), 'w') as f:
            f.write('id,mirrored\n')
            f.writelines(f'{name},0\n' for name in names)

    def read(self, *words, model='one.pth'):
        """Runs main in this process, with a made-up model and scan. Returns how many maps it computed."""
        computed = []
        with mock.patch('sys.argv', ['x', self.dir.name, self.path('side.csv'), self.path(model), self.path('maps'), *words]), \
                mock.patch.dict(os.environ, VILLA=self.path('villa')), \
                mock.patch.object(ink_atlas, 'run', lambda work, jobs, *_: map(work, jobs)), \
                mock.patch.object(ink_atlas, 'DEPTH', 17), \
                mock.patch.object(ink_atlas, 'layers', lambda scan, grid, d: (np.zeros((len(d), 9, 9), np.uint8), np.ones((9, 9), bool))), \
                mock.patch.object(ink_atlas, 'ink', lambda x: computed.append(1) or x[0]), \
                contextlib.redirect_stdout(io.StringIO()):
            ink_atlas.main()
        return len(computed)

    def test_control_after_a_run_without_it(self):
        self.assertEqual(self.read(), 1)
        self.assertEqual(self.read(), 0)
        self.assertEqual(self.read('--control'), 1)
        self.assertTrue(os.path.exists(self.path('maps/P-0.reversed.tif')))
        self.assertEqual(self.read('--control'), 0)

    def test_failed_map_does_not_stop_later_patches(self):
        self.atlas('P-0', 'P-1')
        save = ink_atlas.save

        def fail_first(path, image):
            if path.endswith('P-0.tif'):
                raise OSError('disk full')
            save(path, image)

        with mock.patch.object(ink_atlas, 'save', fail_first), contextlib.redirect_stderr(io.StringIO()) as errors, \
                self.assertRaisesRegex(SystemExit, 'Incomplete'):
            self.read()
        self.assertIn('P-0', errors.getvalue())
        self.assertIn('disk full', errors.getvalue())
        self.assertTrue(os.path.exists(self.path('maps/P-1.tif')))
        self.assertEqual(self.read(), 1)                # only the failed patch needs another try
        self.assertEqual(self.read(), 0)

    def test_no_map_written_is_a_failure_unless_already_done(self):
        with mock.patch.object(ink_atlas, 'save', side_effect=OSError('disk full')), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaisesRegex(SystemExit, 'Incomplete'):
            self.read()
        with self.assertRaisesRegex(SystemExit, 'No matching patches'):
            self.read('--id', 'absent')

    def score(self, references):
        np.savez(self.path('ref.npz'), **references)
        args = ['x', 'score', self.dir.name, self.path('side.csv'), self.path('ref.npz'),
                self.path('scores.csv'), self.path('one.pth')]
        layers = (np.zeros((21, 3, 3), np.uint8), np.ones((3, 3), bool))
        with mock.patch('sys.argv', args), mock.patch.dict(os.environ, VILLA=self.path('villa')), \
                mock.patch.object(ink_atlas, 'run', lambda work, jobs, *_: map(work, jobs)), \
                mock.patch.object(evaluate_turn, 'MODELS', [(None, 17)]), \
                mock.patch.object(ink_atlas, 'layers', return_value=layers), \
                mock.patch.object(ink_atlas, 'ink', lambda x: x[0]), contextlib.redirect_stdout(io.StringIO()):
            evaluate_turn.main()

    def test_incomplete_scores_preserve_the_last_complete_csv(self):
        self.atlas('P-0', 'P-1')
        valid = np.eye(2)
        output = self.path('scores.csv')
        with open(output, 'w') as f:
            f.write('previous run\n')
        with contextlib.redirect_stderr(io.StringIO()) as errors, self.assertRaisesRegex(SystemExit, '1 of 2'):
            self.score({'P-0': np.zeros_like(valid), 'P-1': valid})
        self.assertIn('P-0', errors.getvalue())
        self.assertIn('AUC', errors.getvalue())
        with open(output) as f:
            self.assertEqual(f.read(), 'previous run\n')
        with open(output + '.partial') as f:
            self.assertEqual([r['id'] for r in csv.DictReader(f)], ['P-1'])
        self.score({'P-0': valid, 'P-1': valid})
        with open(output) as f:
            self.assertEqual([r['id'] for r in csv.DictReader(f)], ['P-0', 'P-1'])
        self.assertFalse(os.path.exists(output + '.partial'))

    def test_only_patches_with_a_known_side_are_processed(self):
        self.atlas('P-0', 'P-1', 'P-2')
        with open(self.path('side.csv'), 'w') as f:
            f.write('id,mirrored\nP-1,unknown\nP-2,0\n')
        with contextlib.redirect_stderr(io.StringIO()) as errors, self.assertRaisesRegex(SystemExit, 'Incomplete'):
            self.read()
        self.assertIn('P-0', errors.getvalue())
        self.assertIn('P-1', errors.getvalue())
        self.assertEqual(sorted(os.listdir(self.path('maps'))), ['P-2.tif', 'settings.json'])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaisesRegex(SystemExit, '1 of 3'):
            self.score({name: np.eye(2) for name in ('P-0', 'P-1', 'P-2')})
        with open(self.path('scores.csv.partial')) as f:
            self.assertEqual([r['id'] for r in csv.DictReader(f)], ['P-2'])

    def test_no_scores_never_writes_a_header_only_csv(self):
        for refs in ({}, {'P-0': np.zeros((2, 2))}, {'absent': np.eye(2)}):
            with self.subTest(ids=list(refs)), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as failure:
                self.score(refs)
            self.assertNotIn(failure.exception.code, (None, 0))
            self.assertFalse(os.path.exists(self.path('scores.csv')))
            self.assertFalse(os.path.exists(self.path('scores.csv.partial')))

    def test_a_folder_keeps_one_setting(self):
        self.read()
        for words, model in ((['--shift', '0'], 'one.pth'), ([], 'two.pth')):
            with self.assertRaisesRegex(SystemExit, 'another folder'):
                self.read(*words, model=model)

    def test_a_worker_that_cannot_start_ends_the_run(self):
        """Both files exist, but one is no model. multiprocessing.Pool started new workers for ever."""
        done = subprocess.run([sys.executable, os.path.join(HERE, 'ink_atlas.py'), self.dir.name, self.path('side.csv'),
                               self.path('one.pth'), self.path('maps')], env={**os.environ, 'VILLA': self.path('villa')},
                              capture_output=True, text=True, timeout=120)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn('could not start', done.stderr)

    def test_a_wrong_path_is_named(self):
        with self.assertRaisesRegex(SystemExit, 'no model at'):
            self.read(model='three.pth')
        with mock.patch.dict(os.environ, VILLA=self.path('nowhere')), self.assertRaisesRegex(SystemExit, 'set VILLA'):
            ink_atlas.check([self.path('one.pth')])


if __name__ == '__main__':
    unittest.main()
