"""Synthetic file-based smoke tests. No GPU or model required."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from paged_reference import bf16_bits, dense, fixture, pack, read
from paged_trace import analyze


class LayerTrace(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        a, b, ref = self.dirs = [Path(root.name) / name for name in ('a', 'b', 'ref')]
        for path in self.dirs:
            path.mkdir()
        tokens, dim, h, page = 65, 64, 2, 32
        (ref / 'ids.json').write_text(json.dumps(list(range(tokens))))
        t = fixture(tokens, dim, gqa=1)
        q, k, v = t['q'], t['k'], t['v']
        t['output'] = dense(q, k, v, t['positions']).astype('<f4')
        hidden = np.arange(1, tokens * 3 + 1, dtype='<f4').reshape(tokens, 3)
        for i in range(2):
            for field in ('hidden', 'delta'):
                hidden.tofile(ref / f'{i}.{field}.f32')
        for path, ends, kv, budget in [(a, [65], 'bf16', 0), (b, [31, 32, 65], 'fp8', 64)]:
            start = 0
            for end in ends:
                m = dict(start=start, n=end-start, hidden=3, layers=2, q_heads=h, kv_heads=h,
                         dim=dim, page=page, budget=budget, kv=kv, splits=4, full=[1],
                         ids=list(range(start, end)))
                (path / f'{start}.json').write_text(json.dumps(m))
                for i in range(2):
                    for field in ('hidden', 'delta'):
                        x = hidden.copy()
                        if path == b and i == 1 and field == 'delta':
                            x[33, 1] += 1
                        x[start:end].tofile(path / f'{start}.{i}.{field}.f32')
                for name in ('q', 'k', 'v', 'output'):
                    t[name][start:end].tofile(path / f'{start}.1.{name}.f32')
                image, table = pack(k[:end], v[:end], kv, page, layer=0)
                image[table].tofile(path / f'{start}.1.pages.u8')
                if budget:
                    decoded = read(image, table, 0, k[:end].shape, kv, page)
                    high = (bf16_bits(decoded).astype(np.uint32) << 16).view(np.float32)
                    low = bf16_bits(np.stack([k[:end], v[:end]]) - high)
                    low[:, :budget].tofile(path / f'{start}.1.low.u16')
                start = end

    def test_identify_first_divergence(self):
        report = analyze(*self.dirs, layer=[0], positions=[0, 33, 64])
        self.assertEqual(report['first_difference']['trace_vs_compare'],
                         dict(layer=1, field='delta', position=33))
        self.assertNotIn('trace_vs_reference', report['first_difference'])
        row = report['layers'][1]
        self.assertEqual(row['compare_vs_reference']['delta']['position'], 33)
        self.assertIsNone(row['attention']['compare'][1]['metrics'])
        self.assertEqual(row['attention']['compare'][2]['metrics']['rows'], 2)
        self.assertLess(row['attention']['trace'][0]['metrics']['output_vs_original']['worst_relative_l2'],
                        1e-7)

    def test_changed_ids(self):
        a, b, ref = self.dirs
        (ref / 'ids.json').write_text('[1]')
        with self.assertRaisesRegex(ValueError, 'token IDs'):
            analyze(a, reference=ref)
        manifest = b / '32.json'
        header = json.loads(manifest.read_text())
        header['ids'][0] += 1
        manifest.write_text(json.dumps(header))
        with self.assertRaisesRegex(ValueError, 'token IDs'):
            analyze(a, compare=b)

    def test_bad_dump(self):
        a, b, _ = self.dirs
        with self.assertRaisesRegex(ValueError, 'selection'):
            analyze(a, layer=[1])
        with self.assertRaisesRegex(ValueError, 'selection'):
            analyze(a, positions=[65])
        (b / '32.1.low.u16').write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'length'):
            analyze(b)
        (b / '31.json').unlink()
        with self.assertRaisesRegex(ValueError, 'nonconsecutive'):
            analyze(b)


if __name__ == '__main__':
    unittest.main()
