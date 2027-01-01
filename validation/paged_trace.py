"""Inspect CUDA layer dumps; write JSON to stdout. Requires NumPy only.

python3 -B validation/paged_trace.py --trace one --compare split --reference fp32 \
    --layer 0 --positions 0 255 256 511

Use the same checkpoint and token IDs for all directories. --layer selects
zero-based KV indices for local attention replay. Hidden and projected delta
are checked for all transformer layers. Error denominators come from the
second named run. A local comparison uses its own GPU Q/K/V as fixed inputs.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from paged_reference import diagnose, error, expand, layer_bytes


def tensor(path, shape, dtype='<f4'):
    if path.stat().st_size != math.prod(shape) * np.dtype(dtype).itemsize:
        raise ValueError(f'{path}: unexpected length for {dtype} {shape}')
    x = np.fromfile(path, dtype=dtype).reshape(shape)
    if x.dtype.kind == 'f' and not np.isfinite(x).all():
        raise ValueError(f'{path}: nonfinite values')
    return x


class Trace:
    def __init__(self, root):
        self.root = Path(root)
        files = [p for p in self.root.glob('*.json') if p.stem.isdecimal()]
        if not files:
            raise ValueError(f'{root}: no numeric chunk manifests')
        self.blocks, self.rows, self.ids = [], 0, []
        for path in sorted(files, key=lambda p: int(p.stem)):
            m = json.loads(path.read_text())
            start, n, splits = (m.pop(k) for k in ('start', 'n', 'splits'))
            if (any(type(i) is not int for i in (start, n, splits)) or start != self.rows
                    or str(start) != path.stem or n < 1 or splits not in (1, 2, 4, 8, 16)):
                raise ValueError(f'{path}: invalid or nonconsecutive chunk')
            ids = m.pop('ids')
            if len(ids) != n or any(type(i) is not int or i < 0 for i in ids):
                raise ValueError(f'{path}: invalid token IDs')
            self.ids.extend(ids)
            if self.blocks and m != self.config:
                raise ValueError(f'{path}: layout changed')
            self.config = m
            self.rows += n
            self.blocks.append((start, self.rows, splits))
        fields = ('hidden', 'layers', 'q_heads', 'kv_heads', 'dim')
        self.shape = tuple(m[k] for k in fields)
        self.full = m['full']
        if (any(type(i) is not int or i <= 0 for i in self.shape)
                or m['q_heads'] % m['kv_heads'] or m['dim'] not in (64, 128, 256)
                or m['kv'] not in ('bf16', 'fp8') or m['page'] not in (32, 64, 128, 256)
                or type(m['budget']) is not int or m['budget'] < 0
                or (m['budget'] < self.rows and m['budget'] % 32)
                or self.full != sorted(set(self.full))
                or any(type(i) is not int or not 0 <= i < m['layers'] for i in self.full)):
            raise ValueError(f'{root}: invalid shape, layout or full-layer mapping')

    def load(self, i, field, *shape):
        return np.concatenate([tensor(self.root / f'{a}.{i}.{field}.f32', (b-a, *shape))
                               for a, b, _ in self.blocks])

    def attention(self, i, positions):
        m = self.config
        kv, p, budget, h, d = (m[k] for k in ('kv', 'page', 'budget', 'kv_heads', 'dim'))
        x = {name: self.load(i, name, heads, d)
             for name, heads in [('q', m['q_heads']), ('k', h), ('v', h), ('output', m['q_heads'])]}
        blocks = []
        for a, b, splits in self.blocks:
            rows = positions[(positions >= a) & (positions < b)]
            # Check page storage even when no query in this chunk was requested.
            selected = rows if len(rows) else np.array([b-1])
            pages = (b+p-1) // p
            path = self.root / f'{a}.{i}.pages.u8'
            data = dict(q=x['q'][selected], k=x['k'][:b], v=x['v'][:b], positions=selected,
                        pages=tensor(path, (pages, layer_bytes(p, h, d, kv)), 'u1'),
                        layer=0, table=np.arange(pages))
            if len(rows):
                data['output'] = x['output'][selected]
            if budget:
                low = tensor(self.root / f'{a}.{i}.low.u16', (2, min(b, budget), h, d), '<u2')
                data['low'] = expand(low)
            try:
                report = diagnose(data, kv, p, budget, splits)
            except ValueError as e:
                raise ValueError(f'{path}: {e}') from e
            blocks.append(dict(start=a, end=b, page_check=True, metrics=report if len(rows) else None))
        return x, blocks


def analyze(trace, compare=None, reference=None, layer=None, positions=None):
    runs = {'trace': Trace(trace)}
    first = runs['trace']
    if compare:
        other = runs['compare'] = Trace(compare)
        if (other.shape, other.full, other.rows) != (first.shape, first.full, first.rows):
            raise ValueError('incompatible run shapes or layer mappings')
        if first.ids != other.ids:
            raise ValueError('token IDs differ across runs')
    if reference and json.loads((Path(reference) / 'ids.json').read_text()) != first.ids:
        raise ValueError('reference token IDs differ')
    n = first.rows
    indices = range(len(first.full)) if layer is None else sorted(set(layer))
    pos = np.arange(n) if positions is None else np.array(sorted(set(positions)), dtype=int)
    if not len(pos) or pos[0] < 0 or pos[-1] >= n or any(not 0 <= i < len(first.full) for i in indices):
        raise ValueError('selection outside trace')
    targets = {first.full[j]: j for j in indices}
    result = dict(rows=n, positions=pos.tolist(), layers=[], first_difference={},
                  runs={k: dict(root=str(t.root), config=t.config, chunks=t.blocks)
                        for k, t in runs.items()}, reference=str(reference) if reference else None)
    for i in range(first.config['layers']):
        row = dict(layer=i, kv_layer=first.full.index(i) if i in first.full else None)
        result['layers'].append(row)

        def compare_field(field, values):
            for left, right in [('trace', 'compare'), ('trace', 'reference'), ('compare', 'reference')]:
                if left not in values or right not in values:
                    continue
                key = f'{left}_vs_{right}'
                a, b = (values[k][pos].reshape(len(pos), 1, -1) for k in (left, right))
                stats = error(a, b, pos, first.config['page'])
                row.setdefault(key, {})[field] = stats
                where = stats['first_diff_position']
                if where is not None:
                    result['first_difference'].setdefault(key, dict(layer=i, field=field, position=where))

        for field in ('hidden', 'delta'):
            h = first.config['hidden']
            values = {key: run.load(i, field, h) for key, run in runs.items()}
            if reference:
                values['reference'] = tensor(Path(reference) / f'{i}.{field}.f32', (n, h))
            compare_field(field, values)
            if field == 'hidden' and i in targets:
                local = {k: t.attention(i, pos) for k, t in runs.items()}
                row['attention'] = {k: blocks for k, (_, blocks) in local.items()}
                for name in ('q', 'k', 'v', 'output'):
                    compare_field(name, {k: x[name] for k, (x, _) in local.items()})
                del local
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--trace', required=True)
    parser.add_argument('--compare')
    parser.add_argument('--reference')
    parser.add_argument('--layer', action='append', type=int)
    parser.add_argument('--positions', nargs='+', type=int)
    args = parser.parse_args()
    print(json.dumps(analyze(**vars(args)), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
