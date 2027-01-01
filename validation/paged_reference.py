"""Independent CPU oracle for one standard attention layer (NumPy, no weights).

python3 -B validation/paged_reference.py --kv fp8 --page 256
python3 -B validation/paged_reference.py --input layer.npz --kv bf16 --page 128

NPZ: q [R,Hq,D], k,v [N,Hkv,D] after bias, normalization and RoPE, before
KV conversion. positions [R] are absolute zero-based positions, inclusive.
Optional output [R,Hq,D] is the measured result before the output gate.
Optional uint8 pages [physical pages,bytes], table [logical pages] and scalar
layer describe a real KV dump (zero-based KV layer, not transformer layer).
Optional low [2,min(N,budget),Hkv,D] is the FP32 expansion of its BF16 residual.
--budget counts protected prefix tokens. All ablations use the same q,k,v.
--splits applies to online/candidate arithmetic. FA2 is modeled without splits.
Distances refer to attention rows (all heads flattened), not final logits.
first_diff_position is the first input row with any FP32 inequality, not an
acceptance threshold. Cross-page rows have positions >= page size.
"""

import argparse
import json
import math

import numpy as np


def bf16_bits(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype('<u2')


def expand(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def bf16(x):
    return expand(bf16_bits(x))


# Positive E4M3FN numbers, including subnormals; 0x7f is NaN.
E4 = np.array([i / 512 if i < 8 else (1 + (i % 8) / 8) * 2 ** (i // 8 - 7)
               for i in range(127)], dtype=np.float32)
MID = (E4[:-1] + E4[1:]) / 2
DECODE = np.r_[E4, np.float32(np.nan), -E4, np.float32(np.nan)]


def e4m3(x):
    a = np.abs(x)
    lo = np.searchsorted(MID, a, side='left')
    # At a midpoint between codes i and i+1, select the even code.
    code = lo + ((lo & 1) & (a == MID[np.minimum(lo, len(MID) - 1)]))
    return (code | (np.signbit(x).astype(np.int32) << 7)).astype(np.uint8)


def encode(x, kv):
    if kv == 'bf16':
        return bf16_bits(x), None
    if kv != 'fp8':
        raise ValueError('unsupported KV type')
    scale = np.maximum(np.max(np.abs(x), axis=-1) * np.float32(1 / 448), np.float32(1e-6))
    return e4m3(x / scale[..., None]), scale.astype('<f4')


def layer_bytes(page, h, d, kv):
    return 2 * page * h * (2 * d if kv == 'bf16' else d + 4)


def pack(k, v, kv, page, layer=1, cuts=()):
    """Scatter each input chunk independently, leaving guard pages and poisoned tails."""
    n, h, d = k.shape
    count = (n + page - 1) // page
    size = layer_bytes(page, h, d, kv)
    table = np.arange(2 * count - 1, 0, -2)
    pages = np.full((2 * count, (layer + 1) * size), 255, dtype=np.uint8)
    begin = 0
    for end in (*cuts, n):
        if not begin < end <= n:
            raise ValueError('invalid chunk boundary')
        data, scale = encode(np.stack([k[begin:end], v[begin:end]]), kv)
        for i in range(begin, end):
            physical, slot = table[i // page], i % page
            buf = pages[physical, layer * size:]
            items = 2 * page * h * d * data.itemsize
            buf[:items].view(data.dtype).reshape(2, page, h, d)[:, slot] = data[:, i-begin]
            if scale is not None:
                buf[items:].view('<f4').reshape(2, page, h)[:, slot] = scale[:, i-begin]
        begin = end
    return pages, table


def read(pages, table, layer, shape, kv, page):
    """Gather through physical page indices using a flat, byte-addressed layer stride."""
    n, h, d = shape
    size = layer_bytes(page, h, d, kv)
    required = (n + page - 1) // page
    if (pages.ndim != 2 or pages.dtype != np.uint8 or not 0 <= layer < pages.shape[1] // size
            or pages.shape[1] % size or table.ndim != 1 or table.dtype.kind not in 'iu'
            or len(table) < required or np.any(table[:required] >= len(pages))
            or np.any(table[:required] < 0)):
        raise ValueError('invalid physical page layout or table')
    buf = pages[table[:required], layer * size:(layer + 1) * size]
    slots = 2 * page * h
    if kv == 'bf16':
        x = expand(buf.view('<u2'))
    else:
        values = DECODE[buf[:, :slots*d]].reshape(required, slots, d)
        scale = np.ascontiguousarray(buf[:, slots*d:]).view('<f4')
        x = values * scale[..., None]
    x = x.reshape(required, 2, page, h, d).transpose(1, 0, 2, 3, 4).reshape(2, -1, h, d)
    x = x[:, :n]
    if kv == 'fp8':
        visible = scale.reshape(required, 2, page, h).transpose(1, 0, 2, 3).reshape(2, -1, h)[:, :n]
        if not np.isfinite(visible).all() or np.any(visible < np.float32(1e-6)):
            raise ValueError('invalid FP8 scale in visible page slots')
    if not np.isfinite(x).all():
        raise ValueError('nonfinite KV in visible page slots')
    return x


def dense(q, k, v, positions):
    """FP64 causal GQA. No page tables, tiles, shard reductions or input rounding."""
    q, k, v = (x.astype(np.float64, copy=False) for x in (q, k, v))
    h, d = k.shape[1:]
    out = np.empty_like(q)
    for row, pos in enumerate(positions):
        end = int(pos) + 1
        scores = np.einsum('hgd,thd->hgt', q[row].reshape(h, -1, d), k[:end]) / math.sqrt(d)
        p = np.exp(scores - scores.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        out[row] = np.einsum('hgt,thd->hgd', p, v[:end]).reshape(-1, d)
    return out


def tiled(q, k, v, positions, splits, mode, low=None):
    """Offline arithmetic model. FP32 reductions approximate CUDA, not MMA bit order."""
    if splits not in (1, 2, 4, 8, 16) or mode not in ('fp64', 'fa2', 'online'):
        raise ValueError('invalid split or mode')
    dtype = np.float64 if mode == 'fp64' else np.float32

    def product(expr, x, high, plane, block):
        if mode == 'fp64':
            return np.einsum(expr, x, high)
        hi = bf16(x)
        y = np.einsum(expr, hi, high)
        if mode == 'online':
            y += np.einsum(expr, bf16(x - hi), high)
            if low is not None and block.start < low.shape[1]:
                y += np.einsum(expr, hi, low[plane, block])
        return y

    q, k, v = (x.astype(dtype, copy=False) for x in (q, k, v))
    h, d = k.shape[1:]
    out = np.empty_like(q)
    for row, pos in enumerate(positions):
        query = q[row].reshape(h, -1, d)
        end = int(pos) + 1
        span = 32 * ((end + 32 * splits - 1) // (32 * splits))
        parts = []
        # Empty trailing shards have zero denominator and are omitted by the merger.
        for start in range(0, end, span):
            peak = np.full((*query.shape[:2], 1), -np.inf, dtype=dtype)
            denom = np.zeros_like(peak)
            num = np.zeros_like(query)
            for i in range(start, min(end, start + span), 32):
                block = slice(i, min(i + 32, end))
                scores = product('hgd,thd->hgt', query, k[block], 0, block) / dtype(math.sqrt(d))
                new = np.maximum(peak, scores.max(axis=-1, keepdims=True))
                weight = np.exp(peak - new)
                p = np.exp(scores - new)
                denom = denom * weight + p.sum(axis=-1, keepdims=True)
                num = num * weight + product('hgt,thd->hgd', p, v[block], 1, block)
                peak = new
            parts.append((peak, denom, num))
        high = np.maximum.reduce([m for m, _, _ in parts])
        total, result = np.zeros_like(high), np.zeros_like(query)
        for m, z, y in parts:
            scale = np.exp(m - high)
            total += scale * z
            result += scale * y
        out[row] = (result / total).reshape(-1, d)
    return out


def error(actual, expected, positions, page=256):
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError('invalid output shape or nonfinite data')
    diff = actual.astype(np.float64) - expected
    norm = np.linalg.norm(expected.astype(np.float64).reshape(len(expected), -1), axis=1)
    delta = np.linalg.norm(diff.reshape(len(diff), -1), axis=1)
    if np.any((norm == 0) & (delta != 0)):
        raise ValueError('nonzero result for zero reference')
    rel = delta / np.where(norm == 0, 1, norm)
    unequal = np.any(actual.astype(np.float32) != expected.astype(np.float32), axis=(1, 2))
    report = dict(worst_relative_l2=float(rel.max()), position=int(positions[rel.argmax()]),
                  max_abs=float(np.max(np.abs(diff))),
                  first_diff_position=int(positions[unequal][0]) if unequal.any() else None)
    cross = positions >= page
    if cross.any():
        report['cross_page_worst_relative_l2'] = float(rel[cross].max())
        report['cross_page_position'] = int(positions[cross][rel[cross].argmax()])
    return report


def fixture(n=512, d=128, gqa=3, seed=231):
    """Repeated synthetic vectors with small perturbations and head-dependent scales."""
    rng = np.random.default_rng(seed)
    positions = np.arange(n)

    def vectors(h):
        x = rng.standard_normal((11, h, d))[positions % 11]
        x += 0.02 * rng.standard_normal((n, h, d))
        return x.astype(np.float32)

    q, k, v = vectors(2 * gqa), vectors(2), vectors(2)
    k[:, 1] *= 1.5
    v[:, 0] *= 2.5
    return dict(q=q, k=k, v=v, positions=positions)


def diagnose(data, kv, page, budget, splits):
    q, k, v = (np.asarray(data[name], dtype=np.float32) for name in ('q', 'k', 'v'))
    pos = np.asarray(data['positions'])
    if (k.ndim != 3 or q.ndim != 3 or k.shape != v.shape or min(*q.shape, *k.shape) <= 0
            or q.shape[1] % k.shape[1] or q.shape[2] != k.shape[2] or k.shape[2] not in (64, 128, 256)
            or pos.dtype.kind not in 'iu' or pos.shape != (len(q),) or pos.min() < 0 or pos.max() >= len(k)
            or not all(np.isfinite(x).all() for x in (q, k, v))):
        raise ValueError('invalid QKV, GQA ratio or positions')
    if page not in (32, 64, 128, 256) or budget < 0 or (budget < len(k) and budget % 32):
        raise ValueError('invalid page or residual budget')
    dump = any(name in data for name in ('pages', 'table', 'layer'))
    if dump:
        if not {'pages', 'table', 'layer'} <= data.keys():
            raise ValueError('supply pages, table and layer together')
        layer = np.asarray(data['layer'])
        if layer.shape != () or layer.dtype.kind not in 'iu':
            raise ValueError('expected scalar KV layer index')
        pages, table, layer = data['pages'], np.asarray(data['table']), int(layer)
    else:
        layer = 1
        pages, table = pack(k, v, kv, page, layer)
    decoded = read(pages, table, layer, k.shape, kv, page)
    raw = np.stack([k, v])
    flat, scales = encode(raw, kv)
    reference = expand(flat) if scales is None else DECODE[flat] * scales[..., None]
    if not np.array_equal(decoded, reference):
        idx = np.unravel_index(np.argmax(decoded != reference), reference.shape)
        raise ValueError(f'KV mismatch at [plane,position,head,channel] {list(map(int, idx))}')
    high = bf16(decoded) if kv == 'fp8' else decoded
    length = min(budget, len(k))
    low = bf16(raw[:, :length] - high[:, :length])
    if 'low' in data and not np.array_equal(low, data['low']):
        raise ValueError('residual does not match BF16 of original minus expanded high')
    original = dense(q, k, v, pos)
    stored = dense(q, *high, pos)
    corrected = high.astype(np.float64)
    corrected[:, :length] += low
    protected = dense(q, *corrected, pos)
    merged = tiled(q, *high, pos, splits, 'fp64')
    fa2 = tiled(q, *high, pos, 1, 'fa2')
    online = tiled(q, *high, pos, splits, 'online')
    candidate = tiled(q, *high, pos, splits, 'online', low)
    report = dict(kv=kv, page=page, budget=budget, splits=splits, rows=len(q), tokens=len(k),
                  q_heads=q.shape[1], kv_heads=k.shape[1], dim=k.shape[2],
                  pages='provided' if dump else 'synthetic', residual_provided='low' in data)
    for name, y, ref in [
        ('k_only_vs_original', dense(q, high[0], v, pos), original),
        ('v_only_vs_original', dense(q, k, high[1], pos), original),
        ('stored_vs_original', stored, original),
        ('protected_vs_original', protected, original),
        ('fp64_merge_vs_stored', merged, stored),
        ('fa2_vs_stored', fa2, stored),
        ('online_vs_stored', online, stored),
        ('fa2_vs_original', fa2, original),
        ('online_vs_original', online, original),
        ('candidate_vs_original', candidate, original),
        ('candidate_vs_protected', candidate, protected),
    ]:
        report[name] = error(y, ref, pos, page)
    if kv == 'fp8':
        dequantized = dense(q, *decoded, pos)
        report['dequantized_vs_original'] = error(dequantized, original, pos, page)
        report['stored_vs_dequantized'] = error(stored, dequantized, pos, page)
    if 'output' in data:
        for name, ref in [('original', original), ('stored', stored), ('protected', protected),
                          ('candidate', candidate)]:
            report['output_vs_' + name] = error(data['output'], ref, pos, page)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--input', help='NPZ for one full-attention layer')
    parser.add_argument('--kv', choices=('bf16', 'fp8'), default='bf16')
    parser.add_argument('--page', type=int, choices=(32, 64, 128, 256), default=256)
    parser.add_argument('--budget', type=int, default=512)
    parser.add_argument('--splits', type=int, choices=(1, 2, 4, 8, 16), default=1)
    args = parser.parse_args()
    if args.budget < 0 or args.budget % 32:
        parser.error('budget must be a nonnegative multiple of 32')
    if args.input:
        with np.load(args.input, allow_pickle=False) as data:
            inputs = dict(data)
    else:
        inputs = fixture()
    report = diagnose(inputs, args.kv, args.page, args.budget, args.splits)
    report['input'] = args.input or 'synthetic-seed-231'
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
