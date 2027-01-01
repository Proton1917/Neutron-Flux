"""Deterministic CPU sensitivity sweep. Print CSV, fail on changed replay or corrupt layout."""

import csv
import sys

import numpy as np

from paged_reference import bf16, dense, error, fixture, pack, read, tiled


def run():
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['seed', 'dim', 'gqa', 'kv', 'page', 'splits', 'budget', 'rows',
                     'residual_bytes_per_layer', 'raw_fa2_l2', 'candidate_l2',
                     'cross_chunk_l2', 'cross_chunk_position', 'merge_l2'])
    for seed in (17, 231, 1337):
        for d, ratio in [(64, 1), (128, 3), (256, 9)]:
            data = fixture(n=513, d=d, gqa=ratio, seed=seed)
            pos = np.array([0, 30, 31, 32, 33, 62, 63, 64, 65, 126, 127, 128, 129,
                            254, 255, 256, 257, 383, 510, 511, 512])
            k, v, q = data['k'], data['v'], data['q'][pos]
            ref = dense(q, k, v, pos)
            for kv in ('bf16', 'fp8'):
                # Relocate every logical page. Write and read the same data
                # using two different chunk schedules, including split pages.
                high = None
                for page in (32, 64, 128, 256):
                    single = pack(k, v, kv, page)
                    replay = pack(k, v, kv, page, cuts=(31, 63, 256, 512))
                    np.testing.assert_array_equal(single[0], replay[0])
                    current = bf16(read(*replay, 1, k.shape, kv, page))
                    if high is not None:
                        np.testing.assert_array_equal(high, current)
                    high = current
                # Once the decoded arrays agree exactly, the scalar math is
                # independent of page length. "cross_chunk" denotes pos >= 256.
                stored = dense(q, *high, pos)
                raw = tiled(q, *high, pos, 1, 'fa2')
                raw_err = error(raw, ref, pos)['worst_relative_l2']
                low = bf16(np.stack([k, v]) - high)
                for splits in (1, 2, 4, 8, 16):
                    merged = tiled(q, *high, pos, splits, 'fp64')
                    merge_err = error(merged, stored, pos)['worst_relative_l2']
                    if merge_err >= 1e-12:
                        raise RuntimeError('FP64 shard merge differs from direct softmax')
                    for budget in (0, 128, 256, 512, 544):
                        count = min(budget, len(k))
                        actual = tiled(q, *high, pos, splits, 'online', low[:, :count])
                        result = error(actual, ref, pos)
                        # Budget 0 here isolates the two Q/P terms, not FA2.
                        if count == len(k) and result['worst_relative_l2'] >= raw_err:
                            raise RuntimeError('fully protected synthetic case regressed')
                        writer.writerow([seed, d, ratio, kv, '32/64/128/256', splits, budget, len(pos),
                                         count * k.shape[1] * d * 4, raw_err, result['worst_relative_l2'],
                                         result['cross_page_worst_relative_l2'],
                                         result['cross_page_position'], merge_err])


if __name__ == '__main__':
    run()
