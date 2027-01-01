"""Run from repo root with python3 -B validation/test_paged_reference.py."""

import unittest

import numpy as np

from paged_reference import (
    DECODE, bf16, dense, diagnose, e4m3, encode, expand, fixture, pack, read, tiled,
)


class PagedReference(unittest.TestCase):
    def test_round_to_nearest_even(self):
        self.assertEqual(float(DECODE[1]), 2**-9)
        self.assertEqual(float(DECODE[8]), 2**-6)
        self.assertEqual(float(DECODE[56]), 1.)
        self.assertEqual(float(DECODE[126]), 448.)
        self.assertTrue(np.isnan(DECODE[127]))
        codes = np.arange(256)[np.isfinite(DECODE)]
        np.testing.assert_array_equal(e4m3(DECODE[codes]), codes)
        x = np.array([0, -0., 2**-10, 3 * 2**-10, 1.0625, 1.1875, -900], np.float32)
        np.testing.assert_array_equal(e4m3(x), [0, 128, 0, 2, 56, 58, 254])
        np.testing.assert_array_equal(bf16([1 + 2**-8, -1 - 3 * 2**-8]), [1, -1 - 2**-6])
        _, scale = encode(np.array([[0., 0.], [-448., 1.]], np.float32), 'fp8')
        np.testing.assert_array_equal(scale, np.array([1e-6, 1], np.float32))

    def test_physical_layout(self):
        for d in (64, 128, 256):
            for page in (32, 64, 128, 256):
                data = fixture(n=2*page+1, d=d)
                k, v = data['k'], data['v']
                for kv in ('bf16', 'fp8'):
                    with self.subTest(d=d, page=page, kv=kv):
                        pages, table = pack(k, v, kv, page)
                        # Check individual byte offsets without using the reader.
                        raw = pages[table[1], pages.shape[1] // 2:]
                        for plane, src in enumerate((k, v)):
                            vec = src[page, 1]
                            row = plane * 2 * page + 1
                            if kv == 'bf16':
                                got = expand(raw.view('<u2')[row*d:(row+1)*d])
                                np.testing.assert_array_equal(got, bf16(vec))
                            else:
                                scale = max(np.float32(1e-6), np.abs(vec).max() * np.float32(1/448))
                                self.assertEqual(raw[4*page*d:].view('<f4')[row], scale)
                                np.testing.assert_array_equal(raw[row*d:(row+1)*d], e4m3(vec / scale))
                        decoded = read(pages, table, 1, k.shape, kv, page)
                        raw, scale = encode(np.stack([k, v]), kv)
                        target = expand(raw) if scale is None else DECODE[raw] * scale[..., None]
                        np.testing.assert_array_equal(decoded, target)

    def test_invalid_dumps_fail(self):
        data = fixture(n=65, d=64)
        pages, table = pack(data['k'], data['v'], 'fp8', 32)
        data.update(pages=pages, table=table, layer=np.array(1))
        for invalid in (table[:2], np.array([-1, 1, 0]), np.array([1, 2, len(pages)])):
            with self.assertRaisesRegex(ValueError, 'invalid physical'):
                diagnose(dict(data, table=invalid), 'fp8', 32, 64, 2)
        with self.assertRaisesRegex(ValueError, 'KV mismatch'):
            diagnose(dict(data, table=table[[1, 0, 2]]), 'fp8', 32, 64, 2)
        for bad in (dict(positions=np.arange(1, 66)), dict(q=data['q'][:, :3]),
                    dict(k=data['k'] * np.nan), dict(low=np.zeros(1))):
            with self.assertRaises(ValueError):
                diagnose(dict(data, **bad), 'fp8', 32, 64, 2)

    def test_causal_gqa_and_split(self):
        data = fixture(n=513, d=64, gqa=9)
        q, k, v = data['q'], data['k'], data['v']
        pos = np.array([0, 30, 31, 32, 62, 63, 64, 127, 128, 254, 255, 256, 257, 510, 511, 512])
        q = q[pos]
        # Extreme late maximum exercises rescaling and future masking.
        q[:, :, 0] = 8
        k[256, :, 0] = 2000
        expected = dense(q, k, v, pos)
        np.testing.assert_array_equal(expected[0], v[0].repeat(9, axis=0))
        np.testing.assert_array_equal(expected[-1], v[256].repeat(9, axis=0))
        for split in (1, 2, 4, 8, 16):
            np.testing.assert_allclose(tiled(q, k, v, pos, split, 'fp64'), expected,
                                       rtol=1e-12, atol=1e-13)
        z = dense(q * 0, k, v, pos)
        np.testing.assert_allclose(z[11], v[:257].astype(float).mean(0).repeat(9, axis=0))

    def test_different_histories_can_have_identical_pages(self):
        # Two competing keys straddle a page boundary. Swapping the keys flips
        # the sign of the exact answer, while both base formats lose the order.
        q = np.zeros((1, 1, 64), np.float32)
        q[0, 0, 0] = 8
        pos = np.array([256])
        k = np.zeros((257, 1, 64), np.float32)
        v = np.zeros_like(k)
        k[:, 0, 0] = -100
        k[:, 0, 1] = 2  # Common amax for both competing keys in E4M3.
        k[255:, 0, 0] = [1 + 2**-9, 1]
        v[255:, 0, 0] = [1, -1]
        swapped = k.copy()
        swapped[255:] = k[255:][::-1]
        exact = dense(q, k, v, pos)
        self.assertGreater(exact[0, 0, 0], 0)
        np.testing.assert_allclose(dense(q, swapped, v, pos), -exact)
        for kv in ('bf16', 'fp8'):
            pages, table = pack(k, v, kv, 256, cuts=(256,))
            np.testing.assert_array_equal(pages, pack(swapped, v, kv, 256)[0])
            high = bf16(read(pages, table, 1, k.shape, kv, 256))
            np.testing.assert_array_equal(dense(q, *high, pos), np.zeros_like(exact))
            for keys, expected in ((k, exact), (swapped, -exact)):
                low = bf16(np.stack([keys, v]) - high)
                result = tiled(q, *high, pos, 16, 'online', low)
                np.testing.assert_allclose(result, expected, rtol=1e-4, atol=1e-8)

    def test_residual_prefix_and_replay(self):
        data = fixture(n=513, d=128)
        pos = np.array([1, 31, 32, 255, 256, 257, 510, 511, 512])
        q, k, v = data['q'][pos], data['k'], data['v']
        data.update(q=q, positions=pos)
        for kv in ('bf16', 'fp8'):
            pages, table = pack(k, v, kv, 256)
            high = bf16(read(pages, table, 1, k.shape, kv, 256))
            low = bf16(np.stack([k, v]) - high)
            y = tiled(q, *high, pos, 16, 'online', low)
            baseline = tiled(q, *high, pos, 16, 'online')
            partial = tiled(q, *high, pos, 16, 'online', low[:, :256])
            np.testing.assert_array_equal(partial[:4], y[:4])
            self.assertFalse(np.array_equal(partial[4:], y[4:]))
            for cut in (31, 63, 256, 512):
                # Replay the second chunk using only the physical page image + residual.
                image, mapping = pack(k, v, kv, 256, cuts=(cut,))
                np.testing.assert_array_equal(image, pages)
                old = bf16(read(image, mapping, 1, k.shape, kv, 256))
                mask = pos >= cut
                replay = tiled(q[mask], *old, pos[mask], 16, 'online', low)
                np.testing.assert_array_equal(y[mask], replay)
            supplied = dict(data, pages=pages, table=table, layer=np.array(1), low=low, output=y)
            report = diagnose(supplied, kv, 256, 544, 16)
            self.assertIsNone(report['output_vs_candidate']['first_diff_position'])
            self.assertLess(report['candidate_vs_original']['cross_page_worst_relative_l2'],
                            report['online_vs_original']['cross_page_worst_relative_l2'] / 30)
            np.testing.assert_array_equal(tiled(q, *high, pos, 16, 'online', low[:, :0]), baseline)


if __name__ == '__main__':
    unittest.main()
