//! G64 affine expert projections on the production K16 packing.
//! Every output follows the original per-group FMA and warp reduction order.
//! Launch one x block per 16 output rows and one y block per potential
//! route plus the optional shared expert. Inputs use groups of 64 columns.
//! The up kernel needs 512 threads; the down kernel needs 128.

use super::*;

#[inline(always)]
unsafe fn select(
    ids: *const u32,
    slots: *const u32,
    tiles: *const u32,
    length: *const u32,
    n: usize,
    top: usize,
    shared: bool,
) -> Option<(Route, bool)> {
    // Place the shared work next to the active routed tiles, before the idle tail.
    let active = if n == 1 { top } else { *length as usize };
    if shared && by() == active {
        Some((Route::shared(n), true))
    } else {
        Route::routed(n, ids, slots, tiles, length).map(|r| (r, false))
    }
}

// Preserve eight accumulation chains for each of the two matmuls.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn expert_up_pair(
    gw: *const u32,
    gs: *const u32,
    uw: *const u32,
    us: *const u32,
    xp: *const u32,
    sums: *const u32,
    ids: *const u32,
    inner: *mut f32,
    slots: *const u32,
    tiles: *const u32,
    length: *const u32,
    gw_s: *const u32,
    gs_s: *const u32,
    uw_s: *const u32,
    us_s: *const u32,
    shared: *mut f32,
    n: u32,
    has_shared: u32,
    rows: u32,
    cols: u32,
    top: u32,
) {
    if threads() != 512 || top == 0 || n == 0 || n > 8 {
        return;
    }
    let Some((r, is_shared)) = select(
        ids,
        slots,
        tiles,
        length,
        n as usize,
        top as usize,
        has_shared != 0,
    ) else {
        return;
    };
    let mut w = if is_shared { gw_s } else { gw };
    let mut sb = if is_shared { gs_s } else { gs };
    let up = if is_shared { uw_s } else { uw };
    let us = if is_shared { us_s } else { us };
    if tid() >= 256 {
        w = up;
        sb = us;
    }
    let dst = if is_shared { shared } else { inner };
    let lane = tid() % 32;
    let gid = lane / 4;
    let c = lane % 4 * 2;
    let groups = cols as usize / 64;
    let base = (r.expert * (rows as usize / 16) + bx()) * groups;
    let token = |t: usize| {
        if t >= r.count || n == 1 {
            0
        } else if is_shared {
            t
        } else {
            let index = r.slot(t) as u32;
            (if top.is_power_of_two() {
                index >> top.trailing_zeros()
            } else {
                index / top
            }) as usize
        }
    };
    let xrow = token(gid);
    let t0 = token(c);
    let t1 = token(c + 1);
    let mut d = [0.; 4];
    let mut g = tid() / 32 % 8;
    while g < groups {
        let q = load4(w, (base + g) * 32 + lane);
        let params = load2(sb, (base + g) * 8 + gid);
        let sx = [sum(sums, g, t0), sum(sums, g, t1)];
        let mut a = [0.; 4];
        for j in 0..4 {
            let x = load4(xp, (g * 4 + j) * 32 + xrow * 4 + lane % 4);
            a = dot::<false>(q, x, j, a);
        }
        d = affine(d, a, params, sx, [0.25; 2]);
        g += 8;
    }
    let sm: u32;
    asm!("{{ .shared .align 16 .b8 accum[8192]; mov.u32 {}, accum; }}",out(reg32)sm,options(nostack));
    store_shared(sm + 16 * tid() as u32, d);
    asm!("bar.sync 0;", options(nostack));
    // One thread per scalar result. The four contiguous fragment words
    // are (low even, low odd, high even, high odd).
    let idx = tid();
    let token = (idx / 4 % 4) * 2 + idx % 2;
    if idx < 128 && token < r.count {
        let read = |i| f32::from_bits(get(sm, 128 * i + idx));
        let mut gate = read(0usize);
        let mut up = read(8usize);
        for k in 1..8 {
            gate += read(k);
            up += read(k + 8);
        }
        let row = idx / 16 + (idx / 2 % 2) * 8;
        *dst.add(r.slot(token) * rows as usize + bx() * 16 + row) = silu(gate) * up;
    }
}

#[inline(always)]
unsafe fn finish_down(mut d: [f32; 4], r: Route, out: *mut f32, rows: usize) {
    let lane = tid() % 32;
    let c = lane % 4 * 2;
    let sm: u32;
    asm!("{{ .shared .align 16 .b8 accum[2048]; mov.u32 {}, accum; }}",out(reg32)sm,options(nostack));
    store_shared(sm + 16 * tid() as u32, d);
    asm!("bar.sync 0;", options(nostack));
    if tid() < 32 && c < r.count {
        for k in 1..4 {
            add_shared(sm + 16 * lane as u32 + 512 * k, &mut d);
        }
        for j in 0..2 {
            if c + j < r.count {
                let y = out.add(r.slot(c + j) * rows + bx() * 16 + lane / 4);
                *y = d[j];
                *y.add(8) = d[2 + j];
            }
        }
    }
}

// Spread a G64 row across 32 / P lanes for a tile of up to P input rows.
// Each lane packs P adjacent pairs at a warp-wide stride. Shuffles transpose
// those fragments back to the four-lane MMA layout without a staging kernel.
#[inline(always)]
unsafe fn direct_group<const P: usize>(
    w: [u32; 4],
    sb: [u32; 2],
    x: *const f32,
    d: [f32; 4],
) -> [f32; 4] {
    let lane = tid() % 32;
    let width = 32 / P;
    let owner = lane / width;
    let mut values = [[0f32; 2]; P];
    let mut sums = [0f32; P];
    let mut peak = 0f32;
    for j in 0..P {
        let [a, b] = load2(x.cast(), j * width + lane % width).map(f32::from_bits);
        values[j] = [a, b];
        sums[j] = a + b;
        peak = peak.max(a.abs().max(b.abs()));
    }
    // The serial reference first combines the two pairs eight positions
    // apart, then folds the four 16-column slices before the XOR reductions.
    if P < 8 {
        for v in &mut sums {
            *v += shuffle(*v, 4);
        }
    }
    let mut sx = 0f32;
    for st in 0..4 {
        let j = st * 8 / width;
        sx += if P == 8 {
            sums[j] + sums[j + 1]
        } else if P == 4 {
            sums[j]
        } else {
            source_lane(sums[j], owner * width + st * 8 % width + lane % 4)
        };
    }
    sx += shuffle(sx, 1);
    sx += shuffle(sx, 2);
    if P == 1 {
        // Positive finite magnitudes have the same unsigned and FP32 order.
        let bits: u32;
        asm!("redux.sync.max.u32 {}, {}, 0xffffffff;",out(reg32)bits,in(reg32)peak.to_bits(),options(nostack));
        peak = f32::from_bits(bits);
    } else {
        for mask in [1, 2, 4, 8, 16] {
            if mask < width as u32 {
                peak = peak.max(shuffle(peak, mask));
            }
        }
    }
    let (scale, inv) = if peak > 256. {
        let s = peak * (1. / 16384.);
        (s, 1. / s)
    } else {
        (0.25, 4.)
    };
    let halves = values.map(|[a, b]| parts(a, b, inv));
    let mut q = [0.; 4];
    for st in 0..4 {
        let j = st * 8 / width;
        let input = if P == 8 {
            [
                halves[j][0],
                halves[j + 1][0],
                halves[j][1],
                halves[j + 1][1],
            ]
        } else {
            let p = (lane / 4 % P) * width + st * 8 % width + lane % 4;
            let read =
                |idx: usize, k: usize| source_lane(f32::from_bits(halves[j][k]), idx).to_bits();
            [read(p, 0), read(p + 4, 0), read(p, 1), read(p + 4, 1)]
        };
        q = dot::<false>(w, input, st, q);
    }
    let pair = lane % 4 * 2;
    let gather = |v: f32| {
        if P == 1 {
            [v, v]
        } else {
            [
                source_lane(v, pair % P * width),
                source_lane(v, (pair + 1) % P * width),
            ]
        }
    };
    affine(d, q, sb, gather(sx), gather(scale))
}

#[inline(always)]
unsafe fn direct<const P: usize>(
    w: *const u32,
    sb: *const u32,
    x: *const f32,
    rows: usize,
    cols: usize,
    r: Route,
) -> [f32; 4] {
    let lane = tid() % 32;
    let owner = lane / (32 / P);
    let src = x.add(r.slot(if owner < r.count { owner } else { 0 }) * cols);
    let groups = cols / 64;
    let base = (r.expert * (rows / 16) + bx()) * groups;
    let mut d = [0.; 4];
    let mut g = tid() / 32;
    while g < groups {
        let q = load4(w, (base + g) * 32 + lane);
        let p = load2(sb, (base + g) * 8 + lane / 4);
        d = direct_group::<P>(q, p, src.add(g * 64), d);
        g += 4;
    }
    d
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn expert_down_direct(
    w: *const u32,
    sb: *const u32,
    inner: *const f32,
    ids: *const u32,
    out: *mut f32,
    slots: *const u32,
    tiles: *const u32,
    length: *const u32,
    ws: *const u32,
    sbs: *const u32,
    shared: *const f32,
    y: *mut f32,
    n: u32,
    has_shared: u32,
    rows: u32,
    cols: u32,
    top: u32,
) {
    if threads() != 128 || n == 0 || n > 8 {
        return;
    }
    let Some((r, s)) = select(
        ids,
        slots,
        tiles,
        length,
        n as usize,
        top as usize,
        has_shared != 0,
    ) else {
        return;
    };
    if r.count == 0 || r.count > 8 {
        return;
    }
    let (w, sb, x, y) = if s {
        (ws, sbs, shared, y)
    } else {
        (w, sb, inner, out)
    };
    let d = if r.count == 1 {
        direct::<1>(w, sb, x, rows as usize, cols as usize, r)
    } else if r.count == 2 {
        direct::<2>(w, sb, x, rows as usize, cols as usize, r)
    } else if r.count <= 4 {
        direct::<4>(w, sb, x, rows as usize, cols as usize, r)
    } else {
        direct::<8>(w, sb, x, rows as usize, cols as usize, r)
    };
    finish_down(d, r, y, rows as usize);
}
