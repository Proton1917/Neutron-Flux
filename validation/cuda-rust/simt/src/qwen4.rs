use super::*;

#[path = "experts.rs"]
mod experts;

#[inline(always)]
fn nibble_pair(w: u32, shift: usize) -> u32 {
    let y = ((w >> shift) & 0x000f000f) | 0x64006400;
    let r: u32;
    unsafe {
        asm!("add.f16x2 {}, {}, {};",out(reg32) r,in(reg32) y, in(reg32) 0xe400e400u32,options(pure,nomem,nostack))
    };
    r
}

#[inline(always)]
fn matrix(w: [u32; 4], s: usize) -> [u32; 4] {
    let p = s >> 1;
    let sh = (s & 1) * 8;
    [
        nibble_pair(w[p], sh),
        nibble_pair(w[p + 2], sh),
        nibble_pair(w[p], sh + 4),
        nibble_pair(w[p + 2], sh + 4),
    ]
}

#[inline(always)]
fn bf(sb: u32) -> f32 {
    f32::from_bits(sb << 16)
}

#[inline(always)]
fn dot<const SPLIT: bool>(w: [u32; 4], x: [u32; 4], s: usize, d: [f32; 4]) -> [f32; 4] {
    let a = matrix(w, s);
    let d = mma(a, [x[0], x[1]], d);
    if SPLIT { d } else { mma(a, [x[2], x[3]], d) }
}

#[inline(always)]
unsafe fn affine(
    mut d: [f32; 4],
    q: [f32; 4],
    sb: [u32; 2],
    sum: [f32; 2],
    sc: [f32; 2],
) -> [f32; 4] {
    for i in 0..4 {
        let b = f32::from_bits(sb[i >> 1] & 0xffff0000);
        let a = bf(sb[i >> 1]) * sc[i & 1];
        d[i] = fma(a, q[i], fma(b, sum[i & 1], d[i]));
    }
    d
}

#[inline(always)]
unsafe fn sum(gsum: *const u32, group: usize, t: usize) -> f32 {
    let v = load4(gsum, group * 8 + t).map(f32::from_bits);
    (v[0] + v[1]) + (v[2] + v[3])
}

// Single-token route. The second MMA column can accumulate the low part
// of the same activation. No input bits are dropped.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_up_rust(
    gw: *const u32,
    gs: *const u32,
    uw: *const u32,
    us: *const u32,
    xp: *const u32,
    gsum: *const u32,
    ids: *const u32,
    out: *mut f32,
) {
    single_up(gw, gs, uw, us, xp, gsum, out, *ids.add(by()) as usize, by())
}

#[inline(always)]
unsafe fn single_up(
    gw: *const u32,
    gs: *const u32,
    uw: *const u32,
    us: *const u32,
    xp: *const u32,
    gsum: *const u32,
    out: *mut f32,
    expert: usize,
    slot: usize,
) {
    const SPLIT: bool = cfg!(feature = "split-columns");
    let lane = tid() & 31;
    let gid = lane / 4;
    let tile = (expert * 32 + bx()) * 32;
    let mut d = [0f32; 4];
    let mut g = tid() / 32;
    while g < 32 {
        let wg = load4(gw, (tile + g) * 32 + lane);
        let wu = load4(uw, (tile + g) * 32 + lane);
        let sg = load2(gs, (tile + g) * 8 + gid);
        let su = load2(us, (tile + g) * 8 + gid);
        let sx = sum(gsum, g, 0);
        let mut a = [0.; 4];
        let mut b = [0.; 4];
        for s in 0..4 {
            let pos = (g * 4 + s) * 32 + (lane & 3);
            let x = if SPLIT {
                let v = load2(xp, pos * 2 + (gid & 1));
                [v[0], v[1], 0, 0]
            } else {
                load4(xp, pos)
            };
            a = dot::<SPLIT>(wg, x, s, a);
            b = dot::<SPLIT>(wu, x, s, b);
        }
        let sb = [sg[0], sg[1], su[0], su[1]];
        let mut q = [a[0], a[2], b[0], b[2]];
        if SPLIT {
            q = [q[0] + a[1], q[1] + a[3], q[2] + b[1], q[3] + b[3]];
        }
        for i in 0..4 {
            d[i] = fma(
                bf(sb[i]) * 0.25,
                q[i],
                fma(f32::from_bits(sb[i] & 0xffff0000), sx, d[i]),
            );
        }
        g += threads() / 32;
    }
    let v = reduce4(d);
    if tid() < 32 && lane & 3 == 0 {
        let y = out.add(slot * 512 + bx() * 16 + gid);
        *y = silu(v[0]) * v[2];
        *y.add(8) = silu(v[1]) * v[3];
    }
}
#[derive(Clone, Copy)]
struct Route {
    count: usize,
    slots: *const u32,
    first: usize,
    expert: usize,
}

impl Route {
    #[inline(always)]
    fn shared(n: usize) -> Self {
        Self {
            count: n,
            slots: core::ptr::null(),
            first: 0,
            expert: 0,
        }
    }

    #[inline(always)]
    unsafe fn slot(self, t: usize) -> usize {
        if self.slots.is_null() {
            self.first + t
        } else {
            *self.slots.add(t) as usize
        }
    }

    #[inline(always)]
    unsafe fn token(self, t: usize) -> usize {
        if self.slots.is_null() {
            t
        } else {
            self.slot(t) / 8
        }
    }

    #[inline(always)]
    unsafe fn routed(
        n: usize,
        ids: *const u32,
        slots: *const u32,
        tiles: *const u32,
        length: *const u32,
    ) -> Option<Self> {
        let y = by();
        if n == 1 {
            Some(Self {
                count: 1,
                slots: core::ptr::null(),
                first: y,
                expert: *ids.add(y) as usize,
            })
        } else if y >= *length as usize {
            None
        } else {
            let base = tiles.add(y * 3);
            Some(Self {
                count: *base.add(2) as usize,
                slots: slots.add(*base.add(1) as usize),
                first: 0,
                expert: *base as usize,
            })
        }
    }
}

#[inline(always)]
unsafe fn project<const DUAL: bool>(
    w: *const u32,
    sb: *const u32,
    u: *const u32,
    usb: *const u32,
    xp: *const u32,
    gsum: *const u32,
    out: *mut f32,
    rows: usize,
    cols: usize,
    tile: usize,
    route: Route,
) {
    let lane = tid() % 32;
    let gid = lane / 4;
    let pair = (lane & 3) * 2;
    let xrow = if gid < route.count {
        route.token(gid)
    } else {
        0
    };
    let t0 = if pair < route.count {
        route.token(pair)
    } else {
        0
    };
    let t1 = if pair + 1 < route.count {
        route.token(pair + 1)
    } else {
        0
    };
    let groups = cols / 64;
    let base = (route.expert * (rows / 16) + tile) * groups;
    let mut d = [0.; 4];
    let mut e = [0.; 4];
    let mut g = tid() / 32;
    while g < groups {
        let q = load4(w, (base + g) * 32 + lane);
        let scale = load2(sb, (base + g) * 8 + gid);
        let q2 = if DUAL {
            load4(u, (base + g) * 32 + lane)
        } else {
            [0; 4]
        };
        let scale2 = if DUAL {
            load2(usb, (base + g) * 8 + gid)
        } else {
            [0; 2]
        };
        let sums = [sum(gsum, g, t0), sum(gsum, g, t1)];
        let mut a = [0.; 4];
        let mut b = [0.; 4];
        for sub in 0..4 {
            let x = load4(xp, (g * 4 + sub) * 32 + xrow * 4 + (lane & 3));
            a = dot::<false>(q, x, sub, a);
            if DUAL {
                b = dot::<false>(q2, x, sub, b);
            }
        }
        d = affine(d, a, scale, sums, [0.25; 2]);
        if DUAL {
            e = affine(e, b, scale2, sums, [0.25; 2]);
        }
        g += threads() / 32;
    }
    (d, e) = reduce::<DUAL>(d, e);
    if tid() < 32 {
        for t in 0..2 {
            if pair + t < route.count {
                let y = out.add(route.slot(pair + t) * rows + tile * 16 + gid);
                *y = if DUAL { silu(d[t]) * e[t] } else { d[t] };
                *y.add(8) = if DUAL {
                    silu(d[t + 2]) * e[t + 2]
                } else {
                    d[t + 2]
                };
            }
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gemv_rust(
    w: *const u32,
    sb: *const u32,
    xp: *const u32,
    gsum: *const u32,
    out: *mut f32,
    rows: u32,
    cols: u32,
    n: u32,
) {
    project::<false>(
        w,
        sb,
        w,
        sb,
        xp,
        gsum,
        out,
        rows as usize,
        cols as usize,
        bx(),
        Route::shared(n as usize),
    );
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn project_four_rust(
    xp: *const u32,
    gsum: *const u32,
    w0: *const u32,
    s0: *const u32,
    y0: *mut f32,
    w1: *const u32,
    s1: *const u32,
    y1: *mut f32,
    w2: *const u32,
    s2: *const u32,
    y2: *mut f32,
    w3: *const u32,
    s3: *const u32,
    y3: *mut f32,
    end0: u32,
    end1: u32,
    end2: u32,
    end3: u32,
    n: u32,
    cols: u32,
) {
    let k = bx() as u32;
    let (w, sb, y, base, end) = if k < end0 {
        (w0, s0, y0, 0, end0)
    } else if k < end1 {
        (w1, s1, y1, end0, end1)
    } else if k < end2 {
        (w2, s2, y2, end1, end2)
    } else {
        (w3, s3, y3, end2, end3)
    };
    project::<false>(
        w,
        sb,
        w,
        sb,
        xp,
        gsum,
        y,
        (end - base) as usize * 16,
        cols as usize,
        (k - base) as usize,
        Route::shared(n as usize),
    );
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_up_grouped_rust(
    gw: *const u32,
    gs: *const u32,
    uw: *const u32,
    us: *const u32,
    xp: *const u32,
    gsum: *const u32,
    ids: *const u32,
    out: *mut f32,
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
) {
    let n = n as usize;
    let (w, s, u, t, dst, r) = if has_shared != 0 && by() == n * 8 {
        (gw_s, gs_s, uw_s, us_s, shared, Route::shared(n))
    } else if let Some(r) = Route::routed(n, ids, slots, tiles, length) {
        (gw, gs, uw, us, out, r)
    } else {
        return;
    };
    if r.count == 1 {
        let offset = r.expert * 512 / 16 * 32;
        let token = r.token(0);
        let target = r.slot(0);
        single_up(
            w.add(offset * 128),
            s.add(offset * 16),
            u.add(offset * 128),
            t.add(offset * 16),
            xp.add(16 * token),
            gsum.add(4 * token),
            dst.add(512 * target),
            0,
            0,
        );
    } else {
        project::<true>(w, s, u, t, xp, gsum, dst, 512, 2048, bx(), r);
    }
}

#[inline(always)]
fn parts(a: f32, b: f32, inv: f32) -> [u32; 2] {
    let a = a * inv;
    let b = b * inv;
    let hi = f16_pair(a, b);
    [hi, f16_pair(a - half(hi), b - half(hi >> 16))]
}

#[inline(always)]
fn source_lane(x: f32, i: usize) -> f32 {
    let r: f32;
    unsafe {
        asm!("shfl.sync.idx.b32 {}, {}, {}, 31, 0xffffffff;",out(reg32) r,in(reg32) x,in(reg32) i as u32,options(nostack))
    };
    r
}

#[inline(always)]
unsafe fn down<const ONE: bool>(
    w: *const u32,
    sb: *const u32,
    x: *const f32,
    out: *mut f32,
    r: Route,
) {
    let lane = tid() & 31;
    let gid = lane / 4;
    let pair = (lane & 3) * 2;
    let base = (r.expert * 128 + bx()) * 8;
    let xslot = if ONE {
        r.first
    } else if gid < r.count {
        r.slot(gid)
    } else {
        0
    };
    let mut d = [0.; 4];
    let mut g = tid() / 32;
    while g < 8 {
        let v = load4(w, (base + g) * 32 + lane);
        let s = load2(sb, (base + g) * 8 + gid);
        let xptr = x.add(xslot * 512 + g * 64 + (lane % 4) * 2);
        let mut values = [[0f32; 4]; 4];
        let mut sum = 0f32;
        let mut am = 0f32;
        let active = !cfg!(feature = "active")
            || gid < r.count
            || (ONE && cfg!(feature = "split-columns") && gid == 1);
        if active {
            for j in 0..4 {
                let ptr = xptr.add(j * 16).cast::<u32>();
                let [a, b] = load2(ptr, 0).map(f32::from_bits);
                let [c, d] = load2(ptr, 4).map(f32::from_bits);
                let z = [a, b, c, d];
                values[j] = z;
                sum += (z[0] + z[1]) + (z[2] + z[3]);
                for v in z {
                    am = am.max(v.abs());
                }
            }
        }
        for mask in [1, 2] {
            am = am.max(shuffle(am, mask));
            sum += shuffle(sum, mask);
        }
        let scale = if am > 256. { am * (1. / 16384.) } else { 0.25 };
        let inv = 1. / scale;
        let mut q = [0.; 4];
        for j in 0..4 {
            let [a, b, c, e] = values[j];
            let a = if active { parts(a, b, inv) } else { [0; 2] };
            let b = if active { parts(c, e, inv) } else { [0; 2] };
            if ONE && cfg!(feature = "split-columns") {
                let k = gid % 2;
                q = mma(matrix(v, j), [a[k], b[k]], q);
            } else {
                q = dot::<false>(v, [a[0], b[0], a[1], b[1]], j, q);
            }
        }
        if ONE && cfg!(feature = "split-columns") {
            q[0] += q[1];
            q[2] += q[3];
        }
        let sx = if ONE && !cfg!(feature = "active") {
            [sum; 2]
        } else {
            [source_lane(sum, pair * 4), source_lane(sum, pair * 4 + 4)]
        };
        let sc = if ONE && !cfg!(feature = "active") {
            [scale; 2]
        } else {
            [
                source_lane(scale, pair * 4),
                source_lane(scale, pair * 4 + 4),
            ]
        };
        d = affine(d, q, s, sx, sc);
        g += threads() / 32;
    }
    d = reduce4(d);
    if tid() < 32 {
        for t in 0..2 {
            if pair + t < r.count {
                let y = out.add(r.slot(pair + t) * 2048 + bx() * 16 + gid);
                *y = d[t];
                *y.add(8) = d[t + 2];
            }
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_down_rust(
    w: *const u32,
    sb: *const u32,
    x: *const f32,
    ids: *const u32,
    out: *mut f32,
) {
    let r = Route {
        count: 1,
        first: by(),
        expert: *ids.add(by()) as usize,
        slots: core::ptr::null(),
    };
    down::<true>(w, sb, x, out, r);
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_down_grouped_rust(
    w: *const u32,
    sb: *const u32,
    x: *const f32,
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
) {
    let n = n as usize;
    let (w, s, input, out, mut r) = if has_shared != 0 && by() == n * 8 {
        (ws, sbs, shared, y, Route::shared(n))
    } else if let Some(r) = Route::routed(n, ids, slots, tiles, length) {
        (w, sb, x, out, r)
    } else {
        return;
    };
    if r.count == 1 {
        r.first = r.slot(0);
        r.slots = core::ptr::null();
        down::<true>(w, s, input, out, r);
    } else {
        down::<false>(w, s, input, out, r);
    }
}

#[inline(always)]
unsafe fn put(base: u32, index: usize, value: u32) {
    asm!("st.shared.b32 [{}], {};",in(reg32) (base+index as u32*4),in(reg32) value,options(nostack));
}

#[inline(always)]
unsafe fn get(base: u32, index: usize) -> u32 {
    let value: u32;
    asm!("ld.shared.b32 {}, [{}];",out(reg32) value,in(reg32) (base+index as u32*4),options(readonly,nostack));
    value
}

// Tensor-core work is independent for every 64-column group. Materialize
// only the dot product and affine parameters, then give each output four
// adjacent lanes for the exact four original accumulation chains.
#[inline(always)]
unsafe fn ordered<const TOKENS: usize, const MAX_GROUPS: usize>(
    w: *const u32,
    sb: *const u32,
    xp: *const u32,
    gsum: *const u32,
    out: *mut f32,
    rows: usize,
    cols: usize,
    n: usize,
    tile: usize,
) {
    let groups = cols / 64;
    if groups > MAX_GROUPS || groups % 4 != 0 || n > TOKENS {
        return;
    }
    let base: u32;
    asm!("{{ .shared .align 16 .b8 partial[{size}]; mov.u32 {base}, partial; }}",
        size=const (TOKENS*17+32)*MAX_GROUPS*4,base=out(reg32) base,options(nostack));
    let pitch = TOKENS * 16 + 8;
    let param = MAX_GROUPS * pitch;
    let sums = param + MAX_GROUPS * 24;
    let lane = tid() & 31;
    let row = lane / 4;
    let col = 2 * (lane % 4);
    let mut g = tid() / 32;
    while g < groups {
        let idx = tile * groups + g;
        let q = load4(w, idx * 32 + lane);
        if lane < 8 {
            let pair = load2(sb, idx * 8 + lane);
            put(base, param + g * 24 + lane, pair[0]);
            put(base, param + g * 24 + lane + 8, pair[1]);
        }
        if lane < n {
            put(base, sums + g * TOKENS + lane, sum(gsum, g, lane).to_bits());
        }
        let mut a = [0.; 4];
        let src = if TOKENS == 1 {
            lane & 3
        } else if row < n {
            lane
        } else {
            lane & 3
        };
        for j in 0..4 {
            let x = load4(xp, g * 128 + j * 32 + src);
            a = dot::<false>(q, x, j, a);
        }
        for j in 0..2 {
            if col + j < n {
                let pos = g * pitch + (col + j) * 16 + row;
                put(base, pos, a[j].to_bits());
                put(base, pos + 8, a[j + 2].to_bits());
            }
        }
        g += threads() / 32;
    }
    asm!("bar.sync 0;", options(nostack));
    let mut item = tid() / 4;
    while item < n * 16 {
        let row = item % 16;
        let token = item / 16;
        let mut acc = 0.;
        let mut g = tid() % 4;
        while g < groups {
            let p = get(base, param + g * 24 + row);
            let v = f32::from_bits(get(base, g * pitch + item));
            let sx = f32::from_bits(get(base, sums + g * TOKENS + token));
            acc = fma(
                bf(p) * 0.25,
                v,
                fma(f32::from_bits(p & 0xffff0000), sx, acc),
            );
            g += 4;
        }
        let start = lane & !3;
        let b = source_lane(acc, start + 1);
        let c = source_lane(acc, start + 2);
        let d = source_lane(acc, start + 3);
        if lane % 4 == 0 {
            *out.add(token * rows + tile * 16 + row) = ((acc + b) + c) + d;
        }
        item += threads() / 4;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gemv_ordered_1(
    w: *const u32,
    sb: *const u32,
    xp: *const u32,
    gsum: *const u32,
    out: *mut f32,
    rows: u32,
    cols: u32,
    n: u32,
) {
    ordered::<1, 64>(
        w,
        sb,
        xp,
        gsum,
        out,
        rows as usize,
        cols as usize,
        n as usize,
        bx(),
    );
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gemv_ordered_8(
    w: *const u32,
    sb: *const u32,
    xp: *const u32,
    gsum: *const u32,
    out: *mut f32,
    rows: u32,
    cols: u32,
    n: u32,
) {
    ordered::<8, 64>(
        w,
        sb,
        xp,
        gsum,
        out,
        rows as usize,
        cols as usize,
        n as usize,
        bx(),
    );
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn project_four_ordered_1(
    xp: *const u32,
    gsum: *const u32,
    w0: *const u32,
    s0: *const u32,
    y0: *mut f32,
    w1: *const u32,
    s1: *const u32,
    y1: *mut f32,
    w2: *const u32,
    s2: *const u32,
    y2: *mut f32,
    w3: *const u32,
    s3: *const u32,
    y3: *mut f32,
    end0: u32,
    end1: u32,
    end2: u32,
    end3: u32,
    n: u32,
    cols: u32,
) {
    let k = bx() as u32;
    let (w, sb, y, base, end) = if k < end0 {
        (w0, s0, y0, 0, end0)
    } else if k < end1 {
        (w1, s1, y1, end0, end1)
    } else if k < end2 {
        (w2, s2, y2, end1, end2)
    } else {
        (w3, s3, y3, end2, end3)
    };
    ordered::<1, 32>(
        w,
        sb,
        xp,
        gsum,
        y,
        (end - base) as usize * 16,
        cols as usize,
        n as usize,
        (k - base) as usize,
    );
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn project_four_ordered_8(
    xp: *const u32,
    gsum: *const u32,
    w0: *const u32,
    s0: *const u32,
    y0: *mut f32,
    w1: *const u32,
    s1: *const u32,
    y1: *mut f32,
    w2: *const u32,
    s2: *const u32,
    y2: *mut f32,
    w3: *const u32,
    s3: *const u32,
    y3: *mut f32,
    end0: u32,
    end1: u32,
    end2: u32,
    end3: u32,
    n: u32,
    cols: u32,
) {
    let k = bx() as u32;
    let (w, sb, y, base, end) = if k < end0 {
        (w0, s0, y0, 0, end0)
    } else if k < end1 {
        (w1, s1, y1, end0, end1)
    } else if k < end2 {
        (w2, s2, y2, end1, end2)
    } else {
        (w3, s3, y3, end2, end3)
    };
    ordered::<8, 32>(
        w,
        sb,
        xp,
        gsum,
        y,
        (end - base) as usize * 16,
        cols as usize,
        n as usize,
        (k - base) as usize,
    );
}

// The down projection fans each 512-wide row out to 128 output tiles.
// Compute its split representation, exact sums and dynamic scales once.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn prepare_down(x: *const f32, packed: *mut u32) {
    let g = tid() / 4;
    let lane = tid() % 4;
    let p = x.add(bx() * 512 + g * 64 + lane * 2);
    let dst = packed.add(bx() * 528);
    let mut v = [[0f32; 4]; 4];
    let mut peak = 0f32;
    let mut sx = 0f32;
    for j in 0..4 {
        let src = p.add(j * 16).cast::<u32>();
        let [a, b] = load2(src, 0).map(f32::from_bits);
        let [c, d] = load2(src, 4).map(f32::from_bits);
        v[j] = [a, b, c, d];
        sx += (a + b) + (c + d);
        peak = peak.max(a.abs().max(b.abs())).max(c.abs().max(d.abs()));
    }
    for i in [1, 2] {
        sx += shuffle(sx, i);
        peak = peak.max(shuffle(peak, i));
    }
    let scale = if peak > 256. {
        peak * (1. / 16384.)
    } else {
        0.25
    };
    let inv = 1. / scale;
    if lane == 0 {
        *dst.add(512 + 2 * g) = sx.to_bits();
        *dst.add(513 + 2 * g) = scale.to_bits();
    }
    for j in 0..4 {
        let [a, b, c, d] = v[j];
        let [u, w] = parts(a, b, inv);
        let [v, z] = parts(c, d, inv);
        let addr = dst.add((j * 32 + tid()) * 4);
        asm!("st.global.v4.b32 [{}], {{{},{},{},{}}};",in(reg64)addr,
            in(reg32)u,in(reg32)v,in(reg32)w,in(reg32)z,options(nostack));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_down_reuse(
    w: *const u32,
    sb: *const u32,
    x: *const u32,
    ids: *const u32,
    out: *mut f32,
    slots: *const u32,
    tiles: *const u32,
    length: *const u32,
    ws: *const u32,
    sbs: *const u32,
    shared: *const u32,
    y: *mut f32,
    n: u32,
    has_shared: u32,
) {
    let n = n as usize;
    let (w, s, x, y, r) = if has_shared != 0 && by() == n * 8 {
        (ws, sbs, shared, y, Route::shared(n))
    } else if let Some(r) = Route::routed(n, ids, slots, tiles, length) {
        (w, sb, x, out, r)
    } else {
        return;
    };
    let lane = tid() % 32;
    let gid = lane / 4;
    let pair = (lane & 3) * 2;
    let base = (r.expert * 128 + bx()) * 8;
    let id = |t: usize| r.slot(if t < r.count { t } else { 0 });
    let xp = x.add(id(gid) * 528);
    let s0 = x.add(id(pair) * 528 + 512);
    let s1 = x.add(id(pair + 1) * 528 + 512);
    let mut d = [0.; 4];
    let mut g = tid() / 32;
    while g < 8 {
        let a = load4(w, (base + g) * 32 + lane);
        let p = load2(s, (base + g) * 8 + gid);
        let m = load2(s0, g).map(f32::from_bits);
        let b = load2(s1, g).map(f32::from_bits);
        let mut q = [0.; 4];
        for j in 0..4 {
            let x = load4(xp, j * 32 + g * 4 + lane % 4);
            q = dot::<false>(a, x, j, q);
        }
        d = affine(d, q, p, [m[0], b[0]], [m[1], b[1]]);
        g += threads() / 32;
    }
    d = reduce4(d);
    if tid() < 32 {
        for j in 0..2 {
            if pair + j < r.count {
                let dst = y.add(id(pair + j) * 2048 + bx() * 16 + gid);
                *dst = d[j];
                *dst.add(8) = d[j + 2];
            }
        }
    }
}

// Reproduce the eight independent split-K outputs and the consumer's
// left-to-right sum in one CTA. Each warp owns one of the original
// 8 x 4 logical chains, keeping each split in its original order.
#[inline(always)]
unsafe fn ordered_splits<const TOKENS: usize>(
    w: *const u32,
    sb: *const u32,
    xp: *const u32,
    gsum: *const u32,
    out: *mut f32,
    rows: usize,
    cols: usize,
    n: usize,
) {
    let groups = cols / 64;
    if cols % 64 != 0 || groups % 8 != 0 || rows % 16 != 0 || threads() != 32 * 32 || n > TOKENS {
        return;
    }
    let base: u32;
    asm!("{{ .shared .align 16 .b8 partial[{size}]; mov.u32 {base}, partial; }}",
        size=const (16*TOKENS+1)*32*4,base=out(reg32) base,options(nostack));
    let pitch = 16 * TOKENS + 1;
    let lane = tid() % 32;
    let warp = tid() / 32;
    let row = lane / 4;
    let c = lane % 4 * 2;
    let split_width = groups / 8;
    let first = warp / 4 * split_width;
    let end = first + split_width;
    let src = if TOKENS == 1 {
        lane % 4
    } else if row < n {
        lane
    } else {
        lane % 4
    };
    let mut d = [0.; 4];
    let mut g = first + warp % 4;
    while g < end {
        let idx = bx() * groups + g;
        let q = load4(w, idx * 32 + lane);
        let p = load2(sb, idx * 8 + row);
        let s0 = sum(gsum, g, if c < n { c } else { 0 });
        let s1 = if TOKENS == 1 {
            0.
        } else {
            sum(gsum, g, if c + 1 < n { c + 1 } else { 0 })
        };
        let mut a = [0.; 4];
        for j in 0..4 {
            let x = load4(xp, g * 128 + j * 32 + src);
            a = dot::<false>(q, x, j, a);
        }
        d = affine(d, a, p, [s0, s1], [0.25; 2]);
        g += 4;
    }
    for j in 0..2 {
        if c + j < n {
            let idx = warp * pitch + (c + j) * 16 + row;
            put(base, idx, d[j].to_bits());
            put(base, idx + 8, d[j + 2].to_bits());
        }
    }
    asm!("bar.sync 0;", options(nostack));
    let item = tid() / 8;
    if item >= 16 * n {
        return;
    }
    let group = tid() % 8;
    let at = group * 4 * pitch + item;
    let a = f32::from_bits(get(base, at));
    let b = f32::from_bits(get(base, at + pitch));
    let c = f32::from_bits(get(base, at + 2 * pitch));
    let d = f32::from_bits(get(base, at + 3 * pitch));
    let subtotal = ((a + b) + c) + d;
    let mut v = 0.0;
    for i in 0..8 {
        v += source_lane(subtotal, (lane & !7) + i);
    }
    if group == 0 {
        *out.add(item / 16 * rows + bx() * 16 + item % 16) = v;
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn collapse_splits_1(
    w: *const u32,
    sb: *const u32,
    xp: *const u32,
    gsum: *const u32,
    out: *mut f32,
    rows: u32,
    cols: u32,
    n: u32,
) {
    ordered_splits::<1>(
        w,
        sb,
        xp,
        gsum,
        out,
        rows as usize,
        cols as usize,
        n as usize,
    );
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn collapse_splits_8(
    w: *const u32,
    sb: *const u32,
    xp: *const u32,
    gsum: *const u32,
    out: *mut f32,
    rows: u32,
    cols: u32,
    n: u32,
) {
    ordered_splits::<8>(
        w,
        sb,
        xp,
        gsum,
        out,
        rows as usize,
        cols as usize,
        n as usize,
    );
}
