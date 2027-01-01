use super::*;

#[inline(always)]
fn dot4(a: [f32; 4], b: [f32; 4]) -> f32 {
    fma(a[0], b[0], a[1] * b[1]) + fma(a[2], b[2], a[3] * b[3])
}

#[inline(always)]
fn pack_i8(x: [f32; 4], inv: f32) -> u32 {
    let mut word = 0;
    for i in 0..4 {
        let q: i32;
        unsafe {
            asm!("cvt.rni.s32.f32 {}, {};",out(reg32) q,in(reg32) (x[i]*inv),options(pure,nomem,nostack))
        };
        word |= ((q.clamp(-127, 127) as u32) & 255) << (i * 8);
    }
    word
}

// One 16-lane group owns one recurrent channel. The decay cannot be
// moved before the int8 scaling without changing FP32 rounding.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q38_gdn_i8(
    states: *const *mut u8,
    qkv: *const f32,
    decay: *const f32,
    beta: *const f32,
    out: *mut f32,
    key_heads: u32,
    value_heads: u32,
    n: u32,
) {
    let row = by();
    let lane = tid() % 16;
    let ch = (bx() * threads() + tid()) / 16;
    let v = value_heads as usize * 128;
    let k = key_heads as usize * 128;
    if row >= n as usize || ch >= v {
        return;
    }
    let layer = *states.add(row);
    let pair = layer.add(ch * 128 + 8 * lane);
    let scale_ptr = layer.add(v * 128).cast::<f32>().add(ch);
    let scale = *scale_ptr;
    let (a, b): (u32, u32);
    asm!("ld.global.cs.v2.b32 {{{},{}}}, [{}];",out(reg32)a,out(reg32)b,in(reg64)pair,options(readonly,nostack));
    let head = ch / 128;
    let idx = row * value_heads as usize + head;
    let d = *decay.add(idx);
    if key_heads == 0 {
        return;
    }
    let repeat = value_heads / key_heads;
    if repeat == 0 {
        return;
    }
    let offset = head / repeat as usize * 128 + lane * 8;
    let qkv = qkv.add(row * (2 * k + v));
    let req = *qkv.add(k * 2 + ch);
    let rate = *beta.add(idx);
    let q0 = load4(qkv.cast(), offset / 4).map(f32::from_bits);
    let q1 = load4(qkv.cast(), offset / 4 + 1).map(f32::from_bits);
    let k0 = load4(qkv.cast(), (offset + k) / 4).map(f32::from_bits);
    let k1 = load4(qkv.cast(), (offset + k) / 4 + 1).map(f32::from_bits);
    let unpack = |v: u32| [0, 8, 16, 24].map(|s| ((v >> s) as i8 as f32 * scale) * d);
    let mut lo = unpack(a);
    let mut hi = unpack(b);
    let mut pred = dot4(lo, k0) + dot4(hi, k1);
    for m in [8, 4, 2, 1] {
        pred += shuffle(pred, m);
    }
    let err = (req - pred) * rate;
    for j in 0..4 {
        lo[j] = fma(k0[j], err, lo[j]);
        hi[j] = fma(k1[j], err, hi[j]);
    }
    let mut y = dot4(lo, q0) + dot4(hi, q1);
    let max4 = |x: [f32; 4]| x[0].abs().max(x[1].abs()).max(x[2].abs().max(x[3].abs()));
    let mut peak = max4(lo).max(max4(hi));
    // Independent reductions can issue while the preceding shuffle retires.
    for m in [8, 4, 2, 1] {
        peak = peak.max(shuffle(peak, m));
        y += shuffle(y, m);
    }
    if lane == 0 {
        *out.add(row * v + ch) = y;
        *scale_ptr = peak * (1.0 / 127.0);
    }
    let inv = if peak > 0.0 { 127.0 / peak } else { 0.0 };
    let a = pack_i8(lo, inv);
    let b = pack_i8(hi, inv);
    asm!("st.global.cs.v2.b32 [{}], {{{},{}}};",in(reg64)pair,in(reg32)a,in(reg32)b,options(nostack));
}

// The E2M1 conversion operates on a byte containing adjacent nibbles.
// These instructions require a Blackwell-capable PTX target.
#[inline(always)]
fn e2m1(x: u8) -> u32 {
    let r: u32;
    unsafe {
        asm!("{{ .reg .b8 lo,hi; mov.b16 {{lo,hi}}, {x}; cvt.rn.f16x2.e2m1x2 {r},lo; }}",
            x=in(reg16) x as u16,r=out(reg32) r,options(pure,nomem,nostack))
    };
    r
}

#[inline(always)]
fn e4m3(x: u16) -> u32 {
    let r: u32;
    unsafe {
        asm!("cvt.rn.f16x2.e4m3x2 {}, {};",out(reg32) r,in(reg16) x,options(pure,nomem,nostack))
    };
    r
}

#[inline(always)]
fn scale_index(row: usize, col: usize, k: usize) -> usize {
    ((row / 128 * (k / 64) + col / 64) * 32 + row % 32) * 16 + (row % 128 / 32) * 4 + col % 64 / 16
}

#[inline(always)]
fn dot8(q: u32, x: [u32; 4]) -> f32 {
    let mut a: u32;
    unsafe {
        asm!("mul.f16x2 {},{},{};",out(reg32) a,in(reg32) e2m1(q as u8),in(reg32) x[0],options(pure,nomem,nostack))
    };
    for j in 1..4 {
        let w = e2m1((q >> (8 * j)) as u8);
        unsafe {
            asm!("fma.rn.f16x2 {0},{1},{2},{0};",inout(reg32) a,in(reg32) w,in(reg32) x[j],options(pure,nomem,nostack))
        };
    }
    half(a) + half(a >> 16)
}

#[inline(always)]
fn ue8(x: u8) -> f32 {
    if x == 0 {
        f32::from_bits(1 << 22)
    } else {
        f32::from_bits((x as u32) << 23)
    }
}

#[inline(always)]
unsafe fn n1<const ROWS: usize, const MX: bool>(
    w: *const u8,
    s: *const u8,
    x: *const u32,
    out: *mut f32,
    rows: usize,
    k: usize,
    scale: f32,
) {
    let first = ((bx() * threads() + tid()) / 32) * ROWS;
    if first >= rows {
        return;
    }
    let lane = tid() % 32;
    let mut acc = [0f32; ROWS];
    let mut col = lane * 32;
    while col < k {
        let a = load4(x, col / 8);
        let b = load4(x, col / 8 + 1);
        let c = load4(x, col / 8 + 2);
        let d = load4(x, col / 8 + 3);
        for t in 0..ROWS {
            let row = first + t;
            if row < rows {
                let v = load4(w.cast(), (row * k + col) / 32);
                let lo = dot8(v[0], a) + dot8(v[1], b);
                let hi = dot8(v[2], c) + dot8(v[3], d);
                acc[t] = if MX {
                    fma(ue8(*s.add((row * k + col) / 32)), lo + hi, acc[t])
                } else {
                    let sc = e4m3(*s.add(scale_index(row, col, k)).cast::<u16>());
                    fma(half(sc), lo, fma(half(sc >> 16), hi, acc[t]))
                };
            }
        }
        col += 1024;
    }
    for t in 0..ROWS {
        let mut sum = acc[t];
        for step in [16, 8, 4, 2, 1] {
            sum += shuffle(sum, step);
        }
        if lane == 0 && first + t < rows {
            *out.add(first + t) = sum * (4.0 * scale);
        }
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q38_fp4_n1(
    w: *const u8,
    s: *const u8,
    x: *const u32,
    out: *mut f32,
    rows: u32,
    k: u32,
    _n: u32,
    scale: f32,
    mx: u32,
) {
    if mx == 0 {
        n1::<2, false>(w, s, x, out, rows as usize, k as usize, scale);
    } else {
        n1::<2, true>(w, s, x, out, rows as usize, k as usize, 1.0);
    }
}

#[inline(always)]
unsafe fn store_tile<const GATE: bool>(
    out: *mut f32,
    rows: usize,
    tile: usize,
    n: usize,
    a: [f32; 4],
    b: [f32; 4],
    scale: f32,
    scale_b: f32,
) {
    let (a, b) = reduce::<GATE>(a, b);
    if tid() >= 32 {
        return;
    }
    let t = (tid() & 3) * 2;
    for i in 0..4 {
        let row = tile * 16 + tid() / 4 + (i / 2) * 8;
        let token = t + i % 2;
        if token < n && row < rows {
            let v = a[i] * scale;
            *out.add(token * rows + row) = if GATE { silu(v) * (b[i] * scale_b) } else { v };
        }
    }
}

#[inline(always)]
unsafe fn fp8<const BLOCK: bool>(
    w: *const u8,
    s: *const f32,
    x: *const u32,
    out: *mut f32,
    rows: usize,
    cols: usize,
    n: usize,
    scale: f32,
    tile: usize,
    cache: u32,
) {
    let lane = tid() % 32;
    let row = tile * 16 + lane / 4;
    let off = 2 * (lane & 3);
    let input_lane = if lane / 4 < n { lane } else { lane & 3 };
    let mut a = [0f32; 4];
    let mut k = tid() / 32 * 128;
    let use_cache = cfg!(feature = "prefetch") && threads() <= 256;
    let warp_base = cache + (tid() / 32 * 2048) as u32;
    while k < cols {
        if use_cache {
            stage(warp_base, w, tile * 16, k, rows, cols);
            wait_panel();
        }
        let mut q = if BLOCK { [0.; 4] } else { a };
        for i in 0..8 {
            let kk = k + 16 * i;
            if kk < cols {
                let packed = load2(x, (kk / 16 * 32 + input_lane) * 2);
                let pair = |r: usize, col: usize| {
                    if use_cache {
                        let sw = (r % 16) * 128 + ((i * 16 + col) ^ ((r & 7) * 16));
                        e4m3(shared_pair(warp_base + sw as u32))
                    } else if r < rows {
                        e4m3(*w.add(r * cols + kk + col).cast::<u16>())
                    } else {
                        0
                    }
                };
                let mat = [
                    pair(row, off),
                    pair(row + 8, off),
                    pair(row, off + 8),
                    pair(row + 8, off + 8),
                ];
                q = mma(mat, packed, q);
            }
        }
        if BLOCK {
            let sc = *s.add(tile / 8 * (cols / 128) + k / 128);
            for j in 0..4 {
                a[j] = fma(sc, q[j], a[j]);
            }
        } else {
            a = q;
        }
        if use_cache {
            asm!("bar.warp.sync 0xffffffff;", options(nostack));
        }
        k += threads() / 32 * 128;
    }
    store_tile::<false>(
        out,
        rows,
        tile,
        n,
        a,
        [0.; 4],
        if BLOCK { 0.25 } else { scale * 0.25 },
        1.,
    );
}

#[inline(always)]
unsafe fn choose_fp8(
    w: *const u8,
    s: *const f32,
    x: *const u32,
    out: *mut f32,
    rows: u32,
    cols: u32,
    n: u32,
    scale: f32,
    tile: usize,
    block: u32,
) {
    let cache = panel();
    if block != 0 {
        fp8::<true>(
            w,
            s,
            x,
            out,
            rows as usize,
            cols as usize,
            n as usize,
            scale,
            tile,
            cache,
        )
    } else {
        fp8::<false>(
            w,
            s,
            x,
            out,
            rows as usize,
            cols as usize,
            n as usize,
            scale,
            tile,
            cache,
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q38_fp8_mma(
    w: *const u8,
    s: *const f32,
    x: *const u32,
    out: *mut f32,
    rows: u32,
    cols: u32,
    n: u32,
    scale: f32,
    block: u32,
) {
    choose_fp8(w, s, x, out, rows, cols, n, scale, bx(), block);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q38_multi_fp8(
    w0: *const u8,
    s0: *const f32,
    w1: *const u8,
    s1: *const f32,
    w2: *const u8,
    s2: *const f32,
    x: *const u32,
    out0: *mut f32,
    out1: *mut f32,
    out2: *mut f32,
    rows0: u32,
    rows1: u32,
    rows2: u32,
    cols: u32,
    n: u32,
    scale0: f32,
    scale1: f32,
    scale2: f32,
    block: u32,
) {
    let end0 = (rows0 as usize + 15) / 16;
    let end1 = end0 + (rows1 as usize + 15) / 16;
    let (w, s, out, rows, scale, tile) = if bx() < end0 {
        (w0, s0, out0, rows0, scale0, bx())
    } else if bx() < end1 {
        (w1, s1, out1, rows1, scale1, bx() - end0)
    } else {
        (w2, s2, out2, rows2, scale2, bx() - end1)
    };
    choose_fp8(w, s, x, out, rows, cols, n, scale, tile, block);
}

#[inline(always)]
unsafe fn fp4<const GATE: bool, const MX: bool>(
    w: *const u8,
    s: *const u8,
    u: *const u8,
    us: *const u8,
    x: *const u32,
    out: *mut f32,
    rows: usize,
    cols: usize,
    n: usize,
    scale: f32,
    uscale: f32,
    cache: u32,
) {
    let lane = tid() % 32;
    let row = bx() * 16 + lane / 4;
    let off = lane & 3;
    let input_lane = if lane / 4 < n { lane } else { off };
    let mut a = [0.; 4];
    let mut b = [0.; 4];
    let mut start = tid() / 32 * 256;
    let use_cache = cfg!(feature = "prefetch") && threads() <= if GATE { 128 } else { 256 };
    let stride = if GATE { 4096 } else { 2048 };
    let warp_base = cache + (tid() / 32 * stride) as u32;
    while start < cols {
        if use_cache {
            stage(warp_base, w, bx() * 16, start / 2, rows, cols / 2);
            if GATE {
                stage(warp_base + 2048, u, bx() * 16, start / 2, rows, cols / 2);
            }
            wait_panel();
        }
        for g in 0..4 {
            let k = start + 64 * g;
            if k >= cols {
                break;
            }
            let scales = |sp: *const u8, r: usize| {
                if r >= rows {
                    [0f32; 4]
                } else if MX {
                    let ptr = sp.add((r * cols + k) / 32);
                    let p = ue8(*ptr) * 0.25;
                    let q = ue8(*ptr.add(1)) * 0.25;
                    [p, p, q, q]
                } else {
                    let v = *sp.add(scale_index(r, k, cols)).cast::<u32>();
                    let p = e4m3(v as u16);
                    let q = e4m3((v >> 16) as u16);
                    [half(p), half(p >> 16), half(q), half(q >> 16)].map(|v| v * 0.25)
                }
            };
            let al = scales(s, row);
            let ah = scales(s, row + 8);
            let bl = if GATE { scales(us, row) } else { [0.; 4] };
            let bh = if GATE { scales(us, row + 8) } else { [0.; 4] };
            let mut q = [0.; 4];
            let mut h = [0.; 4];
            for i in 0..4 {
                let kk = k + 16 * i;
                let x = load2(x, (kk / 16 * 32 + input_lane) * 2);
                let mat = |p: *const u8, base: u32| {
                    let pair = |r: usize, t: usize| {
                        if use_cache {
                            let sw = (r % 16) * 128 + ((g * 32 + i * 8 + t) ^ ((r & 7) * 16));
                            e2m1(shared_byte(base + sw as u32))
                        } else if r < rows {
                            e2m1(*p.add((r * cols + kk) / 2 + t))
                        } else {
                            0
                        }
                    };
                    [
                        pair(row, off),
                        pair(row + 8, off),
                        pair(row, off + 4),
                        pair(row + 8, off + 4),
                    ]
                };
                q = mma(mat(w, warp_base), x, q);
                if GATE {
                    h = mma(mat(u, warp_base + 2048), x, h);
                }
                if !MX || i % 2 == 1 {
                    for v in 0..4 {
                        a[v] = fma(if v < 2 { al[i] } else { ah[i] }, q[v], a[v]);
                        if GATE {
                            b[v] = fma(if v < 2 { bl[i] } else { bh[i] }, h[v], b[v]);
                        }
                    }
                    q = [0.; 4];
                    h = [0.; 4];
                }
            }
        }
        if use_cache {
            asm!("bar.warp.sync 0xffffffff;", options(nostack));
        }
        start += threads() / 32 * 256;
    }
    store_tile::<GATE>(
        out,
        rows,
        bx(),
        n,
        a,
        b,
        if MX { 1. } else { scale },
        if MX { 1. } else { uscale },
    );
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q38_fp4_mma(
    w: *const u8,
    s: *const u8,
    x: *const u32,
    out: *mut f32,
    rows: u32,
    cols: u32,
    n: u32,
    scale: f32,
    mx: u32,
) {
    let cache = panel();
    if mx != 0 {
        fp4::<false, true>(
            w,
            s,
            w,
            s,
            x,
            out,
            rows as usize,
            cols as usize,
            n as usize,
            scale,
            1.,
            cache,
        )
    } else {
        fp4::<false, false>(
            w,
            s,
            w,
            s,
            x,
            out,
            rows as usize,
            cols as usize,
            n as usize,
            scale,
            1.,
            cache,
        )
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q38_gate_fp4(
    w: *const u8,
    s: *const u8,
    u: *const u8,
    us: *const u8,
    x: *const u32,
    out: *mut f32,
    rows: u32,
    cols: u32,
    n: u32,
    scale: f32,
    uscale: f32,
    mx: u32,
) {
    let cache = panel();
    if mx != 0 {
        fp4::<true, true>(
            w,
            s,
            u,
            us,
            x,
            out,
            rows as usize,
            cols as usize,
            n as usize,
            scale,
            uscale,
            cache,
        )
    } else {
        fp4::<true, false>(
            w,
            s,
            u,
            us,
            x,
            out,
            rows as usize,
            cols as usize,
            n as usize,
            scale,
            uscale,
            cache,
        )
    }
}

// Four 16-byte vectors per lane cover a 16 by 128-byte panel. XOR-swizzle
// the column of each vector to separate the eight rows in an MMA fragment.
#[inline(always)]
unsafe fn panel() -> u32 {
    if !cfg!(feature = "prefetch") {
        return 0;
    }
    let base: u32;
    asm!("{{ .shared .align 16 .b8 slab[16384]; mov.u32 {},slab; }}",out(reg32)base,options(nostack));
    base
}

#[inline(always)]
unsafe fn stage(base: u32, data: *const u8, row: usize, start: usize, rows: usize, stride: usize) {
    let lane = tid() % 32;
    for g in 0..4 {
        let i = lane / 8 + g * 4;
        let j = lane % 8;
        let col = start + j * 16;
        let dst = base + (i * 128 + (j ^ (i & 7)) * 16) as u32;
        let valid = row + i < rows && col < stride;
        let src = if valid {
            data.add((row + i) * stride + col)
        } else {
            data
        };
        let used: u32 = if valid { 16 } else { 0 };
        asm!("cp.async.cg.shared.global [{}],[{}],16,{};",in(reg32)dst,in(reg64)src,in(reg32)used,options(nostack));
    }
}

#[inline(always)]
unsafe fn wait_panel() {
    asm!(
        "cp.async.commit_group; cp.async.wait_group 0; bar.warp.sync 0xffffffff;",
        options(nostack)
    );
}

#[inline(always)]
unsafe fn shared_byte(at: u32) -> u8 {
    let x: u32;
    asm!("ld.shared.u8 {},[{}];",out(reg32)x,in(reg32)at,options(readonly,nostack));
    x as u8
}
#[inline(always)]
unsafe fn shared_pair(at: u32) -> u16 {
    let x: u16;
    asm!("ld.shared.u16 {},[{}];",out(reg16)x,in(reg32)at,options(readonly,nostack));
    x
}

// Aligned row-major panels for the standard backend. A warp streams one
// 16 by 256 FP4 or 16 by 128 FP8 panel. Storage is reused for partial
// sums after the block has finished reading the last panel.
#[inline(always)]
unsafe fn aligned_copy(base: u32, w: *const u8, row: usize, k: usize, stride: usize) {
    let lane = tid() % 32;
    let j = lane % 8;
    for i in 0..4 {
        let local = lane / 8 + i * 4;
        let from = w.add((row + local) * stride + k + j * 16);
        let to = base + (local * 128 + (j ^ (local & 7)) * 16) as u32;
        asm!("cp.async.cg.shared.global [{}],[{}],16;",in(reg32)to,in(reg64)from,options(nostack));
    }
}

#[inline(always)]
unsafe fn p4_frag(base: u32, c: usize) -> [u32; 4] {
    let lane = tid() % 32;
    let group = lane / 4;
    let at = base + (group * 128 + ((c * 8 + lane % 4) ^ (group * 16))) as u32;
    [
        e2m1(shared_byte(at)),
        e2m1(shared_byte(at + 1024)),
        e2m1(shared_byte(at + 4)),
        e2m1(shared_byte(at + 1028)),
    ]
}

#[inline(always)]
unsafe fn p8_frag(base: u32, c: usize) -> [u32; 4] {
    let lane = tid() % 32;
    let group = lane / 4;
    let at = base + (group * 128 + ((c * 16 + lane % 4 * 2) ^ (group * 16))) as u32;
    [
        e4m3(shared_pair(at)),
        e4m3(shared_pair(at + 1024)),
        e4m3(shared_pair(at + 8)),
        e4m3(shared_pair(at + 1032)),
    ]
}

#[inline(always)]
fn scale4(v: u32) -> [f32; 4] {
    let lo = e4m3(v as u16);
    let hi = e4m3((v >> 16) as u16);
    [half(lo), half(lo >> 16), half(hi), half(hi >> 16)].map(|a| a * 0.25)
}

#[inline(always)]
unsafe fn fold_panel<const W: usize, const GATE: bool>(
    base: u32,
    out: *mut f32,
    rows: usize,
    tile: usize,
    n: usize,
    mut a: [f32; 4],
    mut b: [f32; 4],
    sa: f32,
    sb: f32,
) {
    let pos = base + 16 * tid() as u32;
    let d = (W * 512) as u32;
    asm!("bar.sync 0;", options(nostack));
    store_shared(pos, a);
    if GATE {
        store_shared(pos + d, b);
    }
    asm!("bar.sync 0;", options(nostack));
    if tid() >= 32 {
        return;
    }
    for i in 1..W {
        add_shared(pos + (i * 512) as u32, &mut a);
        if GATE {
            add_shared(pos + d + (i * 512) as u32, &mut b);
        }
    }
    let t = (tid() & 3) * 2;
    for i in 0..4 {
        let j = t + i % 2;
        if j < n {
            let row = tile * 16 + tid() / 4 + i / 2 * 8;
            let value = a[i] * sa;
            *out.add(j * rows + row) = if GATE {
                silu(value) * (b[i] * sb)
            } else {
                value
            };
        }
    }
}

#[inline(always)]
unsafe fn fast_fp4<const W: usize, const GATE: bool>(
    w: *const u8,
    s: *const u8,
    u: *const u8,
    us: *const u8,
    x: *const u32,
    out: *mut f32,
    rows: usize,
    k: usize,
    n: usize,
    scale: f32,
    uscale: f32,
) {
    if k % 256 != 0 || rows % 16 != 0 || threads() != W * 32 {
        return;
    }
    let base: u32;
    asm!("{{ .shared .align 16 .b8 tile[{num}]; mov.u32 {addr},tile; }}",
        num=const W*if GATE{4096}else{2048},addr=out(reg32)base,options(nostack));
    let warp = tid() / 32;
    let cache = base + (warp * 2048) as u32;
    let cache_b = cache + (W * 2048) as u32;
    let lane = tid() % 32;
    let row = bx() * 16;
    let lo = row + lane / 4;
    let from = if lane / 4 < n { lane } else { lane & 3 };
    let mut a = [0.; 4];
    let mut b = [0.; 4];
    let mut kk = warp * 256;
    while kk < k {
        aligned_copy(cache, w, row, kk / 2, k / 2);
        if GATE {
            aligned_copy(cache_b, u, row, kk / 2, k / 2);
        }
        let sp = scale_index(lo, kk, k);
        let sh = scale_index(lo + 8, kk, k);
        wait_panel();
        for g in 0..4 {
            let l = sp + g * 512;
            let h = sh + g * 512;
            let sl = scale4(*s.add(l).cast::<u32>());
            let su = scale4(*s.add(h).cast::<u32>());
            let tl = if GATE {
                scale4(*us.add(l).cast::<u32>())
            } else {
                [0.; 4]
            };
            let tu = if GATE {
                scale4(*us.add(h).cast::<u32>())
            } else {
                [0.; 4]
            };
            for sub in 0..4 {
                let c = g * 4 + sub;
                let xv = load2(x, ((kk / 16 + c) * 32 + from) * 2);
                let qa = mma(p4_frag(cache, c), xv, [0.; 4]);
                let qb = if GATE {
                    mma(p4_frag(cache_b, c), xv, [0.; 4])
                } else {
                    [0.; 4]
                };
                for j in 0..4 {
                    a[j] = fma(if j < 2 { sl[sub] } else { su[sub] }, qa[j], a[j]);
                    if GATE {
                        b[j] = fma(if j < 2 { tl[sub] } else { tu[sub] }, qb[j], b[j]);
                    }
                }
            }
        }
        asm!("bar.warp.sync 0xffffffff;", options(nostack));
        kk += 256 * W;
    }
    fold_panel::<W, GATE>(base, out, rows, bx(), n, a, b, scale, uscale);
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp4_aligned(
    w: *const u8,
    s: *const u8,
    x: *const u32,
    out: *mut f32,
    rows: u32,
    cols: u32,
    n: u32,
    scale: f32,
    mx: u32,
) {
    if mx == 0 {
        fast_fp4::<8, false>(
            w,
            s,
            w,
            s,
            x,
            out,
            rows as usize,
            cols as usize,
            n as usize,
            scale,
            1.,
        )
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gate_aligned(
    w: *const u8,
    s: *const u8,
    u: *const u8,
    us: *const u8,
    x: *const u32,
    out: *mut f32,
    rows: u32,
    cols: u32,
    n: u32,
    scale: f32,
    uscale: f32,
    mx: u32,
) {
    if mx == 0 {
        fast_fp4::<4, true>(
            w,
            s,
            u,
            us,
            x,
            out,
            rows as usize,
            cols as usize,
            n as usize,
            scale,
            uscale,
        )
    }
}

#[inline(always)]
unsafe fn fast_fp8<const W: usize>(
    w: *const u8,
    x: *const u32,
    out: *mut f32,
    rows: usize,
    k: usize,
    n: usize,
    scale: f32,
    tile: usize,
) {
    if k % 128 != 0 || rows % 16 != 0 || threads() != W * 32 {
        return;
    }
    let base: u32;
    asm!("{{ .shared .align 16 .b8 tile[{num}]; mov.u32 {addr},tile; }}",num=const W*2048,addr=out(reg32)base,options(nostack));
    let cache = base + (tid() / 32 * 2048) as u32;
    let lane = tid() % 32;
    let from = if lane / 4 < n { lane } else { lane & 3 };
    let mut a = [0.; 4];
    let mut kk = tid() / 32 * 128;
    while kk < k {
        aligned_copy(cache, w, tile * 16, kk, k);
        wait_panel();
        for j in 0..8 {
            let xv = load2(x, ((kk / 16 + j) * 32 + from) * 2);
            a = mma(p8_frag(cache, j), xv, a);
        }
        asm!("bar.warp.sync 0xffffffff;", options(nostack));
        kk += 128 * W;
    }
    fold_panel::<W, false>(base, out, rows, tile, n, a, [0.; 4], scale * 0.25, 1.);
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_aligned(
    w: *const u8,
    _s: *const f32,
    x: *const u32,
    out: *mut f32,
    rows: u32,
    cols: u32,
    n: u32,
    scale: f32,
    block: u32,
) {
    if block == 0 {
        fast_fp8::<8>(
            w,
            x,
            out,
            rows as usize,
            cols as usize,
            n as usize,
            scale,
            bx(),
        );
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn multi_aligned(
    w0: *const u8,
    _s0: *const f32,
    w1: *const u8,
    _s1: *const f32,
    w2: *const u8,
    _s2: *const f32,
    x: *const u32,
    out0: *mut f32,
    out1: *mut f32,
    out2: *mut f32,
    rows0: u32,
    rows1: u32,
    rows2: u32,
    cols: u32,
    n: u32,
    scale0: f32,
    scale1: f32,
    scale2: f32,
    block: u32,
) {
    let a = rows0 as usize / 16;
    let b = a + rows1 as usize / 16;
    let (w, out, rows, scale, tile) = if bx() < a {
        (w0, out0, rows0, scale0, bx())
    } else if bx() < b {
        (w1, out1, rows1, scale1, bx() - a)
    } else {
        (w2, out2, rows2, scale2, bx() - b)
    };
    if block == 0 {
        fast_fp8::<4>(
            w,
            x,
            out,
            rows as usize,
            cols as usize,
            n as usize,
            scale,
            tile,
        );
    }
}

// Give each projection four independent warps. Unlike issuing the two
// weight streams from a single warp this halves the live scale vectors
// and partial products. The four-group accumulation order stays unchanged.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gate_siblings(
    g: *const u8,
    gs: *const u8,
    u: *const u8,
    us: *const u8,
    x: *const u32,
    out: *mut f32,
    rows: u32,
    cols: u32,
    n: u32,
    scale: f32,
    uscale: f32,
    mx: u32,
) {
    if mx != 0 || threads() != 256 || cols % 256 != 0 || rows % 16 != 0 {
        return;
    }
    let (rows, cols, n) = (rows as usize, cols as usize, n as usize);
    let base = panel_for_pair();
    let warp = tid() / 32;
    let (w, s) = if warp < 4 { (g, gs) } else { (u, us) };
    let panel = base + (warp * 2048) as u32;
    let lane = tid() % 32;
    let row = bx() * 16;
    let lo = row + lane / 4;
    let src = if lane / 4 < n { lane } else { lane % 4 };
    let mut a = [0.; 4];
    let mut k = warp % 4 * 256;
    while k < cols {
        aligned_copy(panel, w, row, k / 2, cols / 2);
        let sp = scale_index(lo, k, cols);
        let sh = scale_index(lo + 8, k, cols);
        wait_panel();
        for group in 0..4 {
            let low = scale4(*s.add(sp + group * 512).cast::<u32>());
            let high = scale4(*s.add(sh + group * 512).cast::<u32>());
            for j in 0..4 {
                let sub = group * 4 + j;
                let input = load2(x, ((k / 16 + sub) * 32 + src) * 2);
                let q = mma(p4_frag(panel, sub), input, [0.; 4]);
                for i in 0..4 {
                    a[i] = fma(if i < 2 { low[j] } else { high[j] }, q[i], a[i]);
                }
            }
        }
        asm!("bar.warp.sync 0xffffffff;", options(nostack));
        k += 1024;
    }
    asm!("bar.sync 0;", options(nostack));
    store_shared(base + 16 * tid() as u32, a);
    asm!("bar.sync 0;", options(nostack));
    if tid() >= 32 {
        return;
    }
    let pos = base + 16 * tid() as u32;
    let mut b = [0.; 4];
    for i in 1..4 {
        add_shared(pos + 512 * i, &mut a);
    }
    for i in 4..8 {
        add_shared(pos + 512 * i, &mut b);
    }
    let t = (lane % 4) * 2;
    for i in 0..4 {
        if t + i % 2 < n {
            *out.add((t + i % 2) * rows + lo + i / 2 * 8) = silu(a[i] * scale) * (b[i] * uscale);
        }
    }
}

#[inline(always)]
unsafe fn panel_for_pair() -> u32 {
    let base: u32;
    asm!("{{ .shared .align 16 .b8 gate_up[16384]; mov.u32 {},gate_up; }}",out(reg32)base,options(nostack));
    base
}
