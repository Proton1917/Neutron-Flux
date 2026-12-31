//! Rust device kernels for the CUDA comparison drivers. All pointer arguments
//! refer to device buffers kept alive by the caller until the stream completes.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(unsafe_op_in_unsafe_fn)]
use core::arch::asm;

mod qwen38;
mod qwen4;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { asm!("trap;", options(noreturn)) }
}

macro_rules! reg {
    ($name:ident, $special:literal) => {
        #[inline(always)]
        fn $name() -> usize {
            let r: u32;
            unsafe { asm!(concat!("mov.u32 {}, %", $special, ";"), out(reg32) r, options(nomem,nostack,pure)) };
            r as usize
        }
    };
}
reg!(tid, "tid.x");
reg!(bx, "ctaid.x");
reg!(by, "ctaid.y");
reg!(threads, "ntid.x");

#[inline(always)]
unsafe fn load4(ptr: *const u32, index: usize) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    asm!("ld.global.v4.b32 {{{},{},{},{}}}, [{}];",out(reg32) a,out(reg32) b,out(reg32) c,out(reg32) d,
        in(reg64) ptr.add(index*4),options(pure,readonly,nostack));
    [a, b, c, d]
}

#[inline(always)]
unsafe fn load2(ptr: *const u32, index: usize) -> [u32; 2] {
    let (a, b): (u32, u32);
    asm!("ld.global.v2.b32 {{{},{}}}, [{}];",out(reg32) a,out(reg32) b,
        in(reg64) ptr.add(index*2),options(pure,readonly,nostack));
    [a, b]
}

#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    let r: f32;
    unsafe {
        asm!("fma.rn.f32 {}, {}, {}, {};",out(reg32) r,in(reg32) a,in(reg32) b,in(reg32) c,options(pure,nomem,nostack))
    };
    r
}

#[inline(always)]
fn mma(a: [u32; 4], b: [u32; 2], mut d: [f32; 4]) -> [f32; 4] {
    unsafe {
        asm!("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
              {{{0},{1},{2},{3}}}, {{{4},{5},{6},{7}}}, {{{8},{9}}}, {{{0},{1},{2},{3}}};",
            inout(reg32) d[0],inout(reg32) d[1],inout(reg32) d[2],inout(reg32) d[3],
            in(reg32) a[0],in(reg32) a[1],in(reg32) a[2],in(reg32) a[3],in(reg32) b[0],in(reg32) b[1],
            options(nostack));
    }
    d
}

#[inline(always)]
fn f16_pair(x: f32, y: f32) -> u32 {
    let r: u32;
    unsafe {
        asm!("cvt.rn.f16x2.f32 {}, {}, {};",out(reg32) r,in(reg32) y,in(reg32) x,options(pure,nomem,nostack))
    };
    r
}

#[inline(always)]
fn half(x: u32) -> f32 {
    let r: f32;
    unsafe {
        asm!("cvt.f32.f16 {}, {};",out(reg32) r,in(reg16) x as u16,options(pure,nomem,nostack))
    };
    r
}

#[inline(always)]
fn shuffle(x: f32, mask: u32) -> f32 {
    let r: f32;
    unsafe {
        asm!("shfl.sync.bfly.b32 {}, {}, {}, 31, 0xffffffff;",out(reg32) r,in(reg32) x,in(reg32) mask,options(nostack))
    };
    r
}

// Reduce the exponential to a small residual in base 2. Preserve the extra
// low term of log2(e) before the hardware exponentiation.
#[inline(always)]
fn silu(x: f32) -> f32 {
    let a = fma(x, f32::from_bits(0xbbbb989d), 0.5).clamp(0., 1.);
    let rounded: f32;
    unsafe {
        asm!("fma.rm.f32 {}, {}, 0f437c0000, 0f4b400001;",out(reg32) rounded,in(reg32) a,options(pure,nomem,nostack))
    };
    let k = rounded + f32::from_bits(0xcb40007f);
    let r = fma(
        x,
        f32::from_bits(0xb2a57060),
        fma(x, f32::from_bits(0xbfb8aa3b), -k),
    );
    let e: f32;
    unsafe {
        asm!("ex2.approx.ftz.f32 {}, {};",out(reg32) e,in(reg32) r,options(pure,nomem,nostack))
    };
    x / fma(e, f32::from_bits(rounded.to_bits() << 23), 1.)
}

// Store both matrix fragments before the only cross-warp barrier. A second
// function-local PTX shared allocation after a divergent branch may be cloned
// into two different addresses by LLVM.
#[inline(always)]
unsafe fn store_shared(address: u32, x: [f32; 4]) {
    asm!("st.shared.v4.b32 [{}], {{{},{},{},{}}};",in(reg32) address,
        in(reg32) x[0],in(reg32) x[1],in(reg32) x[2],in(reg32) x[3],options(nostack));
}
#[inline(always)]
unsafe fn add_shared(address: u32, y: &mut [f32; 4]) {
    let (a, b, c, d): (f32, f32, f32, f32);
    asm!("ld.shared.v4.b32 {{{},{},{},{}}}, [{}];",out(reg32) a,out(reg32) b,out(reg32) c,out(reg32) d,
        in(reg32) address,options(nostack));
    y[0] += a;
    y[1] += b;
    y[2] += c;
    y[3] += d;
}
#[inline(always)]
unsafe fn reduce<const DUAL: bool>(mut x: [f32; 4], mut y: [f32; 4]) -> ([f32; 4], [f32; 4]) {
    let base: u32;
    if cfg!(feature = "tight") {
        if threads() > 256 {
            asm!("trap;", options(noreturn));
        }
        asm!("{{ .shared .align 16 .b8 sums[{bytes}]; mov.u32 {base}, sums; }}",bytes=const if DUAL{8192}else{4096},base=out(reg32)base,options(nostack));
    } else if DUAL || cfg!(feature = "striped") {
        if (DUAL && threads() > 512) || threads() > 1024 {
            asm!("trap;", options(noreturn));
        }
        asm!("{{ .shared .align 16 .b8 sums[16384]; mov.u32 {}, sums; }}",out(reg32) base,options(nostack));
    } else {
        if threads() > 512 {
            asm!("trap;", options(noreturn));
        }
        asm!("{{ .shared .align 16 .b8 sums[8192]; mov.u32 {}, sums; }}",out(reg32) base,options(nostack));
    }
    let addr = base + 16 * tid() as u32;
    let stride = 16 * threads() as u32;
    store_shared(addr, x);
    if DUAL {
        store_shared(addr + stride, y);
    }
    asm!("bar.sync 0;", options(nostack));
    if tid() < 32 {
        let mut i = 512;
        while i < stride {
            add_shared(addr + i, &mut x);
            if DUAL {
                add_shared(addr + stride + i, &mut y);
            }
            i += 512;
        }
    }
    (x, y)
}
#[inline(always)]
unsafe fn reduce4(x: [f32; 4]) -> [f32; 4] {
    reduce::<false>(x, [0.; 4]).0
}
