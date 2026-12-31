use std::{env, path::PathBuf, process::Command};

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=NFLUX_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=NFLUX_CUDA_KV_PAGE_TOKENS");
    println!("cargo:rerun-if-changed=kernels");
    let page_tokens = env::var("NFLUX_CUDA_KV_PAGE_TOKENS").unwrap_or_else(|_| "256".into());
    assert!(
        matches!(page_tokens.as_str(), "32" | "64" | "128" | "256"),
        "NFLUX_CUDA_KV_PAGE_TOKENS 仅支持 32、64、128 或 256"
    );
    let cuda = PathBuf::from(env::var_os("CUDA_HOME").unwrap_or_else(|| "/usr/local/cuda".into()));
    let raw_arch = env::var("NFLUX_CUDA_ARCH").unwrap_or_else(|_| "native".into());
    // Blackwell sm_120 / Hopper sm_90 / B200 sm_100 在 native 下自动升级至架构加速后缀 (a)，
    // 确保持续解锁硬件 cvt.rn.f16x2.e2m1x2、PDL 及 FP4/FP8 Tensor Core 指令。
    let detected = if raw_arch == "native" {
        Command::new("nvidia-smi")
            .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.lines().next().map(|l| l.trim().to_owned()))
    } else {
        None
    };
    let arch = match (raw_arch.as_str(), detected.as_deref()) {
        ("sm_120", _) | ("native", Some("12.0")) => "sm_120a".to_owned(),
        ("sm_100", _) | ("native", Some("10.0")) => "sm_100a".to_owned(),
        ("sm_90", _) | ("native", Some("9.0")) => "sm_90a".to_owned(),
        _ => raw_arch,
    };
    let output = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let status = Command::new(cuda.join("bin/nvcc"))
        .args([
            "-std=c++17",
            "-O3",
            "-lineinfo",
            "-Xcompiler",
            "-fPIC",
            "--lib",
        ])
        .arg(format!("-arch={arch}"))
        .arg(format!("-DNFLUX_CUDA_KV_PAGE_TOKENS={page_tokens}"))
        .arg("kernels/model.cu")
        .arg("-o")
        .arg(output.join("libnflux_cuda.a"))
        .status()
        .expect("请检查 CUDA_HOME 和 nvcc");
    assert!(status.success(), "CUDA 内核编译失败");
    println!("cargo:rustc-link-search=native={}", output.display());
    println!(
        "cargo:rustc-link-search=native={}",
        cuda.join("lib64").display()
    );
    println!("cargo:rustc-link-lib=static=nflux_cuda");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
