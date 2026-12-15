use std::{env, path::PathBuf, process::Command};

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=NFLUX_CUDA_ARCH");
    println!("cargo:rerun-if-changed=kernels");
    let cuda = PathBuf::from(env::var_os("CUDA_HOME").unwrap_or_else(|| "/usr/local/cuda".into()));
    let arch = env::var("NFLUX_CUDA_ARCH").unwrap_or_else(|_| "native".into());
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
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
