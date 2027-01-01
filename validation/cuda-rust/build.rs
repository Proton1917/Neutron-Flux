use std::{env, path::PathBuf, process::Command};

fn main() {
    let cuda = PathBuf::from(
        env::var_os("CUDA_HOME").expect("set CUDA_HOME to a CUDA Toolkit with tileiras"),
    );
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let kernels = "../../crates/flux-cuda/kernels";
    let arch = env::var("NFLUX_CUDA_ARCH").unwrap_or_else(|_| "native".into());
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=NFLUX_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_VISIBLE_DEVICES");
    println!("cargo:rerun-if-changed={kernels}");
    println!("cargo:rerun-if-changed=reference.cu");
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
        .args(["-I", kernels, "reference.cu", "-o"])
        .arg(out.join("libflux_reference.a"))
        .status()
        .expect("cannot start nvcc");
    assert!(
        status.success(),
        "nvcc failed to build the Flux reference kernels"
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    for lib in ["lib64", "lib"] {
        println!(
            "cargo:rustc-link-search=native={}",
            cuda.join(lib).display()
        );
    }
    println!("cargo:rustc-link-lib=static=flux_reference");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
