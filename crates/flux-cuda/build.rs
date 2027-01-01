use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

fn toolkit() -> (PathBuf, PathBuf) {
    if let Some(home) = env::var_os("CUDA_HOME").filter(|home| !home.is_empty()) {
        let root = PathBuf::from(home);
        return (root.join("bin/nvcc"), root);
    }
    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            let candidate = dir.join("nvcc");
            let Ok(meta) = candidate.metadata() else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            #[cfg(unix)]
            if std::os::unix::fs::PermissionsExt::mode(&meta.permissions()) & 0o111 == 0 {
                continue;
            }
            // Invoke via the original name so compiler wrappers see argv[0].
            let Ok(resolved) = candidate.canonicalize() else {
                continue;
            };
            if let Some(root) = resolved.parent().and_then(Path::parent) {
                return (candidate, root.to_owned());
            }
        }
    }
    let root = PathBuf::from("/usr/local/cuda");
    (root.join("bin/nvcc"), root)
}

// Keep nvcc in charge of heterogeneous builds and unfamiliar dry-run formats.
fn native_target(plan: &str) -> Option<&str> {
    let mut target = None;
    for line in plan.lines() {
        let Some(command) = line.strip_prefix("#$ ") else {
            if line.contains("native") {
                return None;
            }
            continue;
        };
        let mut words = command.split_whitespace();
        let Some(tool) = words.next() else { continue };
        if !Path::new(tool.trim_matches('"')).ends_with("ptxas") {
            continue;
        }
        let arch = words.find_map(|word| word.strip_prefix("-arch="))?;
        if target.is_some_and(|prev| prev != arch) {
            return None;
        }
        target = Some(arch);
    }
    target
}

fn select_arch(requested: &str, mut probe: impl FnMut(&str) -> Option<String>) -> String {
    let plan = if requested == "native" {
        probe(requested)
    } else {
        None
    };
    let base = plan.as_deref().and_then(native_target).unwrap_or(requested);
    if let Some(sm) = base.strip_prefix("sm_")
        && !sm.is_empty()
        && sm.bytes().all(|b| b.is_ascii_digit())
    {
        let accelerated = format!("{base}a");
        if probe(&accelerated).is_some() {
            return accelerated;
        }
    }
    requested.into()
}

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }
    for key in [
        "CUDA_HOME",
        "PATH",
        "CUDA_VISIBLE_DEVICES",
        "NVIDIA_VISIBLE_DEVICES",
        "NVCC_PREPEND_FLAGS",
        "NVCC_APPEND_FLAGS",
        "NFLUX_CUDA_ARCH",
        "NFLUX_CUDA_KV_PAGE_TOKENS",
    ] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-changed=../../validation/paged_trace.cuh");
    let page_tokens = env::var("NFLUX_CUDA_KV_PAGE_TOKENS").unwrap_or_else(|_| "256".into());
    assert!(
        matches!(page_tokens.as_str(), "32" | "64" | "128" | "256"),
        "NFLUX_CUDA_KV_PAGE_TOKENS 仅支持 32、64、128 或 256"
    );
    let (nvcc, cuda) = toolkit();
    println!("cargo:rerun-if-changed={}", nvcc.display());
    let requested = env::var("NFLUX_CUDA_ARCH").unwrap_or_else(|_| "native".into());
    let arch = select_arch(&requested, |target| {
        let output = Command::new(&nvcc)
            .args([
                "--dryrun",
                &format!("-arch={target}"),
                "-c",
                "kernels/model.cu",
            ])
            .output()
            .ok()?;
        output
            .status
            .success()
            .then(|| String::from_utf8_lossy(&output.stderr).into_owned())
    });
    let output = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let status = Command::new(&nvcc)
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
        .unwrap_or_else(|err| {
            panic!(
                "无法执行 {}，请检查 CUDA_HOME 和 PATH：{err}",
                nvcc.display()
            )
        });
    assert!(status.success(), "CUDA 内核编译失败");
    println!("cargo:rustc-link-search=native={}", output.display());
    for lib in [cuda.join("lib64"), cuda.join("lib")] {
        if lib.join("libcudart.so").is_file() || lib.join("libcublas.so").is_file() {
            println!("cargo:rustc-link-search=native={}", lib.display());
        }
    }
    println!("cargo:rustc-link-lib=static=nflux_cuda");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
