#!/usr/bin/env bash
# Build device code with the same GPU target for core and the test crate.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${1:-"$root/.work/simt"}
mkdir -p "$out/tmp"
out=$(cd "$out" && pwd)
export TMPDIR="$out/tmp" CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$out/target}"
export RUSTUP_TOOLCHAIN="${NFLUX_SIMT_TOOLCHAIN:-nightly-2026-12-31}"
nvcc=${CUDA_HOME:+$CUDA_HOME/bin/}nvcc
ptxas=${CUDA_HOME:+$CUDA_HOME/bin/}ptxas
arch=${NFLUX_CUDA_ARCH:-native}
if [[ $arch == native ]]; then
    plan=$("$nvcc" --dryrun -arch=native -c "$here/reference.cu" 2>&1)
    arch=$(awk '/ptxas/ { for (i=1; i<=NF; i++) if ($i ~ /^-arch=sm_/) print substr($i,7) }' <<< "$plan" | sort -u)
fi
if [[ ! $arch =~ ^sm_[0-9]+[af]?$ ]]; then
    echo "Select one GPU with CUDA_VISIBLE_DEVICES or set NFLUX_CUDA_ARCH." >&2
    exit 1
fi
supported=$(rustc --print target-cpus --target=nvptx64-nvidia-cuda | awk '{print $1}')
if [[ $arch =~ ^sm_[0-9]+$ ]] && grep -qx "${arch}a" <<< "$supported" &&
    "$nvcc" --dryrun -arch="${arch}a" -c "$here/reference.cu" >/dev/null 2>&1; then
    arch="${arch}a"
fi
if ! grep -qx "$arch" <<< "$supported"; then
    echo "The selected Rust compiler does not support $arch." >&2
    exit 1
fi
export RUSTFLAGS="-Ctarget-cpu=$arch"
features=${NFLUX_SIMT_FEATURES:-tight,prefetch}
cargo rustc --manifest-path "$here/simt/Cargo.toml" -Z build-std=core --release --locked \
    --target=nvptx64-nvidia-cuda --features "$features" -- --emit="asm=$out/flux.ptx"
"$ptxas" -O3 -arch="$arch" "$out/flux.ptx" -o "$out/flux.cubin"
printf 'Rust SIMT %s (%s) %s\n' "$arch" "$features" "$out/flux.cubin"
