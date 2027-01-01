#!/usr/bin/env bash
# Run from the repository root. All outputs are new files beneath .work/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .work
out=$(mktemp -d .work/paged.XXXXXXXX)
echo "Results: $out"
case "${1:-cpu}" in
cpu)
    for test in kv_residual decode_plan graph_cache cuda_dispatch cuda_lt_padding; do
        "${CXX:-c++}" -std=c++17 -O2 "validation/$test.cpp" -o "$out/$test"
        "$out/$test"
    done
    python3 -B -m unittest discover -s validation -p 'test_paged*.py' -v
    python3 -B validation/paged_acceptance.py --self-test
    for kv in bf16 fp8; do
        python3 -B validation/paged_reference.py --kv "$kv" --budget 512 --page 256 > "$out/$kv.json"
    done
    python3 -B validation/paged_sweep.py > "$out/sensitivity.csv"
    ;;
device)
    for page in ${PAGES:-32 64 128 256}; do
        nvcc -std=c++17 -O3 -lineinfo -arch="${NFLUX_CUDA_ARCH:-native}" -Xptxas=-v \
            -DNFLUX_CUDA_KV_PAGE_TOKENS="$page" validation/paged_device.cu \
            -lcublas -lcublasLt -o "$out/probe-$page" 2> "$out/ptxas-$page.log" || {
                tail -30 "$out/ptxas-$page.log" >&2
                exit 1
            }
        "$out/probe-$page" | tee "$out/probe-$page.log"
    done
    ;;
model|trace)
    : "${MODEL:?set MODEL to a local read-only checkpoint}"
    export NFLUX_CUDA_LT_PAD=0 NFLUX_NVFP4_LT_TUNE=0 NFLUX_NVFP4_MTP_FIXED5=0
    export NFLUX_CUDA_DISPATCH=auto
    export NFLUX_CUDA_KV_PAGE_TOKENS="${NFLUX_CUDA_KV_PAGE_TOKENS:-256}"
    budget=${BUDGET:-512}
    [[ "$budget" =~ ^[1-9][0-9]*$ ]] && ((budget % 32 == 0)) || { echo "invalid BUDGET" >&2; exit 2; }
    ref_args=()
    if [[ "$1" == trace ]]; then
        export NVCC_PREPEND_FLAGS="-DNFLUX_CUDA_ATTN_TRACE ${NVCC_PREPEND_FLAGS:-}"
        ref_args+=(--trace-dir "$out/reference")
    fi
    cargo build --release --locked -p flux-cuda --example paged_logits
    binary="${CARGO_TARGET_DIR:-target}/release/examples/paged_logits"
    ref="${REFERENCE:-$out/reference.safetensors}"
    if [[ -z "${REFERENCE:-}" ]]; then
        NVIDIA_TF32_OVERRIDE=0 python3 -B validation/standard_reference.py \
            --model "$MODEL" --out "$ref" --strict-fp32 "${ref_args[@]}" \
            --prompt "$(python3 -c 'print("The quick brown fox jumps over the lazy dog. " * 128)')" \
            --prefix-tokens 512
    fi
    failed=0
    for b in 0 "$budget"; do
        extra=()
        if [[ "$1" == trace ]]; then extra+=(--trace-dir "$out/trace-$b"); fi
        # Preserve failures and still measure the other arm. A failed baseline
        # is never reclassified as a pass if the candidate succeeds.
        python3 -B validation/paged_acceptance.py --model "$MODEL" --binary "$binary" \
            --reference "$ref" --out "$out/kv-$b.json" --chunks 512 256 --rows 512 \
            --gdn int8 fp32 --residual-tokens "$b" "${extra[@]}" || failed=1
    done
    exit "$failed"
    ;;
*) echo "usage: bash validation/paged_check.sh [cpu|device|model|trace]" >&2; exit 2 ;;
esac
