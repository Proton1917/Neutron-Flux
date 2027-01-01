#!/usr/bin/env python3
"""Cold CUDA forward A/B against one independent standard_reference.py file.

Build with cargo build --release --locked -p flux-cuda --example paged_logits.
Run python3 -B validation/paged_acceptance.py --model MODEL --reference REF \
    --residual-tokens 512 --out .work/paged.json
Each candidate uses the same token IDs and fixed workspace. Zero-based rows,
exclusive chunk ends. The Python self-test needs only NumPy and no device.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np


LIMITS = {"bf16": 0.08, "fp8": 0.15}
GDN = {"int8": ("0", "1"), "bf16": ("1", "0"), "fp32": ("0", "0")}
MARKER = "PAGED_LOGITS "
ENV_KEYS = (
    "CUDA_VISIBLE_DEVICES", "NVIDIA_TF32_OVERRIDE", "CUBLAS_WORKSPACE_CONFIG",
    "NFLUX_CUDA_ATTN_DIAGNOSTIC", "NFLUX_CUDA_DISPATCH", "NFLUX_CUDA_LT_PAD",
    "NFLUX_CUBLAS_MIN_N", "NFLUX_FP4_LT_MIN_N", "NFLUX_FP8_BLK_W8A8",
    "NFLUX_FP8_CUBLAS_MIN_N", "NFLUX_FAST_MOE_F16", "NFLUX_NVFP4_LT_TUNE",
    "NFLUX_NVFP4_MTP_FIXED5",
)


def sha256(path):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
        return digest.hexdigest()


def summarize(got, expected, kv, chunk):
    """Use FP64 reductions on full-vocab rows, as in validation/logits.rs."""
    if (got.shape != expected.shape or got.ndim != 2 or min(got.shape) < 1
            or got.dtype != np.float32 or expected.dtype != np.float32):
        raise ValueError("expected two equal, nonempty FP32 [rows,vocab] arrays")
    mismatches, errors = [], []
    max_abs = 0.
    for i, (a, b) in enumerate(zip(got, expected)):
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"non-finite logits at row {i}")
        if a.argmax() != b.argmax():
            mismatches.append(i)
        target = b.astype(np.float64)
        delta = a - target
        max_abs = max(max_abs, float(np.abs(delta).max()))
        norm2 = np.sum(target * target)
        error2 = np.sum(delta * delta)
        if norm2 == 0 and error2 != 0:
            raise ValueError(f"nonzero output for zero reference at row {i}")
        errors.append(float(np.sqrt(error2 / norm2)) if norm2 else 0.)
    rows = len(errors)
    exact = rows - len(mismatches)
    worst = max(errors)
    limit = LIMITS[kv]
    return {
        "rows": rows, "matching_top1": exact, "mismatches": mismatches,
        "first_mismatch": next(iter(mismatches), None),
        "first_over_limit": next((i for i, x in enumerate(errors) if x >= limit), None),
        "worst_row": errors.index(worst), "max_relative_l2": worst, "max_abs": max_abs,
        "chunk_max_relative_l2": [max(errors[i:i+chunk]) for i in range(0, rows, chunk)],
        "relative_l2": errors,
        "accuracy_pass": exact * 100 >= rows * 95 and worst < limit,
    }


def chunk_difference(chunked, single, kv, chunk):
    # This diagnostic never changes the reference logits or their pass criteria.
    pair = summarize(chunked, single, kv, chunk)
    first = next((i for i, (a, b) in enumerate(zip(chunked, single))
                  if not np.array_equal(a, b)), None)
    return dict(first_different_row=first, matching_top1=pair["matching_top1"],
                first_top1_mismatch=pair["first_mismatch"], worst_row=pair["worst_row"],
                max_relative_l2=pair["max_relative_l2"], max_abs=pair["max_abs"],
                chunk_max_relative_l2=pair["chunk_max_relative_l2"])


def metadata(stdout, stderr, kv, chunk, shape, residual):
    records = [json.loads(s[len(MARKER):]) for s in stdout.splitlines() if s.startswith(MARKER)]
    rows, vocab = shape
    ends = [*range(chunk, rows, chunk), rows]
    if len(records) != 1:
        raise ValueError("missing or ambiguous paged_logits completion record")
    data = records[0]
    if (data["kv"] != kv or data["vocab"] != vocab or data["ends"] != ends
            or data["page_tokens"] not in (32, 64, 128, 256) or data["kv_page_bytes"] <= 0):
        raise ValueError(f"unexpected CUDA layout or incomplete forward: {data}")
    matches = re.findall(r"nflux: kv_residual_tokens=(\d+) kv_residual_bytes=(\d+)", stderr)
    if residual:
        if (len(matches) != 1 or int(matches[0][0]) != min(residual, 4096)
                or int(matches[0][1]) <= 0):
            raise ValueError("residual window not confirmed by engine, check binary and context")
        data["residual_bytes"] = int(matches[0][1])
    elif any(int(t) or int(b) for t, b in matches):
        raise ValueError("unexpected residual window in baseline")
    return data


def run_case(args, ids, expected, kv, gdn, chunk, scratch):
    env = os.environ.copy()
    env.pop("NFLUX_CUDA_ATTN_TRACE_DIR", None)
    env["NFLUX_GDN_BF16"], env["NFLUX_GDN_INT8"] = GDN[gdn]
    env["NFLUX_CUDA_KV_RESIDUAL_TOKENS"] = str(args.residual_tokens)
    single = scratch / "single.f32"
    hashes = []
    case = {"kv": kv, "gdn": gdn, "chunk": chunk, "sha256": hashes, "passed": False}
    for rep in range(args.repeats):
        path = scratch / f"{kv}-{gdn}-{chunk}-{rep}.f32"
        run_env = env.copy()
        if args.trace_dir and rep == 0:
            directory = args.trace_dir / f"{kv}-{gdn}-{chunk}"
            directory.mkdir(parents=True, exist_ok=False)
            run_env["NFLUX_CUDA_ATTN_TRACE_DIR"] = str(directory.resolve())
            case["trace_dir"] = str(directory)
        proc = subprocess.run(
            [args.binary, args.model, kv, str(chunk), path],
            input=json.dumps(ids.tolist()), env=run_env, text=True,
            capture_output=True, timeout=args.timeout,
        )
        if proc.returncode:
            raise RuntimeError(f"paged_logits exited {proc.returncode}: {proc.stderr[-2000:]}")
        info = metadata(proc.stdout, proc.stderr, kv, chunk, expected.shape, args.residual_tokens)
        if args.trace_dir and rep == 0 and not any(directory.iterdir()):
            raise ValueError("empty attention trace, verify the NFLUX_CUDA_ATTN_TRACE build")
        if path.stat().st_size != expected.nbytes:
            raise ValueError("wrong number of FP32 bytes")
        if rep == 0:
            case["engine"] = info
            logits = np.memmap(path, dtype=np.float32, shape=expected.shape, mode="r")
            case.update(summarize(logits, expected, kv, chunk))
            if chunk != args.rows and single.exists():
                full = np.memmap(single, dtype=np.float32, shape=expected.shape, mode="r")
                case["vs_single_call"] = chunk_difference(logits, full, kv, chunk)
                del full
            del logits
        elif info != case["engine"]:
            raise ValueError("engine configuration changed across processes")
        hashes.append(sha256(path))
        if rep == 0 and chunk == args.rows:
            path.rename(single)
        else:
            path.unlink()
    case["deterministic"] = len(set(hashes)) == 1
    case["passed"] = case["accuracy_pass"] and case["deterministic"]
    return case


def self_test():
    def rejects(call, *values):
        try:
            call(*values)
        except ValueError:
            return
        raise RuntimeError("malformed comparison was accepted")

    def check(ok):
        if not ok:
            raise RuntimeError("paged acceptance self-test failed")

    a = np.tile(np.array([100., 99.], np.float32), (20, 1))
    b = a.copy()
    b[8, 0] = 98
    check(summarize(b, a, "bf16", 10)["accuracy_pass"])  # exactly 95%
    comparison = chunk_difference(b, a, "bf16", 8)
    check(comparison["first_different_row"] == 8 and comparison["first_top1_mismatch"] == 8)
    check(comparison["chunk_max_relative_l2"][0] == 0)
    check(chunk_difference(a, a, "bf16", 8)["first_different_row"] is None)
    b[9, 0] = 98
    check(not summarize(b, a, "fp8", 10)["accuracy_pass"])
    x = np.array([[100.], [100.]], np.float32)
    for kv, delta in (("bf16", 8), ("fp8", 15)):
        y = x.copy()
        y[1] += delta
        report = summarize(y, x, kv, 1)
        check(not report["accuracy_pass"] and report["first_over_limit"] == 1)
        check(report["worst_row"] == 1 and report["chunk_max_relative_l2"][0] == 0)
    rejects(summarize, b[:1], a, "bf16", 1)
    rejects(summarize, a, np.zeros_like(a), "fp8", 1)
    b[-1, -1] = np.nan
    rejects(summarize, b, a, "bf16", 1)
    record = MARKER + json.dumps(dict(kv="bf16", vocab=2, ends=[10, 20],
                                     page_tokens=256, kv_page_bytes=1024))
    marker = "nflux: kv_residual_tokens=512 kv_residual_bytes=8192"
    check(metadata(record, marker, "bf16", 10, a.shape, 512)["residual_bytes"] == 8192)
    rejects(metadata, record, "", "bf16", 10, a.shape, 512)
    rejects(metadata, record, "", "bf16", 20, a.shape, 0)
    rejects(metadata, "", "", "bf16", 10, a.shape, 0)
    print("passed: host comparisons and completion checks only")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/paged_logits"))
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rows", type=int, default=512)
    parser.add_argument("--chunks", type=int, nargs="+")
    parser.add_argument("--gdn", nargs="+", choices=GDN, default=["int8", "fp32"])
    parser.add_argument("--residual-tokens", type=int, default=0)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=900, help="seconds per cold process")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not (args.model and args.reference and args.out):
        parser.error("provide --model, --reference and --out")
    if not 1 <= args.rows <= 4096 or args.repeats < 2 or args.timeout <= 0:
        parser.error("require 1..4096 rows, >=2 repeats and a positive timeout")
    if args.residual_tokens < 0 or args.residual_tokens % 32:
        parser.error("--residual-tokens must be a nonnegative multiple of 32")
    chunks = args.chunks or sorted({args.rows, max(1, args.rows // 2)}, reverse=True)
    if any(c < 1 or c > args.rows for c in chunks) or len(set(chunks)) != len(chunks):
        parser.error("chunks must be distinct integers in [1, rows]")
    chunks = sorted(chunks, key=lambda c: c != args.rows)
    if len(set(args.gdn)) != len(args.gdn):
        parser.error("duplicate GDN configuration")
    if args.out.resolve().is_relative_to(args.model.resolve()) or (
            args.trace_dir and args.trace_dir.resolve().is_relative_to(args.model.resolve())):
        parser.error("write reports and traces outside the read-only model directory")
    from safetensors.numpy import load_file

    ref = load_file(str(args.reference))
    ids, expected = ref["input_ids"], ref["logits"]
    if (ids.dtype != np.int64 or ids.shape != (args.rows,)
            or expected.dtype != np.float32 or expected.ndim != 2
            or expected.shape[0] != args.rows or not expected.shape[1]
            or np.any(ids < 0) or np.any(ids >= expected.shape[1]) or not np.isfinite(expected).all()):
        parser.error("expected in-vocabulary I64 input_ids and finite FP32 reference logits")
    report = {
        "model": str(args.model.resolve()), "config_sha256": sha256(args.model / "config.json"),
        "reference": str(args.reference.resolve()), "reference_sha256": sha256(args.reference),
        "binary_sha256": sha256(args.binary), "input_ids": ids.tolist(), "limits": LIMITS,
        "repeats": args.repeats, "residual_tokens": args.residual_tokens,
        "environment": {k: os.environ[k] for k in ENV_KEYS if k in os.environ},
        "cases": [], "passed": False,
        "chunks": chunks, "gdn": args.gdn, "min_top1_percent": 95,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # An interrupted run must never inherit a previous pass or replace its reference.
    try:
        with args.out.open("x") as f:
            json.dump({"passed": False, "cases": []}, f)
    except FileExistsError:
        parser.error("--out must be a new file")
    for gdn in args.gdn:
        for kv in LIMITS:
            with tempfile.TemporaryDirectory(dir=args.out.parent) as case_dir:
                for chunk in chunks:
                    try:
                        result = run_case(args, ids, expected, kv, gdn, chunk, Path(case_dir))
                    except (ValueError, RuntimeError, OSError, KeyError, subprocess.TimeoutExpired) as e:
                        result = dict(kv=kv, gdn=gdn, chunk=chunk, error=str(e), passed=False)
                    report["cases"].append(result)
                    print(json.dumps({k: v for k, v in result.items() if k != "relative_l2"}), flush=True)
                    args.out.write_text(json.dumps(report, indent=2) + "\n")
    report["passed"] = all(case["passed"] for case in report["cases"])
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
