"""Compare the same nflux build with native CUDA or selected Rust kernels."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

BENCHMARK_ID = "3b3ba19b-a662-4d83-9339-6a365328364b"
METRICS = ("ttft_s", "prefill_tps", "decode_tps", "gpu_s", "decode_gpu_s", "verify_s")


def measure(args, variant, decode, schedule):
    env = os.environ.copy()
    env.pop("NFLUX_RUST_MODULE", None)
    if variant == "rust":
        env["NFLUX_RUST_MODULE"] = str(args.module.resolve(strict=True))
    cmd = [args.nflux, "bench", "--suite", "corpus", "--backend", "cuda",
           "--model", args.model, "--input-file", args.input_file, "--benchmark-id", BENCHMARK_ID,
           "--lengths", ",".join(map(str, schedule)), "--output-tokens", str(args.output_tokens),
           "--context-length", str(args.context), "--chunk-size", str(args.chunk),
           "--kv", "bf16", "--decode", decode]
    result = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        sys.exit(result.stderr[-2000:] or f"nflux exited with {result.returncode}")
    report = json.loads(result.stdout)
    for key, value in (("kv", "bf16"), ("decode", decode), ("context_length", args.context),
                       ("chunk_size", args.chunk)):
        if report[key] != value:
            raise ValueError(f"{variant} used {key}={report[key]}, expected {value}")
    report["kernels"] = sorted({line.split()[-1] for line in result.stderr.splitlines()
                                if line.startswith("nflux:simt ")})
    if variant == "cpp" and report["kernels"]:
        raise ValueError("the control loaded Rust kernels")
    return report


def compare(args, decode):
    lengths = args.lengths
    schedule = lengths * (1 + args.repeats)
    runs = {k: {n: [] for n in lengths} for k in ("cpp", "rust")}
    launches = []
    reference = {}
    for cycle in range(args.rounds):
        variants = ("cpp", "rust") if cycle % 2 == 0 else ("rust", "cpp")
        for variant in variants:
            report = measure(args, variant, decode, schedule)
            for i, (row, length) in enumerate(zip(report["runs"], schedule, strict=True)):
                ids = row["token_ids"]
                if (row["benchmark_id"] != BENCHMARK_ID or row["input"] != length
                        or row["cached"] or row["output"] != args.output_tokens
                        or len(ids) != args.output_tokens):
                    raise ValueError(f"unexpected length or cache state: {variant}, {length}, pass {i}")
                expected = reference.setdefault(length, ids)
                if ids != expected:
                    j = next(k for k, v in enumerate(ids) if v != expected[k])
                    raise ValueError(f"{decode} {variant} {length} pass {i}, token {j}: "
                                     f"{ids[j]} vs {expected[j]}")
                if i >= len(lengths):
                    runs[variant][length].append({k: v for k, v in row.items()
                                                 if k not in ("text", "token_ids", "benchmark_id")})
            launches.append({"variant": variant, "load_s": report["load_s"], "kernels": report["kernels"]})
            print(decode, cycle + 1, variant, report["kernels"], file=sys.stderr, flush=True)
    summary = {}
    for length in lengths:
        summary[length] = {v: {k: median(row[k] for row in groups[length]) for k in METRICS}
                           for v, groups in runs.items()}
        cpp = summary[length]["cpp"]["decode_tps"]
        rust = summary[length]["rust"]["decode_tps"]
        print(f"{decode} input={length} cpp={cpp:.2f} rust={rust:.2f} tok/s ratio={rust/cpp:.4f}",
              file=sys.stderr, flush=True)
    return {"launches": launches, "output_ids": reference, "medians": summary, "samples": runs}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nflux", type=Path, required=True)
    p.add_argument("--module", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--input-file", type=Path, required=True)
    p.add_argument("--lengths", type=lambda x: list(map(int, x.split(","))), default="256,1024")
    p.add_argument("--output-tokens", type=int, default=64)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--decode", nargs="+", choices=("plain", "mtp"), default=["plain", "mtp"])
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--repeats", type=int, default=4)
    args = p.parse_args()
    if (args.rounds < 1 or args.repeats < 1 or args.output_tokens < 2 or min(args.lengths) < 1
            or len(set(args.lengths)) != len(args.lengths)
            or max(args.lengths) + args.output_tokens > args.context):
        p.error("use distinct positive input lengths that fit the context with the requested output")
    result = {decode: compare(args, decode) for decode in args.decode}
    if not any(launch["kernels"] for case in result.values() for launch in case["launches"]):
        raise RuntimeError("no experimental kernel was launched")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
