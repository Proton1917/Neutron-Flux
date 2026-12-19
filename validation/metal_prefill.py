"""Compare Qwen4 Metal prefill paths on identical uncached greedy continuations."""

import argparse
import json
import math
import os
from statistics import median
import subprocess
import sys


BENCHMARK_ID = "3b3ba19b-a662-4d83-9339-6a365328364b"
METRICS = ("ttft_s", "prefill_tps", "decode_tps")
FUSED_MARKER = "nflux:metal-prefill fused"


def run(mode, command):
    env = dict(os.environ, NFLUX_METAL_PREFILL=mode)
    process = subprocess.run(command, env=env, capture_output=True, text=True)
    if process.returncode:
        raise ValueError(f"{mode} {command[1]} failed: {process.stderr.strip()}")
    if command[1] == "bench":
        fused = FUSED_MARKER in process.stderr.splitlines()
        if fused != (mode == "fused"):
            raise ValueError(f"{mode}: unexpected or missing fused prefill marker")
    return json.loads(process.stdout)


def measure(args, mode, expected_tokens):
    # The corpus suite already runs a 32-token warmup. Keep the first pass
    # at each measured length separate from the steady-state samples.
    schedule = args.lengths * (1 + args.repeats)
    report = run(mode, [
        args.nflux, "bench", "--backend", "metal", "--suite", "corpus",
        "--model", args.model, "--input-file", args.input_file, "--benchmark-id", BENCHMARK_ID,
        "--lengths", ",".join(map(str, schedule)), "--output-tokens", str(args.output_tokens),
        "--context-length", str(args.context_length), "--chunk-size", str(args.chunk_size),
        "--kv", args.kv, "--decode", args.decode,
    ])
    for key in ("kv", "decode", "context_length", "chunk_size"):
        if report[key] != getattr(args, key):
            raise ValueError(f"{mode} resolved {key} to {report[key]}, expected {getattr(args, key)}")
    if len(report["runs"]) != len(schedule):
        raise ValueError(f"{mode} returned an unexpected number of measurements")

    samples = {length: [] for length in args.lengths}
    for length, row in zip(schedule, report["runs"]):
        label = f"{mode} input={length} pass={len(samples[length])}"
        if row["benchmark_id"] != BENCHMARK_ID or row["input"] != length or row["cached"] != 0:
            raise ValueError(f"{label}: unexpected corpus, length or cache hit")
        tokens = row["token_ids"]
        if (row["output"] != args.output_tokens or not isinstance(tokens, list)
                or len(tokens) != args.output_tokens or any(type(t) is not int or t < 0 for t in tokens)):
            raise ValueError(f"{label}: invalid output or token IDs")
        reference = expected_tokens.setdefault(length, tokens)
        if tokens != reference:
            i = next(i for i, token in enumerate(tokens) if token != reference[i])
            raise ValueError(f"{label}: token_ids[{i}]={tokens[i]}, first pass={reference[i]}")
        for key in METRICS:
            value = row[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{label}: invalid {key}={value}")
        samples[length].append(row)

    warmup = {n: rows[0]["ttft_s"] for n, rows in samples.items()}
    medians = {n: {k: median(r[k] for r in rows[1:]) for k in METRICS} for n, rows in samples.items()}
    return warmup, medians


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nflux", default="target/release/nflux")
    parser.add_argument("--model", required=True)
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--lengths", default="1024,4096", help="comma-separated input lengths")
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--context-length", type=int, help="default: longest input plus output")
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--decode", choices=("plain", "mtp"), default="plain")
    parser.add_argument("--kv", choices=("bf16", "int8"), default="bf16")
    parser.add_argument("--repeats", type=int, default=5, help="measured passes after one warmup")
    parser.add_argument("--reverse", action="store_true", help="start with fused to check for run-order effects")
    args = parser.parse_args()
    args.lengths = [int(n) for n in args.lengths.split(",")]
    if min(args.lengths) <= 8 or len(set(args.lengths)) != len(args.lengths):
        parser.error("provide distinct input lengths above the 8-row decode path")
    if args.repeats < 1 or args.output_tokens < 2 or not 9 <= args.chunk_size <= 4096:
        parser.error("requires repeats >= 1, output tokens >= 2 and chunk size in 9..4096")
    minimum = max(max(args.lengths) + args.output_tokens, 40)
    if args.context_length is None:
        args.context_length = minimum
    if args.context_length < minimum:
        parser.error("context must fit each input plus output and the 32+8 corpus warmup")
    args.chunk_size = min(args.context_length, args.chunk_size)

    tokens, warmup, medians = {}, {}, {}
    device = None
    order = ("fused", "baseline") if args.reverse else ("baseline", "fused")
    for mode in order:
        info = run(mode, [args.nflux, "inspect", "--model", args.model])
        current = {key: info[key] for key in ("device", "model", "architecture")}
        if current["architecture"] not in ("qwen4_moe", "qwen4_moe_text"):
            raise ValueError("expected a Qwen4 MoE checkpoint")
        if device is not None and current != device:
            raise ValueError("device or checkpoint changed between runs")
        device = current
        warmup[mode], medians[mode] = measure(args, mode, tokens)
    print(json.dumps({**device, "benchmark_id": BENCHMARK_ID, "config": vars(args),
                      "same_token_ids": True, "warmup_ttft_s": warmup, "medians": medians},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError) as error:
        sys.exit(f"Metal prefill validation failed: {error}")
