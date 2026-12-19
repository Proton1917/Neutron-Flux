"""Compare CUDA dispatch policies on one GPU using identical greedy prompts."""

import argparse
import json
import math
import os
from statistics import median
import subprocess
import sys


BENCHMARK_ID = "3b3ba19b-a662-4d83-9339-6a365328364b"
METRICS = ("prefill_tps", "decode_tps", "ttft_s")


def run(mode, command):
    env = dict(os.environ, NFLUX_CUDA_DISPATCH=mode)
    process = subprocess.run(command, env=env, capture_output=True, text=True)
    if process.returncode:
        raise ValueError(f"{mode} {command[1]} failed: {process.stderr.strip()}")
    return json.loads(process.stdout)


def measure(args, mode, expected_tokens):
    # One unscored pass per shape to include graph and algorithm setup only in warmup.
    schedule = args.lengths * (1 + args.repeats)
    report = run(mode, [
        args.nflux, "bench", "--backend", "cuda", "--suite", "corpus",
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
    for index, (length, row) in enumerate(zip(schedule, report["runs"])):
        label = f"{mode} input={length} pass={index // len(args.lengths)}"
        if row["benchmark_id"] != BENCHMARK_ID or row["input"] != length or row["cached"] != 0:
            raise ValueError(f"{label}: unexpected corpus, length or cache hit")
        tokens = row["token_ids"]
        if (row["output"] != args.output_tokens or not isinstance(tokens, list)
                or len(tokens) != args.output_tokens or any(type(t) is not int or t < 0 for t in tokens)):
            raise ValueError(f"{label}: invalid output or token IDs")
        reference = expected_tokens.setdefault(length, tokens)
        if tokens != reference:
            i = next(i for i, token in enumerate(tokens) if token != reference[i])
            raise ValueError(f"{label}: token_ids[{i}]={tokens[i]}, baseline={reference[i]}")
        if index >= len(args.lengths):
            for key in METRICS:
                value = row[key]
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{label}: invalid {key}={value}")
            samples[length].append(row)
    return {length: {key: median(row[key] for row in rows) for key in METRICS}
            for length, rows in samples.items()}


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
    parser.add_argument("--kv", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument("--repeats", type=int, default=5, help="measured passes after one warmup")
    args = parser.parse_args()
    args.lengths = [int(n) for n in args.lengths.split(",")]
    if min(args.lengths) < 1 or len(set(args.lengths)) != len(args.lengths):
        parser.error("provide distinct positive input lengths")
    if args.repeats < 1 or args.output_tokens < 2 or not 1 <= args.chunk_size <= 4096:
        parser.error("requires repeats >= 1, output tokens >= 2 and chunk size in 1..4096")
    minimum = max(max(args.lengths) + args.output_tokens, 40)
    if args.context_length is None:
        args.context_length = minimum
    if args.context_length < minimum:
        parser.error("context must fit each input plus output and the 32+8 corpus warmup")
    args.chunk_size = min(args.context_length, args.chunk_size)

    tokens = {}
    results = {}
    device = None
    for mode in ("baseline", "auto"):
        info = run(mode, [args.nflux, "inspect", "--model", args.model])
        cuda = info["cuda"]
        current = {"device": info["device"], "sm_count": cuda["sm_count"], "l2_bytes": cuda["l2_bytes"]}
        if cuda["dispatch"] != mode or (device is not None and current != device):
            raise ValueError(f"{mode}: unexpected CUDA device or dispatch mode")
        device = current
        results[mode] = measure(args, mode, tokens)
    print(json.dumps({**device,
                      "benchmark_id": BENCHMARK_ID, "config": vars(args), "same_token_ids": True,
                      "medians": results}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError) as error:
        sys.exit(f"CUDA dispatch validation failed: {error}")
