"""Compare CUDA dispatch policies on one GPU using identical greedy prompts."""

import argparse
import json
import math
import os
import re
from statistics import median
import subprocess
import sys


BENCHMARK_ID = "3b3ba19b-a662-4d83-9339-6a365328364b"
METRICS = ("prefill_tps", "decode_tps", "ttft_s")
EXPERIMENTS = {
    "dispatch": ("baseline", "auto"),
    "kv-residual": ("baseline", "compensated"),
    "replay": ("first", "second", "third", "fourth"),
    "lt-pad": ("baseline", "padded"),
    "nvfp4-lt": ("baseline", "tuned"),
    "nvfp4-mtp": ("baseline", "fixed5"),
}
LT_PREFIX = "nflux:nvfp4-lt "
FIXED5_MARKER = "nflux:nvfp4-mtp fixed5"


def run(mode, env, command):
    process = subprocess.run(command, env=env, capture_output=True, text=True)
    if process.returncode:
        raise ValueError(f"{mode} {command[1]} failed: {process.stderr.strip()}")
    return json.loads(process.stdout), process.stderr.splitlines()


def experiment_log(mode, lines):
    # Check actual execution, including when testing against an older nflux binary.
    if (FIXED5_MARKER in lines) != (mode == "fixed5"):
        raise ValueError(f"{mode}: unexpected or missing NVFP4 fixed5 marker")
    trials = [json.loads(line[len(LT_PREFIX):]) for line in lines if line.startswith(LT_PREFIX)]
    if mode != "tuned":
        if trials:
            raise ValueError(f"{mode}: unexpected NVFP4 Lt tuning")
        return []
    for trial in trials:
        if (any(type(trial[key]) is not int for key in ("m", "n", "k", "candidates", "measured", "selected"))
                or min(trial["m"], trial["n"], trial["k"]) <= 0
                or not 0 <= trial["measured"] <= trial["candidates"]
                or not 0 <= trial["selected"] < trial["candidates"]):
            raise ValueError(f"invalid NVFP4 Lt trial: {trial}")
    if not any(t["n"] >= 512 and t["measured"] >= 2 for t in trials):
        raise ValueError("NVFP4 Lt did not time at least two candidates for a prefill shape (n >= 512)")
    return trials


def mtp_metrics(row, mode, label):
    drafted, accepted, rounds = row["drafted"], row["accepted"], row["rounds"]
    if (any(type(n) is not int for n in (drafted, accepted, rounds)) or rounds <= 0
            or not 0 <= accepted <= drafted <= rounds * (5 if mode == "fixed5" else 7)
            or (mode == "fixed5" and drafted < 5)
            or not math.isclose(row["tokens_per_round"], 1 + accepted / rounds)):
        raise ValueError(f"{label}: inconsistent MTP counters")
    row["drafted_per_round"] = drafted / rounds
    # Confidence filtering can suppress all proposals. In that case the rate is undefined.
    row["acceptance_rate"] = accepted / drafted if drafted else None


def measure(args, mode, env, expected_tokens):
    # One unscored pass per shape to include graph and algorithm setup only in warmup.
    schedule = args.lengths * (1 + args.repeats)
    report, lines = run(mode, env, [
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

    trials = experiment_log(mode, lines)
    padded = {int(line.removeprefix("nflux:lt-pad ")) for line in lines if line.startswith("nflux:lt-pad ")}
    expected = set(args.lengths) if mode == "padded" else set()
    if padded != expected:
        raise ValueError(f"{mode}: Lt padding ran for {sorted(padded)}, expected {sorted(expected)}")
    if args.experiment == "kv-residual":
        budget = report["memory_budget"]
        matches = [re.fullmatch(r"nflux: kv_residual_tokens=(\d+) kv_residual_bytes=(\d+)", line)
                   for line in lines if line.startswith("nflux: kv_residual_tokens=")]
        if mode == "compensated":
            if (len(matches) != 1 or not matches[0]
                    or int(matches[0][1]) != min(args.context_length, args.residual_tokens)
                    or int(matches[0][2]) <= 0):
                raise ValueError("missing or incorrect KV residual allocation")
        elif matches:
            raise ValueError("unexpected KV residual in baseline")
        args.memory[mode] = {**budget, "residual_bytes": int(matches[0][2]) if matches else 0}
    metrics = METRICS
    if args.experiment == "kv-residual":
        metrics += ("cuda_bytes", "p95_token_ms")
    if args.experiment == "nvfp4-mtp":
        metrics += ("drafted_per_round", "acceptance_rate", "tokens_per_round",
                    "draft_s", "verify_s", "commit_s")
    warmup = {}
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
        if args.experiment == "nvfp4-mtp":
            mtp_metrics(row, mode, label)
        for key in metrics:
            value = row[key]
            if key == "acceptance_rate" and value is None:
                continue
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or value < 0 or (key in METRICS and value == 0)):
                raise ValueError(f"{label}: invalid {key}={value}")
        if index < len(args.lengths):
            warmup[length] = row["ttft_s"]
        else:
            samples[length].append(row)
    medians = {}
    for length, rows in samples.items():
        medians[length] = {}
        for key in metrics:
            values = [r[key] for r in rows if r[key] is not None]
            medians[length][key] = median(values) if values else None
    return medians, warmup, trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nflux", default="target/release/nflux")
    parser.add_argument("--model", required=True)
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="dispatch")
    parser.add_argument("--lengths", default="1024,4096", help="comma-separated input lengths")
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--context-length", type=int, help="default: longest input plus output")
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--decode", choices=("plain", "mtp"), default="plain")
    parser.add_argument("--kv", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument("--repeats", type=int, default=5, help="measured passes after one warmup")
    parser.add_argument("--residual-tokens", type=int, default=512, help="protected prefix for kv-residual")
    args = parser.parse_args()
    if args.experiment == "kv-residual":
        if args.residual_tokens <= 0 or args.residual_tokens % 32:
            parser.error("residual-tokens must be a positive multiple of 32")
        args.memory = {}
    args.lengths = [int(n) for n in args.lengths.split(",")]
    if min(args.lengths) < 1 or len(set(args.lengths)) != len(args.lengths):
        parser.error("provide distinct positive input lengths")
    if args.repeats < 1 or args.output_tokens < 2 or not 1 <= args.chunk_size <= 4096:
        parser.error("requires repeats >= 1, output tokens >= 2 and chunk size in 1..4096")
    if args.experiment == "lt-pad":
        if any(n > args.chunk_size or not 16 <= n < 128 or n % 16 == 0 or (-n % 16) * 8 > n
               for n in args.lengths):
            parser.error("lt-pad requires eligible single-chunk lengths such as 31,47,63,95,127")
    if args.experiment == "nvfp4-lt":
        if args.chunk_size % 16 or any(min(n, args.chunk_size) < 512 or min(n, args.chunk_size) % 16
                                       for n in args.lengths):
            parser.error("nvfp4-lt requires chunk size and first prefill blocks >= 512 and divisible by 16")
    if args.experiment == "nvfp4-mtp" and (args.decode != "mtp" or args.output_tokens < 8):
        parser.error("nvfp4-mtp requires --decode mtp and at least 8 output tokens")
    minimum = max(max(args.lengths) + args.output_tokens, 40)
    if args.context_length is None:
        args.context_length = minimum
    if args.context_length < minimum:
        parser.error("context must fit each input plus output and the 32+8 corpus warmup")
    args.chunk_size = min(args.context_length, args.chunk_size)
    if args.experiment == "nvfp4-lt":
        # Keep the chunk aligned if a shorter context caps the requested size.
        # The first block still covers the input. Any tail can use the default kernel.
        args.chunk_size -= args.chunk_size % 16

    tokens = {}
    results = {}
    warmup = {}
    diagnostics = {}
    device = None
    for mode in EXPERIMENTS[args.experiment]:
        dispatch = mode if args.experiment == "dispatch" else "auto"
        env = dict(os.environ, NFLUX_CUDA_DISPATCH=dispatch,
                   NFLUX_CUDA_LT_PAD="1" if mode == "padded" else "0",
                   NFLUX_NVFP4_LT_TUNE="1" if mode == "tuned" else "0",
                   NFLUX_NVFP4_MTP_FIXED5="1" if mode == "fixed5" else "0")
        if args.experiment == "kv-residual":
            env["NFLUX_CUDA_KV_RESIDUAL_TOKENS"] = str(args.residual_tokens if mode == "compensated" else 0)
            env["NFLUX_CUDA_ATTN_DIAGNOSTIC"] = "0"
            env.pop("NFLUX_CUDA_ATTN_TRACE_DIR", None)
        info, _ = run(mode, env, [args.nflux, "inspect", "--model", args.model])
        cuda = info["cuda"]
        current = {"device": info["device"], "sm_count": cuda["sm_count"], "l2_bytes": cuda["l2_bytes"]}
        if cuda["dispatch"] != dispatch or (device is not None and current != device):
            raise ValueError(f"{mode}: unexpected CUDA device or dispatch mode")
        device = current
        results[mode], warmup[mode], trials = measure(args, mode, env, tokens)
        if trials:
            diagnostics["lt_trials"] = trials
    if args.experiment == "kv-residual":
        before, after = args.memory["baseline"], args.memory["compensated"]
        if (before["page_bytes"] != after["page_bytes"] or before["page_tokens"] != after["page_tokens"]
                or after["session_base_bytes"] - before["session_base_bytes"] != after["residual_bytes"]):
            raise ValueError("KV residual accounting mismatch")
        diagnostics["memory_budget"] = vars(args).pop("memory")
    print(json.dumps({**device,
                      "benchmark_id": BENCHMARK_ID, "config": vars(args), "same_token_ids": True,
                      "medians": results, "warmup_ttft_s": warmup, **diagnostics},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError) as error:
        sys.exit(f"CUDA dispatch validation failed: {error}")
