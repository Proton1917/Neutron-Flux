"""Check the ordered Rust G64 kernels against CUDA on synthetic matrices.

Run python -B q4_shapes.py ./q4_reference path/to/flux.cubin. The CSV contains
one pair of medians per cache state. Blank rotating timings indicate hot-only runs.
"""

import argparse
import csv
import os
import re
import subprocess
import sys


def split_cases():
    # Include one to three, uneven and long runs of G64 groups per split.
    for i, (rows, cols) in enumerate([
        (16, 512), (48, 1024), (272, 1536), (1232, 2048),
        (2064, 2560), (4096, 3072), (1008, 3584), (2048, 4096),
        (1568, 4608), (528, 5120), (3088, 6144), (1872, 7680),
        (4096, 8192), (80, 8704), (1024, 12288), (528, 15872), (2048, 16384),
    ]):
        for n in (1, 2 + i % 6, 8):
            yield "partials", n, rows, cols


def linear_cases(lo, hi):
    # Cover both eligible boundaries at every width. Vary the interior row
    # and batch counts so the kernels also see odd tile counts and short tails.
    if hi <= lo:
        return
    for i, cols in enumerate(range(2048, 4097, 256)):
        interior = lo + 1 + (hi - lo - 1) * (i + 1) // 10
        for tiles, n in ((lo + 1, 1), (lo + 1, 8), (interior, 2 + i % 6), (hi, 1), (hi, 8)):
            yield "linear", n, tiles * 16, cols


def run(exe, module, mode, n, rows, cols):
    name = "collapse_splits" if mode == "partials" else "gemv_ordered"
    entry = f"{name}_{1 if n == 1 else 8}"
    cmd = [exe]
    # Avoid thousands of graph nodes to fill L2 on tiny validation fixtures.
    hot_only = rows * cols < 512 * 1024
    if hot_only:
        cmd.append("--hot-only")
    cmd.extend([f"--gemv={mode}", "gemv", f"{module}:{entry}", str(n), "0", "1024", str(rows), str(cols)])
    p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       env=dict(os.environ, NFLUX_CUDA_DISPATCH="auto"))
    log = p.stdout
    expected = ({"gemv_k16_splitk<8,4,4,true>", "sum_partials"} if mode == "partials"
                else {"prepare_x_k16", "gemv_k16<4,4,false>"})
    dispatch = set(re.findall(r"dispatch=(\S+)", log))
    limits = re.search(r"SMs=(\d+) pair_ctas=(\d+) split2_ctas=(\d+)", log)
    diff = re.search(r"candidate_cpp\[.*?changed=(\d+)/(\d+)\]", log)
    errors = re.findall(r"(?:cpp|candidate)_cpu\[.*?rel_l2=(\S+)", log)
    timings = re.findall(r"cpp_us=([\d.]+).*?candidate_us=([\d.]+).*?speedup=([\d.]+)", log)
    if (p.returncode or dispatch != expected or not limits or not diff
            or tuple(map(int, diff.groups())) != (0, n * rows)
            or len(errors) != 2 or len(timings) != (1 if hot_only else 2)):
        raise RuntimeError(f"failed: {cmd}\n{log}")
    if hot_only:
        timings.append(("", "", ""))
    return tuple(map(int, limits.groups())), [mode, n, rows, cols, *diff.groups(), *errors, *timings[0], *timings[1]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    parser.add_argument("module")
    parser.add_argument("--mode", choices=["partials", "linear", "all"], default="all")
    args = parser.parse_args()
    # Ask the running fixture for this device's dispatch boundaries.
    first = next(split_cases())
    hardware, first_result = run(args.exe, args.module, *first)
    print("SMs, pair_ctas, split2_ctas", *hardware, file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["mode", "n", "rows", "cols", "changed", "elements", "cpp_rel_l2", "rust_rel_l2",
                     "hot_cpp_us", "hot_rust_us", "hot_ratio", "rotating_cpp_us", "rotating_rust_us", "rotating_ratio"])
    for case in (*split_cases(), *linear_cases(*hardware[1:])):
        if args.mode not in ("all", case[0]):
            continue
        if case == first:
            result = first_result
        else:
            current, result = run(args.exe, args.module, *case)
            if current != hardware:
                raise RuntimeError("device dispatch changed during the sweep")
        writer.writerow(result)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
