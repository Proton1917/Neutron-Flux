import argparse
from fnmatch import fnmatchcase
import json
from pathlib import Path

import torch
from safetensors import safe_open


def compare_indices(key, reference, actual):
    if key.endswith(".qsa_indices"):
        if reference.shape[0] != actual.shape[0]:
            return None
        matches = sum(
            torch.equal(expected[expected >= 0].sort().values, observed[observed >= 0].sort().values)
            for expected, observed in zip(reference, actual, strict=True)
        )
        return {"matching_tokens": matches, "token_count": reference.shape[0]}
    if key.endswith(".route_indices"):
        if reference.shape != actual.shape:
            return None
        expected = reference.sort(dim=-1).values
        observed = actual.sort(dim=-1).values
        return {
            "matching_routes": int((expected == observed).all(dim=-1).sum()),
            "matching_ordered_routes": int((reference == actual).all(dim=-1).sum()),
            "token_count": reference.shape[0],
        }
    if reference.shape == actual.shape:
        return {"equal": torch.equal(reference, actual)}
    return None


def compare_float(key, reference, actual):
    if reference.shape != actual.shape:
        return None
    reference = reference.float()
    actual = actual.float()
    finite = torch.isfinite(reference) & torch.isfinite(actual)
    stats = {"elements": reference.numel(), "finite_elements": int(finite.sum())}
    if not finite.all() or not reference.numel():
        return stats
    delta = actual - reference
    stats.update(max_abs=float(delta.abs().max()), rms=float(delta.square().mean().sqrt()))
    if key == "logits":
        expected = reference.argmax(dim=-1)
        observed = actual.argmax(dim=-1)
        stats.update(
            matching_top1=int((expected == observed).sum()),
            token_count=reference.shape[0],
            reference_last_top1=int(expected[-1]),
            actual_last_top1=int(observed[-1]),
        )
    return stats


def main():
    parser = argparse.ArgumentParser(description="比较 Qwen4 Safetensors 计算记录")
    parser.add_argument("reference", type=Path)
    parser.add_argument("actual", type=Path)
    parser.add_argument("--keys", nargs="+", default=["*"], help="支持通配符的参考张量名")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with safe_open(args.reference, framework="pt") as reference, safe_open(args.actual, framework="pt") as actual:
        keys = [key for key in reference.keys() if any(fnmatchcase(key, pattern) for pattern in args.keys)]
        if not keys:
            parser.error("选定的张量名在参考记录中为空")
        if not torch.equal(reference.get_tensor("input_ids"), actual.get_tensor("input_ids")):
            parser.error("两份记录的输入 token ID 序列不同")
        missing = sorted(set(keys) - set(actual.keys()))
        if missing:
            parser.error(f"实际记录缺少所选张量 {', '.join(missing)}")

        report = {}
        shape_errors = []
        for key in keys:
            expected = reference.get_tensor(key)
            observed = actual.get_tensor(key)
            compare = compare_float if expected.is_floating_point() else compare_indices
            stats = compare(key, expected, observed)
            if stats is None:
                shape_errors.append(key)
                stats = {"reference_shape": list(expected.shape), "actual_shape": list(observed.shape)}
            report[key] = stats
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return int(bool(shape_errors))


if __name__ == "__main__":
    raise SystemExit(main())
