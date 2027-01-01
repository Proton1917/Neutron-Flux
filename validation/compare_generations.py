"""Check two nflux corpus reports in run order, including repeated lengths."""

import argparse
import json
from pathlib import Path
import sys


def compare(reference, candidate):
    for key in ("kv", "chunk_size", "context_length"):
        if reference[key] != candidate[key]:
            raise ValueError(f"{key} differs: {reference[key]} vs {candidate[key]}")
    if not reference["runs"] or len(reference["runs"]) != len(candidate["runs"]):
        raise ValueError("expected two nonempty reports with the same schedule")
    rows = []
    for index, (left, right) in enumerate(zip(reference["runs"], candidate["runs"]), 1):
        for key in ("benchmark_id", "input", "output", "cached"):
            if left[key] != right[key]:
                raise ValueError(f"run {index} has different {key}")
        if not left["benchmark_id"] or left["cached"] != 0:
            raise ValueError(f"run {index} needs a benchmark ID and an empty cache")
        a, b = left["token_ids"], right["token_ids"]
        for ids in (a, b):
            if (not isinstance(ids, list) or not ids or len(ids) != left["output"]
                    or any(type(token) is not int or token < 0 for token in ids)):
                raise ValueError(f"run {index} has missing or invalid output IDs")
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        rows.append({
            "run": index, "input": left["input"], "output": len(a),
            "matching": sum(x == y for x, y in zip(a, b)),
            "first_difference": None if first is None else first + 1,
            "different_ids": None if first is None else [a[first], b[first]],
        })
    return {"decode": [reference["decode"], candidate["decode"]],
            "same_token_ids": all(row["first_difference"] is None for row in rows),
            "runs": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        result = compare(json.loads(args.reference.read_text()), json.loads(args.candidate.read_text()))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["same_token_ids"] else 1


if __name__ == "__main__":
    sys.exit(main())
