"""Stream layer-zero affine tensors and recorded inputs to the standalone Qwen4 fixture.

Usage: python -B q4_trace.py MODEL TRACE ./q4_reference [OP] [PTX|-] [N] [SHARED] [THREADS] [--gemv=MODE]
TRACE is a safetensors file with FP32 moe_input, project_input, gemv_input and I64 route_indices.
Only tensors for the requested kernel are needed. The layer's routed expert axis is compacted
without changing token order, route order or the selected weights.
Mode split8 also consumes q4_l0_hc.safetensors from TRACE's directory, with streams
[n,4,2048] and the raw attention block injection logits gain[n,4], both FP32.
"""

import json
import math
import struct
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path


class Shard:
    def __init__(self, stream):
        self.stream = stream
        (length,) = struct.unpack("<Q", stream.read(8))
        if not 0 < length <= 100_000_000:
            raise ValueError("invalid safetensors header length")
        self.header = json.loads(stream.read(length))
        self.base = stream.tell()

    def read(self, key, dtype, shape, indices=None):
        info = self.header[key]
        dims = info["shape"]
        start, end = info["data_offsets"]
        size = {"I64": 8, "U32": 4, "BF16": 2, "F32": 4}[dtype]
        if info["dtype"] != dtype or end - start != size * math.prod(dims) or start < 0:
            raise ValueError(f"invalid storage for {key}")
        if indices is None:
            if list(shape) != dims:
                raise ValueError(f"{key} expected {shape}, saw {dims}")
            ranges = [(start, end - start)]
        else:
            if list(shape) != dims[1:] or not all(0 <= i < dims[0] for i in indices):
                raise ValueError(f"invalid rows for {key} with shape {dims}")
            stride = size * math.prod(shape)
            ranges = [(start + i * stride, stride) for i in indices]
        for offset, length in ranges:
            self.stream.seek(self.base + offset)
            data = self.stream.read(length)
            if len(data) != length:
                raise EOFError(key)
            yield data


def stream_inputs(root, trace, op, n, shared, pipe, mode="--gemv=warp4"):
    prefix = "language_model.model.layers.0."
    directory = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    quant = json.loads((root / "config.json").read_text())["quantization_config"]
    with ExitStack() as files:
        inputs = Shard(files.enter_context(trace.open("rb")))
        shards = {}

        def matrix(name, rows, cols, experts=None):
            base = prefix + name
            rule = quant.get(base, quant)
            if (rule["mode"], rule["group_size"], rule["bits"]) != ("affine", 64, 4):
                raise ValueError(f"{base} requires G64 affine INT4")
            for field, dtype, width in [("weight", "U32", cols // 8), ("scales", "BF16", cols // 64),
                                         ("biases", "BF16", cols // 64)]:
                key = base + "." + field
                path = root / directory[key]
                if path not in shards:
                    shards[path] = Shard(files.enter_context(path.open("rb")))
                pipe.writelines(shards[path].read(key, dtype, (rows, width), experts))

        def activation(name, cols):
            pipe.writelines(inputs.read(name, "F32", (cols,), range(n)))

        if op in ("all", "moe_up", "moe_down"):
            ids = []
            for raw in inputs.read("route_indices", "I64", (8,), range(n)):
                row = struct.unpack("<8q", raw)
                if len(set(row)) != 8 or min(row) < 0 or max(row) >= 256:
                    raise ValueError("expected distinct Top-8 expert ids")
                ids.extend(row)
            experts = sorted(set(ids))
            pipe.write(struct.pack(f"<{len(ids)}I", *(experts.index(i) for i in ids)))
            activation("moe_input", 2048)
            for field in ("gate_proj", "up_proj"):
                matrix("mlp.switch_mlp." + field, 512, 2048, experts)
            if shared:
                for field in ("gate_proj", "up_proj"):
                    matrix("mlp.shared_expert." + field, 512, 2048)
            if op != "moe_up":
                matrix("mlp.switch_mlp.down_proj", 2048, 512, experts)
                if shared:
                    matrix("mlp.shared_expert.down_proj", 2048, 512)
        if op in ("all", "gemv"):
            activation("gemv_input", 4096)
            matrix("linear_attn.out_proj", 2048, 4096)
            if mode == "--gemv=split8":
                hc = Shard(files.enter_context(trace.with_name("q4_l0_hc.safetensors").open("rb")))
                pipe.writelines(hc.read("streams", "F32", (4, 2048), range(n)))
                pipe.writelines(hc.read("gain", "F32", (4,), range(n)))
                key = prefix + "mlp_hyper_connection.hc_norm.weight"
                path = root / directory[key]
                if path not in shards:
                    shards[path] = Shard(files.enter_context(path.open("rb")))
                pipe.writelines(shards[path].read(key, "BF16", (8192,)))
        if op in ("all", "project_four"):
            activation("project_input", 2048)
            for name, rows in [("qkv", 8192), ("z", 4096), ("a", 32), ("b", 32)]:
                matrix("linear_attn.in_proj_" + name, rows, 2048)


def main(model, trace, exe, op="all", ptx="-", n="1", shared="0", threads="0", mode="--gemv=warp4"):
    if op not in ("all", "gemv", "project_four", "moe_up", "moe_down") or not 1 <= int(n) <= 8:
        raise ValueError("expected a Qwen4 kernel and 1 to 8 rows")
    if mode not in ("--gemv=warp4", "--gemv=warp8", "--gemv=linear", "--gemv=split8"):
        raise ValueError("unknown GEMV mode")
    if mode != "--gemv=warp4" and op != "gemv":
        raise ValueError("GEMV comparisons require the gemv operation")
    with subprocess.Popen([exe, "--trace", mode, op, ptx, n, shared, threads], stdin=subprocess.PIPE) as proc:
        with proc.stdin as pipe:
            stream_inputs(Path(model), Path(trace), op, int(n), bool(int(shared)), pipe, mode)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
