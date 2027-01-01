"""Stream Qwen3.8 NVFP4 and per-tensor FP8 from complete indexed shards.

python -B q38_trace.py MODEL ./q38_reference --layer 63 --banks auto --chain 8
python -B q38_trace.py MODEL ./q38_reference --layer 0 --op fp4_mma --activation gate_up.f32 --activation-format gate-up
python -B q38_trace.py MODEL ./q38_reference --layer 3 --op fp8_mma --activation context_gate.f32 --activation-format context-gate

python -B q38_trace.py MODEL ./q38_reference --layer 0 --op multi_fp8 --n 2,4,8 --activation inputnorm.f32 --entry multi_aligned --threads 128 --ptx flux.cubin --banks auto

For multi_fp8, linear attention projects the same input into QKV and Z. Full
attention projects into Q, K and V. Supply the layer's FP32 input RMSNorm output
and repeat with --banks 1 for a hot-weight comparison. Use --inspect to check
the selected tensors and scales without initializing CUDA.

The optional activation is contiguous little-endian FP32 [tokens, K] for the
specified layer and projection. Paired files store all gate then all up rows,
or all context then all gate rows. The fixture applies the deployment kernels
before packing. Without a recording, only the weights come from the checkpoint.
"""

import argparse
import json
import math
from pathlib import Path
import struct
import subprocess
from contextlib import ExitStack

OPS = ("fp4_n1", "fp4_mma", "gate_fp4", "fp8_mma", "multi_fp8")
FORMATS = ("direct", "gate-up", "context-gate")


class Shard:
    def __init__(self, path, stack):
        if path.suffix != ".safetensors" or path.resolve().suffix != ".safetensors":
            raise ValueError(f"Only complete safetensors files are supported: {path}")
        self.file = stack.enter_context(path.open("rb"))
        size = path.stat().st_size
        length, = struct.unpack("<Q", self.file.read(8))
        if not 0 < length <= min(100_000_000, size - 8):
            raise ValueError(f"Invalid header: {path}")
        self.header = json.loads(self.file.read(length))
        self.base = 8 + length
        end = 0
        for begin, stop in sorted(v["data_offsets"] for k, v in self.header.items() if k != "__metadata__"):
            if begin != end or stop < begin:
                raise ValueError(f"Invalid tensor offsets in {path}")
            end = stop
        if end + self.base != size:
            raise ValueError(f"Incomplete shard: {path}")

    def tensor(self, key, dtype, shape):
        info = self.header[key]
        start, end = info["data_offsets"]
        unit = {"U8": 1, "F8_E4M3": 1, "F32": 4, "BF16": 2, "F16": 2}[dtype]
        if info["dtype"] != dtype or info["shape"] != list(shape) or end - start != unit * math.prod(shape):
            raise ValueError(f"Unexpected tensor format for {key}: {info}")
        return self.file, self.base + start, end - start


def read_range(source, output):
    file, offset, length = source
    file.seek(offset)
    while length:
        data = file.read(min(length, 1 << 20))
        if not data:
            raise EOFError(file.name)
        output.write(data)
        length -= len(data)


def shape(config, op, name, linear=False):
    hidden, ff = config["hidden_size"], config["intermediate_size"]
    if op in ("fp4_mma", "fp4_n1"):
        key = "down_proj" if op == "fp4_mma" else name
        return [(f"mlp.{key}", hidden, ff) if key == "down_proj" else (f"mlp.{key}", ff, hidden)]
    if op == "gate_fp4":
        return [("mlp.gate_proj", ff, hidden), ("mlp.up_proj", ff, hidden)]
    if op == "multi_fp8" and linear:
        key = config["linear_num_key_heads"] * config["linear_key_head_dim"]
        value = config["linear_num_value_heads"] * config["linear_value_head_dim"]
        return [("linear_attn.in_proj_qkv", 2 * key + value, hidden),
                ("linear_attn.in_proj_z", value, hidden)]
    heads = config["num_attention_heads"] * config["head_dim"]
    kv = config["num_key_value_heads"] * config["head_dim"]
    if op == "fp8_mma":
        return [("self_attn.o_proj", hidden, heads)]
    q = heads * (2 if config.get("attn_output_gate", True) else 1)
    return [("self_attn.q_proj", q, hidden), ("self_attn.k_proj", kv, hidden), ("self_attn.v_proj", kv, hidden)]


def fields(stem, nv, index):
    if nv:
        return [stem + s for s in (".weight", ".weight_scale", ".weight_scale_2")]
    inv = stem + ".weight_scale_inv"
    return [stem + ".weight", inv if inv in index else stem + ".weight_scale"]


def projection(store, index, stem, rows, cols, bits):
    nv = bits == 4
    keys = fields(stem, nv, index)
    weights = store(keys[0]).tensor(keys[0], "U8" if nv else "F8_E4M3", (rows, cols // 2 if nv else cols))
    tensors = [weights]
    if nv:
        tensors.append(store(keys[1]).tensor(keys[1], "F8_E4M3", (rows, cols // 16)))
    key = keys[-1]
    shard = store(key)
    dtype, dims = shard.header[key]["dtype"], shard.header[key]["shape"]
    if math.prod(dims) != 1 or dtype not in (("F32", "BF16") if nv else ("F32", "BF16", "F16")):
        raise ValueError(f"Invalid global scale for {stem}")
    file, offset, size = shard.tensor(key, dtype, dims)
    file.seek(offset)
    raw = file.read(size)
    if dtype == "BF16":
        raw = b"\0\0" + raw
    scale, = struct.unpack("<e" if dtype == "F16" else "<f", raw)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid scale in {key}")
    return struct.pack("<IIIf", rows, cols, bits, scale), tensors, scale


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("model", type=Path)
    parser.add_argument("exe")
    parser.add_argument("--layer", type=int)
    parser.add_argument("--op", default=",".join(OPS))
    parser.add_argument("--n", default="1,2,4,8")
    parser.add_argument("--n1-projection", choices=("gate_proj", "up_proj", "down_proj"), default="gate_proj")
    parser.add_argument("--activation", type=Path)
    parser.add_argument("--activation-format", choices=FORMATS, default="direct")
    parser.add_argument("--inspect", action="store_true")
    args, extra = parser.parse_known_args()
    if any(opt in extra for opt in ["--trace", "--rows", "--rows1", "--rows2", "--cols", "--mx", "--blockwise"]):
        parser.error("Shape and quantization are determined by the checkpoint")
    ops = args.op.split(",")
    ns = [int(x) for x in args.n.split(",")]
    if not set(ops) <= set(OPS) or not ns or not 1 <= min(ns) <= max(ns) <= 8:
        parser.error("Expected projection names and 1 to 8 input rows")
    if args.activation and (len(ops) != 1 or args.layer is None):
        parser.error("A recording must target one explicit layer and projection")
    paired = {"gate-up": "fp4_mma", "context-gate": "fp8_mma"}
    if args.activation_format in paired and (not args.activation or ops != [paired[args.activation_format]]):
        parser.error("Activation pair does not match the requested projection")
    root = args.model
    config = json.loads((root / "config.json").read_text())
    cfg = config.get("text_config", config)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    if cfg["model_type"] not in ("qwen3_5_text", "qwen3_5", "qwen3_8_text", "qwen3_8"):
        parser.error("Expected a Qwen3.8 hybrid checkpoint")
    kinds = cfg.get("layer_types")
    if args.layer is not None and not 0 <= args.layer < cfg["num_hidden_layers"]:
        parser.error("Layer index outside checkpoint")
    layers = [args.layer] if args.layer is not None else range(cfg["num_hidden_layers"])
    for layer in layers:
        prefix = f"model.language_model.layers.{layer}."
        linear = (kinds[layer] == "linear_attention" if kinds
                  else prefix + "linear_attn.in_proj_qkv.weight" in index)
        plan = [(op, 8 if "fp8" in op else 4, shape(cfg, op, args.n1_projection, linear)) for op in ops]
        keys = [key for _, bits, matrices in plan for name, _, _ in matrices
                for key in fields(prefix + name, bits == 4, index)]
        if all(key in index and Path(index[key]).name == index[key] and
               index[key].endswith(".safetensors") and (root / index[key]).is_file() for key in keys):
            break
    else:
        parser.error("No complete indexed shard set for the requested layer and projections")
    with ExitStack() as stack:
        files = {}

        def store(key):
            file = index[key]
            if file not in files:
                files[file] = Shard(root / file, stack)
            return files[file]

        for op, bits, matrices in plan:
            n = [1] if op == "fp4_n1" else ns
            rows, cols = matrices[0][1:]
            entries = [projection(store, index, prefix + name, m, k, bits) for name, m, k in matrices]
            inputs = []
            mode = 0
            if args.activation:
                mode = 1 + FORMATS.index(args.activation_format)
                count = 1 if mode == 1 else 2
                size = args.activation.stat().st_size
                if args.activation.suffix == ".partial" or size % (count * cols * 4) or size < count * cols * 4 * max(n):
                    parser.error("Invalid FP32 activation shape")
                file = stack.enter_context(args.activation.open("rb"))
                inputs = [(file, i * (size // count), max(n) * cols * 4) for i in range(count)]
            print(f"layer={layer} op={op} shards={sorted(files)} bits={bits} matrices={matrices} "
                  f"scales={[v[2] for v in entries]} activation={args.activation or 'synthetic'}", flush=True)
            if args.inspect:
                continue
            command = [args.exe, "--trace", "1", "--op", op, "--n", ",".join(map(str, n)),
                       "--rows", str(rows), "--cols", str(cols)]
            if op == "multi_fp8":
                rows2 = matrices[2][1] if len(matrices) == 3 else 0
                command.extend(["--rows1", str(matrices[1][1]), "--rows2", str(rows2)])
            with subprocess.Popen(command + extra, stdin=subprocess.PIPE) as proc:
                with proc.stdin as pipe:
                    pipe.write(struct.pack("<4I", 0x3833514E, len(entries), mode, max(n) if mode else 0))
                    for metadata, tensors, _ in entries:
                        pipe.write(metadata)
                        for source in tensors:
                            read_range(source, pipe)
                    for source in inputs:
                        read_range(source, pipe)
            if proc.returncode:
                return proc.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
