"""Export first-layer Qwen4 activations for the standalone CUDA and Rust comparisons."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_reference import Checkpoint, Qwen4Reference, TEXT_PREFIX


class FirstLayer(Qwen4Reference):
    def project(self, x, prefix):
        y = super().project(x, prefix)
        if prefix.endswith("linear_attn.out_proj"):
            self.gemv = x
        if prefix.endswith("attn_hyper_connection.block_inject_weight"):
            self.gain = y
        return y


@torch.inference_mode()
def export(model, output):
    layer = f"{TEXT_PREFIX}.layers.0"
    ids = list(range(101, 110))
    rows = [model.weights.affine(TEXT_PREFIX + ".embed_tokens", i) for i in ids]
    x = torch.stack(rows).bfloat16().float()
    streams = x[:, None, :].expand(-1, model.hc_count, -1).contiguous()
    pre, inject = model.hyper_connection(streams, layer + ".attn_hyper_connection")
    attention, _ = model.gdn(pre, layer + ".linear_attn")
    hidden = streams + inject.unsqueeze(-1) * attention.unsqueeze(1)
    moe, _ = model.hyper_connection(hidden, layer + ".mlp_hyper_connection")
    scores = model.project(moe, layer + ".mlp.gate").softmax(dim=-1)
    routes = scores.topk(model.config["num_experts_per_tok"], dim=-1).indices
    output.mkdir(parents=True, exist_ok=True)
    inputs = {"project_input": pre, "gemv_input": model.gemv, "moe_input": moe,
              "route_indices": routes}
    save_file({k: v[:8].contiguous() for k, v in inputs.items()}, output / "q4_layers0_rust.safetensors")
    save_file({"streams": streams[:8].contiguous(), "gain": model.gain[:8].contiguous()},
              output / "q4_l0_hc.safetensors")
    with (output / "q4_l0_shared_gate_up.bin").open("wb") as f:
        for name in ("gate_proj", "up_proj"):
            value = model.project(moe, layer + ".mlp.shared_expert." + name)
            f.write(value.contiguous().numpy().astype("<f4", copy=False).tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = json.loads((args.model / "config.json").read_text())
    with ExitStack() as files:
        weights = Checkpoint(args.model, files)
        export(FirstLayer(weights, config, torch.float32, torch.bfloat16), args.out)


if __name__ == "__main__":
    main()
