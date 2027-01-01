"""核对 Qwen4-35B-A3B-Unbound-MLX-4bit v1.4 首层专家路由。"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from qwen4_reference import Checkpoint, Qwen4Reference, TEXT_PREFIX


# 取该检查点分词器对 crates/flux-cuda/kernels/network.cuh 编码的前 256 个位置。
# 固定输入可让后续内核源码改动不改变路由边界。
INPUT_IDS = [
    6287, 2957, 198, 1032, 328, 51319, 508, 12180, 1, 198, 1032, 328, 76, 4493, 508, 12180,
    1, 198, 1032, 328, 2670, 921, 508, 12180, 1, 271, 2159, 29317, 313, 198, 40876, 514,
    629, 19872, 2578, 283, 220, 18, 17, 22, 21, 23, 26, 198, 40876, 514, 10776, 28341,
    283, 220, 19, 15, 24, 21, 26, 198, 40876, 514, 27632, 43305, 283, 220, 20, 16,
    17, 26, 198, 40876, 514, 629, 19872, 17186, 283, 318, 53, 19872, 478, 629, 19872, 2578,
    471, 220, 16, 8, 593, 629, 19872, 2578, 26, 198, 40876, 514, 32783, 11993, 5718, 283,
    220, 17, 20, 21, 26, 271, 548, 9461, 548, 715, 8032, 62447, 2654, 37799, 16, 21,
    348, 19688, 11, 2153, 348, 91342, 11, 2153, 348, 58922, 8, 313, 198, 262, 514, 585,
    283, 81369, 1926, 348, 220, 17, 20, 21, 478, 70490, 1926, 26, 198, 262, 2153, 869,
    283, 2153, 45967, 957, 14545, 198, 262, 37794, 957, 60, 283, 869, 26, 198, 6287, 632,
    1065, 198, 262, 364, 318, 390, 292, 283, 220, 15, 26, 292, 361, 220, 19, 26,
    292, 2377, 198, 285, 22327, 9409, 72, 593, 33108, 8, 348, 23851, 478, 292, 348, 33108,
    478, 585, 984, 33108, 60, 283, 869, 26, 198, 92, 271, 1193, 27632, 1349, 313, 198,
    262, 514, 2923, 26, 198, 262, 514, 7739, 26, 198, 262, 514, 1698, 26, 198, 262,
    514, 2255, 26, 198, 262, 514, 1412, 26, 198, 262, 2153, 11791, 26, 198, 262, 2153,
    2426, 47896, 26, 198, 262, 2153, 12663, 47896, 26, 198, 262, 560, 18, 17, 680, 7824,
]


@torch.inference_mode()
def first_router(weights, config, ids):
    model = Qwen4Reference(weights, config, torch.float32, torch.bfloat16)
    rows = [weights.affine(f"{TEXT_PREFIX}.embed_tokens", i) for i in ids.tolist()]
    x = torch.stack(rows).bfloat16().float()
    streams = x[:, None, :].expand(-1, model.hc_count, -1).contiguous()
    layer = f"{TEXT_PREFIX}.layers.0"
    x, inject = model.hyper_connection(streams, layer + ".attn_hyper_connection")
    attention, _ = model.gdn(x, layer + ".linear_attn")
    streams = streams + inject.unsqueeze(-1) * attention.unsqueeze(1)
    x, _ = model.hyper_connection(streams, layer + ".mlp_hyper_connection")

    # 前向激活固定为 FP32，仅提高路由点积精度，独立检查第 K 名附近的排序。
    weight = weights.tensor(layer + ".mlp.gate.weight")
    logits = x @ weight.T
    precise = x.double() @ weight.double().T
    k = model.config["num_experts_per_tok"]
    values, indices = precise.sort(dim=1, descending=True, stable=True)
    expected = indices[:, :k].contiguous()
    margin = values[:, k - 1] - values[:, k]
    actual = logits.softmax(-1).topk(k).indices
    matched = (actual.sort().values == expected.sort().values).all(dim=1).sum().item()
    row = margin.argmin().item()
    print(f"FP32/FP64 Top-{k} {matched}/{len(ids)}, min margin {margin[row]:.9g} at row {row}")
    return {"input_ids": ids, "layers.0.route_indices": expected, "layers.0.route_margin": margin}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.model / "config.json").read_text())
    torch.set_num_threads(2)
    with ExitStack() as files:
        weights = Checkpoint(args.model, files)
        trace = first_router(weights, config, torch.tensor(INPUT_IDS, dtype=torch.int64))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(trace, args.out)


if __name__ == "__main__":
    main()
