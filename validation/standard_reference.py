#!/usr/bin/env python3
"""生成任意 Llama / Qwen2 / Qwen3 / Qwen3-MoE 检查点的 PyTorch 参考 logits (.safetensors)，供 flux-cuda 实机数值对照。"""
import argparse
import json
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def dequantize_to_fp32(root: Path, cfg: dict):
    index = root / "model.safetensors.index.json"
    if index.exists():
        files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        files = [p.name for p in sorted(root.glob("*.safetensors"))]
    raw = {}
    for name in files:
        raw.update(load_file(root / name))

    qcfg = cfg.get("quantization") or cfg.get("quantization_config") or {}
    method = str(qcfg.get("quant_method", "")).lower()
    mode = str(qcfg.get("mode", "")).lower()
    block = qcfg.get("weight_block_size") or [128, 128]
    bn, bk = int(block[0]), int(block[1])

    out = {}
    handled = set()
    for key in list(raw.keys()):
        if key in handled:
            continue
        if key.endswith(".qweight"):
            stem = key.removesuffix(".qweight")
            qw = raw[key]
            sc = raw[stem + ".scales"].float()
            qz = raw.get(stem + ".qzeros")
            g_idx = raw.get(stem + ".g_idx")
            if method == "awq":
                order = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], dtype=torch.int32)
                shifts = order * 4
                k_dim, n8 = qw.shape
                n_dim = n8 * 8
                g = k_dim // sc.shape[0]
                q = ((qw.unsqueeze(-1) >> shifts) & 15).reshape(k_dim, n_dim).float()
                z = ((qz.unsqueeze(-1) >> shifts) & 15).reshape(sc.shape[0], n_dim).float()
                z = z.repeat_interleave(g, dim=0)
                s = sc.repeat_interleave(g, dim=0)
                w = ((q - z) * s).T.contiguous()
            else:
                k8, n_dim = qw.shape
                k_dim = k8 * 8
                g = k_dim // sc.shape[0]
                shifts = torch.arange(0, 32, 4, dtype=torch.int32)
                q = ((qw.unsqueeze(-1) >> shifts) & 15).permute(0, 2, 1).reshape(k_dim, n_dim).float()
                if qcfg.get("sym", False) or qz is None:
                    z = torch.full((sc.shape[0], n_dim), 8.0)
                else:
                    z = (((qz.unsqueeze(-1) >> shifts) & 15) + 1).reshape(sc.shape[0], n_dim).float()
                idx = g_idx.long() if g_idx is not None else (torch.arange(k_dim) // g)
                w = ((q - z[idx]) * sc[idx]).T.contiguous()
            out[stem + ".weight"] = w.float()
            for suf in (".qweight", ".scales", ".qzeros", ".g_idx"):
                handled.add(stem + suf)
            continue

        if key.endswith(".weight"):
            stem = key.removesuffix(".weight")
            t = raw[key]
            if t.dtype == torch.uint8 and (stem + ".weight_scale") in raw and (stem + ".weight_scale_2") in raw:
                lut = torch.tensor(
                    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                    dtype=torch.float32,
                )
                lo = lut[(t & 15).long()]
                hi = lut[((t >> 4) & 15).long()]
                q = torch.stack([lo, hi], dim=-1).reshape(t.shape[0], t.shape[1] * 2)
                ws = raw[stem + ".weight_scale"].float().repeat_interleave(16, dim=1)
                ws2 = raw[stem + ".weight_scale_2"].float()
                out[key] = (q * ws * ws2).float()
                handled.update({key, stem + ".weight_scale", stem + ".weight_scale_2", stem + ".input_scale"})
                continue
            if t.dtype == torch.float8_e4m3fn:
                w = t.float()
                sc = raw.get(stem + ".weight_scale_inv")
                if sc is None:
                    sc = raw.get(stem + ".weight_scale")
                if sc is not None:
                    sc = sc.float()
                    if sc.ndim == 2:
                        r, c = w.shape
                        w = w * sc.repeat_interleave(bn, dim=0)[:r].repeat_interleave(bk, dim=1)[:, :c]
                    elif sc.ndim == 1 and sc.numel() == w.shape[0]:
                        w = w * sc[:, None]
                    else:
                        w = w * sc
                out[key] = w.float()
                handled.update({key, stem + ".weight_scale_inv", stem + ".weight_scale"})
                continue
            if stem + ".scales" in raw and stem + ".biases" in raw and mode == "affine":
                bits = int(t.shape[-1] * 32 // (raw[stem + ".scales"].shape[-1] * int(qcfg.get("group_size", 64))))
                g = int(qcfg.get("group_size", 64))
                shifts = torch.arange(0, 32, bits)
                sc = raw[stem + ".scales"].float()
                bi = raw[stem + ".biases"].float()
                vals = (t.long().unsqueeze(-1) >> shifts) & ((1 << bits) - 1)
                w = (vals.reshape(*sc.shape, g).float() * sc[..., None] + bi[..., None]).flatten(-2)
                out[key] = w.float()
                handled.update({key, stem + ".scales", stem + ".biases"})
                continue
            out[key] = t.float() if t.is_floating_point() else t
            handled.add(key)
        elif key.endswith(".bias"):
            out[key] = raw[key].float()
            handled.add(key)
    return out


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompt", default="Explain why Blackwell Tensor Cores accelerate LLM inference.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    raw_cfg = json.loads((args.model / "config.json").read_text())
    has_quant = bool(raw_cfg.get("quantization") or raw_cfg.get("quantization_config"))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    ids = tokenizer.encode(args.prompt, add_special_tokens=True)
    input_ids = torch.tensor([ids], dtype=torch.long, device=args.device)

    if not has_quant:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float32, local_files_only=True
        ).to(args.device).eval()
    else:
        clean_cfg = {k: v for k, v in raw_cfg.items() if k not in ("quantization", "quantization_config")}
        config = AutoConfig.for_model(**clean_cfg)
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
        weights = dequantize_to_fp32(args.model, raw_cfg)
        if getattr(config, "tie_word_embeddings", False) and "lm_head.weight" not in weights:
            weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
        model.load_state_dict(weights, assign=True, strict=False)
        model = model.to(args.device).eval()

    logits = model(input_ids).logits[0].float().cpu().contiguous()
    save_file(
        {
            "input_ids": torch.tensor(ids, dtype=torch.int64),
            "logits": logits,
        },
        str(args.out),
    )
    print(f"Saved reference {args.out}: tokens={len(ids)}, vocab={logits.shape[-1]}, last_argmax={logits[-1].argmax().item()}")


if __name__ == "__main__":
    main()
