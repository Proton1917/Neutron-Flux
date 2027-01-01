#!/usr/bin/env python3
"""生成任意 Llama / Qwen2 / Qwen3 / Qwen3-MoE 检查点的 PyTorch 参考 logits (.safetensors)，供 flux-cuda 实机数值对照。"""
import argparse
import json
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def _ue8m0_to_f32(u8: torch.Tensor) -> torch.Tensor:
    e = u8.to(torch.int32)
    bits = torch.where(e == 0, torch.full_like(e, 0x00400000), e << 23)
    out = bits.view(torch.float32)
    return torch.where(e == 255, torch.zeros_like(out), out)


def _dequant_e2m1(packed: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=packed.device,
    )
    lo = lut[(packed & 15).long()]
    hi = lut[((packed >> 4) & 15).long()]
    return torch.stack([lo, hi], dim=-1).reshape(packed.shape[0], packed.shape[1] * 2)


def dequantize_to_fp32(root: Path, cfg: dict):
    index = root / "model.safetensors.index.json"
    if index.exists():
        files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        files = [p.name for p in sorted(root.glob("*.safetensors"))]
    raw = {}
    for name in files:
        for k, v in load_file(root / name).items():
            if k.startswith("visual.") or k.startswith("model.visual.") or k.startswith("mtp."):
                continue
            nk = k.replace("model.language_model.", "model.", 1) if k.startswith("model.language_model.") else k
            raw[nk] = v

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
        if key.endswith(".weight_packed") and (key.removesuffix(".weight_packed") + ".weight_scale") in raw:
            stem = key.removesuffix(".weight_packed")
            q = _dequant_e2m1(raw[key])
            ws = _ue8m0_to_f32(raw[stem + ".weight_scale"]).repeat_interleave(32, dim=1)
            out[stem + ".weight"] = (q * ws).float()
            handled.update({key, stem + ".weight_scale"})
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
                q = _dequant_e2m1(t)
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
                        eff_bn = (r + sc.shape[0] - 1) // sc.shape[0]
                        eff_bk = (c + sc.shape[1] - 1) // sc.shape[1]
                        w = w * sc.repeat_interleave(eff_bn, dim=0)[:r].repeat_interleave(eff_bk, dim=1)[:, :c]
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
        elif key.endswith((".bias", ".A_log", ".dt_bias")):
            out[key] = raw[key].float()
            handled.add(key)
    return out


@torch.inference_mode()
def run_qwen35_reference(root: Path, raw_cfg: dict, ids: list[int], device: str,
                         trace_dir: Path | None = None) -> torch.Tensor:
    """独立纯 PyTorch FP32 Qwen3.5 / Qwen3.8-27B 参考实现（逐层按需加载权重，兼容任意 transformers 版本与 96GB 单卡）。"""
    import torch.nn.functional as F

    tc = raw_cfg.get("text_config", raw_cfg)
    hidden = int(tc["hidden_size"])
    layers = int(tc["num_hidden_layers"])
    q_heads = int(tc["num_attention_heads"])
    kv_heads = int(tc["num_key_value_heads"])
    head_dim = int(tc["head_dim"])
    rot_dim = int(round(head_dim * float(tc.get("partial_rotary_factor", 0.25))))
    rope_theta = float(tc.get("rope_parameters", {}).get("rope_theta", tc.get("rope_theta", 1e7)))
    eps = float(tc.get("rms_norm_eps", 1e-6))
    k_heads = int(tc["linear_num_key_heads"])
    v_heads = int(tc["linear_num_value_heads"])
    kd = int(tc["linear_key_head_dim"])
    vd = int(tc["linear_value_head_dim"])
    layer_types = tc.get("layer_types") or [
        "full_attention" if (i + 1) % int(tc.get("full_attention_interval", 4)) == 0 else "linear_attention"
        for i in range(layers)
    ]

    index = root / "model.safetensors.index.json"
    if index.exists():
        wmap = json.loads(index.read_text())["weight_map"]
    else:
        wmap = {}
        for p in sorted(root.glob("*.safetensors")):
            for k in load_file(p, device="cpu").keys():
                wmap[k] = p.name
    norm_map = {}
    for k, f in wmap.items():
        nk = k.replace("model.language_model.", "model.", 1) if k.startswith("model.language_model.") else k
        norm_map[nk] = (k, f)

    shard_cache = {}
    def get_raw(nk: str):
        if nk not in norm_map:
            return None
        orig_k, fname = norm_map[nk]
        if fname not in shard_cache:
            if len(shard_cache) >= 2:
                shard_cache.clear()
            shard_cache[fname] = load_file(root / fname, device="cpu")
        return shard_cache[fname][orig_k]

    def get_lin(stem: str) -> torch.Tensor:
        wp = get_raw(stem + ".weight_packed")
        if wp is not None:
            q = _dequant_e2m1(wp.to(device))
            ws = _ue8m0_to_f32(get_raw(stem + ".weight_scale").to(device)).repeat_interleave(32, dim=1)
            return (q * ws).float()
        w = get_raw(stem + ".weight").to(device)
        if w.dtype == torch.uint8 and (stem + ".weight_scale_2") in norm_map:
            q = _dequant_e2m1(w)
            ws = get_raw(stem + ".weight_scale").to(device).float().repeat_interleave(16, dim=1)
            ws2 = get_raw(stem + ".weight_scale_2").to(device).float()
            return (q * ws * ws2).float()
        if w.dtype == torch.float8_e4m3fn:
            wf = w.float()
            sc = get_raw(stem + ".weight_scale_inv")
            if sc is None:
                sc = get_raw(stem + ".weight_scale")
            if sc is not None:
                sc = sc.to(device).float()
                if sc.ndim == 2:
                    r, c = wf.shape
                    eff_bn = (r + sc.shape[0] - 1) // sc.shape[0]
                    eff_bk = (c + sc.shape[1] - 1) // sc.shape[1]
                    wf = wf * sc.repeat_interleave(eff_bn, dim=0)[:r].repeat_interleave(eff_bk, dim=1)[:, :c]
                elif sc.ndim == 1 and sc.numel() == wf.shape[0]:
                    wf = wf * sc[:, None]
                else:
                    wf = wf * sc
            return wf
        return w.float()

    def rms_zero(x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w)

    seq = len(ids)
    emb_w = get_lin("model.embed_tokens")
    x = emb_w[torch.tensor(ids, dtype=torch.long, device=device)]
    del emb_w

    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, rot_dim, 2, dtype=torch.float32, device=device) / rot_dim))
    pos = torch.arange(seq, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)[None, :, :]
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1)[None, :, :]

    def rot_half(t):
        h = t.shape[-1] // 2
        return torch.cat([-t[..., h:], t[..., :h]], dim=-1)

    for i in range(layers):
        p = f"model.layers.{i}"
        h = rms_zero(x, get_raw(f"{p}.input_layernorm.weight").to(device).float())
        if layer_types[i] == "linear_attention":
            la = f"{p}.linear_attn"
            qkv = F.linear(h, get_lin(f"{la}.in_proj_qkv"))
            z = F.linear(h, get_lin(f"{la}.in_proj_z")).view(seq, v_heads, vd)
            a = F.linear(h, get_lin(f"{la}.in_proj_a"))
            b = F.linear(h, get_lin(f"{la}.in_proj_b"))
            cw = get_raw(f"{la}.conv1d.weight").to(device).float()
            qkv_t = qkv.T.unsqueeze(0)
            qkv_c = F.conv1d(qkv_t, cw, padding=3, groups=qkv.shape[-1])[0, :, :seq].T
            qkv_c = F.silu(qkv_c)
            q, k, v = torch.split(qkv_c, [k_heads * kd, k_heads * kd, v_heads * vd], dim=-1)
            q = q.view(seq, k_heads, kd)
            k = k.view(seq, k_heads, kd)
            v = v.view(seq, v_heads, vd)
            q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * (kd ** -0.5)
            k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
            q = q.repeat_interleave(v_heads // k_heads, dim=1)
            k = k.repeat_interleave(v_heads // k_heads, dim=1)
            beta = torch.sigmoid(b)
            a_log = get_raw(f"{la}.A_log").to(device).float()
            dt_bias = get_raw(f"{la}.dt_bias").to(device).float()
            decay = torch.exp(-torch.exp(a_log) * F.softplus(a + dt_bias))
            state = torch.zeros(v_heads, kd, vd, dtype=torch.float32, device=device)
            outs = []
            for t in range(seq):
                state = state * decay[t][:, None, None]
                pred = (state * k[t][:, :, None]).sum(dim=1)
                delta = (v[t] - pred) * beta[t][:, None]
                state = state + k[t][:, :, None] * delta[:, None, :]
                outs.append((state * q[t][:, :, None]).sum(dim=1))
            y = torch.stack(outs, dim=0)
            nw = get_raw(f"{la}.norm.weight").to(device).float()
            y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps) * nw * F.silu(z)
            attn_out = F.linear(y.reshape(seq, v_heads * vd), get_lin(f"{la}.out_proj"))
        else:
            sa = f"{p}.self_attn"
            qg = F.linear(h, get_lin(f"{sa}.q_proj")).view(seq, q_heads, head_dim * 2)
            q, gate = qg[..., :head_dim], qg[..., head_dim:].reshape(seq, q_heads * head_dim)
            k = F.linear(h, get_lin(f"{sa}.k_proj")).view(seq, kv_heads, head_dim)
            v = F.linear(h, get_lin(f"{sa}.v_proj")).view(seq, kv_heads, head_dim)
            q = rms_zero(q, get_raw(f"{sa}.q_norm.weight").to(device).float()).transpose(0, 1)
            k = rms_zero(k, get_raw(f"{sa}.k_norm.weight").to(device).float()).transpose(0, 1)
            v = v.transpose(0, 1)
            q = torch.cat([q[..., :rot_dim] * cos + rot_half(q[..., :rot_dim]) * sin, q[..., rot_dim:]], dim=-1)
            k = torch.cat([k[..., :rot_dim] * cos + rot_half(k[..., :rot_dim]) * sin, k[..., rot_dim:]], dim=-1)
            k = k.repeat_interleave(q_heads // kv_heads, dim=0)
            v = v.repeat_interleave(q_heads // kv_heads, dim=0)
            sc = torch.matmul(q, k.transpose(-1, -2)) * (head_dim ** -0.5)
            mask = torch.triu(torch.full((seq, seq), float("-inf"), device=device), diagonal=1)
            probs = torch.softmax(sc + mask, dim=-1)
            y = torch.matmul(probs, v).transpose(0, 1).reshape(seq, q_heads * head_dim)
            y = y * torch.sigmoid(gate)
            attn_out = F.linear(y, get_lin(f"{sa}.o_proj"))
        if trace_dir is not None:
            for name, tensor in (("hidden", x), ("delta", attn_out)):
                tensor.detach().float().contiguous().cpu().numpy().tofile(trace_dir / f"{i}.{name}.f32")
        x = x + attn_out
        h2 = rms_zero(x, get_raw(f"{p}.post_attention_layernorm.weight").to(device).float())
        mg = F.linear(h2, get_lin(f"{p}.mlp.gate_proj"))
        mu = F.linear(h2, get_lin(f"{p}.mlp.up_proj"))
        x = x + F.linear(F.silu(mg) * mu, get_lin(f"{p}.mlp.down_proj"))

    x = rms_zero(x, get_raw("model.norm.weight").to(device).float())
    logits = F.linear(x, get_lin("lm_head")).float().cpu().contiguous()
    return logits


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompt", default="Explain why Blackwell Tensor Cores accelerate LLM inference.")
    parser.add_argument("--prefix-tokens", type=int, help="use exactly this many tokens from --prompt")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--trace-dir", type=Path, help="new directory for per-layer FP32 trunk snapshots")
    parser.add_argument("--strict-fp32", action="store_true", help="disable TF32 matrix products and convolutions")
    args = parser.parse_args()
    if args.strict_fp32:
        if hasattr(torch.backends, "fp32_precision"):
            torch.backends.fp32_precision = "ieee"
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            torch.backends.cudnn.fp32_precision = "ieee"
        else:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

    raw_cfg = json.loads((args.model / "config.json").read_text())
    has_quant = bool(raw_cfg.get("quantization") or raw_cfg.get("quantization_config"))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    ids = tokenizer.encode(args.prompt, add_special_tokens=True)
    if args.prefix_tokens is not None:
        if not 1 <= args.prefix_tokens <= len(ids):
            parser.error(f"--prefix-tokens must be between 1 and {len(ids)} for this prompt")
        ids = ids[:args.prefix_tokens]

    mtype = str(raw_cfg.get("text_config", raw_cfg).get("model_type", ""))
    if mtype in ("qwen3_5", "qwen3_5_text"):
        if args.trace_dir is not None:
            if args.trace_dir.resolve().is_relative_to(args.model.resolve()):
                parser.error("keep the checkpoint directory read-only")
            args.trace_dir.mkdir(parents=True, exist_ok=False)
        logits = run_qwen35_reference(args.model, raw_cfg, ids, args.device, args.trace_dir)
        if args.trace_dir is not None:
            (args.trace_dir / "ids.json").write_text(json.dumps(ids))
    else:
        if args.trace_dir is not None:
            parser.error("layer dumps require the explicit PyTorch layer loop")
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
