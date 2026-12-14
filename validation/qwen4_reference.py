import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file


TEXT_PREFIX = "model.language_model"


class Checkpoint:
    def __init__(self, directory, files):
        self.directory = directory
        index = json.loads((directory / "model.safetensors.index.json").read_text())
        self.weight_map = index["weight_map"]
        self.quantization = json.loads((directory / "config.json").read_text())["quantization_config"]
        self.mlx = self.quantization.get("mode") == "affine"
        self.files = files
        self.open_shards = {}

    def shard(self, key):
        name = self.weight_map[key]
        if name not in self.open_shards:
            self.open_shards[name] = self.files.enter_context(
                safe_open(self.directory / name, framework="pt", device="cpu")
            )
        return self.open_shards[name]

    def name(self, key):
        if self.mlx and key.startswith(TEXT_PREFIX + "."):
            return "language_model.model." + key[len(TEXT_PREFIX) + 1:]
        if self.mlx and (key == "lm_head" or key.startswith("lm_head.")):
            return "language_model." + key
        return key

    def tensor(self, key):
        name = self.name(key)
        base = name.removesuffix(".weight")
        if self.mlx and name.endswith(".weight") and base + ".scales" in self.weight_map:
            return self.affine(base, slice(None))
        values = self.shard(name).get_tensor(name)
        if self.mlx and name.endswith(".conv1d.weight"):
            return values.transpose(1, 2)
        return values

    def slice(self, key):
        name = self.name(key)
        return self.shard(name).get_slice(name)

    def affine(self, base, rows):
        base = self.name(base)
        params = self.quantization.get(base, self.quantization)
        bits = params["bits"]
        group = params["group_size"]
        def select(field):
            name = base + "." + field
            return self.shard(name).get_slice(name)[rows]

        packed = select("weight").to(torch.int64)
        shifts = torch.arange(0, 32, bits, dtype=torch.int64)
        quantized = ((packed[..., None] >> shifts) & ((1 << bits) - 1)).flatten(-2)
        scale, bias = select("scales").float(), select("biases").float()
        dense = quantized.unflatten(-1, (-1, group)).float() * scale[..., None] + bias[..., None]
        return dense.flatten(-2)


def linear(x, weight):
    return F.linear(x.float(), weight.float()).to(x.dtype)


def unpack_int4(words):
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    return (words.unsqueeze(-1) >> shifts) & 15


def dequantize_gptq(qweight, qzeros, scales, group_size):
    # qweight 沿输入维打包，qzeros 沿输出维打包。GPTQ 存储 zero - 1。
    values = unpack_int4(qweight.T).reshape(qweight.shape[1], -1)
    zeros = unpack_int4(qzeros).flatten(1) + 1
    groups = torch.arange(values.shape[1]) // group_size
    return (values - zeros[groups].T).float() * scales[groups].T.float()


def dequantize_ple(rows, group_size):
    packed = rows[:, :64]
    nibbles = torch.cat((packed & 15, packed >> 4), dim=-1).unflatten(-1, (4, group_size))
    metadata = rows[:, 64:].contiguous().view(torch.float16).float()
    scales, minima = metadata.chunk(2, dim=-1)
    return (nibbles * scales.unsqueeze(-1) + minima.unsqueeze(-1)).flatten(1)


def causal_depthwise(x, weight, dilation=1):
    channels, _, taps = weight.shape
    history = (taps - 1) * dilation
    padded = F.pad(x.T.float(), (history, 0))
    windows = padded.unfold(-1, history + 1, 1)[..., ::dilation]
    return (windows * weight.float().reshape(channels, 1, taps)).sum(-1).T.to(x.dtype)


class Qwen4Reference:
    def __init__(self, weights, model_config, dtype, kv_dtype=None):
        self.weights = weights
        self.config = model_config["text_config"]
        self.dtype = dtype
        self.kv_dtype = kv_dtype or dtype
        self.hidden_size = self.config["hidden_size"]
        self.hc_count = self.config["hc_count"]
        self.eps = self.config["rms_norm_eps"]
        self.group_size = model_config["quantization_config"]["group_size"]

    def project(self, x, prefix):
        return linear(x, self.weights.tensor(prefix + ".weight"))

    def norm(self, x, prefix):
        fp32 = x.float()
        normed = fp32 * (fp32.square().mean(-1, keepdim=True) + self.eps).rsqrt()
        weight = self.weights.tensor(prefix + ".weight").float().reshape(-1, x.shape[-1])
        return (normed * (1.0 + weight)).to(x.dtype)

    def hyper_connection(self, streams, prefix, inject=True):
        normed = self.norm(streams, prefix + ".hc_norm")
        flat = normed.flatten(1)
        low_rank = F.silu(self.project(flat, prefix + ".input_mix_weight_down") / self.hc_count)
        weights = self.project(low_rank, prefix + ".input_mix_weight_up").sigmoid().reshape_as(streams)
        mixed = (weights * normed).mean(dim=1)
        if inject:
            gates = 2 * (self.project(flat, prefix + ".block_inject_weight") / self.hc_count).sigmoid()
            return mixed, gates
        return mixed

    def ple(self, streams, ids, prefix):
        conf = self.config
        eos = conf["eos_token_id"]
        ngram_size = conf["ngram_size"]
        heads = conf["heads_per_ngram"]
        emb = prefix + ".ple_embedding"
        mult = self.weights.tensor(emb + ".layer_multipliers")
        offsets = self.weights.tensor(emb + ".ngram_heads_offsets")
        sizes = self.weights.tensor(emb + ".ngram_heads_vocab_sizes")

        context = [eos] * (ngram_size - 1)
        shifted = []
        for token in ids.tolist():
            shifted.append([token, *context])
            context = [eos] * (ngram_size - 1) if token == eos else [token, *context[:ngram_size - 2]]
        terms = torch.tensor(shifted, dtype=torch.int64) * mult
        group_ids = []
        mixed = terms[:, 0]
        for i in range(1, ngram_size):
            mixed = mixed ^ terms[:, i]
            head_slice = slice((i - 1) * heads, i * heads)
            group_ids.append(mixed[:, None].remainder(sizes[head_slice]) + offsets[head_slice])
        ngram_ids = torch.cat(group_ids, dim=1)

        table = emb + (".ngram_embedding.shards.{}" if self.weights.mlx else ".ngram_embedding.shard_{}")
        shard_rows, row_bytes = self.weights.slice(table.format(0) + ".weight").get_shape()
        if self.weights.mlx:
            rows = torch.empty((ngram_ids.numel(), row_bytes * 8), dtype=torch.float32)
        else:
            rows = torch.empty((ngram_ids.numel(), row_bytes), dtype=torch.uint8)
        requests = defaultdict(list)
        for i, row in enumerate(ngram_ids.flatten().tolist()):
            shard, row_in_shard = divmod(row, shard_rows)
            requests[shard].append((i, row_in_shard))
        for shard, request in requests.items():
            name = table.format(shard)
            view = self.weights.slice(name + ".weight")
            for i, row_in_shard in request:
                rows[i] = self.weights.affine(name, row_in_shard) if self.weights.mlx else view[row_in_shard]
        embedding = rows if self.weights.mlx else dequantize_ple(rows, conf["ple_quant_config"]["group_size"])
        embedding = embedding.reshape(len(ids), -1).to(self.dtype)

        keys = self.project(embedding, prefix + ".key_proj").reshape_as(streams)
        keys = self.norm(keys, prefix + ".norm_key")
        queries = self.norm(streams, prefix + ".norm_query")
        values = self.project(embedding, prefix + ".value_proj")
        scores = (keys * queries).sum(-1) / math.sqrt(self.hidden_size)
        gates = (scores.sign() * scores.abs().clamp_min(1e-6).sqrt()).sigmoid()
        gated = gates.unsqueeze(-1) * values.unsqueeze(1)
        conv_input = self.norm(gated, prefix + ".norm_conv").flatten(1)
        conv_weight = self.weights.tensor(prefix + ".conv1d.weight")
        convolved = F.silu(causal_depthwise(conv_input, conv_weight, ngram_size))
        output = gated + convolved.reshape_as(streams)
        history = (conv_weight.shape[-1] - 1) * ngram_size
        conv_state = F.pad(conv_input.T, (max(0, history - len(ids)), 0))[:, -history:].contiguous()
        return output, {
            "ple_ids": ngram_ids,
            "ple_embedding": embedding,
            "ple_conv": conv_state,
            "ple_output": output,
        }

    def gdn(self, x, prefix):
        conf = self.config
        key_heads = conf["linear_num_key_heads"]
        value_heads = conf["linear_num_value_heads"]
        key_dim = conf["linear_key_head_dim"]
        value_dim = conf["linear_value_head_dim"]
        raw = self.project(x, prefix + ".in_proj_qkv")
        z = self.project(x, prefix + ".in_proj_z").reshape(-1, value_heads, value_dim)
        a = self.project(x, prefix + ".in_proj_a")
        beta = self.project(x, prefix + ".in_proj_b").sigmoid().float()
        decay = (
            -self.weights.tensor(prefix + ".A_log").float().exp()
            * F.softplus(a.float() + self.weights.tensor(prefix + ".dt_bias").float())
        ).exp()
        convolved = F.silu(causal_depthwise(raw, self.weights.tensor(prefix + ".conv1d.weight")))
        q, k, v = convolved.float().split((key_heads * key_dim, key_heads * key_dim, value_heads * value_dim), -1)
        q, k = (
            head.unflatten(-1, (key_heads, key_dim)).repeat_interleave(value_heads // key_heads, dim=1)
            for head in (q, k)
        )
        v = v.unflatten(-1, (value_heads, value_dim))
        q = q * (q.square().sum(-1, keepdim=True) + 1e-6).rsqrt() / math.sqrt(key_dim)
        k = k * (k.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
        state = torch.zeros((value_heads, key_dim, value_dim), dtype=torch.float32)
        core = []
        for q_t, k_t, v_t, beta_t, decay_t in zip(q, k, v, beta, decay, strict=True):
            state = state * decay_t[:, None, None]
            prediction = (state * k_t.unsqueeze(-1)).sum(dim=-2)
            error = (v_t - prediction) * beta_t.unsqueeze(-1)
            state = state + k_t.unsqueeze(-1) * error.unsqueeze(-2)
            core.append((state * q_t.unsqueeze(-1)).sum(dim=-2))
        core = torch.stack(core).to(self.dtype).float()
        normalized = core * (core.square().mean(-1, keepdim=True) + self.eps).rsqrt()
        normalized = normalized.to(self.dtype) * self.weights.tensor(prefix + ".norm.weight").to(self.dtype)
        gate = z.float().sigmoid() if conf["output_gate_type"] == "sigmoid" else F.silu(z.float())
        gated = (normalized.float() * gate).to(self.dtype).flatten(1)
        output = self.project(gated, prefix + ".out_proj")
        taps = conf["linear_conv_kernel_dim"]
        conv_state = F.pad(raw.T, (max(0, taps - len(x)), 0))[:, -taps:].contiguous()
        return output, {"recurrent": state, "conv": conv_state}

    def rope(self, sequence_length):
        conf = self.config
        params = conf["rope_parameters"]
        dim = int(conf["head_dim"] * params["partial_rotary_factor"])
        inv_freq = params["rope_theta"] ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        angles = torch.arange(sequence_length, dtype=torch.float32)[:, None] * inv_freq
        angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
        return angles.cos().to(self.dtype), angles.sin().to(self.dtype)

    @staticmethod
    def rotate(x, cos, sin):
        rotary_dim = cos.shape[-1]
        left, right = x[..., :rotary_dim].chunk(2, dim=-1)
        rotated = torch.cat((-right, left), -1)
        return torch.cat((x[..., :rotary_dim] * cos + rotated * sin, x[..., rotary_dim:]), -1)

    def qsa(self, x, cos, sin, prefix):
        conf = self.config
        head_dim = conf["indexer_head_dim"]
        head_count = conf["indexer_n_heads"]
        group_size = conf["indexer_compress_ratio"]
        budget = conf["indexer_budget"]
        q, k = self.project(x, prefix + ".index_qk_proj").split((head_count * head_dim, head_dim), dim=-1)
        q = self.norm(q.unflatten(-1, (head_count, head_dim)), prefix + ".q_layernorm")
        q = self.rotate(q, cos, sin)
        complete = len(x) // group_size * group_size
        grouped = k[:complete].reshape(-1, group_size, head_dim)
        pooled = grouped.float().mean(dim=1).to(k.dtype)
        pooled = self.norm(pooled, prefix + ".k_layernorm")
        pooled = self.rotate(pooled.unsqueeze(1), cos[:complete:group_size], sin[:complete:group_size]).squeeze(1)
        pooled = pooled.to(self.kv_dtype).to(self.dtype)

        selection = torch.full((len(x), min(len(x), budget + group_size - 1)), -1, dtype=torch.int64)
        group_offsets = torch.arange(group_size, dtype=torch.int64)
        for i in range(len(x)):
            visible_groups = (i + 1) // group_size
            scores = (q[i].float() @ pooled[:visible_groups].float().T).relu().sum(dim=0) / math.sqrt(head_dim)
            group_ids = scores.argsort(descending=True, stable=True)[: budget // group_size]
            chosen = (group_ids[:, None] * group_size + group_offsets).flatten()
            tail = torch.arange(visible_groups * group_size, i + 1, dtype=torch.int64)
            tokens = torch.cat((chosen, tail))
            selection[i, : len(tokens)] = tokens
        return selection, {"index_keys": pooled, "index_tail": k[complete:]}

    def full_attention(self, x, cos, sin, prefix):
        conf = self.config
        head_dim = conf["head_dim"]
        heads = conf["num_attention_heads"]
        kv_heads = conf["num_key_value_heads"]
        q, gate = self.project(x, prefix + ".q_proj").reshape(len(x), heads, head_dim * 2).chunk(2, dim=-1)
        k = self.project(x, prefix + ".k_proj").reshape(len(x), kv_heads, head_dim)
        v = self.project(x, prefix + ".v_proj").reshape_as(k)
        q = self.rotate(self.norm(q, prefix + ".q_norm"), cos, sin)
        k = self.rotate(self.norm(k, prefix + ".k_norm"), cos, sin)
        k = k.to(self.kv_dtype).to(self.dtype)
        v = v.to(self.kv_dtype).to(self.dtype)
        indices, qsa_state = self.qsa(x, cos, sin, prefix + ".indexer")
        outputs = []
        for q_t, selected in zip(q, indices, strict=True):
            selected = selected[selected >= 0].sort().values
            keys = k[selected].repeat_interleave(heads // kv_heads, dim=1).transpose(0, 1)
            values = v[selected].repeat_interleave(heads // kv_heads, dim=1).transpose(0, 1)
            scores = torch.bmm(q_t.float().unsqueeze(1), keys.float().transpose(1, 2)).squeeze(1)
            softmax = (scores.to(self.dtype) / math.sqrt(head_dim)).float().softmax(-1).to(self.dtype)
            out = torch.bmm(softmax.float().unsqueeze(1), values.float()).squeeze(1).to(self.dtype)
            outputs.append(out)
        gated = torch.stack(outputs) * gate.sigmoid()
        output = self.project(gated.flatten(1), prefix + ".o_proj")
        return output, {"key": k, "value": v, "qsa_indices": indices, **qsa_state}

    def expert_linear(self, x, prefix):
        if self.weights.mlx:
            layer, rest = prefix.split(".experts.")
            index, projection = rest.split(".")
            return linear(x, self.weights.affine(f"{layer}.switch_mlp.{projection}", int(index)))
        qweight = self.weights.tensor(prefix + ".qweight")
        qzeros = self.weights.tensor(prefix + ".qzeros")
        scales = self.weights.tensor(prefix + ".scales")
        weight = dequantize_gptq(qweight, qzeros, scales, self.group_size).to(self.dtype)
        return linear(x, weight)

    def moe(self, x, prefix):
        router_logits = self.project(x, prefix + ".gate")
        probs = router_logits.float().softmax(dim=-1)
        top_weights, indices = probs.topk(self.config["num_experts_per_tok"], dim=-1)
        if self.config.get("norm_topk_prob", True):
            top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True)
        top_weights = top_weights.to(self.dtype)

        routed = torch.zeros_like(x)
        for expert_id in indices.unique(sorted=True).tolist():
            tokens, ranks = (indices == expert_id).nonzero(as_tuple=True)
            expert = f"{prefix}.experts.{expert_id}"
            gate = self.expert_linear(x[tokens], expert + ".gate_proj")
            up = self.expert_linear(x[tokens], expert + ".up_proj")
            down = self.expert_linear(F.silu(gate) * up, expert + ".down_proj")
            routed[tokens] += down * top_weights[tokens, ranks, None]

        shared = prefix + ".shared_expert"
        shared_gate = F.silu(self.project(x, shared + ".gate_proj"))
        shared_up = self.project(x, shared + ".up_proj")
        shared_out = self.project(shared_gate * shared_up, shared + ".down_proj")
        shared_weight = self.project(x, prefix + ".shared_expert_gate").sigmoid()
        return routed + shared_weight * shared_out, {
            "route_indices": indices,
            "route_weights": top_weights,
            "router_logits": router_logits,
        }

    def forward(self, ids):
        if self.weights.mlx:
            gathered = [self.weights.affine(TEXT_PREFIX + ".embed_tokens", i) for i in ids.tolist()]
            x = torch.stack(gathered).to(torch.bfloat16).to(self.dtype)
        else:
            token_embeddings = self.weights.slice(TEXT_PREFIX + ".embed_tokens.weight")
            x = torch.stack([token_embeddings[i] for i in ids.tolist()]).to(self.dtype)
        streams = x[:, None, :].expand(-1, self.hc_count, -1).contiguous()
        cos, sin = self.rope(len(ids))
        trace = {"input_ids": ids, "input_embeddings": x}
        for i, kind in enumerate(self.config["layer_types"]):
            prefix = f"{TEXT_PREFIX}.layers.{i}"
            state = {}
            if i + 1 in self.config["ple_layer_ids"]:
                lexical, ple_state = self.ple(streams, ids, prefix + ".ple")
                streams = streams + lexical
                state.update(ple_state)

            attn_x, inject = self.hyper_connection(streams, prefix + ".attn_hyper_connection")
            if kind == "linear_attention":
                attention, attn_state = self.gdn(attn_x, prefix + ".linear_attn")
            else:
                attention, attn_state = self.full_attention(attn_x, cos, sin, prefix + ".self_attn")
            streams = streams + inject.unsqueeze(-1) * attention.unsqueeze(1)
            state["after_attention"] = streams
            state.update(attn_state)

            mlp_x, inject = self.hyper_connection(streams, prefix + ".mlp_hyper_connection")
            expert, moe_state = self.moe(mlp_x, prefix + ".mlp")
            streams = streams + inject.unsqueeze(-1) * expert.unsqueeze(1)
            state["hidden"] = streams
            state.update(moe_state)
            trace.update({f"layers.{i}.{key}": value for key, value in state.items()})
            # overdefense: allow 逐层报告真实计算进度
            print(f"layer {i + 1}/{len(self.config['layer_types'])}", flush=True)

        hidden = self.hyper_connection(streams, TEXT_PREFIX + ".hyper_connection_mixer", inject=False)
        lm_head = self.weights.slice("lm_head.weight")
        blocks = []
        for i in range(0, lm_head.get_shape()[0], 4096):
            rows = slice(i, i + 4096)
            weight = self.weights.affine("lm_head", rows) if self.weights.mlx else lm_head[rows]
            blocks.append(linear(hidden, weight))
        logits = torch.cat(blocks, dim=-1)
        trace.update(last_hidden=hidden, logits=logits)
        return trace


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="使用本机 Qwen4 AutoRound 或 MLX 权重计算文本参考输出")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokens", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--kv", choices=("fp32", "bf16"), help="KV 与压缩索引键的存储精度，默认沿用 dtype")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    config = json.loads((args.model / "config.json").read_text())
    if any(token < 0 or token >= config["text_config"]["vocab_size"] for token in args.tokens):
        parser.error("token ID 超出模型词表范围")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16

    start = time.monotonic()
    with ExitStack() as files:
        kv_dtype = torch.bfloat16 if (args.kv or args.dtype) == "bf16" else torch.float32
        reference = Qwen4Reference(Checkpoint(args.model, files), config, dtype, kv_dtype)
        trace = reference.forward(torch.tensor(args.tokens, dtype=torch.int64))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {key: value.contiguous() for key, value in trace.items()},
        args.out,
        metadata={"dtype": args.dtype, "kv": args.kv or args.dtype, "model": args.model.name, "cache": "empty", "torch": str(torch.__version__)},
    )
    predictions = trace["logits"][-1].float().topk(5)
    print(json.dumps({
        "tokens": args.tokens,
        "top_ids": predictions.indices.tolist(),
        "top_logits": predictions.values.tolist(),
        "elapsed_seconds": time.monotonic() - start,
        "trace": str(args.out),
    }), flush=True)


if __name__ == "__main__":
    main()
