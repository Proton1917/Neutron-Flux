import argparse
import json
from pathlib import Path
import subprocess

from safetensors.torch import load_file
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding


def load_reference(root):
    config = json.loads((root / "config.json").read_text())
    quant = config.pop("quantization", None) or config["quantization_config"]
    config.pop("quantization_config", None)
    bits = quant["bits"]
    size = quant["group_size"]
    index = root / "model.safetensors.index.json"
    files = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    raw = {}
    for name in files:
        raw.update(load_file(root / name))
    weights = {}
    shifts = torch.arange(0, 32, bits)
    for key, data in raw.items():
        if not key.endswith(".weight"):
            continue
        name = key.removesuffix(".weight")
        if name + ".scales" in raw:
            scales = raw[name + ".scales"].float()
            biases = raw[name + ".biases"].float()
            values = (data.long().unsqueeze(-1) >> shifts) & ((1 << bits) - 1)
            groups = values.reshape(*scales.shape, size).float()
            data = (groups * scales[..., None] + biases[..., None]).flatten(-2)
        weights[key] = data.float()
    if config["tie_word_embeddings"]:
        weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    with torch.device("meta"):
        model = LlamaForCausalLM(LlamaConfig(**config))
    model.load_state_dict(weights, assign=True, strict=True)
    # Transformers 的旋转频率缓冲区不在 state_dict 中，需在 CPU 上按配置重建。
    model.model.rotary_emb = LlamaRotaryEmbedding(model.config, device="cpu")
    return model.eval()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--nflux", default="target/release/nflux")
    parser.add_argument("--tokens", type=int, default=24)
    args = parser.parse_args()
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = load_reference(args.model)
    command = [args.nflux, "inspect", "--model", args.model]
    info = json.loads(subprocess.check_output(command))
    hello = [{"role": "user", "content": "你好"}]
    template = tokenizer.apply_chat_template(hello, tokenize=False, add_generation_prompt=True)
    assert info["tokenizer"]["hello_chat_ids"] == tokenizer.encode(template, add_special_tokens=False)
    for prompt in ("What is the capital of France?", "Write a Python function that adds two numbers."):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        ids = tokenizer.encode(text, add_special_tokens=False, return_tensors="pt")
        output = []
        for _ in range(args.tokens):
            token = model(ids).logits[0, -1].argmax().item()
            if token == tokenizer.eos_token_id:
                break
            output.append(token)
            ids = torch.cat([ids, torch.tensor([[token]])], dim=1)
        expected = tokenizer.decode(output, clean_up_tokenization_spaces=False)
        actual = subprocess.check_output(
            [args.nflux, "run", "--model", args.model, "--prompt", prompt, "--max-tokens", str(args.tokens)],
            text=True,
        ).removesuffix("\n")
        print(json.dumps({"prompt":prompt, "reference":expected, "native":actual,
                          "output_tokens":len(output)}, ensure_ascii=False), flush=True)
        assert actual == expected


if __name__ == "__main__":
    main()
