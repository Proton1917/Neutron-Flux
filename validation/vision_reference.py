import argparse
from contextlib import ExitStack
import json
from pathlib import Path

from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from qwen4_reference import Checkpoint


@torch.inference_mode()
def encode(rgb, weights, config, processor):
    prefix = "vision_tower" if weights.mlx else "model.visual"

    def tensor(name):
        return weights.tensor(f"{prefix}.{name}").float()

    def linear(x, name):
        return F.linear(x, tensor(name + ".weight"), tensor(name + ".bias"))

    def norm(x, name):
        return F.layer_norm(x, x.shape[-1:], tensor(name + ".weight"), tensor(name + ".bias"), eps=1e-6)

    patch = config["patch_size"]
    merge = config["spatial_merge_size"]
    frames = config["temporal_patch_size"]
    hidden = config["hidden_size"]
    heads = config["num_heads"]
    dim = hidden // heads
    height, width = rgb.shape[0] // patch, rgb.shape[1] // patch
    mean = torch.tensor(processor["image_mean"])
    std = torch.tensor(processor["image_std"])
    pixels = ((rgb.float() / 255 - mean) / std).permute(2, 0, 1)
    video = pixels[None, :, None].expand(1, -1, frames, -1, -1)
    kernel = tensor("patch_embed.proj.weight")
    if weights.mlx:
        kernel = kernel.permute(0, 4, 1, 2, 3).contiguous()
    x = F.conv3d(video, kernel, tensor("patch_embed.proj.bias"), stride=(frames, patch, patch))
    position = tensor("pos_embed.weight").view(1, -1, hidden).transpose(1, 2)
    side = int(config["num_position_embeddings"] ** 0.5)
    position = F.interpolate(
        position.reshape(1, hidden, side, side), (height, width), mode="bilinear", align_corners=True
    )

    def grouped(grid):
        blocks = grid.reshape(height // merge, merge, width // merge, merge, -1)
        return blocks.transpose(1, 2).flatten(0, 3)

    x = grouped((x[:, :, 0] + position).permute(0, 2, 3, 1))
    theta = config.get("rope_parameters", {}).get("rope_theta", 10000.0)
    inv = 1 / theta ** (torch.arange(0, dim // 2, 2, dtype=torch.float32) / (dim // 2))
    axes = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    angles = (grouped(torch.stack(axes, -1))[:, :, None] * inv).flatten(1)
    cos, sin = angles.cos()[:, None], angles.sin()[:, None]

    def rotate(t):
        left, right = t.chunk(2, -1)
        return torch.cat((left * cos - right * sin, right * cos + left * sin), -1)

    for layer in range(config["depth"]):
        b = f"blocks.{layer}"
        qkv = linear(norm(x, b + ".norm1"), b + ".attn.qkv")
        q, k, v = qkv.reshape(-1, 3, heads, dim).unbind(1)
        attention = F.scaled_dot_product_attention(
            rotate(q).transpose(0, 1)[None],
            rotate(k).transpose(0, 1)[None],
            v.transpose(0, 1)[None],
        )
        x = x + linear(attention[0].transpose(0, 1).reshape(-1, hidden), b + ".attn.proj")
        mlp = linear(norm(x, b + ".norm2"), b + ".mlp.linear_fc1")
        x = x + linear(F.gelu(mlp, approximate="tanh"), b + ".mlp.linear_fc2")
    x = norm(x, "merger.norm").reshape(-1, hidden * merge**2)
    return linear(F.gelu(linear(x, "merger.linear_fc1")), "merger.linear_fc2").bfloat16()


def main():
    parser = argparse.ArgumentParser(description="用 PyTorch 在 CPU 计算 Qwen4 的图像嵌入")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.model / "config.json").read_text())["vision_config"]
    processor = json.loads((args.model / "preprocessor_config.json").read_text())
    factor = config["patch_size"] * config["spatial_merge_size"]
    if any(d <= 0 or d % factor for d in (args.width, args.height)):
        parser.error(f"宽和高需为 {factor} 的正整数倍")
    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert("RGB").resize(
            (args.width, args.height), Image.Resampling.BICUBIC
        )
    rgb = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).view(args.height, args.width, 3)
    with ExitStack() as files:
        embeddings = encode(rgb, Checkpoint(args.model, files), config, processor)
    save_file({"rgb": rgb, "embeddings": embeddings}, args.out)
    print(f"{args.width}×{args.height}, {len(embeddings)} tokens, {embeddings.dtype}")


if __name__ == "__main__":
    main()
