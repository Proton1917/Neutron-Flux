<p align="center">
  <img src="docs/assets/flux.svg" width="100%" alt="Neutron Flux — a hardware-native LLM inference engine in Rust">
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
  &nbsp; / &nbsp; <a href="#quick-start">Quick start</a>
  &nbsp; / &nbsp; <a href="docs/API.md">API</a>
  &nbsp; / &nbsp; <a href="#inside-the-engine">Architecture</a>
  &nbsp; / &nbsp; <a href="#on-the-bench">Measurements</a>
  &nbsp; / &nbsp; <a href="LICENSE">Apache 2.0</a>
</p>

# Neutron Flux

**Neutron Flux is a Rust inference engine for running large language models on local hardware.** Its command line is `nflux`. The first backend targets Apple Silicon with hand-written Metal kernels and direct access to unified memory.

What does it take to fit a 256K conversation on a laptop? For the first model we tested, the sparse embedding table alone occupies 12.80 GB. One token uses only **1,280 bytes** of it. Neutron Flux reads those rows from SSD while the first layer runs, leaving more unified memory for the model and its KV cache.

On an M4 Pro with 48 GiB of memory, the engine has processed **262,016 input tokens and generated 128 more** in a single request. [See the timings and limits of that run.](#on-the-bench)

## Quick start

Build on an Apple Silicon Mac with Rust 1.90+ and an Xcode installation that supports Metal 3.2. The release binary embeds the compiled shaders. If `xcrun metal --version` reports a missing component, install it with `xcodebuild -downloadComponent MetalToolchain`.

```sh
git clone https://github.com/Proton1917/Neutron-Flux.git
cd Neutron-Flux
cargo build --release --locked
export PATH="$PWD/target/release:$PATH"
```

Point `MODEL` at a local [supported checkpoint](docs/QWEN4.md). Keep its index, weight shards, configuration and tokenizer together.

```sh
export MODEL="$HOME/weights/Qwen4-35B-A3B/Unbound-MLX-4bit"
nflux inspect --model "$MODEL"
nflux run --model "$MODEL" --prompt 'Return the capital city of Japan in one word.' --stats
```

The model returned `Tokyo` in the local SDK test. Omit `--prompt` for an interactive session. Use `/clear` to start a fresh conversation and `/exit` to quit.

### Serve locally

```sh
nflux serve --model "$MODEL" --backend metal --port 8080
```

The server listens on loopback. Discover its model ID with the SDK, then stream a response.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
model = client.models.list().data[0].id
for event in client.responses.create(
    model=model, input="Explain a KV cache in two sentences.", stream=True
):
    if event.type == "response.output_text.delta":
        print(event.delta, end="", flush=True)
```

### Choose a decoder

| Flag | How it runs |
| --- | --- |
| `--decode plain` | The target model generates one token per step. This is the default. |
| `--decode mtp` | The checkpoint's MTP head proposes up to seven tokens. Confidence controls how far it looks ahead. |
| `--decode dflash2` | A [separate draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) proposes seven tokens at once. Pass its directory with `--draft` or place it in `Dflash2/` beside the target directory. |
| `--decode auto` | The scheduler compares measured time per committed token and switches between plain decoding and DFlash2 when a draft is present. |

## Inside the engine

| Component | What it does |
| --- | --- |
| **Model loading** | Reads the checkpoint configuration and Safetensors index. Model-specific code interprets tensor layouts, tokenization and attention rules. |
| **Metal execution** | Uses SIMD reductions for single-token projections and matrix instructions for prompt blocks. Weights keep their original precision. |
| **Memory** | Maps dense weights into shared Metal buffers. A dedicated I/O worker fetches sparse embedding rows while the GPU computes the preceding layer. |
| **Generation** | Separates the target model from draft proposals. The target decides which tokens become part of the session. |
| **Serving** | Connects Chat Completions, Responses and [Pro-API](https://github.com/Proton1917/Pro-API) to a shared inference scheduler. |

## On the bench

Apple M4 Pro · 20 GPU cores · 48 GiB unified memory · macOS 27.2.1

The table shows **single runs** with [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai), MLX 4-bit v1.4. Each request continues the same Code (Mixed) corpus for 128 tokens using greedy decoding, adaptive MTP and no prefix reuse. Decode speed counts the 127 intervals after the first token. The text after each cutoff changes how many predictions the target accepts.

| Input tokens | KV | Prefill, tok/s | Decode, tok/s | Metal allocation |
| ---: | :--- | ---: | ---: | ---: |
| 1,024 | BF16 | 738.6 | 108.5 | 18.88 GiB |
| 4,096 | BF16 | 724.8 | 164.8 | 18.97 GiB |
| 8,192 | BF16 | 720.6 | 72.3 | 19.05 GiB |
| 200,000 | INT8 | 680.0 | 139.7 | 21.12 GiB |
| 262,016 | INT8 | 673.7 | 156.2 | 21.81 GiB |

The longest prompt took **388.93 seconds** to produce its first token. The two long requests showed normal system memory pressure throughout sampling and no increase in swap. INT8 KV can change predictions. The [benchmark notes](docs/BENCHMARKS.md) include the full command, context limits and comparisons.

<details>
<summary>Earlier component measurements on the AutoRound checkpoint</summary>

The first checkpoint was [AutoRound W4A16 G128 and INT4 PLE G32](https://huggingface.co/chwar102145/Qwen4-35B-A3B-W4A16-G128-AutoRound-INT4PLE-G32).

| Workload | Measurement |
| --- | ---: |
| Sequential GPU read of 1,017,114,624 bytes from the output head | **258.1 GB/s** |
| BF16 QKV projection, 512 × 2,048 input, 8,192 outputs | **3.01 TFLOP/s** |
| One routed MoE layer, 512 prompt tokens, 8 of 256 experts plus the shared expert | **6.99 ms** |
| Sparse embedding lookup, 16 rows, warm application cache | **13.75 µs** |

GPU figures use Metal timestamps after two warmups and seven timed runs. The lookup figure is the median request-to-result latency over 896 token lookups. End-to-end generation also includes attention, recurrent updates, synchronization and sampling.

</details>

## Development status

The engine reads two Qwen4 checkpoint formats directly. The AutoRound checkpoint keeps most dense projections in BF16. [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) uses [MLX 4-bit affine weights](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit/tree/f9b932ee7645d037399fa11764d252feceec9bef) and a separate MTP head. It is a modified model with its own behavior and [attribution terms](THIRD_PARTY.md). Both formats run on the same native Metal backend.

For each checkpoint, a 34-token [native vs. CPU comparison](validation/README.md) with BF16 KV matched all 1,360 expert sets, 340 sparse-attention selections and 34 top predictions. The Python programs in `validation/` exercise the reference model and the public API.

See [benchmark methodology](docs/BENCHMARKS.md) for measured generation speed, cache behavior and memory pressure. The [roadmap](docs/ROADMAP.md) separates current support from long-context and performance targets.

## License

Neutron Flux is licensed under [Apache License 2.0](LICENSE). Model weights are distributed separately by their publishers.
