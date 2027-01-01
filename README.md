<p align="center">
  <img src="docs/assets/flux.svg" width="100%" alt="Neutron Flux — a hardware-native LLM inference engine in Rust">
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
  &nbsp; / &nbsp; <a href="#quick-start">Quick start</a>
  &nbsp; / &nbsp; <a href="#backend-support">Backends</a>
  &nbsp; / &nbsp; <a href="docs/API.md">API</a>
  &nbsp; / &nbsp; <a href="#inside-the-engine">Architecture</a>
  &nbsp; / &nbsp; <a href="#on-the-bench">Measurements</a>
  &nbsp; / &nbsp; <a href="LICENSE">MITNC-1.0</a>
</p>

# Neutron Flux

**Neutron Flux is an LLM inference engine written in Rust.** One executable, `nflux`, runs a terminal chat or serves the OpenAI Chat Completions and Responses APIs.

The macOS build uses Metal on Apple Silicon. The [Linux build](docs/CUDA.md) uses CUDA on NVIDIA GPUs. Both backends read quantized checkpoints directly.

On an RTX PRO 6000 Blackwell, a single stream decoded **1,102.4 tok/s** at 4K in a repeated C++ passage (prefill **5,101 tok/s**; 1K prefill **6,428 tok/s**). A Chinese image critique with temperature 1.0 reached **457.9 tok/s** at 3,428 input tokens (short Chinese chat **472.3 tok/s**). All numbers are medians of seven runs. [See the full measurements](docs/BENCHMARKS.md#nvidia-g4).

Both the G4 and a 48 GiB M4 Pro processed **262,016 input tokens and generated 128 more** in one request. Neutron Flux can [share a long document between independent requests](#shared-prefixes) and [verify several draft tokens in one pass](docs/SPECULATIVE.md).

## Quick start

Use Rust 1.90 or newer. Cargo builds one native backend into `nflux` for the target platform.

* **Apple Silicon** requires an Xcode installation that supports Metal 3.2. If `xcrun metal --version` reports a missing component, run `xcodebuild -downloadComponent MetalToolchain`.
* **Linux with NVIDIA** requires the CUDA toolkit, cuBLAS and a supported C++17 host compiler. We tested CUDA 13 on an RTX PRO 6000 Blackwell Server Edition and CUDA 12.8 and 13.2 on an [RTX 5090](docs/BENCHMARKS.md#rtx-5090). The [build](docs/CUDA.md#build-and-run) finds `nvcc` via `CUDA_HOME`, then `PATH`, then `/usr/local/cuda`. It targets visible GPUs by default. For cross-compilation, set `NFLUX_CUDA_ARCH` to the deployment target, such as `sm_120`.

```sh
git clone https://github.com/Proton1917/Neutron-Flux.git
cd Neutron-Flux
cargo build --release --locked
export PATH="$PWD/target/release:$PATH"
nflux backends
nflux devices
```

Use `release` for profiling with source line information. For distribution, run `cargo build --profile dist --locked` and use `target/dist/nflux`. Both profiles use the same optimizations. The linker strips symbols from the distribution binary.

`nflux backends` prints the [backend profile](#backend-support) as JSON without opening a checkpoint or initializing a GPU. `nflux devices` lists devices visible to this process, the default device, memory information and any availability errors.

Use `nflux inspect --model "$MODEL" --kv bf16 --decode mtp` to check a local checkpoint. The `compatibility` object reports the model and device checks separately, the requested and resolved options, and any rejection reasons. The `memory_estimate` object shows the logical KV capacity when the page layout is known. Use `run --stats` to see the [memory budget](docs/MEMORY.md) after loading. A successful check does not reserve memory for a session. Inspect `compatibility.compatible` before starting inference.

Point `MODEL` at a local checkpoint. Keep its index, weight shards, configuration and tokenizer together. The architecture comes from `config.json`. Inference runs without Python or the MLX runtime.

| Architecture | Tested weights | Decoder support |
| --- | --- | --- |
| [Qwen4 MoE](docs/QWEN4.md) · CUDA | [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai), MLX 4-bit | Plain and native MTP, BF16 KV, text and images |
| [Qwen4 MoE](docs/QWEN4.md) · Metal | AutoRound W4A16 and MLX 4-bit | Plain, MTP, DFlash2 and automatic depth selection |
| [Qwen text](docs/METAL.md#通用-qwen-文本推理) · Metal | Qwen2.5-0.5B-Instruct-8bit, Qwen3-0.6B-4bit, Qwen3.5-0.8B-4bit | Plain decoding, BF16 KV and prefix reuse on a virtualized Apple GPU |
| [Dense Llama](docs/LLAMA.md) · Metal | SmolLM2 135M Instruct, MLX 8-bit | Plain text generation, chat and prefix reuse |

```sh
export MODEL="/path/to/your/checkpoint"
nflux inspect --model "$MODEL"
nflux run --model "$MODEL" --prompt 'Return the capital city of Japan in one word.' --stats
```

Omit `--prompt` for an interactive session. Use `/clear` to start a fresh conversation and `/exit` to quit.

### Serve locally

```sh
nflux serve --model "$MODEL" --port 8080
```

The server listens on loopback. Add `--on-demand` to load weights on the first inference request and release them along with the KV cache when the last job finishes. Health checks and model discovery keep the weights unloaded. [macOS socket activation](docs/API.md#按需加载) can also start the server on the first connection.

Discover the model ID with the SDK, then stream a response.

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

### Read a screenshot

When `GET /v1/models` lists `image` under `capabilities`, send a local file as a data URL. The vision encoder runs on the same GPU as the language model. Put the image before the question so follow-up requests can reuse the image prefix.

```python
from base64 import b64encode
from pathlib import Path

png = b64encode(Path("screenshot.png").read_bytes()).decode("ascii")
answer = client.responses.create(
    model=model,
    input=[{"role": "user", "content": [
        {"type": "input_image", "image_url": f"data:image/png;base64,{png}", "detail": "auto"},
        {"type": "input_text", "text": "Read the table and identify its largest value."},
    ]}],
)
print(answer.output_text)
```

Use `low` for a faster preview or `high` for fine print. [Image input and caching](docs/API.md#图片输入) covers both APIs. Text-only prompts skip the image encoder.

### Choose a decoder

| Flag | How it runs |
| --- | --- |
| `--decode auto` | Default. Use an available native MTP head first. On Metal, an explicit `--draft` selects adaptive DFlash2. |
| `--decode plain` | The target model generates one token per step. |
| `--decode mtp` | Use the checkpoint's native MTP head. Qwen4 proposes up to seven tokens per round. |
| `--decode dflash2` · Metal | A [separate draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) proposes seven tokens at once. Pass its directory with `--draft` or place it in `Dflash2/` beside the target directory. |

## Inside the engine

`flux-runtime` schedules requests, batches work, reuses prefixes and controls decoding. Rust compiles this shared logic for each concrete backend using static dispatch. The backend owns device memory, session state and fused kernels.

| Component | What it does |
| --- | --- |
| **Model loading** | Reads the checkpoint configuration and Safetensors index. Model-specific code interprets tensor layouts, tokenization and attention rules. |
| **Metal execution** | Uses SIMD reductions for single-token projections and matrix instructions for prompt blocks. Weights keep their original precision. |
| **CUDA execution** | Replays short blocks with CUDA Graphs, groups prompt tokens by expert, and shares paged KV between branches. The target model scores the full vocabulary when verifying draft tokens. |
| **Metal memory** | Maps dense weights into shared Metal buffers. I/O workers fetch sparse embedding rows from SSD while the GPU computes the preceding layer. |
| **Generation** | Separates the target model from draft proposals. The target decides which tokens become part of the session. |
| **Serving** | Connects Chat Completions, Responses and [Pro-API](https://github.com/Proton1917/Pro-API) to a shared inference scheduler. |

### Backend support

`nflux backends` returns a JSON array. The `name` field identifies a compiled backend. The default `--backend auto` selects a compatible executor at startup. An explicit name pins the executor. The `ple` field lists sparse embedding read modes. Each entry in `models` maps architectures to valid `--kv` and `--decode` choices.

| Platform and backend | Architecture | KV cache | Decoders |
| --- | --- | --- | --- |
| macOS · [Metal](docs/METAL.md) | `Qwen4Moe` | `bf16`, `int8` | `plain`, `mtp`, `dflash2` |
| macOS · Metal | `Llama` | `bf16`, `int8` | `plain` |
| macOS · Metal | `Qwen2`, `Qwen3`, `Qwen3Moe`, `Qwen35` | `bf16` | `plain` |
| Linux · [CUDA](docs/CUDA.md) | `Qwen4Moe` | `bf16` | `plain`, `mtp` |
| Linux · CUDA | `Qwen35` | `bf16`, `fp8` | `plain`, `mtp` |
| Linux · CUDA | `Llama`, `Qwen2`, `Qwen3`, `Qwen3Moe` | `bf16`, `fp8` | `plain` |

The [experimental Metal Qwen path](docs/METAL.md#通用-qwen-文本推理) accepts BF16 and MLX affine 4/8-bit Safetensors for text generation, including Qwen2.5 and dense or MoE Qwen3.5. The MoE kernels have synthetic GPU coverage. Full-size MoE checkpoints still need device validation.

`Qwen35` covers the `qwen3_5` family of model types. On Linux, `--kv fp8` is available for this family. Qwen4 MoE requires `--kv bf16`. At load time, `--decode auto` selects a path using the backend profile, checkpoint and draft settings.

On CUDA, `nflux inspect --model "$MODEL"` reports the GPU's SM count, L2 size and [dispatch policy](docs/CUDA.md#device-aware-dispatch). At startup, `nflux serve` reports the active request limit for the loaded model. The runtime checks memory again for each prompt.

To add a backend, implement the [execution traits](crates/flux-runtime/src/executor.rs) in a separate crate and select it at compile time with `Runtime::load_with::<MyModel>`. Native Windows CUDA, AMD ROCm and Huawei Ascend still require platform support. See the [backend integration guide](docs/ARCHITECTURE.md#接入新的计算后端) and [validation instructions](validation/README.md).

### Shared prefixes

In a [long-document test](validation/long_context.py), a first request with 258,577 input tokens took 389.13 seconds to return the license year. Two concurrent queries then read different passages from the same document. Each reused **258,551 tokens**, including 126 full KV pages and 503 tokens in the last page. Each branch copies the partial page when it starts to write.

<p align="center">
  <img src="docs/assets/shared-prefix.svg" width="100%" alt="Two queries shared 258,551 tokens. The Rust edition query took 0.376 seconds and the page size query took 0.424 seconds.">
</p>

These are complete client timings for two short answers, nine and five tokens respectively. The Metal run used [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai), INT8 KV and MTP. To reuse a prefix, put the shared material first and the question last. Changes to the system message or tool list can change the encoded prefix. [API examples and cache accounting](docs/API.md)

## On the bench

### NVIDIA RTX PRO 6000 Blackwell

One GPU on Colab G4 · MLX 4-bit · BF16 KV · native MTP · 128 generated tokens per request

| Input | Workload | Median prefill, tok/s | Median decode, tok/s | Decode range |
| ---: | --- | ---: | ---: | ---: |
| 1,024 | Code, greedy | 6,428 | 490.52 | 490.39–490.71 |
| 4,096 | Code, greedy | 5,101 | 1,102.38 | 1,101.55–1,103.34 |
| 8,192 | Code, greedy | 4,785 | 572.02 | 571.82–572.37 |
| 16,384 | Code, greedy | 4,603 | 526.86 | 526.80–527.00 |
| 3,428 | Image and text, temperature 1.0 | — | 457.89 | 431.39–553.79 |

The code tests start with an empty KV cache. The 4K passage repeats C++ bindings, where the model committed 5.77 tokens per round (all 512 short-input output IDs match plain decoding). The image request used top-p 0.95 and top-k 20 with lossless multi-branch tree verification and committed 2.19 tokens per round. Decode counts the 127 intervals following the first token. [CUDA setup and validation](docs/CUDA.md)

### Apple Silicon

Apple M4 Pro · 20 GPU cores · 48 GiB unified memory · macOS 27.2.1

**At 200,000 input tokens, the first token arrived in 240.66 seconds. The next 127 took 1.06 seconds.** The table separates the cost of reading the prompt from the speed of generating a response on one stream.

We tested the [MTP path in 3bb54c1](https://github.com/Proton1917/Neutron-Flux/tree/3bb54c1790ad5a4baa220fc5bf134d9ee0ecce8a) with [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai), MLX 4-bit v1.4, BF16 KV and 1,024-token prefill chunks. Each request read Code (Mixed) from scratch and continued it for 128 tokens with greedy decoding. We timed seven runs per length through 16K after two warmups, and three runs per length from 32K onward. Decode speed counts the 127 intervals after the first token.

| Input tokens | Median prefill, tok/s | Median decode, tok/s | Decode range | Metal allocation |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 921.65 | 111.35 | 108.56–114.46 | 19.04 GiB |
| 4,096 | 891.08 | 156.82 | 155.71–163.70 | 19.13 GiB |
| 8,192 | 882.77 | 102.72 | 101.40–105.47 | 19.21 GiB |
| 16,384 | 875.94 | 107.25 | 105.92–111.41 | 19.39 GiB |
| 32,768 | 863.52 | 115.36 | 114.44–117.36 | 19.75 GiB |
| 65,536 | 863.56 | 106.86 | 106.58–111.56 | 20.46 GiB |
| 131,072 | 845.75 | 118.57 | 117.34–123.57 | 21.87 GiB |
| 200,000 | 831.06 | 120.29 | 116.59–124.42 | 23.34 GiB |

At 4,096 tokens the model continued repetitive C++ bindings and committed 5.52 tokens per verification round. At 8,192 it continued minified JavaScript and committed 1.98. All 33,277 memory-pressure samples were normal, with no increase in swap. Metal allocation includes mapped weights.

In a separate **256K window** run with BF16 KV, the first token took 343.36 seconds for 262,016 input tokens. [Benchmark notes](docs/BENCHMARKS.md) cover the input file, fixed prefix, timing boundaries, short and long runs, and comparisons with oMLX.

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

The AutoRound checkpoint keeps most dense projections in BF16. [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) uses [MLX 4-bit affine weights](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit/tree/f9b932ee7645d037399fa11764d252feceec9bef) and a separate MTP head. It is a modified model with its own behavior and [attribution terms](THIRD_PARTY.md). Both formats run on the same native Metal backend.

For each Qwen4 checkpoint, a 34-token [native vs. CPU comparison](validation/README.md) with BF16 KV matched all 1,360 expert sets, 340 sparse-attention selections and 34 top predictions. For SmolLM2, an English answer and a Python continuation matched an independent Transformers run. The Python programs in `validation/` exercise the reference models and the public API.

See [benchmark methodology](docs/BENCHMARKS.md) for measured generation speed, cache behavior and memory pressure. The [roadmap](docs/ROADMAP.md) separates current support from long-context and performance targets.

## License

Neutron Flux uses the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). Section 2 excludes Anthropic and the other parties it defines from the license grant. [Third-party dependencies and model weights](THIRD_PARTY.md) retain their own licenses.
