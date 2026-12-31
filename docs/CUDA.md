# Neutron Flux on NVIDIA GPUs

On Linux, `nflux` uses CUDA for language model inference and the Qwen4 vision encoder. Rust handles model inspection, tokenization, sparse embedding reads, session scheduling, sampling and HTTP. CUDA Graphs replay short decode and verification blocks. The same `nflux` binary provides the CLI and the loopback server.

## Backend profile

Run `nflux backends` to read the compiled profile without loading weights or initializing the GPU. The Linux build accepts `--backend cuda` and uses `mmap` for PLE. Check the `models` entry for your architecture before selecting a KV format or decoder.

| Architecture in the profile | KV formats | Decoders | Maximum prefill chunk |
| --- | --- | --- | ---: |
| `Qwen4Moe` | `bf16` | `plain`, `mtp` | 2,048 |
| `Qwen35` | `bf16`, `fp8` | `plain`, `mtp` | 4,096 |
| `Llama`, `Qwen2`, `Qwen3`, `Qwen3Moe` | `bf16`, `fp8` | `plain` | 4,096 |

The loader checks the architecture and requested settings before opening the device. The standard model path handles the last two rows and uses 256-position KV pages. The Qwen4 path requires MLX affine weights and uses 2,048-position pages. Both paths default to 1,024-token prefill chunks. With `--decode auto`, native MTP requires support in both the profile and the checkpoint metadata.

## Build and run

The tested host was a Linux Colab G4 with one NVIDIA RTX PRO 6000 Blackwell Server Edition, 97,887 MiB of reported VRAM, compute capability 12.0, driver 580.82.07, CUDA Toolkit 13.0.88, GCC 13.3 and Rust 1.96. Set `CUDA_HOME` to the toolkit directory. The build uses its `bin/nvcc`, CUDA runtime and cuBLAS. The kernels require compute capability 8.0 or newer. The hardware measurements below apply to G4.

```sh
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NFLUX_CUDA_ARCH=sm_120
cargo build --release --locked
export PATH="$PWD/target/release:$PATH"
nflux backends
export MODEL=/path/to/your/checkpoint
nflux inspect --model "$MODEL"
nflux run --model "$MODEL" --backend cuda --decode mtp --stats \
    --prompt 'Write a Python function that performs a binary search.'
nflux serve --model "$MODEL" --backend cuda --context-length 262144 --port 8080
```

For a smaller distribution binary, build with `cargo build --profile dist --locked` under the same CUDA environment and run `target/dist/nflux`. The host linker strips symbols. Both binaries require the CUDA runtime, cuBLAS and cuBLASLt shared libraries on the target host.

Omit `NFLUX_CUDA_ARCH` for native detection. The [build script](../crates/flux-cuda/build.rs) selects `sm_120a` for `sm_120` or a detected compute capability of 12.0. The tested checkpoint is [Qwen4-35B-A3B-Unbound by nokeep, MLX 4-bit v1.4](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit/tree/f9b932ee7645d037399fa11764d252feceec9bef). Use a complete local snapshot, including `model-mtp.safetensors` for MTP and the image processor configuration for vision. The model ID comes from the checkpoint or directory and can be set with `--served-model-name`. Weights retain their original license and [attribution](../THIRD_PARTY.md).

| Qwen4 MoE on CUDA | Current implementation |
| --- | --- |
| Weights | Qwen4 MoE, MLX affine 4-bit routed experts, checkpoint-specific 4-bit and 8-bit projections |
| Decode | `auto`, `plain`, `mtp` |
| Context | Paged BF16 KV, sparse indexing, copy-on-write branches |
| Modalities | Text and inline images, with vision weights loaded on the first image request |
| Clients | [Chat Completions and Responses](API.md), streaming, reasoning effort, function calls, Pro |
| Benchmarks | `--suite corpus`, `--suite prefix`, `--suite full` |

## Device-aware dispatch

`nflux inspect --model "$MODEL"` reports `cuda.sm_count`, `cuda.l2_bytes` and `cuda.dispatch`. `nflux backends` describes the binary and runs without a device. The CUDA worker reads the current device properties at startup and reuses them during graph capture and execution.

The default `NFLUX_CUDA_DISPATCH=auto` scales the FP8 Split-K, Move-37 and packed matrix launch thresholds with the number of streaming multiprocessors (SMs). For example, with 176 thread blocks and at least 16 reduction groups, the FP32 accumulation path selects four splits at 188 SMs and two at 170 SMs. The BF16 output path always uses a single writer. The intermediate precision rule stays fixed across devices.

For weights that need unpacking, the [host policy](../crates/flux-cuda/kernels/dispatch.h) targets half the L2 capacity per temporary strip, subject to scratch capacity and row alignment. Direct cuBLASLt weights bypass this step. Algorithm choices and shared memory setup are scoped to each engine.

Use `NFLUX_CUDA_DISPATCH=baseline` to compare against the original 188-SM thresholds and scratch limits. Both modes use the same memory admission policy. After model loading, `nflux serve` prints `active_limit` based on available memory, initial per-session allocations and one writable KV page. Longer prompts, images and speculative state may reduce feasible concurrency further. See [the comparison procedure](../validation/README.md#cuda-调度对照) for correctness and timing checks.

## KV pages, replay and projection padding

Standard attention uses 256 tokens per KV page by default. Set `NFLUX_CUDA_KV_PAGE_TOKENS` to `32`, `64`, `128` or `256` **at build time**. The Rust allocator reads the compiled page geometry through the existing backend API. Smaller pages reduce unused space at the end of a sequence and the bytes copied on a shared tail write. They increase page table size and allocation frequency. The separate sparse backend retains its own page layout.

For standard decode, the longest visible sequence in the batch bounds the split count. The planner only drops empty trailing partitions. Each captured graph is keyed by its split count, batch shape and output modes. Verification and device-driven draft loops retain their original grids. A full graph cache runs new shapes eagerly until they recur, then evicts the least recently used graph. Intermediate attention, recurrent, MLP and expert outputs share one aligned allocation on the compute stream. Replay state and residuals remain separate.

With prefix caching disabled, greedy CUDA prefill can return one masked token ID. Cacheable requests retain the last dense logits for reuse under different sampling settings. KV admission reserves shared pages that may be rewritten, including the previous token for native MTP. The runtime releases each reservation as the session materializes the page.

`NFLUX_CUDA_LT_PAD=1` opts into padding direct FP4 and per-tensor FP8 projections to multiples of 16 at runtime. Existing alignment, size and scratch checks still apply. Unaligned input counts must be between 16 and 127 with at most 12.5% extra rows. The kernel quantizes real rows, zeroes the tail, stages the result in scratch and copies back only the valid rows. This changes activation arithmetic relative to the fallback. Validate logits and token IDs with the [A/B procedure](../validation/README.md#cuda-分页与投影补齐) before evaluating timing. The default is off.

## NVFP4 experiments

Both switches default to `0`. Set one to `1` before loading the model. The [A/B procedure](../validation/README.md#nvfp4-实验) holds device dispatch at `auto` and checks the generated token IDs.

* `NFLUX_NVFP4_LT_TUNE` times up to six cuBLASLt algorithms on the first eligible direct NVFP4 projection for each shape and output type. This requires at least 512 input rows, the usual FP4 alignment and a 256-byte aligned output. The engine never benchmarks during CUDA Graph capture. It keeps the original algorithm unless a candidate reduces the median GPU time by more than 3% over three timed launches after warmup. This adds first-use latency. Selection is local to the engine.
* `NFLUX_NVFP4_MTP_FIXED5` requests five draft tokens on each single-stream greedy MTP round of a dense NVFP4 model, subject to the remaining output budget and context checks. It bypasses adaptive shortening and confidence cutoffs. Target verification, rejection and state commit use the normal path. Positive-temperature sampling keeps the adaptive policy.

## What a decode step does

The following example uses the Qwen4 MoE checkpoint above. The [shared runtime](ARCHITECTURE.md) dispatches directly to the compiled CUDA model for prefill, decoding and verification.

During prefill the GPU groups tokens by routed expert. Up to eight slots share each unpacked weight. Dense prompt projections use FP32 cuBLAS matrices expanded once from the checkpoint. Small blocks read packed weights directly and keep the same floating-point reduction order in verification and single-token decoding.

Each branch owns the Gated DeltaNet state and convolution history. The target model can verify an anchor and seven draft tokens together. It records intermediate recurrent states during verification. On rejection it restores the accepted state, shortens the logical position, and reuses the corresponding KV and convolution history. The rolling history retains nine prior positions plus space for seven speculative positions.

Each KV page spans 2,048 positions. Four consecutive positions form an index group. Up to 512 complete groups fit in one attention window, together with the unfinished group. At 2,052 visible tokens the indexer first selects a subset. It locates the 512th score by refining a histogram over the bytes of nonnegative FP32 scores. Ties favor the earlier group. Short queries split the selected KV into 64-key tiles and combine their local softmax statistics.

### Sampling and host traffic

For positive temperatures and `1 ≤ top_k ≤ 64`, ordinary chat selects the highest scoring tokens on the GPU after applying the tool delimiter mask. The CPU receives pairs of FP32 score and 32-bit token ID. For `top_k=20` this is **160 bytes per output row**, compared with 993,280 bytes for the dense 248,320-entry logits. Temperature and nucleus truncation use the same CPU normalization as the dense path. Active tool constraints, frequency or presence penalties, unrestricted sampling and larger K values retain the dense target path. A cached final shortlist is keyed by K and its mask.

MTP uses a separate proposal distribution. For each positive-temperature step it samples from a normalized shortlist and reports the actual probabilities of the intervals used to draw the token. The runtime compares the proposal with the target distribution and samples from the positive residual on a rejection. The draft search range follows recent vocabulary usage and includes recent tokens outside that range. The target always scores the full vocabulary. Changing the proposal can change the sequence produced with a fixed seed while preserving the target sampling rule.

## Measurements

The [G4 results](BENCHMARKS.md#nvidia-g4) separate greedy code continuation from temperature-1 chat. Rates count accepted output tokens on one stream. The timing window for decode begins at the first output. Prefill, model loading and total request time are reported separately.

## Validation on a CUDA host

Set `MODEL` and `CUDA_HOME` as above. The CPU reference scripts use PyTorch, Safetensors and Pillow. The test below takes one real input from the checkpoint and a local image. Set `IMAGE` to its path. The CUDA text checker accepts multiple trace paths separated by a colon on Linux. The runtime sampling tests read a single trace file.

```sh
mkdir -p .work
export TMPDIR="$PWD/.work"
export NEUTRON_FLUX_MODEL="$MODEL"
export NEUTRON_FLUX_TRACE="$PWD/.work/single.safetensors"
export NEUTRON_FLUX_VISION_REFERENCE="$PWD/.work/vision.safetensors"
python -B validation/qwen4_reference.py --model "$MODEL" --tokens 248045 \
    --kv bf16 --out "$NEUTRON_FLUX_TRACE"
python -B validation/vision_reference.py --model "$MODEL" --image "$IMAGE" \
    --width 640 --height 352 --out "$NEUTRON_FLUX_VISION_REFERENCE"
cargo test --release --locked -p flux-cuda --lib -- --ignored --nocapture --test-threads=1 --skip standard_
cargo test --release --locked -p flux-runtime --lib -- --ignored
```

The GPU checks compare router sets, logits and vision embeddings against CPU traces. They also compare two-to-eight-row verification across the first KV page boundary with single steps and check partial commits. The sampling check compares GPU Top-1, Top-20 and Top-64 against stable full-vocabulary sorting with two masked tokens. With the server running, use `python -B validation/openai_sdk.py` for the two protocols, cancellation, tools and Pro.

For a standard model, set `STANDARD_MODEL` to its checkpoint and run both batch tests serially. The graph test crosses page and split boundaries with unequal sequence lengths and changes the token mask during replay. Set `NEUTRON_FLUX_STD_REFERENCE` only when you have a matching reference file containing `input_ids` and `logits`. Repeat with `NEUTRON_FLUX_KV=fp8` to exercise FP8 KV.

```sh
NEUTRON_FLUX_MODEL="$STANDARD_MODEL" NEUTRON_FLUX_KV=bf16 \
  cargo test --release --locked -p flux-cuda --lib standard_ -- --ignored --nocapture --test-threads=1
```

To measure ordinary sampling, save each OpenAI `messages` array in a separate JSON file. The example interleaves the files, runs two warmups then seven measured passes, and records actual output IDs, accepted draft counts, cached tokens and timing. It uses temperature 1.0, top-p 0.95, top-k 20 and 128 output positions. Run the two commands separately from the server so they have exclusive use of the GPU.

```sh
cargo run --release --locked -p flux-bench --example chat_sampling -- plain text.json image.json
cargo run --release --locked -p flux-bench --example chat_sampling -- mtp text.json image.json
```
