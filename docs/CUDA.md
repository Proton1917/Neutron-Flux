# Neutron Flux on NVIDIA GPUs

The Linux backend runs the quantized language model and vision encoder in CUDA. Rust handles model inspection, tokenization, sparse embedding reads, session scheduling, sampling and HTTP. CUDA Graphs replay short decode and verification blocks. The same `nflux` binary provides the CLI and the loopback server.

## Build and run

The tested host was a Linux Colab G4 with one NVIDIA RTX PRO 6000 Blackwell Server Edition, 97,887 MiB of reported VRAM, compute capability 12.0, driver 580.82.07, CUDA Toolkit 13.0.88, GCC 13.3 and Rust 1.96. Set `CUDA_HOME` to the toolkit directory. The build uses its `bin/nvcc`, CUDA runtime and cuBLAS. The kernels require compute capability 8.0 or newer. The hardware measurements below apply to G4.

```sh
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NFLUX_CUDA_ARCH=sm_120
cargo build --release --locked
export PATH="$PWD/target/release:$PATH"
export MODEL=/path/to/your/checkpoint
nflux inspect --model "$MODEL"
nflux run --model "$MODEL" --backend cuda --decode mtp --stats \
    --prompt 'Write a Python function that performs a binary search.'
nflux serve --model "$MODEL" --backend cuda --context-length 262144 --port 8080
```

Omit `NFLUX_CUDA_ARCH` to compile for the GPU visible to `nvcc`. The tested checkpoint is [Qwen4-35B-A3B-Unbound by nokeep, MLX 4-bit v1.4](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit/tree/f9b932ee7645d037399fa11764d252feceec9bef). Use a complete local snapshot, including `model-mtp.safetensors` for MTP and the image processor configuration for vision. The model ID comes from the checkpoint or directory and can be set with `--served-model-name`. Weights retain their original license and [attribution](../THIRD_PARTY.md).

| Linux CUDA support | Current implementation |
| --- | --- |
| Weights | Qwen4 MoE, MLX affine 4-bit routed experts, checkpoint-specific 4-bit and 8-bit projections |
| Decode | `auto`, `plain`, `mtp` |
| Context | Paged BF16 KV, sparse indexing, copy-on-write branches, at most 1,024 prompt tokens per GPU block |
| Modalities | Text and inline images, with vision weights loaded on the first image request |
| Clients | [Chat Completions and Responses](API.md), streaming, reasoning effort, function calls, Pro |
| Benchmarks | `--suite corpus`, `--suite prefix`, `--suite full` |

## What a decode step does

During prefill the GPU groups tokens by routed expert. Up to eight slots share each unpacked weight. Dense prompt projections use FP32 cuBLAS matrices expanded once from the checkpoint. Small blocks read packed weights directly and keep the same floating-point reduction order in verification and single-token decoding.

Each branch owns the Gated DeltaNet state and convolution history. The target model can verify an anchor and seven draft tokens together. It records intermediate recurrent states during verification. On rejection it restores the accepted state, shortens the logical position, and reuses the corresponding KV and convolution history. The rolling history retains nine prior positions plus space for seven speculative positions.

Each KV page spans 2,048 positions. Four consecutive positions form an index group. Up to 512 complete groups fit in one attention window, together with the unfinished group. At 2,052 visible tokens the indexer first selects a subset. It locates the 512th score by refining a histogram over the bytes of nonnegative FP32 scores. Ties favor the earlier group. Short queries split the selected KV into 64-key tiles and combine their local softmax statistics.

### Sampling and host traffic

For positive temperatures and `1 ≤ top_k ≤ 64`, ordinary chat selects the highest scoring tokens on the GPU after applying the tool delimiter mask. The CPU receives pairs of FP32 score and 32-bit token ID. For `top_k=20` this is **160 bytes per output row**, compared with 993,280 bytes for the dense 248,320-entry logits. Temperature and nucleus truncation use the same CPU normalization as the dense path. Active tool constraints, frequency or presence penalties, unrestricted sampling and larger K values retain the dense target path. A cached final shortlist is keyed by K and its mask.

MTP uses a separate proposal distribution. For each positive-temperature step it samples from a normalized shortlist and reports the actual probabilities of the intervals used to draw the token. The runtime compares the proposal with the target distribution and samples from the positive residual on a rejection. The draft search range follows recent vocabulary usage and includes recent tokens outside that range. The target always scores the full vocabulary. Changing the proposal can change the sequence produced with a fixed seed while preserving the target sampling rule.

## Measurements

The [G4 results](BENCHMARKS.md#nvidia-g4) separate greedy code continuation from temperature-1 chat. Rates count accepted output tokens on one stream. The timing window for decode begins at the first output. Prefill, model loading and total request time are reported separately.

## Validation on a CUDA host

Set `MODEL` and `CUDA_HOME` as above. The CPU reference scripts use PyTorch, Safetensors and Pillow. The test below takes one real input from the checkpoint and a local image. Set `IMAGE` to its path. The text checker accepts multiple trace paths separated by a colon on Linux.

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
cargo test --release --locked -p flux-cuda --lib -- --ignored --nocapture --test-threads=1
cargo test --release --locked -p flux-runtime --lib -- --ignored
```

The GPU checks compare router sets, logits and vision embeddings against CPU traces. They also compare two-to-eight-row verification across the first KV page boundary with single steps and check partial commits. The sampling check compares GPU Top-1, Top-20 and Top-64 against stable full-vocabulary sorting with two masked tokens. With the server running, use `python -B validation/openai_sdk.py` for the two protocols, cancellation, tools and Pro.

To measure ordinary sampling, save each OpenAI `messages` array in a separate JSON file. The example interleaves the files, runs two warmups then seven measured passes, and records actual output IDs, accepted draft counts, cached tokens and timing. It uses temperature 1.0, top-p 0.95, top-k 20 and 128 output positions. Run the two commands separately from the server so they have exclusive use of the GPU.

```sh
cargo run --release --locked -p flux-bench --example chat_sampling -- plain text.json image.json
cargo run --release --locked -p flux-bench --example chat_sampling -- mtp text.json image.json
```
