<p align="center">
  <img src="docs/assets/flux.svg" width="100%" alt="Neutron Flux — a hardware-native LLM inference engine in Rust">
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
  &nbsp; / &nbsp; <a href="#inside-the-engine">Architecture</a>
  &nbsp; / &nbsp; <a href="#on-the-bench">Measurements</a>
  &nbsp; / &nbsp; <a href="LICENSE">Apache 2.0</a>
</p>

# Neutron Flux

**Neutron Flux is a Rust inference engine for running large language models on local hardware.** Its command line is `nflux`. The first backend targets Apple Silicon with hand-written Metal kernels and direct access to unified memory.

The first test case is a 37.85 GB checkpoint on a Mac with 48 GiB of memory. The interesting question is which bytes have to move for each new token. A 12.80 GB embedding table contributes just **1,280 bytes** to one step. A single projection at the output reads nearly **1 GiB**. Those two operations call for very different memory policies.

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

The first checkpoint under test is **Qwen4-35B-A3B**, with [AutoRound W4A16 G128 and INT4 PLE G32](https://huggingface.co/chwar102145/Qwen4-35B-A3B-W4A16-G128-AutoRound-INT4PLE-G32). These are component measurements from that checkpoint.

| Workload | Measurement |
| --- | ---: |
| Sequential GPU read of 1,017,114,624 bytes from the output head | **258.1 GB/s** |
| BF16 QKV projection, 512 × 2,048 input, 8,192 outputs | **3.01 TFLOP/s** |
| One routed MoE layer, 512 prompt tokens, 8 of 256 experts plus the shared expert | **6.99 ms** |
| Sparse embedding lookup, 16 rows, warm application cache | **13.75 µs** |

GPU figures use Metal timestamps after two warmups and seven timed runs. The lookup figure is the median request-to-result latency over 896 token lookups. End-to-end generation also includes attention, recurrent updates, synchronization and sampling.

## Development status

The Apple Silicon backend is in active development. The current validation work compares the native kernels with independent CPU calculations on the same checkpoint, including expert selection, recurrent state, sparse attention and final logits. Python is used for reference calculations. The inference runtime is Rust and Metal.

## License

Neutron Flux is licensed under [Apache License 2.0](LICENSE). Model weights are distributed separately by their publishers.
