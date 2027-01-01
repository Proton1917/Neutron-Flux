# Qwen4 G64 projection benchmarks

## Measurement boundary

The fixture replays the GDN output projection from layer 0 of Qwen4-35B-A3B-Unbound MLX 4-bit on an RTX 5090 with CUDA 12.8.93. It reads the checkpoint’s 2,048 × 4,096 output matrix, including the original INT4 values and BF16 scales and biases. It uses the first 1, 2, 4 or 8 rows of FP32 CPU reference activations for input token IDs 101–109. All variants consume the same device buffers with the production dual-FP16 packing and FP32 group sums. The timed region excludes model loading, the preceding GDN gate, graph construction and host copies.

The [Network::forward path](../../crates/flux-cuda/kernels/network.cuh) passes `after.fast_ready(true)` to [Gdn::run](../../crates/flux-cuda/kernels/recurrent.cuh). The layer’s three MLP hyper-connection matrices are affine G64 INT4, so [Mixer::fast_ready](../../crates/flux-cuda/kernels/linear.cuh) accepts them. With up to eight rows and a packed output matrix, the projection produces eight partial sums. [Mixer::inject_and_mix](../../crates/flux-cuda/kernels/linear.cuh) folds these sums into the residual and prepares normalized activations for the next mixer.

The [Gdn::run_batch and Gdn::run_batch_pair paths](../../crates/flux-cuda/kernels/recurrent.cuh) call [linear](../../crates/flux-cuda/kernels/linear.cuh) with unpacked FP32 inputs. The comparison uses the same layer activations to isolate this dispatch. It does not simulate concurrent requests or measure an entire layer.

| Mode | Reference | Candidate |
| --- | --- | --- |
| `linear` | Production `linear`, including `prepare_x_k16` | `prepare_x_k16` and ordered GEMV |
| `split8` | `linear_out_split8` and `rms_pack_short<8>` | Ordered GEMV and `rms_pack_short<1>` |
| `warp4`, `warp8` | Explicit 4- or 8-warp `gemv_k16` with packed input | Ordered GEMV with packed input |

The ordered kernels distribute independent 64-column products among 32 warps per block, then replay the original four FP32 accumulation chains per output. They preserve the four-warp reduction order. Eight-warp and split-K reductions follow different orders.

The split-K comparison starts with the same packed post-gate input on both sides. It uses recorded residuals and raw block injection logits plus the checkpoint's BF16 normalization weights. To keep replays repeatable, both paths read an immutable residual and write the injected residual to a separate buffer. The production path updates it in place. The numerical check covers the injected residual and normalized FP32 output. Both paths also execute the packing stores. Downstream mixer projections are excluded.

## Layer-zero results

The captured `linear` graph contains `prepare_x_k16` (64 blocks, 128 threads) and `gemv_k16<4,4,false>` (128 blocks, 128 threads). With 170 SMs, [Dispatch::wide_packed](../../crates/flux-cuda/kernels/dispatch.h) sets the wide threshold to 116 blocks. This matrix has 128 blocks. Selecting `NFLUX_CUDA_DISPATCH=baseline` raises the threshold to 128 and the captured graph then uses `gemv_k16<8,4,false>` (128 blocks, 256 threads).

The short single-session graph contains `gemv_k16_splitk<8,4,4,true>` (128 × 8 blocks, 128 threads) and `rms_pack_short<8>` (4 × n blocks, 512 threads). The ordered replacement runs 128 blocks of 1,024 threads, followed by `rms_pack_short<1>`. For one row with rotating weights, its Rust implementation took 6.644 µs compared with 6.613 µs for split-K. The three paired speedups were 0.9954×, 0.9914× and 0.9958×. For eight rows the corresponding ratios were 1.1569×, 1.1582× and 1.1582×. These measurements cover isolated operations. They cannot establish end-to-end decode speed.

Each cell shows **reference µs → candidate µs (speedup)**. The reference is timed again alongside each candidate. Values are CUDA Event medians over 11 graph launches per implementation, alternating execution order after four warmups. The hot run repeats one 4.5 MiB weight bank for 64 steps. The rotating run cycles through 43 identically initialized banks twice (193.5 MiB, exceeding the 96 MiB L2 cache). The fixtures reuse activation buffers in both runs.

### Production entry points

| Path | Rows | Candidate | Hot | Rotating | Relative L2 vs reference | FP32 bit differences |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| linear | 1 | Rust | 10.6325 → 4.0040 (2.6555×) | 17.4742 → 5.6048 (3.1177×) | 0 | 0/2048 |
| linear | 1 | C++ | 10.6305 → 3.8185 (2.7839×) | 17.4977 → 5.7008 (3.0693×) | 0 | 0/2048 |
| linear | 2 | Rust | 10.6645 → 4.1115 (2.5938×) | 17.5375 → 5.3753 (3.2626×) | 0 | 0/4096 |
| linear | 2 | C++ | 10.6930 → 4.0810 (2.6202×) | 17.5687 → 5.7879 (3.0354×) | 0 | 0/4096 |
| linear | 4 | Rust | 11.0155 → 4.7420 (2.3230×) | 17.7857 → 5.5248 (3.2192×) | 0 | 0/8192 |
| linear | 4 | C++ | 11.0145 → 4.5480 (2.4218×) | 17.7916 → 5.9762 (2.9771×) | 0 | 0/8192 |
| linear | 8 | Rust | 11.8475 → 6.3275 (1.8724×) | 18.1310 → 6.4793 (2.7983×) | 0 | 0/16384 |
| linear | 8 | C++ | 11.8535 → 6.1995 (1.9120×) | 18.1823 → 6.9053 (2.6331×) | 0 | 0/16384 |
| split8 | 1 | Rust | 5.2345 → 4.8395 (1.0816×) | 6.6132 → 6.6437 (0.9954×) | 1.524972e-07 | 4109/16384 |
| split8 | 1 | C++ | 5.2325 → 4.6295 (1.1303×) | 6.6207 → 6.7155 (0.9859×) | 1.524972e-07 | 4109/16384 |
| split8 | 2 | Rust | 5.5130 → 4.9610 (1.1113×) | 6.7073 → 6.4439 (1.0409×) | 1.671596e-07 | 8232/32768 |
| split8 | 2 | C++ | 5.5110 → 4.9140 (1.1215×) | 6.7196 → 6.8640 (0.9790×) | 1.671596e-07 | 8232/32768 |
| split8 | 4 | Rust | 6.5795 → 5.6030 (1.1743×) | 7.2673 → 6.5976 (1.1015×) | 1.798073e-07 | 16605/65536 |
| split8 | 4 | C++ | 6.5680 → 5.3305 (1.2322×) | 7.2662 → 6.9619 (1.0437×) | 1.798073e-07 | 16605/65536 |
| split8 | 8 | Rust | 8.3285 → 7.1745 (1.1608×) | 8.7401 → 7.5550 (1.1569×) | 1.81802e-07 | 33401/131072 |
| split8 | 8 | C++ | 8.3245 → 6.9625 (1.1956×) | 8.7356 → 7.8783 (1.1088×) | 1.81802e-07 | 33401/131072 |

### Explicit controls

| Path | Rows | Candidate | Hot | Rotating | Relative L2 vs reference | FP32 bit differences |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| warp4 | 1 | Rust | 9.8610 → 3.2380 (3.0454×) | 16.4543 → 4.8770 (3.3738×) | 0 | 0/2048 |
| warp4 | 1 | C++ | 9.8600 → 3.0610 (3.2212×) | 16.4547 → 4.9027 (3.3563×) | 0 | 0/2048 |
| warp4 | 2 | Rust | 9.8900 → 3.3650 (2.9391×) | 16.4982 → 4.6478 (3.5497×) | 0 | 0/4096 |
| warp4 | 2 | C++ | 9.8615 → 3.3355 (2.9565×) | 16.5228 → 5.0192 (3.2919×) | 0 | 0/4096 |
| warp4 | 4 | Rust | 10.2465 → 4.0140 (2.5527×) | 16.6381 → 4.7565 (3.4980×) | 0 | 0/8192 |
| warp4 | 4 | C++ | 10.2760 → 4.1055 (2.5030×) | 16.6419 → 5.2179 (3.1894×) | 0 | 0/8192 |
| warp4 | 8 | Rust | 11.0115 → 5.6070 (1.9639×) | 16.8067 → 6.0912 (2.7592×) | 0 | 0/16384 |
| warp4 | 8 | C++ | 11.0125 → 5.2950 (2.0798×) | 16.8473 → 6.1991 (2.7177×) | 0 | 0/16384 |
| warp8 | 1 | Rust | 5.5755 → 3.2270 (1.7278×) | 9.0724 → 4.7754 (1.8998×) | 1.584031e-07 | 1680/2048 |
| warp8 | 1 | C++ | 5.5740 → 3.0295 (1.8399×) | 9.0746 → 4.9269 (1.8419×) | 1.584031e-07 | 1680/2048 |
| warp8 | 2 | Rust | 5.6210 → 3.3435 (1.6812×) | 9.0969 → 4.6136 (1.9718×) | 1.603367e-07 | 3361/4096 |
| warp8 | 2 | C++ | 5.6350 → 3.3475 (1.6833×) | 9.0913 → 5.0300 (1.8074×) | 1.603367e-07 | 3361/4096 |
| warp8 | 4 | Rust | 6.0850 → 3.9730 (1.5316×) | 9.1948 → 4.7572 (1.9328×) | 1.656397e-07 | 6784/8192 |
| warp8 | 4 | C++ | 6.0845 → 3.7345 (1.6293×) | 9.1926 → 5.1847 (1.7730×) | 1.656397e-07 | 6784/8192 |
| warp8 | 8 | Rust | 7.3015 → 5.5585 (1.3136×) | 9.7500 → 5.6692 (1.7198×) | 1.651656e-07 | 13606/16384 |
| warp8 | 8 | C++ | 7.2770 → 5.3960 (1.3486×) | 9.7574 → 6.0889 (1.6025×) | 1.651656e-07 | 13606/16384 |
| linear, baseline | 1 | Rust | 6.3745 → 4.0055 (1.5914×) | 10.0629 → 5.6022 (1.7962×) | 1.584031e-07 | 1680/2048 |
| linear, baseline | 1 | C++ | 6.3745 → 3.8265 (1.6659×) | 10.0685 → 5.6971 (1.7673×) | 1.584031e-07 | 1680/2048 |
| linear, baseline | 2 | Rust | 6.4370 → 4.1010 (1.5696×) | 10.1023 → 5.3440 (1.8904×) | 1.603367e-07 | 3361/4096 |
| linear, baseline | 2 | C++ | 6.4365 → 4.0690 (1.5818×) | 10.1213 → 5.7887 (1.7485×) | 1.603367e-07 | 3361/4096 |
| linear, baseline | 4 | Rust | 6.8840 → 4.7720 (1.4426×) | 10.2493 → 5.5066 (1.8613×) | 1.656397e-07 | 6784/8192 |
| linear, baseline | 4 | C++ | 6.8865 → 4.5460 (1.5148×) | 10.2173 → 5.9527 (1.7164×) | 1.656397e-07 | 6784/8192 |
| linear, baseline | 8 | Rust | 8.1080 → 6.3385 (1.2792×) | 10.8301 → 6.4714 (1.6735×) | 1.651656e-07 | 13606/16384 |
| linear, baseline | 8 | C++ | 8.1025 → 6.1895 (1.3091×) | 10.8130 → 6.9053 (1.5659×) | 1.651656e-07 | 13606/16384 |

Both ordered implementations matched every FP32 output bit of the explicit four-warp kernel and automatic `linear` path. The split-K and eight-warp references differ in rounding. Across the 40 comparisons the largest relative L2 error against independent CPU FP64 arithmetic was 8.14821e-7. The direct launch and the CUDA Graph replay produced identical FP32 outputs for each implementation. The split-K counts cover two arrays of 8,192 floats per token, the updated residual and its normalization.

## Reproduction

Build from the repository root. Use the same CUDA Toolkit for the fixture and both modules.

```sh
mkdir -p .work/q4-kernels
export TMPDIR="$PWD/.work/q4-kernels"
nvcc -std=c++17 -O3 -arch=native -Icrates/flux-cuda/kernels \
    validation/cuda-rust/q4_reference.cu -lcuda -lcublas -lcublasLt -o "$TMPDIR/q4_reference"
nvcc -std=c++17 -O3 -arch=native -Icrates/flux-cuda/kernels -ptx \
    validation/cuda-rust/q4_variants.cu -o "$TMPDIR/q4_variants.ptx"
arch=$(awk '$1 == ".target" {print $2; exit}' "$TMPDIR/q4_variants.ptx")
ptxas -O3 -arch="$arch" -e gemv_ordered_w32_n1,gemv_ordered_w32_n8 \
    "$TMPDIR/q4_variants.ptx" -o "$TMPDIR/q4_variants.cubin"
```

Set `MODEL` to the checkpoint directory, `TRACE` to the recorded layer inputs and `ORDERED` to the Rust PTX module. The [trace reader](q4_trace.py) specifies tensor names and shapes. The split-K test also reads `q4_l0_hc.safetensors` alongside the input trace.

```sh
for n in 1 2 4 8; do
    t=8
    if [ "$n" = 1 ]; then t=1; fi
    for mode in linear split8 warp4 warp8; do
        for module in "$ORDERED:gemv_ordered_$t" "$TMPDIR/q4_variants.cubin:gemv_ordered_w32_n$t"; do
            NFLUX_CUDA_DISPATCH=auto python -B validation/cuda-rust/q4_trace.py \
                "$MODEL" "$TRACE" "$TMPDIR/q4_reference" gemv "$module" "$n" 0 1024 "--gemv=$mode"
        done
    done
done
```

For the baseline dispatch control, repeat the `linear` test with `NFLUX_CUDA_DISPATCH=baseline`.

## Expert projections on recorded routes

The [expert kernels](simt/src/experts.rs) use the same layer-zero checkpoint as the GDN measurements. The [earlier comparison](results.md) measured `moe_up_grouped_rust` and a separate `prepare_down` + `moe_down_reuse` pair. The following measurements use two different implementations.

* **`expert_up_pair`** assigns eight warps to the gate matrix and eight to the up matrix. They share one barrier, then combine each output in the original eight-chain order and evaluate SiLU × up. The block has 512 threads, 50 registers per thread and 8 KiB of static shared memory.
* **`expert_down_direct`** packs the input inside the projection. A group of 1, 2, 3–4 or 5–8 routed rows uses 32, 16, 8 or 4 lanes per row respectively. Warp shuffles restore the K16 fragment layout. The code retains per-group dynamic scaling, both FP16 components and the original four FP32 accumulation chains. The block uses 128 threads, 64 registers per thread and 2 KiB of static shared memory.

Each launch covers one block per 16 output rows and one grid row per potential route plus one shared expert. Both candidates place the shared expert immediately after the active routed groups. With one input row, the routed slots directly select the experts. The fixture uses the production [MoE kernels](../../crates/flux-cuda/kernels/moe.cuh) with `WithShared=true`, two 512 × 2,048 matrices for the up projection and one 2,048 × 512 matrix for down. Both down implementations consume the same FP32 output of the production up kernel. The timings exclude routing, checkpoint packing, expert output mixing and host transfers.

**Correctness.** Three runs covered 1,728,000 FP32 outputs each. Every candidate output matched the corresponding production kernel bit for bit. The largest relative L2 error against independent FP64 CPU arithmetic was 5.493363e-7. Direct and graph execution matched. The four route selections below share their first row, so their n = 1 entries measure the same input.

**Performance.** The direct down projection was faster in 19 of 20 rotating-weight cases (median 1.104×) and 18 of 20 hot cases (1.220×). At eight fully repeated rows its rotating ratio fell to 0.854×. Every selected expert then processes eight rows, leaving four lanes per input row and no opportunity to distribute a row over more lanes. The paired up projection won 15 of 20 rotating cases (1.028×) and 13 hot cases (1.047×). Clumped routes at n = 2 and 4 regressed in the rotating comparison. Neither result supports a universal speedup.

Rotating timings in µs show **C++ → Rust**. Ratios are C++ time divided by Rust time. Each displayed time and ratio is the median of three independent measurements, each using 11 alternating graph trials. Weight banks rotate through more than twice the device L2 capacity. The expert count excludes the shared expert.

| Input | n | Experts | Up rotating µs | Up ratio | Up hot | Down rotating µs | Down ratio | Down hot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed | 1 | 8 | 8.705 → 8.457 | 1.029× | 1.035× | 5.255 → 4.767 | 1.101× | 1.214× |
| fixed | 2 | 14 | 13.945 → 14.104 | 0.988× | 1.167× | 8.365 → 7.585 | 1.101× | 1.223× |
| fixed | 4 | 16 | 15.168 → 15.152 | 1.001× | 0.895× | 9.480 → 8.089 | 1.173× | 1.116× |
| fixed | 8 | 25 | 24.047 → 22.151 | 1.086× | 1.044× | 14.355 → 11.698 | 1.227× | 1.309× |
| natural | 1 | 8 | 8.702 → 8.459 | 1.028× | 1.050× | 5.256 → 4.771 | 1.103× | 1.217× |
| natural | 2 | 15 | 14.516 → 14.455 | 1.004× | 1.002× | 8.656 → 7.751 | 1.116× | 1.220× |
| natural | 4 | 24 | 22.870 → 21.427 | 1.067× | 1.053× | 12.108 → 10.965 | 1.104× | 1.234× |
| natural | 8 | 50 | 40.154 → 39.403 | 1.019× | 0.938× | 21.268 → 19.924 | 1.067× | 1.223× |
| clumped | 1 | 8 | 8.701 → 8.460 | 1.028× | 1.051× | 5.257 → 4.767 | 1.102× | 1.220× |
| clumped | 2 | 11 | 11.353 → 13.062 | 0.869× | 1.162× | 7.582 → 6.587 | 1.151× | 1.191× |
| clumped | 4 | 12 | 12.711 → 13.541 | 0.939× | 0.932× | 8.850 → 7.252 | 1.222× | 1.258× |
| clumped | 8 | 19 | 17.478 → 17.179 | 1.017× | 0.967× | 12.200 → 10.284 | 1.186× | 1.187× |
| varied | 1 | 8 | 8.698 → 8.459 | 1.028× | 1.052× | 5.252 → 4.768 | 1.102× | 1.221× |
| varied | 2 | 16 | 14.952 → 15.140 | 0.988× | 0.996× | 8.802 → 7.944 | 1.108× | 1.185× |
| varied | 4 | 32 | 26.399 → 27.166 | 0.971× | 0.929× | 14.236 → 13.588 | 1.047× | 1.236× |
| varied | 8 | 64 | 50.291 → 48.948 | 1.027× | 0.888× | 25.503 → 24.721 | 1.032× | 1.250× |
| repeated | 1 | 8 | 8.704 → 8.456 | 1.029× | 1.051× | 5.257 → 4.766 | 1.104× | 1.221× |
| repeated | 2 | 8 | 9.137 → 8.724 | 1.047× | 1.219× | 5.626 → 4.951 | 1.136× | 0.972× |
| repeated | 4 | 8 | 10.407 → 8.701 | 1.196× | 1.432× | 5.834 → 5.225 | 1.117× | 1.048× |
| repeated | 8 | 8 | 10.312 → 8.700 | 1.185× | 1.122× | 8.302 → 9.722 | 0.854× | 0.982× |

### Reproducing the expert comparison

Use the fixture built above and a [SIMT module](build_simt.sh) containing both expert entries. The fixed trace comes from [q4_inputs.py](q4_inputs.py). The four other traces select rows from a single 256-token FP32 reference pass over the start of [network.cuh](../../crates/flux-cuda/kernels/network.cuh). Select rows after computing the causal activations. Each trace contains `moe_input` (FP32, 8 × 2,048) and `route_indices` (I64, 8 × 8), and the fixture uses its first n rows.

Set `LAB` to a working directory and `MODEL` to the checkpoint. The [fixed token list](../qwen4_router_reference.py) pins the source positions even when the CUDA source changes. Run from the repository root using Bash.

```sh
validation/cuda-rust/build_simt.sh "$LAB/simt"
MODULE="$LAB/simt/flux.cubin"
python -B validation/cuda-rust/q4_inputs.py --model "$MODEL" --out "$LAB"
PYTHONPATH=validation python -B - "$MODEL" "$LAB" <<'PYTHON'
import json, sys, torch
from contextlib import ExitStack
from pathlib import Path
from safetensors.torch import save_file
from qwen4_reference import Checkpoint, Qwen4Reference, TEXT_PREFIX
from qwen4_router_reference import INPUT_IDS

torch.set_num_threads(2)
root, lab = map(Path, sys.argv[1:])
with ExitStack() as files, torch.inference_mode():
    cfg = json.loads((root / "config.json").read_text())
    weights = Checkpoint(root, files)
    model = Qwen4Reference(weights, cfg, torch.float32, torch.bfloat16)
    layer = TEXT_PREFIX + ".layers.0"
    x = torch.stack([weights.affine(TEXT_PREFIX + ".embed_tokens", i) for i in INPUT_IDS])
    streams = x.bfloat16().float()[:, None, :].expand(-1, model.hc_count, -1).contiguous()
    pre, gain = model.hyper_connection(streams, layer + ".attn_hyper_connection")
    delta, _ = model.gdn(pre, layer + ".linear_attn")
    x, _ = model.hyper_connection(streams + gain.unsqueeze(-1) * delta.unsqueeze(1),
                                  layer + ".mlp_hyper_connection")
    logits = model.project(x, layer + ".mlp.gate")
    ids = logits.softmax(-1).topk(model.config["num_experts_per_tok"]).indices
    groups = {"natural": list(range(8)), "clumped": [0,3,10,18,26,158,44,56],
              "varied": [0,2,5,21,34,36,63,188], "repeated": [0]*8}
    for name, rows in groups.items():
        data = {"moe_input": x[rows].contiguous(), "route_indices": ids[rows].contiguous()}
        save_file(data, lab / f"q4_l0_{name}_8.safetensors")
PYTHON
for run in 1 2 3; do
    for trace in "$LAB/q4_layers0_rust.safetensors" "$LAB"/q4_l0_{natural,clumped,varied,repeated}_8.safetensors; do
        for n in 1 2 4 8; do
            python -B validation/cuda-rust/q4_trace.py "$MODEL" "$trace" "$TMPDIR/q4_reference" \
                moe_up "$MODULE:expert_up_pair" "$n" 1 512
            python -B validation/cuda-rust/q4_trace.py "$MODEL" "$trace" "$TMPDIR/q4_reference" \
                moe_down "$MODULE:expert_down_direct" "$n" 1 128
        done
    done
done
```

## Multi-shape validation with synthetic data

This separate run uses fixed-seed synthetic affine G64 INT4 weights and FP32 activations. It tests the adaptive Rust CUDA module across multiple shapes on the same RTX 5090. The production packing kernels prepare both sides. The timing method is the same as above, except that matrices with fewer than 524,288 elements use only a single weight address to keep the captured graph small. Each comparison includes the complete output tensor, a CPU FP64 reference, and a bitwise check of direct execution against CUDA Graph replay.

- `--gemv=partials` accepts rows divisible by 16 and columns divisible by 512. The C++ reference calls `linear_out_split8` on packed inputs. Its production `gemv_k16_splitk<8,4,4,true>` kernel writes eight FP32 partials per output. A separate fixture kernel adds those eight values in increasing split order. The candidate `collapse_splits_1` or `collapse_splits_8` uses one 32-warp block per output tile, with four warps per split, and performs both stages in that block. The timing includes the separate reduction on the C++ side. Unlike the earlier layer-zero `split8` test, these measurements exclude residual injection and normalization.
- `--gemv=linear` includes activation packing in both timings. The script reads the device's dispatch thresholds, then samples the first and last eligible 16-row tiles and an interior point for every allowed width from 2,048 through 4,096 columns in steps of 256. The CUDA Graph must contain `prepare_x_k16` and the four-warp G64 kernel. The candidate preserves its four accumulation chains. Shapes routed to the eight-warp path are outside this sweep.

The [shape driver](q4_shapes.py) selects the one-row entry for n = 1 and the eight-row-capacity entry for n = 2 through 8. It checks the captured reference kernel names and fails on any FP32 bit difference. To reproduce the sweep, rebuild the fixture as above and set `MODULE` to the adaptive CUDA binary containing both pairs of entries.

```sh
python -B validation/cuda-rust/q4_shapes.py "$TMPDIR/q4_reference" "$MODULE" > "$TMPDIR/q4-shapes.csv"
```

### Results from the adaptive module

On the 170-SM RTX 5090 the active thresholds were 116 and 326 tiles. The four-chain tests therefore covered 117–326 output tiles (1,872–5,216 rows). The eight-split tests covered 14 distinct row counts from 16 to 4,096 and 17 column counts from 512 to 16,384, including widths where each split contains only one, two or three G64 groups. Both sweeps exercised every batch size from one through eight. The sweep used `adaptive/flux.cubin` with 1,024 threads per block for the Rust entries. All **1,058,624 FP32 outputs across 96 cases** matched the corresponding C++ outputs bit for bit. The largest relative L2 error against the CPU reference was 9.27777e-7.

The speedup for a case is its median C++ time divided by its median Rust time. The table gives the unweighted median and range of these ratios. “Faster” counts measured ratios above 1. Small differences, including the lowest rotating four-chain ratio, can fall within timing variation.

| Reference | Cache | Faster | Median | Range |
| --- | --- | ---: | ---: | ---: |
| Eight partials plus sum | Hot | 22/51 | 0.9496× | 0.6586–1.2459× |
| Eight partials plus sum | Rotating | 29/42 | 1.0715× | 0.7271–1.1769× |
| Four-chain linear | Hot | 36/45 | 1.4911× | 0.8424–2.7107× |
| Four-chain linear | Rotating | 45/45 | 1.6440× | 1.0038–3.3490× |

All nine hot four-chain slowdowns occurred at the upper tile boundary with eight input rows. In the eight-split sweep, every hot case with at most 528 output rows was slower. The 15 sampled cases with 1,568–2,064 rows were faster in both cache states, while all three 3,088-row cases regressed. The sweep varies columns along with rows, so these observations do not establish universal thresholds. The eight-split reference has a separate kernel to sum its partials. Use the earlier fused layer measurements for estimates that include the model's actual residual and normalization work.

<details>
<summary>All synthetic cases, in microseconds per step</summary>

Each timing cell reports C++ → Rust (speedup). A dash indicates a single-address run.

#### `partials`

| Rows × columns | n | Hot | Rotating | Relative L2 vs CPU |
| --- | ---: | ---: | ---: | ---: |
| 16 × 512 | 1 | 1.3835 → 1.7640 (0.7843×) | — | 2.030766e-07 |
| 16 × 512 | 2 | 1.4140 → 1.9265 (0.7340×) | — | 6.971126e-07 |
| 16 × 512 | 8 | 1.4140 → 2.1470 (0.6586×) | — | 4.215355e-07 |
| 48 × 1024 | 1 | 1.3825 → 1.8175 (0.7607×) | — | 6.688377e-07 |
| 48 × 1024 | 3 | 1.5795 → 2.1530 (0.7336×) | — | 4.986877e-07 |
| 48 × 1024 | 8 | 1.7345 → 2.3575 (0.7357×) | — | 3.88586e-07 |
| 272 × 1536 | 1 | 1.7660 → 2.0130 (0.8773×) | — | 9.27777e-07 |
| 272 × 1536 | 4 | 1.6710 → 2.1190 (0.7886×) | — | 5.148219e-07 |
| 272 × 1536 | 8 | 1.7040 → 2.4385 (0.6988×) | — | 4.170885e-07 |
| 1232 × 2048 | 1 | 2.1835 → 1.9725 (1.1070×) | 2.8620 → 2.6779 (1.0688×) | 7.731662e-07 |
| 1232 × 2048 | 5 | 2.5630 → 2.4695 (1.0379×) | 3.0350 → 2.8762 (1.0552×) | 4.51449e-07 |
| 1232 × 2048 | 8 | 2.8670 → 2.8845 (0.9939×) | 3.3683 → 3.1042 (1.0851×) | 4.315245e-07 |
| 2064 × 2560 | 1 | 3.3660 → 2.7915 (1.2058×) | 4.4301 → 4.0301 (1.0993×) | 7.125327e-07 |
| 2064 × 2560 | 6 | 4.8700 → 4.0850 (1.1922×) | 5.4409 → 4.6231 (1.1769×) | 3.851481e-07 |
| 2064 × 2560 | 8 | 5.1235 → 4.5845 (1.1176×) | 5.7365 → 5.0560 (1.1346×) | 3.596166e-07 |
| 4096 × 3072 | 1 | 4.6870 → 4.9450 (0.9478×) | 7.4424 → 7.4354 (1.0009×) | 6.585326e-07 |
| 4096 × 3072 | 7 | 6.9030 → 8.2925 (0.8324×) | 8.5738 → 8.7066 (0.9847×) | 4.01324e-07 |
| 4096 × 3072 | 8 | 7.5055 → 9.5140 (0.7889×) | 8.7930 → 9.7622 (0.9007×) | 3.826184e-07 |
| 1008 × 3584 | 1 | 2.8220 → 2.6960 (1.0467×) | 3.9008 → 3.5600 (1.0957×) | 6.568303e-07 |
| 1008 × 3584 | 2 | 2.8650 → 2.9820 (0.9608×) | 3.9261 → 3.6550 (1.0742×) | 4.814964e-07 |
| 1008 × 3584 | 8 | 3.7390 → 3.6190 (1.0332×) | 4.4608 → 3.9962 (1.1163×) | 3.845813e-07 |
| 2048 × 4096 | 1 | 3.6375 → 2.9195 (1.2459×) | 5.2060 → 4.7565 (1.0945×) | 6.419702e-07 |
| 2048 × 4096 | 3 | 4.4340 → 3.8725 (1.1450×) | 5.4207 → 4.8067 (1.1277×) | 4.438404e-07 |
| 2048 × 4096 | 8 | 6.7690 → 6.1995 (1.0919×) | 7.3053 → 6.3773 (1.1455×) | 3.870597e-07 |
| 1568 × 4608 | 1 | 3.5040 → 3.4960 (1.0023×) | 5.3408 → 4.9968 (1.0688×) | 5.780619e-07 |
| 1568 × 4608 | 4 | 4.4540 → 4.2640 (1.0446×) | 5.5722 → 5.1750 (1.0767×) | 3.685958e-07 |
| 1568 × 4608 | 8 | 5.5885 → 5.3025 (1.0539×) | 6.2275 → 5.7354 (1.0858×) | 3.453675e-07 |
| 528 × 5120 | 1 | 2.9500 → 3.4290 (0.8603×) | 4.0835 → 4.2519 (0.9604×) | 5.50597e-07 |
| 528 × 5120 | 5 | 3.2360 → 3.9840 (0.8122×) | 4.2608 → 4.7273 (0.9013×) | 3.429262e-07 |
| 528 × 5120 | 8 | 3.4300 → 4.4565 (0.7697×) | 4.3729 → 5.1392 (0.8509×) | 3.146837e-07 |
| 3088 × 6144 | 1 | 5.1890 → 6.5015 (0.7981×) | 8.7444 → 10.4952 (0.8332×) | 4.306587e-07 |
| 3088 × 6144 | 6 | 8.2575 → 11.0915 (0.7445×) | 9.4855 → 11.9335 (0.7949×) | 3.502928e-07 |
| 3088 × 6144 | 8 | 9.9085 → 14.5495 (0.6810×) | 10.6720 → 14.6775 (0.7271×) | 3.694684e-07 |
| 1872 × 7680 | 1 | 4.9465 → 4.3575 (1.1352×) | 7.5388 → 6.9867 (1.0790×) | 5.157291e-07 |
| 1872 × 7680 | 7 | 8.5555 → 8.1680 (1.0474×) | 9.7421 → 9.0082 (1.0815×) | 3.34726e-07 |
| 1872 × 7680 | 8 | 8.9750 → 8.1990 (1.0946×) | 9.9098 → 8.8499 (1.1198×) | 3.24673e-07 |
| 4096 × 8192 | 1 | 8.6265 → 8.3370 (1.0347×) | 14.9130 → 14.2138 (1.0492×) | 5.262382e-07 |
| 4096 × 8192 | 2 | 9.4900 → 9.6685 (0.9815×) | 15.1287 → 14.4242 (1.0488×) | 4.065378e-07 |
| 4096 × 8192 | 8 | 15.2400 → 19.3945 (0.7858×) | 17.1777 → 20.2288 (0.8492×) | 3.285843e-07 |
| 80 × 8704 | 1 | 4.0055 → 4.9050 (0.8166×) | 5.3625 → 6.0212 (0.8906×) | 6.187059e-07 |
| 80 × 8704 | 3 | 4.1325 → 5.3805 (0.7681×) | 5.6148 → 6.2374 (0.9002×) | 4.160654e-07 |
| 80 × 8704 | 8 | 4.1860 → 6.1815 (0.6772×) | 5.6526 → 7.1630 (0.7891×) | 3.164061e-07 |
| 1024 × 12288 | 1 | 5.5740 → 5.8700 (0.9496×) | 8.7069 → 7.7400 (1.1249×) | 5.992062e-07 |
| 1024 × 12288 | 4 | 7.2380 → 6.6285 (1.0920×) | 8.9846 → 7.9518 (1.1299×) | 4.466471e-07 |
| 1024 × 12288 | 8 | 8.5825 → 8.0490 (1.0663×) | 10.0031 → 8.8441 (1.1310×) | 3.67791e-07 |
| 528 × 15872 | 1 | 6.5180 → 7.3325 (0.8889×) | 9.5807 → 8.7821 (1.0909×) | 3.596116e-07 |
| 528 × 15872 | 5 | 6.9390 → 8.1335 (0.8531×) | 9.8006 → 9.2833 (1.0557×) | 2.811274e-07 |
| 528 × 15872 | 8 | 7.3520 → 9.5430 (0.7704×) | 9.9557 → 10.6154 (0.9379×) | 2.880639e-07 |
| 2048 × 16384 | 1 | 9.0145 → 7.5715 (1.1906×) | 14.1508 → 13.3663 (1.0587×) | 3.64712e-07 |
| 2048 × 16384 | 6 | 14.8350 → 13.3770 (1.1090×) | 16.7573 → 14.4844 (1.1569×) | 2.764256e-07 |
| 2048 × 16384 | 8 | 18.2260 → 16.4215 (1.1099×) | 19.2286 → 17.4342 (1.1029×) | 2.966951e-07 |

#### `linear`

| Rows × columns | n | Hot | Rotating | Relative L2 vs CPU |
| --- | ---: | ---: | ---: | ---: |
| 1872 × 2048 | 1 | 6.0990 → 2.9790 (2.0473×) | 9.7842 → 3.9418 (2.4822×) | 7.685675e-07 |
| 1872 × 2048 | 8 | 7.0475 → 4.4835 (1.5719×) | 10.2631 → 4.7602 (2.1560×) | 4.285729e-07 |
| 2192 × 2048 | 2 | 6.2595 → 3.2785 (1.9093×) | 9.8316 → 4.2924 (2.2905×) | 5.860158e-07 |
| 5216 × 2048 | 1 | 6.2785 → 4.7925 (1.3101×) | 9.8014 → 7.1981 (1.3617×) | 7.872117e-07 |
| 5216 × 2048 | 8 | 7.9430 → 9.0255 (0.8801×) | 10.6748 → 9.7713 (1.0925×) | 4.257824e-07 |
| 1872 × 2304 | 1 | 6.6320 → 3.4615 (1.9159×) | 10.6868 → 4.7133 (2.2674×) | 7.10126e-07 |
| 1872 × 2304 | 8 | 7.6860 → 5.1545 (1.4911×) | 11.1248 → 5.7986 (1.9186×) | 4.016737e-07 |
| 2528 × 2304 | 3 | 7.0470 → 3.9735 (1.7735×) | 10.7990 → 5.2710 (2.0488×) | 4.504385e-07 |
| 5216 × 2304 | 1 | 6.8515 → 5.4870 (1.2487×) | 10.7186 → 8.0718 (1.3279×) | 7.266065e-07 |
| 5216 × 2304 | 8 | 8.9015 → 10.5670 (0.8424×) | 11.6263 → 11.5826 (1.0038×) | 4.039491e-07 |
| 1872 × 2560 | 1 | 7.2680 → 3.5575 (2.0430×) | 11.7628 → 4.7680 (2.4670×) | 7.057269e-07 |
| 1872 × 2560 | 8 | 8.1355 → 5.2210 (1.5582×) | 12.2458 → 5.7071 (2.1457×) | 3.618285e-07 |
| 2864 × 2560 | 4 | 7.9730 → 7.0125 (1.1370×) | 12.0389 → 7.7871 (1.5460×) | 4.137542e-07 |
| 5216 × 2560 | 1 | 7.4625 → 5.6670 (1.3168×) | 11.8123 → 8.3943 (1.4072×) | 7.132479e-07 |
| 5216 × 2560 | 8 | 9.0945 → 10.2940 (0.8835×) | 12.5863 → 11.4651 (1.0978×) | 3.658015e-07 |
| 1872 × 2816 | 1 | 7.7525 → 3.5575 (2.1792×) | 12.6744 → 4.8574 (2.6093×) | 6.798554e-07 |
| 1872 × 2816 | 8 | 8.8690 → 5.4125 (1.6386×) | 13.0734 → 5.9934 (2.1813×) | 3.788944e-07 |
| 3200 × 2816 | 5 | 8.8800 → 7.6880 (1.1550×) | 12.9212 → 8.8276 (1.4637×) | 4.360109e-07 |
| 5216 × 2816 | 1 | 7.9505 → 5.7560 (1.3813×) | 12.7066 → 8.6942 (1.4615×) | 6.98148e-07 |
| 5216 × 2816 | 8 | 10.0865 → 11.2235 (0.8987×) | 13.5202 → 12.0273 (1.1241×) | 3.786206e-07 |
| 1872 × 3072 | 1 | 8.3885 → 3.6495 (2.2985×) | 13.6935 → 5.0017 (2.7378×) | 6.580441e-07 |
| 1872 × 3072 | 8 | 9.4175 → 5.8600 (1.6071×) | 14.1463 → 6.2278 (2.2715×) | 3.879344e-07 |
| 3536 × 3072 | 6 | 9.7990 → 8.6740 (1.1297×) | 14.1823 → 9.4628 (1.4987×) | 4.285563e-07 |
| 5216 × 3072 | 1 | 8.5990 → 5.9485 (1.4456×) | 13.6969 → 9.1121 (1.5032×) | 6.527962e-07 |
| 5216 × 3072 | 8 | 10.6015 → 12.3565 (0.8580×) | 14.4538 → 13.2661 (1.0895×) | 3.850312e-07 |
| 1872 × 3328 | 1 | 8.9005 → 3.6825 (2.4170×) | 14.5782 → 5.0737 (2.8733×) | 6.232495e-07 |
| 1872 × 3328 | 8 | 10.0560 → 5.9355 (1.6942×) | 14.9903 → 6.4811 (2.3129×) | 3.236847e-07 |
| 3872 × 3328 | 7 | 10.7905 → 10.1240 (1.0658×) | 15.1474 → 10.9703 (1.3808×) | 3.377952e-07 |
| 5216 × 3328 | 1 | 9.0785 → 6.1040 (1.4873×) | 14.5554 → 9.3882 (1.5504×) | 6.268107e-07 |
| 5216 × 3328 | 8 | 11.3695 → 12.6260 (0.9005×) | 15.4556 → 13.6583 (1.1316×) | 3.264234e-07 |
| 1872 × 3584 | 1 | 9.5550 → 3.7395 (2.5552×) | 15.6341 → 5.2664 (2.9687×) | 6.531494e-07 |
| 1872 × 3584 | 8 | 10.5985 → 6.1005 (1.7373×) | 16.1428 → 6.7333 (2.3974×) | 3.891676e-07 |
| 4208 × 3584 | 2 | 9.8630 → 6.7985 (1.4508×) | 15.7058 → 9.3036 (1.6881×) | 4.953313e-07 |
| 5216 × 3584 | 1 | 9.7040 → 6.2535 (1.5518×) | 15.6436 → 9.6932 (1.6139×) | 6.608407e-07 |
| 5216 × 3584 | 8 | 11.6305 → 12.9645 (0.8971×) | 16.4356 → 14.2024 (1.1572×) | 3.92081e-07 |
| 1872 × 3840 | 1 | 9.9930 → 3.8275 (2.6108×) | 16.4662 → 5.1459 (3.1999×) | 6.493071e-07 |
| 1872 × 3840 | 8 | 11.2035 → 6.2935 (1.7802×) | 16.8963 → 6.7315 (2.5100×) | 3.790735e-07 |
| 4544 × 3840 | 3 | 10.6655 → 7.9100 (1.3484×) | 16.4179 → 9.7874 (1.6774×) | 4.758039e-07 |
| 5216 × 3840 | 1 | 10.2145 → 6.4405 (1.5860×) | 16.4084 → 10.0858 (1.6269×) | 6.586018e-07 |
| 5216 × 3840 | 8 | 12.3905 → 13.2020 (0.9385×) | 17.3627 → 14.2076 (1.2221×) | 3.825078e-07 |
| 1872 × 4096 | 1 | 10.6760 → 3.9385 (2.7107×) | 17.5483 → 5.2398 (3.3490×) | 6.554877e-07 |
| 1872 × 4096 | 8 | 11.7225 → 6.5400 (1.7924×) | 18.0865 → 7.0955 (2.5490×) | 3.926737e-07 |
| 4880 × 4096 | 4 | 11.6215 → 9.1260 (1.2734×) | 17.6791 → 10.9209 (1.6188×) | 4.443635e-07 |
| 5216 × 4096 | 1 | 10.8545 → 6.7020 (1.6196×) | 17.4386 → 10.6075 (1.6440×) | 6.520453e-07 |
| 5216 × 4096 | 8 | 12.9445 → 13.9320 (0.9291×) | 18.2819 → 14.8438 (1.2316×) | 3.944663e-07 |

</details>
