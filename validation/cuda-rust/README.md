# RTX 5090 上的 Rust 与 CUDA C++ 算子对照

日常 `nflux` 使用原生 CUDA 后端。本目录提供两种独立的 Rust 实验和一个可选的整模对照。实验的 Cargo 工作区独立于仓库根目录。仓库的普通构建无需安装 nightly、cuTile 或另一套 CUDA。

| 路径 | 编译方式 | 适用范围 |
| --- | --- | --- |
| [SIMT](simt/src/lib.rs) | Rust nightly 的 NVPTX 后端生成 PTX，`ptxas` 生成 cubin | 量化矩阵乘、专家、融合投影、GDN。用 Rust 表达索引和调度，直接用 PTX 指令控制 MMA、半精度向量转换、共享内存和线程间通信 |
| [cuTile Rust](src/main.rs) | NVIDIA `cutile` 0.5.1 和 Tile IR 编译器 | 单独的 FP32 SwiGLU 和门控乘法，分开测第一次调用、阻塞调用和图重放 |
| [整模实验](engine.patch) | 独立副本内将部分 CUDA 调用接到同一 Rust cubin | 比较相同二进制在启用和关闭实验内核时的 token 序列、首 token 延迟、预填充和解码速度 |

[实测结果](../../docs/BENCHMARKS.md#rtx-5090) · [Qwen4 输出投影的对照路径](q4_benchmarks.md) · [CUDA 验收](../../docs/CUDA.md#validation-on-a-cuda-host)

## 量化投影怎样保持原有计算

Qwen4 的仿射量化以 64 列为一组。设打包整数为 `q`、比例为 `s`、偏移为 `b`。每个输出的第 `g` 组贡献为

\[
s_g \langle q_g,x_g\rangle+b_g\sum_{j\in g}x_j.
\]

预先计算的组和可以在输出行间复用。内核从原权重的交错布局直接解包整数，分别乘以激活的高、低两段 FP16，保留 FP32 累加。将组内点积分给更多 warp 后，仍需维护原有的加法顺序。

- `gemv_ordered_1` 和 `gemv_ordered_8` 先并行计算各组点积，再让四个相邻线程按组号模 4 分别累加，最后按原四个 warp 的顺序合并。对应批处理的四 warp 路径。
- `collapse_splits_1` 和 `collapse_splits_8` 让同一线程块内的 32 个 warp 分别接手原有 8 个分片各 4 个累加器。每片的组数由实际列数除以 64 后均分为 8 份，四条链按原有次序累加。下游只读一份投影，继续完成残差注入和归一化。输入列数须为 512 的倍数，输出行数须为 16 的倍数，支持 1 至 8 行激活。
- 专家下投影用 `prepare_down` 将每个激活行的比例、组和与双段表示算一次，供 128 个输出块使用。`moe_down_reuse` 的计时包含这次准备。专家上投影的 `split-columns` 实验将高、低段放在不同的 MMA 列，改变了舍入顺序，单列保序对照默认关闭该选项。
- Qwen3.8 的 FP8 和 NVFP4 路径保持原始行主序权重和比例索引。每个 warp 将连续 128 字节分段送入共享内存，对列索引做异或置换。片内乘加结束后，复用同一空间归约。融合投影 `gate_siblings` 将 8 个 warp 均分给 Gate 与 Up，各自按四条链累加，最后在同一块中计算 SwiGLU。
- GDN 保留 `s = (int8 × scale) × decay` 的舍入次序，先以更新前的状态算误差，再对状态作秩一更新。更新后的输出点积和绝对值最大值互相独立，交错做两个归约。检查范围包含输出、INT8 状态和 FP32 比例。

## 构建

下列命令从仓库根目录执行。实测使用 Linux、RTX 5090、CUDA 12.8.93 和 Rust nightly 2026-12-31。SIMT 模块含 Blackwell E2M1 指令，需要能汇编这些指令的 GPU 目标。构建脚本查询可见设备和工具链支持的目标；交叉编译可用 `NFLUX_CUDA_ARCH` 显式选定一个架构。普通 Flux 的跨架构回退独立于此实验。

```sh
export LAB="$PWD/.work/simt"
mkdir -p "$LAB/tmp"
export TMPDIR="$LAB/tmp"
rustup toolchain install nightly-2026-12-31 --profile minimal --component rust-src --target nvptx64-nvidia-cuda
bash validation/cuda-rust/build_simt.sh "$LAB"
for model in q4 q38; do
    nvcc -std=c++17 -O3 -lineinfo -arch=native -Icrates/flux-cuda/kernels \
        "validation/cuda-rust/${model}_reference.cu" -lcuda -lcublas -lcublasLt -o "$LAB/${model}"
done
```

对照程序直接包含生产内核。基准的一组内存地址重用同一权重，另一组轮换工作集大于两倍 L2 的独立副本。轮换实测不等于每次访问都未命中 L2。计时使用设备事件，排除权重读取、分配、首次编译和图捕获。数值对照和哨兵检查先于计时。

## Qwen4 首层

将 `QWEN4` 指向 Unbound MLX 4-bit v1.4 模型目录。导出脚本依赖 PyTorch、NumPy 和 Safetensors。九个输入 ID 为 101 至 109，核对使用前 1、2、4、8 行，读取原始 G64 INT4、BF16 比例和偏置。首层输入与路由来自 CPU FP32 参考计算，逐专家读取实际选中的权重，不复制整份模型。

```sh
python -B validation/cuda-rust/q4_inputs.py --model "$QWEN4" --out "$LAB"
TRACE="$LAB/q4_layers0_rust.safetensors"
for n in 1 2 4 8; do
    width=8
    if [ "$n" = 1 ]; then width=1; fi
    python -B validation/cuda-rust/q4_trace.py "$QWEN4" "$TRACE" "$LAB/q4" \
        gemv "$LAB/flux.cubin:gemv_ordered_$width" "$n" 0 1024 --gemv=linear
    python -B validation/cuda-rust/q4_trace.py "$QWEN4" "$TRACE" "$LAB/q4" \
        gemv "$LAB/flux.cubin:collapse_splits_$width" "$n" 0 1024 --gemv=split8
    python -B validation/cuda-rust/q4_trace.py "$QWEN4" "$TRACE" "$LAB/q4" \
        project_four "$LAB/flux.cubin" "$n" 0 128
    python -B validation/cuda-rust/q4_trace.py "$QWEN4" "$TRACE" "$LAB/q4" \
        moe_up "$LAB/flux.cubin" "$n" 1 256
    python -B validation/cuda-rust/q4_trace.py "$QWEN4" "$TRACE" "$LAB/q4" \
        moe_down "$LAB/flux.cubin:moe_down_reuse" "$n" 1 128
done
```

## Qwen3.8 量化矩阵与 GDN

将 `QWEN38` 指向 NVIDIA NVFP4 检查点。默认合成激活保留固定种子。传入 `--activation` 时，必须同时指定单个算子和层号，文件布局见 [q38_trace.py](q38_trace.py)。以下专用入口要求完整的 16 行输出块，FP4 输入列数是 256 的倍数，FP8 输入列数是 128 的倍数，并使用对应线程数。其他布局用 `q38_*` 通用对照入口核验。

```sh
for bank in 1 auto; do
    for spec in fp4_n1:q38_fp4_n1:64 fp4_mma:fp4_aligned:256 gate_fp4:gate_siblings:256 \
                fp8_mma:fp8_aligned:256 multi_fp8:multi_aligned:128; do
        op=${spec%%:*}
        tail=${spec#*:}
        n=2,4,8
        if [ "$op" = fp4_n1 ]; then n=1; fi
        python -B validation/cuda-rust/q38_trace.py "$QWEN38" "$LAB/q38" \
            --layer 63 --op "$op" --banks "$bank" --entry "${tail%:*}" --threads "${tail#*:}" \
            --ptx "$LAB/flux.cubin" --n "$n" --chain 8 --repeat 25 --trials 5 --pdl 0
    done
done
"$LAB/q38" --op gdn_i8 --ptx "$LAB/flux.cubin" --threads 256 --grid 384 \
    --chain 8 --repeat 80 --trials 7 --n 1,2,4,8,32
```

## cuTile 激活对照

使用 Rust stable、CUDA 13.2 或以上版本的 `tileiras`、CUDA 和 cuRAND 头文件、libclang。将 `CUDA_HOME` 设为同一套 Toolkit 的根目录。每种尺寸分别搜索 Rust 的 tile 大小和 C++ 的线程数、向量宽度。选定参数后，按六种排列交替重放三个实现。每种实现测量 36 次，另测 18 次同步调用。各实现使用相同地址；每次重放前还原激活，每个节点写入单独的输出区。

```sh
CARGO_TARGET_DIR="$LAB/tile-target" cargo run --release --locked \
    --manifest-path validation/cuda-rust/Cargo.toml -- \
    "moe:4096:$LAB/q4_l0_shared_gate_up.bin" std:17408 gate:6144
```

## 整模对照

实验只在单独的源码副本中引入 CUDA Driver 调用。按每个算子的形状和已有执行路径判断是否使用 Rust 函数；其他算子继续使用原生 CUDA。测试程序核对相同输入的全部输出 token、缓存状态和实际触发的内核。日志中的 `nflux:simt` 标识首次提交的函数。默认主工作区不读取该实验变量。

```sh
mkdir -p "$LAB/engine/validation"
cp -R crates docs "$LAB/engine/"
cp Cargo.toml Cargo.lock LICENSE README.md README.zh-CN.md "$LAB/engine/"
cp validation/README.md "$LAB/engine/validation/"
PATCH="$PWD/validation/cuda-rust/engine.patch"
(cd "$LAB/engine" && patch -f --dry-run -p1 < "$PATCH" && patch -f -p1 < "$PATCH" && \
    CARGO_TARGET_DIR="$LAB/engine-target" cargo build --release --locked)
python -B validation/cuda-rust/compare_engine.py --nflux "$LAB/engine-target/release/nflux" \
    --module "$LAB/flux.cubin" --model "$QWEN4" --input-file crates/flux-cuda/kernels/network.cuh
```

在相同启动参数下，`compare_engine.py` 交替启动原路径和混合路径，先按长度预热一次，再比较固定语料、空缓存、贪心解码。每组均按实际生成数扣除第一个 token 后计算解码速度。计时不含进程启动和加载权重。候选改变输出 ID 时停止比较。

### 专家投影与双路 FP8

先完成上面的基础对照，再对已经应用 `engine.patch` 的实验副本应用 [扩展补丁](extended.patch)。它把 [G64 专家上下投影](simt/src/experts.rs) 和两路逐张量 FP8 投影接到原有图捕获路径。每个专家实际命中的行数决定下投影的线程分工。双路输入与三路输入复用同一个入口，第三路没有输出块时不访问其指针。运行 [专家夹具](q4_benchmarks.md#expert-projections-on-recorded-routes) 后再比较整模输出。

```sh
PATCH="$PWD/validation/cuda-rust/extended.patch"
(cd "$LAB/engine" && patch -f --dry-run -p1 < "$PATCH" && patch -f -p1 < "$PATCH" && \
    CARGO_TARGET_DIR="$LAB/engine-target" cargo build --release --locked)
for model in "$QWEN4" "$QWEN38"; do
    python3 -B validation/cuda-rust/compare_engine.py --nflux "$LAB/engine-target/release/nflux" \
        --module "$LAB/flux.cubin" --model "$model" --input-file crates/flux-cuda/kernels/network.cuh \
        --lengths 256,1024 --rounds 2 --repeats 3 --output-tokens 64 --decode mtp
done
```

Qwen4 另用 `--decode plain` 比较普通解码。Qwen3.8 的单行投影沿用原生实现。两模型的 [整模对照](results.md#扩展模块整模复测) 均核对了预热与计时轮的全部输出 ID。
