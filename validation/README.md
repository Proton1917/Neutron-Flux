# 推理验证

## 构建产物

在同一工具链和目标架构下构建两个版本。以下命令比较主程序大小和后端能力，运行时需要相应的动态库，检查过程无需加载权重。

```sh
cargo build --release --locked
cargo build --profile dist --locked
wc -c target/release/nflux target/dist/nflux
target/release/nflux backends > target/release/backends.json
target/dist/nflux backends > target/dist/backends.json
cmp target/release/backends.json target/dist/backends.json
```

两份能力表应一致，发布版主程序应更小。Linux 上可用 `readelf -SW` 检查两个文件，确认 `release` 保留 `.debug_line`，`dist` 已去除主程序的调试段和静态符号表。

## 设备与配置

先核对构建支持的后端，再检查当前默认设备与实际模型参数。以下命令只读取本地模型。选择支持 MTP 的检查点作为正例。

```sh
nflux backends
nflux devices
nflux inspect --model "$MODEL" --kv bf16 --decode mtp
```

在 CUDA 主机上，用 `CUDA_VISIBLE_DEVICES='' nflux devices` 检查不可用原因。再用相同环境运行 `inspect`，验证 `compatibility.model_compatible` 保持原值、`device_available` 和 `compatible` 均为假。Qwen4 MoE 在 CUDA 上请求 `--kv fp8` 时，设备可以正常可用，模型检查应拒绝该选项。在 Metal 上核对系统默认设备和统一内存信息。检查通过后用 `nflux run` 实际加载。

## 生成序列对照

用同一份权重、分词器、输入文件、基准 ID 和长度顺序运行两份语料基准。以下示例在同一设备对比普通解码和 MTP，也可以使用不同设备各自生成的结果。基准 ID 只标记输入前缀，复测时仍需确保语料与检查点相同。

```sh
mkdir -p .work
for decode in plain mtp; do
    nflux bench --backend auto --model "$MODEL" --suite corpus --decode "$decode" \
        --kv bf16 --context-length 4096 --chunk-size 1024 --lengths 256,1024 \
        --input-file crates/flux-cuda/kernels/network.cuh --output-tokens 64 \
        --benchmark-id 3b3ba19b-a662-4d83-9339-6a365328364b > ".work/$decode.json"
done
python3 -B validation/compare_generations.py .work/plain.json .work/mtp.json
```

[比较程序](compare_generations.py)按执行顺序核对 KV 格式、分块、上下文、基准标识、实际输入输出数量和空缓存状态。退出码 0 表示所有输出相同，1 表示有分歧并给出首个不同位置和词元，2 表示报告缺失或条件不可比较。位置从 1 开始。生成相同不等于中间状态也相同，还需运行跨页、分叉和部分提交测试。

[逐行数值比较](logits.rs)用于 Metal 与 CUDA 的设备测试，检查行数、词表宽度、非有限值、首选词及最坏相对 L2。每个调用方保留原有的精度门槛。Metal 的跨页 MTP 测试逐值核对普通步骤和验证块，另将预检页布局及空会话预算同真实设备缓冲区核对。

## 共享运行时

在仓库根目录分别执行以下命令。第一条检查模型与后端选项的组合，第二条关掉 `flux-runtime` 的默认 `native` 特性，用确定性测试后端运行请求。两条命令均可在没有 CUDA 或 Metal SDK 的环境中单独运行。

```sh
cargo test -p flux-models --locked
cargo test -p flux-runtime --no-default-features --locked
```

[测试后端](../crates/flux-runtime/src/tests.rs)覆盖前缀分叉与流式输出、内存压力恢复、普通和投机解码的一致性、批量结果缺行时的唤醒与验证错误后的继续服务。新后端还需要用自身实现检查这些行为。真实权重与设备对照使用下列入口。

| 环境 | 验证入口 |
| --- | --- |
| Linux CUDA | [Qwen4 文本、图像与标准模型批处理](../docs/CUDA.md#validation-on-a-cuda-host) |
| macOS Metal | [预填充对照](#metal-预填充对照)、[Qwen4 逐层参考](#qwen4-文本前向参考计算)、[图文输入](#图文输入)、[稠密 Llama](#稠密-llama) |
| 已启动的 Qwen4 服务 | [双协议、共享前缀和长文档](#实际服务与长文档) |

## Metal 预填充对照

在 Apple Silicon Mac 上用同一套 Xcode 和 Metal 工具链构建。先运行[融合预填充](../docs/METAL.md#融合预填充实验)的独立算子测试。测试使用合成输入和独立的分页缓存，覆盖 BF16、INT8、8 与 9 行的分派、SIMD 尾块、跨页、稀疏选组、索引分块以及 16K 可见位置下的短尾块。要求选组相同、输出有限且每个元素与基线相等。

```sh
cargo build --release --locked
cargo test --release --locked -p flux-metal --lib fused_prefill_matches_baseline -- --ignored --nocapture
```

将 `MODEL` 指向同一份 Qwen4 MLX MoE 权重。用[参考计算](#qwen4-文本前向参考计算)生成 9 至 64 个 token 的输入，再用两条原生路径导出逐层记录。两种 KV 格式分别对比，核对有限值、隐藏状态与 KV 误差、QSA 选组、专家路由和 logits 的逐行 Top-1。比较脚本以统计值报告数值差异，须检查报告内容。

```sh
mkdir -p .work/metal
python -B validation/qwen4_reference.py --model "$MODEL" --kv bf16 \
  --tokens 101 102 103 104 105 106 107 108 109 --out .work/metal/input.safetensors
for kv in bf16 int8; do
  for mode in baseline fused; do
    NFLUX_METAL_PREFILL="$mode" target/release/nflux bench --backend metal \
      --model "$MODEL" --suite trace --kv "$kv" --input-file .work/metal/input.safetensors \
      --trace-output ".work/metal/$kv-$mode.safetensors"
  done
  python -B validation/compare_qwen4_traces.py \
    ".work/metal/$kv-baseline.safetensors" ".work/metal/$kv-fused.safetensors"
done
```

将 `CORPUS` 指向超过 16,384 个 token 的[基准语料](../docs/BENCHMARKS.md)。第一个测试用同一份权重建立两个独立会话，在 BF16 和 INT8 KV 下逐块对比完整词表的分数。每块 1,024 个 token，交替执行基线与融合路径。填满 16,384 个位置后再写入下一个语料 token，核对续写分数。

第二个测试需要原生 MTP，分别用普通解码和 MTP 处理 16,384 个位置。中间分块只写入缓存，最后一块返回分数。每组执行两轮，每轮重新创建会话，第二轮反转分块执行顺序。报告两轮合计的预填充 GPU 时间和融合路径耗时较短的分块数。对照分数和续写结果必须一致。计时不含模型加载、分词和后续解码。

```sh
NFLUX_METAL_PREFILL=fused NEUTRON_FLUX_MODEL="$MODEL" NEUTRON_FLUX_CORPUS="$CORPUS" \
  cargo test --release --locked -p flux-metal --lib fused_prefill_preserves_logits_across_pages -- --ignored --nocapture
NFLUX_METAL_PREFILL=fused NEUTRON_FLUX_MODEL="$MODEL" NEUTRON_FLUX_CORPUS="$CORPUS" \
  cargo test --release --locked -p flux-metal --lib paired_prefill_gpu_times -- --ignored --nocapture
```

带 MTP 预测头的权重还需在 `NFLUX_METAL_PREFILL=fused` 下运行[分块验证与部分提交测试](#qwen4-文本前向参考计算)，检查缓存续写与部分提交。数值通过后，固定设备、功耗模式和分块大小。2,113 个 token 会在 2,048 个位置后留下 65 行，覆盖首次稀疏选组和索引分块边界。

```sh
python -B validation/metal_prefill.py --model "$MODEL" --input-file "$CORPUS" \
  --lengths 1024,2113,4096,16384 --chunk-size 1024 --kv bf16 --decode plain --repeats 5
```

[对照脚本](metal_prefill.py)分别启动基线和融合进程，检查融合调度标记、实际配置、空缓存和每次贪心续写的全部 token ID。基准内部先预热 32 个输入和 8 个输出 token，脚本另列各长度第一轮的首 token 延迟，后续轮次取首 token 延迟、预填充吞吐和生成吞吐的中位数。默认先运行基线，可加 `--reverse` 先测融合路径，检查后台负载或温度随时间变化的影响。用 `--kv int8` 复测，带预测头的模型再用 `--decode mtp` 分别复测。记录设备、系统及工具链版本、模型和语料标识、配置和完整输出。

## CUDA 调度对照

在仓库根目录用 C++17 编译器检查[调度阈值](cuda_dispatch.cpp)。这一步可在没有 GPU 和 CUDA SDK 的机器上运行。测试覆盖 188 SM 的基线、模拟的 170 SM 配置、未知参数回退、低精度指令与共享内存的能力边界、BF16 写回、条带对齐和容量边界。

```sh
mkdir -p .work
c++ -std=c++17 -O2 validation/cuda_dispatch.cpp -o .work/dispatch-test
.work/dispatch-test
```

在目标 GPU 上按 [CUDA 指南](../docs/CUDA.md#validation-on-a-cuda-host)先用真实权重检查数值、路由和会话状态。将 `MODEL` 指向同一检查点，`CORPUS` 指向足够长的[基准语料](../docs/BENCHMARKS.md)，固定同一块空闲 GPU。构建 release 后分别测试普通解码和检查点支持的 MTP。

```sh
python -B validation/cuda_dispatch.py --model "$MODEL" --input-file "$CORPUS" \
  --lengths 1024,4096 --decode plain --kv bf16 --repeats 5
```

[对照脚本](cuda_dispatch.py)分别以 `NFLUX_CUDA_DISPATCH=baseline` 和 `auto` 启动独立进程。每档长度预热一次，计时轮次取中位数。脚本核对设备、配置、空缓存状态及所有贪心输出 ID。若出现差异，脚本报告首个分歧位置并以非零状态退出。核对通过后输出首 token 延迟、预填充和生成吞吐。支持 MTP 的模型可改用 `--decode mtp` 重测。

### 跨进程重现贪心输出

用 `--experiment replay` 在相同设备与调度下启动四个独立进程，检查每个长度的预热和计时轮的所有输出 ID。包含逐张量 FP8 权重时，较长输入可覆盖 cuBLASLt 候选选择。用支持 MTP 的检查点分别运行两种模式。脚本在各模式内比较进程，模式之间的输出仍需独立核对。

```sh
for decode in plain mtp; do
    python3 -B validation/cuda_dispatch.py --experiment replay --model "$MODEL" \
        --input-file crates/flux-cuda/kernels/network.cuh --lengths 256,1024 \
        --output-tokens 64 --context-length 4096 --chunk-size 1024 --kv bf16 \
        --decode "$decode" --repeats 3
done
```

## CUDA 草稿循环图

在目标 GPU 上运行[条件图测试](cuda_draft_loop.cu)，无需模型权重。测试通过 `DraftLoopGraph::submit` 捕获单线程计数内核，依次上传 1、5、7、2、1 作为循环次数。每次提交后，GPU 回读的计数应等于本次目标，五次提交合计只捕获一次。切换 CUDA 工具链后重新编译并运行，检查当前头文件的 `cudaGraphAddNode` 调用和图重放。

```sh
mkdir -p .work
nvcc -std=c++17 -O2 -arch=native validation/cuda_draft_loop.cu \
  -lcublas -lcublasLt -o .work/cuda_draft_loop
.work/cuda_draft_loop
```

## CUDA 分页与投影补齐

[分页注意力数值验证](PAGED_ATTENTION.md)涵盖独立 FP64 参考、原生页与残差逐字节核对、相同 token 的多次前向、逐层比较与性能对照。

Qwen4 的 8 位路由投影保留原始仿射参数和双段输入。用 Qwen4-35B-A3B-Unbound MLX 4-bit v1.4 对照首层 256 个位置的专家集合。参考程序用 FP32 计算前序激活，再以 FP64 计算路由分数，并记录第八名和第九名的差值。

```sh
export NEUTRON_FLUX_ROUTER_REFERENCE="$PWD/.work/qwen4-router.safetensors"
python -B validation/qwen4_router_reference.py --model "$MODEL" --out "$NEUTRON_FLUX_ROUTER_REFERENCE"
NEUTRON_FLUX_MODEL="$MODEL" cargo test --release --locked -p flux-cuda --lib \
  compare_first_layer_router -- --ignored --nocapture
```

单独比较 Rust 与 CUDA C++ 内核时，按 [RTX 5090 算子对照](cuda-rust/README.md) 构建实验程序。实验依赖与主工作区分开。

先在主机上检查分片范围、图键、满表淘汰、交替图重放的准入策略以及投影补齐的几何和容量边界。

```sh
mkdir -p .work
for test in decode_plan graph_cache cuda_lt_padding; do
  c++ -std=c++17 -O2 "validation/$test.cpp" -o ".work/$test" && ".work/$test" || exit 1
done
```

将 `MODEL` 指向标准后端支持的检查点，按[数值对照流程](../docs/CUDA.md#validation-on-a-cuda-host)准备匹配的 `NEUTRON_FLUX_STD_REFERENCE`。以下测试用相同批次比较直接执行与 CUDA Graph，覆盖写时复制、分片切换、跨页续写和动态屏蔽。每次只修改一种配置，按检查点支持的 KV 格式选取测试项。切换页长会重新编译 CUDA 后端。

```sh
for page in 32 64 128 256; do
  for kv in bf16 fp8; do
    NFLUX_CUDA_KV_PAGE_TOKENS="$page" NEUTRON_FLUX_MODEL="$MODEL" NEUTRON_FLUX_KV="$kv" \
      cargo test --release --locked -p flux-cuda --lib standard_ -- \
        --ignored --nocapture --test-threads=1 || exit 1
  done
done
```

在目标 GPU 上运行[低精度投影测试](cuda_lt_padding_device.cu)。测试遍历 65,536 对 E4M3 编码，逐位比较 FP16 展开结果和 CUDA 官方转换，并用 CPU 参考值核对 FP8 矩阵乘法和未补齐的投影结果。设备和工具链支持相应的 cuBLASLt 路径时，测试还会比较显式补零与自动补齐，检查有效行、尾部保护值与图重放。再选用直连 FP4 或逐张量 FP8 检查点，准备 63 个输入位置的 FP32 参考，分别用 `NFLUX_CUDA_LT_PAD=0` 和 `1` 跑上述标准模型测试。需要检查专家路由的模型还应按对应后端的真实权重流程核对路由与状态。

```sh
nvcc -std=c++17 -O2 -arch=native validation/cuda_lt_padding_device.cu \
  -lcublas -lcublasLt -o .work/lt_device
.work/lt_device
```

数值检查通过后，用同一版本的 release 程序对照补齐开关。脚本逐个长度核对实际命中记录及贪心 token ID，热身后报告首 token 延迟、预填充和生成速度的中位数。任一长度回退或输出分歧都会中止比较。

```sh
cargo build --release --locked
python -B validation/cuda_dispatch.py --experiment lt-pad --model "$MODEL" \
  --input-file "$CORPUS" --lengths 31,47,63,95,127 --decode plain --kv bf16 --repeats 5
```

对默认路径的改动，另用相同工具链构建父提交，在同一设备上固定输入、并发、KV 格式和缓存状态，比较跨页长短混排与共享前缀负载。分开记录首 token 延迟、单请求速度、总吞吐、KV 页分配量和设备峰值显存。`NFLUX_CUDA_DISPATCH=baseline` 仅切换原有设备调度策略。

## NVFP4 实验

两项实验均默认关闭。[运行条件](../docs/CUDA.md#nvfp4-experiments)见 CUDA 指南。将 `MODEL` 指向带原生 MTP 的 Qwen3.8-27B NVFP4 检查点，`CORPUS` 指向同一份长度足够的代码语料。固定 GPU、驱动、工具链与权重版本，完整保存各轮结果。

先用 PyTorch、Transformers 和 Safetensors 生成 512 个输入位置的 FP32 参考。标准短提示过短，无法覆盖本次 cuBLASLt 选择。分别检查原策略、算法选择和固定草拟，核对 logits、批处理、普通解码与 MTP 部分提交后的续写。对照标准见 [CUDA 测试](../crates/flux-cuda/src/tests.rs)。

```sh
set -e
mkdir -p .work
python -B validation/standard_reference.py --model "$MODEL" --out .work/nvfp4-ref.safetensors \
  --prompt "$(python -c 'print("The quick brown fox jumps over the lazy dog. " * 128)')" --prefix-tokens 512
for experiment in baseline lt fixed5; do
  lt=0
  fixed=0
  if [ "$experiment" = lt ]; then lt=1; fi
  if [ "$experiment" = fixed5 ]; then fixed=1; fi
  NFLUX_CUDA_DISPATCH=auto NFLUX_NVFP4_LT_TUNE="$lt" NFLUX_NVFP4_MTP_FIXED5="$fixed" \
    NEUTRON_FLUX_MODEL="$MODEL" NEUTRON_FLUX_STD_REFERENCE="$PWD/.work/nvfp4-ref.safetensors" \
    NEUTRON_FLUX_KV=bf16 cargo test --release --locked -p flux-cuda --lib \
      standard_model_batch_and_reference -- --ignored --nocapture
done
```

数值验证通过后，单独测两项实验。脚本将设备调度固定为 `auto`，每组只改变一个开关。对同一组输入逐轮比较贪心输出 ID，包含预热轮。每档首次请求的首 token 延迟记录在 `warmup_ttft_s`，后续轮次的中位数记录在 `medians`。

```sh
cargo build --release --locked
python -B validation/cuda_dispatch.py --experiment nvfp4-lt --model "$MODEL" --input-file "$CORPUS" \
  --lengths 1024,4096,16384 --chunk-size 4096 --decode plain --repeats 7
python -B validation/cuda_dispatch.py --experiment nvfp4-mtp --model "$MODEL" --input-file "$CORPUS" \
  --lengths 1024,4096 --chunk-size 2048 --decode mtp --output-tokens 128 --repeats 7
```

* **预填充**。对照 `baseline` 与 `tuned`，检查 `lt_trials` 中各矩阵的候选数、实测数和胜出序号（0 为原算法），同时比较首次开销和稳定后的预填充吞吐。多个长度可复用同一矩阵配置，测独立首轮开销时每次只传一种长度。若没有形状实际测到至少两个候选，脚本将报告实验条件不足。
* **草拟**。对照 `baseline` 与 `fixed5`，同时看每轮草拟数、接受率（接受数除以草拟数）、每轮提交数（含锚点）、草拟、验证与提交耗时，以及解码吞吐。末轮会受剩余预算限制。脚本检查实际五步执行标记，草拟数为零时接受率记为空。

## Qwen4 文本前向参考计算

在安装好 Rust 和 Metal 工具链的 Mac 上，将 `MODEL` 指向带有 MTP 预测头的 MLX MoE 权重目录。第一条命令逐行比较分块验证与单步计算的全部 logits，并检查部分提交后的续写。第二条命令核对 MTP 词表分页、GPU Top-K 和历史匹配后的部分提交。第三条命令检查不同层覆盖同一专家暂存槽位后，路由和输出是否仍与常驻专家一致。第四条使用 1 至 8 行真实词嵌入，逐项比对 Gated DeltaNet 和全注意力合并前后的四个输入投影。第五条检查 GPU Top-K 对跨块并列值、屏蔽项和尾块的处理。最后一条只有在使用外置草稿时才需要，它会逐层比较整块提交和单步提交写入的草稿 KV，默认读取主模型同级的 `Dflash2/` 目录，也可以用环境变量 `NEUTRON_FLUX_DRAFT` 指定另一份草稿。

```sh
NEUTRON_FLUX_MODEL="$MODEL" cargo test --release --locked -p flux-metal --test verify -- --ignored
NEUTRON_FLUX_MODEL="$MODEL" cargo test --release --locked -p flux-metal --lib qwen4::mtp::tests -- --include-ignored --test-threads=1
NEUTRON_FLUX_MODEL="$MODEL" cargo test --release --locked -p flux-metal --lib staged_experts_match_resident_after_slot_reuse -- --ignored
NEUTRON_FLUX_MODEL="$MODEL" cargo test --release --locked -p flux-metal --lib joint_inputs_match_separate_projections -- --ignored
cargo test --release --locked -p flux-metal --lib top_k_breaks_ties_across_tiles_and_masks_tail -- --ignored
NEUTRON_FLUX_MODEL="$MODEL" cargo test --release --locked -p flux-metal --lib dflash_full_commit_matches_single_step_cache -- --ignored
```

`qwen4_reference.py` 在 CPU 上读取原始 Safetensors，逐层执行 Qwen4-35B-A3B 的 40 层文本前向计算。它按 token 读取 PLE 行，按路由结果读取 AutoRound 或 MLX 专家，按输出行分块计算 LM Head。此入口面向开发验证，依赖 PyTorch 和 safetensors。Metal 和 CUDA 均可使用这份 CPU 参考。

```sh
mkdir -p .work/reference
export TMPDIR="$PWD/.work"
python -B validation/qwen4_reference.py \
  --model "$MODEL" --kv bf16 \
  --tokens 248045 \
  --out .work/reference/single-fp32.safetensors
```

用相同的 `input_ids` 导出 Metal 记录。`--suite trace` 和 `--trace-output` 用于 Metal 上的 Qwen4。CUDA 使用 [`NEUTRON_FLUX_TRACE`](../docs/CUDA.md#validation-on-a-cuda-host) 将参考记录直接传给测试。

```sh
nflux bench --model "$MODEL" --suite trace \
  --input-file .work/reference/single-fp32.safetensors \
  --trace-output .work/reference/native.safetensors
```

`--tokens` 接收原始 tokenizer 产生的 ID 序列，位置从 0 开始。默认 `fp32` 将权重和中间结果用于 FP32 计算。`--kv bf16` 单独指定键值和压缩索引的存储精度。`--dtype bf16` 在各个算子输出处按 PyTorch eager 的语义舍入，矩阵积和 Gated DeltaNet 递归状态采用 FP32 计算。PLE 反量化分别读取 AutoRound 的 80 字节行和 MLX 的三个仿射张量。QSA 组分数相同且横跨筛选边界时，选择原始位置靠前的组。

| 张量 | 轴和含义 |
| --- | --- |
| `input_ids` | `[token]`，输入 ID |
| `layers.N.hidden` | `[token, stream, hidden]`，该层输出 |
| `layers.N.route_indices`、`layers.N.route_weights` | `[token, routing_rank]`，专家 ID 和对应权重 |
| `layers.N.recurrent` | `[value_head, key_dim, value_dim]`，最后一个 token 对应的 FP32 递归状态 |
| `layers.N.conv` | `[channel, history]`，最近四个卷积输入，按时间从早到晚排列 |
| `layers.N.key`、`layers.N.value` | `[token, kv_head, head_dim]`，缓存中的 K 和 V |
| `layers.N.qsa_indices` | `[token, selection]`，QSA 选中的位置，空位填入 `-1` |
| `layers.N.index_keys`、`layers.N.index_tail` | `[complete_group, indexer_dim]` 和 `[tail_token, indexer_dim]`，已压缩的索引键和尾组的原始键 |
| `layers.N.ple_ids`、`layers.N.ple_conv` | `[token, ngram_head]` 和 `[channel, history]`，PLE 查表 ID 和短卷积历史 |
| `last_hidden`、`logits` | `[token, hidden]` 和 `[token, vocab]` |

将同一输入的原生记录按相同名称写为 Safetensors，通过 `--keys` 指定记录中需要比较的张量。工具报告最大绝对误差、均方根误差、专家集合和顺序、QSA 位置集合以及 logits 的最高分 token。

```sh
python -B validation/compare_qwen4_traces.py \
  .work/reference/single-fp32.safetensors .work/reference/native.safetensors \
  --keys 'layers.*.hidden' 'layers.*.route_indices' logits
```

模型计算语义来自 Transformers 的 Qwen4-MoE 实现，PLE 行反量化来自同一检查点发布的加载器。 [Qwen4-MoE 源码](https://github.com/huggingface/transformers/blob/2b15259ebc1d85032c9b0e8b80a18e71e7199dcc/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py) · [INT4 PLE 加载器](https://huggingface.co/chwar102145/Qwen4-35B-A3B-W4A16-G128-AutoRound-INT4PLE-G32/blob/7bf468bc8df3e49adc741a2d6cd613205e55f68b/qwen4_exp_int4_ple.py#L1055)

## 实际服务与长文档

在仓库根目录运行。服务使用带 MTP 预测头且支持 262,144 个位置的 Qwen4 MLX 权重，`CORPUS` 指向[基准语料](../docs/BENCHMARKS.md)。客户端依赖 OpenAI Python SDK、HTTPX 和 Hugging Face Tokenizers。长文验证会把三段来自本仓库的真实文本放在给定语料的开头、中部和末尾。

先用 `nflux backends` 核对 `Qwen4Moe` 的 KV 格式。以下命令在 Metal 与 CUDA 上均使用 BF16。复现 [Metal 长文档服务记录](../docs/ROADMAP.md#长文档服务检查)时将 `--kv bf16` 换成 `--kv int8`。

```sh
nflux serve --model "$MODEL" --context-length 262144 --decode mtp --kv bf16 --stats
```

在另一个终端依次运行下列命令。客户端会实际调用工具、回传结果并核对用量。两次长文验证采用不同的服务输入，都会产生预填充开销。

```sh
python -B validation/openai_sdk.py
python -B validation/long_context.py --model "$MODEL" --input-file "$CORPUS"
python -B validation/long_context.py --model "$MODEL" --input-file "$CORPUS" --pro
```

普通模式检查三处独立检索、两路并发共享、函数工具、断流后恢复、跨段联合提取和 `previous_response_id` 续答。Pro 模式要求两条探索路线和一次汇总的总输入量达到三份文档的规模，且至少复用一份文档的 token。实际共享量来自响应的 Usage 字段。

对使用 `nflux serve --on-demand` 启动的独立服务，运行 `python -B validation/openai_sdk.py --on-demand --cases chat vision responses-tool cancel pro`。文字与图片续聊应返回正确内容，独立请求之间的 `cached_tokens` 应为零。并发请求仍可共享前缀。常驻服务省略 `--on-demand`，检查前缀复用。

## 图文输入

选择含有 BF16 视觉编码器的 MLX MoE 检查点。以下命令对照 Metal 的图片编码与 CPU 参考。CPU 参考依赖 PyTorch、Pillow、Safetensors，`IMAGE` 为本地图片路径。编码器比较使用同一份缩放后 RGB 数据，阈值为逐 token 相对 L2 误差小于 0.005。

```sh
mkdir -p .work/reference
export NEUTRON_FLUX_MODEL="$MODEL"
export NEUTRON_FLUX_VISION_REFERENCE="$PWD/.work/reference/vision.safetensors"
python -B validation/vision_reference.py --model "$MODEL" --image "$IMAGE" \
  --width 416 --height 608 --out "$NEUTRON_FLUX_VISION_REFERENCE"
cargo test -p flux-metal --release --locked --lib vision_matches_pytorch -- --ignored --nocapture
```

启动服务后，运行 `python -B validation/openai_sdk.py --cases vision`。此用例还需 `rsvg-convert`，它将仓库里的两张 SVG 插图渲染为相同尺寸的 PNG。测试通过 Chat Completions 区分两张图的文字，再通过 Responses 复用相同提示，最后在 `previous_response_id` 对话中追加一张图片，检查答案和缓存用量。

## 稠密 Llama

`llama_reference.py` 读取本地 MLX 仿射张量，用 PyTorch 在 CPU 上展开权重并加载到 Transformers 的 `LlamaForCausalLM`。它检查原生对话编码、英文回答与 Python 续写，依赖 PyTorch、Safetensors、Transformers 和已构建的 `nflux`。详见[已验证配置](../docs/LLAMA.md)。
