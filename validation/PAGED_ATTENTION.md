# 标准 CUDA 分页注意力的精度与性能验证

基线为 [22f0ea8](https://github.com/Proton1917/Neutron-Flux/commit/22f0ea8e21cc5c48ef29bf05692f952fa6be1bf5)。[原始验收记录](https://github.com/Proton1917/Neutron-Flux/blob/22f0ea8e21cc5c48ef29bf05692f952fa6be1bf5/docs/BENCHMARKS.md)的指标为全词表 logits 的最坏逐行相对 L2 和首选词一致率。下面的单层误差均以注意力输出为对象。两种指标分别报告。

## 误差在哪里产生

| 阶段 | 对照对象 | 解释 |
| --- | --- | --- |
| 输入投影 | 同一层、同一绝对行的 hidden、Q、K、V | 512 与 256 行的投影可能走不同算法。逐张量 FP8 和 NVFP4 的激活缩放涉及整个输入矩阵，后 256 行可能影响前 256 行的量化 |
| 旋转和写页 | 经 bias、QK 归一化、RoPE 后的 K，以及加 bias 后的 V | BF16 在写入时舍入。FP8 先按位置和头分别为 K、V 计算尺度，再做 E4M3 量化。反量化值进入 MMA 前还需转 BF16 |
| 读页和掩码 | 页表、两个数据面和两个可选尺度面、可见行数 | 32 行 tile 对齐四档页长。用乱序物理页、写保护字节、尾部毒值和非对齐分块验证跨页 |
| 注意力运算 | 固定 GPU 产生的 Q/K/V，独立计算直接 FP64 softmax 和分页结果 | 常规 256、512 行预填充走 FA2。原始 256 维路径还要求足够的动态共享内存。63 行走在线核，已含 Q 和未归一化概率的低项。仅在线分片路径调用合并核 |
| 层间传播 | 每层输入 hidden、注意力投影输出 delta、下一层输入 | 标准后端中的 GDN 在前向调用边界保存状态，默认 INT8。卷积历史使用 BF16。分块还会改变这两类状态的存取 |
| 输出 | 同一串 input_ids、同一权重和 FP32 参考 | 逐行核对完整 logits、首选词、首个超限位置和最差位置，再比较独立进程输出哈希 |

一次 512 行前向在页长 256 时也要跨物理页。两次 256 行前向多了调用边界。两次调用之间保留同一会话，关键差别包括历史值的可用精度、投影形状和递归状态写回。原记录中的双项 FP16 实验同时保留了未舍入的块内 K/V，切换块长后有多项条件同时改变。

## 有界残差

标准 CUDA 后端在模型构造时读取 `NFLUX_CUDA_KV_RESIDUAL_TOKENS`。默认值 0 保留原注意力分派。正值须为 32 的倍数，实际保护长度 B 取该值与上下文上限的较小者。保护范围固定为绝对位置 0 到 B−1。可按工作负载把 B 设为完整上下文，或者只为一段前缀付费。超过范围的 K/V 保留普通页精度。B 为正时，Q 和概率的双项计算覆盖整段上下文。

对每个经预处理的 FP32 分量 x，令 h 为读取普通页后送入 Tensor Core 的 BF16 值，补充平面存储 `l = BF16(x - float(h))`。FP8 写入器从实际 E4M3 字节和该头的 FP32 尺度重建 h，纳入二次舍入。Q 和未归一化概率也拆成高低两项。QK 与 PV 各保留高高、低高、高低三项乘积，省略低低项。最大值、分母、缩放和输出累加为 FP32。归约保持固定顺序，沿用现有分片和图键。引擎内策略固定，图重放从当前会话参数取补充平面地址。

低项布局为 `[KV层, K或V, 绝对位置, KV头, 通道]`。标准预填充、单行、批解码、验证和 MTP 刷新共用写入逻辑。每次 fork 深拷贝补充平面，普通页继续写时复制。拒绝的后缀由可见长度屏蔽，再写同一位置时更新两项。增加的每会话显存为 `4 × B × L × Hkv × D` 字节，L 包含启用的 MTP KV 层。该分配进入 session_base_bytes 和 private_bytes。以 L=17、Hkv=4、D=256 为例，B=256 和 512 分别增加 17 和 34 MiB。开启后每次分叉也要拷贝这部分容量，短请求同样预留。

计算成本随访问位置而异。保护区内的预填充每个乘积从一次 MMA 增至三次，原在线核从两次增至三次。保护区外使用两次。补偿预填充在 256 维使用通用 64 行查询块，每个键块重新载入 Q 片段，缩短寄存器占用时间。显存流量和指令开销需与具体设备上的并行度一并测量。

## 运行顺序

从仓库根目录执行。CPU 校验使用 C++17、Python 3.10 以上和 NumPy。每次调用在 `.work` 下创建独立目录并打印路径。

```sh
bash validation/paged_check.sh cpu
```

`paged_reference.py` 的直接参考在 FP64 中计算可见 K 的所有点积，减去全行最大值，归一化后对 V 加权。该函数独立于分页、分片及 CUDA 代码。分块算术模型使用 NumPy FP32 近似 Tensor Core 的归约，结果用于消融。可传入 `--input layer.npz`，张量形状见脚本开头。`paged_sweep.py` 输出含多种子、页长、分片和残差预算的 CSV，预算 0 列表示单独补偿 Q 和概率，原 FA2 另列。第 513 行专门检查超出 512 行保护范围的行为。

在 NVIDIA 主机上编译无权重测试。命令默认遍历 32、64、128、256 四档页长。只跑一档可指定 `PAGES=256`。下例使用 Blackwell 的编译目标。

```sh
export NFLUX_CUDA_ARCH=sm_120a
bash validation/paged_check.sh device
```

`paged_device.cu` 直接运行生产写页和注意力核。比较完整 512 行、两次 256 行和 19 次不规则分块，覆盖单步读回、三档头维度、三种 GQA 比例、两种 KV 以及 0、256、512 三种预算。每次改变物理页顺序，逐字节核对数据、尺度、残差和哨兵。相同分片顺序和相同 Q/K/V 的两种均匀分块、物理页置换前后须逐位一致。使用 CPU FP64 对照全部输出行。局部合成测试的误差断言与真实 logits 门槛分开。

## 真实权重与逐层跟踪

使用只读本地模型目录。需要 Rust、CUDA、cuBLAS、NumPy、Safetensors、PyTorch 和 Transformers。复测原始记录时使用 [nvidia/Qwen3.8-27B-NVFP4 的同一修订](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4/tree/482ca0f3832238542f8f5295dde86b5f22711d80)及其分词器。复用历史 512 行参考时指定 `REFERENCE=/path/to/reference.safetensors`。省略时按原重复句生成新的严格 FP32 参考，关闭 TF32。两份参考宜分别保留。

```sh
export MODEL=/path/to/local/checkpoint
export CARGO_TARGET_DIR="$PWD/target"
export NFLUX_CUDA_ARCH=sm_120a
unset NFLUX_CUDA_ATTN_DIAGNOSTIC NFLUX_CUDA_ATTN_TRACE_DIR
export NFLUX_CUDA_KV_PAGE_TOKENS=256
export BUDGET=512
bash validation/paged_check.sh model
```

每轮固定相同的 512 个参考 token、4096 上下文、1024 工作区、冷会话和完整词表输出。两种 KV 分别以 512 与 256 为调用行数，默认 INT8 和对照 FP32 GDN 状态各跑两次独立进程。工具同时留下预算 0 和 B 的结果。任何一组失败都会使总命令非零退出，包括基线已知失败。分别查看两个 JSON 的 cases、accuracy_pass、deterministic 和 passed。分块记录中的 vs_single_call 另以同配置单次前向为分母，列出首个数值差异行、首个首选词差异行和每块最坏相对 L2。验收始终以独立 FP32 数据为准。首选词一致率至少 95%，BF16 最坏逐行相对 L2 严格小于 0.08，FP8 严格小于 0.15。非有限值、空输出、参考形状错误或残差未生效均会失败。

在 `model` 打印的目录内查看两组结果。下例以默认 B=512 为例，行号从零开始。

```sh
M=.work/paged.XXXXXXXX
python3 - "$M/kv-0.json" "$M/kv-512.json" <<'PYTHON'
import json, sys
for filename in sys.argv[1:]:
    with open(filename) as f:
        report = json.load(f)
    print(filename, 'passed', report['passed'])
    for c in report['cases']:
        keys = ('kv', 'gdn', 'chunk', 'matching_top1', 'max_relative_l2', 'worst_row',
                'first_over_limit', 'deterministic', 'passed', 'error')
        print({k: c[k] for k in keys if k in c})
PYTHON
```

单独执行逐层跟踪。基线超限时仍可运行这一步。

```sh
bash validation/paged_check.sh trace
```

跟踪构建通过 `NVCC_PREPEND_FLAGS=-DNFLUX_CUDA_ATTN_TRACE` 开启。每组首个进程同步导出激活和页数据，后续进程核对输出哈希。仅在启用跟踪的完整前向中导出。默认矩阵会导出 16 组跟踪。以 64 层、隐藏维度 5120 为例，单是 16 组 hidden 和 delta 就占 20 GiB。请为页数据、Q/K/V、参考和临时 logits 再预留空间。文件含 token 和激活，留在本地。独立逐层 FP32 导出适用于已有显式层循环的参考实现。其他架构可复用已有 logits 参考并省略下面的 `--reference`。

```sh
T=.work/paged.XXXXXXXX
python3 -B validation/paged_trace.py \
  --trace "$T/trace-512/fp8-int8-256" --compare "$T/trace-512/fp8-int8-512" \
  --reference "$T/reference" --positions 0 62 63 254 255 256 257 510 511 > "$T/layers.json"
```

T 取跟踪命令打印的目录。省略 `--positions` 检查全部行。可用 `--layer 0` 等 KV 层序号选择局部注意力重放，所有主干层仍检查 hidden 和 delta。两次运行及独立参考的 token ID 须一致。复用外部参考时，将 `--reference` 指向与其配套且包含 ids.json 的逐层目录，或省略。first_difference 是首次 FP32 数值差异，需结合逐层相对 L2 判断量级。所有行号和层号从零起算。

- 页检查报错时，优先检查层偏移、槽位、尺度、写时复制及残差。页检查验证可见元素，无权重设备测试另逐字节检查保护区。
- output_vs_original 衡量给定本层原始 Q/K/V 时的总注意力误差。output_vs_stored 和 output_vs_protected 分别以普通页和补偿后的数学值为参考。output_vs_candidate 对照三项乘积的离线近似。
- 若前半段已经出现 Q/K/V 差异，检查投影和上游层。可重复运行 `NFLUX_CUDA_ATTN_DIAGNOSTIC=1 bash validation/paged_check.sh trace`，旁路 FP4 Lt、FP8 Lt 和块式 FP8 W8A8 三种分派。值 2 在此基础上改用逐步 GDN 递推。GDN 状态格式仍由各测试项控制，卷积历史仍是 BF16。这两档仅供归因。
- 用 `paged_acceptance.py --rows 63 --chunks 63` 配套 63 行独立参考检查短重复句和代码。另以 13 行问题及对应参考检查首选词。所有测试均需固定分词结果。

## 性能与确定性

用普通 release 构建做验收。先在相同 GPU、驱动、权重和输入下核对真实输出、分叉、异长批次、CUDA Graph、MTP 部分提交与续写。模型含专家时另核对路由。以下示例复用模型验证生成的参考。对两种设备、两种格式和两种分块分别记录结果。

```sh
export NEUTRON_FLUX_MODEL="$MODEL"
export NEUTRON_FLUX_STD_REFERENCE="${REFERENCE:-$M/reference.safetensors}"
export CORPUS="$PWD/crates/flux-cuda/kernels/network.cuh"
export NFLUX_CUDA_KV_RESIDUAL_TOKENS=512
unset NFLUX_CUDA_ATTN_TRACE_DIR NFLUX_CUDA_ATTN_DIAGNOSTIC
for kv in bf16 fp8; do
  NEUTRON_FLUX_KV="$kv" cargo test --release --locked -p flux-cuda --lib standard_ -- \
    --ignored --nocapture --test-threads=1 || exit 1
done
cargo build --release --locked || exit 1
perf=$(mktemp -d .work/paged-perf.XXXXXXXX)
echo "$perf"
for kv in bf16 fp8; do
  for chunk in 512 256; do
    python3 -B validation/cuda_dispatch.py --experiment kv-residual \
      --nflux "$CARGO_TARGET_DIR/release/nflux" --model "$MODEL" --input-file "$CORPUS" \
      --kv "$kv" --decode plain --lengths 512,1024,4096 --chunk-size "$chunk" \
      --residual-tokens 512 --repeats 7 > "$perf/$kv-$chunk.json" || exit 1
  done
done
```

复测原吞吐表的 BF16 形状时，保持 4096 上下文、1024 分块、64 个输出和一次预热后的三次计时。

```sh
python3 -B validation/cuda_dispatch.py --experiment kv-residual \
  --nflux "$CARGO_TARGET_DIR/release/nflux" --model "$MODEL" --input-file "$CORPUS" \
  --kv bf16 --decode plain --lengths 63,256,1024 --context-length 4096 \
  --chunk-size 1024 --output-tokens 64 --residual-tokens 512 --repeats 3
```

CORPUS 取覆盖最长输入的固定文件。A/B 工具核对后端、设备、预算变化、空缓存与每轮贪心 token，丢弃各档第一次预热，报告 TTFT、预填充和生成速度、P95 单 token 延迟、引擎分配量及会话预算。两种策略的生成 ID 有分歧时暂停性能比较，在固定 token 的验收结果中检查原因。cuda_bytes 表示引擎登记量，进程显存峰值需另用 NVML 采样并报告采样间隔。使用相同方法比较原提交和补丁关闭补偿时的默认路径，并保留工具链、架构、模型版本、命令和完整 JSON。
