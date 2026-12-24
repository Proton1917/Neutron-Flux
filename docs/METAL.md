# Metal 执行

Apple Silicon 使用统一内存。单个分片的映射和缓冲区分别管理，计算管线在生成前建立。针对单 token 解码、分块 Prefill 和多 token 验证分别统计读取量、计算时间与同步成本。

macOS 构建的 `nflux backends` 报告 `metal`。[Qwen4 MoE](QWEN4.md) 可用普通解码、原生 MTP 和外部 DFlash2，PLE 默认用 `direct`，也可选 `mmap`。[稠密 Llama](LLAMA.md) 使用普通解码。两者均支持 BF16 和 INT8 KV。

共享运行时可交错推进多个活跃任务。Metal 的 `max_batch()` 为 1，每次解码调用处理一个会话。单个会话仍可在一轮中验证多个候选。权重驻留和前缀快照受[内存预算](MEMORY.md)约束。

## 通用 Qwen 文本推理

实验路径按配置识别 Qwen2（含 Qwen2.5）、Qwen3、Qwen3 MoE、Qwen3.5 稠密和 MoE。使用 BF16 KV 和普通解码，`--decode auto` 会选择 `plain`。模型目录应包含配置、分词器及 BF16 或 MLX 仿射 4/8 位 Safetensors。量化投影支持 32、64、128 分组，加载器按投影检查尺度、偏置与打包维度。推理由原生 Metal 执行。

```sh
cargo build --release --locked
export MODEL="/path/to/Qwen3-0.6B-4bit"
target/release/nflux backends
target/release/nflux inspect --model "$MODEL"
target/release/nflux run --backend metal --model "$MODEL" --kv bf16 --decode plain \
  --prompt '用一句话解释什么是潮汐。' --stats
```

全注意力使用每页 128 个位置的缓存，预填充每块最多 128 个位置。Qwen3.5 的线性注意力使用 4 个卷积系数和 128 维键、值头。HF 与 MLX 导出的卷积轴顺序不同，加载器据此选择归一化权重是否加一。MoE 支持最多 256 个路由专家，每个 token 最多选 16 个，另可使用门控共享专家。当前范围为使用 SiLU、默认 RoPE 和全窗口注意力的文本模型。图片、MTP、DFlash2 与 INT8 KV 仍按各自专用路径的能力表选择。

在 Apple Silicon 上运行下列测试。第一条检查配置和权重布局，第二、三条用合成数据检查注意力、路由、递归状态与整模 logits，最后一条对本地模型比较跨页分叉后分块和逐 token 解码的结果。合成测试无需下载模型。

```sh
cargo test --release --locked -p flux-metal --test standard
cargo test --release --locked -p flux-metal --lib 'standard::' -- --ignored --test-threads=1
cargo test --release --locked -p flux-metal --test standard qwen3_bf16_and_mlx_logits_across_page_fork -- --ignored --test-threads=1
NEUTRON_FLUX_MODEL="$MODEL" cargo test --release --locked -p flux-metal --test standard standard_real_weights_prefill_and_fork -- --ignored --test-threads=1
```

### 数值验证

在 macOS 26 arm64 的 Apple Paravirtual device 上，测试以 debug 配置运行，使用 BF16 KV 和普通解码。合成测试核对了 64、128、256 维头的分页注意力，Gated DeltaNet 的卷积和递归状态，带共享专家的混合 4/8 位路由，以及 BF16 和 4 位小型 Qwen3 与 CPU 参考 logits 的一致性。

[Metal 3.2 验证](https://github.com/Proton1917/Neutron-Flux/actions/runs/51632713854)和[默认构建](https://github.com/Proton1917/Neutron-Flux/actions/runs/51634828035)均对下列 MLX 权重执行了分叉测试。空会话预填充 127 个固定 token，再从同一状态分叉。一支整块追加 4 个 token，另一支逐个追加相同的 token。每个位置的完整词表 logits 相对 L2 误差均小于 1%。该指标比较同一模型的两种执行顺序。

- [Qwen2.5-0.5B-Instruct-8bit](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-8bit)
- [Qwen3-0.6B-4bit](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit)
- [Qwen3.5-0.8B-4bit](https://huggingface.co/mlx-community/Qwen3.5-0.8B-4bit)

默认构建另用 `nflux inspect` 和 `nflux run` 检查三套原版聊天模板。上下文上限 512，温度 0，输出上限 18 个 token。每次从空缓存开始，输入 `What is the capital of France? Reply with one word.`。按上述模型顺序，分词后分别为 41、24、24 个输入 token。三次均只输出 `Paris`，各 1 个 token。

完整 MoE 检查点和实体 Mac 的速度需要分别测量。

以下各节介绍 Qwen4 的专用计算路径。

## 投影和专家

单行投影以 SIMD 组归约。短批次投影重用量化字，保持每个输出通道的输入分区和归约顺序与单步解码一致。较窄的输出矩阵沿输入轴分段计算，再合并各段的结果。大词表输出层用 SIMD 组矩阵指令同时计算多个位置。

在 3 至 8 行的 4 位投影中，Gated DeltaNet 和注意力层先将输入的奇偶通道分开，计算每八个值的和。共用同一输入的投影也共用重排结果。高四位保留在原位置，对应输入预先除以 16。路由专家的门控和上投影在同一个循环内读取激活，直接对高四位使用原比例系数的 1/16。这种按位掩码的处理参考了 [Apple MLX 的 4 位解包](https://github.com/ml-explore/mlx/blob/30cf178bb981dfe50d6a24ac9def412f16c1bce2/mlx/backend/metal/kernels/quantized.h#L402-L408)。

预填充时，线程组按块反量化，避免将整张展开的矩阵写回统一内存。macOS SDK 和部署目标均为 26 及以上时，适用的 4 位投影使用 Metal Performance Primitives 的协作张量。每次沿内维处理 32 个元素，使用原始 BF16 比例系数和偏置，以 FP32 累加。驱动无法为某个协作张量内核创建计算管线时，对应投影回退到 Metal 3.2 的 SIMD 组矩阵乘法。其余构建直接使用 Metal 3.2。构建时可以通过 `MACOSX_DEPLOYMENT_TARGET` 指定最低系统版本。

四路 Hyper-Connections 的上投影将四个分支的对应列放入同一个 64 × 64 块。在共享存储中计算门值并立刻加权混合，只写回结果和草稿所需的特征。对于至少 512 行且能按 32 行分块的输入，Metal 4 内核借用尚未写入的门值缓冲区，按批次展开一次低秩投影的 4 位权重，供所有行块读取。计算注入门时，长批次共用一次输入读取，短批次则在同一网格中完成低秩投影、SiLU 和注入门计算。

常驻专家的索引直接指向映射的 Safetensors。MLX 分片中张量起点可能在奇数字节，内核以字节对齐的向量读取，再重组量化字。预填充按专家整理同一批内的位置，每块最多 16 行。短验证块的门控与上投影按路由直接寻址，下投影按专家分组。只命中一次的专家也保持所在投影的归约顺序。最后按原始 Top-8 权重和共享专家门控合并结果。

## 注意力与状态

Gated DeltaNet 以值头、值维、键维存储递归状态。长批次中，每个 SIMD 组同时处理四个值通道，共用查询、键和门控值。至多八行的批次按值头调度，每个线程组在一次调用内完成卷积、递归更新和门控归一化。验证时只记录键、门控值和更新向量。提交时将已接受的前缀交给会话，下一次扫描载入初态时直接应用这些增量。

稀疏注意力先为每组四个位置计算索引分数，选择得分最高的 512 组并保留可见尾组。基数选择的首轮同时检查指数和五位尾数，若第 512 名落在两端任一合并桶中，则从完整指数开始细分。最后按组号顺序写出选中项，同分时取较早的组。短批次将可见键值分片，合并各片的 Softmax 统计量。较长批次按 KV 头组织稀疏打分和加权求和，复用同一组 K/V。INT8 反量化在读取时完成。

## 融合预填充实验

Qwen4 默认使用分步计算（`NFLUX_METAL_PREFILL=baseline`）。在进程启动时设置 `NFLUX_METAL_PREFILL=fused` 可启用实验管线。它用于需要输出且一次处理超过 8 行的稀疏注意力，支持 BF16 和 INT8 KV。至多 8 行的注意力仍使用分片归约。首次调度融合内核时，标准错误会输出 `nflux:metal-prefill fused`。

两条路径共用分页 KV、稀疏选组和点积实现。基线每 64 行分别调度打分、Softmax 和加权求和。融合路径为每行的每个 KV 头分配一个 256 线程的线程组。8 个 SIMD 组共享查询向量，先分段计算分数，再按查询头重排。每条 SIMD 通道按基线顺序累加分母，先归一化再乘 V，避免在线更新最大值引入的舍入差异。每条通道读取 8 个相邻的 V 分量，计算后按对应的列顺序写回。

普通解码在处理只需写入 KV 的中间分块时，最后一层保存 K、V 和索引即可。融合路径在这里省去查询投影、注意力输出和后续的专家计算。需要返回分数、验证草稿或采集逐层记录时仍执行完整前向。MTP 和 DFlash2 需要主干状态，也保留完整计算。

每次预填充 1,024 行时，每个全注意力层的打分、Softmax 和加权求和从 48 次调度降至 1 次。准备 KV 和稀疏选组另计。融合路径让稀疏索引打分和短批次归约复用同一块缓冲区，按可见组数决定每批打分的行数。以 262,144 上下文、1,024 行分块为例，两项合计从 25,296,896 字节降到 16,777,216 字节。这个数字仅表示工作缓冲区的分配量。目标设备的数值和性能检查见[预填充对照](../validation/README.md#metal-预填充对照)。

## 测量

对 Qwen4 运行 `nflux bench --model "$MODEL" --suite profile` 会在运算阶段之间插入同步，用 Metal 的开始和结束时间定位热点。额外同步会改变运行时调度。端到端延迟和吞吐量采用[完整生成测量](BENCHMARKS.md#命令)。
