# 推理架构

`nflux` 解析命令行，`flux-core` 定义请求、采样与输出事件。`flux-models` 读取配置，按架构选择权重布局、分词和嵌入规则。原始权重映射的生命周期覆盖所有在用的设备缓冲区。

`flux-server` 将 HTTP 和 Pro 推理请求交给 `flux-runtime`。工作线程持有模型，负责请求调度、采样和停止条件。会话通过分叉共享已有前缀，独立推进后续状态。`flux-bench` 通过实际推理入口计时。

启用默认的 `native` 特性时，原生适配层在 `COMPILED_BACKENDS` 中登记本次构建提供的执行器。`flux_runtime::backend` 保留平台默认实现的导出。macOS 的 [`flux-metal`](METAL.md) 使用 Apple 统一内存和按需映射。Linux 的 [`flux-cuda`](CUDA.md) 在显存中保存分页 KV 和模型状态，通过 CUDA Graphs 重放短批次。两者共用 `flux_models::execution` 的解码选项、验证块和输出类型。

后端按 Prefill、Decode、Verify 和会话分支定义计算边界。权重布局、调度粒度和内存分配由设备后端决定。

## 后端能力与模型加载

内置后端通过 [`BackendProfile`](../crates/flux-models/src/backend.rs) 声明名称、PLE 读取方式和一组 `ModelSupport`。每种模型架构只出现一次。首个 PLE 模式为 CLI 默认值。`nflux backends` 以 JSON 输出这份[能力表](../README.zh-CN.md#后端支持)，无需模型目录或设备初始化。`--backend` 接受 `auto` 或能力表中的名称。

`run`、`serve`、`inspect` 和 `bench` 共用[后端注册表](../crates/flux-runtime/src/registry.rs)。默认 `--backend auto` 按注册顺序检查模型配置、权重布局与默认设备，选择第一个满足条件的执行器。只有一个候选时，命令直接交给该后端检查，避免重复解析检查点。显式指定后端时不回退。当前生产构建在 macOS 上登记 Metal，在 Linux 上登记 CUDA。多候选选择已通过测试后端验证，尚未在同一主机并用多个硬件后端。

`serve --on-demand` 同样在启动时选定后端。`Registration::on_demand` 按该后端的能力表检查配置，首次推理时才创建对应的 `Worker<B>`。并发任务共享模型，最后一个任务结束后释放权重与会话缓存。后续请求沿用同一注册项，重新加载时仍将原始解码选项交给后端。

加载时，`BackendProfile::prepare` 读取模型架构并校验具体组合。例如 CUDA 的标准模型可以使用 FP8 KV，Qwen4 MoE 路径要求 BF16 KV。`--decode auto` 根据模型元数据和后端支持选择解码器。Metal 显式指定外部草稿时保留自适应深度。

`nflux devices` 通过各原生后端的 `devices()` 返回 [DeviceReport](../crates/flux-models/src/backend.rs)。Metal 通过 registry ID 标记系统默认设备，报告统一内存的推荐工作集和单缓冲上限。CUDA 按进程可见序号枚举，查询当前设备可用显存时不切换设备。无法直接查询的数值保留为 `null`。

`nflux inspect` 使用 `ModelInfo::inspect` 读取配置和张量目录，在 [Inventory](../crates/flux-models/src/compatibility.rs) 中复用已打开的检查点。运行时通过 `inspect_options` 调用加载器的参数解析与原生布局检查，分开报告 `model_compatible` 和 `device_available`。已知但不兼容的组合返回具体原因。无法读取检查点、分词器或无法解析参数时命令报错退出。可用设备和合法配置不能替代权重加载及实际会话的内存检查。

CUDA 先上传原始张量，逐层完成矩阵布局重排。每层在释放队列中的原副本前同步设备，保留嵌入、共用权重和仍需读取的原始布局。标准模型的 MTP 验证在相邻位置间使用单步状态相同的舍入和卷积历史，部分提交保留原始 INT8 检查点编码。Qwen4 的批量草稿上限取后端上限与工作区行数一半的较小值，每个会话需同时容纳锚点和草稿。

Metal 的 [Standard 文本路径](METAL.md#通用-qwen-文本推理)与 CUDA 共用 `flux_models::standard::Checkpoint`。设备端按层选择全注意力或 Gated DeltaNet，再执行稠密前馈或路由专家。全注意力复用 Llama 的 BF16 分页缓存与写时复制，递归层单独保存卷积历史和 FP32 状态。运行时估算活跃会话数时计入这部分固定开销。分叉只复制递归状态和页表引用，首次追加时复制仍由多个分支共享的尾页。

## 接入新的计算后端

`Runtime` 保留统一的请求队列和 `Engine` 接口。内置路径 `Runtime::load` 选定注册项后，通过一次函数指针调用进入 `Runtime::load_with::<B>`。工作线程内部的 `Worker<B>`、前缀缓存、批处理和解码循环按具体后端类型编译。模型和会话在工作线程内创建与销毁，因此可以持有仅在该线程有效的设备句柄。每个后端可以自行融合算子、重放计算图或管理显存。

新后端可以在独立 crate 中依赖 `flux-runtime`，设置 `default-features = false` 以跳过内置 Metal 和 CUDA 依赖。应用通过 `Runtime::load_with::<MyModel>(root, options)?` 选择实现。Cargo 会合并同一次构建中对同一依赖启用的特性。独立测试后端时应只构建目标包。

在 [executor.rs](../crates/flux-runtime/src/executor.rs) 中定义了三项契约。

| 接口 | 后端职责 |
| --- | --- |
| `Backend` | 绑定会话类型和并发上限，实现加载、创建会话、复制前缀、预填充和单步生成。通过草稿宽度、批量上限和视觉配置启用对应的扩展方法。 |
| `SessionState` | 报告已提交的 token 数和会话独占的内存字节数。分叉后各会话可以独立追加 token。 |
| `MemoryPolicy` | 报告内存预算、已用量和可用余量。实现 `session_base_bytes()` 可按加载后的内存预算下调活跃任务上限，默认采用 `Backend::LIMITS.active`。需要动态调节权重驻留时，启用 `MANAGES_RESIDENCY` 并实现压力检测与回收方法。 |

实现 `Backend::load` 时，先调用 `BACKEND.prepare(root, options)?`，再按解析后的架构和选项创建设备资源。`Runtime::load_with` 调用后端的加载器，模型通过 `options()` 返回最终配置。固定驻留后端默认跳过解码期间的压力轮询。具体上限与回收策略见[模型与会话内存](MEMORY.md)。

先实现单路普通解码，再按需启用批处理、投机解码和视觉输入。批处理按传入的会话顺序逐一返回结果。投机验证为锚点和每个候选各返回一行，提交时仅保留被接受的路径。共享运行时在批量结果数不匹配时通知整批请求，验证结果缺行时向当前请求返回错误。

接入官方 `nflux` 时，参照 [Cargo 特性](../crates/flux-runtime/Cargo.toml)、[后端导出](../crates/flux-runtime/src/lib.rs)和[原生适配](../crates/flux-runtime/src/native.rs)接入目标平台，为具体模型类型调用 `Registration::new::<B>`，绑定能力表、设备枚举、检查点预检和 KV 布局。将该项加入 `COMPILED_BACKENDS`，[CLI](../crates/neutron-flux/src/main.rs) 和基准按同一份注册信息选择执行器。独立应用可直接使用 `Runtime::load_with`。

[测试后端](../crates/flux-runtime/src/tests.rs) 使用一个小型词表和确定性输出，覆盖请求、前缀复用、投机验证、内存压力恢复和批量返回。可以单独运行以下测试。

```sh
cargo test -p flux-runtime --no-default-features --locked
```

随后用新后端自己的测试和[真机验证](../validation/README.md)检查权重、设备计算与会话状态。
