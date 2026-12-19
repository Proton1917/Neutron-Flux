# 推理架构

`nflux` 解析命令行，`flux-core` 定义请求、采样与输出事件。`flux-models` 读取配置，按架构选择权重布局、分词和嵌入规则。原始权重映射的生命周期覆盖所有在用的设备缓冲区。

`flux-metal` 管理 Metal 设备、计算管线和模型执行顺序。每个会话独立持有递归状态、卷积历史和注意力缓存。主模型的只读数据由调度器统一持有。`flux-runtime` 负责调度、采样和停止条件。`flux-server` 将 HTTP 和 Pro 推理请求交给同一调度器。`flux-bench` 通过实际推理入口计时。

Linux 使用 [`flux-cuda`](CUDA.md)。两个后端共用 `flux-models::execution` 的解码选项、验证块和输出类型，由 `flux-runtime::backend` 按编译目标选择实现。CUDA 使用设备显存保存分页 KV、递归状态和预测头，短批次通过 CUDA Graphs 重放。Metal 继续采用 Apple 统一内存和按需映射策略。

后端按 Prefill、Decode、Verify 和会话分支定义计算边界。权重布局、调度粒度和内存分配由设备后端决定。

## 后端能力与模型加载

`nflux backends` 以 JSON 列出当前二进制编入的后端、PLE 模式和各模型架构可用的 KV 格式及解码器。此命令只读取静态配置，无需模型目录或 GPU。设备是否可用、显存是否充足以及权重是否齐全在加载时检查。

`run`、`serve` 和 `bench` 从 `flux_runtime::backend::BACKEND` 读取命令行可选值。加载时，`BackendProfile::prepare` 读取模型架构并校验具体组合。例如 CUDA 的标准模型可以使用 FP8 KV，Qwen4 MoE 路径要求 BF16 KV。`auto` 根据模型元数据和后端支持选择解码器。Metal 显式指定外部草稿时保留自适应深度。

新增执行器时，在后端 crate 导出一个名为 `BACKEND` 的 `BackendProfile`，为每种支持的架构提供唯一的 `ModelSupport` 条目。第一个 PLE 模式为默认值。当前 CLI 以 BF16 KV 和普通解码作为基线。模型加载入口先调用 `BACKEND.prepare(root, options)?`，再进行设备初始化和权重加载。可用 `cargo test -p flux-models --locked` 独立验证选项解析。接入运行时还需要实现模型、会话和计算方法，并配置 Cargo 依赖及 `flux_runtime::backend` 的编译选择。
