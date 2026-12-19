# 推理架构

`nflux` 解析命令行，`flux-core` 定义请求、采样与输出事件。`flux-models` 读取配置，按架构选择权重布局、分词和嵌入规则。原始权重映射的生命周期覆盖所有在用的设备缓冲区。

`flux-metal` 管理 Metal 设备、计算管线和模型执行顺序。每个会话独立持有递归状态、卷积历史和注意力缓存。主模型的只读数据由调度器统一持有。`flux-runtime` 负责调度、采样和停止条件。`flux-server` 将 HTTP 和 Pro 推理请求交给同一调度器。`flux-bench` 通过实际推理入口计时。

Linux 使用 [`flux-cuda`](CUDA.md)。两个后端共用 `flux-models::execution` 的解码选项、验证块和输出类型，由 `flux-runtime::backend` 按编译目标选择实现。CUDA 使用设备显存保存分页 KV、递归状态和预测头，短批次通过 CUDA Graphs 重放。Metal 继续采用 Apple 统一内存和按需映射策略。

后端按 Prefill、Decode、Verify 和会话分支定义计算边界。权重布局、调度粒度和内存分配由设备后端决定。

## 后端能力与模型加载

`nflux backends` 以 JSON 列出当前二进制编入的后端、PLE 模式和各模型架构可用的 KV 格式及解码器。此命令只读取静态配置，无需模型目录或 GPU。设备是否可用、显存是否充足以及权重是否齐全在加载时检查。

`run`、`serve` 和 `bench` 从 `flux_runtime::backend::BACKEND` 读取命令行可选值。加载时，`BackendProfile::prepare` 读取模型架构并校验具体组合。例如 CUDA 的标准模型可以使用 FP8 KV，Qwen4 MoE 路径要求 BF16 KV。`auto` 根据模型元数据和后端支持选择解码器。Metal 显式指定外部草稿时保留自适应深度。

## 接入新的计算后端

`Runtime` 保留统一的请求队列和 `Engine` 接口。内置路径 `Runtime::load` 调用 `Runtime::load_with::<flux_runtime::backend::Model>`。工作线程内部的 `Worker<B>`、前缀缓存、批处理和解码循环按具体后端类型编译。模型和会话在工作线程内创建与销毁，因此可以持有仅在该线程有效的设备句柄。每个后端可以自行融合算子、重放计算图或管理显存。

新后端可以在独立 crate 中依赖 `flux-runtime`，设置 `default-features = false` 以跳过内置 Metal 和 CUDA 依赖。应用通过 `Runtime::load_with::<MyModel>(root, options)?` 选择实现。Cargo 会合并同一次构建中对同一依赖启用的特性。独立测试后端时应只构建目标包。

在 [executor.rs](../crates/flux-runtime/src/executor.rs) 中定义了三项契约。

| 接口 | 后端职责 |
| --- | --- |
| `Backend` | 绑定会话类型和并发上限，实现加载、创建会话、复制前缀、预填充和单步生成。通过草稿宽度、批量上限和视觉配置启用对应的扩展方法。 |
| `SessionState` | 报告已提交的 token 数和会话独占的内存字节数。分叉后各会话可以独立追加 token。 |
| `MemoryPolicy` | 报告内存预算、已用量和可用余量。需要动态调节权重驻留时，启用 `MANAGES_RESIDENCY` 并实现压力检测与回收方法。 |

模型加载时可用 `BackendProfile::prepare(root, options)` 按架构校验选项。固定驻留后端默认跳过解码期间的压力轮询。内置适配见 [native.rs](../crates/flux-runtime/src/native.rs)。将新后端加入官方 CLI 还需配置构建依赖、后端导出和命令行能力表。

[测试后端](../crates/flux-runtime/src/tests.rs) 使用一个小型词表和确定性输出，覆盖请求、前缀复用、投机验证、内存压力恢复和批量返回。可以单独运行以下测试。

```sh
cargo test -p flux-runtime --no-default-features --locked
```
