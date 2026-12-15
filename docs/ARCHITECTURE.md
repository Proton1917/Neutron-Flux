# 推理架构

`nflux` 解析命令行，`flux-core` 定义请求、采样与输出事件。`flux-models` 读取配置，按架构选择权重布局、分词和嵌入规则。原始权重映射的生命周期覆盖所有在用的设备缓冲区。

`flux-metal` 管理 Metal 设备、计算管线和模型执行顺序。每个会话独立持有递归状态、卷积历史和注意力缓存。主模型的只读数据由调度器统一持有。`flux-runtime` 负责调度、采样和停止条件。`flux-server` 将 HTTP 和 Pro 推理请求交给同一调度器。`flux-bench` 通过实际推理入口计时。

Linux 使用 [`flux-cuda`](CUDA.md)。两个后端共用 `flux-models::execution` 的解码选项、验证块和输出类型，由 `flux-runtime::backend` 按编译目标选择实现。CUDA 使用设备显存保存分页 KV、递归状态和预测头，短批次通过 CUDA Graphs 重放。Metal 继续采用 Apple 统一内存和按需映射策略。

后端按 Prefill、Decode、Verify 和会话分支定义计算边界。权重布局、调度粒度和内存分配由设备后端决定。
