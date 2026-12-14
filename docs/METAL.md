# Metal 执行

Apple Silicon 使用统一内存。单个分片的映射和缓冲区分别管理，计算管线在生成前建立。针对单 token 解码、分块 Prefill 和多 token 验证分别统计读取量、计算时间与同步成本。

普通解码的优先测量对象为 Gated DeltaNet、LM Head 与 Hyper-Connections。按计划的模型形状估算，三项合计约占单步活跃权重读取量的 72%。实际带宽以设备计时和完整操作耗时为准。
