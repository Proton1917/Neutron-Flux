# 开发与验收

| 阶段 | 验收依据 |
| --- | --- |
| M0–M2 | 工作区和离线 Metal 编译通过，完成设备实测、11 个分片核对和分词协议差分 |
| M3 | 中文、英文、代码和数学生成，逐层输出、路由、递归状态及 logits 对照，记录普通解码基线 |
| M4 | PLE 按需读取，SDK 多轮流式请求、协作推理和取消后资源释放 |
| M5–M6 | 按 GPU 时间优化执行计划，实测 MTP、DFlash2 的接受长度、数值和速度 |
| M7–M9 | 262144 个 token 总窗口，检索、联合推理、续写、工具回传、前缀共享、取消、内存与稳定性，双协议验收 |
| M10 | [Linux CUDA](CUDA.md) 已在 RTX PRO 6000 Blackwell Server Edition 上运行 MLX 4bit、MTP、图文对话和 256K 续写 |
| M11 | Blackwell 通用高并发引擎：连续批处理（`B = 1..256`）、RadixAttention 前缀树、批内 1 步 MTP、True FlashAttention-2 长预填充、StandardEngine（Llama/Qwen2/Qwen3/Qwen3-MoE）及全量化格式（BF16/FP8/NVFP4/AWQ/GPTQ/MLX/GGUF 单文件直载 + FP8 KV）在 8 个真实检查点全部验收通过 |
| M12 | `Qwen3.8-27B`（`Qwen3_5` 混合 GatedDeltaNet + 全注意力 + 原生 MTP）`sm_120a` Blackwell 极限压榨：零解包行主序 FP4/FP8 直通 `cublasLt`（1,290 / 670 TFLOPS）、180.8 TFLOPS `ldmatrix`+`cp.async`+GQA-2 `FA2-256`、分块并行 `C=64` 寄存器驻留 GDN 预填充、默认 BF16 GDN 状态与 8K 热词页 MTP，在 MXFP4 / NVFP4 / FP8 三套官方检查点全部通过 PyTorch FP32 核对与 49/49 MTP 一致性验收 |
| 后续平台 | 在对应设备上分别验证 RTX 5090、昇腾 950PR 及多卡集群（`flux-models/src/backend.rs` 多后端与 `ParallelConfig` 抽象已就位） |

M0–M4 已通过原权重加载、分词差分、逐层数值对照、生成和本机双协议 SDK 检查。MLX 4bit 权重也已通过本机 SDK 对话、取消、工具回传和 Pro 多路线检查。M5–M6 已实现普通解码、递归 MTP 与 DFlash2。M7–M9 已分别用 INT8 和 BF16 KV 完成 262,016 个输入加 128 个输出的整窗口续写。长文检索、分支、工具及稳定性分别验收。M11 已在 RTX PRO 6000 Blackwell（96 GiB）上完成 Qwen4-35B-A3B（`B=256` 达 5,086 tok/s、基础显存降 8.08 GiB）及 7 个标准架构检查点（Qwen3-8B BF16/FP8/NVFP4/GGUF、Qwen3-30B-A3B-FP8、Qwen2.5-3B AWQ/GPTQ，涵盖 BF16 与 FP8 KV）的 PyTorch FP32 数值核对、异构批一致性与高并发基准；M12 进一步完成 `Qwen3.8-27B`（MXFP4 / NVFP4 / FP8 三套官方检查点）全链路 `sm_120a` 加速与精度验收（MXFP4 达单流 82.9 tok/s、4K MTP 306.3 tok/s、`T=1.0` MTP 209.1 tok/s、`B=128` 3,422 tok/s、`B=256` 4,366 tok/s、4K/16K/65K/131K 预填充 10,354 / 9,039 / 6,210 / 4,392 tok/s），性能目标和实测结果见[基准测试](BENCHMARKS.md)。

## 图文对话

MLX MoE 检查点已通过 Metal 图像编码与 PyTorch 的逐 token 对照。Chat Completions 和 Responses 对两张同尺寸的 README 插图分别读出文字和数字，随后通过 `previous_response_id` 追加新图片，710 个输入位置中有 359 个复用了上轮状态。一次高精度图片请求在编码期间关闭流，后续算术请求用时 0.244 秒。四档推理和两路 Pro 协作都读出了截图中的指定数值。输入格式和精度选项见[图片输入](API.md#图片输入)。

## 长文档服务检查

使用 262,144 个位置的服务配置、INT8 KV 和 MTP。验证客户端将许可证、工作区清单和注意力源码的引文分布在一份长文档的开头、中部和结尾。以下为各入口的单次记录。

| 入口 | 结果 |
| --- | --- |
| Chat Completions | 首次处理 258,577 个输入 token，取得年份 2004。并发分支分别读出 Rust 版本年份 2024 和页大小 2048，各复用 258,551 个 token |
| 工具回传 | 发起整数平方根调用，参数为 9409。客户端计算并回传 97，后续回答为 97，复用 258,582 个 token |
| Responses | 单次提取三个字段均正确。使用 `previous_response_id` 追问年份差得到 20，复用 258,468 个 token |
| 取消 | 客户端关闭另一条长请求，接着发起算术提问，0.24 秒内返回正确答案 221 |
| Pro | 两条 `fixed_peer` 探索路线与一次汇总累计输入 776,030 个 token，复用 258,552 个，输出合计 214 个，返回 2048，用时 774.41 秒 |

Pro 检查设置 `max_explore_ms = 900000`。使用默认 240 秒时，探索阶段在文档预填充完成前到期，汇总仍给出正确数字，但用量中没有共享命中。首次联合检索在开放无关工具时曾触发错误的开方请求，明确要求直接抄录时又漏掉一个字段。表中联合检索使用无工具的结构化提问。示例验证具体流程，不能据此估计一般长文档问答准确率。
