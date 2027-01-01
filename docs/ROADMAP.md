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
| M12 | `Qwen3.8-27B`（`Qwen3_5` 混合 GatedDeltaNet + 全注意力 + 原生 MTP）`sm_120a` Blackwell Wave 1–3 极限压榨：零 SMEM L1+PDL `n=1` GEMV、Move-37-Ultra 688 TFLOPS 原生零重排 Blockwise FP8 GEMM、零解包 `cublasLt` FP4（含 `lm_head`）与 FP8 `FAST_ACCUM`、每通道对称 INT8 GDN 状态（37.1 MiB/会话 + `uint2` 双通道/Warp 批递推）、双缓冲 `FA2-256`、全 BF16 `ldmatrix` Chunk64 GDN + Halo 因果卷积、设备端非贪心 Top-K MTP 图循环与自动 `sm_120a` 检测，在 MXFP4 / NVFP4 / FP8 三套官方检查点全部通过 PyTorch FP32 核对、49/49 MTP 一致性与同卡 `vLLM 0.35.0` 对照验收 |
| 后端接口 | [能力声明与静态分派](ARCHITECTURE.md)已接入 Metal 和 CUDA。共享层可用独立测试后端验证调度、前缀分叉、内存压力处理、投机解码与批量错误恢复 |
| Metal 通用 Qwen | 已接入 Qwen2、Qwen3、Qwen3 MoE 和 Qwen3.5 系列文本推理。[Apple 虚拟化 GPU](METAL.md#通用-qwen-文本推理)已通过合成算子与三套 MLX 稠密权重的跨页分叉测试。后续验证完整 MoE 权重和实体设备上的吞吐量。 |
| RTX 5090 | [32 GB 单卡验收](BENCHMARKS.md#rtx-5090)覆盖 Qwen4 Unbound MLX 4bit 与 Qwen3.8 NVFP4。两者都通过真实权重加载、短代码续写和分页验证。长输出的普通解码与 MTP 存在分歧，Qwen3.8 部分 FP32 参考检查未通过 |
| 设备与配置 | `nflux devices` 与 `nflux inspect` 已在 Apple M4 Pro 和 RTX 5090 上验证，分别报告设备、模型和参数组合。CUDA 12.8 和 13.2 均完成构建和条件图重放 |
| 后端选择与会话预算 | `--backend auto`、显式选择、加载前 KV 估算和加载后并发预算已在 M4 Pro 核对。多候选选择通过独立测试后端验证。Linux 侧新增 Rust 接口已做交叉类型检查，仍需在 CUDA 设备上复测 |
| 跨平台数值检查 | Metal 和 CUDA 测试共用 [logits 比较](../validation/logits.rs)。[生成对照](../validation/README.md#生成序列对照)支持离线逐 ID 比较，实际跨设备差异单列 |
| 后续平台 | 昇腾 950PR 已预留设备标识，推理能力保持关闭。多卡拓扑已有 `ParallelConfig`，跨设备执行仍需实现与验收 |

## 新后端验收

Windows CUDA 需要适配目标平台的构建和设备接口。AMD ROCm、昇腾 950PR 与 910B 系列需要接入各自的设备运行时和计算实现。当前内置支持范围见[后端支持](../README.zh-CN.md#后端支持)。

1. 在独立 crate 中实现普通解码、会话分叉与内存策略。通过[共享层测试](../validation/README.md#共享运行时)和该后端的配置与执行测试。
2. 接入 CLI 后，核对 `nflux backends` 与加载器接受的参数组合。在目标设备上用真实权重对照输出、KV 状态和适用的专家路由，逐项验证已声明的批处理、投机和视觉能力。
3. 在相同配置下测量首 token 延迟、预填充、生成吞吐和内存占用。将设备、权重、采样、缓存状态与计时口径写入[基准记录](BENCHMARKS.md)。

## 已有设备验收记录

M0–M4 已通过原权重加载、分词差分、逐层数值对照、生成和本机双协议 SDK 检查。MLX 4bit 权重也已通过本机 SDK 对话、取消、工具回传和 Pro 多路线检查。M5–M6 已实现普通解码、递归 MTP 与 DFlash2。M7–M9 已分别用 INT8 和 BF16 KV 完成 262,016 个输入加 128 个输出的整窗口续写。长文检索、分支、工具及稳定性分别验收。M11 已在 RTX PRO 6000 Blackwell（96 GiB）上完成 Qwen4-35B-A3B（`B=256` 达 5,086 tok/s、基础显存降 8.08 GiB）及 7 个标准架构检查点（Qwen3-8B BF16/FP8/NVFP4/GGUF、Qwen3-30B-A3B-FP8、Qwen2.5-3B AWQ/GPTQ，涵盖 BF16 与 FP8 KV）的 PyTorch FP32 数值核对、异构批一致性与高并发基准；M12 进一步完成 `Qwen3.8-27B`（MXFP4 / NVFP4 / FP8 三套官方检查点）Wave 1–3 全链路 `sm_120a` 加速、精度验收与同卡 `vLLM 0.35.0` 正面对照（MXFP4 达单流 83.9 tok/s、4K MTP 305.6 tok/s、`T=1.0` MTP 208.0 tok/s、`B=128` 4,192 tok/s、`B=256` 5,700 tok/s、4K/16K/65K/131K 预填充 12,981 / 11,314 / 7,398 / 5,039 tok/s；NVFP4 `B=256` 5,493 tok/s 超 vLLM +67%；FP8 4K MTP 247.6 tok/s 超 vLLM +38%、`B=1..256` 全档领先且 `B=256` 4,189 tok/s 超 vLLM +79%），性能目标和实测结果见[基准测试](BENCHMARKS.md)。

## CUDA 扩展检查

2026-12-19 的 [G4 复测](BENCHMARKS.md#cuda-单路与-nvfp4-实验)扩展了 M12 的短序列检查。Qwen4 Unbound 通过路由、参考值、批处理和三个输入长度的 MTP 续写对照。Qwen3.8 的两份 NVFP4 检查点在 512 个输入位置上均超过 FP32 参考误差上限，默认 INT8 递归状态下的 1,024 位置续写也有分歧。固定五步在四组对照中都变慢，预填充调参没有选出更快算法。[#6](https://github.com/Proton1917/Neutron-Flux/pull/6) 已合入主分支，两项实验均[默认关闭](CUDA.md#nvfp4-experiments)，日常推理保留自适应深度。

## 按需加载

常驻和按需服务共用后端注册表。独立测试覆盖按需加载时的后端选择、自动解码选项传递、空闲释放和加载失败后重试。M4 Pro 上的显式 Metal 按需服务和自动选择的常驻服务均通过 Qwen4 图文、Chat 与 Responses 工具调用、取消和 Pro 验证。Linux x86-64 与 ARM64 已完成 CLI、运行时和 CUDA Rust 接口的交叉类型检查，按需服务仍待 CUDA 实机验证。

macOS 已验证通过回环端口唤醒服务、目录同步、并发推理、取消、工具回传和 Pro 协作。模型释放后，Responses 可按历史 ID 续聊。文字与图片续聊分别在常驻模式命中 42 和 359 个位置，在按需模式的独立请求间均为零。见[按需加载实测](BENCHMARKS.md#macos-按需加载)。

[本机启动与 MTP 对照](BENCHMARKS.md#按需启动与原生-mtp-对照)覆盖 36 对按需加载的流式聊天、分页草稿 Top-K、历史匹配后只提交部分候选的缓存续写，以及 Router 唤醒后的实际调用。

[短请求的专家驻留与草稿筛选](BENCHMARKS.md#短请求的专家驻留与草稿筛选)通过真实权重的路由、暂存槽位覆盖、跨页验证和部分提交测试。[跨层专家暂存](BENCHMARKS.md#跨层专家暂存)在另一组 36 对按需聊天中得到 99.20 tok/s 的合计解码速率，最低 86.09 tok/s，未达到稳定 100 tok/s。已安装版本通过 Router 双协议以及 SDK 的图文追问、工具调用、取消和 Pro 验证。

## 图文对话

MLX MoE 检查点已通过 Metal 图像编码与 PyTorch 的逐 token 对照。Chat Completions 和 Responses 对两张同尺寸的 README 插图分别读出文字和数字，随后通过 `previous_response_id` 追加新图片，710 个输入位置中有 359 个复用了上轮状态。一次高精度图片请求在编码期间关闭流，后续算术请求用时 0.244 秒。四档推理和两路 Pro 协作都读出了截图中的指定数值。输入格式和精度选项见[图片输入](API.md#图片输入)。

## 长文档服务检查

在 Metal 上使用 262,144 个位置的服务配置、INT8 KV 和 MTP。验证客户端将许可证、工作区清单和注意力源码的引文分布在一份长文档的开头、中部和结尾。以下为各入口的单次记录。

| 入口 | 结果 |
| --- | --- |
| Chat Completions | 首次处理 258,577 个输入 token，取得年份 2004。并发分支分别读出 Rust 版本年份 2024 和页大小 2048，各复用 258,551 个 token |
| 工具回传 | 发起整数平方根调用，参数为 9409。客户端计算并回传 97，后续回答为 97，复用 258,582 个 token |
| Responses | 单次提取三个字段均正确。使用 `previous_response_id` 追问年份差得到 20，复用 258,468 个 token |
| 取消 | 客户端关闭另一条长请求，接着发起算术提问，0.24 秒内返回正确答案 221 |
| Pro | 两条 `fixed_peer` 探索路线与一次汇总累计输入 776,030 个 token，复用 258,552 个，输出合计 214 个，返回 2048，用时 774.41 秒 |

Pro 检查设置 `max_explore_ms = 900000`。使用默认 240 秒时，探索阶段在文档预填充完成前到期，汇总仍给出正确数字，但用量中没有共享命中。首次联合检索在开放无关工具时曾触发错误的开方请求，明确要求直接抄录时又漏掉一个字段。表中联合检索使用无工具的结构化提问。示例验证具体流程，不能据此估计一般长文档问答准确率。

## Metal 稀疏预填充

Apple M4 Pro 上的 Qwen4 MLX 4bit 已通过 BF16、INT8 的分页与选组对照、16K 全词表分块检查，以及 MTP 部分提交后的续写检查。融合路径可用 `NFLUX_METAL_PREFILL=fused` 选择。分块、缓存和测量条件见[实测记录](BENCHMARKS.md#metal-稀疏预填充对照)。

## M4 Pro 短批次解码

2026-12-25 在 48 GiB M4 Pro 上使用 Qwen4-35B-A3B Unbound MLX 4bit、BF16 KV 和原生 MTP 完成[合并投影与采样回归](BENCHMARKS.md#m4-pro-的短批次投影与温度采样)。1 至 8 行短批次和 64 行预填充的分数、路由与递归状态逐项一致。温度 1.0 的 120 对按需加载对话合计从 98.37 提升至 101.53 tok/s，最低为 83.49 tok/s。四档源码讲解合计从 98.88 提升至 101.00 tok/s。以上是跨请求合计速度，单次对话仍会受内容和内存余量影响。日用版和 PR #9 隔离集成版各通过四轮按需加载图文回归。 [安装后的 Router 测试](BENCHMARKS.md#安装后通过-router-调用)中，三轮共 108 条短回答合计 96.81 tok/s，三入口轮换时为 101.58 tok/s，尚未稳定超过 100 tok/s。

## 通用 Qwen Metal 实机测试

2026-12-25 在 M4 Pro 上完成 [PR #9 的隔离测试](BENCHMARKS.md#pr-9-在-m4-pro-上的回归测试)。Qwen4 专用路径通过真实权重回归，通用路径通过合成测试。本机尚未用新增架构的完整权重做端到端验收。另在本机按需加载的连续图文请求中复现内存统计滞后，隔离验证了等待策略的修正。

[PR #9](https://github.com/Proton1917/Neutron-Flux/pull/9) 已合入主分支。本机以 `335ce80` 加本地优化重新构建，通用路径通过 Metal 分页注意力、Gated DeltaNet、MoE 路由和 BF16/MLX 跨页分叉对照。Qwen4 真实权重通过图文、工具回传、取消和 Pro 检查。[Router 复测](BENCHMARKS.md#合并-pr-9-后的本机复测)后确认模型权重已释放。
