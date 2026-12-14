# 测量方法与性能记录

以下实测使用 Apple M4 Pro，20 核 GPU，48 GiB 统一内存，macOS 27.2.1 和 Rust 1.96.0。测试模型、KV 精度、语料、计时与重复次数分别列出。图表中的 tok/s 均按实际输入或最终输出计数。

## MLX 4bit 整模型续写

测试使用 [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) v1.4、检查点自带的 MTP、512 行分块和按需读取的 PLE。草稿和主模型共享输出权重。每个长度关闭前缀复用，采用贪心解码。语料中的控制符按分词器定义编码，生成期间保留 EOS，达到 128 个 token 后停止。每行是一次完整请求。

| 输入 | KV | Prefill | Decode | 验证轮数 | Metal 分配量 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,024 | BF16 | 738.57 | 108.47 | 45 | 18.88 GiB |
| 4,096 | BF16 | 724.76 | 164.76 | 21 | 18.97 GiB |
| 8,192 | BF16 | 720.63 | 72.29 | 62 | 19.05 GiB |
| 200,000 | INT8 | 680.03 | 139.69 | 21 | 21.12 GiB |
| 262,016 | INT8 | 673.69 | 156.25 | 18 | 21.81 GiB |

200,000 和 262,016 两个输入的首个 token 分别用时 294.11 和 388.93 秒。两次长请求共 12,036 次内存压力采样，峰值为正常，交换空间峰值增量为 0。末次请求共用满 262,144 个位置。三次短请求的 384 个输出 token 与相同精度的普通解码逐个一致。长请求使用 INT8 KV，不能据此推断 BF16 的输出。

同一份语料在不同位置的续写难度相差很大。4K 的 C++ 绑定代码包含多段相似的参数清单，8K 之后是压缩过的 JavaScript。长请求末尾的代码也具有重复结构。结果同时受输入内容、草稿接受率和内存状态影响。

### 复现

将 `MODEL` 指向本地权重，将 `CORPUS` 指向 oMLX v0.8.6rc1 的 [Code (Mixed) 原始文件](https://raw.githubusercontent.com/jundot/omlx/v0.8.6rc1/omlx/admin/bench_corpora/code_mixed.txt)。以下 ID 固定分词前的前缀，省略时使用随机 ID。

```sh
ID=3b3ba19b-a662-4d83-9339-6a365328364b
nflux bench --model "$MODEL" --suite corpus --input-file "$CORPUS" \
  --benchmark-id "$ID" --lengths 1024,4096,8192 --output-tokens 128 \
  --decode mtp --kv bf16 --context-length 16384
nflux bench --model "$MODEL" --suite corpus --input-file "$CORPUS" \
  --benchmark-id "$ID" --lengths 200000,262016 --output-tokens 128 \
  --decode mtp --kv int8 --context-length 262144
```

## 统计方法

`--suite corpus` 每个长度测一次。`--suite full` 分开记录每种解码器的首次请求、预热后样本和完整前缀命中。8,192 个输入 token 以内预热两次后测七次，长任务测三次。默认代码续写长度覆盖 512、2,048、8,192、32,768、65,536、131,072 至配置的完整窗口，预留 1,024 个输出位置。另测中文、英文、数学和工具调用。单项报告中位数和每 token 延迟 P95，先计算代码各长度的几何平均，再与其他任务等权计算几何平均。

首 token 等待时间含排队和预填充。持续解码以首个输出至最后一个输出的时间为分母，分子为输出数减一。一次验证释放的同批 token 使用同一时间戳。oMLX v0.8.6rc1 的公开生成速度分子使用完整输出数，128 个 token 时两种算法相差约 0.79%。

## M4 Pro 首轮记录

2026-12-14，macOS 27.2.1，20 核 GPU，48 GiB 统一内存，Rust 1.96.0。以下为研发期间的单次观察。使用 oMLX v0.8.6rc1 的 [Code (Mixed) 语料](https://github.com/jundot/omlx/blob/v0.8.6rc1/omlx/admin/bench_corpora/code_mixed.txt)，固定 `--benchmark-id 3b3ba19b-a662-4d83-9339-6a365328364b`，贪心生成 128 个 token，关闭请求间的前缀复用，采用 BF16 KV。表内速度均为 tok/s。

| 模式 | 输入长度 | Prefill | Decode | 每轮平均提交 | Metal 分配量 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DFlash2 | 1,024 | 601.6 | 22.49 | 2.51 | 16.30 GiB |
| DFlash2 | 4,096 | 540.9 | 54.82 | 6.74 | 16.39 GiB |
| MTP | 1,024 | 383.4 | 27.66 | 1.75 | 16.74 GiB |
| MTP | 4,096 | 463.2 | 39.43 | 2.00 | 16.83 GiB |

两组投机输出分别与对应的普通解码逐 token 一致。两次测试每 50 ms 采样，系统内存压力峰值为正常，交换空间增量为 0。Metal 统计包含 GPU 登记的文件页，单进程的物理内存统计会漏掉其中一部分。早期全量映射的普通解码基线为 29.96 和 28.86 tok/s，该内存策略曾触发系统预警。

同一语料在 1K 处接着生成 Python 注释和版本常量，4K 处续写重复的 C++ 注册代码。投机解码吞吐量随内容和接受率变化。[oMLX 的社区记录](https://omlx.ai/benchmarks/performance/gykjdalf)使用 Unbound MLX 4bit、incoai DFlash2 和自适应验证。其 4K 结果为 112.4 tok/s，主模型精度、草稿和运行参数均会影响比较。

## 命令

- `--suite hardware` 用真实权重测 GPU 连续读取、投影、命令编码、提交与同步。
- `--suite ple` 比较 F_NOCACHE 与 mmap 的空缓存、重复访问和热点缓存。报告逻辑读取量、进程磁盘读数和系统文件页。
- `--suite prefix` 在一个进程内依次执行首次输入、完整前缀命中和跳过前缀缓存的重新计算。
- `--suite trace` 根据[参考记录](../validation/README.md)导出整层计算结果。
- `--suite profile` 采集分阶段 GPU 时间，包含诊断用同步。
- `--suite full` 依次加载可用的普通解码、MTP、DFlash2，指定 `--decode` 可单独测一个解码器。`--lengths` 和 `--output-tokens` 可缩小范围。使用外部文件时须覆盖最长输入。省略文件时使用工作区源码，长输入会循环使用整份源码，结果中标明 `corpus_repeated`。

## M4 Pro 对照与验收目标

基线取自 [oMLX v0.8.6rc1 社区记录](https://omlx.ai/benchmarks/performance/gykjdalf)同一个测试会话。设备为 20 核 GPU、48 GiB 统一内存的 M4 Pro。测试采用 Code (Mixed)、Qwen4-35B-A3B-Unbound-MLX-4bit、incoai DFlash2、自适应验证和 SSD PLE。该会话的权重修订号未知。Neutron Flux 本机使用 [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) v1.4 与 RadixArk 的 BF16 DFlash2。两者的模型来源与输入前缀存在差异。

按每档基线乘以 1.2，Decode 另设 100 tok/s 下限。速度单位均为 tok/s。测试期间采样的 macOS 内存压力须保持正常。

| 输入 token | oMLX Prefill | oMLX Decode | Prefill 目标 | Decode 目标 |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 685.8 | 78.2 | 822.96 | 100.00 |
| 4,096 | 818.6 | 112.4 | 982.32 | 134.88 |
| 8,192 | 873.5 | 64.3 | 1,048.20 | 100.00 |
| 16,384 | 860.0 | 84.3 | 1,032.00 | 101.16 |
| 32,768 | 841.0 | 74.1 | 1,009.20 | 100.00 |
| 65,536 | 831.8 | 72.5 | 998.16 | 100.00 |
| 131,072 | 814.8 | 73.8 | 977.76 | 100.00 |
| 200,000 | 787.6 | 82.7 | 945.12 | 100.00 |

## AutoRound 初始估算

普通解码目标为 38–42 tok/s。按活跃权重 5.157 GB/token、设备标称带宽 273 GB/s 估算，每秒约能读取 52.9 次活跃权重。DFlash2 的代码与自然语言目标分别为 150 和 90 tok/s。短上下文与 256K 物理内存目标分别为 28 和 36 GiB。
