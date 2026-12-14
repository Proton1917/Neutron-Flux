# 测量方法与性能记录

在 M4 Pro 48 GiB 上使用 AutoRound W4A16 G128、INT4 PLE G32 原始权重。使用 `nflux bench --model "$MODEL" --suite corpus --input-file "$CORPUS" --lengths 1024,4096 --output-tokens 128` 测量真实语料续写。命令输出基准 ID，传入相同的 `--benchmark-id` 可固定语料前缀。

## 统计方法

短任务预热两次后测七次，长任务测三次。输入覆盖 512、2048、8192、32768、65536、131072 至 262144 总窗口，预留输出空间。分别统计冷启动、热启动与前缀命中。单项报告中位数和每 token 延迟 P95，跨任务使用几何平均。首 token 等待时间含 Prefill，持续解码从首个输出计至最后一个输出。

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

## 工程目标与估算

普通解码目标为 38–42 tok/s。按活跃权重 5.157 GB/token、设备标称带宽 273 GB/s 估算，每秒约能读取 52.9 次活跃权重。DFlash2 的代码与自然语言目标分别为 150 和 90 tok/s。短上下文与 256K 物理内存目标分别为 28 和 36 GiB。
