<p align="center">
  <img src="docs/assets/flux.svg" width="100%" alt="Neutron Flux 中子流，使用 Rust 编写的原生大模型推理引擎">
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
  &nbsp; / &nbsp; <a href="#引擎设计">引擎设计</a>
  &nbsp; / &nbsp; <a href="#真机测量">真机测量</a>
  &nbsp; / &nbsp; <a href="LICENSE">Apache 2.0</a>
</p>

# Neutron Flux（中子流）

**Neutron Flux 是用 Rust 编写的本地大模型推理引擎，命令行为 `nflux`。** 首个后端面向 Apple Silicon，使用手写 Metal 内核，直接访问统一内存。

首轮测试在一台配备 48 GiB 统一内存的 Mac 上运行 37.85 GB 的模型。每生成一个 token，模型要从 12.80 GB 的嵌入表中取出 **1,280 字节**，输出层的一次投影却要读取接近 **1 GiB** 的权重。两者每步的读取量相差约 79 万倍。引擎据此决定哪些权重常驻内存，哪些数据适合提前从 SSD 读取。

## 引擎设计

| 组件 | 工作方式 |
| --- | --- |
| **模型加载** | 读取模型配置和 Safetensors 索引。各模型实现分别处理权重布局、分词协议与注意力规则。 |
| **Metal 计算** | 单 token 投影使用 SIMD 归约，提示词分块使用矩阵指令。权重保留原始精度。 |
| **内存管理** | 将稠密权重映射到 Metal 共享缓冲区。GPU 计算前一层时，独立 I/O 线程提前读取稀疏嵌入行。 |
| **文本生成** | 草稿模型提出候选，主模型决定接受哪些 token，并把对应状态写入会话。 |
| **推理服务** | Chat Completions、Responses 和 [Pro-API](https://github.com/Proton1917/Pro-API) 协作推理共用一个调度器。 |

## 真机测量

Apple M4 Pro · 20 核 GPU · 48 GiB 统一内存 · macOS 27.2.1

首个测试模型为 **Qwen4-35B-A3B**，权重采用 [AutoRound W4A16 G128 和 INT4 PLE G32](https://huggingface.co/chwar102145/Qwen4-35B-A3B-W4A16-G128-AutoRound-INT4PLE-G32)。下表列出各组件在这份权重上的实测结果。

| 测量项目 | 实测值 |
| --- | ---: |
| GPU 连续读取输出层的 1,017,114,624 字节权重 | **258.1 GB/s** |
| BF16 QKV 投影，输入 512 × 2,048，输出维数 8,192 | **3.01 TFLOP/s** |
| 单层 MoE，512 个 token，每个 token 选取 256 个专家中的 8 个，另加共享专家 | **6.99 ms** |
| 稀疏嵌入查表，每个 token 读取 16 行，命中应用缓存 | **13.75 µs** |

GPU 数据取自 Metal 时间戳，预热两次后测七次，取中位数。查表耗时从提交请求计至取得数据，共测 896 次，取中位数。整机生成速度还受注意力、递归状态更新、同步和采样影响。

## 开发进度

Apple Silicon 后端正在开发。当前使用同一份权重，将原生内核的专家选择、递归状态、稀疏注意力和最终 logits 与独立的 CPU 参考计算逐项比较。参考程序使用 Python，推理运行时使用 Rust 和 Metal。

## 许可

Neutron Flux 采用 [Apache License 2.0](LICENSE)。模型权重由各发布者单独提供。
