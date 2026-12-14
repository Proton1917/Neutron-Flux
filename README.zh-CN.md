<p align="center">
  <img src="docs/assets/flux.svg" width="100%" alt="Neutron Flux 中子流，使用 Rust 编写的原生大模型推理引擎">
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
  &nbsp; / &nbsp; <a href="#快速开始">快速开始</a>
  &nbsp; / &nbsp; <a href="docs/API.md">API</a>
  &nbsp; / &nbsp; <a href="#引擎设计">引擎设计</a>
  &nbsp; / &nbsp; <a href="#真机测量">真机测量</a>
  &nbsp; / &nbsp; <a href="LICENSE">Apache 2.0</a>
</p>

# Neutron Flux（中子流）

**Neutron Flux 是用 Rust 编写的本地大模型推理引擎，命令行为 `nflux`。** 首个后端面向 Apple Silicon，使用手写 Metal 内核，直接访问统一内存。

首轮测试在一台配备 48 GiB 统一内存的 Mac 上运行 37.85 GB 的模型。每生成一个 token，模型要从 12.80 GB 的嵌入表中取出 **1,280 字节**，输出层的一次投影却要读取接近 **1 GiB** 的权重。两者每步的读取量相差约 79 万倍。引擎据此决定哪些权重常驻内存，哪些数据适合提前从 SSD 读取。

## 快速开始

构建环境为 Apple Silicon Mac、Rust 1.90 及以上版本，以及支持 Metal 3.2 的 Xcode。发布程序内嵌编译好的 Metal 库。运行 `xcrun metal --version` 时如提示缺少组件，可执行 `xcodebuild -downloadComponent MetalToolchain`。

```sh
git clone https://github.com/Proton1917/Neutron-Flux.git
cd Neutron-Flux
cargo build --release --locked
export PATH="$PWD/target/release:$PATH"
```

将 `MODEL` 指向本机的[模型目录](docs/QWEN4.md)。权重分片、索引、配置与分词器放在一起。

```sh
export MODEL="$HOME/weights/Qwen4-35B-A3B/4bit"
nflux inspect --model "$MODEL"
nflux run --model "$MODEL" --prompt '1+1 等于几？只回答数字。' --stats
```

这条提示在本机 SDK 测试中返回 `2`。省略 `--prompt` 进入多轮会话，用 `/clear` 清空当前对话，`/exit` 退出。

### 本地服务

```sh
nflux serve --model "$MODEL" --backend metal --port 8080
```

服务监听本机回环地址。在另一个终端用 OpenAI SDK 读取服务公布的模型 ID，再发起流式请求。

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
model = client.models.list().data[0].id
for event in client.responses.create(
    model=model, input="用两句话解释 KV 缓存。", stream=True
):
    if event.type == "response.output_text.delta":
        print(event.delta, end="", flush=True)
```

### 解码模式

| 参数 | 工作方式 |
| --- | --- |
| `--decode plain` | 默认模式，主模型每步生成一个 token。 |
| `--decode mtp` | 随模型提供的 MTP 预测头每轮提出一个额外候选。 |
| `--decode dflash2` | [草稿模型](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)同时预测七个候选。通过 `--draft` 指定目录，或将草稿放在主模型目录旁的 `Dflash2/` 中。 |
| `--decode auto` | 找到草稿模型后，调度器根据每个已提交 token 的平均耗时选择普通解码或 DFlash2。 |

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

首先支持上面的 AutoRound 权重。用 34 个真实输入 token、BF16 KV [对照独立 CPU 参考计算](validation/README.md)，1,360 组专家选择、340 组稀疏注意力选择以及 34 个位置的最高分 token 全部一致。开发验证程序使用 Python，推理运行时使用 Rust 和 Metal。

[基准测试](docs/BENCHMARKS.md)记录生成速度、前缀缓存和内存压力。[开发进度](docs/ROADMAP.md)列出当前支持范围与长上下文验收目标。

## 许可

Neutron Flux 采用 [Apache License 2.0](LICENSE)。模型权重由各发布者单独提供。
