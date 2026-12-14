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

怎样在笔记本上容纳 256K 上下文？首个测试模型的稀疏嵌入表有 12.80 GB，每个 token 只用到其中的 **1,280 字节**。Neutron Flux 在 GPU 计算第一层时从 SSD 读取所需的行，把更多统一内存留给主干权重和 KV 缓存。

在配备 48 GiB 统一内存的 M4 Pro 上，引擎已用一次请求处理 **262,016 个输入 token，并生成 128 个 token**。[查看实测速度和条件](#真机测量)。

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
export MODEL="$HOME/weights/Qwen4-35B-A3B/Unbound-MLX-4bit"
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
| `--decode mtp` | 使用随模型提供的 MTP 预测头，根据置信度决定预测长度，每轮最多提出七个候选。 |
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

下表是 [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) 的 MLX 4bit v1.4 **单次实测**。每个请求都从同一份 Code (Mixed) 语料截取输入，关闭前缀复用，用自适应 MTP 贪心续写 128 个 token。解码速度按首个 token 后的 127 个间隔计算。截断位置不同，续写内容和草稿接受率也会变化。

| 输入 token | KV | 预填充 tok/s | 解码 tok/s | Metal 分配量 |
| ---: | :--- | ---: | ---: | ---: |
| 1,024 | BF16 | 738.6 | 108.5 | 18.88 GiB |
| 4,096 | BF16 | 724.8 | 164.8 | 18.97 GiB |
| 8,192 | BF16 | 720.6 | 72.3 | 19.05 GiB |
| 200,000 | INT8 | 680.0 | 139.7 | 21.12 GiB |
| 262,016 | INT8 | 673.7 | 156.2 | 21.81 GiB |

最长输入的首个 token 用时 **388.93 秒**。两次长请求的系统内存压力采样均正常，交换空间未增加。INT8 KV 可能改变生成结果。[测试说明](docs/BENCHMARKS.md)列出了复现命令、上下文上限和对照数据。

<details>
<summary>AutoRound 权重的早期组件实测</summary>

首个测试模型采用 [AutoRound W4A16 G128 和 INT4 PLE G32](https://huggingface.co/chwar102145/Qwen4-35B-A3B-W4A16-G128-AutoRound-INT4PLE-G32)。

| 测量项目 | 实测值 |
| --- | ---: |
| GPU 连续读取输出层的 1,017,114,624 字节权重 | **258.1 GB/s** |
| BF16 QKV 投影，输入 512 × 2,048，输出维数 8,192 | **3.01 TFLOP/s** |
| 单层 MoE，512 个 token，每个 token 选取 256 个专家中的 8 个，另加共享专家 | **6.99 ms** |
| 稀疏嵌入查表，每个 token 读取 16 行，命中应用缓存 | **13.75 µs** |

GPU 数据取自 Metal 时间戳，预热两次后测七次，取中位数。查表耗时从提交请求计至取得数据，共测 896 次，取中位数。整机生成速度还受注意力、递归状态更新、同步和采样影响。

</details>

## 开发进度

引擎直接读取两种 Qwen4 权重。上面的 AutoRound 权重保留了大部分 BF16 稠密投影。[Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) 采用 [MLX 4bit 仿射量化](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit/tree/f9b932ee7645d037399fa11764d252feceec9bef)，附带独立的 MTP 预测头。Unbound 调整了原模型的回答行为，使用时请参阅[署名条款](THIRD_PARTY.md)。两套权重使用同一套原生 Metal 后端。

两套权重分别用 34 个真实输入 token、BF16 KV [对照独立 CPU 参考计算](validation/README.md)。各自的 1,360 组专家选择、340 组稀疏注意力选择以及 34 个位置的最高分 token 全部一致。开发验证程序使用 Python，推理运行时使用 Rust 和 Metal。

[基准测试](docs/BENCHMARKS.md)记录生成速度、前缀缓存和内存压力。[开发进度](docs/ROADMAP.md)列出当前支持范围与长上下文验收目标。

## 许可

Neutron Flux 采用 [Apache License 2.0](LICENSE)。模型权重由各发布者单独提供。
