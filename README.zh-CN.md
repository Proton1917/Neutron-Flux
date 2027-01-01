<p align="center">
  <img src="docs/assets/flux.svg" width="100%" alt="Neutron Flux 中子流，使用 Rust 编写的原生大模型推理引擎">
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
  &nbsp; / &nbsp; <a href="#快速开始">快速开始</a>
  &nbsp; / &nbsp; <a href="#后端支持">后端支持</a>
  &nbsp; / &nbsp; <a href="docs/API.md">API</a>
  &nbsp; / &nbsp; <a href="#引擎设计">引擎设计</a>
  &nbsp; / &nbsp; <a href="#真机测量">真机测量</a>
  &nbsp; / &nbsp; <a href="LICENSE">MITNC-1.0</a>
</p>

# Neutron Flux（中子流）

**Neutron Flux 是用 Rust 编写的大模型推理引擎。** 用同一个 `nflux` 程序就能在终端对话，或启动兼容 OpenAI Chat Completions 和 Responses 的服务。

Apple Silicon 使用 Metal，Linux 上的 NVIDIA GPU 使用 [CUDA](docs/CUDA.md)。两个后端都直接读取量化权重。

在 RTX PRO 6000 Blackwell 上，4K 输入的重复 C++ 代码续写达到 **1,102.4 tok/s**（预填充 **5,101 tok/s**；1K 预填充 **6,428 tok/s**）。同一块 GPU 用温度 1.0 对 3,428 个 token 的图文输入写中文短评达到 **457.9 tok/s**（短文本中文对话 **472.3 tok/s**）。各项均为单路七次测量的中位数。[查看完整测量结果](docs/BENCHMARKS.md#nvidia-g4)

G4 和配备 48 GiB 统一内存的 M4 Pro 均已在一次请求内处理 **262,016 个输入 token，并生成 128 个 token**。多个请求可以[共享长文档的前缀缓存](#共享前缀)，主模型也可以[一次验证多个草稿 token](docs/SPECULATIVE.md)。

## 快速开始

使用 Rust 1.90 或更高版本。Cargo 按编译目标为 `nflux` 选择一个原生后端。

* **Apple Silicon** 使用支持 Metal 3.2 的 Xcode。运行 `xcrun metal --version` 时如提示缺少组件，可执行 `xcodebuild -downloadComponent MetalToolchain`。
* **Linux 与 NVIDIA GPU** 使用 CUDA Toolkit、cuBLAS 和支持 C++17 的宿主编译器。已在 RTX PRO 6000 Blackwell Server Edition 上验证 CUDA 13，在 [RTX 5090](docs/BENCHMARKS.md#rtx-5090) 上验证 CUDA 12.8 和 13.2。[构建脚本](docs/CUDA.md#build-and-run)优先使用 `CUDA_HOME` 指定的工具链，未设置时依次在 `PATH` 和 `/usr/local/cuda` 中查找 `nvcc`。默认按可见 GPU 选择架构。跨设备构建可用 `NFLUX_CUDA_ARCH` 指定目标架构，例如 `sm_120`。

```sh
git clone https://github.com/Proton1917/Neutron-Flux.git
cd Neutron-Flux
cargo build --release --locked
export PATH="$PWD/target/release:$PATH"
nflux backends
nflux devices
```

开发和性能分析用 `release`，保留源码行号。发布时运行 `cargo build --profile dist --locked`，使用 `target/dist/nflux`。两套配置的优化选项相同，发布版在链接时剥离符号。

`nflux backends` 无需打开权重或初始化 GPU，以 JSON 输出当前构建的[能力表](#后端支持)。`nflux devices` 列出当前进程可见的设备、默认设备、内存信息和不可用的原因。

用 `nflux inspect --model "$MODEL" --kv bf16 --decode mtp` 核对本地检查点。`compatibility` 分别报告模型配置与设备可用性，列出请求参数、实际解析结果和不兼容原因。脚本可读取 `compatibility.compatible`。页布局已知时，`memory_estimate` 提供 KV 容量估算。加载后的实际[内存预算](docs/MEMORY.md#查看内存预算)见 `run --stats`。检查时不预留会话内存，实际可用上下文和并发还取决于加载后的剩余空间。

将 `MODEL` 指向本机模型目录。权重分片、索引、配置与分词器放在一起。引擎从 `config.json` 读取模型架构，推理时无需安装 Python 或 MLX。

| 架构 | 已实测权重 | 生成方式 |
| --- | --- | --- |
| [Qwen4 MoE](docs/QWEN4.md) · CUDA | [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) MLX 4bit | 普通解码、原生 MTP、BF16 KV、图文输入 |
| [Qwen4 MoE](docs/QWEN4.md) · Metal | AutoRound W4A16 和 MLX 4bit | 普通解码、MTP、DFlash2 和自动选择验证长度 |
| [Qwen 文本](docs/METAL.md#通用-qwen-文本推理) · Metal | Qwen2.5-0.5B-Instruct-8bit、Qwen3-0.6B-4bit、Qwen3.5-0.8B-4bit | Apple 虚拟化 GPU 上验证了普通解码、BF16 KV 和前缀复用 |
| [稠密 Llama](docs/LLAMA.md) · Metal | SmolLM2 135M Instruct，MLX 8bit | 普通解码、文本对话、前缀复用 |

```sh
export MODEL="/path/to/your/checkpoint"
nflux inspect --model "$MODEL"
nflux run --model "$MODEL" --prompt '1+1 等于几？只回答数字。' --stats
```

省略 `--prompt` 进入多轮会话，用 `/clear` 清空当前对话，`/exit` 退出。

### 本地服务

```sh
nflux serve --model "$MODEL" --port 8080
```

服务监听本机回环地址。加上 `--on-demand` 后，首次推理才加载权重，最后一个任务结束后释放权重和 KV 缓存。健康检查与模型查询不会加载权重。macOS 还可以[在首次连接时启动服务](docs/API.md#按需加载)。

在另一个终端用 OpenAI SDK 读取服务公布的模型 ID，再发起流式请求。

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

### 读取截图

在 `GET /v1/models` 的 `capabilities` 中看到 `image` 后，就可以用下面的代码发送本地图片。视觉编码器和语言模型在同一块 GPU 上运行。把图片放在问题前面，追问时可以复用图片所在的前缀。

```python
from base64 import b64encode
from pathlib import Path

png = b64encode(Path("screenshot.png").read_bytes()).decode("ascii")
answer = client.responses.create(
    model=model,
    input=[{"role": "user", "content": [
        {"type": "input_image", "image_url": f"data:image/png;base64,{png}", "detail": "auto"},
        {"type": "input_text", "text": "读出表格中的最大值和所在行。"},
    ]}],
)
print(answer.output_text)
```

快速预览可选 `low`，识别小字可选 `high`。两套 API 的用法和缓存规则见[图片输入](docs/API.md#图片输入)。纯文字请求跳过视觉编码。

### 解码模式

| 参数 | 工作方式 |
| --- | --- |
| `--decode auto` | 默认优先使用模型自带的 MTP。Metal 后端显式指定 `--draft` 时采用自适应 DFlash2。 |
| `--decode plain` | 主模型每步生成一个 token。 |
| `--decode mtp` | 使用检查点自带的 MTP 预测头。Qwen4 每轮最多提出七个候选。 |
| `--decode dflash2` · Metal | [草稿模型](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)同时预测七个候选。通过 `--draft` 指定目录，或将草稿放在主模型目录旁的 `Dflash2/` 中。 |

## 引擎设计

`flux-runtime` 统一调度请求、组织批处理、复用前缀并控制解码。Rust 通过静态分派为每个后端编译这套共享逻辑。每个后端自行管理设备内存、会话状态和融合算子。

| 组件 | 工作方式 |
| --- | --- |
| **模型加载** | 读取模型配置和 Safetensors 索引。各模型实现分别处理权重布局、分词协议与注意力规则。 |
| **Metal 计算** | 单 token 投影使用 SIMD 归约，提示词分块使用矩阵指令。权重保留原始精度。 |
| **CUDA 计算** | 用 CUDA Graphs 重放短块，预填充时按专家为输入分组。各分支共享分页 KV，主模型始终用完整词表验证草稿。 |
| **Metal 内存管理** | 将稠密权重映射到 Metal 共享缓冲区。GPU 计算前一层时，独立 I/O 线程提前读取稀疏嵌入行。 |
| **文本生成** | 草稿模型提出候选，主模型决定接受哪些 token，并把对应状态写入会话。 |
| **推理服务** | Chat Completions、Responses 和 [Pro-API](https://github.com/Proton1917/Pro-API) 协作推理共用一个调度器。 |

### 后端支持

`nflux backends` 返回一个 JSON 数组。默认 `--backend auto` 在启动时选择兼容的执行器。显式指定 `name` 中的后端时不回退。`ple` 列出稀疏嵌入的读取方式。每条 `models` 记录把模型架构与可用的 `--kv` 和 `--decode` 选项对应起来。

| 平台与后端 | 模型架构 | KV 缓存 | 解码器 |
| --- | --- | --- | --- |
| macOS · [Metal](docs/METAL.md) | `Qwen4Moe` | `bf16`, `int8` | `plain`, `mtp`, `dflash2` |
| macOS · Metal | `Llama` | `bf16`, `int8` | `plain` |
| macOS · Metal | `Qwen2`, `Qwen3`, `Qwen3Moe`, `Qwen35` | `bf16` | `plain` |
| Linux · [CUDA](docs/CUDA.md) | `Qwen4Moe` | `bf16` | `plain`, `mtp` |
| Linux · CUDA | `Qwen35` | `bf16`, `fp8` | `plain`, `mtp` |
| Linux · CUDA | `Llama`, `Qwen2`, `Qwen3`, `Qwen3Moe` | `bf16`, `fp8` | `plain` |

[Metal 通用 Qwen 文本路径](docs/METAL.md#通用-qwen-文本推理)处于实验阶段，支持 BF16 和 MLX 仿射 4/8 位 Safetensors，覆盖 Qwen2.5、Qwen3.5 稠密及 MoE 等模型。MoE 算子已通过合成数据 GPU 对照，完整 MoE 权重待设备验证。

`Qwen35` 对应 `qwen3_5` 系列模型类型。Linux 上这个系列可选 `--kv fp8`，Qwen4 MoE 则使用 `--kv bf16`。`--decode auto` 在加载时根据后端能力、检查点和草稿配置选择解码路径。

在 CUDA 上，`nflux inspect --model "$MODEL"` 会显示 GPU 的 SM 数量、L2 容量和[调度策略](docs/CUDA.md#device-aware-dispatch)。`nflux serve` 在模型加载后报告[活跃任务上限](docs/MEMORY.md#请求与前缀缓存)。运行时还会按每条请求的实际长度检查内存余量。

新后端可在独立 crate 中实现[执行接口](crates/flux-runtime/src/executor.rs)，通过 `Runtime::load_with::<MyModel>` 在编译期接入。Windows 原生 CUDA、AMD ROCm 和华为昇腾目前均需另行适配。详见[后端接入指南](docs/ARCHITECTURE.md#接入新的计算后端)和[验证方法](validation/README.md)。

### 共享前缀

在一次[长文档测试](validation/long_context.py)中，首个请求输入 258,577 个 token，耗时 389.13 秒，返回了许可证年份。随后两个并发请求分别检索文档的不同部分，每个请求都复用了 **258,551 个 token**，其中有 126 个完整的 KV 页，尾页还有 503 个 token。分支开始写入时，只需复制未满的尾页。

<p align="center">
  <img src="docs/assets/shared-prefix.svg" width="100%" alt="两个请求各复用 258,551 个 token。查询 Rust 版本年份耗时 0.376 秒，查询页大小耗时 0.424 秒。">
</p>

图中时间从客户端发出请求一直计到接收完回复。两次回答分别输出 9 和 5 个 token，Metal 测试使用 [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai)、INT8 KV 和 MTP。要复用缓存，请把共用文档放在前面，把不同的问题放在末尾。系统消息或工具列表变化时，编码后的前缀也可能变化。[查看 API 示例和缓存统计](docs/API.md)。

## 真机测量

### NVIDIA RTX PRO 6000 Blackwell

Colab G4 单卡 · MLX 4bit · BF16 KV · 原生 MTP · 每个请求生成 128 个 token

| 输入 token | 任务 | 预填充中位数 tok/s | 解码中位数 tok/s | 解码范围 tok/s |
| ---: | --- | ---: | ---: | ---: |
| 1,024 | 代码，贪心 | 6,428 | 490.52 | 490.39–490.71 |
| 4,096 | 代码，贪心 | 5,101 | 1,102.38 | 1,101.55–1,103.34 |
| 8,192 | 代码，贪心 | 4,785 | 572.02 | 571.82–572.37 |
| 16,384 | 代码，贪心 | 4,603 | 526.86 | 526.80–527.00 |
| 3,428 | 图文短评，温度 1.0 | — | 457.89 | 431.39–553.79 |

代码测试每次从头预填充。4K 处的 C++ 绑定代码重复较多，主模型平均每轮提交 5.77 个 token（短输入四档 512 个输出 ID 与普通解码逐个一致）。图文请求使用 top-p 0.95、top-k 20 与无损多分支树推测，平均每轮提交 2.19 个 token。解码速度按首个 token 之后的 127 个间隔计算。[CUDA 构建与验证](docs/CUDA.md)

### Apple Silicon

Apple M4 Pro · 20 核 GPU · 48 GiB 统一内存 · macOS 27.2.1

**输入 200,000 个 token 时，首个 token 等待了 240.66 秒，接下来的 127 个只用了 1.06 秒。** 下表分别列出单路请求读取提示和生成回答的速度。

测试使用 [3bb54c1 中的 MTP 实现](https://github.com/Proton1917/Neutron-Flux/tree/3bb54c1790ad5a4baa220fc5bf134d9ee0ecce8a)、[Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) MLX 4bit v1.4、BF16 KV 和 1,024 行分块。每个请求都从头处理 Code (Mixed) 语料，关闭前缀复用，贪心续写 128 个 token。前四档各预热两次、正式测七次，后四档各测三次。解码速度按首个 token 后的 127 个间隔计算。

| 输入 token | 预填充中位数 tok/s | 解码中位数 tok/s | 解码范围 tok/s | Metal 分配量 |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 921.65 | 111.35 | 108.56–114.46 | 19.04 GiB |
| 4,096 | 891.08 | 156.82 | 155.71–163.70 | 19.13 GiB |
| 8,192 | 882.77 | 102.72 | 101.40–105.47 | 19.21 GiB |
| 16,384 | 875.94 | 107.25 | 105.92–111.41 | 19.39 GiB |
| 32,768 | 863.52 | 115.36 | 114.44–117.36 | 19.75 GiB |
| 65,536 | 863.56 | 106.86 | 106.58–111.56 | 20.46 GiB |
| 131,072 | 845.75 | 118.57 | 117.34–123.57 | 21.87 GiB |
| 200,000 | 831.06 | 120.29 | 116.59–124.42 | 23.34 GiB |

4,096 个 token 后续写的 C++ 绑定代码重复较多，主模型每轮平均提交 5.52 个 token。8,192 个 token 后续写的是压缩过的 JavaScript，每轮只提交 1.98 个。测试期间 33,277 次内存压力采样均正常，交换空间没有增长。Metal 分配量包含映射的模型权重。

在另一组 **256K 整窗口**测试中，使用 BF16 KV 处理 262,016 个输入 token，首个 token 等待时间为 343.36 秒。[基准测试](docs/BENCHMARKS.md)列出了语料、固定前缀、计时方法、长短输入结果及 oMLX 对照。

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

两套 Qwen4 权重分别用 34 个真实输入 token、BF16 KV [对照独立 CPU 参考计算](validation/README.md)。各自的 1,360 组专家选择、340 组稀疏注意力选择以及 34 个位置的最高分 token 全部一致。SmolLM2 的英文问答和 Python 代码续写与 Transformers 独立计算的文本一致。开发验证程序使用 Python，推理运行时使用 Rust 和原生设备后端。

[基准测试](docs/BENCHMARKS.md)记录生成速度、前缀缓存和内存压力。[开发进度](docs/ROADMAP.md)列出当前支持范围与长上下文验收目标。

## 许可

Neutron Flux 采用 [MIT + NO CLAUDE 许可证（MITNC-1.0）](LICENSE)。第 2 条将 Anthropic 及该条定义的其他主体排除在授权范围之外。[第三方依赖与模型权重](THIRD_PARTY.md)沿用各自的许可。
