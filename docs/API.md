# 本地服务

服务默认地址为 `http://127.0.0.1:8080`，模型名取自模型配置或目录，可通过 `--served-model-name` 指定。健康检查与模型查询分别使用 `GET /healthz` 和 `GET /v1/models`。

| 查询 | 适用场景 |
| --- | --- |
| `nflux backends` | 启动前查看当前构建的[模型架构、KV 格式和解码器](../README.zh-CN.md#后端支持)，无需初始化 GPU |
| `nflux inspect --model "$MODEL"` | 打开本地检查点和分词器，初始化 GPU 并报告设备信息 |
| `GET /v1/models` | 服务启动后查看已加载模型的 ID、上下文长度、输入类型和推理档位 |

服务启动时选定解码器和 KV 格式。普通请求占满[运行时名额](MEMORY.md#请求与前缀缓存)时，新请求会收到 HTTP 429。下文的工具、思考和图文示例使用具备相应能力的 Qwen4 检查点。

Chat Completions 使用 `POST /v1/chat/completions`，Responses 使用 `POST /v1/responses`。协作推理通过顶层 `pro` 指定路线和步数。客户端工具由调用方执行，内部协作工具由 Pro 引擎处理。

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
model = client.models.list().data[0].id
stream = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "用两种方法计算 19 × 13。"}],
    stream=True,
    stream_options={"include_usage": True},
    temperature=0,
    extra_body={"pro": {"parallelism": 2, "max_steps": 1, "policy": "fixed_peer"}},
)
for chunk in stream:
    for choice in chunk.choices:
        print(choice.delta.content or "", end="", flush=True)
```

普通请求省略 `pro`。策略包括 `best_of_n`、`fixed_peer` 与 `adaptive`。沿用 [Pro-API](https://github.com/Proton1917/Pro-API) 的模型 DSL 和 `X-Pro-*` 头。优先级由高到低依次为请求体、请求头、DSL。各路线、摘要和汇总共享本地模型。Pro 用量包含各阶段累计消耗。

思考控制支持 `enable_thinking`、`reasoning_effort`、`preserve_thinking` 与 Responses 的 `reasoning.effort`。非标准字段用 SDK 的 `extra_body` 传入。默认关闭思考。温度为 0 时执行贪心选择。

Chat 函数定义放在 `tools[].function`，结果作为含 `tool_call_id` 的 tool 消息追加。Responses 的函数字段直接放在 `tools[]` 中，通过 `previous_response_id` 和携带 `call_id` 的 `function_call_output` 续答。参数增量拼接为 JSON 后，由客户端校验和执行。历史记录上限为 128 条、64 MiB，按最近访问顺序淘汰，服务进程退出时释放。关闭流会取消对应请求。

完整的两套 SDK 示例见 [validation/openai_sdk.py](../validation/openai_sdk.py)。启动服务后运行 `python -B validation/openai_sdk.py`，需要安装 OpenAI Python SDK 和 HTTPX。

## 按需加载

默认情况下，`nflux serve` 在启动时加载模型，并在请求之间保留前缀缓存。需要为其他程序腾出内存时，可以运行以下命令。

```sh
nflux serve --model "$MODEL" --on-demand
```

`/healthz` 与 `/v1/models` 使用启动时读取的模型元数据。首次推理会加载分词器和权重，并发任务共享同一份模型。最后一个推理任务结束或取消后，引擎释放模型、图像特征和 KV 缓存。下一次独立请求需要重新加载模型并处理提示。Responses 的历史记录由 HTTP 服务单独保管，进程存活期间仍可用 `previous_response_id` 续聊。

在 macOS 上，用户级 LaunchAgent 可以将本机端口交给 `launchd` 监听。将 `--launchd-socket http` 加入 `nflux serve` 的启动参数，在 plist 的 `Sockets` 下配置同名的 `http` 字典，将 `SockNodeName` 设为 `127.0.0.1`、`SockFamily` 设为 `IPv4`、`SockServiceName` 设为与 `--port` 一致的端口（默认 `8080`）。省略 `RunAtLoad` 和 `KeepAlive`，客户端首次连接时，系统会启动服务并移交监听端口。此选项控制进程启动时机，配合 `--on-demand` 使用即可让目录同步只读取元数据。

## 图片输入

`GET /v1/models` 列出当前检查点的输入类型、上下文长度和推理档位。支持图像的模型在 `capabilities` 与 `architecture.input_modalities` 中列出 `image`。客户端可从 `reasoning.efforts` 读取可选值。当前 Qwen4 适配器提供 `none`、`low`、`high` 和 `xhigh`。

用户消息支持多张图片和文本交错排列。服务在本机解码内嵌的 PNG、JPEG、WebP 和 GIF，动图取首帧。图片通过 data URL 传入，远程链接由调用方先读成图片。请求体默认上限为 16 MiB，包含 Base64 编码开销。

```python
from base64 import b64encode
from pathlib import Path

data = b64encode(Path("screenshot.png").read_bytes()).decode("ascii")
url = f"data:image/png;base64,{data}"
question = "读出表格的列名。"
answer = client.chat.completions.create(
    model=model, temperature=0, reasoning_effort="none",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url, "detail": "auto"}},
        {"type": "text", "text": question},
    ]}],
)
print(answer.choices[0].message.content)

first = client.responses.create(
    model=model, temperature=0,
    input=[{"role": "user", "content": [
        {"type": "input_image", "image_url": url, "detail": "auto"},
        {"type": "input_text", "text": question},
    ]}],
)
second = client.responses.create(
    model=model, previous_response_id=first.id, input="第二行最后一列是什么？",
)
print(second.output_text, second.usage.input_tokens_details.cached_tokens)
```

| `detail` | 图片面积上限 | 适用场景 |
| --- | ---: | --- |
| `low` | 262,144 像素 | 预览、较大的文字 |
| `auto`（默认） | 1,048,576 像素 | 截图、表格 |
| `high` | 检查点的预处理上限 | 密集小字、局部细节 |

各档均遵循检查点的像素范围和分块要求。当前图文模型每 32 × 32 个缩放后的像素占用一个上下文位置。图片越大，第一轮视觉编码和预填充时间越长。前缀相同时，引擎比较图片位置和缩放后的像素，复用匹配的 KV。追加图片时只编码新增的部分。若图片之前的文字变了，最近一张图仍可能命中[独立的图像向量缓存](MEMORY.md)，这部分节省的计算量与 `cached_tokens` 分开计算。

## 长文档与 Pro 预算

相同文档放在共同指令之后，针对不同路线的问题放在文档之后。引擎比较最终的 token 序列。工具定义或系统消息一旦改变，后面的文档需要按新的前缀计算。Chat 响应的 `usage.prompt_tokens_details.cached_tokens` 和 Responses 的 `usage.input_tokens_details.cached_tokens` 分别给出复用量。

Pro-API 默认探索时限为 240 秒，包含第一次读取长文档的时间。超过时限时，协调器会终止探索并进入汇总。若首次预填充本身就要数分钟，可以在具体请求中设置 `pro.max_explore_ms`。下例给探索阶段 900 秒，汇总另计。建议同时检查完整用量与缓存命中，单凭汇总答案无法确认所有路线都完成了推理。

```python
response = client.chat.completions.create(
    model=model,
    messages=[
        {"role": "user", "content": document},
        {"role": "user", "content": question},
    ],
    temperature=0,
    max_completion_tokens=160,
    extra_body={"pro": {
        "policy": "fixed_peer",
        "parallelism": 2,
        "max_steps": 1,
        "max_explore_ms": 900000,
        "tools_enabled": False,
    }},
)
print(response.usage)
```
