# 本地服务

服务默认地址为 `http://127.0.0.1:8080`，模型名取自模型配置或目录，可通过 `--served-model-name` 指定。健康检查与模型查询分别使用 `GET /healthz` 和 `GET /v1/models`。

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
