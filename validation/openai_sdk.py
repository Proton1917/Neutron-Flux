import argparse
import base64
import json
import math
import subprocess
from pathlib import Path
from time import monotonic

import httpx
from openai import OpenAI


FUNCTION = {
    "name": "integer_square_root",
    "description": "Compute the integer square root of a nonnegative integer.",
    "parameters": {
        "type": "object",
        "properties": {"number": {"type": "integer"}},
        "required": ["number"],
        "additionalProperties": False,
    },
}
QUESTION = "Use integer_square_root on 9409. Return just the numerical result after the tool responds."


def check_usage(usage, prompt, output):
    assert usage and prompt > 0 and output > 0
    assert usage.total_tokens == prompt + output


def chat(client, model, messages, **options):
    text = []
    reasoning = []
    calls = {}
    finish = None
    usage = None
    start = monotonic()
    with client.chat.completions.create(
        model=model, messages=messages, stream=True, temperature=0,
        max_completion_tokens=160, stream_options={"include_usage": True}, **options,
    ) as stream:
        for chunk in stream:
            if chunk.usage:
                usage = chunk.usage
            for choice in chunk.choices:
                delta = choice.delta
                if delta.content:
                    text.append(delta.content)
                if getattr(delta, "reasoning_content", None):
                    reasoning.append(delta.reasoning_content)
                for item in delta.tool_calls or []:
                    call = calls.setdefault(item.index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    if item.id:
                        call["id"] = item.id
                    call["function"]["name"] += item.function.name or ""
                    call["function"]["arguments"] += item.function.arguments or ""
                if choice.finish_reason:
                    finish = choice.finish_reason
    check_usage(usage, usage.prompt_tokens, usage.completion_tokens)
    reply = {"role": "assistant", "content": "".join(text) or None}
    if calls:
        reply["tool_calls"] = list(calls.values())
    print("Chat", finish, reply, "reasoning characters", sum(map(len, reasoning)),
          usage.model_dump(exclude_none=True), round(monotonic() - start, 3), flush=True)
    assert finish == ("tool_calls" if calls else "stop")
    return reply, usage


def execute(name, arguments):
    assert name == FUNCTION["name"]
    params = json.loads(arguments)
    assert params == {"number": 9409}, params
    return str(math.isqrt(params["number"]))


def chat_multiturn(client, model, on_demand):
    messages = [{"role": "user", "content": "请只回答阿拉伯数字。13 乘 17 等于几？"}]
    reply, first = chat(client, model, messages)
    assert "221" in reply["content"]
    messages.extend([reply, {"role": "user", "content": "再加 9，仍只回答数字。"}])
    second, usage = chat(client, model, messages)
    assert "230" in second["content"]
    assert usage.prompt_tokens_details.cached_tokens == (0 if on_demand else first.prompt_tokens)


def vision(client, model, on_demand):
    # 两张 README 插图使用相同画布，检查缓存能否区分图像占位符完全相同的请求。
    assets = Path(__file__).resolve().parents[1] / "docs" / "assets"

    def picture(name):
        png = subprocess.check_output([
            "rsvg-convert", "--width", "1024", "--height", "320", assets / name,
        ])
        return "data:image/png;base64," + base64.b64encode(png).decode()

    banner, diagram = picture("flux.svg"), picture("shared-prefix.svg")
    question = "Transcribe the largest text in the image. Return only that text."

    def message(url):
        return {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": question},
        ]}

    first, first_usage = chat(client, model, [message(banner)])
    assert "neutron flux" in first["content"].lower()
    second, second_usage = chat(client, model, [message(diagram)])
    assert "258551" in second["content"].replace(",", "")
    assert second_usage.prompt_tokens == first_usage.prompt_tokens
    assert second_usage.prompt_tokens_details.cached_tokens == 0
    followup = client.responses.create(
        model=model, temperature=0, max_output_tokens=64,
        input=[{"role": "user", "content": [
            {"type": "input_image", "image_url": diagram, "detail": "auto"},
            {"type": "input_text", "text": question},
        ]}],
    )
    assert "258551" in followup.output_text.replace(",", "")
    assert followup.usage.input_tokens_details.cached_tokens == (0 if on_demand else second_usage.prompt_tokens)
    result = client.responses.create(
        model=model, temperature=0, max_output_tokens=64, previous_response_id=followup.id,
        input=[{"role": "user", "content": [
            {"type": "input_image", "image_url": banner, "detail": "auto"},
            {"type": "input_text", "text": "Transcribe the largest text in this new image."},
        ]}],
    )
    # overdefense: allow 记录追加图片后的实际回答与前缀缓存命中量
    print("New image", result.output_text, result.usage, flush=True)
    assert "neutron flux" in result.output_text.lower()
    if on_demand:
        assert result.usage.input_tokens_details.cached_tokens == 0
    else:
        assert result.usage.input_tokens_details.cached_tokens >= followup.usage.input_tokens


def chat_tool(client, model, extra):
    messages = [{"role": "user", "content": QUESTION}]
    reply, _ = chat(client, model, messages,
                    tools=[{"type": "function", "function": FUNCTION}],
                    tool_choice={"type": "function", "function": {"name": FUNCTION["name"]}},
                    parallel_tool_calls=False, extra_body=extra)
    call, = reply["tool_calls"]
    assert call["id"]
    value = execute(**call["function"])
    messages.extend([reply, {"role": "tool", "tool_call_id": call["id"], "content": value}])
    answer = client.chat.completions.create(
        model=model, temperature=0, messages=messages, max_tokens=96, extra_body=extra,
    )
    # overdefense: allow 显示回传后 SDK 收到的模型回答
    print("Chat tool result", answer.choices[0].message.content, flush=True)
    assert value in answer.choices[0].message.content


def responses_tool(client, model, extra):
    events = []
    response = None
    arguments = []
    with client.responses.create(
        model=model, input=QUESTION, instructions="Use the supplied function once.",
        tools=[{"type": "function", **FUNCTION}],
        tool_choice={"type": "function", "name": FUNCTION["name"]},
        stream=True, temperature=0, max_output_tokens=160, parallel_tool_calls=False,
        extra_body=extra,
    ) as stream:
        for event in stream:
            events.append(event.type)
            if event.type == "response.function_call_arguments.delta":
                arguments.append(event.delta)
            if event.type == "response.completed":
                response = event.response
            if event.type == "response.failed":
                raise RuntimeError(event.response.error)
    # overdefense: allow 记录服务发出的 SSE 事件序列
    print("Responses", events, flush=True)
    assert response and events[0] == "response.created" and events[-1] == "response.completed"
    check_usage(response.usage, response.usage.input_tokens, response.usage.output_tokens)
    call, = [item for item in response.output if item.type == "function_call"]
    assert call.call_id and "".join(arguments) == call.arguments
    value = execute(call.name, call.arguments)
    result = client.responses.create(
        model=model, previous_response_id=response.id,
        input=[{"type": "function_call_output", "call_id": call.call_id, "output": value}],
        temperature=0, max_output_tokens=96, extra_body=extra,
    )
    # overdefense: allow 显示工具续答和实际用量
    print("Responses tool result", result.output_text, result.usage, flush=True)
    assert result.status == "completed" and value in result.output_text


def cancel(client, model):
    with client.chat.completions.create(
        model=model, stream=True, temperature=0, max_tokens=1024,
        messages=[{"role": "user", "content": "Explain each phase of a Rust compilation in detail."}],
    ) as stream:
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                break
    result = client.responses.create(model=model, input="Only name the capital of Italy.", temperature=0, max_output_tokens=24)
    # overdefense: allow 显示取消请求后下一次调用的结果
    print("After stream.close()", result.output_text, flush=True)
    assert "Rome" in result.output_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--on-demand", action="store_true", help="检查按需加载服务在独立请求之间释放 KV 缓存")
    parser.add_argument("--cases", nargs="+", choices=("chat", "vision", "chat-tool", "responses-tool", "cancel", "pro", "pro-chat-tool", "pro-responses-tool"),
                        default=["chat", "chat-tool", "responses-tool", "cancel", "pro", "pro-chat-tool", "pro-responses-tool"])
    args = parser.parse_args()
    origin = f"http://127.0.0.1:{args.port}"
    with httpx.Client(timeout=300, trust_env=False) as transport:
        client = OpenAI(base_url=origin + "/v1", api_key="local", http_client=transport, max_retries=0)
        model = client.models.list().data[0].id
        health = transport.get(origin + "/healthz").raise_for_status().json()
        # overdefense: allow 输出本机服务实际返回的模型和上下文长度
        print(health, flush=True)
        assert health["status"] == "ok" and health["model"] == model
        pro = {"pro": {"parallelism": 2, "max_steps": 1, "policy": "fixed_peer", "tools_enabled": False}}
        for case in args.cases:
            # overdefense: allow 标明当前 SDK 请求所属的验证场景
            print(case, flush=True)
            if case == "chat":
                chat_multiturn(client, model, args.on_demand)
            elif case == "vision":
                vision(client, model, args.on_demand)
            elif case.endswith("chat-tool"):
                chat_tool(client, model, pro if case.startswith("pro") else {})
            elif case.endswith("responses-tool"):
                responses_tool(client, model, pro if case.startswith("pro") else {})
            elif case == "cancel":
                cancel(client, model)
            else:
                answer, usage = chat(client, model, [{"role": "user", "content": "Compute 19 times 13. Answer with just the number."}], extra_body=pro)
                assert "247" in answer["content"] and usage.completion_tokens > 2


if __name__ == "__main__":
    main()
