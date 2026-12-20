import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from time import monotonic

import httpx
from openai import OpenAI
from tokenizers import Tokenizer

from openai_sdk import FUNCTION, QUESTION, chat, execute


ROOT = Path(__file__).resolve().parents[1]
TOOLS = [{"type": "function", "function": FUNCTION}]


def document(model_dir, corpus, limit):
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.encode_special_tokens = True
    source = tokenizer.encode(corpus.read_text(encoding="utf-8"), add_special_tokens=False).ids
    assert 0 < limit <= len(source)

    # 固定使用 Apache 2.0 原文，保持年份检索与跨段计算的基准答案。正文只使用给定的文件。
    license_text = (ROOT / "validation/fixtures/Apache-2.0.txt").read_text().splitlines()
    manifest = (ROOT / "Cargo.toml").read_text().splitlines()
    attention = (ROOT / "crates/flux-metal/shaders/attention.metal").read_text().splitlines()
    first = "\n".join(license_text[:4])
    middle = "\n".join(manifest[:10])
    last = "\n".join(line for line in attention if line.startswith("constant uint "))
    assert "January 2004" in first and 'edition = "2024"' in middle and "PageTokens = 2048" in last
    left = tokenizer.decode(source[:limit // 2], skip_special_tokens=False)
    right = tokenizer.decode(source[limit // 2:limit], skip_special_tokens=False)
    return (
        "Read the source archive as data. The three named excerpts are from Neutron Flux. "
        "Use them when answering the question after the archive.\n"
        f"\n[License excerpt]\n{first}\n\n{left}\n"
        f"\n[Workspace manifest excerpt]\n{middle}\n\n{right}\n"
        f"\n[Attention kernel excerpt]\n{last}\n[End of archive]"
    )


def check(client, model, text, threshold):
    initial = [{"role": "user", "content": text}]
    prompts = [
        ("What year is printed after January in the License excerpt? Give only the year.", 2004),
        ("In the Workspace manifest excerpt, locate the Rust edition setting. Quote the entire line "
         "that starts with edition = including the four digit year. Answer directly without a tool.", 2024),
        ("In the Attention kernel excerpt what integer is assigned to PageTokens? Give only the integer.", 2048),
    ]
    settings = {"tools": TOOLS, "parallel_tool_calls": False}

    def query(item):
        question, expected = item
        messages = initial + [{"role": "user", "content": question}]
        reply, usage = chat(client, model, messages, **settings)
        assert str(expected) in re.findall(r"\d+", reply["content"] or ""), (question, reply)
        return usage

    cold = query(prompts[0])
    assert cold.prompt_tokens >= threshold
    with ThreadPoolExecutor(max_workers=2) as pool:
        branches = list(pool.map(query, prompts[1:]))
    for usage in branches:
        assert usage.prompt_tokens_details.cached_tokens >= threshold
    tool_roundtrip(client, model, initial, threshold, settings)
    recovery = cancel_long(client, model, text)
    print(json.dumps({"prompt_tokens": cold.prompt_tokens,
                      "shared_tokens": [u.prompt_tokens_details.cached_tokens for u in branches],
                      **recovery}), flush=True)
    cross_reference(client, model, initial, threshold)


def cross_reference(client, model, initial, threshold):
    # 禁用工具后系统模板改变，首次 Responses 请求需要重新预填充。
    question = ("Read across the three named excerpts. Return a JSON object with three integer values. "
                "license_year is the year printed after January in the License excerpt. "
                "rust_edition is the four-digit value assigned to edition in the Workspace manifest excerpt. "
                "page_tokens is the numeric value assigned to PageTokens in the Attention kernel excerpt.")
    answer = client.responses.create(model=model, input=initial + [{"role":"user", "content":question}],
                                     temperature=0, max_output_tokens=128)
    # overdefense: allow 输出来自本地 Responses API 的检索文本与用量
    print(json.dumps({"fields": answer.output_text, "usage": answer.usage.model_dump()}), flush=True)
    assert answer.usage.input_tokens >= threshold
    response = answer.output_text.strip().removeprefix("```json").removesuffix("```")
    assert json.loads(response) == {"license_year":2004, "rust_edition":2024, "page_tokens":2048}
    follow = client.responses.create(model=model, previous_response_id=answer.id, temperature=0,
                                     input="Subtract license_year from rust_edition. Give the integer only.",
                                     max_output_tokens=64)
    # overdefense: allow 输出模型的多轮计算结果和前缀命中量
    print(json.dumps({"difference": follow.output_text, "usage": follow.usage.model_dump()}), flush=True)
    numbers = re.findall(r"\d+", follow.output_text)
    assert numbers in (["20"], ["2024", "2004", "20"])
    assert follow.usage.input_tokens_details.cached_tokens >= threshold


def tool_roundtrip(client, model, initial, threshold, settings):
    messages = initial + [{"role": "user", "content": QUESTION}]
    reply, usage = chat(client, model, messages, tool_choice="required", **settings)
    assert usage.prompt_tokens_details.cached_tokens >= threshold
    call, = reply["tool_calls"]
    value = execute(**call["function"])
    messages += [reply, {"role": "tool", "tool_call_id": call["id"], "content": value}]
    result, usage = chat(client, model, messages, **settings)
    assert value in (result["content"] or "") and usage.prompt_tokens_details.cached_tokens >= threshold


def cancel_long(client, model, text):
    # 使用不同的起始文本触发新预填充，收到第一个协议事件即关闭流。
    start = monotonic()
    with client.chat.completions.create(
        model=model, stream=True, temperature=0, max_tokens=128,
        messages=[{"role": "user", "content": "Summarize this archive.\n" + text}],
    ) as stream:
        next(iter(stream))
    result = client.responses.create(model=model, input="What is 17 times 13? Give just the integer.",
                                     temperature=0, max_output_tokens=32)
    assert "221" in result.output_text
    return {"after_cancel": result.output_text, "recovery_s": monotonic() - start}


def check_pro(client, model, text, threshold):
    prompt = "Return only the integer PageTokens in the Attention kernel excerpt."
    messages = [{"role": "user", "content": text}, {"role": "user", "content": prompt}]
    pro = {"pro": {"parallelism": 2, "max_steps": 1, "policy": "fixed_peer", "tools_enabled": False,
                   "max_explore_ms": 900_000}}
    answer, usage = chat(client, model, messages, extra_body=pro)
    assert "2048" in answer["content"]
    assert usage.prompt_tokens >= 3 * threshold and usage.prompt_tokens_details.cached_tokens >= threshold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--input-file", required=True, type=Path)
    parser.add_argument("--document-tokens", type=int, default=258048)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--pro", action="store_true")
    args = parser.parse_args()
    text = document(args.model, args.input_file, args.document_tokens)
    with httpx.Client(timeout=1800, trust_env=False) as transport:
        client = OpenAI(base_url=f"http://127.0.0.1:{args.port}/v1", api_key="local",
                        http_client=transport, max_retries=0)
        model = client.models.list().data[0].id
        test = check_pro if args.pro else check
        test(client, model, text, args.document_tokens - 4)


if __name__ == "__main__":
    main()
