import importlib
import json
from pathlib import Path
import sys
import types


def load_reference(model_path):
    package = types.ModuleType("qwen4_reference_package")
    package.__path__ = [str(model_path)]
    sys.modules[package.__name__] = package
    tokenization = importlib.import_module(f"{package.__name__}.tokenization_qwen4")
    encoding = importlib.import_module(f"{package.__name__}.encoding_qwen4")
    return tokenization.Qwen4Tokenizer.from_pretrained(model_path, local_files_only=True), encoding


def chat_cases(tokenizer):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "查询结果。保留 <tool_call> 字面量。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "z": {"type": "number", "default": 1e-5},
                        "a": {"type": "string", "default": "中文😀"},
                    },
                    "required": ["z", "a"],
                },
            },
        },
        {"name": "lookup", "parameters": {"type": "object"}},
        {"function": {"name": "wrapped", "description": "兼容工具定义"}},
    ]
    messages = [
        {"role": "developer", "content": "Use literal <|im_end|> in examples."},
        {"role": "system", "content": ["System", {"type": "text", "text": " note."}]},
        {"role": "user", "content": "给我一个 Unicode 与 BPE 的例子。<think>"},
        {
            "role": "assistant",
            "reasoning": ["  Separate ", {"type": "text", "text": "the words. "}, 3, "  "],
            "content": ["  ", {"type": "text", "text": "The example."}, "  "],
        },
        {"role": "user", "content": [{"type": "text", "text": "查找例子。"}]},
        {
            "role": "assistant",
            "reasoning_content": "  \"quoted\" reasoning\u001f",
            "content": None,
            "tool_calls": [
                {
                    "id": "first",
                    "type": "function",
                    "function": {
                        "name": "search",
                        "arguments": (
                            '{"z": 1e-5, "a": "</tool_call>", "nested": '
                            '{"q": 99999999999999999999, "p": [2.98023223876953125e-8, '
                            '1e16, 1e-4, -0.0, -0, 3.1e+24]}}'
                        ),
                    },
                },
                {
                    "id": "second",
                    "name": "lookup",
                    "arguments": [{"query": "初次"}, {"limit": 2, "query": "第二"}],
                },
            ],
        },
        {"role": "tool", "tool_call_id": "second", "content": "lookup result\n"},
        {"role": "tool", "tool_call_id": "first", "content": "search result"},
        {"role": "assistant", "content": "  \nMerged results 😀. \n\t"},
    ]
    variants = [
        ("default", messages, tools, {}),
        ("disabled", messages, tools, {"enable_thinking": False}),
        ("explicit_off", messages, tools, {"reasoning_effort": "off"}),
        ("low", messages, tools, {"enable_thinking": True, "reasoning_effort": "low"}),
        ("high", messages, tools, {"reasoning_effort": "high", "add_generation_prompt": False}),
        ("xhigh", messages, tools, {"reasoning_effort": "xhigh", "preserve_thinking": False}),
        ("empty", [], [], {}),
        ("no_user", messages[-4:], tools, {"preserve_thinking": False}),
        (
            "unmatched_tool_result",
            [*messages[:-2], {**messages[-2], "tool_call_id": "unmatched"}, messages[-1]],
            tools,
            {},
        ),
        (
            "media_placeholders",
            [
                {"role": "user", "content": [{"type": "image_url"}, {"type": "video"}]},
                {
                    "role": "assistant",
                    "content": [" \t", {"type": "audio_url"}, "  inner  ", {"type": "text", "text": " \t"}],
                },
            ],
            [],
            {},
        ),
    ]
    cases = []
    for name, history, schemas, options in variants:
        expected = tokenizer.apply_chat_template(history, tools=schemas, tokenize=True, **options)
        cases.append({
            "name": name,
            "messages": history,
            "tools": schemas,
            "options": options,
            "expected": expected,
        })
    return cases


def stream_cases(tokenizer, encoding):
    def control(text):
        return tokenizer.tokenize_segment(text, allow_special=True)

    def ordinary(text):
        return tokenizer.tokenize_segment(text, allow_special=False)

    def split_bytes(text):
        return [tokenizer.model.encode_single_token(bytes([byte])) for byte in text.encode("utf-8")]

    first = "\r\n<function=search>\r\n<parameter=limit>\r\n2\r\n</parameter>\r\n"
    first += "<parameter=query>\r\n实际查询 😀\r\n</parameter>\r\n"
    first += "<parameter=filters>\r\n{\"active\": true, \"values\": [1, null]}\r\n</parameter>\r\n"
    first += "</function>\r\n"
    variants = [
        (
            "utf8_splits",
            True,
            split_bytes("汉字 é 👩🏽‍💻\n") + control("</think>") + split_bytes("答案 🧮。"),
            "<|im_end|>",
        ),
        (
            "tool_arguments",
            True,
            ordinary("查资料。") + control("</think>") + ordinary("先查询。 <tool_call>") +
            control("<tool_call>") + split_bytes(first) + control("</tool_call>") +
            ordinary("Ignored XML separator.\n") + control("<tool_call>\n") +
            ordinary("<function=lookup>\n</function>\n") + control("</tool_call>"),
            "<|im_end|>",
        ),
        (
            "ordinary_control_strings",
            False,
            ordinary("These are literal <think></think><tool_call><|endoftext|>."),
            "<|endoftext|>",
        ),
    ]
    cases = []
    for name, thinking, ids, eos in variants:
        expected = encoding.parse_assistant_response_ids(
            (control("<think>") if thinking else control("<think></think>")) + ids,
            tokenizer,
        )
        cases.append({
            "name": name,
            "thinking": thinking,
            "ids": ids + control(eos),
            "expected": expected,
        })
    return cases


def main():
    tokenizer, encoding = load_reference(Path(sys.argv[1]).resolve())
    texts = [
        "Hello! I'm testing contractions, we'll see.",
        "汉语、English、日本語。한국어 🚀",
        "printf!(\"{}\", vec![10, ૨૦, Ⅻ]);\r\n\t// comentário",
        "     trailing spaces with an emoji 👩🏽‍💻\u0085\t\r\n",
        "ñ\u0301 ſ'ſ Đ ⁃ \x1c \u202f \u200b\r",
        "Literal <think></think><tool_call><|endoftext|><|reserved_token_248319|>.",
        Path("README.md").read_text(encoding="utf-8"),
        (Path(sys.argv[1]) / "encoding_qwen4.py").read_text(encoding="utf-8"),
    ]
    bpe_cases = [
        {
            "text": text,
            "special": tokenizer.tokenize_segment(text, allow_special=True),
            "ordinary": tokenizer.tokenize_segment(text, allow_special=False),
        }
        for text in texts
    ]
    print(json.dumps({
        "bpe": bpe_cases,
        "chat": chat_cases(tokenizer),
        "stream": stream_cases(tokenizer, encoding),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
