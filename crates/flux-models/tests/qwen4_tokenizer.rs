use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, ensure};
use flux_core::Delta;
use flux_models::tokenizer::{ChatOptions, ReasoningEffort, Tokenizer};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
struct ReferenceCases {
    bpe: Vec<BpeCase>,
    chat: Vec<ChatCase>,
    stream: Vec<StreamCase>,
}

#[derive(Deserialize)]
struct BpeCase {
    text: String,
    special: Vec<u32>,
    ordinary: Vec<u32>,
}

#[derive(Deserialize)]
struct ChatCase {
    name: String,
    messages: Vec<Value>,
    tools: Vec<Value>,
    options: ReferenceOptions,
    expected: Vec<u32>,
}

#[derive(Deserialize)]
struct ReferenceOptions {
    enable_thinking: Option<bool>,
    reasoning_effort: Option<ReasoningEffort>,
    preserve_thinking: Option<bool>,
    add_generation_prompt: Option<bool>,
}

#[derive(Deserialize)]
struct StreamCase {
    name: String,
    thinking: bool,
    ids: Vec<u32>,
    expected: ReferenceResponse,
}

#[derive(Deserialize)]
struct ReferenceResponse {
    reasoning_content: Option<String>,
    content: Option<String>,
    tool_calls: Vec<ReferenceCall>,
}

#[derive(Debug, Deserialize, PartialEq)]
struct ReferenceCall {
    name: String,
    arguments: Value,
}

#[derive(Default)]
struct StreamOutput {
    reasoning: String,
    text: String,
    tool_calls: Vec<StreamingCall>,
}

struct StreamingCall {
    name: String,
    arguments: String,
    argument_chunks: usize,
}

impl StreamOutput {
    fn append(&mut self, delta: Delta) {
        match delta {
            Delta::Reasoning(text) => self.reasoning.push_str(&text),
            Delta::Text(text) => self.text.push_str(&text),
            Delta::ToolCall {
                index,
                id,
                name,
                arguments,
            } => {
                if index == self.tool_calls.len() {
                    assert!(id.is_some_and(|id| id.starts_with("call_")));
                    assert!(arguments.is_empty());
                    self.tool_calls.push(StreamingCall {
                        name: name.expect("first tool delta name"),
                        arguments: String::new(),
                        argument_chunks: 0,
                    });
                } else {
                    assert!(id.is_none() && name.is_none() && !arguments.is_empty());
                    let call = &mut self.tool_calls[index];
                    call.arguments.push_str(&arguments);
                    call.argument_chunks += 1;
                }
            }
        }
    }

    fn parsed_calls(self) -> Result<Vec<ReferenceCall>> {
        self.tool_calls
            .into_iter()
            .map(|call| {
                Ok(ReferenceCall {
                    name: call.name,
                    arguments: serde_json::from_str(&call.arguments)?,
                })
            })
            .collect()
    }
}

#[test]
#[ignore = "requires the original model directory and local Python Qwen4 tokenizer dependencies"]
fn original_qwen4_tokenizer_and_streaming() -> Result<()> {
    let root = PathBuf::from(env::var_os("NEUTRON_FLUX_MODEL").context("set NEUTRON_FLUX_MODEL")?);
    let root = root.canonicalize()?;
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let reference =
        Command::new(env::var_os("NEUTRON_FLUX_PYTHON").unwrap_or_else(|| "python".into()))
            .current_dir(&workspace)
            .args(["-B", "validation/qwen4_tokenizer_reference.py"])
            .arg(&root)
            .output()?;
    ensure!(
        reference.status.success(),
        "original Qwen4 tokenizer failed: {}",
        String::from_utf8_lossy(&reference.stderr)
    );
    let cases: ReferenceCases = serde_json::from_slice(&reference.stdout)?;
    let tokenizer = Tokenizer::open(&root)?;

    for case in &cases.bpe {
        assert_eq!(tokenizer.encode(&case.text), case.special);
        assert_eq!(tokenizer.encode_ordinary(&case.text), case.ordinary);
        assert_eq!(tokenizer.decode(&case.special)?, case.text);
        assert_eq!(tokenizer.decode(&case.ordinary)?, case.text);
    }

    for case in &cases.chat {
        let ids = tokenizer.chat_with_options(
            &case.messages,
            &case.tools,
            ChatOptions {
                enable_thinking: case.options.enable_thinking,
                reasoning_effort: case.options.reasoning_effort,
                preserve_thinking: case.options.preserve_thinking.unwrap_or(true),
                add_generation_prompt: case.options.add_generation_prompt.unwrap_or(true),
            },
        )?;
        let first_difference = ids
            .iter()
            .zip(&case.expected)
            .position(|(ours, python)| ours != python);
        assert_eq!(
            first_difference,
            None,
            "{} at token {:?}: {:?} (Rust), {:?} (Python)",
            case.name,
            first_difference,
            first_difference
                .map(|i| tokenizer.decode(&ids[i.saturating_sub(6)..(i + 7).min(ids.len())])),
            first_difference.map(|i| tokenizer
                .decode(&case.expected[i.saturating_sub(6)..(i + 7).min(case.expected.len())])),
        );
        assert_eq!(ids.len(), case.expected.len(), "{}", case.name);
    }

    for case in &cases.stream {
        let mut decoder = tokenizer.decoder(case.thinking);
        let mut parsed = StreamOutput::default();
        assert!(case.ids.last().is_some_and(|&id| tokenizer.is_stop(id)));
        for &id in &case.ids {
            for event in decoder.push(id)? {
                parsed.append(event);
            }
        }
        assert!(decoder.push(tokenizer.encode("after EOS")[0])?.is_empty());
        assert!(decoder.finish()?.is_empty());
        assert_eq!(
            parsed.reasoning,
            case.expected.reasoning_content.as_deref().unwrap_or(""),
            "{}",
            case.name
        );
        assert_eq!(
            parsed.text,
            case.expected.content.as_deref().unwrap_or(""),
            "{}",
            case.name
        );
        if case.name == "tool_arguments" {
            assert_eq!(parsed.tool_calls[0].argument_chunks, 4);
        }
        assert_eq!(
            parsed.parsed_calls()?,
            case.expected.tool_calls,
            "{}",
            case.name
        );
    }

    assert_named_tool_prefill(&tokenizer)?;
    eprintln!(
        "{} BPE, {} chat, {} decoder parity cases, and named tool prefill passed",
        cases.bpe.len(),
        cases.chat.len(),
        cases.stream.len(),
    );
    Ok(())
}

fn assert_named_tool_prefill(tokenizer: &Tokenizer) -> Result<()> {
    let tools = [json!({
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": ["null", "string"]},
                    "limit": {"type": "integer"},
                },
            },
        },
    })];
    let mut decoder = tokenizer.decoder_with_tools(false, &tools);
    let mut parsed = StreamOutput::default();
    for id in tokenizer.tool_prefill(Some("lookup"))? {
        for event in decoder.push(id)? {
            parsed.append(event);
        }
    }
    assert_eq!(parsed.tool_calls[0].name, "lookup");
    assert!(parsed.tool_calls[0].arguments.is_empty());

    let body = concat!(
        "<parameter=query>\nnull\n</parameter>\n",
        "<parameter=limit>\n2.0\n</parameter>\n",
        "</function>\n",
    );
    for id in tokenizer
        .encode_ordinary(body)
        .into_iter()
        .chain(tokenizer.encode("</tool_call><|im_end|>"))
    {
        for event in decoder.push(id)? {
            parsed.append(event);
        }
    }
    assert_eq!(
        parsed.parsed_calls()?,
        vec![ReferenceCall {
            name: "lookup".to_owned(),
            arguments: json!({"query": "null", "limit": 2}),
        }]
    );
    Ok(())
}
