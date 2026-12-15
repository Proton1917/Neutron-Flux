use std::collections::HashSet;

use pro_api::ProRequestControls;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::error::ApiError;

#[derive(Deserialize)]
pub(crate) struct ChatRequest {
    pub(crate) messages: Vec<Value>,
    pub(crate) stream_options: Option<StreamOptions>,
    pub(crate) max_tokens: Option<usize>,
    pub(crate) max_completion_tokens: Option<usize>,
    n: Option<usize>,
    logprobs: Option<bool>,
    response_format: Option<Value>,
    #[serde(flatten, deserialize_with = "options")]
    pub(crate) options: Options,
}

impl ChatRequest {
    pub(crate) fn validate(&self) -> Result<(), ApiError> {
        if self.n.unwrap_or(1) != 1 {
            return Err(ApiError::invalid("n", "n must be 1."));
        }
        if self.logprobs == Some(true) {
            return Err(ApiError::invalid("logprobs", "Select logprobs=false."));
        }
        check_text_format("response_format", self.response_format.as_ref())
    }
}

#[derive(Deserialize)]
pub(crate) struct StreamOptions {
    #[serde(default)]
    pub(crate) include_usage: bool,
}

#[derive(Deserialize)]
pub(crate) struct ResponsesRequest {
    pub(crate) input: Option<Value>,
    pub(crate) instructions: Option<String>,
    pub(crate) max_output_tokens: Option<usize>,
    pub(crate) previous_response_id: Option<String>,
    pub(crate) store: Option<bool>,
    pub(crate) metadata: Option<Value>,
    background: Option<bool>,
    conversation: Option<Value>,
    text: Option<TextOptions>,
    #[serde(flatten, deserialize_with = "options")]
    pub(crate) options: Options,
}

impl ResponsesRequest {
    pub(crate) fn validate(&self) -> Result<(), ApiError> {
        if self.background == Some(true) {
            return Err(ApiError::invalid("background", "Select background=false."));
        }
        if self.conversation.is_some() {
            return Err(ApiError::invalid(
                "conversation",
                "Use previous_response_id to continue a conversation.",
            ));
        }
        check_text_format(
            "text.format",
            self.text.as_ref().and_then(|text| text.format.as_ref()),
        )
    }
}

#[derive(Deserialize)]
struct TextOptions {
    format: Option<Value>,
}

fn check_text_format(param: &'static str, format: Option<&Value>) -> Result<(), ApiError> {
    if let Some(format) = format
        && format.get("type").and_then(Value::as_str) != Some("text")
    {
        return Err(ApiError::invalid(param, "Select type=text."));
    }
    Ok(())
}

// arbitrary_precision 会把小数交给 Serde 的通用缓冲区。先还原为 JSON 数值，再按请求字段取值。
fn options<'de, D: serde::Deserializer<'de>>(input: D) -> Result<Options, D::Error> {
    let fields = serde_json::Map::deserialize(input)?;
    serde_json::from_value(Value::Object(fields)).map_err(serde::de::Error::custom)
}

#[derive(Deserialize)]
pub(crate) struct Options {
    pub(crate) model: Option<String>,
    #[serde(default)]
    pub(crate) stream: bool,
    pub(crate) temperature: Option<f64>,
    pub(crate) top_p: Option<f64>,
    pub(crate) top_k: Option<usize>,
    pub(crate) frequency_penalty: Option<f64>,
    pub(crate) presence_penalty: Option<f64>,
    pub(crate) seed: Option<i64>,
    pub(crate) stop: Option<Stop>,
    pub(crate) enable_thinking: Option<bool>,
    pub(crate) preserve_thinking: Option<bool>,
    pub(crate) reasoning_effort: Option<String>,
    pub(crate) reasoning: Option<ReasoningOptions>,
    pub(crate) tools: Option<Vec<Value>>,
    pub(crate) tool_choice: Option<Value>,
    pub(crate) parallel_tool_calls: Option<bool>,
    pub(crate) pro: Option<ProControls>,
}

#[derive(Deserialize)]
pub(crate) struct ReasoningOptions {
    pub(crate) effort: Option<String>,
    pub(crate) summary: Option<String>,
}

#[test]
fn sdk_sampling_numbers() -> anyhow::Result<()> {
    let chat: ChatRequest = serde_json::from_str(
        r#"{"messages":[{"role":"user","content":"你好"}],"temperature":1.0,"top_p":0.95,"top_k":20}"#,
    )?;
    let response: ResponsesRequest = serde_json::from_str(
        r#"{"input":"你好","temperature":1.0,"top_p":0.95,"top_k":20,"frequency_penalty":0.2,"presence_penalty":-0.1,"pro":{"routes":[{"temperature":0.8}]}}"#,
    )?;
    for options in [&chat.options, &response.options] {
        assert_eq!(options.temperature, Some(1.));
        assert_eq!(options.top_p, Some(0.95));
        assert_eq!(options.top_k, Some(20));
    }
    assert_eq!(response.options.frequency_penalty, Some(0.2));
    assert_eq!(response.options.presence_penalty, Some(-0.1));
    let Some(ProControls::Options(pro)) = response.options.pro else {
        anyhow::bail!("缺少 Pro 路线")
    };
    assert_eq!(pro.routes.unwrap()[0].temperature, Some(0.8));
    Ok(())
}

#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum ProControls {
    Enabled(bool),
    Options(Box<ProRequestControls>),
}

#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum Stop {
    One(String),
    Many(Vec<String>),
}

impl Stop {
    pub(crate) fn into_vec(self) -> Result<Vec<String>, ApiError> {
        let stop = match self {
            Self::One(stop) => vec![stop],
            Self::Many(stop) => stop,
        };
        if stop.len() > 4 || stop.iter().any(String::is_empty) {
            return Err(ApiError::invalid(
                "stop",
                "Supply up to four nonempty stop strings.",
            ));
        }
        Ok(stop)
    }
}

pub(crate) fn response_messages(
    input: Option<Value>,
    messages: &mut Vec<Value>,
) -> Result<(), ApiError> {
    let Some(input) = input else {
        return Ok(());
    };
    let items = match input {
        Value::String(text) => {
            messages.push(json!({"role": "user", "content": text}));
            return Ok(());
        }
        Value::Array(items) => items,
        _ => {
            return Err(ApiError::invalid(
                "input",
                "Supply a text string or an array of input items.",
            ));
        }
    };
    let mut assistant: Option<Value> = None;
    for item in items {
        let kind = item
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("message");
        match kind {
            "message" if item.get("role").and_then(Value::as_str) == Some("assistant") => {
                let message = normalize_message(item, "input")?;
                let target = assistant.get_or_insert_with(empty_assistant);
                if target["content"].is_null() {
                    target["content"] = message["content"].clone();
                } else {
                    messages.push(std::mem::replace(target, message));
                }
            }
            "message" => {
                messages.extend(assistant.take());
                messages.push(normalize_message(item, "input")?);
            }
            "reasoning" => {
                let target = assistant.get_or_insert_with(empty_assistant);
                if let Some(content) = item.get("content").filter(|content| !content.is_null()) {
                    target["reasoning_content"] =
                        Value::String(content_text(&normalize_content(content, "input", false)?));
                }
            }
            "function_call" => {
                let id = field(&item, "call_id", "input")?;
                let name = field(&item, "name", "input")?;
                let arguments = field(&item, "arguments", "input")?;
                validate_arguments(arguments, "input")?;
                let target = assistant.get_or_insert_with(empty_assistant);
                let calls = target["tool_calls"]
                    .as_array_mut()
                    .expect("empty_assistant includes tool_calls");
                calls.push(json!({
                    "type": "function",
                    "id": id,
                    "function": {"name": name, "arguments": arguments},
                }));
            }
            "function_call_output" => {
                messages.extend(assistant.take());
                let id = field(&item, "call_id", "input")?;
                let output = item.get("output").ok_or_else(|| {
                    ApiError::invalid("input", "Supply function_call_output.output.")
                })?;
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": id,
                    "content": normalize_content(output, "input", false)?,
                }));
            }
            _ => {
                return Err(ApiError::invalid(
                    "input",
                    format!("Unsupported input item type '{kind}'."),
                ));
            }
        }
    }
    messages.extend(assistant);
    Ok(())
}

fn empty_assistant() -> Value {
    json!({"role": "assistant", "content": null, "tool_calls": []})
}

pub(crate) fn normalize_message(message: Value, param: &'static str) -> Result<Value, ApiError> {
    let role = field(&message, "role", param)?;
    if !matches!(role, "system" | "developer" | "user" | "assistant" | "tool") {
        return Err(ApiError::invalid(
            param,
            format!("Unsupported role '{role}'."),
        ));
    }
    let content = message.get("content").unwrap_or(&Value::Null);
    let content = if role == "assistant" && content.is_null() {
        Value::Null
    } else {
        normalize_content(content, param, role == "user")?
    };
    let mut out = json!({"role": role, "content": content});
    if role == "assistant" {
        if let Some(reasoning) = message.get("reasoning_content").filter(|v| !v.is_null()) {
            out["reasoning_content"] =
                Value::String(content_text(&normalize_content(reasoning, param, false)?));
        }
        if let Some(calls) = message.get("tool_calls").filter(|v| !v.is_null()) {
            let calls = calls
                .as_array()
                .ok_or_else(|| ApiError::invalid(param, "tool_calls must be an array."))?;
            let calls: Vec<_> = calls
                .iter()
                .map(|call| normalize_call(call, param))
                .collect::<Result<_, _>>()?;
            out["tool_calls"] = Value::Array(calls);
        }
    }
    if role == "tool" {
        out["tool_call_id"] = Value::String(field(&message, "tool_call_id", param)?.to_owned());
    }
    Ok(out)
}

fn normalize_call(call: &Value, param: &'static str) -> Result<Value, ApiError> {
    if field(call, "type", param)? != "function" {
        return Err(ApiError::invalid(
            param,
            "Supply tool calls of type function.",
        ));
    }
    let id = field(call, "id", param)?;
    let function = call
        .get("function")
        .ok_or_else(|| ApiError::invalid(param, "Supply the function in each tool call."))?;
    let name = field(function, "name", param)?;
    let arguments = field(function, "arguments", param)?;
    validate_arguments(arguments, param)?;
    Ok(json!({
        "type": "function",
        "id": id,
        "function": {"name": name, "arguments": arguments}
    }))
}

fn validate_arguments(arguments: &str, param: &'static str) -> Result<(), ApiError> {
    if !serde_json::from_str::<Value>(arguments).is_ok_and(|value| value.is_object()) {
        return Err(ApiError::invalid(
            param,
            "Function arguments must encode a JSON object.",
        ));
    }
    Ok(())
}

pub(crate) fn validate_messages(messages: &[Value], param: &'static str) -> Result<(), ApiError> {
    if messages.is_empty() {
        return Err(ApiError::invalid(param, "Supply at least one message."));
    }
    let mut pending = HashSet::new();
    for message in messages {
        match message["role"].as_str() {
            Some("tool") => {
                let id = field(message, "tool_call_id", param)?;
                if !pending.remove(id) {
                    return Err(ApiError::invalid(
                        param,
                        format!("Unknown or repeated tool result '{id}'."),
                    ));
                }
            }
            _ if !pending.is_empty() => {
                return Err(ApiError::invalid(
                    param,
                    "Provide every pending function result before the next message.",
                ));
            }
            Some("assistant") => {
                for call in message["tool_calls"].as_array().into_iter().flatten() {
                    let id = field(call, "id", param)?;
                    if !pending.insert(id) {
                        return Err(ApiError::invalid(
                            param,
                            format!("Repeated function call ID '{id}'."),
                        ));
                    }
                }
            }
            _ => {}
        }
    }
    if !pending.is_empty() {
        return Err(ApiError::invalid(
            param,
            "Provide a result for every pending function call.",
        ));
    }
    Ok(())
}

fn normalize_content(
    content: &Value,
    param: &'static str,
    allow_images: bool,
) -> Result<Value, ApiError> {
    match content {
        Value::String(text) => Ok(Value::String(text.to_owned())),
        Value::Array(parts) => parts
            .iter()
            .map(|part| {
                let kind = field(part, "type", param)?;
                let text_key = match kind {
                    "image_url" | "input_image" if allow_images => {
                        let image = &part["image_url"];
                        let url = image
                            .as_str()
                            .or_else(|| image["url"].as_str())
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| {
                                ApiError::invalid(
                                    param,
                                    "Supply image_url as an inline image data URL.",
                                )
                            })?;
                        let detail = image
                            .get("detail")
                            .or_else(|| part.get("detail"))
                            .filter(|x| !x.is_null())
                            .map_or(Some("auto"), Value::as_str);
                        let Some(detail @ ("auto" | "low" | "high")) = detail else {
                            return Err(ApiError::invalid(
                                param,
                                "Image detail must be auto, low, or high.",
                            ));
                        };
                        return Ok(
                            json!({"type":"image_url","image_url":{"url":url,"detail":detail}}),
                        );
                    }
                    "text" | "input_text" | "output_text" | "reasoning_text" => "text",
                    "refusal" => "refusal",
                    _ => {
                        return Err(ApiError::invalid(
                            param,
                            format!("Unsupported content type '{kind}'."),
                        ));
                    }
                };
                let text = part.get(text_key).and_then(Value::as_str).ok_or_else(|| {
                    ApiError::invalid(param, format!("{kind}.{text_key} must be a string."))
                })?;
                Ok(json!({"type": "text", "text": text}))
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Value::Array),
        _ => Err(ApiError::invalid(
            param,
            "Content must be a string or an array of content parts.",
        )),
    }
}

pub(crate) fn content_text(content: &Value) -> String {
    match content {
        Value::String(text) => text.to_owned(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| part["text"].as_str())
            .collect(),
        _ => String::new(),
    }
}

pub(crate) fn field<'a>(
    value: &'a Value,
    key: &str,
    param: &'static str,
) -> Result<&'a str, ApiError> {
    value
        .get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ApiError::invalid(param, format!("{key} must be a nonempty string.")))
}
