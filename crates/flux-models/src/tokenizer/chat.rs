use std::borrow::Cow;
use std::fmt::Write as _;
use std::io::{self, Write};

use anyhow::{Context, Result, bail, ensure};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, ser::Formatter};

use super::{IM_END, IM_START, THINK_CLOSE, THINK_OPEN, TOOL_CLOSE, TOOL_OPEN, Tokenizer};

const TOOLS_INTRO: &str = concat!(
    "# Tools\n\n",
    "You may call one or more functions to assist with the user query.\n\n",
    "You are provided with function signatures within <tools></tools> XML tags:\n",
    "<tools>\n",
);
const TOOL_EXAMPLE: &str = concat!(
    "<function={function-name}>\n",
    "<parameter={parameter-name}>\n",
    "{parameter-value}\n",
    "</parameter>\n",
    "</function>\n",
);

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Off,
    Low,
    High,
    XHigh,
}

impl ReasoningEffort {
    fn instruction(self) -> &'static str {
        match self {
            Self::Off => "Reasoning effort is set to off.",
            Self::Low => "Reasoning effort is set to low.",
            Self::High => "Reasoning effort is set to high.",
            Self::XHigh => "Reasoning effort is set to xhigh.",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ChatOptions {
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub preserve_thinking: bool,
    pub add_generation_prompt: bool,
}

impl Default for ChatOptions {
    fn default() -> Self {
        Self {
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: true,
            add_generation_prompt: true,
        }
    }
}

impl ChatOptions {
    fn effort(self) -> Result<ReasoningEffort> {
        match (self.enable_thinking, self.reasoning_effort) {
            (Some(false), None) => Ok(ReasoningEffort::Off),
            (Some(enabled), Some(effort)) => {
                ensure!(
                    enabled == (effort != ReasoningEffort::Off),
                    "conflicting Qwen4 thinking controls"
                );
                Ok(effort)
            }
            (_, effort) => Ok(effort.unwrap_or(ReasoningEffort::High)),
        }
    }

    pub fn thinking_enabled(self) -> Result<bool> {
        Ok(self.effort()? != ReasoningEffort::Off)
    }
}

impl Tokenizer {
    pub fn chat(&self, messages: &[Value], tools: &[Value], thinking: bool) -> Result<Vec<u32>> {
        self.chat_with_options(
            messages,
            tools,
            ChatOptions {
                enable_thinking: Some(thinking),
                ..ChatOptions::default()
            },
        )
    }

    pub fn chat_with_options(
        &self,
        messages: &[Value],
        tools: &[Value],
        options: ChatOptions,
    ) -> Result<Vec<u32>> {
        let effort = options.effort()?;
        let messages = ordered_messages(messages)?;
        let last_user = messages.iter().rposition(|&(role, _)| role == Role::User);
        let mut prompt = Prompt {
            tokenizer: self,
            ids: Vec::new(),
        };

        // 原模板把 effort 放在首条 system 消息中，工具定义跟在其后。
        prompt.start("system");
        prompt.data(effort.instruction());
        if !tools.is_empty() {
            prompt.control("\n\n");
            prompt.tools(tools)?;
        }
        prompt.control(&format!("{IM_END}\n"));

        for (index, (role, message)) in messages.into_iter().enumerate() {
            prompt.start(role.name());
            let mut content = content_segments(&message["content"])?;
            if role == Role::Assistant {
                trim_outer_text(&mut content);
                let reasoning = if options.preserve_thinking || last_user.is_none_or(|i| index >= i)
                {
                    reasoning_text(
                        message
                            .get("reasoning_content")
                            .unwrap_or(&message["reasoning"]),
                    )?
                } else {
                    String::new()
                };
                prompt.control(THINK_OPEN);
                prompt.data(reasoning.trim_matches(python_whitespace));
                prompt.control(THINK_CLOSE);
            }

            for segment in content {
                if segment.control {
                    prompt.control(&segment.text);
                } else {
                    prompt.data(&segment.text);
                }
            }

            match role {
                Role::Assistant => {
                    for call in tool_calls(message)? {
                        prompt.tool_call(call)?;
                    }
                    prompt.control(IM_END);
                    prompt.control("\n");
                }
                Role::Tool => prompt.control(&format!("\n{IM_END}\n")),
                Role::System | Role::User => prompt.control(&format!("{IM_END}\n")),
            }
        }

        if options.add_generation_prompt {
            prompt.start("assistant");
            prompt.control(THINK_OPEN);
            if effort == ReasoningEffort::Off {
                prompt.control(THINK_CLOSE);
            }
        }

        Ok(prompt.ids)
    }
}

struct Prompt<'a> {
    tokenizer: &'a Tokenizer,
    ids: Vec<u32>,
}

impl Prompt<'_> {
    fn control(&mut self, text: &str) {
        self.ids.extend(self.tokenizer.encode(text));
    }

    fn data(&mut self, text: &str) {
        self.ids.extend(self.tokenizer.encode_ordinary(text));
    }

    fn start(&mut self, role: &str) {
        self.control(&format!("{IM_START}{role}\n"));
    }

    fn tools(&mut self, tools: &[Value]) -> Result<()> {
        self.control(TOOLS_INTRO);
        for tool in tools {
            let object = tool
                .as_object()
                .context("tool definition must be an object")?;
            if tool["type"] == "function" && object.contains_key("function") {
                self.data(&python_json(tool)?);
            } else {
                let function = object.get("function").unwrap_or(tool);
                self.data(&format!(
                    "{{\"type\": \"function\", \"function\": {}}}",
                    python_json(function)?
                ));
            }
            self.control("\n");
        }
        self.control("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        self.control(&format!("{TOOL_OPEN}\n"));
        self.data(TOOL_EXAMPLE);
        self.control(TOOL_CLOSE);
        Ok(())
    }

    fn tool_call(&mut self, call: &Value) -> Result<()> {
        ensure!(call.is_object(), "assistant tool call must be an object");
        let function = call
            .get("function")
            .filter(|v| v.is_object())
            .unwrap_or(call);
        let name = function
            .get("name")
            .map_or(Some(""), Value::as_str)
            .context("assistant tool call name must be a string")?;
        let mut body = format!("<function={name}>\n");
        let arguments = &function["arguments"];
        if let Some(text) = arguments.as_str() {
            let text = text.trim_matches(python_whitespace);
            if !text.is_empty() {
                let parsed: Value =
                    serde_json::from_str(text).context("invalid tool arguments JSON")?;
                append_arguments(&mut body, &parsed)?;
            }
        } else if !arguments.is_null() {
            append_arguments(&mut body, arguments)?;
        }
        body.push_str("</function>\n");
        self.control(&format!("{TOOL_OPEN}\n"));
        self.data(&body);
        self.control(TOOL_CLOSE);
        Ok(())
    }
}

fn append_arguments(body: &mut String, args: &Value) -> Result<()> {
    let append = |body: &mut String, object: &Map<String, Value>| -> Result<()> {
        for (name, value) in object {
            write!(
                body,
                "<parameter={name}>\n{}\n</parameter>\n",
                as_text(value)?
            )?;
        }
        Ok(())
    };
    match args {
        Value::Object(object) => append(body, object),
        Value::Array(objects) => {
            for object in objects {
                append(
                    body,
                    object
                        .as_object()
                        .context("tool argument list must contain objects")?,
                )?;
            }
            Ok(())
        }
        _ => bail!("tool arguments must be an object or a list of objects"),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    fn from_message(message: &Value) -> Result<Self> {
        match message["role"].as_str() {
            Some("system" | "developer") => Ok(Self::System),
            Some("user") => Ok(Self::User),
            Some("assistant") => Ok(Self::Assistant),
            Some("tool") => Ok(Self::Tool),
            _ => bail!("unsupported Qwen4 message role {}", message["role"]),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

fn ordered_messages(messages: &[Value]) -> Result<Vec<(Role, &Value)>> {
    let mut ordered = messages
        .iter()
        .map(|message| Ok((Role::from_message(message)?, message)))
        .collect::<Result<Vec<_>>>()?;
    let mut positions = FxHashMap::default();
    for run in ordered.chunk_by_mut(|left, right| left.0 == Role::Tool && right.0 == Role::Tool) {
        if run[0].0 == Role::Assistant {
            positions.clear();
            for (index, call) in tool_calls(run[0].1)?.iter().enumerate() {
                if let Some(id) = association_id(&call["id"])? {
                    positions.entry(id).or_insert(index);
                }
            }
        }
        if run[0].0 == Role::Tool {
            let matched = run
                .iter()
                .map(|&(_, message)| {
                    let id = association_id(message.get("tool_call_id").unwrap_or(&message["id"]))?;
                    Ok(id.and_then(|key| positions.get(&key).copied()))
                })
                .collect::<Result<Vec<_>>>()?;
            if let Some(indices) = matched.into_iter().collect::<Option<Vec<_>>>() {
                let mut sorted = indices
                    .into_iter()
                    .zip(run.iter().copied())
                    .collect::<Vec<_>>();
                sorted.sort_by_key(|&(position, _)| position);
                for (slot, (_, message)) in run.iter_mut().zip(sorted) {
                    *slot = message;
                }
            }
        }
    }
    Ok(ordered)
}

fn association_id(value: &Value) -> Result<Option<Cow<'_, str>>> {
    match value {
        Value::Null => Ok(None),
        Value::String(id) => Ok(Some(Cow::Borrowed(id))),
        Value::Bool(id) => Ok(Some(Cow::Borrowed(if *id { "True" } else { "False" }))),
        _ => Ok(Some(Cow::Owned(python_json(value)?))),
    }
}

fn tool_calls(message: &Value) -> Result<&[Value]> {
    match &message["tool_calls"] {
        Value::Null => Ok(&[]),
        Value::Array(calls) => Ok(calls),
        _ => bail!("tool_calls must be an array"),
    }
}

struct Segment<'a> {
    text: Cow<'a, str>,
    control: bool,
}

impl<'a> Segment<'a> {
    fn data(text: impl Into<Cow<'a, str>>) -> Self {
        Self {
            text: text.into(),
            control: false,
        }
    }

    fn control(text: &'static str) -> Self {
        Self {
            text: Cow::Borrowed(text),
            control: true,
        }
    }
}

fn content_segments(content: &Value) -> Result<Vec<Segment<'_>>> {
    match content {
        Value::Null => Ok(Vec::new()),
        Value::Array(parts) => parts
            .iter()
            .map(|part| {
                if let Some(text) = part.as_str() {
                    return Ok(Segment::data(text));
                }
                match part["type"].as_str() {
                    Some("text") => Ok(Segment::data(text_part(part)?)),
                    Some("image" | "image_url") => Ok(Segment::control(
                        "<|vision_start|><|image_pad|><|vision_end|>",
                    )),
                    Some("video" | "video_url") => Ok(Segment::control(
                        "<|vision_start|><|video_pad|><|vision_end|>",
                    )),
                    Some("audio" | "audio_url") => Ok(Segment::control(
                        "<|audio_start|><|audio_pad|><|audio_end|>",
                    )),
                    _ => bail!("unsupported Qwen4 content part type {}", part["type"]),
                }
            })
            .collect(),
        _ => Ok(vec![Segment::data(as_text(content)?)]),
    }
}

fn text_part(part: &Value) -> Result<&str> {
    part.get("text")
        .map_or(Some(""), Value::as_str)
        .context("content part text must be a string")
}

fn reasoning_text(reasoning: &Value) -> Result<String> {
    match reasoning {
        Value::Null => Ok(String::new()),
        Value::Array(parts) => {
            let mut combined = String::new();
            for part in parts {
                if part.is_object() && (part["type"].is_null() || part["type"] == "text") {
                    combined.push_str(text_part(part)?);
                } else {
                    combined.push_str(&as_text(part)?);
                }
            }
            Ok(combined)
        }
        _ => Ok(as_text(reasoning)?.into_owned()),
    }
}

fn trim_outer_text(segments: &mut [Segment<'_>]) {
    fn trim<'a, 'b>(
        segments: impl Iterator<Item = &'a mut Segment<'b>>,
        trim_text: fn(&str) -> &str,
    ) where
        'b: 'a,
    {
        for segment in segments {
            if segment.control {
                break;
            }
            let trimmed = trim_text(&segment.text);
            if trimmed.len() < segment.text.len() {
                segment.text = Cow::Owned(trimmed.to_owned());
            }
            if !segment.text.is_empty() {
                break;
            }
        }
    }

    trim(segments.iter_mut(), |text| {
        text.trim_start_matches(python_whitespace)
    });
    trim(segments.iter_mut().rev(), |text| {
        text.trim_end_matches(python_whitespace)
    });
}

fn python_whitespace(ch: char) -> bool {
    ch.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&ch)
}

fn as_text(value: &Value) -> Result<Cow<'_, str>> {
    match value {
        Value::String(text) => Ok(Cow::Borrowed(text)),
        _ => Ok(Cow::Owned(python_json(value)?)),
    }
}

fn python_json(value: &Value) -> Result<String> {
    let mut buffer = Vec::new();
    value.serialize(&mut serde_json::Serializer::with_formatter(
        &mut buffer,
        PythonJsonFormatter,
    ))?;
    Ok(String::from_utf8(buffer)?)
}

struct PythonJsonFormatter;

impl Formatter for PythonJsonFormatter {
    fn begin_array_value<W: Write + ?Sized>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: Write + ?Sized>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.begin_array_value(writer, first)
    }

    fn begin_object_value<W: Write + ?Sized>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b": ")
    }

    fn write_number_str<W: Write + ?Sized>(
        &mut self,
        writer: &mut W,
        value: &str,
    ) -> io::Result<()> {
        if !value.contains(['.', 'e', 'E']) {
            return writer.write_all(if value == "-0" {
                b"0"
            } else {
                value.as_bytes()
            });
        }

        // Python JSON 先把小数解析为 double，再以最短 round-trip 表示输出。
        let number: f64 = value.parse().map_err(io::Error::other)?;
        if number.is_infinite() {
            return writer.write_all(if number.is_sign_negative() {
                b"-Infinity"
            } else {
                b"Infinity"
            });
        }
        let mut buffer = ryu::Buffer::new();
        let text = buffer.format_finite(number);
        if let Some((mantissa, exponent)) = text.split_once('e') {
            let exponent: i32 = exponent.parse().map_err(io::Error::other)?;
            return write!(writer, "{mantissa}e{exponent:+03}");
        }
        // Ryū 对指数 -5 使用小数形式，Python 从指数 -5 开始使用科学计数法。
        let (sign, magnitude) = text
            .strip_prefix('-')
            .map_or(("", text), |magnitude| ("-", magnitude));
        if let Some(digits) = magnitude.strip_prefix("0.0000") {
            let (first, fraction) = digits.split_at(1);
            if fraction.is_empty() {
                return write!(writer, "{sign}{first}e-05");
            }
            return write!(writer, "{sign}{first}.{fraction}e-05");
        }
        writer.write_all(text.as_bytes())
    }
}
