use std::sync::LazyLock;

use anyhow::{Result, ensure};
use flux_core::Delta;
use regex::Regex;
use serde_json::{Map, Value};
use uuid::Uuid;

use super::{TOOL_OPEN, Tokenizer};

static FUNCTION_HEADER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)\A\r?\n<function=(.*?)>\r?\n").unwrap());
static PARAMETER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)(?:\A|\r?\n)<parameter=(.*?)>\r?\n(.*?)\r?\n</parameter>").unwrap()
});
const PARAMETER_CLOSE: &str = "</parameter>";

impl Tokenizer {
    pub fn decoder(&self, thinking: bool) -> Decoder<'_> {
        self.decoder_with_tools(thinking, &[])
    }

    pub fn decoder_with_tools<'a>(&'a self, thinking: bool, tools: &'a [Value]) -> Decoder<'a> {
        Decoder {
            tokenizer: self,
            tools,
            channel: if thinking {
                Channel::Reasoning
            } else {
                Channel::Text
            },
            utf8_tail: Vec::new(),
            next_index: 0,
            stopped: false,
        }
    }

    pub fn is_think_close(&self, token: u32) -> bool {
        token == self.controls.think_close
    }

    pub fn is_tool_open(&self, token: u32) -> bool {
        token == self.controls.tool_open
    }

    pub fn is_tool_close(&self, token: u32) -> bool {
        token == self.controls.tool_close
    }

    pub fn tool_prefill(&self, name: Option<&str>) -> Result<Vec<u32>> {
        let Some(name) = name else {
            return Ok(vec![self.controls.tool_open]);
        };
        ensure!(
            !name.is_empty() && !name.contains(['\r', '\n']),
            "invalid Qwen4 function name"
        );
        let mut tokens = self.encode(&format!("{TOOL_OPEN}\n"));
        tokens.extend(self.encode_ordinary(&format!("<function={name}>\n")));
        Ok(tokens)
    }
}

pub struct Decoder<'a> {
    tokenizer: &'a Tokenizer,
    tools: &'a [Value],
    channel: Channel<'a>,
    utf8_tail: Vec<u8>,
    next_index: usize,
    stopped: bool,
}

enum Channel<'a> {
    Reasoning,
    Text,
    Tool(ToolDecoder<'a>),
    AfterTools,
}

impl Decoder<'_> {
    pub fn push_raw(&mut self, token: u32) -> Result<Vec<Delta>> {
        let bytes = self.tokenizer.bpe.decode_bytes(&[token])?;
        let text = self.decode_utf8(&bytes);
        let mut events = Vec::new();
        self.emit_text(text, &mut events)?;
        Ok(events)
    }

    pub fn push(&mut self, token: u32) -> Result<Vec<Delta>> {
        let mut events = Vec::new();
        if self.stopped {
            return Ok(events);
        }
        if self.tokenizer.is_stop(token) {
            self.flush_utf8(&mut events)?;
            ensure!(
                !matches!(self.channel, Channel::Tool(_)),
                "EOS inside a Qwen4 tool call"
            );
            self.stopped = true;
            return Ok(events);
        }
        if self.tokenizer.is_think_close(token) && matches!(self.channel, Channel::Reasoning) {
            self.flush_utf8(&mut events)?;
            self.channel = Channel::Text;
        } else if self.tokenizer.is_tool_open(token)
            && matches!(self.channel, Channel::Text | Channel::AfterTools)
        {
            self.flush_utf8(&mut events)?;
            let index = self.next_index;
            self.next_index += 1;
            self.channel = Channel::Tool(ToolDecoder::new(index, self.tools));
        } else if self.tokenizer.is_tool_close(token) && matches!(self.channel, Channel::Tool(_)) {
            self.flush_utf8(&mut events)?;
            if let Channel::Tool(tool) = &mut self.channel {
                tool.close(&mut events)?;
            }
            self.channel = Channel::AfterTools;
        } else {
            return self.push_raw(token);
        }
        Ok(events)
    }

    pub fn finish(&mut self) -> Result<Vec<Delta>> {
        let mut events = Vec::new();
        if !self.stopped {
            self.flush_utf8(&mut events)?;
            self.stopped = true;
        }
        Ok(events)
    }

    fn decode_utf8(&mut self, bytes: &[u8]) -> String {
        if self.utf8_tail.is_empty()
            && let Ok(text) = std::str::from_utf8(bytes)
        {
            return text.to_owned();
        }
        self.utf8_tail.extend_from_slice(bytes);
        let mut text = String::new();
        let mut consumed = 0;
        let mut chunks = self.utf8_tail.utf8_chunks().peekable();
        while let Some(chunk) = chunks.next() {
            let valid = chunk.valid();
            text.push_str(valid);
            consumed += valid.len();
            let invalid = chunk.invalid();
            if !invalid.is_empty() {
                let incomplete = chunks.peek().is_none()
                    && std::str::from_utf8(invalid).is_err_and(|error| error.error_len().is_none());
                if !incomplete {
                    text.push('\u{fffd}');
                    consumed += invalid.len();
                }
            }
        }
        self.utf8_tail.drain(..consumed);
        text
    }

    fn flush_utf8(&mut self, events: &mut Vec<Delta>) -> Result<()> {
        let text = String::from_utf8_lossy(&self.utf8_tail).into_owned();
        self.utf8_tail.clear();
        self.emit_text(text, events)
    }

    fn emit_text(&mut self, text: String, events: &mut Vec<Delta>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        match &mut self.channel {
            Channel::Reasoning => events.push(Delta::Reasoning(text)),
            Channel::Text => events.push(Delta::Text(text)),
            Channel::Tool(tool) => tool.push(&text, events)?,
            Channel::AfterTools => return Ok(()),
        }
        Ok(())
    }
}

struct ToolDecoder<'a> {
    index: usize,
    tools: &'a [Value],
    properties: Option<&'a Map<String, Value>>,
    header_complete: bool,
    has_argument: bool,
    pending: String,
}

impl<'a> ToolDecoder<'a> {
    fn new(index: usize, tools: &'a [Value]) -> Self {
        Self {
            index,
            tools,
            properties: None,
            header_complete: false,
            has_argument: false,
            pending: String::new(),
        }
    }

    fn push(&mut self, text: &str, events: &mut Vec<Delta>) -> Result<()> {
        let previous_length = self.pending.len();
        self.pending.push_str(text);
        if !self.header_complete {
            let Some(header) = FUNCTION_HEADER.captures(&self.pending) else {
                return Ok(());
            };
            let name = header[1].to_owned();
            let end = header.get(0).unwrap().end();
            self.pending.drain(..end);
            self.properties = parameter_schemas(self.tools, &name);
            self.header_complete = true;
            events.push(Delta::ToolCall {
                index: self.index,
                id: Some(format!("call_{}", Uuid::new_v4().simple())),
                name: Some(name),
                arguments: String::new(),
            });
            self.parameters(events)?;
        } else {
            // 新数据补全结束标记时再匹配参数，避免每个 token 重扫长参数。
            let start = (previous_length + 1).saturating_sub(PARAMETER_CLOSE.len());
            let closes_parameter = self.pending.as_bytes()[start..]
                .windows(PARAMETER_CLOSE.len())
                .any(|window| window == PARAMETER_CLOSE.as_bytes());
            if closes_parameter {
                self.parameters(events)?;
            }
        }
        Ok(())
    }

    fn parameters(&mut self, events: &mut Vec<Delta>) -> Result<()> {
        let mut end = 0;
        for parameter in PARAMETER.captures_iter(&self.pending) {
            let key = &parameter[1];
            let raw = &parameter[2];
            let value = decode_argument(raw, self.properties.and_then(|schemas| schemas.get(key)));
            let open = if self.has_argument { ',' } else { '{' };
            events.push(Delta::ToolCall {
                index: self.index,
                id: None,
                name: None,
                arguments: format!(
                    "{open}{}:{}",
                    serde_json::to_string(key)?,
                    serde_json::to_string(&value)?
                ),
            });
            self.has_argument = true;
            end = parameter.get(0).unwrap().end();
        }
        if end != 0 {
            // 留下结束标记的末字节，后续参数仍需匹配行首的换行分隔。
            self.pending.drain(..end - 1);
        }
        Ok(())
    }

    fn close(&mut self, events: &mut Vec<Delta>) -> Result<()> {
        ensure!(
            self.header_complete
                && (self.pending.ends_with("</function>\n")
                    || self.pending.ends_with("</function>\r\n")),
            "invalid Qwen4 tool call markup"
        );
        events.push(Delta::ToolCall {
            index: self.index,
            id: None,
            name: None,
            arguments: if self.has_argument { "}" } else { "{}" }.to_owned(),
        });
        Ok(())
    }
}

fn parameter_schemas<'a>(tools: &'a [Value], name: &str) -> Option<&'a Map<String, Value>> {
    tools.iter().find_map(|tool| {
        let function = tool.get("function").unwrap_or(tool);
        if function["name"] == name {
            function["parameters"]["properties"].as_object()
        } else {
            None
        }
    })
}

fn schema_type(schema: &Value) -> Option<String> {
    if let Some(kind) = schema["type"].as_str() {
        return Some(kind.to_ascii_lowercase());
    }
    if let Some(kinds) = schema["type"].as_array() {
        let kind = kinds
            .iter()
            .filter_map(Value::as_str)
            .find(|kind| *kind != "null")
            .unwrap_or("null");
        return Some(kind.to_ascii_lowercase());
    }
    for union in ["anyOf", "oneOf"] {
        if let Some(choices) = schema[union].as_array()
            && let Some(kind) = choices
                .iter()
                .filter_map(schema_type)
                .find(|kind| kind != "null")
        {
            return Some(kind);
        }
    }
    if schema.get("properties").is_some() {
        return Some("object".to_owned());
    }
    if schema.get("items").is_some() {
        return Some("array".to_owned());
    }
    let values = schema["enum"]
        .as_array()?
        .iter()
        .filter(|value| !value.is_null())
        .collect::<Vec<_>>();
    let kind = match values.as_slice() {
        [] => "null",
        values if values.iter().all(|value| value.is_string()) => "string",
        values if values.iter().all(|value| value.is_boolean()) => "boolean",
        values if values.iter().all(|value| json_integer(value)) => "integer",
        values if values.iter().all(|value| value.is_number()) => "number",
        _ => return None,
    };
    Some(kind.to_owned())
}

fn json_integer(value: &Value) -> bool {
    value
        .as_number()
        .is_some_and(|number| !number.to_string().contains(['.', 'e', 'E']))
}

fn decode_argument(raw: &str, schema: Option<&Value>) -> Value {
    let fallback = || Value::String(raw.to_owned());
    let kind = schema.and_then(schema_type);
    if kind.as_deref() == Some("string") {
        return fallback();
    }
    let Ok(value) = serde_json::from_str::<Value>(raw) else {
        return fallback();
    };
    match kind.as_deref() {
        Some("integer") if !json_integer(&value) => value
            .as_f64()
            .filter(|float| float.fract() == 0.0)
            .and_then(|float| serde_json::from_str(&format!("{float:.0}")).ok())
            .unwrap_or_else(fallback),
        Some("number") if !value.is_number() => fallback(),
        Some("boolean") if !value.is_boolean() => fallback(),
        Some("object") if !value.is_object() => fallback(),
        Some("array") if !value.is_array() => fallback(),
        Some("null") if !value.is_null() => fallback(),
        _ => value,
    }
}
