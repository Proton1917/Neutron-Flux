use std::{fs, path::Path, sync::OnceLock};

use anyhow::{Context, Result, ensure};
use flux_core::Delta;
use minijinja::{Environment, context};
use serde_json::{Value, json};
use tokenizers::Tokenizer as HuggingFace;

use crate::{Architecture, ModelInfo, tokenizer as native};
pub use native::ChatOptions;

pub enum Tokenizer {
    Qwen4(Box<native::Tokenizer>),
    Template(Box<Template>),
}

pub struct Template {
    encoder: HuggingFace,
    ordinary: OnceLock<HuggingFace>,
    chat: Environment<'static>,
    config: Value,
    stops: Vec<u32>,
    vocabulary: usize,
}

/// 移除 HuggingFace transformers 5.x 训练掩码标签 `{% generation %}` / `{% endgeneration %}`，兼容 minijinja 推理渲染。
fn strip_generation_tags(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(start) = rest.find("{%") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let Some(end) = after.find("%}") else {
            out.push_str(&rest[start..]);
            return out;
        };
        let body = after[..end].trim().trim_matches('-').trim();
        if body != "generation" && body != "endgeneration" {
            out.push_str(&rest[start..start + 2 + end + 2]);
        }
        rest = &after[end + 2..];
    }
    out.push_str(rest);
    out
}

fn chat_environment(template: String) -> Result<Environment<'static>> {
    let mut chat = Environment::new();
    chat.set_trim_blocks(true);
    chat.set_lstrip_blocks(true);
    // Qwen templates call str.startswith, str.endswith and str.strip in Jinja.
    chat.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    chat.add_template_owned("chat", template)?;
    Ok(chat)
}

#[test]
fn qwen_chat_template_string_methods() -> Result<()> {
    let env = chat_environment(
        r#"{% for msg in messages %}{% if not (msg.content.startswith('<tool_response>') and msg.content.endswith('</tool_response>')) %}{{ msg.content.split('</think>')[-1].strip() }}{% endif %}{% endfor %}"#.into(),
    )?;
    let messages = json!([
        {"content":"<tool_response>ignored</tool_response>"},
        {"content":"<think>reasoning</think>  你好  "}
    ]);
    assert_eq!(
        env.get_template("chat")?
            .render(context!(messages => messages))?,
        "你好"
    );
    Ok(())
}

fn template_stops(
    generation: &Value,
    model_eos: &Value,
    tokenizer_eos: Option<u32>,
) -> Result<Vec<u32>> {
    // Some MLX exports omit generation_config.json and use separate IDs
    // for the end of a document and the end of a chat turn.
    let explicit = generation.get("eos_token_id").filter(|v| !v.is_null());
    let eos = explicit.unwrap_or(model_eos);
    let mut stops: Vec<u32> = if eos.is_array() {
        serde_json::from_value(eos.clone())?
    } else {
        vec![serde_json::from_value(eos.clone())?]
    };
    if explicit.is_none()
        && let Some(id) = tokenizer_eos
        && !stops.contains(&id)
    {
        stops.push(id);
    }
    Ok(stops)
}

#[test]
fn template_stops_include_chat_eos_when_generation_config_is_missing() -> Result<()> {
    let model = json!(248044);
    let chat = Some(248046);
    assert_eq!(
        template_stops(&Value::Null, &model, chat)?,
        [248044, 248046]
    );
    assert_eq!(
        template_stops(&json!({}), &json!([248044, 248046]), chat)?,
        [248044, 248046]
    );
    assert_eq!(
        template_stops(&json!({"eos_token_id": 248044}), &model, chat)?,
        [248044]
    );
    Ok(())
}

impl Template {
    fn open(root: &Path, info: &ModelInfo) -> Result<Self> {
        if let Some(gguf_path) = crate::gguf::resolve_gguf_path(root) {
            return Self::open_gguf(&gguf_path, info);
        }
        let config: Value = serde_json::from_slice(&fs::read(root.join("tokenizer_config.json"))?)?;
        let template = match config["chat_template"].as_str() {
            Some(t) => t.to_owned(),
            None => fs::read_to_string(root.join("chat_template.jinja"))
                .context("需要 tokenizer_config.json 中的 chat_template 或 chat_template.jinja")?,
        };
        let template = strip_generation_tags(&template);
        let chat = chat_environment(template)?;
        let mut encoder = HuggingFace::from_file(root.join("tokenizer.json"))
            .map_err(anyhow::Error::from_boxed)?;
        encoder.with_padding(None);
        encoder
            .with_truncation(None)
            .map_err(anyhow::Error::from_boxed)?;
        let vocab = info.text.vocab_size;
        ensure!(
            encoder.get_vocab_size(true) <= vocab,
            "分词器词表超出模型嵌入范围"
        );
        let generation_path = root.join("generation_config.json");
        let generation: Value = if generation_path.is_file() {
            serde_json::from_slice(&fs::read(generation_path)?)?
        } else {
            Value::Null
        };
        let tokenizer_eos = config["eos_token"]
            .as_str()
            .or_else(|| config["eos_token"]["content"].as_str())
            .and_then(|token| encoder.token_to_id(token));
        let stops = template_stops(&generation, &info.text.eos_token_id, tokenizer_eos)?;
        ensure!(
            !stops.is_empty() && stops.iter().all(|&id| (id as usize) < vocab),
            "无效的 EOS 配置"
        );
        Ok(Self {
            encoder,
            ordinary: OnceLock::new(),
            chat,
            config,
            stops,
            vocabulary: vocab,
        })
    }

    fn open_gguf(gguf_path: &Path, info: &ModelInfo) -> Result<Self> {
        let gguf = crate::gguf::GgufFile::open(gguf_path)?;
        let parent = gguf_path.parent().unwrap_or_else(|| Path::new("."));
        let encoder = if parent.join("tokenizer.json").is_file() {
            let mut enc = HuggingFace::from_file(parent.join("tokenizer.json"))
                .map_err(anyhow::Error::from_boxed)?;
            enc.with_padding(None);
            enc.with_truncation(None)
                .map_err(anyhow::Error::from_boxed)?;
            enc
        } else {
            let tokens = gguf
                .vocab_tokens()
                .context("GGUF 缺少 tokenizer.ggml.tokens 且同目录无 tokenizer.json")?;
            let vocab: tokenizers::models::bpe::Vocab = tokens
                .into_iter()
                .enumerate()
                .map(|(i, tok)| (tok, i as u32))
                .collect();
            let merges = gguf.bpe_merges();
            let bpe = tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, merges)
                .build()
                .map_err(anyhow::Error::from_boxed)?;
            let mut enc = HuggingFace::new(bpe);
            let byte_level =
                tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, true, false);
            enc.with_pre_tokenizer(Some(byte_level));
            enc.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
            enc
        };
        let default_template = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
        let template = strip_generation_tags(gguf.chat_template().unwrap_or(default_template));
        let chat = chat_environment(template)?;
        let eos = gguf.eos_token_id();
        Ok(Self {
            encoder,
            ordinary: OnceLock::new(),
            chat,
            config: Value::Null,
            stops: vec![eos],
            vocabulary: info.text.vocab_size,
        })
    }

    fn encode(&self, text: &str, ordinary: bool) -> Result<Vec<u32>> {
        let tokenizer = if ordinary {
            self.ordinary.get_or_init(|| {
                let mut encoder = self.encoder.clone();
                encoder.set_encode_special_tokens(true);
                encoder
            })
        } else {
            &self.encoder
        };
        let encoded = tokenizer
            .encode_fast(text, false)
            .map_err(anyhow::Error::from_boxed)?;
        Ok(encoded.get_ids().to_vec())
    }

    fn render(
        &self,
        messages: &[Value],
        tools: &[Value],
        options: ChatOptions,
    ) -> Result<Vec<u32>> {
        ensure!(tools.is_empty(), "此文本架构尚未接入函数工具协议");
        ensure!(
            options.enable_thinking != Some(true)
                && options
                    .reasoning_effort
                    .is_none_or(|level| level == native::ReasoningEffort::Off),
            "此文本架构没有独立的思考通道"
        );
        let mut chat = Vec::with_capacity(messages.len());
        for message in messages {
            let role = message["role"].as_str().context("消息缺少角色")?;
            ensure!(
                matches!(role, "user" | "system" | "assistant")
                    && message.get("tool_calls").is_none_or(|v| v.is_null()),
                "此对话模板只支持文本聊天"
            );
            let content = match &message["content"] {
                Value::String(text) => text.clone(),
                Value::Array(parts) => {
                    let mut text = String::new();
                    for part in parts {
                        text.push_str(
                            part.as_str()
                                .or_else(|| part["text"].as_str())
                                .context("此模型只支持文本内容")?,
                        );
                    }
                    text
                }
                _ => anyhow::bail!("消息缺少文本内容"),
            };
            chat.push(json!({"role":role,"content":content}));
        }
        let special = |name: &str| {
            self.config[name]
                .as_str()
                .or_else(|| self.config[name]["content"].as_str())
                .unwrap_or("")
        };
        let prompt = self.chat.get_template("chat")?.render(context! {
            messages=>chat, add_generation_prompt=>options.add_generation_prompt,
            enable_thinking=>options.enable_thinking.unwrap_or(false),
            bos_token=>special("bos_token"), eos_token=>special("eos_token")
        })?;
        self.encode(&prompt, false)
    }
}

impl Tokenizer {
    pub fn reasoning_efforts(&self) -> &'static [&'static str] {
        match self {
            Self::Qwen4(_) => Architecture::Qwen4Moe.reasoning_efforts(),
            Self::Template(_) => &[],
        }
    }

    pub fn open(root: &Path) -> Result<Self> {
        let info = ModelInfo::open(root)?;
        Ok(match info.architecture {
            Architecture::Qwen4Moe => Self::Qwen4(Box::new(native::Tokenizer::open(root)?)),
            Architecture::Llama
            | Architecture::Qwen2
            | Architecture::Qwen3
            | Architecture::Qwen3Moe
            | Architecture::Qwen35 => Self::Template(Box::new(Template::open(root, &info)?)),
        })
    }
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        match self {
            Self::Qwen4(t) => Ok(t.encode(text)),
            Self::Template(t) => t.encode(text, false),
        }
    }
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>> {
        match self {
            Self::Qwen4(t) => Ok(t.encode_ordinary(text)),
            Self::Template(t) => t.encode(text, true),
        }
    }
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
        match self {
            Self::Qwen4(t) => t.chat_with_options(messages, tools, options),
            Self::Template(t) => t.render(messages, tools, options),
        }
    }
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Qwen4(t) => t.vocab_size(),
            Self::Template(t) => t.vocabulary,
        }
    }
    pub fn stop_ids(&self) -> &[u32] {
        match self {
            Self::Qwen4(t) => t.stop_ids(),
            Self::Template(t) => &t.stops,
        }
    }
    pub fn is_stop(&self, id: u32) -> bool {
        self.stop_ids().contains(&id)
    }
    pub fn message_start_id(&self) -> Option<u32> {
        match self {
            Self::Qwen4(t) => t.message_start_id(),
            Self::Template(_) => None,
        }
    }
    pub fn tool_open_id(&self) -> Option<u32> {
        match self {
            Self::Qwen4(t) => t.tool_open_id(),
            Self::Template(_) => None,
        }
    }
    pub fn tool_close_id(&self) -> Option<u32> {
        match self {
            Self::Qwen4(t) => t.tool_close_id(),
            Self::Template(_) => None,
        }
    }
    pub fn is_think_close(&self, id: u32) -> bool {
        matches!(self,Self::Qwen4(t) if t.is_think_close(id))
    }
    pub fn tool_prefill(&self, name: Option<&str>) -> Result<Vec<u32>> {
        match self {
            Self::Qwen4(t) => t.tool_prefill(name),
            Self::Template(_) => anyhow::bail!("此模型没有函数工具协议"),
        }
    }
    pub fn decoder_with_tools<'a>(&'a self, thinking: bool, tools: &'a [Value]) -> Decoder<'a> {
        match self {
            Self::Qwen4(t) => Decoder::Qwen4(t.decoder_with_tools(thinking, tools)),
            Self::Template(t) => Decoder::Template {
                model: t,
                ids: Vec::new(),
                prefix: String::new(),
                offset: 0,
            },
        }
    }
}

pub enum Decoder<'a> {
    Qwen4(native::Decoder<'a>),
    Template {
        model: &'a Template,
        ids: Vec<u32>,
        prefix: String,
        offset: usize,
    },
}

impl Decoder<'_> {
    pub fn push_raw(&mut self, token: u32) -> Result<Vec<Delta>> {
        match self {
            Self::Qwen4(decoder) => decoder.push_raw(token),
            Self::Template {
                model,
                ids,
                prefix,
                offset,
            } => {
                let text = tokenizers::tokenizer::step_decode_stream(
                    &model.encoder,
                    vec![token],
                    false,
                    ids,
                    prefix,
                    offset,
                )
                .map_err(anyhow::Error::from_boxed)?;
                Ok(text.into_iter().map(Delta::Text).collect())
            }
        }
    }
    pub fn push(&mut self, token: u32) -> Result<Vec<Delta>> {
        match self {
            Self::Qwen4(decoder) => decoder.push(token),
            Self::Template { model, .. } if model.stops.contains(&token) => Ok(Vec::new()),
            Self::Template { .. } => self.push_raw(token),
        }
    }
    pub fn finish(&mut self) -> Result<Vec<Delta>> {
        match self {
            Self::Qwen4(decoder) => decoder.finish(),
            Self::Template {
                model, ids, prefix, ..
            } => {
                let text = model
                    .encoder
                    .decode(ids, false)
                    .map_err(anyhow::Error::from_boxed)?;
                let tail = text
                    .strip_prefix(prefix.as_str())
                    .context("增量分词结果与文本前缀不一致")?;
                Ok((!tail.is_empty())
                    .then(|| Delta::Text(tail.to_owned()))
                    .into_iter()
                    .collect())
            }
        }
    }
}

#[test]
fn chat_string_boundaries() -> Result<()> {
    let source =
        r#"{% set s = message|trim %}{{ s.startswith('<tag>') and s.endswith('</tag>') }}"#;
    let env = chat_environment(source.to_owned())?;
    let chat = env.get_template("chat")?;
    for (message, expected) in [
        ("  <tag>中文</tag> ", "True"),
        ("<tag>text", "False"),
        ("text</tag>", "False"),
    ] {
        assert_eq!(chat.render(context!(message => message))?, expected);
    }
    let unknown = chat_environment("{{ 'text'.unsupported() }}".into())?;
    let err = unknown.get_template("chat")?.render(()).unwrap_err();
    assert_eq!(err.kind(), minijinja::ErrorKind::UnknownMethod);
    Ok(())
}
