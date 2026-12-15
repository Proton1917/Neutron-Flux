use anyhow::{Context, Result, ensure};
use flux_core::{Delta, Event, FinishReason, GenerateRequest, ToolChoice, Usage};
use flux_models::text::{ChatOptions, Decoder, Tokenizer};
use flux_models::vision::{EncodedPrompt, VisionConfig};

pub(crate) fn prepare(
    request: &mut GenerateRequest,
    tokenizer: &Tokenizer,
    raw: Option<Vec<u32>>,
    vision: Option<&VisionConfig>,
) -> Result<EncodedPrompt> {
    ensure!(request.max_tokens > 0, "生成上限应为正数");
    if request.raw_completion {
        ensure!(
            raw.is_some()
                && request.messages.is_empty()
                && request.tools.is_empty()
                && !request.thinking,
            "原始续写需要输入 token，不能同时提供对话或工具"
        );
    }
    let params = &request.sampling;
    ensure!(
        params.temperature.is_finite() && params.temperature >= 0.0,
        "temperature 应为零或正数"
    );
    ensure!(
        params.top_p > 0.0 && params.top_p <= 1.0,
        "top_p 应在 (0,1] 内"
    );
    ensure!(
        params.frequency_penalty.is_finite() && params.presence_penalty.is_finite(),
        "采样惩罚系数应为有限值"
    );
    ensure!(
        params.stop.iter().all(|s| !s.is_empty()),
        "停止串应至少有一个字符"
    );
    match &request.tool_choice {
        ToolChoice::None => request.tools.clear(),
        ToolChoice::Named(name) => {
            request
                .tools
                .retain(|tool| function_name(tool) == Some(name));
            ensure!(!request.tools.is_empty(), "请先声明工具 {name}");
        }
        ToolChoice::Required => ensure!(!request.tools.is_empty(), "请先声明工具"),
        ToolChoice::Auto => {}
    }
    if let Some(ids) = raw {
        ensure!(!ids.is_empty(), "提示序列为空");
        ensure!(
            ids.iter().all(|&id| (id as usize) < tokenizer.vocab_size()),
            "输入 token 超出词表范围"
        );
        return Ok(ids.into());
    }
    let reasoning_effort = request
        .reasoning_effort
        .as_deref()
        .map(|effort| serde_json::from_value(serde_json::Value::from(effort)))
        .transpose()?;
    let tokens = tokenizer.chat_with_options(
        &request.messages,
        &request.tools,
        ChatOptions {
            enable_thinking: Some(request.thinking),
            reasoning_effort,
            preserve_thinking: request.preserve_thinking,
            add_generation_prompt: true,
        },
    )?;
    EncodedPrompt::chat(tokens, &request.messages, vision)
}

fn function_name(tool: &serde_json::Value) -> Option<&str> {
    tool.get("function").unwrap_or(tool)["name"].as_str()
}

pub(crate) struct Output<'a> {
    tokenizer: &'a Tokenizer,
    request: &'a GenerateRequest,
    decoder: Decoder<'a>,
    pub(crate) usage: Usage,
    thinking: bool,
    tool_headers: Vec<Vec<u32>>,
    header: Vec<u32>,
    allowed: Vec<u32>,
    inside_tool: bool,
    called: bool,
    pending: String,
    pub(crate) finish: Option<FinishReason>,
}

impl<'a> Output<'a> {
    pub(crate) fn new(
        tokenizer: &'a Tokenizer,
        request: &'a GenerateRequest,
        usage: Usage,
    ) -> Result<Self> {
        let tool_headers = request
            .tools
            .iter()
            .map(|tool| {
                let name = function_name(tool).context("工具定义缺少函数名")?;
                tokenizer.tool_prefill(Some(name))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            tokenizer,
            request,
            decoder: tokenizer.decoder_with_tools(request.thinking, &request.tools),
            usage,
            thinking: request.thinking,
            tool_headers,
            header: Vec::new(),
            allowed: Vec::new(),
            inside_tool: false,
            called: false,
            pending: String::new(),
            finish: None,
        })
    }

    // 具名和必需调用共用分词器生成的完整函数头。每个位置都对目标分布施加约束。
    pub(crate) fn constrain(&mut self, logits: &mut [f32]) -> &[u32] {
        self.allowed.clear();
        if self.request.raw_completion {
            return &self.allowed;
        }
        let (Some(open), Some(close)) = (
            self.tokenizer.tool_open_id(),
            self.tokenizer.tool_close_id(),
        ) else {
            return &self.allowed;
        };
        let required = matches!(
            self.request.tool_choice,
            ToolChoice::Required | ToolChoice::Named(_)
        );
        if self.thinking || self.tool_headers.is_empty() || self.inside_tool {
            logits[open as usize] = f32::NEG_INFINITY;
        }
        if !self.inside_tool {
            logits[close as usize] = f32::NEG_INFINITY;
        }
        if self.inside_tool || (self.thinking && required) {
            for &id in self.tokenizer.stop_ids() {
                logits[id as usize] = f32::NEG_INFINITY;
            }
        }
        if !self.header.is_empty() {
            for header in &self.tool_headers {
                if let Some(rest) = header.strip_prefix(self.header.as_slice())
                    && !self.allowed.contains(&rest[0])
                {
                    self.allowed.push(rest[0]);
                }
            }
        } else if self.called && !self.inside_tool {
            self.allowed.push(open);
            self.allowed.extend(self.tokenizer.stop_ids());
        } else if required && !self.thinking && !self.inside_tool {
            self.allowed.push(open);
        }
        &self.allowed
    }

    pub(crate) fn push(&mut self, token: u32, events: &mut Vec<Event>) -> Result<()> {
        let eos = self.tokenizer.is_stop(token);
        let end_thinking = self.thinking && self.tokenizer.is_think_close(token);
        self.usage.completion_tokens += 1;
        if self.thinking && !end_thinking && !eos {
            self.usage.reasoning_tokens += 1;
        }
        events.push(Event::Usage(self.usage.clone()));
        if self.request.raw_completion {
            for delta in self.decoder.push_raw(token)? {
                self.delta(delta, events);
            }
            if self.usage.completion_tokens == self.request.max_tokens {
                self.finish.get_or_insert(FinishReason::Length);
            }
            return self.finish_stream(events);
        }
        for delta in self.decoder.push(token)? {
            self.delta(delta, events);
        }
        let tool_open = Some(token) == self.tokenizer.tool_open_id();
        if end_thinking || tool_open {
            self.flush(events);
            self.thinking = false;
        }
        if tool_open {
            self.inside_tool = true;
        }
        if tool_open || !self.header.is_empty() {
            self.header.push(token);
            if self.tool_headers.contains(&self.header) {
                self.header.clear();
            }
        }
        if Some(token) == self.tokenizer.tool_close_id() {
            self.called = true;
            self.inside_tool = false;
            if !self.request.parallel_tool_calls {
                self.finish = Some(FinishReason::ToolCalls);
            }
        }
        if eos {
            self.finish = Some(if self.called {
                FinishReason::ToolCalls
            } else {
                FinishReason::Stop
            });
        } else if self.finish.is_none() && self.usage.completion_tokens == self.request.max_tokens {
            self.finish = Some(if self.called && !self.inside_tool {
                FinishReason::ToolCalls
            } else {
                FinishReason::Length
            });
        }
        self.finish_stream(events)
    }

    fn finish_stream(&mut self, events: &mut Vec<Event>) -> Result<()> {
        if self.finish.is_some() {
            for delta in self.decoder.finish()? {
                self.delta(delta, events);
            }
            self.flush(events);
        }
        Ok(())
    }

    fn delta(&mut self, delta: Delta, events: &mut Vec<Event>) {
        let stops = &self.request.sampling.stop;
        if stops.is_empty() || matches!(delta, Delta::ToolCall { .. }) {
            events.push(Event::Delta(delta));
            return;
        }
        let (Delta::Text(text) | Delta::Reasoning(text)) = delta else {
            unreachable!()
        };
        self.pending.push_str(&text);
        if let Some(index) = stops.iter().filter_map(|s| self.pending.find(s)).min() {
            self.pending.truncate(index);
            self.flush(events);
            self.finish = Some(FinishReason::Stop);
            return;
        }
        // 保留可能跨越下一个 token 的停止串前缀。按字符边界切分 UTF-8。
        let start = stops
            .iter()
            .map(|s| self.pending.len().saturating_sub(s.len() - 1))
            .min()
            .unwrap();
        let split = self
            .pending
            .char_indices()
            .find(|(i, _)| *i >= start && stops.iter().any(|s| s.starts_with(&self.pending[*i..])))
            .map_or(self.pending.len(), |(i, _)| i);
        if split > 0 {
            let tail = self.pending.split_off(split);
            self.flush(events);
            self.pending = tail;
        }
    }

    fn flush(&mut self, events: &mut Vec<Event>) {
        if !self.pending.is_empty() {
            let text = std::mem::take(&mut self.pending);
            events.push(Event::Delta(if self.thinking {
                Delta::Reasoning(text)
            } else {
                Delta::Text(text)
            }));
        }
    }
}
