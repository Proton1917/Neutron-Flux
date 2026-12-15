use std::{collections::HashMap, sync::Arc};

use async_trait::async_trait;
use flux_core::{Delta, Engine, Event, FinishReason, GenerateRequest, ToolChoice, Usage};
use pro_api::upstream::build_assistant_history_message;
use pro_api::{
    ClientToolChoice, ContentBlock, ModelCallParams, NoopToolExecutor, ProMessage, ProStreamEvent,
    ProToolDefinition, ProTurnInput, ProTurnOptions, ProUsage, ResolvedEndpoint, ResolvedTurnPlan,
    Role, StepCompletion, StopReason, ToolCallDelta, ToolCallItem, UpstreamClient, UpstreamDelta,
    spawn_pro_turn_with_options,
};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::generation::normalize_effort;
use crate::input::content_text;
use crate::output::Output;

struct LocalUpstream {
    engine: Arc<dyn Engine>,
    settings: GenerateRequest,
    images: HashMap<String, Value>,
}

pub(crate) fn spawn_local_turn(
    engine: Arc<dyn Engine>,
    mut settings: GenerateRequest,
    plan: ResolvedTurnPlan,
    cancel: CancellationToken,
) -> mpsc::UnboundedReceiver<ProStreamEvent> {
    let mut images = HashMap::new();
    let (system, initial_messages) =
        initial_messages(std::mem::take(&mut settings.messages), &mut images);
    let options = ProTurnOptions {
        client_tools: settings.tools.iter().map(tool_definition).collect(),
        client_tool_choice: match &settings.tool_choice {
            ToolChoice::None => ClientToolChoice::None,
            ToolChoice::Auto => ClientToolChoice::Auto,
            ToolChoice::Required => ClientToolChoice::Required,
            ToolChoice::Named(name) => ClientToolChoice::Function(name.clone()),
        },
        stream_synthesis_reasoning: true,
    };
    spawn_pro_turn_with_options(
        ProTurnInput {
            plan,
            system,
            initial_messages,
            upstream: Arc::new(LocalUpstream {
                engine,
                settings,
                images,
            }),
            tool_executor: Arc::new(NoopToolExecutor),
            cancel,
        },
        options,
    )
}

#[async_trait]
impl UpstreamClient for LocalUpstream {
    async fn stream_step(
        &self,
        params: ModelCallParams,
        delta_tx: mpsc::UnboundedSender<UpstreamDelta>,
        cancel: CancellationToken,
    ) -> Result<StepCompletion, String> {
        self.stream(params, None, delta_tx, cancel).await
    }

    async fn stream_synthesis(
        &self,
        params: ModelCallParams,
        tool_choice: ClientToolChoice,
        delta_tx: mpsc::UnboundedSender<UpstreamDelta>,
        cancel: CancellationToken,
    ) -> Result<StepCompletion, String> {
        self.stream(params, Some(tool_choice), delta_tx, cancel)
            .await
    }

    async fn generate_text(
        &self,
        _endpoint: ResolvedEndpoint,
        prompt: String,
        max_tokens: u32,
        cancel: CancellationToken,
    ) -> Result<(String, ProUsage), String> {
        let request = GenerateRequest {
            messages: vec![json!({"role": "user", "content": prompt})],
            max_tokens: max_tokens as usize,
            ..GenerateRequest::default()
        };
        let (output, _, usage) = self.run(request, None, cancel).await?;
        Ok((output.text().to_owned(), usage_to_pro(usage)))
    }
}

impl LocalUpstream {
    async fn stream(
        &self,
        params: ModelCallParams,
        client_choice: Option<ClientToolChoice>,
        delta_tx: mpsc::UnboundedSender<UpstreamDelta>,
        cancel: CancellationToken,
    ) -> Result<StepCompletion, String> {
        let messages = chat_messages(params.system, params.messages, &self.images);
        let mut request = self.settings.clone();
        request.messages = messages;
        if let Some(choice) = client_choice {
            request.tool_choice = match choice {
                ClientToolChoice::Auto => ToolChoice::Auto,
                ClientToolChoice::None => ToolChoice::None,
                ClientToolChoice::Required => ToolChoice::Required,
                ClientToolChoice::Function(name) => ToolChoice::Named(name),
            };
        } else {
            request.tools = params.tools.iter().map(chat_tool).collect();
            request.tool_choice = ToolChoice::Auto;
            request.parallel_tool_calls = true;
            request.sampling.stop.clear();
        }
        if let Some(temperature) = params.temperature {
            request.sampling.temperature = temperature as f32;
        }
        if let Some(tokens) = params.max_tokens {
            request.max_tokens = tokens as usize;
        }
        if let Some(effort) = params.reasoning_effort {
            let effort = normalize_effort(&effort).map_err(|error| error.message)?;
            request.thinking = effort != "off";
            request.reasoning_effort = Some(effort.to_owned());
        }
        let (output, reason, usage) = self.run(request, Some(delta_tx), cancel).await?;
        let tool_calls = if reason == FinishReason::Length {
            Vec::new()
        } else {
            let mut calls = output.calls().collect::<Vec<_>>();
            calls.sort_unstable_by_key(|call| call.index);
            calls
                .into_iter()
                .map(|call| ToolCallItem {
                    id: call.id.clone(),
                    name: call.name.clone(),
                    arguments_json: call.arguments.clone(),
                })
                .collect()
        };
        let final_text = output.text().to_owned();
        let assistant_message = build_assistant_history_message(
            output.reasoning().to_owned(),
            None,
            final_text.clone(),
            &tool_calls,
        );
        Ok(StepCompletion {
            assistant_message,
            final_text,
            tool_calls,
            stop_reason: match reason {
                FinishReason::Stop => StopReason::EndTurn,
                FinishReason::Length => StopReason::MaxTokens,
                FinishReason::ToolCalls => StopReason::ToolCalls,
            },
            usage: usage_to_pro(usage),
        })
    }

    async fn run(
        &self,
        request: GenerateRequest,
        delta_tx: Option<mpsc::UnboundedSender<UpstreamDelta>>,
        cancel: CancellationToken,
    ) -> Result<(Output, FinishReason, Usage), String> {
        let engine_cancel = cancel.child_token();
        let _guard = engine_cancel.clone().drop_guard();
        let mut rx = self
            .engine
            .generate(request, engine_cancel)
            .map_err(|error| error.to_string())?;
        let mut output = Output::default();
        loop {
            let event = tokio::select! {
                biased;
                event = rx.recv() => event,
                _ = cancel.cancelled() => return Err("Request cancelled".to_owned()),
            }
            .ok_or_else(|| "Generation ended without a final event".to_owned())?;
            match event.map_err(|error| error.to_string())? {
                Event::Finished { reason, usage } => return Ok((output, reason, usage)),
                Event::Usage(usage) => {
                    if let Some(tx) = &delta_tx {
                        tx.send(UpstreamDelta::Usage(usage_to_pro(usage)))
                            .map_err(|_| "Pro receiver closed".to_owned())?;
                    }
                }
                Event::Delta(delta) => {
                    output.delta(&delta).map_err(|error| error.to_string())?;
                    if let Some(tx) = &delta_tx {
                        let delta = match delta {
                            Delta::Text(text) => UpstreamDelta::Text(text),
                            Delta::Reasoning(text) => UpstreamDelta::Reasoning(text),
                            Delta::ToolCall {
                                index,
                                id,
                                name,
                                arguments,
                            } => UpstreamDelta::ToolCallDelta(ToolCallDelta {
                                index,
                                id,
                                name,
                                arguments,
                            }),
                        };
                        tx.send(delta)
                            .map_err(|_| "Pro receiver closed".to_owned())?;
                    }
                }
            }
        }
    }
}

fn initial_messages(
    messages: Vec<Value>,
    images: &mut HashMap<String, Value>,
) -> (Option<String>, Vec<ProMessage>) {
    let mut system = Vec::new();
    let mut conversation = Vec::with_capacity(messages.len());
    for mut message in messages {
        let role = match message["role"].as_str() {
            Some("system" | "developer") if conversation.is_empty() => {
                system.push(content_text(&message["content"]));
                continue;
            }
            Some("system" | "developer") => Role::System,
            Some("user") => Role::User,
            Some("assistant") => Role::Assistant,
            Some("tool") => Role::Tool,
            _ => unreachable!("input messages have normalized roles"),
        };
        let mut content = Vec::new();
        if role == Role::Tool {
            content.push(ContentBlock::ToolResult {
                tool_call_id: message["tool_call_id"]
                    .as_str()
                    .expect("normalized tool message")
                    .to_owned(),
                content: content_text(&message["content"]),
                is_error: false,
            });
        } else {
            if let Some(reasoning) = message["reasoning_content"].as_str() {
                content.push(ContentBlock::Thinking {
                    thinking: reasoning.to_owned(),
                    signature: None,
                });
            }
            match message["content"].take() {
                Value::String(text) => content.push(ContentBlock::Text { text }),
                Value::Array(parts) => content.extend(parts.into_iter().map(|part| {
                    if part["type"] == "image_url" {
                        // Pro 各路线共享本轮附件，保留请求指定的精度，复制历史时只传内容 ID。
                        let url = format!("cid:{}@nflux", images.len());
                        images.insert(url.clone(), part);
                        ContentBlock::ImageUrl {
                            url,
                            media_type: None,
                        }
                    } else {
                        ContentBlock::Text {
                            text: part["text"]
                                .as_str()
                                .expect("normalized text part")
                                .to_owned(),
                        }
                    }
                })),
                _ => {}
            }
            for call in message["tool_calls"].as_array().into_iter().flatten() {
                content.push(ContentBlock::ToolCall {
                    id: call["id"]
                        .as_str()
                        .expect("normalized function call")
                        .to_owned(),
                    name: call["function"]["name"]
                        .as_str()
                        .expect("normalized function call")
                        .to_owned(),
                    arguments_json: call["function"]["arguments"]
                        .as_str()
                        .expect("normalized function call")
                        .to_owned(),
                });
            }
        }
        conversation.push(ProMessage { role, content });
    }
    (
        (!system.is_empty()).then(|| system.join("\n\n")),
        conversation,
    )
}

fn chat_messages(
    system: Option<String>,
    messages: Vec<ProMessage>,
    images: &HashMap<String, Value>,
) -> Vec<Value> {
    let mut chat = Vec::with_capacity(messages.len() + usize::from(system.is_some()));
    if let Some(system) = system {
        chat.push(json!({"role": "system", "content": system}));
    }
    for message in messages {
        let role = match message.role {
            Role::User => "user",
            Role::System => "system",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        };
        let mut text = Vec::new();
        let mut calls = Vec::new();
        let mut reasoning = String::new();
        for block in message.content {
            match block {
                ContentBlock::Text { text: part } => {
                    text.push(json!({"type": "text", "text": part}))
                }
                ContentBlock::Thinking { thinking, .. } => reasoning.push_str(&thinking),
                ContentBlock::ToolCall {
                    id,
                    name,
                    arguments_json,
                } => calls.push(json!({
                    "type": "function", "id": id,
                    "function": {"name": name, "arguments": arguments_json},
                })),
                ContentBlock::ToolResult {
                    tool_call_id,
                    content,
                    ..
                } => chat.push(json!({
                    "role": "tool", "tool_call_id": tool_call_id, "content": content,
                })),
                ContentBlock::ImageUrl { url, .. } => text.push(images[&url].clone()),
            }
        }
        if message.role != Role::Tool {
            let mut message = json!({"role": role, "content": text});
            if !calls.is_empty() {
                message["tool_calls"] = Value::Array(calls);
            }
            if !reasoning.is_empty() {
                message["reasoning_content"] = Value::String(reasoning);
            }
            chat.push(message);
        }
    }
    chat
}

fn tool_definition(tool: &Value) -> ProToolDefinition {
    let function = &tool["function"];
    ProToolDefinition {
        name: function["name"]
            .as_str()
            .expect("normalized function definition")
            .to_owned(),
        description: function["description"].as_str().map(str::to_owned),
        parameters: function["parameters"].clone(),
    }
}

fn chat_tool(tool: &ProToolDefinition) -> Value {
    json!({
        "type": "function",
        "function": {"name": tool.name, "description": tool.description, "parameters": tool.parameters},
    })
}

fn usage_to_pro(usage: Usage) -> ProUsage {
    ProUsage {
        input_tokens: usage.prompt_tokens as u64,
        output_tokens: usage.completion_tokens as u64,
        cache_read_input_tokens: usage.cached_tokens as u64,
        reasoning_tokens: usage.reasoning_tokens as u64,
        ..ProUsage::default()
    }
}

pub(crate) fn usage_from_pro(usage: ProUsage) -> Usage {
    Usage {
        prompt_tokens: usize::try_from(usage.input_tokens).expect("local token count fits usize"),
        completion_tokens: usize::try_from(usage.output_tokens)
            .expect("local token count fits usize"),
        cached_tokens: usize::try_from(usage.cache_read_input_tokens)
            .expect("local token count fits usize"),
        reasoning_tokens: usize::try_from(usage.reasoning_tokens)
            .expect("local token count fits usize"),
    }
}
