use flux_core::{Delta, FinishReason, Usage};
use serde_json::{Value, json};

use crate::{new_id, timestamp};

pub(crate) struct Reply {
    pub(crate) id: String,
    pub(crate) model: String,
    pub(crate) created: u64,
}

impl Reply {
    pub(crate) fn new(prefix: &str, model: String) -> Self {
        Self {
            id: new_id(prefix),
            model,
            created: timestamp(),
        }
    }
}

#[derive(Default)]
pub(crate) struct Output {
    pub(crate) items: Vec<OutputItem>,
}

pub(crate) struct OutputItem {
    pub(crate) id: String,
    pub(crate) kind: Item,
}

pub(crate) enum Item {
    Text(String),
    Reasoning(String),
    Summary(String),
    Call(Call),
}

pub(crate) struct Call {
    pub(crate) index: usize,
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) arguments: String,
}

impl Call {
    fn chat(&self) -> Value {
        json!({
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        })
    }
}

impl Item {
    fn prefix(&self) -> &'static str {
        match self {
            Self::Text(_) => "msg_",
            Self::Reasoning(_) | Self::Summary(_) => "rs_",
            Self::Call(_) => "fc_",
        }
    }

    pub(crate) fn part(&self, empty: bool) -> Option<Value> {
        match self {
            Self::Text(text) => Some(json!({
                "type": "output_text",
                "text": if empty { "" } else { text },
                "annotations": [],
                "logprobs": [],
            })),
            Self::Reasoning(text) => Some(json!({
                "type": "reasoning_text",
                "text": if empty { "" } else { text },
            })),
            Self::Summary(text) => Some(json!({
                "type": "summary_text",
                "text": if empty { "" } else { text },
            })),
            Self::Call(_) => None,
        }
    }
}

impl OutputItem {
    pub(crate) fn response(&self, status: &str) -> Value {
        let pending = status == "in_progress";
        match &self.kind {
            Item::Text(_) => json!({
                "id": self.id,
                "type": "message",
                "role": "assistant",
                "content": if pending { Vec::new() } else { self.kind.part(false).into_iter().collect() },
                "status": status,
            }),
            Item::Reasoning(_) => json!({
                "id": self.id,
                "type": "reasoning",
                "content": if pending { Vec::new() } else { self.kind.part(false).into_iter().collect() },
                "summary": [],
                "status": status,
            }),
            Item::Summary(_) => json!({
                "id": self.id,
                "type": "reasoning",
                "summary": if pending { Vec::new() } else { self.kind.part(false).into_iter().collect() },
                "status": status,
            }),
            Item::Call(call) => json!({
                "id": self.id,
                "type": "function_call",
                "call_id": call.id,
                "name": call.name,
                "arguments": if pending { "" } else { &call.arguments },
                "status": status,
            }),
        }
    }
}

pub(crate) struct Update {
    pub(crate) index: usize,
    pub(crate) added: bool,
}

impl Output {
    pub(crate) fn delta(&mut self, delta: &Delta) -> anyhow::Result<Update> {
        match delta {
            Delta::Text(text) => Ok(self.append_text(Item::Text(String::new()), text)),
            Delta::Reasoning(text) => Ok(self.append_text(Item::Reasoning(String::new()), text)),
            Delta::ToolCall {
                index,
                id,
                name,
                arguments,
            } => {
                if let Some((output_index, call)) =
                    self.items
                        .iter_mut()
                        .enumerate()
                        .find_map(|(i, item)| match &mut item.kind {
                            Item::Call(call) if call.index == *index => Some((i, call)),
                            _ => None,
                        })
                {
                    call.arguments.push_str(arguments);
                    return Ok(Update {
                        index: output_index,
                        added: false,
                    });
                }
                let id = id.clone().filter(|id| !id.is_empty()).ok_or_else(|| {
                    anyhow::anyhow!("First delta for function call {index} requires an ID")
                })?;
                let name = name
                    .clone()
                    .filter(|name| !name.is_empty())
                    .ok_or_else(|| {
                        anyhow::anyhow!("First delta for function call {index} requires a name")
                    })?;
                Ok(self.add(Item::Call(Call {
                    index: *index,
                    id,
                    name,
                    arguments: arguments.clone(),
                })))
            }
        }
    }

    pub(crate) fn summary(&mut self, delta: &str) -> Update {
        self.append_text(Item::Summary(String::new()), delta)
    }

    fn append_text(&mut self, item: Item, delta: &str) -> Update {
        let position = self
            .items
            .iter()
            .position(|out| std::mem::discriminant(&out.kind) == std::mem::discriminant(&item));
        let update = match position {
            Some(index) => Update {
                index,
                added: false,
            },
            None => self.add(item),
        };
        match &mut self.items[update.index].kind {
            Item::Text(text) | Item::Reasoning(text) | Item::Summary(text) => text.push_str(delta),
            Item::Call(_) => unreachable!("append_text accepts text items"),
        }
        update
    }

    fn add(&mut self, kind: Item) -> Update {
        let index = self.items.len();
        self.items.push(OutputItem {
            id: new_id(kind.prefix()),
            kind,
        });
        Update { index, added: true }
    }

    pub(crate) fn calls(&self) -> impl Iterator<Item = &Call> {
        self.items.iter().filter_map(|item| match &item.kind {
            Item::Call(call) => Some(call),
            _ => None,
        })
    }

    pub(crate) fn text(&self) -> &str {
        self.items
            .iter()
            .find_map(|item| match &item.kind {
                Item::Text(text) => Some(text.as_str()),
                _ => None,
            })
            .unwrap_or_default()
    }

    pub(crate) fn reasoning(&self) -> &str {
        self.items
            .iter()
            .find_map(|item| match &item.kind {
                Item::Reasoning(text) => Some(text.as_str()),
                _ => None,
            })
            .unwrap_or_default()
    }

    pub(crate) fn assistant(&self, display_summary: bool, include_calls: bool) -> Value {
        let text = self.text();
        let mut calls = if include_calls {
            self.calls().collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        calls.sort_unstable_by_key(|call| call.index);
        let content = if text.is_empty() && !calls.is_empty() {
            None
        } else {
            Some(text)
        };
        let mut message = json!({"role": "assistant", "content": content});
        if !calls.is_empty() {
            message["tool_calls"] = Value::Array(calls.into_iter().map(Call::chat).collect());
        }
        if display_summary {
            let reasoning: String = self
                .items
                .iter()
                .filter_map(|item| match &item.kind {
                    Item::Summary(text) | Item::Reasoning(text) => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            if !reasoning.is_empty() {
                message["reasoning_content"] = Value::String(reasoning);
            }
        } else if !self.reasoning().is_empty() {
            message["reasoning_content"] = Value::String(self.reasoning().to_owned());
        }
        message
    }
}

pub(crate) fn chat_finish(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::ToolCalls => "tool_calls",
    }
}

pub(crate) fn chat_usage(usage: &Usage) -> Value {
    json!({
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.prompt_tokens + usage.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": usage.cached_tokens},
        "completion_tokens_details": {"reasoning_tokens": usage.reasoning_tokens},
    })
}

pub(crate) fn responses_usage(usage: &Usage) -> Value {
    json!({
        "input_tokens": usage.prompt_tokens,
        "output_tokens": usage.completion_tokens,
        "total_tokens": usage.prompt_tokens + usage.completion_tokens,
        "input_tokens_details": {"cached_tokens": usage.cached_tokens},
        "output_tokens_details": {"reasoning_tokens": usage.reasoning_tokens},
    })
}
