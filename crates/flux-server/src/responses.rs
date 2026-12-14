use std::convert::Infallible;
use std::sync::{Arc, Mutex};

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::HeaderMap;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use flux_core::{Delta, FinishReason, ToolChoice, Usage};
use serde_json::{Value, json};

use crate::error::ApiError;
use crate::generation::{Change, Running, Setup};
use crate::history::{Entry, History};
use crate::input::{ResponsesRequest, response_messages, validate_messages};
use crate::output::{Item, Output, OutputItem, Reply, Update, responses_usage};
use crate::{App, keep_alive, timestamp};

pub(crate) async fn create(
    State(app): State<App>,
    headers: HeaderMap,
    request: Result<Json<ResponsesRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(mut request) = request?;
    request.validate()?;
    let mut messages = if let Some(id) = &request.previous_response_id {
        let previous = app.history.lock().expect("history lock").get(id);
        previous
            .ok_or_else(|| {
                ApiError::not_found(
                    "previous_response_id",
                    "response_not_found",
                    format!("Response '{id}' is unavailable. Supply its conversation in input."),
                )
            })?
            .to_vec()
    } else {
        Vec::new()
    };
    response_messages(request.input.take(), &mut messages)?;
    validate_messages(&messages, "input")?;

    let setup = Setup::new(
        &app,
        &mut request.options,
        &headers,
        request.max_output_tokens,
        "max_output_tokens",
        true,
    )?;
    let mut metadata = Metadata::new(&setup, &request);
    let instructions = request.instructions.take();
    let history = request.store.unwrap_or(true).then(|| PendingHistory {
        store: Arc::clone(&app.history),
        messages: messages.clone(),
    });
    let running = setup.start(&app, messages, instructions.as_deref(), "input")?;
    metadata.instructions = instructions;
    if request.options.stream {
        return Ok(stream(metadata, running, history));
    }
    let (output, reason, usage) = running.collect().await?;
    if let Some(history) = history {
        history.save(&metadata.reply.id, &output, reason);
    }
    Ok(Json(metadata.response(status(reason), &output, Some(&usage), None)).into_response())
}

struct PendingHistory {
    store: Arc<Mutex<History>>,
    messages: Vec<Value>,
}

impl PendingHistory {
    fn save(mut self, id: &str, output: &Output, reason: FinishReason) {
        self.messages
            .push(output.assistant(false, reason != FinishReason::Length));
        let entry = Entry::new(self.messages);
        self.store
            .lock()
            .expect("history lock")
            .insert(id.to_owned(), entry);
    }
}

struct Metadata {
    reply: Reply,
    instructions: Option<String>,
    previous_response_id: Option<String>,
    metadata: Value,
    store: bool,
    tools: Vec<Value>,
    tool_choice: Value,
    parallel_tool_calls: bool,
    temperature: f64,
    top_p: f64,
    max_output_tokens: usize,
    reasoning: Value,
}

impl Metadata {
    fn new(setup: &Setup, request: &ResponsesRequest) -> Self {
        let native = &setup.request;
        let tools = native
            .tools
            .iter()
            .map(|tool| {
                let mut function = tool["function"].clone();
                function["type"] = Value::String("function".to_owned());
                function
            })
            .collect();
        let tool_choice = match &native.tool_choice {
            ToolChoice::Auto => json!("auto"),
            ToolChoice::None => json!("none"),
            ToolChoice::Required => json!("required"),
            ToolChoice::Named(name) => json!({"type": "function", "name": name}),
        };
        let effort = setup
            .plan
            .as_ref()
            .and_then(|plan| plan.synthesis_reasoning_effort.as_deref())
            .or(native.reasoning_effort.as_deref())
            .unwrap_or(if native.thinking { "high" } else { "off" });
        let summary = request
            .options
            .reasoning
            .as_ref()
            .and_then(|reasoning| reasoning.summary.as_deref());
        Self {
            reply: Reply::new("resp_", setup.model.clone()),
            instructions: None,
            previous_response_id: request.previous_response_id.clone(),
            metadata: request.metadata.clone().unwrap_or_else(|| json!({})),
            store: request.store.unwrap_or(true),
            tools,
            tool_choice,
            parallel_tool_calls: native.parallel_tool_calls,
            temperature: request
                .options
                .temperature
                .unwrap_or(f64::from(native.sampling.temperature)),
            top_p: request
                .options
                .top_p
                .unwrap_or(f64::from(native.sampling.top_p)),
            max_output_tokens: native.max_tokens,
            reasoning: json!({"effort": if effort == "off" { "none" } else { effort }, "summary": summary}),
        }
    }

    fn response(
        &self,
        status: &'static str,
        output: &Output,
        usage: Option<&Usage>,
        error: Option<&ApiError>,
    ) -> Value {
        let item_status = match status {
            "failed" | "incomplete" => "incomplete",
            status => status,
        };
        let output: Vec<_> = output
            .items
            .iter()
            .map(|item| item.response(item_status))
            .collect();
        json!({
            "id": self.reply.id,
            "object": "response",
            "created_at": self.reply.created,
            "completed_at": (status == "completed").then(timestamp),
            "status": status,
            "error": error.map(|error| json!({
                "code": error.code.unwrap_or("server_error"),
                "message": error.message,
            })),
            "incomplete_details": (status == "incomplete").then(|| json!({"reason": "max_output_tokens"})),
            "instructions": self.instructions,
            "model": self.reply.model,
            "output": output,
            "previous_response_id": self.previous_response_id,
            "store": self.store,
            "metadata": self.metadata,
            "tools": self.tools,
            "tool_choice": self.tool_choice,
            "parallel_tool_calls": self.parallel_tool_calls,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_output_tokens": self.max_output_tokens,
            "reasoning": self.reasoning,
            "text": {"format": {"type": "text"}},
            "truncation": "disabled",
            "usage": usage.map(responses_usage),
        })
    }
}

fn status(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop | FinishReason::ToolCalls => "completed",
        FinishReason::Length => "incomplete",
    }
}

fn stream(
    metadata: Metadata,
    mut running: Running,
    mut history: Option<PendingHistory>,
) -> Response {
    let events = async_stream::stream! {
        let mut sequence = Sequence(0);
        let mut output = Output::default();
        let initial = metadata.response("in_progress", &output, None, None);
        yield Ok::<_, Infallible>(sequence.event("response.created", json!({"response": initial})));
        yield Ok(sequence.event("response.in_progress", json!({"response": initial})));
        let result = loop {
            let (update, text) = match running.next().await {
                Ok(Change::Delta(delta)) => {
                    let update = match output.delta(&delta) {
                        Ok(update) => update,
                        Err(error) => break Err(ApiError::internal(error)),
                    };
                    let text = match delta {
                        Delta::Text(text) | Delta::Reasoning(text) => text,
                        Delta::ToolCall { arguments, .. } => arguments,
                    };
                    (update, text)
                }
                Ok(Change::Summary(summary)) => (output.summary(&summary), summary),
                Ok(Change::Finished { reason, usage }) => break Ok((reason, usage)),
                Err(error) => break Err(error),
            };
            for event in sequence.delta(&output.items[update.index], update, &text) {
                yield Ok(event);
            }
        };

        match result {
            Ok((reason, usage)) => {
                if let Some(history) = history.take() {
                    history.save(&metadata.reply.id, &output, reason);
                }
                let status = status(reason);
                for (index, item) in output.items.iter().enumerate() {
                    for event in sequence.done(item, index, status) {
                        yield Ok(event);
                    }
                }
                let event = if status == "completed" { "response.completed" } else { "response.incomplete" };
                yield Ok(sequence.event(event, json!({"response": metadata.response(status, &output, Some(&usage), None)})));
            }
            Err(error) => {
                yield Ok(sequence.event("response.failed", json!({
                    "response": metadata.response("failed", &output, None, Some(&error)),
                })));
            }
        }
    };
    Sse::new(events).keep_alive(keep_alive()).into_response()
}

struct Sequence(u64);

impl Sequence {
    fn event(&mut self, event: &'static str, mut data: Value) -> Event {
        data["type"] = Value::String(event.to_owned());
        data["sequence_number"] = json!(self.0);
        self.0 += 1;
        Event::default().event(event).data(data.to_string())
    }

    fn delta(&mut self, item: &OutputItem, update: Update, text: &str) -> Vec<Event> {
        let index = update.index;
        let id = &item.id;
        let mut events = Vec::new();
        if update.added {
            events.push(self.event(
                "response.output_item.added",
                json!({
                    "output_index": index, "item": item.response("in_progress"),
                }),
            ));
            if let Some(part) = item.kind.part(true) {
                let (event, field) = if matches!(item.kind, Item::Summary(_)) {
                    ("response.reasoning_summary_part.added", "summary_index")
                } else {
                    ("response.content_part.added", "content_index")
                };
                let mut data = json!({"item_id": id, "output_index": index, "part": part});
                data[field] = json!(0);
                events.push(self.event(event, data));
            }
        }
        if !text.is_empty() {
            let mut data = json!({"item_id": id, "output_index": index, "delta": text});
            let event = match item.kind {
                Item::Text(_) => {
                    data["content_index"] = json!(0);
                    data["logprobs"] = json!([]);
                    "response.output_text.delta"
                }
                Item::Reasoning(_) => {
                    data["content_index"] = json!(0);
                    "response.reasoning_text.delta"
                }
                Item::Summary(_) => {
                    data["summary_index"] = json!(0);
                    "response.reasoning_summary_text.delta"
                }
                Item::Call(_) => "response.function_call_arguments.delta",
            };
            events.push(self.event(event, data));
        }
        events
    }

    fn done(&mut self, item: &OutputItem, index: usize, status: &'static str) -> Vec<Event> {
        let id = &item.id;
        let mut events = Vec::new();
        match &item.kind {
            Item::Text(text) | Item::Reasoning(text) | Item::Summary(text) => {
                let mut data = json!({"item_id": id, "output_index": index, "text": text});
                let (event, part_event, field) = match item.kind {
                    Item::Text(_) => {
                        data["logprobs"] = json!([]);
                        (
                            "response.output_text.done",
                            "response.content_part.done",
                            "content_index",
                        )
                    }
                    Item::Reasoning(_) => (
                        "response.reasoning_text.done",
                        "response.content_part.done",
                        "content_index",
                    ),
                    Item::Summary(_) => (
                        "response.reasoning_summary_text.done",
                        "response.reasoning_summary_part.done",
                        "summary_index",
                    ),
                    Item::Call(_) => unreachable!("matched a text item"),
                };
                data[field] = json!(0);
                events.push(self.event(event, data));
                let mut part =
                    json!({"item_id": id, "output_index": index, "part": item.kind.part(false)});
                part[field] = json!(0);
                events.push(self.event(part_event, part));
            }
            Item::Call(call) if status == "completed" => {
                events.push(self.event("response.function_call_arguments.done", json!({
                    "item_id": id, "output_index": index, "name": call.name, "arguments": call.arguments,
                })));
            }
            Item::Call(_) => {}
        }
        events.push(self.event(
            "response.output_item.done",
            json!({
                "output_index": index, "item": item.response(status),
            }),
        ));
        events
    }
}
