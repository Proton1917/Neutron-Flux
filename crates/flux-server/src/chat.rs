use std::convert::Infallible;

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::HeaderMap;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use flux_core::Delta;
use serde_json::{Value, json};

use crate::error::ApiError;
use crate::generation::{Change, Running, Setup};
use crate::input::{ChatRequest, normalize_message, validate_messages};
use crate::output::{Reply, chat_finish, chat_usage};
use crate::{App, keep_alive};

pub(crate) async fn create(
    State(app): State<App>,
    headers: HeaderMap,
    request: Result<Json<ChatRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(mut request) = request?;
    request.validate()?;
    let messages: Vec<_> = request
        .messages
        .into_iter()
        .map(|message| normalize_message(message, "messages"))
        .collect::<Result<_, _>>()?;
    validate_messages(&messages, "messages")?;
    let output_limit = request.max_completion_tokens.or(request.max_tokens);
    let limit_param = if request.max_completion_tokens.is_some() {
        "max_completion_tokens"
    } else {
        "max_tokens"
    };
    let setup = Setup::new(
        &app,
        &mut request.options,
        &headers,
        output_limit,
        limit_param,
        false,
    )?;
    let reply = Reply::new("chatcmpl-", setup.model.clone());
    let running = setup.start(&app, messages, None, "messages")?;
    if request.options.stream {
        let include_usage = request
            .stream_options
            .is_some_and(|options| options.include_usage);
        return Ok(stream(reply, running, include_usage));
    }
    let (output, reason, usage) = running.collect().await?;
    Ok(Json(json!({
        "id": reply.id,
        "object": "chat.completion",
        "created": reply.created,
        "model": reply.model,
        "choices": [{
            "index": 0,
            "message": output.assistant(true, true),
            "finish_reason": chat_finish(reason),
        }],
        "usage": chat_usage(&usage),
    }))
    .into_response())
}

fn stream(reply: Reply, mut running: Running, include_usage: bool) -> Response {
    let events = async_stream::stream! {
        yield Ok::<_, Infallible>(chunk(&reply, json!([{
            "index": 0,
            "delta": {"role": "assistant", "content": ""},
            "finish_reason": null,
        }]), include_usage, None));
        loop {
            match running.next().await {
                Ok(Change::Delta(delta)) => {
                    yield Ok(chunk(&reply, choice(chat_delta(delta), None), include_usage, None));
                }
                Ok(Change::Summary(summary)) => {
                    yield Ok(chunk(&reply, choice(json!({"reasoning_content": summary}), None), include_usage, None));
                }
                Ok(Change::Finished { reason, usage }) => {
                    yield Ok(chunk(&reply, choice(json!({}), Some(chat_finish(reason))), include_usage, None));
                    if include_usage {
                        yield Ok(chunk(&reply, json!([]), true, Some(chat_usage(&usage))));
                    }
                    break;
                }
                Err(error) => {
                    yield Ok(Event::default().data(error.body().to_string()));
                    break;
                }
            }
        }
        yield Ok(Event::default().data("[DONE]"));
    };
    Sse::new(events).keep_alive(keep_alive()).into_response()
}

fn choice(delta: Value, finish_reason: Option<&str>) -> Value {
    json!([{"index": 0, "delta": delta, "finish_reason": finish_reason}])
}

fn chunk(reply: &Reply, choices: Value, include_usage: bool, usage: Option<Value>) -> Event {
    let mut data = json!({
        "id": reply.id,
        "object": "chat.completion.chunk",
        "model": reply.model,
        "created": reply.created,
        "choices": choices,
    });
    if include_usage {
        data["usage"] = usage.unwrap_or(Value::Null);
    }
    Event::default().data(data.to_string())
}

fn chat_delta(delta: Delta) -> Value {
    match delta {
        Delta::Text(content) => json!({"content": content}),
        Delta::Reasoning(reasoning) => json!({"reasoning_content": reasoning}),
        Delta::ToolCall {
            index,
            id,
            name,
            arguments,
        } => {
            let mut call = json!({"index": index, "function": {"arguments": arguments}});
            if let Some(id) = id {
                call["id"] = Value::String(id);
                call["type"] = Value::String("function".to_owned());
            }
            if let Some(name) = name {
                call["function"]["name"] = Value::String(name);
            }
            json!({"tool_calls": [call]})
        }
    }
}
