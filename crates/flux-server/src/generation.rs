use axum::http::HeaderMap;
use flux_core::{Delta, Event, FinishReason, GenerateRequest, ToolChoice, Usage};
use pro_api::{ProStreamEvent, ResolvedTurnPlan, StopReason, parse_model_dsl};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_util::sync::{CancellationToken, DropGuard};

use crate::App;
use crate::error::ApiError;
use crate::input::{Options, ProControls, Stop, field};
use crate::output::Output;
use crate::pro::{spawn_local_turn, usage_from_pro};

pub(crate) struct Setup {
    pub(crate) model: String,
    pub(crate) request: GenerateRequest,
    pub(crate) plan: Option<ResolvedTurnPlan>,
}

impl Setup {
    pub(crate) fn new(
        app: &App,
        options: &mut Options,
        headers: &HeaderMap,
        output_limit: Option<usize>,
        limit_param: &'static str,
        responses: bool,
    ) -> Result<Self, ApiError> {
        let model = match options.model.take() {
            Some(model) if !model.trim().is_empty() => model,
            None if responses => app.model_id.to_string(),
            _ => return Err(ApiError::invalid("model", "Supply the local model ID.")),
        };
        let (wire_model, _) = parse_model_dsl(&model);
        let header_controls = headers.keys().any(|key| key.as_str().starts_with("x-pro-"));
        let (use_pro, controls) = match options.pro.take() {
            Some(ProControls::Options(controls)) => (true, Some(*controls)),
            Some(ProControls::Enabled(enabled)) => (enabled, None),
            None => (wire_model != model.trim() || header_controls, None),
        };
        if !use_pro && wire_model.as_str() != &*app.model_id {
            return Err(ApiError::not_found(
                "model",
                "model_not_found",
                format!(
                    "Model '{wire_model}' is unavailable. Use '{}'.",
                    app.model_id
                ),
            ));
        }

        let mut request = GenerateRequest::default();
        let max_tokens = output_limit.unwrap_or(
            request
                .max_tokens
                .min(app.engine.context_length().saturating_sub(1)),
        );
        if max_tokens == 0 || max_tokens >= app.engine.context_length() {
            return Err(ApiError::invalid(
                limit_param,
                format!(
                    "Set an output limit between 1 and {} tokens.",
                    app.engine.context_length().saturating_sub(1),
                ),
            ));
        }
        request.max_tokens = max_tokens;
        request.clamp_max_tokens = output_limit.is_none();
        if let Some(temperature) = options.temperature {
            request.sampling.temperature = range("temperature", temperature, 0.0, 2.0)?;
        }
        if let Some(top_p) = options.top_p {
            if top_p == 0.0 {
                return Err(ApiError::invalid("top_p", "Set top_p in (0, 1]."));
            }
            request.sampling.top_p = range("top_p", top_p, 0.0, 1.0)?;
        }
        if let Some(top_k) = options.top_k {
            request.sampling.top_k = top_k;
        }
        if let Some(penalty) = options.frequency_penalty {
            request.sampling.frequency_penalty = range("frequency_penalty", penalty, -2.0, 2.0)?;
        }
        if let Some(penalty) = options.presence_penalty {
            request.sampling.presence_penalty = range("presence_penalty", penalty, -2.0, 2.0)?;
        }
        request.sampling.seed = options.seed.map(|seed| seed as u64);
        request.sampling.stop = options
            .stop
            .take()
            .map(Stop::into_vec)
            .transpose()?
            .unwrap_or_default();
        let effort = options
            .reasoning
            .as_ref()
            .and_then(|reasoning| reasoning.effort.as_deref())
            .or(options.reasoning_effort.as_deref())
            .map(normalize_effort)
            .transpose()?;
        request.reasoning_effort = effort.map(str::to_owned);
        if let (Some(enabled), Some(effort)) = (options.enable_thinking, effort)
            && enabled == (effort == "off")
        {
            return Err(ApiError::invalid(
                "enable_thinking",
                "Set enable_thinking to match the selected reasoning effort.",
            ));
        }
        request.thinking = options
            .enable_thinking
            .or_else(|| effort.map(|effort| effort != "off"))
            .unwrap_or(request.thinking);
        request.preserve_thinking = options
            .preserve_thinking
            .unwrap_or(request.preserve_thinking);
        request.tools = normalize_tools(options.tools.take().unwrap_or_default(), responses)?;
        request.tool_choice =
            normalize_choice(options.tool_choice.as_ref(), &request.tools, responses)?;
        request.parallel_tool_calls = options
            .parallel_tool_calls
            .unwrap_or(request.parallel_tool_calls);
        let plan = if use_pro {
            let plan = pro_api::ServerConfig::default()
                .resolve_local_turn_plan(
                    &model,
                    &[app.model_id.to_string()],
                    Some(headers),
                    controls,
                    options.temperature,
                    Some(u32::try_from(max_tokens).expect("context bounded by model")),
                    request.reasoning_effort.clone(),
                    None,
                )
                .map_err(|error| ApiError::invalid("pro", error))?;
            for route in &plan.routes {
                if let Some(effort) = &route.reasoning_effort {
                    normalize_effort(effort)?;
                }
                if let Some(temp) = route.temperature {
                    range("pro", temp, 0.0, 2.0)?;
                }
                if let Some(tokens) = route.max_tokens
                    && (tokens == 0 || tokens as usize >= app.engine.context_length())
                {
                    return Err(ApiError::invalid(
                        "pro",
                        "Route max_tokens must fit the local context window.",
                    ));
                }
            }
            if let Some(effort) = &plan.synthesis_reasoning_effort {
                normalize_effort(effort)?;
            }
            Some(plan)
        } else {
            None
        };
        Ok(Self {
            model,
            request,
            plan,
        })
    }

    pub(crate) fn start(
        mut self,
        app: &App,
        mut messages: Vec<Value>,
        instructions: Option<&str>,
        input_param: &'static str,
    ) -> Result<Running, ApiError> {
        if let Some(instructions) = instructions {
            messages.insert(0, json!({"role": "system", "content": instructions}));
        }
        self.request.messages = messages;
        let cancel = app.shutdown.child_token();
        let guard = cancel.clone().drop_guard();
        let source = match self.plan {
            Some(plan) => Source::Pro(spawn_local_turn(
                app.engine.clone(),
                self.request,
                plan,
                cancel.clone(),
            )),
            None => Source::Native(
                app.engine
                    .generate(self.request, cancel.clone())
                    .map_err(|error| ApiError::engine(error, input_param))?,
            ),
        };
        Ok(Running {
            source,
            input_param,
            cancel,
            _guard: guard,
        })
    }
}

fn range(param: &'static str, value: f64, min: f64, max: f64) -> Result<f32, ApiError> {
    if (min..=max).contains(&value) {
        Ok(value as f32)
    } else {
        Err(ApiError::invalid(
            param,
            format!("Set {param} in [{min}, {max}]."),
        ))
    }
}

pub(crate) fn normalize_effort(effort: &str) -> Result<&'static str, ApiError> {
    match effort {
        "none" | "off" => Ok("off"),
        "minimal" | "low" => Ok("low"),
        "medium" | "high" => Ok("high"),
        "xhigh" => Ok("xhigh"),
        _ => Err(ApiError::invalid(
            "reasoning_effort",
            "Select off, low, high, or xhigh reasoning effort.",
        )),
    }
}

fn normalize_tools(tools: Vec<Value>, responses: bool) -> Result<Vec<Value>, ApiError> {
    let mut names = std::collections::HashSet::with_capacity(tools.len());
    tools.into_iter().map(|tool| {
        if field(&tool, "type", "tools")? != "function" {
            return Err(ApiError::invalid("tools", "Supply tools of type function."));
        }
        let definition = if responses {
            &tool
        } else {
            tool.get("function").ok_or_else(|| ApiError::invalid("tools", "Supply tools[].function."))?
        };
        let name = field(definition, "name", "tools")?;
        if name.len() > 64 || !name.bytes().all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-') {
            return Err(ApiError::invalid("tools", "Use up to 64 letters, digits, underscores, or hyphens in function names."));
        }
        if !names.insert(name.to_owned()) {
            return Err(ApiError::invalid("tools", format!("Function '{name}' is declared more than once.")));
        }
        let description = definition.get("description").filter(|value| !value.is_null());
        if description.is_some_and(|value| !value.is_string()) {
            return Err(ApiError::invalid("tools", "Function descriptions must be strings."));
        }
        let parameters = definition.get("parameters").filter(|value| !value.is_null());
        if parameters.is_some_and(|value| !value.is_object()) {
            return Err(ApiError::invalid("tools", "Function parameters must be a JSON Schema object."));
        }
        let strict = definition.get("strict").filter(|value| !value.is_null());
        if strict.is_some_and(|value| !value.is_boolean()) {
            return Err(ApiError::invalid("tools", "Function strict must be boolean."));
        }
        let mut function = json!({
            "name": name,
            "parameters": parameters.cloned().unwrap_or_else(|| json!({"type": "object", "properties": {}})),
        });
        if let Some(description) = description {
            function["description"] = description.clone();
        }
        if let Some(strict) = strict {
            function["strict"] = strict.clone();
        }
        Ok(json!({"type": "function", "function": function}))
    }).collect()
}

fn normalize_choice(
    choice: Option<&Value>,
    tools: &[Value],
    responses: bool,
) -> Result<ToolChoice, ApiError> {
    let choice = match choice {
        None => {
            if tools.is_empty() {
                ToolChoice::None
            } else {
                ToolChoice::Auto
            }
        }
        Some(Value::String(choice)) => match choice.as_str() {
            "none" => ToolChoice::None,
            "auto" => ToolChoice::Auto,
            "required" => ToolChoice::Required,
            _ => {
                return Err(ApiError::invalid(
                    "tool_choice",
                    "Select none, auto, required, or a named function.",
                ));
            }
        },
        Some(choice) if choice.get("type").and_then(Value::as_str) == Some("function") => {
            let definition = if responses {
                choice
            } else {
                &choice["function"]
            };
            let name = field(definition, "name", "tool_choice")?;
            if !tools
                .iter()
                .any(|tool| tool["function"]["name"].as_str() == Some(name))
            {
                return Err(ApiError::invalid(
                    "tool_choice",
                    format!("Declare function '{name}' in tools."),
                ));
            }
            ToolChoice::Named(name.to_owned())
        }
        Some(_) => {
            return Err(ApiError::invalid(
                "tool_choice",
                "Select none, auto, required, or a named function.",
            ));
        }
    };
    if matches!(choice, ToolChoice::Required) && tools.is_empty() {
        return Err(ApiError::invalid(
            "tool_choice",
            "Declare a function before selecting required.",
        ));
    }
    Ok(choice)
}

pub(crate) enum Change {
    Delta(Delta),
    Summary(String),
    Finished { reason: FinishReason, usage: Usage },
}

enum Source {
    Native(mpsc::Receiver<anyhow::Result<Event>>),
    Pro(mpsc::UnboundedReceiver<ProStreamEvent>),
}

pub(crate) struct Running {
    source: Source,
    input_param: &'static str,
    cancel: CancellationToken,
    _guard: DropGuard,
}

impl Running {
    pub(crate) async fn next(&mut self) -> Result<Change, ApiError> {
        match &mut self.source {
            Source::Native(rx) => loop {
                let event = tokio::select! {
                    _ = self.cancel.cancelled() => return Err(ApiError::internal("Request cancelled")),
                    event = rx.recv() => event,
                };
                match event {
                    Some(Ok(Event::Delta(delta))) => return Ok(Change::Delta(delta)),
                    Some(Ok(Event::Finished { reason, usage })) => {
                        return Ok(Change::Finished { reason, usage });
                    }
                    Some(Ok(Event::Usage(_))) => continue,
                    Some(Err(error)) => return Err(ApiError::engine(error, self.input_param)),
                    None => {
                        return Err(ApiError::internal("Generation ended without a final event"));
                    }
                }
            },
            Source::Pro(rx) => loop {
                let event = tokio::select! {
                    _ = self.cancel.cancelled() => return Err(ApiError::internal("Request cancelled")),
                    event = rx.recv() => event,
                };
                match event {
                    Some(ProStreamEvent::AnswerDelta(text)) => {
                        return Ok(Change::Delta(Delta::Text(text)));
                    }
                    Some(ProStreamEvent::SummaryDelta(delta)) => return Ok(Change::Summary(delta)),
                    Some(ProStreamEvent::SynthesisReasoningDelta(text)) => {
                        return Ok(Change::Delta(Delta::Reasoning(text)));
                    }
                    Some(ProStreamEvent::ToolCallDelta(call)) => {
                        return Ok(Change::Delta(Delta::ToolCall {
                            index: call.index,
                            id: call.id,
                            name: call.name,
                            arguments: call.arguments,
                        }));
                    }
                    Some(ProStreamEvent::Done { stop_reason, usage }) => {
                        let reason = match stop_reason {
                            StopReason::EndTurn => FinishReason::Stop,
                            StopReason::ToolCalls => FinishReason::ToolCalls,
                            StopReason::MaxTokens => FinishReason::Length,
                            StopReason::Error => {
                                return Err(ApiError::internal("Pro generation failed"));
                            }
                        };
                        return Ok(Change::Finished {
                            reason,
                            usage: usage_from_pro(usage),
                        });
                    }
                    Some(ProStreamEvent::Error(error)) => return Err(ApiError::internal(error)),
                    Some(ProStreamEvent::Usage(_)) => continue,
                    None => {
                        return Err(ApiError::internal(
                            "Pro generation ended without a final event",
                        ));
                    }
                }
            },
        }
    }

    pub(crate) async fn collect(mut self) -> Result<(Output, FinishReason, Usage), ApiError> {
        let mut output = Output::default();
        loop {
            match self.next().await? {
                Change::Delta(delta) => {
                    output.delta(&delta).map_err(ApiError::internal)?;
                }
                Change::Summary(summary) => {
                    output.summary(&summary);
                }
                Change::Finished { reason, usage } => return Ok((output, reason, usage)),
            }
        }
    }
}
