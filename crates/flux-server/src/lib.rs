mod chat;
mod error;
mod generation;
mod history;
mod input;
mod output;
mod pro;
mod responses;

use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::{DefaultBodyLimit, State};
use axum::response::sse::KeepAlive;
use axum::routing::{get, post};
use axum::{Json, Router};
use flux_core::Engine;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub model_id: String,
    pub history_entries: usize,
    pub history_bytes: usize,
    pub max_body_bytes: usize,
}

impl ServerConfig {
    pub fn new(model_id: String) -> Self {
        Self {
            model_id,
            history_entries: 128,
            history_bytes: 64 * 1024 * 1024,
            max_body_bytes: 16 * 1024 * 1024,
        }
    }
}

#[derive(Clone)]
pub(crate) struct App {
    pub(crate) engine: Arc<dyn Engine>,
    pub(crate) model_id: Arc<str>,
    pub(crate) history: Arc<Mutex<history::History>>,
    pub(crate) shutdown: CancellationToken,
    created: u64,
}

pub fn router(engine: Arc<dyn Engine>, config: ServerConfig) -> Router {
    build_router(engine, config, CancellationToken::new())
}

fn build_router(
    engine: Arc<dyn Engine>,
    config: ServerConfig,
    shutdown: CancellationToken,
) -> Router {
    let app = App {
        engine,
        model_id: config.model_id.into(),
        history: Arc::new(Mutex::new(history::History::new(
            config.history_entries,
            config.history_bytes,
        ))),
        shutdown,
        created: timestamp(),
    };
    Router::new()
        .route("/healthz", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat::create))
        .route("/v1/responses", post(responses::create))
        .layer(DefaultBodyLimit::max(config.max_body_bytes))
        .with_state(app)
}

pub async fn serve(
    listener: TcpListener,
    engine: Arc<dyn Engine>,
    config: ServerConfig,
) -> std::io::Result<()> {
    let shutdown = CancellationToken::new();
    let router = build_router(engine, config, shutdown.clone());
    #[cfg(unix)]
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            #[cfg(unix)]
            tokio::select! {
                result = tokio::signal::ctrl_c() => {
                    if let Err(error) = result {
                        tracing::error!(%error, "Failed to listen for Ctrl-C");
                    }
                }
                _ = terminate.recv() => {}
            }
            #[cfg(not(unix))]
            if let Err(error) = tokio::signal::ctrl_c().await {
                tracing::error!(%error, "Failed to listen for Ctrl-C");
            }
            shutdown.cancel();
        })
        .await
}

async fn health(State(app): State<App>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "model": &*app.model_id,
        "context_length": app.engine.context_length(),
    }))
}

async fn models(State(app): State<App>) -> Json<Value> {
    let efforts = app.engine.reasoning_efforts();
    let mut modalities = vec!["text"];
    if app.engine.supports_images() {
        modalities.push("image");
    }
    let mut capabilities = modalities.clone();
    if !efforts.is_empty() {
        capabilities.extend(["reasoning", "reasoning_effort"]);
    }
    Json(json!({
        "object": "list",
        "data": [{
            "id": &*app.model_id,
            "object": "model",
            "created": app.created,
            "owned_by": "local",
            "context_length": app.engine.context_length(),
            "context_window": app.engine.context_length(),
            "architecture": {"input_modalities":modalities, "output_modalities":["text"]},
            "capabilities": capabilities,
            "reasoning": {"efforts": efforts, "mandatory": false},
        }],
    }))
}

pub(crate) fn new_id(prefix: &str) -> String {
    format!("{prefix}{}", Uuid::new_v4().simple())
}

pub(crate) fn timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pub(crate) fn keep_alive() -> KeepAlive {
    KeepAlive::new().interval(Duration::from_secs(10))
}
