use axum::Json;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use flux_core::EngineError;
use serde_json::{Value, json};

#[derive(Debug)]
pub(crate) struct ApiError {
    status: StatusCode,
    error_type: &'static str,
    pub(crate) code: Option<&'static str>,
    pub(crate) message: String,
    param: Option<&'static str>,
}

impl ApiError {
    pub(crate) fn invalid(param: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            error_type: "invalid_request_error",
            message: message.into(),
            code: None,
            param: Some(param),
        }
    }

    pub(crate) fn not_found(
        param: &'static str,
        code: &'static str,
        message: impl Into<String>,
    ) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            error_type: "invalid_request_error",
            message: message.into(),
            code: Some(code),
            param: Some(param),
        }
    }

    pub(crate) fn internal(error: impl std::fmt::Display) -> Self {
        tracing::warn!(%error, "Generation failed");
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            error_type: "server_error",
            message: error.to_string(),
            code: Some("server_error"),
            param: None,
        }
    }

    pub(crate) fn engine(error: anyhow::Error, input_param: &'static str) -> Self {
        match error.downcast_ref::<EngineError>() {
            Some(EngineError::ContextLengthExceeded { .. }) => Self {
                code: Some("context_length_exceeded"),
                ..Self::invalid(input_param, error.to_string())
            },
            Some(EngineError::InvalidRequest(_)) => Self::invalid(input_param, error.to_string()),
            Some(EngineError::Busy) => Self {
                status: StatusCode::TOO_MANY_REQUESTS,
                error_type: "rate_limit_error",
                code: Some("rate_limit_exceeded"),
                message: error.to_string(),
                param: None,
            },
            Some(EngineError::Unavailable) => Self {
                status: StatusCode::SERVICE_UNAVAILABLE,
                ..Self::internal(error)
            },
            None => Self::internal(error),
        }
    }

    pub(crate) fn body(&self) -> Value {
        json!({
            "error": {
                "message": self.message,
                "type": self.error_type,
                "param": self.param,
                "code": self.code,
            }
        })
    }
}

impl From<JsonRejection> for ApiError {
    fn from(error: JsonRejection) -> Self {
        let status = match error.status() {
            StatusCode::UNPROCESSABLE_ENTITY => StatusCode::BAD_REQUEST,
            status => status,
        };
        Self {
            status,
            error_type: "invalid_request_error",
            message: error.body_text(),
            code: None,
            param: None,
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body())).into_response()
    }
}
