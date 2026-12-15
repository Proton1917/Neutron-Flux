use anyhow::Result;
use serde_json::Value;
use tokio::sync::mpsc::Receiver;
use tokio_util::sync::CancellationToken;

#[derive(Clone, Debug)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: None,
            stop: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub enum ToolChoice {
    None,
    #[default]
    Auto,
    Required,
    Named(String),
}

#[derive(Clone, Debug)]
pub struct GenerateRequest {
    pub messages: Vec<Value>,
    /// 将提示和结果都视为原始 token 序列，控制符也作为续写内容保留。
    pub raw_completion: bool,
    pub tools: Vec<Value>,
    pub tool_choice: ToolChoice,
    pub parallel_tool_calls: bool,
    pub thinking: bool,
    pub reasoning_effort: Option<String>,
    pub preserve_thinking: bool,
    pub max_tokens: usize,
    /// 调用方未显式指定输出上限时，按剩余上下文窗口自动裁剪默认上限。
    pub clamp_max_tokens: bool,
    pub sampling: Sampling,
}

impl Default for GenerateRequest {
    fn default() -> Self {
        Self {
            messages: Vec::new(),
            raw_completion: false,
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            parallel_tool_calls: true,
            thinking: false,
            reasoning_effort: None,
            preserve_thinking: false,
            max_tokens: 65_536,
            clamp_max_tokens: false,
            sampling: Sampling::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Delta {
    Text(String),
    Reasoning(String),
    ToolCall {
        index: usize,
        id: Option<String>,
        name: Option<String>,
        arguments: String,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
}

#[derive(Clone, Debug, Default)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
    pub reasoning_tokens: usize,
}

#[derive(Debug, Clone)]
pub enum Event {
    Usage(Usage),
    Delta(Delta),
    Finished { reason: FinishReason, usage: Usage },
}

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("输入为 {prompt} 个 token，预留输出为 {requested} 个，超过上下文上限 {limit}")]
    ContextLengthExceeded {
        prompt: usize,
        requested: usize,
        limit: usize,
    },
    #[error("{0}")]
    InvalidRequest(String),
    #[error("推理队列已满")]
    Busy,
    #[error("推理线程已退出")]
    Unavailable,
}

pub trait Engine: Send + Sync {
    fn context_length(&self) -> usize;
    fn supports_images(&self) -> bool {
        false
    }
    fn reasoning_efforts(&self) -> &'static [&'static str] {
        &[]
    }
    fn generate(
        &self,
        request: GenerateRequest,
        cancel: CancellationToken,
    ) -> Result<Receiver<Result<Event>>>;
}
