mod batch;
mod cache;
mod decode;
mod depth;
pub mod executor;
#[cfg(feature = "native")]
mod native;
mod output;
mod radix;
mod registry;
mod runtime;
mod sampling;

#[cfg(all(feature = "native", target_os = "linux"))]
pub use flux_cuda as backend;
#[cfg(all(feature = "native", target_os = "macos"))]
pub use flux_metal as backend;
#[cfg(feature = "native")]
pub use native::{COMPILED_BACKENDS, inspect_options};
pub use registry::Registration;

use flux_models::ple::PleStats;
use runtime::Job;

pub use runtime::{Events, Runtime};

#[derive(Debug, Default)]
pub struct Metrics {
    pub backend: &'static str,
    pub tokens: Vec<u32>,
    pub token_seconds: Vec<f64>,
    pub output_tokens: usize,
    pub queue_seconds: f64,
    pub prefill_seconds: f64,
    pub prefill_gpu_seconds: f64,
    pub first_token_seconds: f64,
    pub decode_seconds: f64,
    pub elapsed_seconds: f64,
    pub draft_seconds: f64,
    pub verify_seconds: f64,
    pub commit_seconds: f64,
    pub gpu_seconds: f64,
    pub drafted: usize,
    pub accepted: usize,
    pub rounds: usize,
    pub mtp_rounds: usize,
    pub plain_steps: usize,
    pub allocated_bytes: usize,
    pub resident_expert_layers: Option<usize>,
    pub ple: PleStats,
}

#[cfg(test)]
mod tests;
