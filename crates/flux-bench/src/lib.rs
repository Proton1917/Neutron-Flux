mod full;
#[cfg(target_os = "linux")]
#[path = "cuda_memory.rs"]
pub mod memory;
#[cfg(target_os = "macos")]
pub mod memory;
#[cfg(target_os = "macos")]
pub mod ple;
mod prompt;

pub use full::full;
pub use prompt::{continuation, prefix};

#[cfg(target_os = "macos")]
use anyhow::Result;
use flux_core::Usage;
#[cfg(target_os = "macos")]
use flux_metal::Gpu;
#[cfg(target_os = "macos")]
use flux_models::{Architecture, ModelInfo, tokenizer::Tokenizer};
use flux_runtime::{Metrics, Runtime};
use serde_json::{Value, json};
#[cfg(target_os = "macos")]
use std::path::Path;

#[cfg(target_os = "macos")]
pub fn components(root: &Path, ple_only: bool) -> Result<Value> {
    match ModelInfo::open(root)?.architecture {
        Architecture::Llama
        | Architecture::Qwen2
        | Architecture::Qwen3
        | Architecture::Qwen3Moe
        | Architecture::Qwen35 => {
            anyhow::bail!("此模型不支持这些单层测试，请使用 corpus、prefix 或 full")
        }
        Architecture::Qwen4Moe => {
            let model = flux_models::qwen4::Model::open(root)?;
            let tokenizer = Tokenizer::open(root)?;
            if ple_only {
                ple::bench(&model, &tokenizer)
            } else {
                let text = include_str!("../../flux-runtime/src/cache.rs");
                Gpu::new()?.benchmark(&model, &tokenizer.encode_ordinary(text))
            }
        }
    }
}

pub fn memory_budget(runtime: &Runtime) -> Value {
    let b = runtime.memory_budget();
    json!({
        "recommended_bytes": b.recommended_bytes,
        "allocated_bytes": b.allocated_bytes,
        "ple_cache_bytes": b.ple_cache_bytes,
        "session_base_bytes": b.session_base_bytes,
        "page_tokens": b.kv.page_tokens,
        "page_bytes": b.kv.page_bytes,
        "context_kv_bytes": b.context_kv_bytes,
        "admission_bytes": b.admission_bytes,
        "active_limit": b.active_limit,
    })
}

pub fn summary(m: &Metrics, usage: &Usage) -> Value {
    let device_bytes = format!("{}_bytes", m.backend);
    let new_input = usage.prompt_tokens - usage.cached_tokens;
    let duration = if m.output_tokens > 1 {
        m.token_seconds[m.output_tokens - 1] - m.token_seconds[0]
    } else {
        0.0
    };
    let mut intervals: Vec<_> = m.token_seconds[..m.output_tokens]
        .windows(2)
        .map(|pair| 1000.0 * (pair[1] - pair[0]))
        .collect();
    intervals.sort_by(f64::total_cmp);
    json!({
        "backend":m.backend,"input":usage.prompt_tokens,"cached":usage.cached_tokens,"output":m.output_tokens,
        "prefill_s":m.prefill_seconds,"ttft_s":m.first_token_seconds,
        "prefill_tps":(new_input>0 && m.prefill_seconds>0.0).then(|| new_input as f64/m.prefill_seconds),
        "decode_tps":(duration>0.0).then(|| (m.output_tokens-1) as f64/duration),
        "total_s":m.elapsed_seconds,"gpu_s":m.gpu_seconds,(device_bytes):m.allocated_bytes,
        "prefill_gpu_s":m.prefill_gpu_seconds,"decode_gpu_s":m.gpu_seconds-m.prefill_gpu_seconds,
        "resident_expert_layers": m.resident_expert_layers, "plain_steps": m.plain_steps,
        "p95_token_ms":intervals.get((intervals.len()*95).div_ceil(100).saturating_sub(1)),
        "max_token_ms":intervals.last(),
        "tokens_per_round": (m.rounds>0).then(|| 1.0 + m.accepted as f64 / m.rounds as f64),
        "drafted":m.drafted,"accepted":m.accepted,"rounds":m.rounds,
        "mtp_rounds":m.mtp_rounds,"dflash2_rounds":m.rounds-m.mtp_rounds,
        "draft_s":m.draft_seconds,"verify_s":m.verify_seconds,"commit_s":m.commit_seconds,
        "ple_worker_s_total":m.ple.worker_time.as_secs_f64(),"ple_rows_total":m.ple.requested_rows,
        "ple_cache_hits_total":m.ple.cache_hit_rows
    })
}
