pub mod memory;
pub mod ple;
mod prompt;

pub use prompt::{continuation, prefix};

use flux_core::Usage;
use flux_runtime::Metrics;
use serde_json::{Value, json};

pub fn summary(m: &Metrics, usage: &Usage) -> Value {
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
        "input":usage.prompt_tokens,"cached":usage.cached_tokens,"output":m.output_tokens,
        "prefill_s":m.prefill_seconds,"ttft_s":m.first_token_seconds,
        "prefill_tps":(new_input>0 && m.prefill_seconds>0.0).then(|| new_input as f64/m.prefill_seconds),
        "decode_tps":(duration>0.0).then(|| (m.output_tokens-1) as f64/duration),
        "total_s":m.elapsed_seconds,"gpu_s":m.gpu_seconds,"metal_bytes":m.allocated_bytes,
        "p95_token_ms":intervals.get((intervals.len()*95).div_ceil(100).saturating_sub(1)),
        "tokens_per_round": (m.rounds>0).then(|| 1.0 + m.accepted as f64 / m.rounds as f64),
        "drafted":m.drafted,"accepted":m.accepted,"rounds":m.rounds,
        "draft_s":m.draft_seconds,"verify_s":m.verify_seconds,"commit_s":m.commit_seconds,
        "ple_worker_s_total":m.ple.worker_time.as_secs_f64(),"ple_rows_total":m.ple.requested_rows,
        "ple_cache_hits_total":m.ple.cache_hit_rows
    })
}
