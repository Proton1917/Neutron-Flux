//! Static execution contract for the inference worker. Devices own their kernels,
//! buffers and session representation. No backend object crosses the job queue.
use std::path::Path;

use anyhow::{Result, bail};
use flux_core::Sampling;
use flux_models::{
    execution::{DraftPlan, Forward, Options, Output, Proposal, SpecBatchStep},
    ple::PleStats,
    vision::{Image, VisionConfig},
};

/// Per-worker limits. Requests include queued work, active jobs include prefill.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub requests: usize,
    /// Maximum active jobs. A backend may opt into a lower limit at load time.
    pub active: usize,
    /// Maximum cached prefixes. Zero disables storing snapshots.
    pub snapshots: usize,
}

impl Limits {
    pub(crate) fn active_for_budget(self, available: usize, base: usize, page: usize) -> usize {
        // Allow one request to reach normal admission and its detailed memory error.
        available
            .checked_div(base.saturating_add(page))
            .unwrap_or(self.active)
            .clamp(1, self.active)
    }
}

/// A snapshot taken after model loading, before any request is accepted.
/// Page storage is a logical capacity. It is allocated as requests grow.
#[derive(Debug, Clone, Copy)]
pub struct MemoryBudget {
    pub recommended_bytes: usize,
    pub allocated_bytes: usize,
    pub ple_cache_bytes: usize,
    pub session_base_bytes: Option<usize>,
    pub kv: flux_models::backend::KvLayout,
    pub context_kv_bytes: usize,
    /// Only recorded when the backend opts into load-time sizing.
    pub admission_bytes: Option<usize>,
    pub active_limit: usize,
}

/// Length counts committed tokens. Shared KV pages are excluded from private bytes.
pub trait SessionState {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn private_bytes(&self) -> usize;
}

/// Memory readings are in bytes. Fixed-residency devices skip all pressure
/// polling and weight rebalancing, including in the single-token loop.
pub trait MemoryPolicy {
    const MANAGES_RESIDENCY: bool = false;

    fn recommended_bytes(&self) -> usize;
    fn allocated_bytes(&self) -> usize;
    fn headroom(&self) -> Result<usize>;

    /// Fixed device bytes per fresh session, excluding KV pages. Reporting this
    /// opts into sizing the worker once after load. None keeps the static limit.
    fn session_base_bytes(&self) -> Option<usize> {
        None
    }

    /// How far a KV append may write back into the committed prefix, in tokens.
    /// A fork must also copy any shared pages containing those positions.
    fn kv_write_lookback(&self) -> usize {
        0
    }

    /// Headroom for KV growth may need to account for mapped, nonresident weights.
    fn kv_headroom(&self, _allocated: usize) -> Result<usize> {
        self.headroom()
    }

    fn under_pressure(&self) -> Result<bool> {
        Ok(false)
    }

    fn shed_under_pressure(&mut self, _layers: usize) -> Result<()> {
        Ok(())
    }

    fn balance_memory(&mut self, _free: usize, _needed: usize, _grow: bool) -> Result<()> {
        Ok(())
    }
}

/// A model owned by one inference thread. Implementations may use non-Send
/// handles. Plain text, single-stream decoding is the baseline. Override optional
/// operations together with the corresponding width, batch or vision capability.
pub trait Backend: MemoryPolicy + Sized + 'static {
    type Session: SessionState;
    const LIMITS: Limits;
    /// Used only by profiling reports for device-specific allocation counters.
    const NAME: &'static str = "device";
    /// Prefill can return the last row's masked greedy token directly.
    const GREEDY_PREFILL: bool = false;

    /// Resolve options against the checkpoint and backend before allocating.
    fn load(root: &Path, options: Options) -> Result<Self>;
    fn options(&self) -> &Options;
    /// Nonzero, stable for the lifetime of this model.
    fn page_tokens(&self) -> usize;
    fn kv_page_bytes(&self) -> usize;
    fn new_session(&self) -> Result<Self::Session>;
    fn fork(&self, source: &Self::Session) -> Result<Self::Session>;

    /// Advance from session.len() to end (exclusive); the remaining prompt
    /// is available for prefetch. Return the requested output rows.
    fn prefill(
        &mut self,
        session: &mut Self::Session,
        tokens: &[u32],
        end: usize,
        output: Output,
    ) -> Result<Forward>;
    fn forward(
        &mut self,
        session: &mut Self::Session,
        tokens: &[u32],
        output: Output,
    ) -> Result<Forward>;

    fn vision_config(&self) -> Option<&VisionConfig> {
        None
    }
    fn prepare_images(
        &mut self,
        _session: &mut Self::Session,
        _images: &[Image],
        _cache: bool,
        _check: &impl Fn() -> Result<()>,
    ) -> Result<()> {
        bail!("当前后端不支持图像输入")
    }

    /// Maximum verification block size including the anchor. One disables drafts.
    fn draft_width(&self) -> usize {
        1
    }
    /// Optional fixed draft count for single-stream greedy MTP. The runtime
    /// still bounds it by the verification width and remaining token budget.
    fn fixed_greedy_mtp_depth(&self) -> Option<usize> {
        None
    }
    fn propose(
        &mut self,
        _session: &mut Self::Session,
        _anchor: u32,
        _sampling: &Sampling,
        _uniforms: &[f32],
        _plan: DraftPlan,
    ) -> Result<Proposal> {
        bail!("当前后端不支持草稿生成")
    }
    /// Return one prediction per token, including the anchor. The worker
    /// commits the retained prefix before advancing the same session.
    fn verify(
        &mut self,
        _session: &mut Self::Session,
        _tokens: &[u32],
        _output: Output,
    ) -> Result<Forward> {
        bail!("当前后端不支持草稿验证")
    }
    /// Retain the accepted prefix of the last verification. Return device seconds.
    fn commit(&mut self, _session: &mut Self::Session, _accepted: usize) -> Result<f64> {
        bail!("当前后端不支持草稿提交")
    }
    fn verify_tree(
        &mut self,
        _session: &mut Self::Session,
        _tokens: &[u32],
        _parents: &[u8],
        _output: Output,
    ) -> Result<Forward> {
        bail!("当前后端不支持草稿树验证")
    }
    fn commit_tree(&mut self, _session: &mut Self::Session, _path: &[usize]) -> Result<f64> {
        bail!("当前后端不支持草稿树提交")
    }

    fn max_batch(&self) -> usize {
        1
    }
    /// Return one result per session, in input order, and total device seconds.
    fn forward_batch(
        &mut self,
        _sessions: &mut [&mut Self::Session],
        _tokens: &[u32],
        _outputs: &[Output],
    ) -> Result<(Vec<Forward>, f64)> {
        bail!("当前后端不支持批量解码")
    }
    fn supports_batched_mtp(&self) -> bool {
        false
    }
    /// Number of sessions that can be proposed and verified together.
    fn max_spec_batch(&self) -> usize {
        if self.supports_batched_mtp() {
            self.max_batch()
        } else {
            0
        }
    }
    fn speculate_batch_greedy(
        &mut self,
        _sessions: &mut [&mut Self::Session],
        _anchors: &[u32],
        _masks: &[[u32; 2]],
        _allow_two: &[bool],
    ) -> Result<SpecBatchStep> {
        bail!("当前后端不支持批内 MTP")
    }

    fn resident_expert_layers(&self) -> Option<usize> {
        None
    }
    fn ple_stats(&self) -> PleStats {
        PleStats::default()
    }
}
