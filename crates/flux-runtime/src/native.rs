//! Adapt the existing native APIs without changing their public methods.
use std::path::Path;

use anyhow::Result;
use flux_core::Sampling;
use flux_models::{
    execution::{DraftPlan, Forward, Options, Output, Proposal, SpecBatchStep},
    ple::PleStats,
    vision::{Image, VisionConfig},
};

use crate::backend::{Memory, Model, Session};
use crate::executor::{Backend, Limits, MemoryPolicy, SessionState};

/// The platform adapter is the first entry for backwards compatibility.
/// Further adapters can register independent worker types on the same target.
pub static COMPILED_BACKENDS: &[crate::Registration] = &[crate::Registration::new::<Model>(
    &crate::backend::BACKEND,
    crate::backend::devices,
    inspect_options,
    crate::backend::kv_layout,
)];

/// Inspect the checkpoint with the native loader's option and layout rules.
/// This does not create a model, a device context or a session.
pub fn inspect_options(
    root: &Path,
    info: &flux_models::ModelInfo,
    inventory: &mut flux_models::Inventory,
    options: Options,
) -> Result<Options> {
    let resolved = inventory.resolve_for(
        root,
        info,
        options,
        &crate::backend::BACKEND,
        crate::backend::KIND,
    )?;
    #[cfg(target_os = "macos")]
    let resolved = {
        let mut checked = resolved;
        crate::backend::check_layout(root, info, inventory, &mut checked)?;
        checked
    };
    Ok(resolved)
}

impl SessionState for Session {
    fn len(&self) -> usize {
        Session::len(self)
    }
    fn private_bytes(&self) -> usize {
        Session::private_bytes(self)
    }
}

impl MemoryPolicy for Model {
    fn recommended_bytes(&self) -> usize {
        self.info().recommended_bytes as usize
    }
    fn allocated_bytes(&self) -> usize {
        self.info().allocated_bytes
    }
    fn headroom(&self) -> Result<usize> {
        Ok(Memory::read()?.headroom())
    }

    #[cfg(target_os = "linux")]
    fn session_base_bytes(&self) -> Option<usize> {
        Some(Model::session_base_bytes(self))
    }

    fn kv_write_lookback(&self) -> usize {
        // The native MTP layer's KV positions lag the trunk by one token.
        usize::from(Model::options(self).decode == flux_models::execution::DecodeMode::Mtp)
    }

    #[cfg(target_os = "macos")]
    fn session_base_bytes(&self) -> Option<usize> {
        Model::session_base_bytes(self)
    }

    #[cfg(target_os = "macos")]
    const MANAGES_RESIDENCY: bool = true;

    #[cfg(target_os = "macos")]
    fn kv_headroom(&self, allocated: usize) -> Result<usize> {
        let memory = Memory::read()?;
        anyhow::ensure!(memory.pressure == 1, "系统内存压力较高，无法分配新缓存页");
        // Metal may release mapped pages while idle. Budget for their return.
        Ok(memory
            .headroom()
            .saturating_sub(allocated.saturating_sub(memory.wired)))
    }

    #[cfg(target_os = "macos")]
    fn under_pressure(&self) -> Result<bool> {
        Ok(Memory::pressure_level()? != 1)
    }

    #[cfg(target_os = "macos")]
    fn shed_under_pressure(&mut self, layers: usize) -> Result<()> {
        Model::shed_under_pressure(self, layers).map(|_| ())
    }

    #[cfg(target_os = "macos")]
    fn balance_memory(&mut self, free: usize, needed: usize, grow: bool) -> Result<()> {
        Model::balance_memory(self, free, needed, grow)
    }
}

impl Backend for Model {
    type Session = Session;
    const NAME: &'static str = crate::backend::BACKEND.name;

    #[cfg(target_os = "linux")]
    const GREEDY_PREFILL: bool = true;

    #[cfg(target_os = "linux")]
    const LIMITS: Limits = Limits {
        requests: 512,
        active: 256,
        snapshots: 64,
    };
    #[cfg(target_os = "macos")]
    const LIMITS: Limits = Limits {
        requests: 32,
        active: 4,
        snapshots: 8,
    };

    fn load(root: &Path, options: Options) -> Result<Self> {
        Model::load(root, options)
    }
    fn options(&self) -> &Options {
        Model::options(self)
    }
    fn page_tokens(&self) -> usize {
        Model::page_tokens(self)
    }
    fn kv_page_bytes(&self) -> usize {
        Model::kv_page_bytes(self)
    }
    fn new_session(&self) -> Result<Session> {
        Model::new_session(self)
    }
    fn fork(&self, source: &Session) -> Result<Session> {
        Model::fork(self, source)
    }

    fn prefill(
        &mut self,
        session: &mut Session,
        tokens: &[u32],
        end: usize,
        output: Output,
    ) -> Result<Forward> {
        Model::prefill(self, session, tokens, end, output)
    }
    fn forward(
        &mut self,
        session: &mut Session,
        tokens: &[u32],
        output: Output,
    ) -> Result<Forward> {
        Model::forward(self, session, tokens, output)
    }

    fn vision_config(&self) -> Option<&VisionConfig> {
        Model::vision_config(self)
    }
    fn prepare_images(
        &mut self,
        session: &mut Session,
        images: &[Image],
        cache: bool,
        check: &impl Fn() -> Result<()>,
    ) -> Result<()> {
        Model::prepare_images(self, session, images, cache, check)
    }
    fn draft_width(&self) -> usize {
        Model::draft_width(self)
    }
    #[cfg(target_os = "linux")]
    fn fixed_greedy_mtp_depth(&self) -> Option<usize> {
        match self {
            Model::Standard(model) => model.fixed_greedy_mtp_depth(),
            Model::Qwen4(_) => None,
        }
    }
    fn propose(
        &mut self,
        session: &mut Session,
        anchor: u32,
        sampling: &Sampling,
        uniforms: &[f32],
        plan: DraftPlan,
    ) -> Result<Proposal> {
        Model::propose(self, session, anchor, sampling, uniforms, plan)
    }
    fn verify(&mut self, session: &mut Session, tokens: &[u32], output: Output) -> Result<Forward> {
        Model::verify(self, session, tokens, output)
    }
    fn commit(&mut self, session: &mut Session, accepted: usize) -> Result<f64> {
        Model::commit(self, session, accepted)
    }
    fn verify_tree(
        &mut self,
        session: &mut Session,
        tokens: &[u32],
        parents: &[u8],
        output: Output,
    ) -> Result<Forward> {
        Model::verify_tree(self, session, tokens, parents, output)
    }
    fn commit_tree(&mut self, session: &mut Session, path: &[usize]) -> Result<f64> {
        Model::commit_tree(self, session, path)
    }

    fn max_batch(&self) -> usize {
        Model::max_batch(self)
    }
    fn forward_batch(
        &mut self,
        sessions: &mut [&mut Session],
        tokens: &[u32],
        outputs: &[Output],
    ) -> Result<(Vec<Forward>, f64)> {
        Model::forward_batch(self, sessions, tokens, outputs)
    }
    fn supports_batched_mtp(&self) -> bool {
        Model::supports_batched_mtp(self)
    }
    #[cfg(target_os = "linux")]
    fn max_spec_batch(&self) -> usize {
        Model::max_spec_batch(self)
    }
    fn speculate_batch_greedy(
        &mut self,
        sessions: &mut [&mut Session],
        anchors: &[u32],
        masks: &[[u32; 2]],
        allow_two: &[bool],
    ) -> Result<SpecBatchStep> {
        Model::speculate_batch_greedy(self, sessions, anchors, masks, allow_two)
    }

    fn resident_expert_layers(&self) -> Option<usize> {
        Model::resident_expert_layers(self)
    }
    fn ple_stats(&self) -> PleStats {
        Model::ple_stats(self)
    }
}
