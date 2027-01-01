use std::path::Path;

use anyhow::{Result, bail, ensure};
use flux_models::{Architecture, ple::PleStats};
use objc2::rc::autoreleasepool;

use crate::{
    DeviceInfo, DraftPlan, Forward, Gpu, Memory, Options, Output, Proposal, llama, qwen4, standard,
};

pub enum Model {
    Qwen4(Box<qwen4::Qwen4>),
    Llama(Box<llama::Llama>),
    Standard(Box<standard::Standard>),
}

pub enum Session {
    Qwen4(Box<qwen4::State>),
    Llama(llama::State),
    Standard(standard::State),
}

impl Session {
    pub fn len(&self) -> usize {
        match self {
            Self::Qwen4(state) => state.tokens.len(),
            Self::Llama(state) => state.len,
            Self::Standard(state) => state.kv.len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn private_bytes(&self) -> usize {
        match self {
            Self::Qwen4(state) => state.private_bytes(),
            Self::Llama(state) => state.private_bytes(),
            Self::Standard(state) => state.private_bytes(),
        }
    }
}

impl Model {
    pub fn vision_config(&self) -> Option<&flux_models::vision::VisionConfig> {
        match self {
            Self::Qwen4(model) => model.vision_config(),
            Self::Llama(_) | Self::Standard(_) => None,
        }
    }

    pub fn prepare_images(
        &mut self,
        session: &mut Session,
        images: &[flux_models::vision::Image],
        cache: bool,
        check: &impl Fn() -> Result<()>,
    ) -> Result<()> {
        match (self, session) {
            (Self::Qwen4(model), Session::Qwen4(state)) => {
                autoreleasepool(|_| model.prepare_images(state, images, cache, check))
            }
            _ => bail!("当前模型不支持图片输入"),
        }
    }

    pub fn load(root: &Path, options: Options) -> Result<Self> {
        let (architecture, options) = crate::BACKEND.prepare(root, options)?;
        ensure!(
            flux_models::gguf::resolve_gguf_path(root).is_none(),
            "Metal 需要 Safetensors 模型目录，GGUF 请使用 CUDA 后端"
        );
        ensure!(
            Memory::pressure_level()? == 1,
            "系统内存压力较高，已暂停加载模型"
        );
        autoreleasepool(|_| {
            let gpu = Gpu::new()?;
            let model = match architecture {
                Architecture::Llama => {
                    Self::Llama(Box::new(llama::Llama::load(root, gpu, options)?))
                }
                Architecture::Qwen4Moe => {
                    Self::Qwen4(Box::new(qwen4::Qwen4::load(root, gpu, options)?))
                }
                Architecture::Qwen2
                | Architecture::Qwen3
                | Architecture::Qwen3Moe
                | Architecture::Qwen35 => {
                    Self::Standard(Box::new(standard::Standard::load(root, gpu, options)?))
                }
            };
            ensure!(
                Memory::pressure_level()? == 1,
                "模型加载期间系统内存压力升高"
            );
            Ok(model)
        })
    }

    pub fn info(&self) -> DeviceInfo {
        match self {
            Self::Qwen4(model) => model.gpu.info(),
            Self::Llama(model) => model.gpu.info(),
            Self::Standard(model) => model.gpu.info(),
        }
    }

    pub fn resident_expert_layers(&self) -> Option<usize> {
        match self {
            Self::Qwen4(model) => Some(model.resident_expert_layers),
            Self::Llama(_) | Self::Standard(_) => None,
        }
    }

    pub fn kv_headroom(&self, allocated: usize) -> Result<usize> {
        let memory = Memory::read()?;
        ensure!(memory.pressure == 1, "系统内存压力较高，无法分配新缓存页");
        let wired_before = match self {
            Self::Qwen4(model) => model.wired_before,
            Self::Llama(_) | Self::Standard(_) => 0,
        };
        Ok(memory.mapped_headroom(allocated, wired_before))
    }

    pub fn balance_memory(
        &mut self,
        headroom: usize,
        remaining: usize,
        allow_growth: bool,
    ) -> Result<()> {
        if let Self::Qwen4(model) = self {
            autoreleasepool(|_| model.balance(headroom, remaining, allow_growth))?;
        }
        Ok(())
    }

    pub fn shed_under_pressure(&mut self, drop_layers: usize) -> Result<bool> {
        if let Self::Qwen4(model) = self {
            return autoreleasepool(|_| model.shed_under_pressure(drop_layers));
        }
        Ok(false)
    }

    pub fn options(&self) -> &Options {
        match self {
            Self::Qwen4(model) => &model.options,
            Self::Llama(model) => &model.options,
            Self::Standard(model) => &model.options,
        }
    }

    pub fn ple_stats(&self) -> PleStats {
        match self {
            Self::Qwen4(model) => model.storage.stats(),
            Self::Llama(_) | Self::Standard(_) => PleStats::default(),
        }
    }

    pub fn new_session(&self) -> Result<Session> {
        match self {
            Self::Qwen4(model) => Ok(Session::Qwen4(Box::new(model.session()?))),
            Self::Llama(_) => Ok(Session::Llama(llama::State::default())),
            Self::Standard(model) => Ok(Session::Standard(model.session()?)),
        }
    }

    pub fn fork(&self, session: &Session) -> Result<Session> {
        match (self, session) {
            (Self::Qwen4(model), Session::Qwen4(state)) => {
                Ok(Session::Qwen4(Box::new(state.fork(&model.gpu)?)))
            }
            (Self::Llama(_), Session::Llama(state)) => Ok(Session::Llama(state.clone())),
            (Self::Standard(model), Session::Standard(state)) => {
                Ok(Session::Standard(state.fork(&model.gpu)?))
            }
            _ => bail!("会话与模型架构不一致"),
        }
    }

    pub fn draft_width(&self) -> usize {
        match self {
            Self::Qwen4(model) => model.width(),
            Self::Llama(_) | Self::Standard(_) => 1,
        }
    }

    pub fn page_tokens(&self) -> usize {
        match self {
            Self::Qwen4(_) => qwen4::PAGE_TOKENS,
            Self::Llama(_) | Self::Standard(_) => llama::PAGE,
        }
    }

    pub fn session_base_bytes(&self) -> Option<usize> {
        match self {
            Self::Standard(model) => model.session_base_bytes(),
            Self::Llama(_) => Some(0),
            Self::Qwen4(model) => Some(model.session_base_bytes()),
        }
    }

    pub fn kv_page_bytes(&self) -> usize {
        match self {
            Self::Qwen4(model) => model.page_bytes(),
            Self::Llama(model) => model.page_bytes(),
            Self::Standard(model) => model.page_bytes(),
        }
    }

    pub fn forward(
        &mut self,
        session: &mut Session,
        tokens: &[u32],
        output: Output,
    ) -> Result<Forward> {
        autoreleasepool(|_| match (self, session) {
            (Self::Qwen4(model), Session::Qwen4(state)) => {
                model.forward(state, tokens, output, false, None)
            }
            (Self::Llama(model), Session::Llama(state)) => model.forward(state, tokens, output),
            (Self::Standard(model), Session::Standard(state)) => {
                model.forward(state, tokens, output)
            }
            _ => bail!("会话与模型架构不一致"),
        })
    }

    pub fn prefill(
        &mut self,
        session: &mut Session,
        tokens: &[u32],
        end: usize,
        output: Output,
    ) -> Result<Forward> {
        let start = session.len();
        ensure!(start < end && end <= tokens.len(), "无效的预填充范围");
        autoreleasepool(|_| match (self, session) {
            (Self::Standard(model), Session::Standard(state)) => {
                model.forward(state, &tokens[start..end], output)
            }
            (Self::Llama(model), Session::Llama(state)) => {
                model.forward(state, &tokens[start..end], output)
            }
            (Self::Qwen4(model), Session::Qwen4(state)) => {
                let current = &tokens[start..end];
                let next_end = (end + model.options.chunk_size).min(tokens.len());
                if next_end > end {
                    if state
                        .prefetch
                        .as_ref()
                        .is_none_or(|(ids, _)| ids != current)
                    {
                        let query = model
                            .storage
                            .prefetch(&state.tokens[start.saturating_sub(2)..], current)?;
                        state.prefetch = Some((current.to_vec(), query));
                    }
                    let next = &tokens[end..next_end];
                    let query = model
                        .storage
                        .prefetch(&tokens[end.saturating_sub(2)..end], next)?;
                    let result = model.forward(state, current, output, false, None)?;
                    state.prefetch = Some((next.to_vec(), query));
                    Ok(result)
                } else {
                    model.forward(state, current, output, false, None)
                }
            }
            _ => bail!("会话与模型架构不一致"),
        })
    }

    pub fn propose(
        &mut self,
        session: &mut Session,
        anchor: u32,
        sampling: &flux_core::Sampling,
        uniforms: &[f32],
        plan: impl Into<DraftPlan>,
    ) -> Result<Proposal> {
        let plan = plan.into();
        ensure!(
            plan.depth > 0 && plan.depth < self.draft_width(),
            "候选深度超出草稿块"
        );
        autoreleasepool(|_| match (self, session) {
            (Self::Qwen4(model), Session::Qwen4(state)) => {
                model.propose(state, anchor, sampling, uniforms, plan)
            }
            _ => bail!("当前会话没有可用的草稿模型"),
        })
    }

    pub fn verify(
        &mut self,
        session: &mut Session,
        tokens: &[u32],
        output: Output,
    ) -> Result<Forward> {
        ensure!(tokens.len() <= self.draft_width(), "候选块超过当前草稿宽度");
        let output = match output {
            Output::Last => Output::All,
            Output::None => bail!("验证块必须返回输出"),
            head => head,
        };
        autoreleasepool(|_| match (self, session) {
            (Self::Qwen4(model), Session::Qwen4(state)) => {
                model.forward(state, tokens, output, true, None)
            }
            _ => bail!("当前会话没有可验证的草稿"),
        })
    }

    pub fn commit(&mut self, session: &mut Session, accepted: usize) -> Result<f64> {
        autoreleasepool(|_| match (self, session) {
            (Self::Qwen4(model), Session::Qwen4(state)) => model.commit(state, accepted),
            _ => bail!("当前会话没有待提交的草稿"),
        })
    }

    pub fn verify_tree(
        &mut self,
        session: &mut Session,
        tokens: &[u32],
        parents: &[u8],
        output: Output,
    ) -> Result<Forward> {
        ensure!(
            !tokens.is_empty() && tokens.len() == parents.len() && parents[0] == 0,
            "无效的草稿树父指针"
        );
        let linear = parents
            .iter()
            .enumerate()
            .skip(1)
            .all(|(i, &p)| usize::from(p) + 1 == i);
        ensure!(linear, "Metal 后端暂不支持分支草稿树验证");
        self.verify(session, tokens, output)
    }

    pub fn commit_tree(&mut self, session: &mut Session, accepted_path: &[usize]) -> Result<f64> {
        ensure!(!accepted_path.is_empty(), "接受路径不能为空");
        let linear = accepted_path.iter().enumerate().all(|(i, &node)| node == i);
        ensure!(linear, "Metal 后端暂不支持分支草稿树提交");
        self.commit(session, accepted_path.len())
    }

    pub fn max_batch(&self) -> usize {
        1
    }

    pub fn supports_batched_mtp(&self) -> bool {
        false
    }

    pub fn speculate_batch_greedy(
        &mut self,
        _sessions: &mut [&mut Session],
        _anchors: &[u32],
        _masks: &[[u32; 2]],
        _allow_two: &[bool],
    ) -> Result<flux_models::execution::SpecBatchStep> {
        bail!("Metal 后端暂不启用批内 MTP 投机")
    }

    /// 预留与 CUDA 后端一致的并发批解码接口，Metal 端当前顺序推进各会话。
    pub fn forward_batch(
        &mut self,
        sessions: &mut [&mut Session],
        tokens: &[u32],
        outputs: &[Output],
    ) -> Result<(Vec<Forward>, f64)> {
        ensure!(
            !sessions.is_empty()
                && tokens.len() == sessions.len()
                && outputs.len() == sessions.len(),
            "并发解码批次参数长度不一致"
        );
        let mut results = Vec::with_capacity(sessions.len());
        let mut total_seconds = 0.0;
        for ((session, &token), &output) in sessions.iter_mut().zip(tokens).zip(outputs) {
            let out = self.forward(session, &[token], output)?;
            total_seconds += out.gpu_seconds;
            results.push(out);
        }
        Ok((results, total_seconds))
    }

    pub fn trace(&mut self, input: &Path, destination: &Path) -> Result<serde_json::Value> {
        ensure!(
            !destination.exists(),
            "记录文件已存在 {}",
            destination.display()
        );
        autoreleasepool(|_| match self {
            Self::Qwen4(model) => model.trace(input, destination),
            Self::Llama(_) | Self::Standard(_) => bail!("此架构没有逐层记录适配器"),
        })
    }

    pub fn profile(&mut self, tokens: &[u32]) -> Result<serde_json::Value> {
        autoreleasepool(|_| match self {
            Self::Qwen4(model) => model.profile(tokens),
            Self::Llama(_) | Self::Standard(_) => bail!("此架构没有分阶段计时适配器"),
        })
    }
}
