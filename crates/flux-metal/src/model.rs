use std::path::{Path, PathBuf};

use anyhow::{Result, bail, ensure};
use flux_models::{
    Architecture, ModelInfo,
    ple::{DEFAULT_PLE_CACHE_BYTES, PleMode, PleStats},
};
use objc2::rc::autoreleasepool;

use crate::{DeviceInfo, Gpu, KvFormat, Memory, llama, qwen4};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeMode {
    Plain,
    Mtp,
    Dflash2,
    Auto,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub context_length: usize,
    pub chunk_size: usize,
    pub kv: KvFormat,
    pub ple_mode: PleMode,
    pub ple_cache_bytes: usize,
    pub decode: DecodeMode,
    pub draft: Option<PathBuf>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            context_length: 0,
            chunk_size: 1024,
            kv: KvFormat::Bf16,
            ple_mode: PleMode::Direct,
            ple_cache_bytes: DEFAULT_PLE_CACHE_BYTES,
            decode: DecodeMode::Plain,
            draft: None,
        }
    }
}

impl Options {
    pub fn draft_path(&self, root: &Path) -> Result<PathBuf> {
        match &self.draft {
            Some(path) => Ok(path.clone()),
            None => Ok(root.canonicalize()?.with_file_name("Dflash2")),
        }
    }

    fn resolve(mut self, root: &Path, info: &ModelInfo) -> Result<Self> {
        let max = info.text.max_position_embeddings;
        if self.context_length == 0 {
            self.context_length = max.min(256 * 1024);
        }
        ensure!(
            (2..=max).contains(&self.context_length),
            "上下文长度须在 2 到 {max} 之间"
        );
        ensure!(
            (1..=4096).contains(&self.chunk_size),
            "分块长度须在 1 到 4096 之间"
        );
        self.chunk_size = self.chunk_size.min(self.context_length);
        if info.architecture == Architecture::Llama {
            ensure!(
                matches!(self.decode, DecodeMode::Auto | DecodeMode::Plain) && self.draft.is_none(),
                "此 Llama 后端只支持普通解码"
            );
            self.decode = DecodeMode::Plain;
            self.ple_cache_bytes = 0;
            return Ok(self);
        }
        if self.decode == DecodeMode::Auto && self.draft.is_none() && info.supports_mtp() {
            self.decode = DecodeMode::Mtp;
        } else if matches!(self.decode, DecodeMode::Auto | DecodeMode::Dflash2) {
            let path = self.draft_path(root)?;
            if self.decode == DecodeMode::Auto
                && self.draft.is_none()
                && !path.join("config.json").is_file()
            {
                self.decode = DecodeMode::Plain;
            } else {
                self.draft = Some(path);
            }
        }
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    None,
    Last,
    All,
    Greedy([u32; 2]),
    TopK { k: usize, mask: [u32; 2] },
}

pub struct Forward {
    pub logits: Vec<Vec<f32>>,
    pub greedy: Vec<u32>,
    pub top_k: Vec<Vec<(u32, f32)>>,
    pub gpu_seconds: f64,
}

pub struct Proposal {
    pub tokens: Vec<u32>,
    pub distributions: Vec<Vec<(u32, f32)>>,
    pub gpu_seconds: f64,
}

#[derive(Clone, Copy)]
pub struct DraftPlan {
    pub depth: usize,
    pub high_acceptance: bool,
    pub top_k: usize,
    pub top_p: f32,
    pub mask: [u32; 2],
}

impl From<usize> for DraftPlan {
    fn from(depth: usize) -> Self {
        Self {
            depth,
            high_acceptance: false,
            top_k: 0,
            top_p: 1.0,
            mask: [u32::MAX; 2],
        }
    }
}

pub enum Model {
    Qwen4(Box<qwen4::Qwen4>),
    Llama(Box<llama::Llama>),
}

pub enum Session {
    Qwen4(Box<qwen4::State>),
    Llama(llama::State),
}

impl Session {
    pub fn len(&self) -> usize {
        match self {
            Self::Qwen4(state) => state.tokens.len(),
            Self::Llama(state) => state.len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn private_bytes(&self) -> usize {
        match self {
            Self::Qwen4(state) => state.private_bytes(),
            Self::Llama(state) => state.private_bytes(),
        }
    }
}

impl Model {
    pub fn vision_config(&self) -> Option<&flux_models::vision::VisionConfig> {
        match self {
            Self::Qwen4(model) => model.vision_config(),
            Self::Llama(_) => None,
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
        let info = ModelInfo::open(root)?;
        let options = options.resolve(root, &info)?;
        ensure!(
            Memory::pressure_level()? == 1,
            "系统内存压力较高，已暂停加载模型"
        );
        autoreleasepool(|_| {
            let gpu = Gpu::new()?;
            let model = match info.architecture {
                Architecture::Llama => {
                    Self::Llama(Box::new(llama::Llama::load(root, gpu, options)?))
                }
                Architecture::Qwen4Moe => {
                    Self::Qwen4(Box::new(qwen4::Qwen4::load(root, gpu, options)?))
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
        }
    }

    pub fn resident_expert_layers(&self) -> Option<usize> {
        match self {
            Self::Qwen4(model) => Some(model.resident_expert_layers),
            Self::Llama(_) => None,
        }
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
        }
    }

    pub fn ple_stats(&self) -> PleStats {
        match self {
            Self::Qwen4(model) => model.storage.stats(),
            Self::Llama(_) => PleStats::default(),
        }
    }

    pub fn new_session(&self) -> Result<Session> {
        match self {
            Self::Qwen4(model) => Ok(Session::Qwen4(Box::new(model.session()?))),
            Self::Llama(_) => Ok(Session::Llama(llama::State::default())),
        }
    }

    pub fn fork(&self, session: &Session) -> Result<Session> {
        match (self, session) {
            (Self::Qwen4(model), Session::Qwen4(state)) => {
                Ok(Session::Qwen4(Box::new(state.fork(&model.gpu)?)))
            }
            (Self::Llama(_), Session::Llama(state)) => Ok(Session::Llama(state.clone())),
            _ => bail!("会话与模型架构不一致"),
        }
    }

    pub fn draft_width(&self) -> usize {
        match self {
            Self::Qwen4(model) => model.width(),
            Self::Llama(_) => 1,
        }
    }

    pub fn page_tokens(&self) -> usize {
        match self {
            Self::Qwen4(_) => qwen4::PAGE_TOKENS,
            Self::Llama(_) => llama::PAGE,
        }
    }

    pub fn kv_page_bytes(&self) -> usize {
        match self {
            Self::Qwen4(model) => model.page_bytes(),
            Self::Llama(model) => model.page_bytes(),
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
        temperature: f32,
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
                model.propose(state, anchor, temperature, uniforms, plan)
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
        ensure!(output != Output::None, "验证块必须返回输出");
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

    pub fn trace(&mut self, input: &Path, destination: &Path) -> Result<serde_json::Value> {
        ensure!(
            !destination.exists(),
            "记录文件已存在 {}",
            destination.display()
        );
        autoreleasepool(|_| match self {
            Self::Qwen4(model) => model.trace(input, destination),
            Self::Llama(_) => bail!("此架构没有逐层记录适配器"),
        })
    }

    pub fn profile(&mut self, tokens: &[u32]) -> Result<serde_json::Value> {
        autoreleasepool(|_| match self {
            Self::Qwen4(model) => model.profile(tokens),
            Self::Llama(_) => bail!("此架构没有分阶段计时适配器"),
        })
    }
}
