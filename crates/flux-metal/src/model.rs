use std::path::{Path, PathBuf};

use anyhow::{Result, ensure};
use flux_models::{
    Architecture, ModelInfo,
    ple::{DEFAULT_PLE_CACHE_BYTES, PleMode, PleStats},
};
use objc2::rc::autoreleasepool;

use crate::{DeviceInfo, Gpu, KvFormat, Memory, qwen4};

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
            chunk_size: 512,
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
        if matches!(self.decode, DecodeMode::Auto | DecodeMode::Dflash2) {
            let path = self.draft_path(root)?;
            if self.decode == DecodeMode::Auto && !path.join("config.json").is_file() {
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
}

pub struct Forward {
    pub logits: Vec<Vec<f32>>,
    pub greedy: Vec<u32>,
    pub gpu_seconds: f64,
}

pub struct Proposal {
    pub tokens: Vec<u32>,
    pub distributions: Vec<Vec<(u32, f32)>>,
    pub gpu_seconds: f64,
}

pub enum Model {
    Qwen4(Box<qwen4::Qwen4>),
}

pub enum Session {
    Qwen4(Box<qwen4::State>),
}

impl Session {
    pub fn len(&self) -> usize {
        match self {
            Self::Qwen4(state) => state.tokens.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn private_bytes(&self) -> usize {
        match self {
            Self::Qwen4(state) => state.private_bytes(),
        }
    }
}

impl Model {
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
        }
    }

    pub fn resident_expert_layers(&self) -> Option<usize> {
        match self {
            Self::Qwen4(model) => Some(model.resident_expert_layers),
        }
    }

    pub fn options(&self) -> &Options {
        match self {
            Self::Qwen4(model) => &model.options,
        }
    }

    pub fn ple_stats(&self) -> PleStats {
        match self {
            Self::Qwen4(model) => model.storage.stats(),
        }
    }

    pub fn new_session(&self) -> Result<Session> {
        match self {
            Self::Qwen4(model) => Ok(Session::Qwen4(Box::new(model.session()?))),
        }
    }

    pub fn fork(&self, session: &Session) -> Result<Session> {
        match (self, session) {
            (Self::Qwen4(model), Session::Qwen4(state)) => {
                Ok(Session::Qwen4(Box::new(state.fork(&model.gpu)?)))
            }
        }
    }

    pub fn draft_width(&self) -> usize {
        match self {
            Self::Qwen4(model) => model.width(),
        }
    }

    pub fn page_tokens(&self) -> usize {
        match self {
            Self::Qwen4(_) => qwen4::PAGE_TOKENS,
        }
    }

    pub fn kv_page_bytes(&self) -> usize {
        match self {
            Self::Qwen4(model) => model.page_bytes(),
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
        })
    }

    pub fn propose(
        &mut self,
        session: &mut Session,
        anchor: u32,
        temperature: f32,
        uniforms: &[f32],
        depth: usize,
    ) -> Result<Proposal> {
        ensure!(
            depth > 0 && depth < self.draft_width(),
            "候选深度超出草稿块"
        );
        autoreleasepool(|_| match (self, session) {
            (Self::Qwen4(model), Session::Qwen4(state)) => {
                model.propose(state, anchor, temperature, uniforms, depth)
            }
        })
    }

    pub fn verify(
        &mut self,
        session: &mut Session,
        tokens: &[u32],
        mask: Option<[u32; 2]>,
    ) -> Result<Forward> {
        ensure!(tokens.len() <= self.draft_width(), "候选块超过当前草稿宽度");
        autoreleasepool(|_| match (self, session) {
            (Self::Qwen4(model), Session::Qwen4(state)) => model.forward(
                state,
                tokens,
                mask.map_or(Output::All, Output::Greedy),
                true,
                None,
            ),
        })
    }

    pub fn commit(&mut self, session: &mut Session, accepted: usize) -> Result<f64> {
        autoreleasepool(|_| match (self, session) {
            (Self::Qwen4(model), Session::Qwen4(state)) => model.commit(state, accepted),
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
        })
    }

    pub fn profile(&mut self, tokens: &[u32]) -> Result<serde_json::Value> {
        autoreleasepool(|_| match self {
            Self::Qwen4(model) => model.profile(tokens),
        })
    }
}
