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
    pub fn resolve(mut self, root: &Path) -> Result<Self> {
        let info = ModelInfo::open(root)?;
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
            let path = match self.draft.take() {
                Some(path) => path,
                None => root.canonicalize()?.with_file_name("Dflash2"),
            };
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
}

pub struct Forward {
    pub logits: Vec<Vec<f32>>,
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
        let options = options.resolve(root)?;
        let arch = ModelInfo::open(root)?.architecture;
        let memory = Memory::read()?;
        ensure!(memory.pressure == 1, "系统内存压力较高，已暂停加载模型");
        autoreleasepool(|_| {
            let gpu = Gpu::new()?;
            let model = match arch {
                Architecture::Qwen4Moe => {
                    Self::Qwen4(Box::new(qwen4::Qwen4::load(root, gpu, options)?))
                }
            };
            let planned = model.info().allocated_bytes;
            ensure!(
                planned <= memory.headroom(),
                "模型计划分配 {:.2} GiB，当前估算的低压力余量为 {:.2} GiB",
                planned as f64 / 1073741824.0,
                memory.headroom() as f64 / 1073741824.0
            );
            Ok(model)
        })
    }

    pub fn info(&self) -> DeviceInfo {
        match self {
            Self::Qwen4(model) => model.gpu.info(),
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

    pub fn propose(
        &mut self,
        session: &mut Session,
        anchor: u32,
        temperature: f32,
        uniforms: &[f32],
    ) -> Result<Proposal> {
        autoreleasepool(|_| match (self, session) {
            (Self::Qwen4(model), Session::Qwen4(state)) => {
                model.propose(state, anchor, temperature, uniforms)
            }
        })
    }

    pub fn verify(&mut self, session: &mut Session, tokens: &[u32]) -> Result<Forward> {
        ensure!(tokens.len() <= self.draft_width(), "候选块超过当前草稿宽度");
        autoreleasepool(|_| match (self, session) {
            (Self::Qwen4(model), Session::Qwen4(state)) => {
                model.forward(state, tokens, Output::All, true, None)
            }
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
}
