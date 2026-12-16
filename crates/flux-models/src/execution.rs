use crate::{
    ModelInfo,
    ple::{DEFAULT_PLE_CACHE_BYTES, PleMode},
};
use anyhow::{Result, ensure};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeMode {
    Plain,
    Mtp,
    Dflash2,
    Auto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvFormat {
    Bf16,
    Int8,
    Fp8,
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
            ple_mode: if cfg!(target_os = "macos") {
                PleMode::Direct
            } else {
                PleMode::Mmap
            },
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

    pub fn resolve(mut self, root: &Path, info: &ModelInfo) -> Result<Self> {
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
        if info.architecture.is_standard() {
            if info.supports_mtp() && cfg!(target_os = "linux") {
                ensure!(
                    matches!(
                        self.decode,
                        DecodeMode::Auto | DecodeMode::Plain | DecodeMode::Mtp
                    ) && self.draft.is_none(),
                    "此架构支持 plain 或内置 MTP 解码"
                );
                if self.decode == DecodeMode::Auto {
                    self.decode = DecodeMode::Mtp;
                }
            } else {
                ensure!(
                    matches!(self.decode, DecodeMode::Auto | DecodeMode::Plain)
                        && self.draft.is_none(),
                    "此标准 Transformer 后端只支持普通解码"
                );
                self.decode = DecodeMode::Plain;
            }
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

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RankedToken {
    pub score: f32,
    pub id: u32,
}

pub struct Forward {
    pub logits: Vec<Vec<f32>>,
    pub ranked: Vec<Vec<RankedToken>>,
    pub greedy: Vec<u32>,
    pub gpu_seconds: f64,
}

pub type SpecBatchStep = (Vec<(Option<u32>, Forward)>, f64);

pub struct Proposal {
    pub tokens: Vec<u32>,
    /// 空表示线性链；非空时长度与 tokens 相同，parents[i] 为该节点在 [anchor, tokens...] 中的父节点下标（0 <= parents[i] <= i）。
    pub parents: Vec<u8>,
    pub distributions: Vec<Vec<(u32, f32)>>,
    pub gpu_seconds: f64,
}

#[derive(Clone, Copy)]
pub struct DraftPlan {
    pub depth: usize,
    pub high_acceptance: bool,
}

impl From<usize> for DraftPlan {
    fn from(depth: usize) -> Self {
        Self {
            depth,
            high_acceptance: false,
        }
    }
}
