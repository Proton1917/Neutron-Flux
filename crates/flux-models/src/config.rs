use std::{fs, path::Path};

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

use crate::{Inventory, WeightStats};

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Architecture {
    Qwen4Moe,
    Llama,
    Qwen2,
    Qwen3,
    Qwen3Moe,
    Qwen35,
}

impl Architecture {
    pub fn reasoning_efforts(self) -> &'static [&'static str] {
        match self {
            Self::Qwen4Moe => &["none", "low", "high", "xhigh"],
            _ => &[],
        }
    }

    pub fn is_standard(self) -> bool {
        matches!(
            self,
            Self::Llama | Self::Qwen2 | Self::Qwen3 | Self::Qwen3Moe | Self::Qwen35
        )
    }
}

#[derive(Deserialize, Debug, Clone)]
pub struct TextConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub eos_token_id: serde_json::Value,
    #[serde(default)]
    pub mtp_num_hidden_layers: usize,
}

#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub id: String,
    pub architecture: Architecture,
    pub text: TextConfig,
}

impl ModelInfo {
    /// 目录查询只检查配置和张量索引，不打开权重分片。
    pub fn supports_images(&self, root: &Path) -> Result<bool> {
        Ok(self.architecture == Architecture::Qwen4Moe
            && crate::qwen4::has_vision_weights(root)?
            && crate::vision::VisionConfig::open(root)?.is_some())
    }

    pub fn supports_dflash2(&self) -> bool {
        self.architecture == Architecture::Qwen4Moe
    }

    pub fn supports_mtp(&self) -> bool {
        matches!(
            self.architecture,
            Architecture::Qwen4Moe | Architecture::Qwen35
        ) && self.text.mtp_num_hidden_layers > 0
    }

    pub fn inventory(&self, root: &Path) -> Result<(usize, WeightStats)> {
        if let Some(path) = crate::gguf::resolve_gguf_path(root) {
            return Ok((1, crate::gguf::GgufFile::open(&path)?.stats));
        }
        let inventory = Inventory::safetensors(root, self.architecture)?;
        Ok((inventory.shards, inventory.stats))
    }

    /// Read checkpoint metadata once, including the GGUF header when present.
    pub fn inspect(root: &Path) -> Result<(Self, Inventory)> {
        let (info, gguf) = Self::read(root)?;
        let inventory = match gguf {
            Some(gguf) => gguf,
            None => Inventory::safetensors(root, info.architecture)?,
        };
        Ok((info, inventory))
    }

    pub fn open(root: &Path) -> Result<Self> {
        Ok(Self::read(root)?.0)
    }

    fn read(root: &Path) -> Result<(Self, Option<Inventory>)> {
        if let Some(gguf_path) = crate::gguf::resolve_gguf_path(root) {
            let gguf = crate::gguf::GgufFile::open(&gguf_path)?;
            let c = &gguf.config;
            let model_type = match c.architecture {
                Architecture::Qwen4Moe => "qwen4_moe",
                Architecture::Llama => "llama",
                Architecture::Qwen2 => "qwen2",
                Architecture::Qwen3 => "qwen3",
                Architecture::Qwen3Moe => "qwen3_moe",
                Architecture::Qwen35 => "qwen3_5_text",
            }
            .to_owned();
            let id = gguf_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("gguf-model")
                .to_lowercase();
            let info = Self {
                id,
                architecture: c.architecture,
                text: TextConfig {
                    model_type,
                    hidden_size: c.hidden_size,
                    num_hidden_layers: c.num_hidden_layers,
                    vocab_size: c.vocab_size,
                    max_position_embeddings: c.max_position_embeddings,
                    eos_token_id: serde_json::Value::from(gguf.eos_token_id()),
                    mtp_num_hidden_layers: 0,
                },
            };
            return Ok((info, Some(Inventory::gguf(gguf.stats, gguf.config))));
        }
        let path = root.join("config.json");
        let config: serde_json::Value = serde_json::from_slice(
            &fs::read(&path).with_context(|| format!("打开 {}", path.display()))?,
        )
        .with_context(|| format!("解析 {}", path.display()))?;
        let text = config.get("text_config").unwrap_or(&config);
        let text: TextConfig = serde_json::from_value(text.clone()).context("读取文本模型配置")?;
        ensure!(
            text.num_hidden_layers > 0
                && text.max_position_embeddings > 0
                && text.vocab_size > 0
                && text.hidden_size > 0,
            "模型维数、层数、词表和上下文长度须为正数"
        );
        let architecture = match text.model_type.as_str() {
            "qwen4_moe_text" | "qwen4_moe" => Architecture::Qwen4Moe,
            "llama" | "mistral" => Architecture::Llama,
            "qwen2" => Architecture::Qwen2,
            "qwen3" => Architecture::Qwen3,
            "qwen3_moe" => Architecture::Qwen3Moe,
            "qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" | "qwen3_5_moe_text" => Architecture::Qwen35,
            other => bail!("当前版本缺少 {other} 文本架构的执行实现"),
        };
        let dir = root.canonicalize()?;
        let leaf = dir
            .file_name()
            .and_then(|s| s.to_str())
            .context("模型目录名须为 UTF-8")?;
        let path_label = if leaf
            .strip_suffix("bit")
            .is_some_and(|n| n.parse::<usize>().is_ok())
        {
            dir.parent()
                .and_then(Path::file_name)
                .and_then(|s| s.to_str())
                .unwrap_or(leaf)
        } else {
            leaf
        };
        let id = ["model_id", "_name_or_path", "name_or_path"]
            .into_iter()
            .filter_map(|k| config[k].as_str())
            .find(|s| !s.is_empty() && !s.starts_with(['/', '.', '~']))
            .and_then(|s| s.rsplit('/').next())
            .filter(|s| !s.is_empty())
            .unwrap_or(path_label)
            .to_lowercase();
        let info = Self {
            id,
            architecture,
            text,
        };
        Ok((info, None))
    }
}
