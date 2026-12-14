use std::{fs, path::Path};

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Architecture {
    Qwen4Moe,
    Llama,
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
    pub fn supports_dflash2(&self) -> bool {
        self.architecture == Architecture::Qwen4Moe
    }

    pub fn supports_mtp(&self) -> bool {
        self.architecture == Architecture::Qwen4Moe && self.text.mtp_num_hidden_layers > 0
    }

    pub fn inventory(&self, root: &Path) -> Result<(usize, crate::WeightStats)> {
        match self.architecture {
            Architecture::Llama => {
                let model = crate::llama::Checkpoint::open(root)?;
                Ok((model.shards.len(), model.stats))
            }
            Architecture::Qwen4Moe => {
                let model = crate::qwen4::Model::open(root)?;
                Ok((model.shards.len(), model.stats))
            }
        }
    }

    pub fn open(root: &Path) -> Result<Self> {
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
            "llama" => Architecture::Llama,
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
        Ok(Self {
            id,
            architecture,
            text,
        })
    }
}
