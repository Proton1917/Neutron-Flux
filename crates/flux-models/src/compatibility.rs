use std::path::Path;

use anyhow::{Result, bail, ensure};

use crate::{
    Architecture, ModelInfo, WeightStats,
    backend::{BackendKind, BackendProfile},
    execution::{DecodeMode, Options},
    llama, qwen4, standard,
};

#[cfg(test)]
mod tests;

/// Checkpoint data used for preflight before creating a device or a session.
pub struct Inventory {
    pub shards: usize,
    pub stats: WeightStats,
    pub has_mtp: bool,
    weights: Weights,
}

enum Weights {
    Gguf(Box<standard::Config>),
    Qwen4 { mlx: bool },
    Standard(Box<standard::Checkpoint>),
}

impl Inventory {
    pub(crate) fn gguf(stats: WeightStats, config: standard::Config) -> Self {
        Self {
            shards: 1,
            stats,
            has_mtp: false,
            weights: Weights::Gguf(Box::new(config)),
        }
    }

    pub(crate) fn safetensors(root: &Path, architecture: Architecture) -> Result<Self> {
        if architecture == Architecture::Qwen4Moe {
            let model = qwen4::Model::open(root)?;
            // Qwen4 can omit the layer count even when both MTP inputs are present.
            let has_mtp = model.descriptor("mtp.fc_embedding.weight").is_ok()
                && model.descriptor("mtp.fc_hidden.weight").is_ok();
            return Ok(Self {
                shards: model.shards.len(),
                weights: Weights::Qwen4 { mlx: model.mlx() },
                stats: model.stats,
                has_mtp,
            });
        }
        let model = standard::Checkpoint::open(root)?;
        // The Standard loader budgets all mapped tensors together. Report MTP
        // separately without reducing the loader's memory estimate.
        let mut stats = model.stats.clone();
        stats.mtp = model
            .tensors
            .iter()
            .filter(|(name, _)| name.starts_with("mtp."))
            .map(|(_, tensor)| tensor.size)
            .sum();
        stats.text -= stats.mtp;
        Ok(Self {
            shards: model.shards.len(),
            stats,
            has_mtp: model.config.has_mtp,
            weights: Weights::Standard(Box::new(model)),
        })
    }

    /// Dimensions read from the native tensor index or the GGUF header.
    pub fn standard_config(&self) -> Option<&standard::Config> {
        match &self.weights {
            Weights::Standard(model) => Some(&model.config),
            Weights::Gguf(config) => Some(config),
            Weights::Qwen4 { .. } => None,
        }
    }

    /// Reuse the loader's layout checks without reopening all Safetensors shards.
    pub fn standard_mut(&mut self) -> Option<&mut standard::Checkpoint> {
        match &mut self.weights {
            Weights::Standard(model) => Some(model),
            _ => None,
        }
    }

    pub fn resolve_for(
        &self,
        root: &Path,
        info: &ModelInfo,
        options: Options,
        backend: &BackendProfile,
        kind: BackendKind,
    ) -> Result<Options> {
        let requested = options.decode;
        let mut options = options.resolve_for(root, info, backend)?;
        match (kind, &self.weights) {
            (BackendKind::Metal, Weights::Gguf(_)) => {
                bail!("Metal 需要 Safetensors 模型目录，GGUF 请使用 CUDA 后端")
            }
            (BackendKind::Metal, Weights::Standard(_))
                if info.architecture == Architecture::Llama =>
            {
                llama::Checkpoint::read_config(root)?;
            }
            (BackendKind::Cuda, Weights::Qwen4 { mlx }) => {
                qwen4::prepare_cuda(&mut options, *mlx)?;
            }
            (BackendKind::Ascend, _) => bail!("昇腾后端尚未接入推理"),
            _ => {}
        }

        if info.architecture.is_standard() {
            options.check_standard_mtp(requested, self.has_mtp)?;
        } else {
            ensure!(
                options.decode != DecodeMode::Mtp || self.has_mtp,
                "检查点缺少 MTP 预测头权重"
            );
        }
        Ok(options)
    }
}
