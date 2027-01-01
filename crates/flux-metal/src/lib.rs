#![cfg(target_os = "macos")]

mod dense;
mod device;
mod llama;
mod memory;
mod model;
mod qwen4;
mod standard;

use std::path::Path;

use anyhow::{Context, Result};
use flux_models::{Architecture, Inventory, ModelInfo, backend::BackendKind};

pub use device::{DeviceInfo, Gpu, devices};
pub use flux_models::backend::METAL as BACKEND;
pub use flux_models::execution::{
    DecodeMode, DraftPlan, Forward, KvFormat, Options, Output, Proposal, RankedToken,
};
pub use memory::Memory;
pub use model::{Model, Session};

pub const KIND: BackendKind = BackendKind::Metal;

/// Prefill and decode share the same physical page layout.
pub fn kv_layout(
    inventory: &Inventory,
    options: &Options,
) -> Option<flux_models::backend::KvLayout> {
    let Some(c) = inventory.standard_config() else {
        return Some(qwen4::kv_layout(options));
    };
    flux_models::backend::KvLayout::dense(
        llama::PAGE,
        c.num_full_attn_layers(),
        c.num_key_value_heads,
        c.head_dim,
        options.kv,
    )
}

/// Apply the loader's Metal layout checks to an already resolved checkpoint.
pub fn check_layout(
    root: &Path,
    metadata: &ModelInfo,
    inventory: &mut Inventory,
    options: &mut Options,
) -> Result<()> {
    match metadata.architecture {
        Architecture::Llama => Ok(()),
        Architecture::Qwen4Moe => qwen4::draft_weights(options).map(|_| ()),
        Architecture::Qwen2
        | Architecture::Qwen3
        | Architecture::Qwen3Moe
        | Architecture::Qwen35 => {
            let checkpoint = inventory
                .standard_mut()
                .context("缺少标准模型的 Safetensors 权重信息")?;
            standard::prepare(checkpoint, root, options)
        }
    }
}
