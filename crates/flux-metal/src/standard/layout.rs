use anyhow::{Result, ensure};
use flux_models::standard::{Checkpoint, QuantFormat};
use serde_json::Value;
use std::{fs, path::Path};

pub(super) fn prepare(model: &mut Checkpoint, root: &Path) -> Result<()> {
    let c = &mut model.config;
    ensure!(
        matches!(c.quant, QuantFormat::Dense | QuantFormat::MlxAffine { .. }),
        "Metal Standard 需要 BF16 或 MLX 仿射 4/8 位 Safetensors，当前格式为 {:?}",
        c.quant
    );
    ensure!(
        c.num_full_attn_layers() > 0
            && c.num_attention_heads <= 512
            && c.hidden_size <= 65536
            && c.num_full_attn_layers() * c.kv_width() <= u32::MAX as usize / (4 * 128)
            && c.vocab_size <= 524288
            && c.intermediate_size <= 131072
            && c.linear_num_value_heads <= 1024,
        "Metal Standard 模型维度或 KV 页超出索引范围"
    );
    ensure!(
        !c.layer_is_moe.contains(&false)
            || (c.intermediate_size > 0 && c.intermediate_size.is_multiple_of(64)),
        "稠密层需要有效的 intermediate_size"
    );
    let cfg: Value = serde_json::from_slice(&fs::read(root.join("config.json"))?)?;
    let text = cfg.get("text_config").unwrap_or(&cfg);
    ensure!(
        text["hidden_act"].as_str().unwrap_or("silu") == "silu"
            && !text["use_sliding_window"].as_bool().unwrap_or(false),
        "Metal Standard 需要 SiLU 和非滑窗注意力"
    );
    if let Some(layers) = text["layer_types"].as_array() {
        ensure!(
            layers.len() == c.num_hidden_layers
                && layers
                    .iter()
                    .all(|t| matches!(t.as_str(), Some("linear_attention" | "full_attention"))),
            "不支持的注意力层配置"
        );
    }
    for key in ["rope_scaling", "rope_parameters"] {
        let r = &text[key];
        ensure!(
            r.is_null()
                || r["rope_type"].as_str().or_else(|| r["type"].as_str()) == Some("default"),
            "Metal Standard 暂不支持 RoPE 缩放"
        );
    }
    // MLX exports transpose causal conv weights and fold the unit offset
    // into input/post-attention, Q/K and final norm. GDN's norm is independent.
    let mut shifted = None;
    for (i, &linear) in c.layer_is_linear.iter().enumerate() {
        if linear {
            let key = format!("model.layers.{i}.linear_attn.conv1d.weight");
            let tensor = model
                .tensors
                .get(&key)
                .ok_or_else(|| anyhow::anyhow!("缺少 {key}"))?;
            let mlx = match tensor.shape.as_slice() {
                [_, 4, 1] => true,
                [_, 1, 4] => false,
                _ => anyhow::bail!("{key} 卷积布局无效"),
            };
            ensure!(
                shifted.is_none_or(|prev| prev == mlx),
                "混合卷积布局无法确定归一化偏移"
            );
            shifted = Some(mlx);
        }
    }
    if shifted == Some(true) {
        c.zero_centered_rms = false;
    }
    Ok(())
}
