use super::*;
use crate::{
    backend::{CUDA, METAL},
    ple::PleMode,
};
use safetensors::{
    Dtype,
    tensor::{TensorView, serialize_to_file},
};
use serde_json::json;
use std::{fs, path::PathBuf};

struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// Only the checkpoint metadata is under test. No device weights are allocated.
fn fixture(model_type: &str, tensor: &str) -> Result<Fixture> {
    let root = std::env::temp_dir().join(format!("nflux-inspect-{}", uuid::Uuid::new_v4()));
    fs::create_dir(&root)?;
    let dir = Fixture(root);
    let config = json!({
        "model_type":model_type, "num_hidden_layers":1, "num_attention_heads":1,
        "num_key_value_heads":1, "hidden_size":64, "intermediate_size":64,
        "vocab_size":256, "max_position_embeddings":8192, "eos_token_id":255,
        "layer_types":["full_attention"], "mtp_num_hidden_layers":1,
        "hidden_act":"silu", "rms_norm_eps":1e-6, "rope_theta":10000.,
        "tie_word_embeddings":true
    });
    fs::write(dir.0.join("config.json"), config.to_string())?;
    let view = TensorView::new(Dtype::BF16, vec![64, 128], &[0; 64 * 128 * 2])?;
    serialize_to_file([(tensor, view)], None, &dir.0.join("model.safetensors"))?;
    Ok(dir)
}

fn options(decode: DecodeMode) -> Options {
    Options {
        decode,
        ple_mode: PleMode::Mmap,
        chunk_size: 4096,
        ..Options::default()
    }
}

#[test]
fn standard_mtp_requires_the_checkpoint_projection() -> Result<()> {
    for (tensor, has_mtp) in [
        ("mtp.norm.weight", false),
        ("language_model.mtp.fc.weight", true),
    ] {
        let dir = fixture("qwen3_5_text", tensor)?;
        let (info, mut inventory) = ModelInfo::inspect(&dir.0)?;
        assert!(info.supports_mtp());
        assert_eq!(inventory.has_mtp, has_mtp);
        assert_eq!(inventory.shards, 1);
        assert_eq!(inventory.stats.tensors, 1);
        assert_eq!(inventory.stats.mtp, 64 * 128 * 2);
        assert_eq!(inventory.stats.text, 0);
        let (_, mut auto) = CUDA.prepare(&dir.0, options(DecodeMode::Auto))?;
        assert_eq!(auto.decode, DecodeMode::Mtp);
        // Layout checks and decoder selection reuse the same open checkpoint.
        fs::remove_file(dir.0.join("model.safetensors"))?;
        let model = inventory.standard_mut().unwrap();
        assert_eq!(model.stats.text, 64 * 128 * 2);
        auto.check_standard_mtp(DecodeMode::Auto, model.config.has_mtp)?;
        let resolve =
            |mode| inventory.resolve_for(&dir.0, &info, options(mode), &CUDA, BackendKind::Cuda);
        assert_eq!(resolve(DecodeMode::Mtp).is_ok(), has_mtp);
        assert_eq!(resolve(DecodeMode::Auto)?.decode, auto.decode);
        assert_eq!(
            auto.decode,
            if has_mtp {
                DecodeMode::Mtp
            } else {
                DecodeMode::Plain
            }
        );
    }
    Ok(())
}

#[test]
fn qwen4_format_and_unadvertised_head_are_independent() -> Result<()> {
    let dir = fixture("qwen4_moe", "mtp.fc_hidden.weight")?;
    let mut info = ModelInfo::open(&dir.0)?;
    info.text.mtp_num_hidden_layers = 0;
    let inventory = |mlx, has_mtp| Inventory {
        weights: Weights::Qwen4 { mlx },
        shards: 1,
        stats: WeightStats::default(),
        has_mtp,
    };
    let resolve = |mlx, has_mtp, mode| {
        inventory(mlx, has_mtp).resolve_for(&dir.0, &info, options(mode), &CUDA, BackendKind::Cuda)
    };
    assert!(
        resolve(false, true, DecodeMode::Plain)
            .unwrap_err()
            .to_string()
            .contains("MLX")
    );
    assert_eq!(
        resolve(true, true, DecodeMode::Auto)?.decode,
        DecodeMode::Plain
    );
    assert_eq!(resolve(true, true, DecodeMode::Mtp)?.chunk_size, 2048);
    assert!(resolve(true, false, DecodeMode::Mtp).is_err());
    inventory(false, true).resolve_for(
        &dir.0,
        &info,
        options(DecodeMode::Mtp),
        &METAL,
        BackendKind::Metal,
    )?;
    Ok(())
}

#[test]
fn metal_llama_reuses_the_mlx_configuration_check() -> Result<()> {
    let dir = fixture("llama", "model.embed_tokens.weight")?;
    let (info, inventory) = ModelInfo::inspect(&dir.0)?;
    let plain = options(DecodeMode::Plain);
    let loader_error = llama::Checkpoint::open(&dir.0).err().unwrap();
    let inspect_error = inventory
        .resolve_for(&dir.0, &info, plain.clone(), &METAL, BackendKind::Metal)
        .unwrap_err();
    assert_eq!(loader_error.to_string(), inspect_error.to_string());
    inventory.resolve_for(&dir.0, &info, plain.clone(), &CUDA, BackendKind::Cuda)?;
    let gguf = Inventory::gguf(
        WeightStats::default(),
        inventory.standard_config().unwrap().clone(),
    );
    assert_eq!(gguf.standard_config().unwrap().num_full_attn_layers(), 1);
    gguf.resolve_for(&dir.0, &info, plain.clone(), &CUDA, BackendKind::Cuda)?;
    assert!(
        gguf.resolve_for(&dir.0, &info, plain, &METAL, BackendKind::Metal)
            .unwrap_err()
            .to_string()
            .contains("GGUF")
    );
    Ok(())
}
