#[path = "support/standard_host.rs"]
mod host;
use host::{Memory, dense, device};
#[path = "../src/standard/layout.rs"]
mod layout;
#[path = "../src/standard/weights.rs"]
mod weights;
use flux_models::standard::{Checkpoint, QuantFormat};
use weights::Weights;

use std::{
    env, fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

use anyhow::Result;

use flux_models::Architecture;
use half::bf16;
use safetensors::{
    Dtype,
    tensor::{TensorView, serialize_to_file},
};
use serde_json::json;

const H: usize = 128;
const VOCAB: usize = 256;
const EPS: f32 = 1e-6;

struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&x| bf16::from_f32(x).to_le_bytes())
        .collect()
}

fn temp_dir() -> Result<Fixture> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    loop {
        let nonce = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!("nflux-qwen3-{}-{nonce}", std::process::id()));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(Fixture(path)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
}

// 同一组权重可在 BF16 和 G64 affine 4bit 中精确表示。
// 仅两个通道非零，独立标量参考仍覆盖 Q/K 归一化、旋转、缓存和前馈残差。
fn fixture(mlx: bool) -> Result<Fixture> {
    let dir = temp_dir()?;
    let mut cfg = json!({
        "model_type":"qwen3", "num_hidden_layers":1, "num_attention_heads":1,
        "num_key_value_heads":1, "hidden_size":H, "head_dim":H, "intermediate_size":H,
        "vocab_size":VOCAB, "max_position_embeddings":256, "eos_token_id":255,
        "rms_norm_eps":EPS, "rope_theta":10000., "tie_word_embeddings":true
    });
    if mlx {
        cfg["quantization"] = json!({"mode":"affine", "bits":4, "group_size":64});
    }
    fs::write(dir.0.join("config.json"), serde_json::to_vec(&cfg)?)?;
    let mut tensors = Vec::new();
    for (name, gain) in [
        ("model.layers.0.input_layernorm", 1.),
        ("model.layers.0.post_attention_layernorm", 1.),
        ("model.layers.0.self_attn.q_norm", 0.5),
        ("model.layers.0.self_attn.k_norm", 1.),
        ("model.norm", 1.),
    ] {
        tensors.push((
            format!("{name}.weight"),
            Dtype::BF16,
            vec![H],
            bytes(&[gain; H]),
        ));
    }
    let mut matrix = |name: &str, n: usize, values: &[(usize, f32)]| {
        let mut data = vec![0.; n * H];
        for &(index, value) in values {
            data[index] = value;
        }
        if mlx {
            let scale = values[0].1.abs() / 4.;
            let nibble = |x: f32| (x / scale + 8.) as u8;
            let packed = data
                .chunks_exact(2)
                .map(|p| nibble(p[0]) | (nibble(p[1]) << 4))
                .collect();
            tensors.push((format!("{name}.weight"), Dtype::U32, vec![n, H / 8], packed));
            for (field, v) in [("scales", scale), ("biases", -8. * scale)] {
                tensors.push((
                    format!("{name}.{field}"),
                    Dtype::BF16,
                    vec![n, H / 64],
                    bytes(&vec![v; n * H / 64]),
                ));
            }
        } else {
            tensors.push((
                format!("{name}.weight"),
                Dtype::BF16,
                vec![n, H],
                bytes(&data),
            ));
        }
    };
    matrix(
        "model.embed_tokens",
        VOCAB,
        &[(0, 1.), (1, 1.), (H, 1.), (H + 1, -1.)],
    );
    for (kind, v) in [("q", 1.), ("k", 1.), ("v", 1.), ("o", 0.125)] {
        matrix(
            &format!("model.layers.0.self_attn.{kind}_proj"),
            H,
            &[(0, v), (H + 1, v)],
        );
    }
    matrix("model.layers.0.mlp.gate_proj", H, &[(0, 0.125)]);
    matrix("model.layers.0.mlp.up_proj", H, &[(1, -0.125)]);
    matrix("model.layers.0.mlp.down_proj", H, &[(0, 0.5)]);
    let mut views = Vec::new();
    for (name, dtype, shape, data) in &tensors {
        views.push((name.as_str(), TensorView::new(*dtype, shape.clone(), data)?));
    }
    serialize_to_file(views, None, &dir.0.join("model.safetensors"))?;
    Ok(dir)
}

#[cfg(target_os = "macos")]
#[test]
fn metal_preflight_reuses_the_inventory_and_caps_standard_chunks() -> Result<()> {
    use flux_metal::{BACKEND, KIND, Options, check_layout};
    let dir = fixture(true)?;
    let (info, mut inventory) = flux_models::ModelInfo::inspect(&dir.0)?;
    let mut options = inventory.resolve_for(&dir.0, &info, Options::default(), &BACKEND, KIND)?;
    assert_eq!(options.chunk_size, 256);
    fs::remove_file(dir.0.join("model.safetensors"))?;
    check_layout(&dir.0, &info, &mut inventory, &mut options)?;
    assert_eq!(options.chunk_size, 128);
    options.chunk_size = 32;
    check_layout(&dir.0, &info, &mut inventory, &mut options)?;
    assert_eq!(options.chunk_size, 32);
    inventory.standard_mut().unwrap().config.quant = QuantFormat::NvFp4;
    assert!(check_layout(&dir.0, &info, &mut inventory, &mut options).is_err());
    Ok(())
}

#[cfg(target_os = "macos")]
mod gpu {
    use super::*;
    use anyhow::{Context, ensure};
    use flux_metal::{Model, Options, Output};
    use flux_models::ModelInfo;
    use std::path::Path;

    fn reference(ids: &[u32]) -> [f32; 2] {
        let sign = |i: usize| if ids[i] == 0 { 1. } else { -1. };
        let norm = |a: f32, b: f32| ((a * a + b * b) / H as f32 + EPS).sqrt();
        let x = 1. / norm(1., 1.);
        let amp = x / norm(x, x);
        let t = ids.len() - 1;
        let mut total = 0.;
        let mut weighted = 0.;
        let round = |v| bf16::from_f32(v).to_f32();
        for i in 0..=t {
            let mut dot = 0.;
            for (freq, q, k) in [
                (1., 1., 1.),
                (10000f32.powf(-2. / H as f32), sign(t), sign(i)),
            ] {
                let (qs, qc) = (t as f32 * freq).sin_cos();
                let (ks, kc) = (i as f32 * freq).sin_cos();
                dot += q * 0.5 * amp * (qs * round(k * amp * ks) + qc * round(k * amp * kc));
            }
            let p = (dot / (H as f32).sqrt()).exp();
            total += p;
            weighted += p * sign(i);
        }
        let a = 1. + round(x) / 8.;
        let b = sign(t) + round(x) * weighted / total / 8.;
        let rms = norm(a, b);
        let gate = a / rms / 8.;
        let up = -b / rms / 8.;
        let a = a + 0.5 * up * gate / (1. + (-gate).exp());
        [(a + b) / norm(a, b), (a - b) / norm(a, b)]
    }

    fn check(row: &[f32], ids: &[u32]) {
        assert_eq!(row.len(), VOCAB);
        let expected = reference(ids);
        for i in 0..2 {
            assert!(
                (row[i] - expected[i]).abs() < 0.07,
                "length {}, channel {i}: {} vs {}",
                ids.len(),
                row[i],
                expected[i]
            );
        }
        assert!(row[2..].iter().all(|x| *x == 0.));
    }

    fn load(path: &Path) -> Result<Model> {
        Model::load(
            path,
            Options {
                chunk_size: 128,
                context_length: 256,
                ..Options::default()
            },
        )
    }

    #[test]
    #[ignore = "需要 Apple Silicon 和 Metal，无需下载权重"]
    fn qwen3_bf16_and_mlx_logits_across_page_fork() -> Result<()> {
        for mlx in [false, true] {
            let dir = fixture(mlx)?;
            let mut model = load(&dir.0)?;
            let (_, inventory) = ModelInfo::inspect(&dir.0)?;
            let layout = flux_metal::kv_layout(&inventory, model.options()).unwrap();
            assert_eq!(layout.page_tokens, model.page_tokens());
            assert_eq!(layout.page_bytes, model.kv_page_bytes());
            assert_eq!(model.page_tokens(), 128);
            let mut a = model.new_session()?;
            let mut ids: Vec<u32> = (0..127).map(|i| u32::from(i % 7 == 2)).collect();
            model.prefill(&mut a, &ids, 64, Output::None)?;
            let last = model.prefill(&mut a, &ids, 127, Output::Last)?;
            check(&last.logits[0], &ids);
            let mut b = model.fork(&a)?;
            let mut alt = ids.clone();
            let more = [1, 0, 1];
            let all = model.forward(&mut b, &more, Output::All)?;
            assert_eq!(all.logits.len(), more.len());
            for (row, id) in all.logits.iter().zip(more) {
                alt.push(id);
                check(row, &alt);
            }
            assert_eq!(a.len(), 127);
            for id in [0, 1, 0] {
                ids.push(id);
                check(&model.forward(&mut a, &[id], Output::Last)?.logits[0], &ids);
            }
            // 位置 127 会显著影响 133 的注意力结果。父分支已改写尾页，
            // 若分叉未正确复制，第一项 logit 将偏差约 0.21。
            let tail = [1, 0, 0, 1];
            alt.extend(tail);
            let mut greedy = model.fork(&b)?;
            let mut top = model.fork(&b)?;
            check(&model.forward(&mut b, &tail, Output::Last)?.logits[0], &alt);
            assert_eq!((a.len(), b.len()), (130, 134));
            let output = model.forward(&mut greedy, &tail, Output::Greedy([u32::MAX; 2]))?;
            assert_eq!(output.greedy.last(), Some(&1));
            let output = model.forward(
                &mut top,
                &tail,
                Output::TopK {
                    k: 1,
                    mask: [1, u32::MAX],
                },
            )?;
            assert_eq!(output.ranked[0][0].id, 0);
            assert!((output.ranked[0][0].score - reference(&alt)[0]).abs() < 0.07);
            assert!(
                model
                    .forward(&mut a, &[VOCAB as u32], Output::None)
                    .is_err()
            );
            assert_eq!(a.len(), 130);
        }
        Ok(())
    }

    // Use a real checkpoint without requiring a particular tokenizer or chat template.
    // Compare a fork that crosses the first page as a block to one-token forwards.
    #[test]
    #[ignore = "通过 NEUTRON_FLUX_MODEL 指定 Metal Standard 文本权重"]
    fn standard_real_weights_prefill_and_fork() -> Result<()> {
        let path =
            PathBuf::from(env::var_os("NEUTRON_FLUX_MODEL").context("set NEUTRON_FLUX_MODEL")?);
        let info = ModelInfo::open(&path)?;
        ensure!(
            matches!(
                info.architecture,
                Architecture::Qwen2
                    | Architecture::Qwen3
                    | Architecture::Qwen3Moe
                    | Architecture::Qwen35
            ),
            "需要 Qwen2、Qwen3、Qwen3 MoE 或 Qwen3.5 系列检查点"
        );
        let mut model = load(&path)?;
        let mut state = model.new_session()?;
        let n = model.page_tokens() - 1;
        let tokens: Vec<_> = (0..n + 4)
            .map(|i| ((137 * i + 17) % info.text.vocab_size) as u32)
            .collect();
        model.prefill(&mut state, &tokens, n, Output::None)?;
        let mut branch = model.fork(&state)?;
        let rows = model
            .prefill(&mut branch, &tokens, tokens.len(), Output::All)?
            .logits;
        ensure!(
            rows.len() == 4 && branch.len() == tokens.len() && state.len() == n,
            "分页分叉长度不一致"
        );
        for (i, row) in rows.iter().enumerate() {
            let step = model.forward(&mut state, &tokens[n + i..n + i + 1], Output::Last)?;
            let serial = &step.logits[0];
            ensure!(
                row.len() == info.text.vocab_size && serial.len() == row.len(),
                "词表宽度不一致"
            );
            let mut diff = 0f64;
            let mut norm = 0f64;
            for (&x, &y) in row.iter().zip(serial) {
                diff += f64::from(x - y).powi(2);
                norm += f64::from(y).powi(2);
            }
            let rel = (diff / norm).sqrt();
            ensure!(
                rel < 0.01,
                "第 {i} 行分块与单步 logits 相对 L2 误差为 {rel}"
            );
        }
        Ok(())
    }
}

#[test]
fn qwen3_bf16_and_mlx_load_the_same_embedding() -> Result<()> {
    let gpu = device::Gpu;
    for mlx in [false, true] {
        let dir = fixture(mlx)?;
        let mut model = Checkpoint::open(&dir.0)?;
        layout::prepare(&mut model, &dir.0)?;
        let w = Weights::open(&gpu, &model)?;
        assert_eq!(w.c.architecture, Architecture::Qwen3);
        assert!(w.c.tie_word_embeddings && w.c.has_qk_norm);
        assert!(!w.c.zero_centered_rms);
        assert!(!w.has("lm_head.weight"));
        let matrix = w.matrix("model.embed_tokens", VOCAB, H)?;
        assert_eq!((matrix.outputs, matrix.inputs), (VOCAB, H));
        let data = matrix.weight.bytes();
        let values = if let Some(affine) = matrix.affine {
            assert!(mlx && !affine.fp16);
            assert_eq!((affine.bits, affine.group), (4, 64));
            let unpack = |coeff: Vec<u8>| {
                coeff
                    .chunks_exact(2)
                    .map(|p| bf16::from_le_bytes([p[0], p[1]]).to_f32())
                    .collect::<Vec<_>>()
            };
            let scales = unpack(affine.scale.bytes());
            let biases = unpack(affine.bias.bytes());
            data.iter()
                .flat_map(|b| [b & 15, b >> 4])
                .enumerate()
                .map(|(i, q)| f32::from(q) * scales[i / 64] + biases[i / 64])
                .collect::<Vec<_>>()
        } else {
            assert!(!mlx);
            data.chunks_exact(2)
                .map(|p| bf16::from_le_bytes([p[0], p[1]]).to_f32())
                .collect()
        };
        let mut expected = vec![0.; VOCAB * H];
        expected[..2].copy_from_slice(&[1., 1.]);
        expected[H..H + 2].copy_from_slice(&[1., -1.]);
        assert_eq!(values, expected);
        let q_norm = w.vector("model.layers.0.self_attn.q_norm.weight", H)?;
        assert_eq!(q_norm.bytes(), 0.5f32.to_le_bytes().repeat(H));
        assert!(w.matrix("model.embed_tokens", VOCAB - 1, H).is_err());
        assert!(w.matrix("model.embed_tokens", VOCAB, 0).is_err());
    }
    Ok(())
}

fn hybrid(mlx: bool, shapes: [[usize; 2]; 2]) -> Result<Fixture> {
    let dir = temp_dir()?;
    let mut cfg = json!({
        "model_type":"qwen3_5",
        "text_config": {
            "model_type":"qwen3_5_text","hidden_size":H,"vocab_size":VOCAB,
            "num_attention_heads":1,"num_hidden_layers":3,"intermediate_size":H,
            "linear_num_key_heads":1,"linear_num_value_heads":2,
            "linear_key_head_dim":128,"linear_value_head_dim":128,
            "linear_conv_kernel_dim":4,
            "layer_types":["linear_attention","linear_attention","full_attention"]
        }
    });
    if mlx {
        cfg["quantization"] = json!({"mode":"affine","bits":4,"group_size":64});
    }
    fs::write(dir.0.join("config.json"), serde_json::to_vec(&cfg)?)?;
    let prefix = if mlx {
        "language_model.model"
    } else {
        "model.language_model"
    };
    let taps = bytes(&[0.25, -0.5, 0.125, 1.].repeat(512));
    let norm = bytes(&[if mlx { 1.25 } else { 0.25 }; H]);
    let mut tensors = Vec::new();
    for (i, [d1, d2]) in shapes.into_iter().enumerate() {
        tensors.push((
            format!("{prefix}.layers.{i}.linear_attn.conv1d.weight"),
            TensorView::new(Dtype::BF16, vec![512, d1, d2], &taps)?,
        ));
    }
    tensors.push((
        format!("{prefix}.norm.weight"),
        TensorView::new(Dtype::BF16, vec![H], &norm)?,
    ));
    serialize_to_file(tensors, None, &dir.0.join("model.safetensors"))?;
    Ok(dir)
}

#[test]
fn qwen35_hf_and_mlx_keep_identical_taps_and_norm_gain() -> Result<()> {
    let gpu = device::Gpu;
    for (mlx, shape) in [(false, [1, 4]), (true, [4, 1])] {
        let dir = hybrid(mlx, [shape; 2])?;
        let mut model = Checkpoint::open(&dir.0)?;
        layout::prepare(&mut model, &dir.0)?;
        let w = Weights::open(&gpu, &model)?;
        assert_eq!(w.c.architecture, Architecture::Qwen35);
        assert_eq!(w.c.num_linear_layers(), 2);
        assert_eq!(w.c.num_full_attn_layers(), 1);
        assert_eq!(w.c.zero_centered_rms, !mlx);
        let norm = w.vector("model.norm.weight", H)?.bytes();
        for scalar in norm.chunks_exact(4) {
            let gain =
                f32::from_le_bytes(scalar.try_into()?) + u8::from(w.c.zero_centered_rms) as f32;
            assert_eq!(gain, 1.25);
        }
        let taps = w.floats(
            "model.layers.0.linear_attn.conv1d.weight",
            &[512, shape[0], shape[1]],
        )?;
        let expected = [0.25f32, -0.5, 0.125, 1.];
        assert_eq!(
            taps.bytes(),
            bytemuck::cast_slice::<_, u8>(&expected).repeat(512)
        );
    }
    Ok(())
}

#[test]
fn standard_rejects_incompatible_checkpoints() -> Result<()> {
    for shapes in [[[1, 4], [4, 1]], [[2, 2], [1, 4]]] {
        let dir = hybrid(true, shapes)?;
        let mut model = Checkpoint::open(&dir.0)?;
        assert!(layout::prepare(&mut model, &dir.0).is_err());
    }
    let dir = fixture(true)?;
    let mut model = Checkpoint::open(&dir.0)?;
    model.config.quant = QuantFormat::NvFp4;
    assert!(layout::prepare(&mut model, &dir.0).is_err());
    model.tensors.remove("model.embed_tokens.biases");
    assert!(
        Weights::open(&device::Gpu, &model)?
            .matrix("model.embed_tokens", VOCAB, H)
            .is_err()
    );
    Ok(())
}
