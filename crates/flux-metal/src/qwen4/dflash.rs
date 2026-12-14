use std::{fs::File, path::Path, sync::Arc};

use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde_json::{Value, json};

use super::weights::Embedding;
use crate::device::{Buffer, Encoder, Gpu};
use flux_models::qwen4::{HIDDEN, VOCAB};

pub(crate) const TARGET_LAYERS: [usize; 5] = [19, 23, 27, 31, 35];
pub(crate) const FEATURE_WIDTH: usize = TARGET_LAYERS.len() * HIDDEN;
pub(crate) const BLOCK_SIZE: usize = 8;
pub(crate) const WINDOW: usize = 2048;
pub(crate) const PROPOSALS: usize = BLOCK_SIZE - 1;
pub(crate) const CANDIDATES: usize = 16;

const LAYERS: usize = 5;
const HEADS: usize = 16;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 128;
const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
const INTERMEDIATE: usize = 6144;
const CONV_TAPS: usize = 2;
const CONV_GROUP: usize = 16;
const CONV_COEFFICIENTS: usize = 2 * CONV_TAPS * HIDDEN / CONV_GROUP;
const SELECTOR_RANK: usize = 256;
const MASK: usize = 248_077;
const MAX_POSITIONS: usize = 1_048_576;
const ROPE_THETA: f64 = 10_000_000.0;
const RMS_EPS: f64 = 1e-6;
const APPEND_ROWS: usize = 64;
const ATTENTION_PART: usize = 64;
const TOPK_TILE: usize = 256;
const TOPK_TILES: usize = VOCAB.div_ceil(TOPK_TILE);

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Candidate {
    score: f32,
    token: u32,
}

pub(crate) struct DraftProposal {
    pub(crate) tokens: [u32; PROPOSALS],
    pub(crate) candidates: [[u32; CANDIDATES]; PROPOSALS],
    pub(crate) probabilities: [[f32; CANDIDATES]; PROPOSALS],
    pub(crate) gpu_seconds: f64,
}

struct Convolution {
    base: Buffer,
    projection: Buffer,
}

struct Layer {
    input_norm: Buffer,
    attention_conv: Convolution,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    q_norm: Buffer,
    k_norm: Buffer,
    output: Buffer,
    post_attention_norm: Buffer,
    mlp_conv: Convolution,
    gate: Buffer,
    up: Buffer,
    down: Buffer,
}

struct Kv {
    key: Buffer,
    value: Buffer,
}

impl Kv {
    fn new(gpu: &Gpu, rows: usize) -> Result<Self> {
        let bytes = rows * KV_WIDTH * size_of::<u16>();
        Ok(Self {
            key: gpu.alloc(bytes)?,
            value: gpu.alloc(bytes)?,
        })
    }
}

struct AppendScratch {
    features: Buffer,
    hidden: Buffer,
    kv: Buffer,
    rope: Buffer,
}

struct DraftScratch {
    residual: Buffer,
    normalized: Buffer,
    convoluted: Buffer,
    coefficients: Buffer,
    projection: Buffer,
    q_f32: Buffer,
    q: Buffer,
    kv_f32: Buffer,
    kv: Kv,
    rope: Buffer,
    attention_parts: Buffer,
    attention: Buffer,
    gate: Buffer,
    up: Buffer,
    logits: Buffer,
    topk: [Buffer; 2],
    selector_hidden: Buffer,
    edges: Buffer,
    tokens: Buffer,
    probabilities: Buffer,
}

impl DraftScratch {
    fn new(gpu: &Gpu) -> Result<Self> {
        let floats = |count| gpu.alloc(count * size_of::<f32>());
        let block = || floats(BLOCK_SIZE * HIDDEN);
        let topk = |tiles| gpu.alloc(PROPOSALS * tiles * CANDIDATES * size_of::<Candidate>());
        Ok(Self {
            residual: block()?,
            normalized: block()?,
            convoluted: block()?,
            coefficients: floats(BLOCK_SIZE * CONV_COEFFICIENTS)?,
            projection: block()?,
            q_f32: block()?,
            q: gpu.alloc(BLOCK_SIZE * HIDDEN * size_of::<u16>())?,
            kv_f32: floats(BLOCK_SIZE * KV_WIDTH)?,
            kv: Kv::new(gpu, BLOCK_SIZE)?,
            rope: floats(BLOCK_SIZE * HEAD_DIM)?,
            attention_parts: floats(
                BLOCK_SIZE * HEADS * WINDOW.div_ceil(ATTENTION_PART) * (HEAD_DIM + 4),
            )?,
            attention: block()?,
            gate: floats(BLOCK_SIZE * INTERMEDIATE)?,
            up: floats(BLOCK_SIZE * INTERMEDIATE)?,
            logits: floats(BLOCK_SIZE * VOCAB)?,
            topk: [
                topk(TOPK_TILES)?,
                topk((TOPK_TILES * CANDIDATES).div_ceil(TOPK_TILE))?,
            ],
            selector_hidden: floats(PROPOSALS * SELECTOR_RANK)?,
            edges: floats(PROPOSALS * CANDIDATES * CANDIDATES)?,
            tokens: gpu.alloc(PROPOSALS * size_of::<u32>())?,
            probabilities: floats(PROPOSALS * CANDIDATES)?,
        })
    }
}

pub(crate) struct DFlashSession {
    prefix: Vec<Kv>,
    position: usize,
    length: usize,
    append: AppendScratch,
    draft: DraftScratch,
}

impl DFlashSession {
    pub(super) fn bytes(&self) -> usize {
        let a = &self.append;
        let d = &self.draft;
        let scratch = [
            &a.features,
            &a.hidden,
            &a.kv,
            &a.rope,
            &d.residual,
            &d.normalized,
            &d.convoluted,
            &d.coefficients,
            &d.projection,
            &d.q_f32,
            &d.q,
            &d.kv_f32,
            &d.kv.key,
            &d.kv.value,
            &d.rope,
            &d.attention_parts,
            &d.attention,
            &d.gate,
            &d.up,
            &d.logits,
            &d.topk[0],
            &d.topk[1],
            &d.selector_hidden,
            &d.edges,
            &d.tokens,
            &d.probabilities,
        ];
        scratch.into_iter().map(Buffer::len).sum::<usize>()
            + self
                .prefix
                .iter()
                .map(|kv| kv.key.len() + kv.value.len())
                .sum::<usize>()
    }
    pub(crate) fn position(&self) -> usize {
        self.position
    }

    pub(crate) fn fork(&self, gpu: &Gpu) -> Result<Self> {
        let mut fork = Self::new(gpu, self.position)?;
        fork.length = self.length;
        let row_bytes = KV_WIDTH * size_of::<u16>();
        let first = (self.position - self.length) % WINDOW;
        let leading = self.length.min(WINDOW - first);
        for (source, dest) in self.prefix.iter().zip(&fork.prefix) {
            for (source, dest) in [(&source.key, &dest.key), (&source.value, &dest.value)] {
                dest.slice(first * row_bytes)
                    .copy_from(&source.slice(first * row_bytes), leading * row_bytes);
                dest.copy_from(source, (self.length - leading) * row_bytes);
            }
        }
        Ok(fork)
    }

    fn new(gpu: &Gpu, position: usize) -> Result<Self> {
        ensure!(
            position <= MAX_POSITIONS,
            "DFlash2 会话起始位置超出模型上限"
        );
        let floats = |count| gpu.alloc(count * size_of::<f32>());
        Ok(Self {
            prefix: (0..LAYERS)
                .map(|_| Kv::new(gpu, WINDOW))
                .collect::<Result<_>>()?,
            position,
            length: 0,
            append: AppendScratch {
                features: floats(APPEND_ROWS * FEATURE_WIDTH)?,
                hidden: floats(APPEND_ROWS * HIDDEN)?,
                kv: floats(APPEND_ROWS * KV_WIDTH)?,
                rope: floats(APPEND_ROWS * HEAD_DIM)?,
            },
            draft: DraftScratch::new(gpu)?,
        })
    }
}

pub(crate) struct DFlash {
    embedding: Embedding,
    input_rows: Buffer,
    head: Buffer,
    frequencies: Buffer,
    context_projection: Buffer,
    context_norm: Buffer,
    layers: Vec<Layer>,
    norm: Buffer,
    selector: Buffer,
    predecessor: Buffer,
    successor: Buffer,
}

impl DFlash {
    pub(crate) fn load(
        gpu: &Gpu,
        directory: &Path,
        embedding: &Embedding,
        lm_head: &Buffer,
    ) -> Result<Self> {
        let shared_bytes = VOCAB * HIDDEN * size_of::<u16>();
        ensure!(
            lm_head.len() == shared_bytes,
            "DFlash2 需要 Qwen4 的 BF16 Embedding 和 LM Head"
        );
        validate_config(directory)?;
        let path = directory.join("model.safetensors");
        let file = File::open(&path).with_context(|| format!("打开 {}", path.display()))?;
        let mapped = Arc::new(unsafe { Mmap::map(&file)? });
        let tensors = SafeTensors::deserialize(&mapped)?;
        let weight_buffer = gpu.map(mapped.clone())?;
        let weight = |name: &str, shape: &[usize]| -> Result<Buffer> {
            let tensor = tensors.tensor(name)?;
            ensure!(
                tensor.dtype() == Dtype::BF16 && tensor.shape() == shape,
                "DFlash2 张量 {name} 需要 BF16 {shape:?}，实际为 {:?} {:?}",
                tensor.dtype(),
                tensor.shape()
            );
            let offset = tensor.data().as_ptr() as usize - mapped.as_ptr() as usize;
            ensure!(
                offset.is_multiple_of(16),
                "DFlash2 张量 {name} 需要 16 字节对齐"
            );
            Ok(weight_buffer.range(offset, tensor.data().len()))
        };
        let mut layers = Vec::with_capacity(LAYERS);
        for id in 0..LAYERS {
            let w = |name: &str, shape: &[usize]| weight(&format!("layers.{id}.{name}"), shape);
            let conv = |name: &str| -> Result<Convolution> {
                Ok(Convolution {
                    base: w(&format!("{name}.base_kernel"), &[2, CONV_TAPS, HIDDEN])?,
                    projection: w(
                        &format!("{name}.kernel_projection.weight"),
                        &[CONV_COEFFICIENTS, HIDDEN],
                    )?,
                })
            };
            layers.push(Layer {
                input_norm: w("input_layernorm.weight", &[HIDDEN])?,
                attention_conv: conv("attention_conv")?,
                q: w("self_attn.q_proj.weight", &[HIDDEN, HIDDEN])?,
                k: w("self_attn.k_proj.weight", &[KV_WIDTH, HIDDEN])?,
                v: w("self_attn.v_proj.weight", &[KV_WIDTH, HIDDEN])?,
                q_norm: w("self_attn.q_norm.weight", &[HEAD_DIM])?,
                k_norm: w("self_attn.k_norm.weight", &[HEAD_DIM])?,
                output: w("self_attn.o_proj.weight", &[HIDDEN, HIDDEN])?,
                post_attention_norm: w("post_attention_layernorm.weight", &[HIDDEN])?,
                mlp_conv: conv("mlp_conv")?,
                gate: w("mlp.gate_proj.weight", &[INTERMEDIATE, HIDDEN])?,
                up: w("mlp.up_proj.weight", &[INTERMEDIATE, HIDDEN])?,
                down: w("mlp.down_proj.weight", &[HIDDEN, INTERMEDIATE])?,
            });
        }
        let inverse: [f32; HEAD_DIM / 2] =
            std::array::from_fn(|i| ROPE_THETA.powf(-2.0 * i as f64 / HEAD_DIM as f64) as f32);
        let frequencies = gpu.alloc(size_of::<[f32; HEAD_DIM / 2]>())?;
        frequencies.write(&inverse);
        Ok(Self {
            embedding: embedding.clone(),
            input_rows: gpu.alloc(2 * HIDDEN * 2)?,
            head: lm_head.clone(),
            frequencies,
            context_projection: weight("fc.weight", &[HIDDEN, FEATURE_WIDTH])?,
            context_norm: weight("hidden_norm.weight", &[HIDDEN])?,
            layers,
            norm: weight("norm.weight", &[HIDDEN])?,
            selector: weight(
                "candidate_selector.hidden_projection.weight",
                &[SELECTOR_RANK, HIDDEN],
            )?,
            predecessor: weight(
                "candidate_selector.predecessor_codebook",
                &[VOCAB, SELECTOR_RANK],
            )?,
            successor: weight(
                "candidate_selector.successor_codebook",
                &[VOCAB, SELECTOR_RANK],
            )?,
        })
    }

    pub(crate) fn new_session(&self, gpu: &Gpu, start: usize) -> Result<DFlashSession> {
        DFlashSession::new(gpu, start)
    }

    // 会话位置随编码更新。提交出错时，调用方丢弃该会话并从目标特征重建缓存。
    pub(crate) fn encode_append(
        &self,
        encoder: &Encoder<'_>,
        session: &mut DFlashSession,
        start: usize,
        features: &Buffer,
        rows: usize,
    ) -> Result<()> {
        ensure!(start == session.position, "DFlash2 目标特征的位置必须连续");
        ensure!(
            rows <= MAX_POSITIONS - start,
            "DFlash2 目标特征超出模型位置上限"
        );
        let row_bytes = FEATURE_WIDTH * size_of::<f32>();
        ensure!(
            features.len() >= rows * row_bytes,
            "DFlash2 目标特征缓冲区过短"
        );
        let work = &session.append;
        // 一个追加批次可以超过窗口。最旧的行直接略过，保留绝对 RoPE 位置。
        for offset in (rows.saturating_sub(WINDOW)..rows).step_by(APPEND_ROWS) {
            let count = APPEND_ROWS.min(rows - offset);
            let position = start + offset;
            let features = features.slice(offset * row_bytes);
            encoder.dispatch(
                "dflash_round_features",
                &[&features, &work.features],
                &[(count * FEATURE_WIDTH) as u32],
                [(count * FEATURE_WIDTH).div_ceil(256), 1, 1],
                256,
            );
            encoder.linear(
                &self.context_projection,
                &work.features,
                &work.hidden,
                count,
                HIDDEN,
                FEATURE_WIDTH,
            );
            rms(
                encoder,
                &work.hidden,
                &self.context_norm,
                &work.hidden,
                count,
            );
            self.rope(encoder, &work.rope, position, count);
            for (layer, kv) in self.layers.iter().zip(&session.prefix) {
                encoder.linear(&layer.k, &work.hidden, &work.kv, count, KV_WIDTH, HIDDEN);
                norm_rope(
                    encoder,
                    &work.kv,
                    &layer.k_norm,
                    &work.rope,
                    &kv.key,
                    [KV_HEADS, count, position, WINDOW - 1],
                );
                encoder.linear(&layer.v, &work.hidden, &work.kv, count, KV_WIDTH, HIDDEN);
                store_value(encoder, &work.kv, &kv.value, count, position, WINDOW - 1);
            }
        }
        session.position += rows;
        session.length = (session.length + rows).min(WINDOW);
        Ok(())
    }

    pub(crate) fn propose(
        &self,
        gpu: &Gpu,
        session: &DFlashSession,
        anchor: u32,
        temperature: f32,
        uniforms: [f32; PROPOSALS],
    ) -> Result<DraftProposal> {
        ensure!((anchor as usize) < VOCAB, "DFlash2 锚点超出共享词表");
        ensure!(
            session.position + BLOCK_SIZE <= MAX_POSITIONS,
            "DFlash2 草稿块超出模型位置上限"
        );
        ensure!(
            temperature >= 0.0 && temperature.is_finite(),
            "DFlash2 温度必须是非负有限数"
        );
        ensure!(
            uniforms.iter().all(|u| (0.0..1.0).contains(u)),
            "DFlash2 随机数必须位于 [0, 1)"
        );

        let encoder = gpu.encoder()?;
        let work = &session.draft;
        self.encode_backbone(&encoder, session, anchor);
        let hidden = work.normalized.slice(HIDDEN * size_of::<f32>());
        encoder.linear(
            &self.head,
            &work.normalized,
            &work.logits,
            BLOCK_SIZE,
            VOCAB,
            HIDDEN,
        );
        encoder.linear(
            &self.selector,
            &hidden,
            &work.selector_hidden,
            PROPOSALS,
            SELECTOR_RANK,
            HIDDEN,
        );
        let candidates = topk(&encoder, work);
        encoder.dispatch(
            "dflash_score_edges",
            &[
                candidates,
                &work.selector_hidden,
                &self.predecessor,
                &self.successor,
                &work.edges,
            ],
            &[anchor],
            [CANDIDATES / 4, CANDIDATES, PROPOSALS],
            128,
        );
        let mut params = [temperature.to_bits(); PROPOSALS + 1];
        for (target, value) in params[1..].iter_mut().zip(uniforms) {
            *target = value.to_bits();
        }
        encoder.dispatch(
            "dflash_walk_selector",
            &[candidates, &work.edges, &work.tokens, &work.probabilities],
            &params,
            [1, 1, 1],
            32,
        );
        let gpu_seconds = encoder.finish()?;
        let tokens = work.tokens.read::<[u32; PROPOSALS]>(1)[0];
        let candidates = candidates.read::<[[Candidate; CANDIDATES]; PROPOSALS]>(1)[0]
            .map(|row| row.map(|candidate| candidate.token));
        let probabilities = work.probabilities.read::<[[f32; CANDIDATES]; PROPOSALS]>(1)[0];
        Ok(DraftProposal {
            tokens,
            candidates,
            probabilities,
            gpu_seconds,
        })
    }

    fn rope(&self, encoder: &Encoder<'_>, destination: &Buffer, start: usize, rows: usize) {
        encoder.dispatch(
            "dflash_rope",
            &[&self.frequencies, destination],
            &[start as u32],
            [1, rows, 1],
            HEAD_DIM / 2,
        );
    }

    fn encode_backbone(&self, encoder: &Encoder<'_>, session: &DFlashSession, anchor: u32) {
        let work = &session.draft;
        self.embedding
            .gather(&[anchor, MASK as u32], &self.input_rows);
        encoder.dispatch(
            "dflash_embed",
            &[&self.input_rows, &work.residual],
            &[],
            [HIDDEN / 128, BLOCK_SIZE, 1],
            128,
        );
        self.rope(encoder, &work.rope, session.position, BLOCK_SIZE);
        rms(
            encoder,
            &work.residual,
            &self.layers[0].input_norm,
            &work.normalized,
            BLOCK_SIZE,
        );
        for (id, (layer, cache)) in self.layers.iter().zip(&session.prefix).enumerate() {
            prepare_convolution(encoder, work, &layer.attention_conv);
            encoder.linear(
                &layer.q,
                &work.convoluted,
                &work.q_f32,
                BLOCK_SIZE,
                HIDDEN,
                HIDDEN,
            );
            norm_rope(
                encoder,
                &work.q_f32,
                &layer.q_norm,
                &work.rope,
                &work.q,
                [HEADS, BLOCK_SIZE, 0, u32::MAX as usize],
            );
            encoder.linear(
                &layer.k,
                &work.convoluted,
                &work.kv_f32,
                BLOCK_SIZE,
                KV_WIDTH,
                HIDDEN,
            );
            norm_rope(
                encoder,
                &work.kv_f32,
                &layer.k_norm,
                &work.rope,
                &work.kv.key,
                [KV_HEADS, BLOCK_SIZE, 0, u32::MAX as usize],
            );
            encoder.linear(
                &layer.v,
                &work.convoluted,
                &work.kv_f32,
                BLOCK_SIZE,
                KV_WIDTH,
                HIDDEN,
            );
            store_value(
                encoder,
                &work.kv_f32,
                &work.kv.value,
                BLOCK_SIZE,
                0,
                u32::MAX as usize,
            );
            attend(encoder, work, cache, session.position, session.length);
            encoder.linear(
                &layer.output,
                &work.attention,
                &work.projection,
                BLOCK_SIZE,
                HIDDEN,
                HIDDEN,
            );
            finish_convolution(
                encoder,
                work,
                &layer.attention_conv,
                &layer.post_attention_norm,
            );

            prepare_convolution(encoder, work, &layer.mlp_conv);
            encoder.linear(
                &layer.gate,
                &work.convoluted,
                &work.gate,
                BLOCK_SIZE,
                INTERMEDIATE,
                HIDDEN,
            );
            encoder.linear(
                &layer.up,
                &work.convoluted,
                &work.up,
                BLOCK_SIZE,
                INTERMEDIATE,
                HIDDEN,
            );
            encoder.dispatch(
                "dflash_swiglu",
                &[&work.gate, &work.up],
                &[],
                [BLOCK_SIZE * INTERMEDIATE / 256, 1, 1],
                256,
            );
            encoder.linear(
                &layer.down,
                &work.gate,
                &work.projection,
                BLOCK_SIZE,
                HIDDEN,
                INTERMEDIATE,
            );
            let next_norm = self
                .layers
                .get(id + 1)
                .map_or(&self.norm, |next| &next.input_norm);
            finish_convolution(encoder, work, &layer.mlp_conv, next_norm);
        }
    }
}

fn validate_config(directory: &Path) -> Result<()> {
    let path = directory.join("config.json");
    let config: Value = serde_json::from_reader(
        File::open(&path).with_context(|| format!("打开 {}", path.display()))?,
    )?;
    for (key, expected) in [
        ("/architectures", json!(["DFlash2DraftModel"])),
        ("/hidden_size", json!(HIDDEN)),
        ("/vocab_size", json!(VOCAB)),
        ("/draft_vocab_size", json!(VOCAB)),
        ("/num_hidden_layers", json!(LAYERS)),
        ("/num_attention_heads", json!(HEADS)),
        ("/num_key_value_heads", json!(KV_HEADS)),
        ("/head_dim", json!(HEAD_DIM)),
        ("/intermediate_size", json!(INTERMEDIATE)),
        ("/hidden_act", json!("silu")),
        ("/is_causal", json!(true)),
        ("/use_sliding_window", json!(true)),
        ("/sliding_window", json!(WINDOW)),
        ("/layer_types", json!(vec!["sliding_attention"; LAYERS])),
        ("/block_size", json!(BLOCK_SIZE)),
        ("/max_position_embeddings", json!(MAX_POSITIONS)),
        ("/rms_norm_eps", json!(RMS_EPS)),
        ("/rope_parameters/rope_type", json!("default")),
        ("/rope_parameters/rope_theta", json!(ROPE_THETA as u32)),
        ("/rope_parameters/partial_rotary_factor", json!(1.0)),
        ("/rope_parameters/use_fope", json!(false)),
        ("/rope_is_neox_style", json!(true)),
        ("/use_gemma_norm", json!(false)),
        ("/attention_bias", json!(false)),
        ("/has_embed_tokens", json!(false)),
        ("/dflash_config/block_size", json!(BLOCK_SIZE)),
        ("/dflash_config/target_layer_ids", json!(TARGET_LAYERS)),
        ("/dflash_config/mask_token_id", json!(MASK)),
        ("/dflash_config/attention_mode", json!("gqa")),
        ("/dflash_config/conv_kernel_size", json!(CONV_TAPS)),
        ("/dflash_config/conv_group_size", json!(CONV_GROUP)),
        ("/dflash_config/selector_rank", json!(SELECTOR_RANK)),
        ("/dflash_config/selector_top_k", json!(CANDIDATES)),
        ("/dflash_config/output_multiplier", json!(1.0)),
        ("/dflash_config/final_logit_softcapping", Value::Null),
        ("/dflash_config/projector_type", Value::Null),
        ("/dflash_config/attention_sink_bias", json!(false)),
        ("/dflash_config/attention_value_scale", Value::Null),
    ] {
        let actual = config.pointer(key);
        let matches = match (actual.and_then(Value::as_f64), expected.as_f64()) {
            (Some(actual), Some(expected)) => actual == expected,
            _ => actual == Some(&expected),
        };
        ensure!(
            matches,
            "DFlash2 配置 {key} 需要 {expected}，实际为 {:?}",
            actual
        );
    }
    Ok(())
}

fn rms(encoder: &Encoder<'_>, input: &Buffer, weight: &Buffer, output: &Buffer, rows: usize) {
    encoder.dispatch(
        "dflash_rms",
        &[input, weight, output],
        &[],
        [rows, 1, 1],
        128,
    );
}

fn norm_rope(
    encoder: &Encoder<'_>,
    input: &Buffer,
    norm: &Buffer,
    rope: &Buffer,
    output: &Buffer,
    shape: [usize; 4],
) {
    let [heads, rows, start, mask] = shape;
    encoder.dispatch(
        "dflash_norm_rope",
        &[input, norm, rope, output],
        &[heads as u32, start as u32, mask as u32],
        [heads, rows, 1],
        32,
    );
}

fn store_value(
    encoder: &Encoder<'_>,
    input: &Buffer,
    output: &Buffer,
    rows: usize,
    start: usize,
    mask: usize,
) {
    encoder.dispatch(
        "dflash_store_value",
        &[input, output],
        &[start as u32, mask as u32],
        [rows, 1, 1],
        KV_WIDTH,
    );
}

fn prepare_convolution(encoder: &Encoder<'_>, work: &DraftScratch, convolution: &Convolution) {
    encoder.linear(
        &convolution.projection,
        &work.normalized,
        &work.coefficients,
        BLOCK_SIZE,
        CONV_COEFFICIENTS,
        HIDDEN,
    );
    encoder.dispatch(
        "dflash_conv_input",
        &[
            &work.normalized,
            &work.coefficients,
            &convolution.base,
            &work.convoluted,
        ],
        &[],
        [HIDDEN / 128, BLOCK_SIZE, 1],
        128,
    );
}

fn finish_convolution(
    encoder: &Encoder<'_>,
    work: &DraftScratch,
    convolution: &Convolution,
    norm: &Buffer,
) {
    encoder.dispatch(
        "dflash_conv_add_rms",
        &[
            &work.projection,
            &work.coefficients,
            &convolution.base,
            &work.residual,
            norm,
            &work.normalized,
        ],
        &[],
        [BLOCK_SIZE, 1, 1],
        128,
    );
}

fn attend(encoder: &Encoder<'_>, work: &DraftScratch, cache: &Kv, position: usize, length: usize) {
    let parts = (length + BLOCK_SIZE).min(WINDOW).div_ceil(ATTENTION_PART);
    let params = [position as u32, length as u32, parts as u32];
    encoder.dispatch(
        "dflash_attend_parts",
        &[
            &work.q,
            &cache.key,
            &cache.value,
            &work.kv.key,
            &work.kv.value,
            &work.attention_parts,
        ],
        &params,
        [HEADS, BLOCK_SIZE, parts],
        32,
    );
    encoder.dispatch(
        "dflash_attend_merge",
        &[&work.attention_parts, &work.attention],
        &params,
        [HEADS, BLOCK_SIZE, 1],
        32,
    );
}

fn topk<'a>(encoder: &Encoder<'_>, work: &'a DraftScratch) -> &'a Buffer {
    encoder.dispatch(
        "dflash_topk_logits",
        &[&work.logits.slice(VOCAB * 4), &work.topk[0]],
        &[],
        [TOPK_TILES, PROPOSALS, 1],
        32,
    );
    let mut tiles = TOPK_TILES;
    let mut input = 0;
    while tiles > 1 {
        let width = tiles * CANDIDATES;
        tiles = width.div_ceil(TOPK_TILE);
        encoder.dispatch(
            "dflash_topk_merge",
            &[&work.topk[input], &work.topk[1 - input]],
            &[width as u32, tiles as u32],
            [tiles, PROPOSALS, 1],
            32,
        );
        input = 1 - input;
    }
    &work.topk[input]
}
