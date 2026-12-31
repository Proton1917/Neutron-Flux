use anyhow::{Context, Result, ensure};
use flux_models::qwen4::{HIDDEN, STREAMS};

use super::attention::AttentionState;
use super::layers::{FullAttention, Mixer};
use super::moe::Moe;
use super::weights::{Embedding, Mapped};
use super::{Batch, WIDTH, Work};
use crate::dense::{Matrix, TOPK_MAX, TopEntry};
use crate::device::{Buffer, Encoder, Gpu};
use crate::{DraftPlan, Options, Proposal};

pub(super) struct Mtp {
    embedding: Embedding,
    norm_embedding: Buffer,
    norm_hidden: Buffer,
    fc_embedding: Matrix,
    fc_hidden: Matrix,
    input: Mixer,
    attention: FullAttention,
    post: Mixer,
    moe: Moe,
    mixer: Mixer,
}

pub(super) struct MtpState {
    pub(super) kv: AttentionState,
    previous: Buffer,
}

impl MtpState {
    pub(super) const BASE_BYTES: usize = WIDTH * size_of::<f32>() + AttentionState::BASE_BYTES;

    pub(super) fn private_bytes(&self) -> usize {
        self.previous.len() + self.kv.private_bytes()
    }

    pub fn position(&self) -> usize {
        self.kv.len() + 1
    }

    pub fn truncate(&mut self, end: usize, streams: &Buffer) -> Result<()> {
        self.kv.truncate(end - 1)?;
        self.previous.copy_from(streams, WIDTH * 4);
        Ok(())
    }

    pub fn new(gpu: &Gpu, options: &Options) -> Result<Self> {
        Ok(Self {
            kv: AttentionState::new(gpu, options.context_length, options.kv)?,
            previous: gpu.alloc(WIDTH * 4)?,
        })
    }

    pub fn fork(&self, gpu: &Gpu) -> Result<Self> {
        let previous = gpu.alloc(self.previous.len())?;
        previous.copy_from(&self.previous, self.previous.len());
        Ok(Self {
            kv: self.kv.clone(),
            previous,
        })
    }
}

impl Mtp {
    pub fn load(gpu: &Gpu, weights: &Mapped<'_>, embedding: &Embedding) -> Result<Self> {
        Ok(Self {
            embedding: embedding.clone(),
            norm_embedding: weights.bf16("mtp.pre_fc_norm_embedding.weight", &[HIDDEN])?,
            norm_hidden: weights.bf16("mtp.pre_fc_norm_hidden.weight", &[WIDTH])?,
            fc_embedding: weights.matrix("mtp.fc_embedding", HIDDEN, HIDDEN)?,
            fc_hidden: weights.matrix("mtp.fc_hidden", HIDDEN, HIDDEN)?,
            input: Mixer::load(weights, "mtp.layers.0.attn_hyper_connection", true)?,
            attention: FullAttention::load(weights, "mtp.layers.0.self_attn")?,
            post: Mixer::load(weights, "mtp.layers.0.mlp_hyper_connection", true)?,
            moe: Moe::load(gpu, weights, "mtp.layers.0.mlp", true, None)?,
            mixer: Mixer::load(weights, "mtp.hyper_connection_mixer", false)?,
        })
    }

    fn fuse(
        &self,
        enc: &Encoder<'_>,
        work: &Work,
        previous: &Buffer,
        rows: usize,
        skip: usize,
        output: &Buffer,
    ) {
        enc.dispatch(
            "mtp_prepare",
            &[
                &work.embeddings.slice(skip * HIDDEN * 2),
                previous,
                &work.streams,
                &self.norm_embedding,
                &self.norm_hidden,
                &work.mixed,
                &work.normalized,
            ],
            &[u32::from(skip == 0)],
            [rows, 1, 1],
            256,
        );
        self.fc_embedding
            .encode(enc, &work.mixed, &work.block, rows);
        self.fc_hidden
            .encode(enc, &work.normalized, &work.qkv, rows * STREAMS);
        enc.dispatch(
            "mtp_add",
            &[&work.block, &work.qkv, output],
            &[],
            [rows * 8, 1, 1],
            256,
        );
    }

    pub fn encode_extend(
        &self,
        gpu: &Gpu,
        enc: &Encoder<'_>,
        work: &Work,
        state: &mut MtpState,
        position: usize,
        count: usize,
    ) -> Result<()> {
        // 每个位置把主干混合前的隐藏状态与下一个 token 配对。已预测的锚点保留在 KV 中。
        let pos = state.kv.len();
        let rows = (position + count - 1)
            .checked_sub(pos)
            .ok_or_else(|| anyhow::anyhow!("MTP 状态领先于主模型"))?;
        ensure!(rows <= count, "MTP 缺少前一块的状态");
        if rows > 0 {
            state.kv.prepare(gpu, pos, rows)?;
            self.fuse(enc, work, &state.previous, rows, count - rows, &work.gates);
            self.input.mix(enc, work, &work.gates, rows, None);
            self.attention.encode(
                enc,
                work,
                &state.kv,
                Batch {
                    position: pos,
                    rows,
                    verify: false,
                },
                true,
            );
        }
        enc.dispatch(
            "mtp_remember",
            &[
                &work.streams.slice((count - 1) * WIDTH * 4),
                &state.previous,
            ],
            &[],
            [WIDTH / (4 * 256), 1, 1],
            256,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose(
        &self,
        gpu: &Gpu,
        work: &Work,
        state: &mut MtpState,
        head: &Matrix,
        anchor: u32,
        sampling: &flux_core::Sampling,
        uniforms: &[f32],
        plan: DraftPlan,
    ) -> Result<Proposal> {
        let anchor_end = state.position();
        let depth = plan.depth;
        let mut draft = Proposal {
            tokens: Vec::with_capacity(depth),
            parents: Vec::new(),
            distributions: Vec::with_capacity(depth),
            gpu_seconds: 0.0,
        };
        let temperature = sampling.temperature;
        if temperature > 0.0 {
            ensure!(
                temperature.is_finite() && uniforms.len() >= depth,
                "MTP 温度采样参数无效"
            );
            let draft_k = if sampling.top_k == 0 {
                TOPK_MAX
            } else {
                sampling.top_k.clamp(1, TOPK_MAX)
            };
            // 单层 MTP 的输出分布略平于 40 层主干；轻微锐化草稿温度提高重合度且保持无损。
            let draft_temp = temperature * 0.85;
            let (keep, extend) = if plan.high_acceptance {
                (0.30, 0.88)
            } else {
                (0.50, 0.98)
            };
            let mut confidence = 1.0f32;
            let mut token = anchor;
            for &uniform in uniforms.iter().take(depth) {
                self.embedding.gather(&[token], &work.embeddings);
                let (entries, seconds) = self.predict_top_k(
                    gpu,
                    work,
                    state,
                    head,
                    draft.tokens.is_empty(),
                    draft_k,
                    [u32::MAX; 2],
                )?;
                draft.gpu_seconds += seconds;
                let sampled =
                    sample_draft(&entries, temperature, draft_temp, sampling.top_p, uniform)?;
                confidence *= sampled.top1_prob;
                if confidence < keep {
                    break;
                }
                draft.tokens.push(sampled.id);
                draft.distributions.push(sampled.distribution);
                token = sampled.id;
                if confidence < extend {
                    break;
                }
            }
            // 锚点已经由主模型确定。后续位置的缓存由验证后的主模型特征重建。
            state.kv.truncate(anchor_end)?;
            return Ok(draft);
        }

        let (keep, extend) = if plan.high_acceptance {
            (0.3, 0.9)
        } else {
            (0.55, 0.99)
        };
        let mut confidence = 1.;
        let mut token = anchor;
        for step in 0..depth {
            self.embedding.gather(&[token], &work.embeddings);
            let (id, probability, seconds) = self.predict(gpu, work, state, head, step == 0)?;
            draft.gpu_seconds += seconds;
            confidence *= probability;
            // 低置信度的尾词会增加整轮的专家读取。只为最有把握的前缀继续递归预测。
            if confidence < keep {
                break;
            }
            draft.tokens.push(id);
            draft.distributions.push(vec![(id, 1.)]);
            token = id;
            if confidence < extend {
                break;
            }
        }
        // 锚点已经由主模型确定。后续位置的缓存由验证后的主模型特征重建。
        state.kv.truncate(anchor_end)?;
        Ok(draft)
    }

    fn encode_step<'a>(
        &self,
        enc: &mut Encoder<'a>,
        work: &Work,
        state: &MtpState,
        head: &Matrix,
        batch: Batch,
        first: bool,
    ) -> Result<f64> {
        let previous = if first {
            &state.previous
        } else {
            &work.streams
        };
        self.fuse(enc, work, previous, 1, 0, &work.streams);
        self.input.mix(enc, work, &work.streams, 1, None);
        self.attention.encode(enc, work, &state.kv, batch, false);
        self.post.inject_normalize(enc, work, 1);
        self.post.mix_normalized(enc, work, 1, None);
        let time = self
            .moe
            .encode(enc, &work.moe, &work.mixed, &work.block, 1)?;
        self.mixer.inject_normalize(enc, work, 1);
        self.mixer.mix_normalized(enc, work, 1, None);
        head.draft_token(enc, &work.mixed, &work.logits);
        Ok(time)
    }

    fn predict(
        &self,
        gpu: &Gpu,
        work: &Work,
        state: &mut MtpState,
        head: &Matrix,
        first: bool,
    ) -> Result<(u32, f32, f64)> {
        let batch = Batch {
            position: state.kv.len(),
            rows: 1,
            verify: false,
        };
        state.kv.prepare(gpu, batch.position, 1)?;
        let mut enc = gpu.encoder()?;
        let time = self.encode_step(&mut enc, work, state, head, batch, first)?;
        let blocks = head.outputs.div_ceil(2048);
        enc.dispatch(
            "greedy_tiles_mass",
            &[&work.logits, &work.top],
            &[head.outputs as u32],
            [blocks, 1, 1],
            256,
        );
        enc.dispatch(
            "greedy_tokens_mass",
            &[&work.top, &work.winners],
            &[blocks as u32],
            [1, 1, 1],
            32,
        );
        let gpu_seconds = time + enc.finish()?;
        let result = work.winners.read::<u32>(2);
        let id = result[0];
        ensure!(id != u32::MAX, "MTP 缺少有限的候选分数");
        let mass = f32::from_bits(result[1]);
        Ok((id, mass.recip(), gpu_seconds))
    }

    #[allow(clippy::too_many_arguments)]
    fn predict_top_k(
        &self,
        gpu: &Gpu,
        work: &Work,
        state: &mut MtpState,
        head: &Matrix,
        first: bool,
        k: usize,
        mask: [u32; 2],
    ) -> Result<(Vec<TopEntry>, f64)> {
        let batch = Batch {
            position: state.kv.len(),
            rows: 1,
            verify: false,
        };
        state.kv.prepare(gpu, batch.position, 1)?;
        let mut enc = gpu.encoder()?;
        let time = self.encode_step(&mut enc, work, state, head, batch, first)?;
        enc.top_k(
            &work.logits,
            &work.topk_tiles,
            &work.topk_out,
            1,
            head.outputs,
            k,
            mask,
        );
        let gpu_seconds = time + enc.finish()?;
        Ok((work.topk_out.read::<TopEntry>(k), gpu_seconds))
    }
}

struct SampledDraft {
    id: u32,
    top1_prob: f32,
    distribution: Vec<(u32, f32)>,
}

fn sample_draft(
    entries: &[TopEntry],
    target_temp: f32,
    draft_temp: f32,
    top_p: f32,
    uniform: f32,
) -> Result<SampledDraft> {
    let mut candidates: Vec<(u32, f64)> = entries
        .iter()
        .filter(|e| e.token != u32::MAX && e.score > f32::NEG_INFINITY)
        .map(|e| (e.token, f64::from(e.score)))
        .collect();
    let max = candidates
        .first()
        .map(|&(_, s)| s)
        .context("MTP 缺少有限的候选分数")?;
    ensure!(max.is_finite(), "MTP 缺少有限的候选分数");
    // 先按目标温度估计主候选置信度，用于一致的早停判定。
    let t_mass: f64 = candidates
        .iter()
        .map(|&(_, s)| ((s - max) / f64::from(target_temp)).exp())
        .sum();
    let top1_prob = (1.0 / t_mass) as f32;
    let temp = f64::from(draft_temp);
    let mut mass = 0.0;
    for (_, score) in &mut candidates {
        *score = ((*score - max) / temp).exp();
        mass += *score;
    }
    if top_p < 1.0 {
        let cutoff = f64::from(top_p) * mass;
        mass = 0.0;
        for (index, &(_, weight)) in candidates.iter().enumerate() {
            mass += weight;
            if mass >= cutoff {
                candidates.truncate(index + 1);
                break;
            }
        }
    }
    let mut distribution = Vec::with_capacity(candidates.len());
    let mut total = 0.0;
    for (id, weight) in candidates {
        let prob = (weight / mass) as f32;
        if prob > 0.0 {
            distribution.push((id, prob));
            total += f64::from(prob);
        }
    }
    ensure!(
        !distribution.is_empty() && total > 0.0,
        "MTP 缺少有效的草稿概率分布"
    );
    let mut threshold = f64::from(uniform) * total;
    let mut chosen = distribution[0].0;
    for &(id, prob) in &distribution {
        chosen = id;
        threshold -= f64::from(prob);
        if threshold < 0.0 {
            break;
        }
    }
    Ok(SampledDraft {
        id: chosen,
        top1_prob,
        distribution,
    })
}
