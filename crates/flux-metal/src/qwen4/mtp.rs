use anyhow::{Result, ensure};
use flux_models::qwen4::{HIDDEN, STREAMS};

use super::attention::AttentionState;
use super::layers::{FullAttention, Mixer, inject};
use super::moe::Moe;
use super::weights::{Embedding, Mapped};
use super::{Batch, WIDTH, Work};
use crate::dense::Matrix;
use crate::device::{Buffer, Encoder, Gpu};
use crate::{Options, Proposal};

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
    kv: AttentionState,
    previous: Buffer,
}

impl MtpState {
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

    pub fn propose(
        &self,
        gpu: &Gpu,
        work: &Work,
        state: &mut MtpState,
        head: &Matrix,
        anchor: u32,
        depth: usize,
    ) -> Result<Proposal> {
        let anchor_end = state.kv.len() + 1;
        let mut draft = Proposal {
            tokens: Vec::with_capacity(depth),
            distributions: Vec::with_capacity(depth),
            gpu_seconds: 0.0,
        };
        let mut confidence = 1.;
        let mut token = anchor;
        for step in 0..depth {
            self.embedding.gather(&[token], &work.embeddings);
            let (id, probability, seconds) = self.predict(gpu, work, state, head, step == 0)?;
            draft.tokens.push(id);
            // 置信度只控制深度。接受与修正使用实际的确定性草稿分布。
            draft.distributions.push(vec![(id, 1.)]);
            draft.gpu_seconds += seconds;
            token = id;
            confidence *= probability;
            if confidence < 0.5 {
                break;
            }
        }
        // 锚点已经由主模型确定。后续位置的缓存由验证后的主模型特征重建。
        state.kv.truncate(anchor_end)?;
        Ok(draft)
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
        let previous = if first {
            &state.previous
        } else {
            &work.streams
        };
        self.fuse(&enc, work, previous, 1, 0, &work.streams);
        self.input.mix(&enc, work, &work.streams, 1, None);
        self.attention.encode(&enc, work, &state.kv, batch, false);
        inject(&enc, work, 1);
        self.post.mix(&enc, work, &work.streams, 1, None);
        let time = self
            .moe
            .encode(&mut enc, &work.moe, &work.mixed, &work.block, 1)?;
        inject(&enc, work, 1);
        self.mixer.mix(&enc, work, &work.streams, 1, None);
        head.encode(&enc, &work.mixed, &work.logits, 1);
        work.greedy(&enc, 1, head.outputs, [u32::MAX; 2]);
        let blocks = head.outputs.div_ceil(2048);
        enc.dispatch(
            "draft_mass",
            &[&work.logits, &work.winners, &work.top],
            &[head.outputs as u32],
            [blocks, 1, 1],
            256,
        );
        let gpu_seconds = time + enc.finish()?;
        let id = work.winners.read::<u32>(1)[0];
        ensure!(id != u32::MAX, "MTP 缺少有限的候选分数");
        let mass = work.top.read::<f32>(blocks).into_iter().sum::<f32>();
        Ok((id, mass.recip(), gpu_seconds))
    }
}
