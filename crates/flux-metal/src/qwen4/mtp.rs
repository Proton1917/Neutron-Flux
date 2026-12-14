use anyhow::{Result, ensure};
use flux_models::qwen4::{HIDDEN, STREAMS, VOCAB};

use super::attention::AttentionState;
use super::layers::{FullAttention, Mixer, inject};
use super::moe::Moe;
use super::weights::Mapped;
use super::{Batch, WIDTH, Work};
use crate::device::{Buffer, Encoder, Gpu};
use crate::{Options, Proposal};

pub(super) struct Mtp {
    norm_embedding: Buffer,
    norm_hidden: Buffer,
    fc_embedding: Buffer,
    fc_hidden: Buffer,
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
    pub fn load(gpu: &Gpu, weights: &Mapped<'_>) -> Result<Self> {
        Ok(Self {
            norm_embedding: weights.bf16("mtp.pre_fc_norm_embedding.weight", &[HIDDEN])?,
            norm_hidden: weights.bf16("mtp.pre_fc_norm_hidden.weight", &[WIDTH])?,
            fc_embedding: weights.bf16("mtp.fc_embedding.weight", &[HIDDEN, HIDDEN])?,
            fc_hidden: weights.bf16("mtp.fc_hidden.weight", &[HIDDEN, HIDDEN])?,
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
        state: &MtpState,
        rows: usize,
        skip: usize,
        output: &Buffer,
    ) {
        enc.dispatch(
            "mtp_prepare",
            &[
                &work.embeddings.slice(skip * HIDDEN * 2),
                &state.previous,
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
        enc.linear(
            &self.fc_embedding,
            &work.mixed,
            &work.block,
            rows,
            HIDDEN,
            HIDDEN,
        );
        enc.linear(
            &self.fc_hidden,
            &work.normalized,
            &work.qkv,
            rows * STREAMS,
            HIDDEN,
            HIDDEN,
        );
        enc.dispatch(
            "mtp_add",
            &[&work.block, &work.qkv, output],
            &[],
            [rows * 8, 1, 1],
            256,
        );
    }

    pub fn extend(
        &self,
        gpu: &Gpu,
        work: &Work,
        state: &mut MtpState,
        position: usize,
        count: usize,
    ) -> Result<f64> {
        // 每个位置把主干混合前的隐藏状态与下一个 token 配对。已预测的锚点保留在 KV 中。
        let pos = state.kv.len();
        let rows = (position + count - 1)
            .checked_sub(pos)
            .ok_or_else(|| anyhow::anyhow!("MTP 状态领先于主模型"))?;
        ensure!(rows <= count, "MTP 缺少前一块的状态");
        let mut gpu_time = 0.0;
        if rows > 0 {
            state.kv.prepare(gpu, pos, rows)?;
            let enc = gpu.encoder()?;
            self.fuse(&enc, work, state, rows, count - rows, &work.gates);
            self.input.mix(&enc, work, &work.gates, rows, None);
            self.attention.encode(
                &enc,
                work,
                &state.kv,
                Batch {
                    position: pos,
                    rows,
                    verify: false,
                },
            );
            gpu_time = enc.finish()?;
        }
        state
            .previous
            .copy_from(&work.streams.slice((count - 1) * WIDTH * 4), WIDTH * 4);
        Ok(gpu_time)
    }

    pub fn predict(
        &self,
        gpu: &Gpu,
        work: &Work,
        state: &mut MtpState,
        position: usize,
        head: &Buffer,
    ) -> Result<Proposal> {
        ensure!(state.kv.len() + 1 == position, "MTP 草稿位置与主模型有差异");
        let batch = Batch {
            position: position - 1,
            rows: 1,
            verify: false,
        };
        state.kv.prepare(gpu, batch.position, 1)?;
        let mut enc = gpu.encoder()?;
        self.fuse(&enc, work, state, 1, 0, &work.streams);
        self.input.mix(&enc, work, &work.streams, 1, None);
        self.attention.encode(&enc, work, &state.kv, batch);
        inject(&enc, work, 1);
        self.post.mix(&enc, work, &work.streams, 1, None);
        let time = self
            .moe
            .encode(&mut enc, &work.moe, &work.mixed, &work.block, 1)?;
        inject(&enc, work, 1);
        self.mixer.mix(&enc, work, &work.streams, 1, None);
        enc.linear(head, &work.mixed, &work.logits, 1, VOCAB, HIDDEN);
        let gpu_seconds = time + enc.finish()?;
        let logits = work.logits.read::<f32>(VOCAB);
        let id = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        // 使用确定性草稿分布。随机目标仍按接受与残差分布校正。
        Ok(Proposal {
            tokens: vec![id],
            distributions: vec![vec![(id, 1.0)]],
            gpu_seconds,
        })
    }
}
