use anyhow::Result;
use flux_models::qwen4::{HIDDEN, STREAMS};

use super::attention::AttentionState;
use super::weights::Mapped;
use super::{Batch, WIDTH, Work};
use crate::device::{Buffer, Encoder};

pub(super) struct Mixer {
    norm: Buffer,
    down: Buffer,
    up: Buffer,
    inject: Option<Buffer>,
}

impl Mixer {
    pub fn load(weights: &Mapped<'_>, prefix: &str, residual: bool) -> Result<Self> {
        let weight =
            |name, shape: &[usize]| weights.bf16(&format!("{prefix}.{name}.weight"), shape);
        Ok(Self {
            norm: weight("hc_norm", &[WIDTH])?,
            down: weight("input_mix_weight_down", &[256, WIDTH])?,
            up: weight("input_mix_weight_up", &[WIDTH, 256])?,
            inject: residual
                .then(|| weight("block_inject_weight", &[STREAMS, WIDTH]))
                .transpose()?,
        })
    }

    pub fn mix(
        &self,
        enc: &Encoder<'_>,
        work: &Work,
        input: &Buffer,
        rows: usize,
        tap: Option<usize>,
    ) {
        enc.dispatch(
            "hc_rms",
            &[input, &self.norm, &work.normalized],
            &[],
            [rows * STREAMS, 1, 1],
            256,
        );
        enc.linear(&self.down, &work.normalized, &work.low, rows, 256, WIDTH);
        if let Some(weight) = self.inject.as_ref() {
            enc.linear(weight, &work.normalized, &work.gains, rows, STREAMS, WIDTH);
        }
        enc.dispatch("hc_silu", &[&work.low], &[], [rows, 1, 1], 64);
        enc.linear(&self.up, &work.low, &work.gates, rows, WIDTH, 256);
        enc.dispatch(
            "hc_mix",
            &[&work.normalized, &work.gates, &work.mixed, &work.features],
            &[tap.map_or(u32::MAX, |index| index as u32)],
            [rows * 2, 1, 1],
            256,
        );
    }
}

pub(super) fn inject(enc: &Encoder<'_>, work: &Work, rows: usize) {
    enc.dispatch(
        "hc_inject",
        &[&work.streams, &work.block, &work.gains],
        &[],
        [rows * 2, 1, 1],
        256,
    );
}

pub(super) fn remember(enc: &Encoder<'_>, source: &Buffer, ring: &Buffer, batch: Batch) {
    let capacity = ring.len() / (WIDTH * 4);
    let count = batch.rows.min(capacity);
    let params = [
        batch.position as u32,
        (batch.rows - count) as u32,
        capacity as u32,
        0,
    ];
    enc.dispatch(
        "save_history",
        &[source, ring],
        &params,
        [count * 8, 1, 1],
        256,
    );
}

pub(super) struct Ple {
    key: Buffer,
    value: Buffer,
    norm_query: Buffer,
    norm_key: Buffer,
    norm_conv: Buffer,
    conv: Buffer,
}

impl Ple {
    pub fn load(weights: &Mapped<'_>, prefix: &str) -> Result<Self> {
        let weight =
            |name, shape: &[usize]| weights.bf16(&format!("{prefix}.{name}.weight"), shape);
        Ok(Self {
            key: weight("key_proj", &[WIDTH, HIDDEN])?,
            value: weight("value_proj", &[HIDDEN, HIDDEN])?,
            norm_query: weight("norm_query", &[WIDTH])?,
            norm_key: weight("norm_key", &[WIDTH])?,
            norm_conv: weight("norm_conv", &[WIDTH])?,
            conv: weight("conv1d", &[WIDTH, 1, 4])?,
        })
    }

    pub fn encode(&self, enc: &Encoder<'_>, work: &Work, history: &Buffer, batch: Batch) {
        let n = batch.rows;
        enc.dispatch(
            "ple_unpack",
            &[&work.ple_rows, &work.mixed],
            &[],
            [n * 4, 1, 1],
            256,
        );
        enc.linear(&self.key, &work.mixed, &work.qkv, n, WIDTH, HIDDEN);
        enc.linear(&self.value, &work.mixed, &work.block, n, HIDDEN, HIDDEN);
        enc.dispatch(
            "ple_gate",
            &[
                &work.streams,
                &work.qkv,
                &work.block,
                &self.norm_query,
                &self.norm_key,
                &self.norm_conv,
                &work.gates,
                &work.normalized,
            ],
            &[],
            [n * STREAMS, 1, 1],
            256,
        );
        enc.dispatch(
            "ple_conv",
            &[
                &work.streams,
                &work.normalized,
                &work.gates,
                history,
                &self.conv,
            ],
            &[batch.position as u32],
            [n * WIDTH / 256, 1, 1],
            256,
        );
        remember(enc, &work.normalized, history, batch);
    }
}

pub(super) struct FullAttention {
    q: Buffer,
    k: Buffer,
    v: Buffer,
    index: Buffer,
    out: Buffer,
    q_norm: Buffer,
    k_norm: Buffer,
    index_q: Buffer,
    index_k: Buffer,
}

impl FullAttention {
    pub fn load(weights: &Mapped<'_>, prefix: &str) -> Result<Self> {
        let weight =
            |name, shape: &[usize]| weights.bf16(&format!("{prefix}.{name}.weight"), shape);
        Ok(Self {
            q: weight("q_proj", &[8192, HIDDEN])?,
            k: weight("k_proj", &[512, HIDDEN])?,
            v: weight("v_proj", &[512, HIDDEN])?,
            out: weight("o_proj", &[HIDDEN, 4096])?,
            index: weight("indexer.index_qk_proj", &[640, HIDDEN])?,
            q_norm: weight("q_norm", &[256])?,
            k_norm: weight("k_norm", &[256])?,
            index_q: weight("indexer.q_layernorm", &[128])?,
            index_k: weight("indexer.k_layernorm", &[128])?,
        })
    }

    pub fn encode(&self, enc: &Encoder<'_>, work: &Work, state: &AttentionState, batch: Batch) {
        let n = batch.rows;
        enc.linear(&self.q, &work.mixed, &work.qkv, n, 8192, HIDDEN);
        enc.linear(&self.k, &work.mixed, &work.k, n, 512, HIDDEN);
        enc.linear(&self.v, &work.mixed, &work.v, n, 512, HIDDEN);
        enc.linear(&self.index, &work.mixed, &work.index, n, 640, HIDDEN);
        state.encode(
            enc,
            &work.attention,
            batch.position,
            n,
            &work.qkv,
            &work.k,
            &work.v,
            &work.index,
            &self.q_norm,
            &self.k_norm,
            &self.index_q,
            &self.index_k,
            &work.core,
        );
        enc.linear(&self.out, &work.core, &work.block, n, HIDDEN, 4096);
    }
}
