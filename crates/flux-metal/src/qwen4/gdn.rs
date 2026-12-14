use anyhow::Result;
use flux_models::qwen4::HIDDEN;

use super::layers::remember;
use super::weights::Mapped;
use super::{Batch, WIDTH, Work};
use crate::device::{Buffer, Encoder, Gpu};

pub(super) const STATE_BYTES: usize = 32 * 128 * 128 * 4;
pub(super) const HISTORY_BYTES: usize = 16 * WIDTH * 4;
const BLOCK: usize = 8;

pub(super) struct Gdn {
    qkv: Buffer,
    z: Buffer,
    a: Buffer,
    b: Buffer,
    decay: Buffer,
    bias: Buffer,
    conv: Buffer,
    norm: Buffer,
    out: Buffer,
}

pub(super) struct Verification {
    qkv: Buffer,
    gates: Buffer,
    updates: Buffer,
}

impl Verification {
    pub fn new(gpu: &Gpu, layers: usize) -> Result<Self> {
        let floats = |width| gpu.alloc(layers * BLOCK * width * 4);
        Ok(Self {
            qkv: floats(WIDTH)?,
            gates: floats(64)?,
            updates: floats(4096)?,
        })
    }

    pub fn commit(&self, enc: &Encoder<'_>, state: &Buffer, count: usize) {
        enc.dispatch(
            "gdn_commit",
            &[&self.qkv, &self.gates, state, &self.updates],
            &[count as u32],
            [state.len() / (16 * 256), 1, 1],
            256,
        );
    }
}

impl Gdn {
    pub fn load(weights: &Mapped<'_>, prefix: &str) -> Result<Self> {
        let tensor = |name, shape: &[usize]| weights.bf16(&format!("{prefix}.{name}"), shape);
        Ok(Self {
            qkv: tensor("in_proj_qkv.weight", &[WIDTH, HIDDEN])?,
            z: tensor("in_proj_z.weight", &[4096, HIDDEN])?,
            a: tensor("in_proj_a.weight", &[32, HIDDEN])?,
            b: tensor("in_proj_b.weight", &[32, HIDDEN])?,
            decay: tensor("A_log", &[32])?,
            bias: tensor("dt_bias", &[32])?,
            conv: tensor("conv1d.weight", &[WIDTH, 1, 4])?,
            norm: tensor("norm.weight", &[128])?,
            out: tensor("out_proj.weight", &[HIDDEN, 4096])?,
        })
    }

    pub fn encode(
        &self,
        enc: &Encoder<'_>,
        work: &Work,
        state: &Buffer,
        history: &Buffer,
        layer: usize,
        batch: Batch,
    ) {
        let n = batch.rows;
        let state = state.range(layer * STATE_BYTES, STATE_BYTES);
        let history = history.range(layer * HISTORY_BYTES, HISTORY_BYTES);
        enc.linear(&self.qkv, &work.mixed, &work.qkv, n, WIDTH, HIDDEN);
        enc.linear(&self.z, &work.mixed, &work.z, n, 4096, HIDDEN);
        enc.linear(&self.a, &work.mixed, &work.k, n, 32, HIDDEN);
        enc.linear(&self.b, &work.mixed, &work.v, n, 32, HIDDEN);

        let (qkv, params, updates);
        let (projected, gates, delta) = if batch.verify {
            let scratch = &work.verify;
            qkv = scratch.qkv.slice(layer * BLOCK * WIDTH * 4);
            params = scratch.gates.slice(layer * BLOCK * 64 * 4);
            updates = scratch.updates.slice(layer * BLOCK * 4096 * 4);
            (&qkv, &params, &updates)
        } else {
            (&work.normalized, &work.index, &work.verify.updates)
        };
        enc.dispatch(
            "gdn_conv",
            &[
                &work.qkv,
                &self.conv,
                &history,
                &work.k,
                &work.v,
                &self.decay,
                &self.bias,
                projected,
                gates,
            ],
            &[batch.position as u32],
            [16, n, 1],
            128,
        );
        remember(enc, &work.qkv, &history, batch);
        enc.dispatch(
            "gdn_scan",
            &[projected, gates, &state, &work.core, delta],
            &[n as u32, u32::from(batch.verify)],
            [1024, 1, 1],
            128,
        );
        enc.dispatch(
            "gdn_gate",
            &[&work.core, &work.z, &self.norm],
            &[],
            [n * 8, 1, 1],
            128,
        );
        enc.linear(&self.out, &work.core, &work.block, n, HIDDEN, 4096);
    }
}
