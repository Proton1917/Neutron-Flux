use anyhow::Result;
use flux_models::qwen4::HIDDEN;

use super::layers::remember;
use super::weights::Mapped;
use super::{Batch, WIDTH, Work};
use crate::dense::Matrix;
use crate::device::{Buffer, Encoder, Gpu};

pub(super) const STATE_BYTES: usize = 32 * 128 * 128 * 4;
pub(super) const HISTORY_BYTES: usize = 16 * WIDTH * 4;
const BLOCK: usize = 8;

pub(super) struct Gdn {
    qkv: Matrix,
    z: Matrix,
    a: Matrix,
    b: Matrix,
    decay: Buffer,
    bias: Buffer,
    conv: Buffer,
    norm: Buffer,
    out: Matrix,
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
            qkv: weights.matrix(&format!("{prefix}.in_proj_qkv"), WIDTH, HIDDEN)?,
            z: weights.matrix(&format!("{prefix}.in_proj_z"), 4096, HIDDEN)?,
            a: weights.matrix(&format!("{prefix}.in_proj_a"), 32, HIDDEN)?,
            b: weights.matrix(&format!("{prefix}.in_proj_b"), 32, HIDDEN)?,
            decay: tensor("A_log", &[32])?,
            bias: tensor("dt_bias", &[32])?,
            conv: weights.conv(&format!("{prefix}.conv1d.weight"), WIDTH)?,
            norm: tensor("norm.weight", &[128])?,
            out: weights.matrix(&format!("{prefix}.out_proj"), HIDDEN, 4096)?,
        })
    }

    pub fn encode(
        &self,
        enc: &mut Encoder<'_>,
        work: &Work,
        state: &Buffer,
        history: &Buffer,
        layer: usize,
        batch: Batch,
    ) -> Result<f64> {
        let n = batch.rows;
        let state = state.range(layer * STATE_BYTES, STATE_BYTES);
        let history = history.range(layer * HISTORY_BYTES, HISTORY_BYTES);
        self.qkv.encode(enc, &work.mixed, &work.qkv, n);
        self.z.encode(enc, &work.mixed, &work.z, n);
        self.a.encode(enc, &work.mixed, &work.k, n);
        self.b.encode(enc, &work.mixed, &work.v, n);
        let mut seconds = enc.mark("gdn_input", 0.)?;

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
        seconds += enc.mark("gdn_recurrence", 0.)?;
        self.out.encode(enc, &work.core, &work.block, n);
        Ok(seconds)
    }
}
