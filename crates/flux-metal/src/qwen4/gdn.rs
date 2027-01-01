use anyhow::Result;
use flux_models::qwen4::HIDDEN;

use super::layers::remember;
use super::weights::Mapped;
use super::{Batch, State, WIDTH, Work};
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
    pub(super) data: Buffer,
    pub(super) accepted: usize,
}

impl Verification {
    const STRIDE: usize = BLOCK * (2048 + 64 + 4096) * size_of::<f32>();

    pub fn new(gpu: &Gpu, layers: usize) -> Result<Self> {
        Ok(Self {
            data: gpu.alloc(layers * Self::STRIDE)?,
            accepted: 0,
        })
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
        session: &State,
        layer: usize,
        batch: Batch,
    ) -> Result<f64> {
        let n = batch.rows;
        let state = session.recurrent.range(layer * STATE_BYTES, STATE_BYTES);
        let history = session.conv.range(layer * HISTORY_BYTES, HISTORY_BYTES);
        work.project_inputs(
            enc,
            n,
            [
                (&self.qkv, &work.qkv),
                (&self.z, &work.z),
                (&self.a, &work.k),
                (&self.b, &work.v),
            ],
            true,
        );
        let mut seconds = enc.mark("gdn_input", 0.)?;
        let offset = layer * Verification::STRIDE;
        let prior = session.deferred.as_ref().unwrap_or(&work.verify);
        if n <= BLOCK {
            enc.dispatch(
                "gdn_short",
                &[
                    &work.qkv,
                    &self.conv,
                    &history,
                    &work.k,
                    &work.v,
                    &self.decay,
                    &self.bias,
                    &work.z,
                    &self.norm,
                    &state,
                    &work.core,
                    &prior.data.slice(offset),
                    &work.verify.data.slice(offset),
                ],
                &[
                    batch.position as u32,
                    n as u32,
                    u32::from(batch.verify),
                    prior.accepted as u32,
                ],
                [32, 1, 1],
                512,
            );
        } else {
            debug_assert!(!batch.verify);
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
                    &work.normalized,
                    &work.index,
                ],
                &[batch.position as u32],
                [16, n, 1],
                128,
            );
            remember(enc, &work.qkv, &history, batch);
            let (scan, columns) = if n >= 32 {
                ("gdn_scan_four", 4)
            } else {
                ("gdn_scan", 1)
            };
            enc.dispatch(
                scan,
                &[
                    &work.normalized,
                    &work.index,
                    &state,
                    &work.core,
                    &prior.data.slice(offset),
                ],
                &[n as u32, prior.accepted as u32],
                [1024 / columns, 1, 1],
                128,
            );
            enc.dispatch(
                "gdn_gate",
                &[&work.core, &work.z, &self.norm],
                &[],
                [n * 8, 1, 1],
                128,
            );
        }
        seconds += enc.mark("gdn_recurrence", 0.)?;
        work.project(enc, &work.core, n, &[(&self.out, &work.block)]);
        Ok(seconds)
    }
}
