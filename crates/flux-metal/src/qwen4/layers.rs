use anyhow::Result;
use flux_models::qwen4::{HIDDEN, STREAMS};

use super::attention::AttentionState;
use super::weights::Mapped;
use super::{Batch, WIDTH, Work};
use crate::dense::Matrix;
use crate::device::{Buffer, Encoder};

impl Work {
    fn prepare_projection(
        &self,
        enc: &Encoder<'_>,
        input: &Buffer,
        rows: usize,
        inputs: usize,
    ) -> Buffer {
        // 分支混合已结束，可以复用门值缓冲区暂存重排后的输入和分组和。
        let values = rows * inputs;
        debug_assert!(inputs.is_multiple_of(2048) && self.gates.len() >= (values + values / 8) * 4);
        let sums = self.gates.slice(values * 4);
        enc.dispatch(
            "affine4_prepare",
            &[input, &self.gates, &sums],
            &[],
            [values / (8 * 256), 1, 1],
            256,
        );
        sums
    }

    // GDN 的末两项是窄投影。完整注意力的四项都使用宽投影。
    pub(super) fn project_inputs(
        &self,
        enc: &Encoder<'_>,
        rows: usize,
        projections: [(&Matrix, &Buffer); 4],
        gates: bool,
    ) {
        let [(m0, y0), (m1, y1), (m2, y2), (m3, y3)] = projections;
        if (1..=8).contains(&rows)
            && let [Some(a0), Some(a1), Some(a2), Some(a3)] =
                projections.map(|(m, _)| m.affine4_64())
        {
            let kernels = if gates {
                [
                    "gdn_inputs_one",
                    "gdn_inputs_two",
                    "gdn_inputs_three",
                    "gdn_inputs_four",
                ]
            } else {
                [
                    "attn_inputs_one",
                    "attn_inputs_two",
                    "attn_inputs_three",
                    "attn_inputs_four",
                ]
            };
            let batch = match rows {
                1 | 2 => rows,
                3 | 5 | 6 => 3,
                _ => 4,
            };
            let columns = if rows == 1 { 8 } else { 16 };
            let widths = projections.map(|(m, _)| m.outputs);
            let groups = if gates {
                (widths[0] + widths[1]) / columns + (widths[2] + widths[3]) / 2
            } else {
                widths.iter().sum::<usize>() / columns
            };
            debug_assert!(
                projections
                    .iter()
                    .all(|(m, _)| m.inputs == HIDDEN && m.outputs.is_multiple_of(columns))
            );
            let sums = (rows >= 3).then(|| self.prepare_projection(enc, &self.mixed, rows, HIDDEN));
            let [n0, n1, n2, n3] = widths.map(|n| n as u32);
            enc.dispatch(
                kernels[batch - 1],
                &[
                    &m0.weight,
                    &a0.scale,
                    &a0.bias,
                    y0,
                    &m1.weight,
                    &a1.scale,
                    &a1.bias,
                    y1,
                    &m2.weight,
                    &a2.scale,
                    &a2.bias,
                    y2,
                    &m3.weight,
                    &a3.scale,
                    &a3.bias,
                    y3,
                    &self.mixed,
                    &self.gates,
                    sums.as_ref().unwrap_or(&self.gates),
                ],
                &[rows as u32, HIDDEN as u32, n0, n1, n2, n3],
                [groups, rows.div_ceil(batch), 1],
                128,
            );
        } else if gates {
            self.project(enc, &self.mixed, rows, &projections[..2]);
            m2.encode(enc, &self.mixed, y2, rows);
            m3.encode(enc, &self.mixed, y3, rows);
        } else {
            self.project(enc, &self.mixed, rows, &projections);
        }
    }

    pub(super) fn project(
        &self,
        enc: &Encoder<'_>,
        input: &Buffer,
        rows: usize,
        projections: &[(&Matrix, &Buffer)],
    ) {
        let inputs = projections[0].0.inputs;
        if (3..=8).contains(&rows) && projections.iter().all(|(m, _)| m.affine4_64().is_some()) {
            let sums = self.prepare_projection(enc, input, rows, inputs);
            let (kernel, batch, columns) = match rows {
                3 | 5 | 6 => ("affine4_prepared_three", 3, 4),
                _ => ("affine4_prepared_four", 4, 2),
            };
            for &(matrix, output) in projections {
                debug_assert_eq!(matrix.inputs, inputs);
                let coeff = matrix.affine.as_ref().unwrap();
                enc.dispatch(
                    kernel,
                    &[
                        &matrix.weight,
                        &coeff.scale,
                        &coeff.bias,
                        &self.gates,
                        &sums,
                        output,
                    ],
                    &[inputs as u32, matrix.outputs as u32, rows as u32, 64],
                    [matrix.outputs / columns, rows.div_ceil(batch), 1],
                    32,
                );
            }
        } else {
            for &(matrix, output) in projections {
                matrix.encode(enc, input, output, rows);
            }
        }
    }
}

pub(super) struct Mixer {
    norm: Buffer,
    down: Matrix,
    up: Matrix,
    inject: Option<Matrix>,
}

impl Mixer {
    pub fn load(weights: &Mapped<'_>, prefix: &str, residual: bool) -> Result<Self> {
        let weight =
            |name, shape: &[usize]| weights.bf16(&format!("{prefix}.{name}.weight"), shape);
        Ok(Self {
            norm: weight("hc_norm", &[WIDTH])?,
            down: weights.matrix(&format!("{prefix}.input_mix_weight_down"), 256, WIDTH)?,
            up: weights.matrix(&format!("{prefix}.input_mix_weight_up"), WIDTH, 256)?,
            inject: residual
                .then(|| weights.matrix(&format!("{prefix}.block_inject_weight"), STREAMS, WIDTH))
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
        self.normalize(enc, work, input, rows);
        self.mix_normalized(enc, work, rows, tap);
    }

    fn fused_inject(&self, rows: usize) -> Option<(&Matrix, &crate::dense::Affine)> {
        if rows < 32 {
            return None;
        }
        let weight = self.inject.as_ref()?;
        let affine = weight.affine4_64()?;
        Some((weight, affine))
    }

    pub(super) fn normalize(&self, enc: &Encoder<'_>, work: &Work, input: &Buffer, rows: usize) {
        if let Some((weight, affine)) = self.fused_inject(rows) {
            enc.dispatch(
                "hc_rms_inject",
                &[
                    input,
                    &self.norm,
                    &work.normalized,
                    &weight.weight,
                    &affine.scale,
                    &affine.bias,
                    &work.gain_partials,
                ],
                &[],
                [rows * STREAMS, 1, 1],
                256,
            );
            return;
        }
        enc.dispatch(
            "hc_rms",
            &[input, &self.norm, &work.normalized],
            &[],
            [rows * STREAMS, 1, 1],
            256,
        );
    }

    pub(super) fn inject_normalize(&self, enc: &Encoder<'_>, work: &Work, rows: usize) {
        if let Some((weight, affine)) = self.fused_inject(rows) {
            enc.dispatch(
                "hc_residual_rms_inject",
                &[
                    &work.streams,
                    &self.norm,
                    &work.normalized,
                    &work.block,
                    &work.gains,
                    &weight.weight,
                    &affine.scale,
                    &affine.bias,
                    &work.gain_partials,
                ],
                &[],
                [rows * STREAMS, 1, 1],
                256,
            );
            return;
        }
        enc.dispatch(
            "hc_residual_rms",
            &[
                &work.streams,
                &self.norm,
                &work.normalized,
                &work.block,
                &work.gains,
            ],
            &[],
            [rows * STREAMS, 1, 1],
            256,
        );
    }

    pub(super) fn mix_normalized(
        &self,
        enc: &Encoder<'_>,
        work: &Work,
        rows: usize,
        tap: Option<usize>,
    ) {
        if rows <= 8
            && let Some(gate) = &self.inject
            && let (Some(d), Some(g)) = (self.down.affine4_64(), gate.affine4_64())
        {
            let (kernel, batch, columns) = match rows {
                1 => ("hc_low_one", 1, 1),
                3 | 5 | 6 => ("hc_low_three", 3, 4),
                _ => ("hc_low_two", 2, 2),
            };
            let groups = rows.div_ceil(batch) * self.down.outputs / (2 * columns);
            enc.dispatch(
                kernel,
                &[
                    &self.down.weight,
                    &d.scale,
                    &d.bias,
                    &work.normalized,
                    &work.low,
                    &gate.weight,
                    &g.scale,
                    &g.bias,
                    &work.gains,
                ],
                &[rows as u32, groups as u32],
                [groups + rows * STREAMS, 1, 1],
                256,
            );
        } else {
            if rows >= 512
                && rows.is_multiple_of(32)
                && let Some(coeff) = self.down.mpp_coefficients(32)
                && enc.has_pipeline("hc_expand")
                && enc.has_pipeline("hc_down")
            {
                // 门值要在上投影才会用到，先借这块空间放低秩投影的 FP32 权重。
                let size = self.down.inputs * self.down.outputs;
                debug_assert!(work.gates.len() >= size * 4);
                enc.dispatch(
                    "hc_expand",
                    &[&self.down.weight, &coeff.scale, &coeff.bias, &work.gates],
                    &[],
                    [size / (8 * 256), 1, 1],
                    256,
                );
                enc.dispatch(
                    "hc_down",
                    &[&work.gates, &work.normalized, &work.low],
                    &[rows as u32],
                    [self.down.outputs / 32, rows / 32, 1],
                    64,
                );
            } else {
                self.down.encode(enc, &work.normalized, &work.low, rows);
                enc.dispatch("hc_silu", &[&work.low], &[], [rows, 1, 1], 64);
            }
            if self.fused_inject(rows).is_some() {
                enc.dispatch(
                    "hc_gain_sum",
                    &[&work.gain_partials, &work.gains],
                    &[rows as u32],
                    [rows.div_ceil(64), 1, 1],
                    64,
                );
            } else if let Some(weight) = self.inject.as_ref() {
                weight.encode(enc, &work.normalized, &work.gains, rows);
            }
        }
        let tap = tap.map_or(u32::MAX, |index| index as u32);
        if rows.is_multiple_of(64)
            && let Some(coeff) = self.up.mpp_coefficients(64)
            && enc.has_pipeline("hc_affine_mix")
        {
            enc.dispatch(
                "hc_affine_mix",
                &[
                    &self.up.weight,
                    &coeff.scale,
                    &coeff.bias,
                    &work.low,
                    &work.normalized,
                    &work.mixed,
                    &work.features,
                ],
                &[WIDTH as u32, self.up.inputs as u32, rows as u32, tap],
                [WIDTH / 64, rows / 64, 1],
                128,
            );
            return;
        }
        self.up.encode(enc, &work.low, &work.gates, rows);
        enc.dispatch(
            "hc_mix",
            &[&work.normalized, &work.gates, &work.mixed, &work.features],
            &[tap],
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
    key: Matrix,
    value: Matrix,
    mlx: bool,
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
            key: weights.matrix(&format!("{prefix}.key_proj"), WIDTH, HIDDEN)?,
            value: weights.matrix(&format!("{prefix}.value_proj"), HIDDEN, HIDDEN)?,
            mlx: weights.mlx(),
            norm_query: weight("norm_query", &[WIDTH])?,
            norm_key: weight("norm_key", &[WIDTH])?,
            norm_conv: weight("norm_conv", &[WIDTH])?,
            conv: weights.conv(&format!("{prefix}.conv1d.weight"), WIDTH)?,
        })
    }

    pub fn encode(&self, enc: &Encoder<'_>, work: &Work, history: &Buffer, batch: Batch) {
        let n = batch.rows;
        enc.dispatch(
            if self.mlx {
                "ple_affine_unpack"
            } else {
                "ple_unpack"
            },
            &[&work.ple_rows, &work.mixed],
            &[],
            [n * 4, 1, 1],
            256,
        );
        self.key.encode(enc, &work.mixed, &work.qkv, n);
        self.value.encode(enc, &work.mixed, &work.block, n);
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
    q: Matrix,
    k: Matrix,
    v: Matrix,
    index: Matrix,
    out: Matrix,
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
            q: weights.matrix(&format!("{prefix}.q_proj"), 8192, HIDDEN)?,
            k: weights.matrix(&format!("{prefix}.k_proj"), 512, HIDDEN)?,
            v: weights.matrix(&format!("{prefix}.v_proj"), 512, HIDDEN)?,
            out: weights.matrix(&format!("{prefix}.o_proj"), HIDDEN, 4096)?,
            index: weights.matrix(&format!("{prefix}.indexer.index_qk_proj"), 640, HIDDEN)?,
            q_norm: weight("q_norm", &[256])?,
            k_norm: weight("k_norm", &[256])?,
            index_q: weight("indexer.q_layernorm", &[128])?,
            index_k: weight("indexer.k_layernorm", &[128])?,
        })
    }

    pub fn encode(
        &self,
        enc: &Encoder<'_>,
        work: &Work,
        state: &AttentionState,
        batch: Batch,
        cache_only: bool,
    ) {
        let n = batch.rows;
        let projections = [
            (&self.q, &work.qkv),
            (&self.k, &work.k),
            (&self.v, &work.v),
            (&self.index, &work.index),
        ];
        if cache_only {
            work.project(enc, &work.mixed, n, &projections[1..]);
        } else {
            work.project_inputs(enc, n, projections, false);
        }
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
            (!cache_only).then_some(&work.core),
        );
        if !cache_only {
            work.project(enc, &work.core, n, &[(&self.out, &work.block)]);
        }
    }
}

#[test]
#[ignore = "需要 NEUTRON_FLUX_MODEL 指定 MLX 4bit 检查点"]
fn joint_inputs_match_separate_projections() -> Result<()> {
    use super::{Checkpoint, Embedding, TEXT};
    use crate::device::Gpu;
    use half::bf16;
    use std::{env, path::PathBuf};

    let model = Checkpoint::open(&PathBuf::from(env::var("NEUTRON_FLUX_MODEL")?))?;
    let gpu = Gpu::new()?;
    let mapped = Mapped::new(&gpu, &model, false, 0);
    let work = Work::new(&gpu, 8, 512, 1, false)?;
    Embedding::open(&model)?.gather(&[101, 331, 508, 1025, 1955, 318, 50, 765], &work.embeddings);
    work.mixed.write(
        &work
            .embeddings
            .read::<bf16>(8 * HIDDEN)
            .into_iter()
            .map(bf16::to_f32)
            .collect::<Vec<_>>(),
    );
    for (layer, fields, gates) in [
        (
            "0.linear_attn",
            [
                ("in_proj_qkv", WIDTH),
                ("in_proj_z", 4096),
                ("in_proj_a", 32),
                ("in_proj_b", 32),
            ],
            true,
        ),
        (
            "3.self_attn",
            [
                ("q_proj", 8192),
                ("k_proj", 512),
                ("v_proj", 512),
                ("indexer.index_qk_proj", 640),
            ],
            false,
        ),
    ] {
        let [m0, m1, m2, m3] = fields.map(|(name, width)| {
            mapped.matrix(&format!("{TEXT}.layers.{layer}.{name}"), width, HIDDEN)
        });
        let matrices = [m0?, m1?, m2?, m3?];
        assert!(matrices.iter().all(|m| m.affine4_64().is_some()));
        let outputs = if gates {
            [&work.qkv, &work.z, &work.k, &work.v]
        } else {
            [&work.qkv, &work.k, &work.v, &work.index]
        };
        let projections = std::array::from_fn(|i| (&matrices[i], outputs[i]));
        for rows in 1..=8 {
            let enc = gpu.encoder()?;
            if gates {
                work.project(&enc, &work.mixed, rows, &projections[..2]);
                for (m, y) in &projections[2..] {
                    m.encode(&enc, &work.mixed, y, rows);
                }
            } else {
                work.project(&enc, &work.mixed, rows, &projections);
            }
            enc.finish()?;
            let reference = projections.map(|(m, y)| {
                let values = y.read::<f32>(rows * m.outputs);
                y.write(&vec![f32::NAN; values.len()]);
                values
            });
            let enc = gpu.encoder()?;
            work.project_inputs(&enc, rows, projections, gates);
            enc.finish()?;
            for ((_, y), values) in projections.iter().zip(reference) {
                assert!(
                    y.read::<f32>(values.len()) == values,
                    "{layer} 的 {rows} 行投影不同"
                );
            }
        }
    }
    Ok(())
}
