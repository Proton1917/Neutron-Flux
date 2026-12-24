//! Recurrent attention for Qwen3.5 hybrids. Projection weights stay in the
//! checkpoint's native layout. Only the small convolution and gate parameters
//! are promoted to f32, matching the recurrence and convolution history.
use anyhow::{Result, ensure};
use flux_models::standard::Config;

use super::Weights;
use crate::{
    dense::Matrix,
    device::{Buffer, Encoder, Gpu},
};

const HEAD: usize = 128;
const HISTORY: usize = 3;

fn widths(c: &Config) -> Result<(usize, usize)> {
    let k = c.linear_num_key_heads;
    let v = c.linear_num_value_heads;
    ensure!(
        c.linear_key_head_dim == HEAD
            && c.linear_value_head_dim == HEAD
            && c.linear_conv_kernel_dim == HISTORY + 1
            && k > 0
            && v > 0
            && v <= 1024
            && v.is_multiple_of(k),
        "Metal GatedDeltaNet 需要 128 维头、4 个卷积系数及有效的分组值头"
    );
    Ok(((2 * k + v) * HEAD, v * HEAD))
}

pub(super) struct Gdn {
    qkv: Matrix,
    z: Matrix,
    alpha: Matrix,
    beta: Matrix,
    log_a: Buffer,
    bias: Buffer,
    conv: Buffer,
    norm: Buffer,
    out: Matrix,
}

/// Shared across layers. The recurrent state and history belong to a
/// particular session and layer, never to this scratch space.
pub(super) struct Work {
    raw: Buffer,
    qkv: Buffer,
    z: Buffer,
    alpha: Buffer,
    beta: Buffer,
    y: Buffer,
}

impl Work {
    pub(super) fn new(gpu: &Gpu, c: &Config, n: usize) -> Result<Self> {
        let (width, values) = widths(c)?;
        let rows = |cols| gpu.alloc(n * cols * size_of::<f32>());
        Ok(Self {
            raw: rows(width)?,
            qkv: rows(width)?,
            z: rows(values)?,
            alpha: rows(c.linear_num_value_heads)?,
            beta: rows(c.linear_num_value_heads)?,
            y: rows(values)?,
        })
    }
}

pub(super) struct State {
    recurrent: Buffer,
    history: Buffer,
    cursor: usize,
}

impl State {
    pub(super) fn bytes(c: &Config) -> Result<usize> {
        let (width, values) = widths(c)?;
        Ok((values * HEAD + width * HISTORY) * size_of::<f32>())
    }

    pub(super) fn new(gpu: &Gpu, c: &Config) -> Result<Self> {
        let (width, values) = widths(c)?;
        let zeroed = |count: usize| -> Result<Buffer> {
            let buffer = gpu.alloc(count * size_of::<f32>())?;
            // The new buffer has no other owner and has never been submitted.
            unsafe { buffer.fill(|bytes| bytes.fill(0)) };
            Ok(buffer)
        };
        Ok(Self {
            recurrent: zeroed(values * HEAD)?,
            history: zeroed(width * HISTORY)?,
            cursor: 0,
        })
    }

    pub(super) fn fork(&self, gpu: &Gpu) -> Result<Self> {
        let copy = |src: &Buffer| -> Result<Buffer> {
            let dst = gpu.alloc(src.len())?;
            dst.copy_from(src, src.len());
            Ok(dst)
        };
        Ok(Self {
            recurrent: copy(&self.recurrent)?,
            history: copy(&self.history)?,
            cursor: self.cursor,
        })
    }

    pub(super) fn private_bytes(&self) -> usize {
        self.history.len() + self.recurrent.len()
    }
}

impl Gdn {
    pub(super) fn load(w: &Weights<'_>, index: usize) -> Result<Self> {
        let c = w.c;
        let (width, values) = widths(c)?;
        let heads = c.linear_num_value_heads;
        let prefix = format!("model.layers.{index}.linear_attn");
        let proj =
            |name: &str, outputs| w.matrix(&format!("{prefix}.{name}"), outputs, c.hidden_size);
        let conv = format!("{prefix}.conv1d.weight");
        // The channel stride is four in both MLX and HF layouts.
        let shape = if w
            .checkpoint
            .tensors
            .get(&conv)
            .is_some_and(|t| t.shape == [width, 4, 1])
        {
            [width, 4, 1]
        } else {
            [width, 1, 4]
        };
        Ok(Self {
            qkv: proj("in_proj_qkv", width)?,
            z: proj("in_proj_z", values)?,
            alpha: proj("in_proj_a", heads)?,
            beta: proj("in_proj_b", heads)?,
            log_a: w.vector(&format!("{prefix}.A_log"), heads)?,
            bias: w.vector(&format!("{prefix}.dt_bias"), heads)?,
            conv: w.floats(&conv, &shape)?,
            norm: w.vector(&format!("{prefix}.norm.weight"), HEAD)?,
            out: w.matrix(&format!("{prefix}.out_proj"), c.hidden_size, values)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode(
        &self,
        enc: &Encoder<'_>,
        c: &Config,
        work: &Work,
        input: &Buffer,
        out: &Buffer,
        state: &mut State,
        n: usize,
    ) {
        self.qkv.encode(enc, input, &work.raw, n);
        self.z.encode(enc, input, &work.z, n);
        self.alpha.encode(enc, input, &work.alpha, n);
        self.beta.encode(enc, input, &work.beta, n);

        let k = c.linear_num_key_heads;
        let v = c.linear_num_value_heads;
        let heads = 2 * k + v;
        let pos = state.cursor as u32;
        enc.dispatch(
            "std_gdn_prepare",
            &[
                &work.raw,
                &state.history,
                &self.conv,
                &work.alpha,
                &work.beta,
                &self.log_a,
                &self.bias,
                &work.qkv,
            ],
            &[k as u32, v as u32, pos, 0],
            [heads, n, 1],
            32,
        );
        enc.dispatch(
            "std_gdn_remember",
            &[&work.raw, &state.history],
            &[(heads * HEAD / 4) as u32, n as u32, pos, 0],
            [heads, n.min(HISTORY), 1],
            32,
        );
        state.cursor = (state.cursor + n) % HISTORY;
        enc.dispatch(
            "std_gdn_scan",
            &[
                &work.qkv,
                &work.alpha,
                &work.beta,
                &state.recurrent,
                &work.y,
            ],
            &[k as u32, v as u32, n as u32, 0],
            [v * HEAD / 4, 1, 1],
            128,
        );
        enc.dispatch(
            "std_gdn_gate",
            &[&work.y, &work.z, &self.norm],
            &[c.rms_norm_eps.to_bits()],
            [n * v, 1, 1],
            32,
        );
        self.out.encode(enc, &work.y, out, n);
    }
}

#[test]
#[ignore = "需要 Apple Silicon 和 Metal，无需下载权重"]
fn standard_gdn_chunks_and_fork() -> Result<()> {
    use serde_json::json;
    let c = Config::from_json(&json!({
        "model_type":"qwen3_5_text", "hidden_size":128, "vocab_size":256,
        "num_attention_heads":1, "num_hidden_layers":1, "intermediate_size":256,
        "linear_num_key_heads":1, "linear_num_value_heads":2,
        "linear_key_head_dim":128, "linear_value_head_dim":128,
        "linear_conv_kernel_dim":4, "layer_types":["linear_attention"],
    }))?;
    let gpu = Gpu::new()?;
    let work = Work::new(&gpu, &c, 9)?;
    let vector = |data: &[f32]| -> Result<Buffer> {
        let buf = gpu.alloc(std::mem::size_of_val(data))?;
        buf.write(data);
        Ok(buf)
    };
    // One active channel per head reduces the independent reference to a scalar.
    let project = |outputs, inputs, at: &[usize]| -> Result<Matrix> {
        let mut data = vec![0u16; outputs * inputs];
        for &i in at {
            data[i] = half::bf16::ONE.to_bits();
        }
        let weight = gpu.alloc(data.len() * 2)?;
        weight.write(&data);
        Ok(Matrix {
            weight,
            affine: None,
            outputs,
            inputs,
        })
    };
    let taps = [0.25, -0.5, 0.125, 1.0];
    let layer = Gdn {
        qkv: project(512, 128, &[0, 128 * 128, 256 * 128, 384 * 128])?,
        z: project(256, 128, &[0, 128 * 128])?,
        alpha: project(2, 128, &[])?,
        beta: project(2, 128, &[])?,
        log_a: vector(&[1., 0.])?,
        bias: vector(&[1., 0.])?,
        conv: vector(&taps.repeat(512))?,
        norm: vector(&[1.; 128])?,
        out: project(128, 256, &[128])?,
    };
    let execute = |state: &mut State, x: &[f32]| -> Result<Vec<f32>> {
        let mut rows = vec![0.; x.len() * 128];
        for (y, value) in rows.chunks_mut(128).zip(x) {
            y[0] = *value;
        }
        let input = vector(&rows)?;
        let output = gpu.alloc(input.len())?;
        let enc = gpu.encoder()?;
        layer.encode(&enc, &c, &work, &input, &output, state, x.len());
        enc.finish()?;
        Ok(output
            .read::<f32>(rows.len())
            .into_iter()
            .step_by(128)
            .collect())
    };

    let x = [1., 0.5, -1., 1.75, -0.5, 0.125, 2., 1.25, -1.5];
    let mut state = State::new(&gpu, &c)?;
    let mut y = execute(&mut state, &x[..2])?;
    let mut branch = state.fork(&gpu)?;
    let _ = execute(&mut branch, &[2., -2., 2.])?;
    y.extend(execute(&mut state, &x[2..3])?);
    y.extend(execute(&mut state, &x[3..])?);
    let whole = execute(&mut State::new(&gpu, &c)?, &x)?;
    let silu = |v: f32| v / (1. + (-v).exp());
    let mut s = 0.;
    for t in 0..x.len() {
        let v = silu((0..=3.min(t)).map(|i| taps[3 - i] * x[t - i]).sum());
        let k = v / (v * v + 1e-6).sqrt();
        s *= 0.5;
        s += k * (v - k * s) * 0.5;
        let raw = s * k / 128f32.sqrt();
        let expected = raw * silu(x[t]) / (raw * raw / 128. + c.rms_norm_eps).sqrt();
        for actual in [y[t], whole[t]] {
            assert!(
                (actual - expected).abs() < 2e-4,
                "row {t}: {actual} vs {expected}"
            );
        }
    }
    Ok(())
}
