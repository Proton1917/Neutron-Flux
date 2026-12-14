use std::{mem::size_of, time::Instant};

use anyhow::{Result, ensure};
use flux_models::qwen4::{HIDDEN, Model, TEXT, VOCAB};
use half::bf16;
use serde_json::{Value, json};

use super::weights::{Embedding, Mapped};
use crate::dense::Matrix;
use crate::device::{Encoder, Gpu};

const WARMUPS: usize = 2;
const RUNS: usize = 7;

impl super::Qwen4 {
    pub(crate) fn profile(&mut self, tokens: &[u32]) -> Result<Value> {
        let sizes = [1, 2, 3, 4, 8, self.options.chunk_size];
        let need = sizes.iter().sum::<usize>() + 32;
        ensure!(
            self.options.chunk_size >= 8
                && tokens.len() >= need
                && need <= self.options.context_length,
            "分阶段计时需要至少 8 个 token 的分块和足够的语料与上下文空间"
        );
        let mut state = self.session()?;
        let mut start = 0;
        while start < 32 {
            let end = (start + self.options.chunk_size).min(32);
            self.forward(
                &mut state,
                &tokens[start..end],
                crate::Output::Last,
                false,
                None,
            )?;
            start = end;
        }
        let mut results = Vec::new();
        for n in sizes {
            let end = start + n;
            let output = if n <= 8 {
                crate::Output::Greedy([u32::MAX; 2])
            } else {
                crate::Output::Last
            };
            self.gpu.timings = Some(Default::default());
            let frame = self.forward(&mut state, &tokens[start..end], output, false, None);
            let times = self.gpu.timings.take().unwrap().into_inner();
            let elapsed = frame?.gpu_seconds;
            results.push(json!({"input_rows":n,"gpu_ms":elapsed*1000.0,"stages_ms":times}));
            start = end;
        }
        Ok(json!({"gpu_timestamps":results}))
    }
}

fn reference_dot(matrix: &Matrix, row: usize, input: &[f32]) -> f64 {
    let k = matrix.inputs;
    if let Some(params) = &matrix.affine {
        let count = k / params.group;
        let scale = params.scale.slice(row * count * 2).read::<bf16>(count);
        let bias = params.bias.slice(row * count * 2).read::<bf16>(count);
        let pack = 32 / params.bits;
        let words = matrix
            .weight
            .slice(row * (k / pack) * 4)
            .read::<u32>(k / pack);
        let mask = (1u32 << params.bits) - 1;
        input
            .iter()
            .enumerate()
            .map(|(i, value)| {
                let q = (words[i / pack] >> ((i % pack) * params.bits)) & mask;
                let group = i / params.group;
                f64::from(*value) * (f64::from(q) * scale[group].to_f64() + bias[group].to_f64())
            })
            .sum()
    } else {
        matrix
            .weight
            .slice(row * k * 2)
            .read::<bf16>(k)
            .into_iter()
            .zip(input)
            .map(|(a, b)| a.to_f64() * f64::from(*b))
            .sum()
    }
}

fn measure(gpu: &Gpu, encode: impl Fn(&Encoder<'_>)) -> Result<Value> {
    let mut samples = Vec::with_capacity(RUNS);
    for i in 0..(WARMUPS + RUNS) {
        let start = Instant::now();
        let enc = gpu.encoder()?;
        encode(&enc);
        let encoded = start.elapsed().as_secs_f64();
        let pending = enc.submit();
        let submitted = start.elapsed().as_secs_f64();
        let gpu_time = pending.wait()?;
        let wall = start.elapsed().as_secs_f64();
        if i >= WARMUPS {
            samples.push([
                wall,
                gpu_time,
                encoded,
                submitted - encoded,
                wall - submitted,
            ]);
        }
    }
    let median_us = |i: usize| {
        let mut values: Vec<_> = samples.iter().map(|v| v[i] * 1e6).collect();
        values.sort_by(f64::total_cmp);
        values[RUNS / 2]
    };
    Ok(json!({
        "wall_us": median_us(0), "gpu_us": median_us(1), "encode_us": median_us(2),
        "submit_us": median_us(3), "wait_us": median_us(4)
    }))
}

impl Gpu {
    pub fn benchmark(&self, model: &Model, tokens: &[u32]) -> Result<Value> {
        let rows = 512;
        ensure!(
            tokens.len() >= rows && tokens.iter().all(|&t| (t as usize) < VOCAB),
            "硬件基准需要 512 个词表内的 token"
        );
        let mapped = Mapped::new(self, model, false, 0);
        let head = mapped.matrix("lm_head", VOCAB, HIDDEN)?;
        let qkv = mapped.matrix(
            &format!("{TEXT}.layers.0.linear_attn.in_proj_qkv"),
            8192,
            HIDDEN,
        )?;
        let embeddings = Embedding::open(model)?;
        let in_rows = self.alloc(rows * HIDDEN * 2)?;
        embeddings.gather(&tokens[..rows], &in_rows);
        let input: Vec<_> = in_rows
            .read::<bf16>(rows * HIDDEN)
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        let x = self.alloc(input.len() * size_of::<f32>())?;
        x.write(&input);
        let output = self.alloc(rows * 8192 * 4)?;
        let start = head.weight.gpu_address().next_multiple_of(16) - head.weight.gpu_address();
        let aligned = head.weight.slice(start as usize);
        let groups = aligned.len() / (16 * 256);
        let reduce = self.alloc(groups * 8 * 4)?;
        let mut stream = measure(self, |enc| {
            enc.dispatch(
                "read_bandwidth",
                &[&aligned, &reduce],
                &[],
                [groups, 1, 1],
                256,
            );
        })?;
        let bytes = groups * 16 * 256;
        stream["input_bytes"] = json!(bytes);
        stream["gpu_gb_s"] = json!(bytes as f64 / stream["gpu_us"].as_f64().unwrap() / 1e3);
        let mut dense = Vec::new();
        for count in [1, 8, rows] {
            let mut sample = measure(self, |enc| qkv.encode(enc, &x, &output, count))?;
            let mut max_error = 0.0_f64;
            for t in [0, count - 1] {
                let result = output.slice(t * 8192 * 4).read::<f32>(8192);
                ensure!(result.iter().all(|v| v.is_finite()), "投影输出含非有限值");
                for j in (0..8192).step_by(97) {
                    let expected = reference_dot(&qkv, j, &input[t * HIDDEN..(t + 1) * HIDDEN]);
                    max_error = max_error.max((expected - f64::from(result[j])).abs());
                }
            }
            ensure!(max_error < 0.001, "投影抽查最大绝对误差 {max_error}");
            sample["rows"] = json!(count);
            sample["max_sample_error"] = json!(max_error);
            sample["gpu_tflops"] = json!(
                (2 * count * 8192 * HIDDEN) as f64 / sample["gpu_us"].as_f64().unwrap() / 1e6
            );
            dense.push(sample);
        }
        let mut head_times = Vec::new();
        for count in [1, 8] {
            let mut sample = measure(self, |enc| head.encode(enc, &x, &output, count))?;
            sample["rows"] = json!(count);
            let payload = head.weight.len()
                + head
                    .affine
                    .as_ref()
                    .map_or(0, |a| a.scale.len() + a.bias.len());
            sample["gb_s"] = json!(payload as f64 / sample["gpu_us"].as_f64().unwrap() / 1e3);
            let mut max_error = 0.0_f64;
            for t in 0..count {
                let result = output.slice(t * VOCAB * 4).read::<f32>(VOCAB);
                ensure!(
                    result.iter().all(|value| value.is_finite()),
                    "LM Head 输出含非有限值"
                );
                for col in (0..VOCAB).step_by(1793) {
                    let expected = reference_dot(&head, col, &input[t * HIDDEN..(t + 1) * HIDDEN]);
                    max_error = max_error.max((expected - f64::from(result[col])).abs());
                }
            }
            ensure!(max_error < 0.001, "LM Head 抽样误差 {max_error}");
            sample["max_sample_error"] = json!(max_error);
            head_times.push(sample);
        }
        let latency = |count| {
            measure(self, |enc| {
                for _ in 0..count {
                    enc.dispatch("read_bandwidth", &[&aligned, &reduce], &[], [1, 1, 1], 32);
                }
            })
        };
        Ok(json!({
            "device": self.info().name,
            "warmups": WARMUPS, "repetitions": RUNS,
            "stream_lm_head": stream, "qkv": dense, "lm_head":head_times,
            "matrix_format": if model.mlx(){"affine"} else {"bf16"},
            "launch_one": latency(1)?, "launch_128": latency(128)?
        }))
    }
}
