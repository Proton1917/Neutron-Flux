use std::{mem::size_of, time::Instant};

use anyhow::{Result, ensure};
use flux_models::qwen4::{HIDDEN, Model, TEXT, VOCAB};
use half::bf16;
use safetensors::Dtype;
use serde_json::{Value, json};

use super::weights::Mapped;
use crate::device::{Encoder, Gpu};

const WARMUPS: usize = 2;
const RUNS: usize = 7;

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
        let head = mapped.bf16("lm_head.weight", &[VOCAB, HIDDEN])?;
        let qkv_name = format!("{TEXT}.layers.0.linear_attn.in_proj_qkv.weight");
        let qkv = mapped.bf16(&qkv_name, &[8192, HIDDEN])?;
        let embeddings = model.tensor(
            &format!("{TEXT}.embed_tokens.weight"),
            Dtype::BF16,
            &[VOCAB, HIDDEN],
        )?;
        let table: &[bf16] = bytemuck::cast_slice(model.data(embeddings));
        let mut input = Vec::with_capacity(rows * HIDDEN);
        for &token in &tokens[..rows] {
            let begin = token as usize * HIDDEN;
            input.extend(table[begin..begin + HIDDEN].iter().map(|v| v.to_f32()));
        }
        let x = self.alloc(input.len() * size_of::<f32>())?;
        x.write(&input);
        let output = self.alloc(rows * 8192 * 4)?;
        let start = head.gpu_address().next_multiple_of(16) - head.gpu_address();
        let aligned = head.slice(start as usize);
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
            let mut sample = measure(self, |enc| {
                enc.linear(&qkv, &x, &output, count, 8192, HIDDEN)
            })?;
            let w = model.data(model.tensor(&qkv_name, Dtype::BF16, &[8192, HIDDEN])?);
            let w: &[bf16] = bytemuck::cast_slice(w);
            let mut max_error = 0.0_f64;
            for t in [0, count - 1] {
                let result = output.slice(t * 8192 * 4).read::<f32>(8192);
                ensure!(result.iter().all(|v| v.is_finite()), "投影输出含非有限值");
                for j in (0..8192).step_by(97) {
                    let expected: f64 = w[j * HIDDEN..(j + 1) * HIDDEN]
                        .iter()
                        .zip(&input[t * HIDDEN..(t + 1) * HIDDEN])
                        .map(|(a, b)| a.to_f64() * f64::from(*b))
                        .sum();
                    max_error = max_error.max((expected - f64::from(result[j])).abs());
                }
            }
            ensure!(max_error < 0.001, "BF16 投影抽查最大绝对误差 {max_error}");
            sample["rows"] = json!(count);
            sample["max_sample_error"] = json!(max_error);
            sample["gpu_tflops"] = json!(
                (2 * count * 8192 * HIDDEN) as f64 / sample["gpu_us"].as_f64().unwrap() / 1e6
            );
            dense.push(sample);
        }
        let mut head_times = Vec::new();
        for count in [1, 8] {
            let mut sample = measure(self, |enc| {
                enc.linear(&head, &x, &output, count, VOCAB, HIDDEN)
            })?;
            sample["rows"] = json!(count);
            sample["gb_s"] = json!(head.len() as f64 / sample["gpu_us"].as_f64().unwrap() / 1e3);
            let matrix: &[bf16] = bytemuck::cast_slice(model.data(model.tensor(
                "lm_head.weight",
                Dtype::BF16,
                &[VOCAB, HIDDEN],
            )?));
            let mut max_error = 0.0_f64;
            for t in 0..count {
                let result = output.slice(t * VOCAB * 4).read::<f32>(VOCAB);
                ensure!(
                    result.iter().all(|value| value.is_finite()),
                    "LM Head 输出含非有限值"
                );
                for col in (0..VOCAB).step_by(1793) {
                    let expected: f64 = matrix[col * HIDDEN..(col + 1) * HIDDEN]
                        .iter()
                        .zip(&input[t * HIDDEN..(t + 1) * HIDDEN])
                        .map(|(a, b)| a.to_f64() * f64::from(*b))
                        .sum();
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
            "stream_lm_head": stream, "bf16_qkv": dense, "bf16_lm_head":head_times, "launch_one": latency(1)?, "launch_128": latency(128)?
        }))
    }
}
