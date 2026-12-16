use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use std::{env, fs};

use anyhow::{Context, Result, bail, ensure};
use flux_core::{Event, GenerateRequest, Sampling};
use flux_models::execution::KvFormat;
use flux_models::text::Tokenizer;
use flux_runtime::{
    Runtime,
    backend::{DecodeMode, Model, Options, Output},
};
use serde_json::json;
use tokio_util::sync::CancellationToken;

fn parse_usize_list(spec: &str) -> Result<Vec<usize>> {
    spec.split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse::<usize>().context("解析整数列表失败"))
        .collect()
}

fn build_tokens(
    tokenizer: &Tokenizer,
    corpus: Option<&PathBuf>,
    min_len: usize,
) -> Result<Vec<u32>> {
    let text = match corpus {
        Some(path) => fs::read_to_string(path)?,
        None => include_str!("../../flux-cuda/kernels/attention.cuh").to_owned(),
    };
    let base = tokenizer.encode_ordinary(&text)?;
    ensure!(!base.is_empty(), "语料分词结果为空");
    let mut out = Vec::with_capacity(min_len + base.len());
    while out.len() < min_len {
        out.extend_from_slice(&base);
    }
    Ok(out)
}

fn bench_prefill(
    model_path: &Path,
    tokens: &[u32],
    lengths: &[usize],
    chunk_size: usize,
    kv_format: KvFormat,
) -> Result<()> {
    let max_ctx = lengths.iter().copied().max().unwrap_or(4096) + 256;
    let mut model = Model::load(
        model_path,
        Options {
            decode: DecodeMode::Auto,
            context_length: max_ctx,
            chunk_size,
            kv: kv_format,
            ..Options::default()
        },
    )?;
    for &len in lengths {
        let mut session = model.new_session()?;
        let start = Instant::now();
        let mut gpu_secs = 0.0;
        while session.len() < len {
            let end = len.min(session.len() + model.options().chunk_size);
            let out = if end == len {
                Output::Greedy([u32::MAX; 2])
            } else {
                Output::None
            };
            let fwd = model.prefill(&mut session, tokens, end, out)?;
            gpu_secs += fwd.gpu_seconds;
        }
        let wall = start.elapsed().as_secs_f64();
        let info = model.info();
        println!(
            "{}",
            json!({
                "mode": "prefill",
                "prompt_tokens": len,
                "chunk_size": model.options().chunk_size,
                "wall_seconds": wall,
                "gpu_seconds": gpu_secs,
                "wall_tok_s": len as f64 / wall,
                "gpu_tok_s": len as f64 / gpu_secs,
                "allocated_gib": info.allocated_bytes as f64 / (1u64 << 30) as f64,
            })
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn bench_engine(
    model_path: &Path,
    tokens: &[u32],
    batches: &[usize],
    prompt_len: usize,
    steps: usize,
    temperature: f32,
    chunk_size: usize,
    kv_format: KvFormat,
) -> Result<()> {
    let context = (prompt_len + steps + 128).max(4096);
    let mut model = Model::load(
        model_path,
        Options {
            decode: DecodeMode::Auto,
            context_length: context,
            chunk_size,
            kv: kv_format,
            ..Options::default()
        },
    )?;
    let head = if temperature == 0.0 {
        Output::Greedy([u32::MAX; 2])
    } else {
        Output::TopK {
            k: 20,
            mask: [u32::MAX; 2],
        }
    };
    let mut base = model.new_session()?;
    while base.len() < prompt_len {
        let end = prompt_len.min(base.len() + model.options().chunk_size);
        model.prefill(&mut base, tokens, end, Output::None)?;
    }

    for &b in batches {
        if b > model.max_batch() && b > 1 {
            continue;
        }
        let mut sessions = Vec::with_capacity(b);
        for _ in 0..b {
            sessions.push(model.fork(&base)?);
        }
        let outputs = vec![head; b];
        let mut cur_tokens: Vec<u32> = (0..b)
            .map(|r| tokens[(prompt_len + r) % tokens.len()])
            .collect();

        // 预热 3 步（包含 CUDA Graph 捕获与 COW 尾页分配）。
        for _ in 0..3 {
            let mut refs: Vec<&mut _> = sessions.iter_mut().collect();
            let (out, _) = model.forward_batch(&mut refs, &cur_tokens, &outputs)?;
            for (r, fwd) in out.iter().enumerate() {
                cur_tokens[r] = if !fwd.greedy.is_empty() {
                    fwd.greedy[0]
                } else {
                    fwd.ranked[0][0].id
                };
            }
        }

        let start = Instant::now();
        let mut gpu_secs = 0.0;
        for _ in 0..steps {
            let mut refs: Vec<&mut _> = sessions.iter_mut().collect();
            let (out, secs) = model.forward_batch(&mut refs, &cur_tokens, &outputs)?;
            gpu_secs += secs;
            for (r, fwd) in out.iter().enumerate() {
                cur_tokens[r] = if !fwd.greedy.is_empty() {
                    fwd.greedy[0]
                } else {
                    fwd.ranked[0][0].id
                };
            }
        }
        let wall = start.elapsed().as_secs_f64();
        let total_tokens = b * steps;
        let info = model.info();
        println!(
            "{}",
            json!({
                "mode": "engine_batch",
                "batch": b,
                "prompt_tokens": prompt_len,
                "steps": steps,
                "temperature": temperature,
                "wall_seconds": wall,
                "gpu_seconds": gpu_secs,
                "step_ms": wall * 1000.0 / steps as f64,
                "gpu_step_ms": gpu_secs * 1000.0 / steps as f64,
                "aggregate_tok_s": total_tokens as f64 / wall,
                "gpu_aggregate_tok_s": total_tokens as f64 / gpu_secs,
                "per_stream_tok_s": steps as f64 / wall,
                "allocated_gib": info.allocated_bytes as f64 / (1u64 << 30) as f64,
            })
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn bench_runtime(
    model_path: &Path,
    tokens: &[u32],
    batches: &[usize],
    prompt_len: usize,
    max_tokens: usize,
    temperature: f32,
    shared_prefix: bool,
    chunk_size: usize,
    kv_format: KvFormat,
) -> Result<()> {
    let context = (prompt_len + max_tokens + 256).max(4096);
    let runtime = Arc::new(Runtime::load(
        model_path,
        Options {
            decode: DecodeMode::Auto,
            context_length: context,
            chunk_size,
            kv: kv_format,
            ..Options::default()
        },
    )?);

    for &b in batches {
        let wall_start = Instant::now();
        let mut handles = Vec::with_capacity(b);
        for r in 0..b {
            let rt = Arc::clone(&runtime);
            let mut prompt = if shared_prefix {
                let mut p = tokens[..prompt_len].to_vec();
                if let Some(last) = p.last_mut() {
                    *last = tokens[(prompt_len + r) % tokens.len()];
                }
                p
            } else {
                let off = (r * 37) % (tokens.len() - prompt_len);
                tokens[off..off + prompt_len].to_vec()
            };
            if prompt.is_empty() {
                prompt.push(tokens[0]);
            }
            let req = GenerateRequest {
                raw_completion: true,
                max_tokens,
                sampling: Sampling {
                    temperature,
                    top_p: if temperature > 0.0 { 0.95 } else { 1.0 },
                    top_k: if temperature > 0.0 { 20 } else { 0 },
                    seed: Some(20261215 + r as u64),
                    ..Sampling::default()
                },
                ..GenerateRequest::default()
            };
            handles.push(tokio::spawn(async move {
                let (mut events, metrics) =
                    rt.profile(req, Some(prompt), shared_prefix, CancellationToken::new())?;
                while let Some(ev) = events.recv().await {
                    if matches!(ev?, Event::Finished { .. }) {
                        break;
                    }
                }
                let m = metrics.await?;
                Ok::<_, anyhow::Error>(m)
            }));
        }

        let mut total_out = 0usize;
        let mut total_rounds = 0usize;
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;
        let mut ttfts = Vec::with_capacity(b);
        let mut decode_rates = Vec::with_capacity(b);
        let mut max_alloc = 0usize;
        for h in handles {
            let m = h.await??;
            total_out += m.output_tokens;
            total_rounds += m.rounds;
            total_drafted += m.drafted;
            total_accepted += m.accepted;
            ttfts.push(m.first_token_seconds);
            if m.decode_seconds > 0.0 {
                decode_rates.push(m.output_tokens as f64 / m.decode_seconds);
            }
            max_alloc = max_alloc.max(m.allocated_bytes);
        }
        let wall = wall_start.elapsed().as_secs_f64();
        ttfts.sort_by(f64::total_cmp);
        let p50_ttft = ttfts[ttfts.len() / 2];
        let p95_ttft = ttfts[(ttfts.len() * 95 / 100).min(ttfts.len() - 1)];
        let avg_stream = if decode_rates.is_empty() {
            0.0
        } else {
            decode_rates.iter().sum::<f64>() / decode_rates.len() as f64
        };
        let avg_commit = if total_rounds > 0 {
            (total_accepted + total_rounds) as f64 / total_rounds as f64
        } else {
            1.0
        };
        println!(
            "{}",
            json!({
                "mode": "runtime_concurrent",
                "batch": b,
                "shared_prefix": shared_prefix,
                "prompt_tokens": prompt_len,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "total_output_tokens": total_out,
                "rounds": total_rounds,
                "drafted": total_drafted,
                "accepted": total_accepted,
                "avg_commit": avg_commit,
                "wall_seconds": wall,
                "end_to_end_tok_s": total_out as f64 / wall,
                "avg_stream_decode_tok_s": avg_stream,
                "p50_ttft_s": p50_ttft,
                "p95_ttft_s": p95_ttft,
                "allocated_gib": max_alloc as f64 / (1u64 << 30) as f64,
            })
        );
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let model_path =
        PathBuf::from(env::var_os("NEUTRON_FLUX_MODEL").context("set NEUTRON_FLUX_MODEL")?);
    let mut mode = String::from("engine");
    let mut batches = vec![1, 8, 16, 32, 64, 96, 128];
    let mut lengths = vec![1024, 4096, 8192, 16384, 32768, 65536];
    let mut prompt_len = 256usize;
    let mut steps = 64usize;
    let mut temperature = 0.0f32;
    let mut shared_prefix = true;
    let mut chunk_size = 1024usize;
    let mut kv_format = KvFormat::Bf16;
    let mut corpus: Option<PathBuf> = None;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mode" => mode = args.next().context("missing --mode")?,
            "--batches" => batches = parse_usize_list(&args.next().context("missing --batches")?)?,
            "--lengths" => lengths = parse_usize_list(&args.next().context("missing --lengths")?)?,
            "--prompt" => prompt_len = args.next().context("missing --prompt")?.parse()?,
            "--steps" => steps = args.next().context("missing --steps")?.parse()?,
            "--temperature" => {
                temperature = args.next().context("missing --temperature")?.parse()?
            }
            "--distinct" => shared_prefix = false,
            "--chunk" => chunk_size = args.next().context("missing --chunk")?.parse()?,
            "--kv" => {
                kv_format = match args.next().context("missing --kv")?.as_str() {
                    "bf16" => KvFormat::Bf16,
                    "fp8" => KvFormat::Fp8,
                    other => bail!("未知 --kv: {other}"),
                };
            }
            "--corpus" => corpus = Some(PathBuf::from(args.next().context("missing --corpus")?)),
            other => bail!("未知参数: {other}"),
        }
    }

    let tokenizer = Tokenizer::open(&model_path)?;
    let max_need = match mode.as_str() {
        "prefill" => lengths.iter().copied().max().unwrap_or(65536) + 512,
        _ => (prompt_len + steps + 512).max(16384),
    };
    let tokens = build_tokens(&tokenizer, corpus.as_ref(), max_need)?;

    match mode.as_str() {
        "prefill" => bench_prefill(&model_path, &tokens, &lengths, chunk_size, kv_format),
        "engine" => bench_engine(
            &model_path,
            &tokens,
            &batches,
            prompt_len,
            steps,
            temperature,
            chunk_size,
            kv_format,
        ),
        "runtime" => {
            bench_runtime(
                &model_path,
                &tokens,
                &batches,
                prompt_len,
                steps,
                temperature,
                shared_prefix,
                chunk_size,
                kv_format,
            )
            .await
        }
        other => bail!("未知 --mode: {other}（支持 engine / runtime / prefill）"),
    }
}
