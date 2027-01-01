use std::{fs, path::Path};

use anyhow::{Context, Result, ensure};
use flux_core::{Delta, Event, GenerateRequest, Sampling, Usage};
use flux_models::text::Tokenizer;
use flux_runtime::{Metrics, Runtime};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

fn report(runtime: &Runtime, records: Vec<Value>) -> Value {
    let options = runtime.options();
    json!({
        "load_s":runtime.load_seconds(),
        "memory_budget":super::memory_budget(runtime),
        "decode":format!("{:?}",options.decode).to_lowercase(),
        "kv":format!("{:?}",options.kv).to_lowercase(),
        "chunk_size":options.chunk_size,
        "context_length":options.context_length,
        "runs":records
    })
}

pub async fn continuation(
    runtime: &Runtime,
    lengths: &[usize],
    max_tokens: usize,
    file: Option<&Path>,
    run: Option<Uuid>,
) -> Result<Value> {
    let source = corpus(file)?;
    let run = run.unwrap_or_else(Uuid::new_v4);
    let tokenizer = runtime.tokenizer();
    let tokens = tokenizer.encode(&format!("BENCH-{} {source}", run.simple()))?;
    ensure!(
        tokens.len() >= lengths.iter().copied().max().unwrap_or(0).max(32),
        "基准语料共有 {} 个 token，请指定更长的 --input-file",
        tokens.len()
    );
    let _warmup = measure(runtime, &tokens[..32], greedy(8, true), false).await?;
    let mut records = Vec::new();
    for &len in lengths {
        let (m, u, output) =
            measure(runtime, &tokens[..len], greedy(max_tokens, true), false).await?;
        let mut row = super::summary(&m, &u);
        row["text"] = json!(output);
        row["benchmark_id"] = json!(run.to_string());
        row["token_ids"] = json!(m.tokens);
        eprintln!("{row}");
        records.push(row);
    }
    Ok(report(runtime, records))
}

pub(crate) fn corpus(file: Option<&Path>) -> Result<String> {
    if let Some(path) = file {
        return fs::read_to_string(path).with_context(|| path.display().to_string());
    }
    Ok(concat!(
        include_str!("../../flux-runtime/src/cache.rs"),
        "\n",
        include_str!("../../flux-runtime/src/runtime.rs"),
        "\n",
        include_str!("../../flux-runtime/src/decode.rs"),
        "\n",
        include_str!("../../flux-runtime/src/sampling.rs"),
        "\n",
        include_str!("../../flux-server/src/responses.rs"),
        "\n",
        include_str!("../../flux-server/src/input.rs")
    )
    .to_owned())
}

pub(crate) fn prompt(
    tokenizer: &Tokenizer,
    text: &[u32],
    len: usize,
    question: &str,
) -> Result<Vec<u32>> {
    let placeholder = "NF_DOCUMENT_PLACEHOLDER";
    let ids = tokenizer.chat(&[json!({"role":"user","content":format!("Read the following document.\n\n{placeholder}\n\n{question}")})],&[],false)?;
    let marker = tokenizer.encode_ordinary(placeholder)?;
    let at = ids
        .windows(marker.len())
        .position(|w| w == marker)
        .context("文档占位符分词边界有变化")?;
    let overhead = ids.len() - marker.len();
    ensure!(
        len > overhead && len - overhead <= text.len(),
        "输入目标为 {len} 个 token，当前模板占 {overhead} 个，文档有 {} 个。可用 --input-file 指定文本",
        text.len()
    );
    let mut prompt = Vec::with_capacity(len);
    prompt.extend_from_slice(&ids[..at]);
    prompt.extend_from_slice(&text[..len - overhead]);
    prompt.extend_from_slice(&ids[at + marker.len()..]);
    Ok(prompt)
}

pub(crate) fn greedy(output: usize, raw_completion: bool) -> GenerateRequest {
    GenerateRequest {
        max_tokens: output,
        raw_completion,
        sampling: Sampling {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            ..Sampling::default()
        },
        ..GenerateRequest::default()
    }
}

pub(crate) async fn measure(
    runtime: &Runtime,
    input: &[u32],
    request: GenerateRequest,
    cache: bool,
) -> Result<(Metrics, Usage, String)> {
    let (mut events, report) = runtime.profile(
        request,
        Some(input.to_vec()),
        cache,
        CancellationToken::new(),
    )?;
    let mut result = String::new();
    let mut usage = None;
    while let Some(event) = events.recv().await {
        match event? {
            Event::Delta(Delta::Text(text)) => result.push_str(&text),
            Event::Delta(Delta::ToolCall {
                name, arguments, ..
            }) => {
                if let Some(name) = name {
                    result.push_str(&name);
                }
                result.push_str(&arguments);
            }
            Event::Finished { usage: total, .. } => usage = Some(total),
            _ => continue,
        }
    }
    Ok((
        report.await?,
        usage.context("生成结束时缺少用量信息")?,
        result,
    ))
}

pub async fn prefix(
    runtime: &Runtime,
    lengths: &[usize],
    max_tokens: usize,
    file: Option<&Path>,
) -> Result<Value> {
    let text = runtime.tokenizer().encode_ordinary(&corpus(file)?)?;
    let mut records = Vec::new();
    for &len in lengths {
        let tokens = prompt(
            runtime.tokenizer(),
            &text,
            len,
            "Explain the implementation in detail. Discuss resource management and give a concrete example.",
        )?;
        let mut baseline = None;
        for (label, cache) in [
            ("first", true),
            ("prefix_hit", true),
            ("warm_prefill", false),
        ] {
            let (m, u, output) =
                measure(runtime, &tokens, greedy(max_tokens, false), cache).await?;
            let mut report = super::summary(&m, &u);
            report["pass"] = json!(label);
            if let Some(reference) = &baseline {
                report["same_token_ids"] = json!(*reference == m.tokens);
            } else {
                report["text"] = json!(output);
                baseline = Some(m.tokens);
            }
            eprintln!("{report}");
            records.push(report);
        }
    }
    Ok(report(runtime, records))
}
