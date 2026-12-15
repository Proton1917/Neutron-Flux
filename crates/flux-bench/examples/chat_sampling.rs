use std::{env, fs, path::PathBuf};

use anyhow::{Context, Result, ensure};
use flux_core::{Event, GenerateRequest, Sampling};
use flux_runtime::{
    Runtime,
    backend::{DecodeMode, Options},
};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

#[tokio::main]
async fn main() -> Result<()> {
    let path = PathBuf::from(env::var_os("NEUTRON_FLUX_MODEL").context("set NEUTRON_FLUX_MODEL")?);
    let mut args = env::args_os().skip(1);
    let decode = match args.next().and_then(|s| s.into_string().ok()).as_deref() {
        Some("plain") => DecodeMode::Plain,
        Some("mtp") => DecodeMode::Mtp,
        _ => anyhow::bail!("选择 plain 或 mtp，随后提供保存 messages 数组的 JSON 文件"),
    };
    let runtime = Runtime::load(
        &path,
        Options {
            decode,
            ..Options::default()
        },
    )?;
    let inputs: Vec<_> = args
        .map(|file| -> Result<_> {
            let data: Vec<Value> = serde_json::from_slice(&fs::read(&file)?)?;
            Ok((file, data))
        })
        .collect::<Result<_>>()?;
    ensure!(!inputs.is_empty(), "至少提供一组消息");
    for pass in 0..9 {
        for (name, messages) in &inputs {
            let request = GenerateRequest {
                messages: messages.clone(),
                max_tokens: 128,
                sampling: Sampling {
                    temperature: 1.,
                    top_p: 0.95,
                    top_k: 20,
                    seed: Some(20261215 + pass),
                    ..Sampling::default()
                },
                ..GenerateRequest::default()
            };
            let (mut events, metrics) =
                runtime.profile(request, None, true, CancellationToken::new())?;
            while let Some(event) = events.recv().await {
                if let Event::Finished { usage, .. } = event? {
                    let m = metrics.await?;
                    let mut report = flux_bench::summary(&m, &usage);
                    report["input_name"] =
                        json!(PathBuf::from(name).file_name().and_then(|s| s.to_str()));
                    report["pass"] = json!(pass);
                    report["temperature"] = json!(1.0);
                    report["output_ids"] = json!(m.tokens);
                    println!("{report}");
                    break;
                }
            }
        }
    }
    Ok(())
}
