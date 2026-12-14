use std::path::Path;

use anyhow::{Result, ensure};
use flux_core::{Engine, GenerateRequest, ToolChoice};
use flux_runtime::Runtime;
use serde_json::{Value, json};
use uuid::Uuid;

use super::{
    prompt::{corpus, greedy, measure},
    summary,
};

struct Workload {
    name: &'static str,
    input: Vec<u32>,
    request: GenerateRequest,
}

fn median(mut values: Vec<f64>) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable_by(f64::total_cmp);
    let center = values.len() / 2;
    Some((values[center] + values[(values.len() - 1) / 2]) / 2.)
}

fn geometric_mean(values: impl Iterator<Item = f64>) -> Option<f64> {
    let mut count = 0;
    let mut sum = 0.;
    for v in values {
        if v > 0. {
            count += 1;
            sum += v.ln();
        }
    }
    (count > 0).then(|| (sum / count as f64).exp())
}

async fn sample(runtime: &Runtime, case: &Workload, first: bool) -> Result<Value> {
    let n = case.input.len();
    let (warmups, repeats) = if n <= 8192 { (2, 7) } else { (0, 3) };
    let mut samples = Vec::with_capacity(repeats);
    let mut delays = Vec::new();
    let mut cold = None;
    let mut reference = None;
    let mut first_output = String::new();
    let mut prefix = None;
    let mut consistent = true;
    // 预热与正式样本均重算提示。最后一次请求写入快照，随后单独计量完整命中。
    for index in 0..=warmups + repeats {
        let reuse = index == warmups + repeats;
        let store = index + 1 == warmups + repeats;
        let (m, usage, text) =
            measure(runtime, &case.input, case.request.clone(), store || reuse).await?;
        let mut row = summary(&m, &usage);
        row["workload"] = json!(case.name);
        row["pass"] = json!(if reuse {
            "prefix"
        } else if index < warmups {
            "warmup"
        } else {
            "measure"
        });
        row["index"] = json!(index);
        if let Some(ids) = &reference {
            consistent &= ids == &m.tokens;
        } else {
            reference = Some(m.tokens.clone());
            first_output = text;
        }
        if first && index == 0 {
            cold = Some(row.clone());
        }
        eprintln!("{row}");
        if reuse {
            prefix = Some(row);
        } else if index >= warmups {
            ensure!(usage.cached_tokens == 0, "正式预填充样本意外命中前缀缓存");
            delays.extend(
                m.token_seconds[..m.output_tokens]
                    .windows(2)
                    .map(|t| 1000. * (t[1] - t[0])),
            );
            samples.push(row);
        }
    }
    delays.sort_unstable_by(f64::total_cmp);
    let p95 = delays.get((delays.len() * 95).div_ceil(100).saturating_sub(1));
    let mut medians = json!({});
    for key in [
        "prefill_tps",
        "decode_tps",
        "ttft_s",
        "total_s",
        "gpu_s",
        "prefill_gpu_s",
        "decode_gpu_s",
        "tokens_per_round",
        "output",
    ] {
        medians[key] = json!(median(
            samples.iter().filter_map(|v| v[key].as_f64()).collect()
        ));
    }
    Ok(json!({
        "workload":case.name,"input":n,"max_output":case.request.max_tokens,
        "warmups":warmups,"trials":repeats,"median":medians,"p95_token_ms":p95,
        "same_token_ids":consistent,"cold_request":cold,
        "prefix_hit":prefix.as_ref().is_some_and(|v|v["cached"]==n),
        "prefix":prefix,"measurements":samples,"text":first_output,"token_ids":reference,
    }))
}

pub async fn full(
    runtime: &Runtime,
    lengths: &[usize],
    output: usize,
    file: Option<&Path>,
    id: Uuid,
) -> Result<Value> {
    let limit = runtime.context_length();
    ensure!(
        output > 0 && output < limit,
        "生成长度应介于 1 和上下文长度之间"
    );
    let max_input = limit - output;
    let mut sizes = if lengths.is_empty() {
        let mut sizes: Vec<_> = [512, 2048, 8192, 32768, 65536, 131072]
            .into_iter()
            .filter(|&n| n < max_input)
            .collect();
        sizes.push(max_input);
        sizes
    } else {
        lengths.to_vec()
    };
    ensure!(
        sizes.iter().all(|&n| n > 0 && n <= max_input),
        "输入与预留输出超出上下文窗口"
    );
    sizes.sort_unstable();
    sizes.dedup();
    let tokenizer = runtime.tokenizer();
    let source = corpus(file)?;
    let mut code = tokenizer.encode_ordinary(&source)?;
    ensure!(!code.is_empty(), "基准语料为空");
    let distinct = code.len();
    let largest = *sizes.last().unwrap();
    if file.is_some() {
        ensure!(
            distinct >= largest,
            "语料只有 {distinct} 个 token，请提供至少 {largest} 个 token 的语料"
        );
    } else {
        while code.len() < largest {
            code.extend_from_within(..distinct.min(largest - code.len()));
        }
    }
    let mut cases = Vec::new();
    for n in sizes {
        // 每个长度独立编码前缀。这样短请求写入的 KV 不会进入后续较长请求的计时。
        let mut input = tokenizer.encode_ordinary(&format!("BENCH-{} {n}\n", id.simple()))?;
        ensure!(input.len() < n, "输入长度不足以放入测试编号");
        input.extend_from_slice(&code[..n - input.len()]);
        cases.push(Workload {
            name: "code",
            input,
            request: greedy(output, true),
        });
    }
    for (name, text) in [
        (
            "chinese",
            "用一个包含三轮对话的例子说明大语言模型如何复用 KV 缓存。计算每轮需要新增的缓存，并解释前缀变化的影响。",
        ),
        (
            "english",
            "Explain how a database performs a merge join on two sorted inputs. Walk through an example with duplicate keys and derive time and space bounds.",
        ),
        (
            "math",
            "Prove that the sum of the first n positive odd integers is a square. Give both an algebraic proof and a geometric argument, then compute the sum for n = 127.",
        ),
        (
            "tool",
            "Use the integer_square_root function to compute the integer square root of 9409.",
        ),
    ] {
        let mut request = greedy(output, false);
        if name == "tool" {
            if tokenizer.tool_open_id().is_none() {
                continue;
            }
            request.tools = vec![json!({"type":"function","function":{
                "name":"integer_square_root","description":"Return the integer square root of n.",
                "parameters":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}
            }})];
            request.tool_choice = ToolChoice::Required;
        }
        let input = tokenizer.chat(
            &[json!({"role":"user","content":text})],
            &request.tools,
            false,
        )?;
        request.max_tokens = output.min(limit.saturating_sub(input.len()));
        ensure!(request.max_tokens > 0, "{name} 的提示超过上下文窗口");
        cases.push(Workload {
            name,
            input,
            request,
        });
    }

    let mut runs = Vec::new();
    for case in cases {
        let row = sample(runtime, &case, runs.is_empty()).await?;
        runs.push(row);
    }
    let mut task_rates = Vec::new();
    for name in ["code", "chinese", "english", "math", "tool"] {
        let rate = geometric_mean(
            runs.iter()
                .filter(|r| r["workload"] == name)
                .filter_map(|r| r["median"]["decode_tps"].as_f64()),
        );
        if let Some(rate) = rate {
            task_rates.push(rate);
        }
    }
    Ok(
        json!({"load_s":runtime.load_seconds(),"benchmark_id":id.to_string(),"source_tokens":distinct,
        "corpus_repeated":largest>distinct,"context_length":limit,
        "task_geomean_decode_tps":geometric_mean(task_rates.into_iter()),"runs":runs}),
    )
}
