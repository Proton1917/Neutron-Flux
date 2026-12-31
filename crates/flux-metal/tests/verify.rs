#![cfg(target_os = "macos")]

#[path = "../../../validation/logits.rs"]
mod logits;

use std::{env, path::PathBuf};

use anyhow::{Context, Result, ensure};
use flux_metal::{DecodeMode, Model, Options, Output};
use flux_models::text::Tokenizer;

#[test]
#[ignore = "通过 NEUTRON_FLUX_MODEL 指定真实的 MLX MoE 权重和 MTP 预测头"]
fn verified_rows_and_partial_commit_match_single_steps() -> Result<()> {
    let root = PathBuf::from(env::var_os("NEUTRON_FLUX_MODEL").context("set NEUTRON_FLUX_MODEL")?);
    let tokenizer = Tokenizer::open(&root)?;
    let input = tokenizer.encode_ordinary(concat!(
        include_str!("../src/model.rs"),
        include_str!("../src/dense.rs")
    ))?;
    let mut model = Model::load(
        &root,
        Options {
            decode: DecodeMode::Mtp,
            context_length: 4096,
            ..Options::default()
        },
    )?;
    let width = model.draft_width();
    let split = model.page_tokens() - 2;
    let mut prefix = model.new_session()?;
    assert_eq!(model.session_base_bytes(), Some(prefix.private_bytes()));
    let (_, inventory) = flux_models::ModelInfo::inspect(&root)?;
    let layout = flux_metal::kv_layout(&inventory, model.options()).unwrap();
    assert_eq!(layout.page_tokens, model.page_tokens());
    assert_eq!(layout.page_bytes, model.kv_page_bytes());
    drop(inventory);
    while prefix.len() < split {
        let end = (prefix.len() + model.options().chunk_size).min(split);
        model.prefill(&mut prefix, &input[..split], end, Output::None)?;
    }
    let continuation = &input[split..split + width];
    let mut serial = model.fork(&prefix)?;
    let mut expected = Vec::new();
    for id in continuation {
        let row = model.forward(&mut serial, &[*id], Output::Last)?;
        expected.push(row.logits.into_iter().next().unwrap());
    }
    drop(serial);
    // 块横跨 KV 分页和稀疏筛选边界。拒绝最后一个候选后，下一步仍应从已提交位置继续。
    for count in 2..=width {
        let mut branch = model.fork(&prefix)?;
        let result = model.verify(&mut branch, &continuation[..count], Output::All)?;
        let report = logits::compare(&result.logits, expected[..count].iter().map(Vec::as_slice))?;
        ensure!(
            result.logits == expected[..count],
            "块长 {count} 的验证结果与单步不同，{report:?}"
        );
        model.commit(&mut branch, count - 1)?;
        let last = model.forward(&mut branch, &continuation[count - 1..count], Output::Last)?;
        ensure!(
            last.logits[0] == expected[count - 1],
            "块长 {count} 的部分提交改变了后续状态"
        );
    }
    // 核对 GPU Top-K 与全词表 FP32 排序逐项完全一致（含掩码过滤）。
    let mask = [100u32, 200u32];
    let mut branch = model.fork(&prefix)?;
    let topk = model.verify(
        &mut branch,
        &continuation[..4],
        Output::TopK { k: 20, mask },
    )?;
    ensure!(topk.ranked.len() == 4, "GPU Top-K 返回行数不匹配");
    for (row, (full, got)) in expected.iter().take(4).zip(&topk.ranked).enumerate() {
        let mut ranked: Vec<flux_metal::RankedToken> = full
            .iter()
            .enumerate()
            .filter(|&(i, _)| i as u32 != mask[0] && i as u32 != mask[1])
            .map(|(i, &score)| flux_metal::RankedToken {
                score,
                id: i as u32,
            })
            .collect();
        ranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
        ranked.truncate(20);
        ensure!(
            got == &ranked,
            "GPU Top-K 第 {row} 行与全词表排序结果不一致"
        );
    }
    Ok(())
}
