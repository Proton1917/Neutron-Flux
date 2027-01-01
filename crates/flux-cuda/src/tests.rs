#[path = "../../../validation/logits.rs"]
mod logits;

use super::*;
use safetensors::SafeTensors;
use std::{env, fs, path::PathBuf};

fn model() -> Result<Model> {
    let path = PathBuf::from(env::var_os("NEUTRON_FLUX_MODEL").context("set NEUTRON_FLUX_MODEL")?);
    Model::load(
        &path,
        Options {
            decode: DecodeMode::Mtp,
            context_length: 4096,
            ..Options::default()
        },
    )
}

#[test]
#[ignore = "使用 vision_reference.py 生成的真实图片参考向量"]
fn compare_visual_features() -> Result<()> {
    use flux_models::vision::Image;
    let source = env::var_os("NEUTRON_FLUX_VISION_REFERENCE")
        .context("set NEUTRON_FLUX_VISION_REFERENCE")?;
    let bytes = fs::read(source)?;
    let data = SafeTensors::deserialize(&bytes)?;
    let rgb = data.tensor("rgb")?;
    let &[height, width, 3] = rgb.shape() else {
        bail!("参考输入需要三通道 RGB");
    };
    ensure!(
        rgb.dtype() == Dtype::U8 && height.is_multiple_of(32) && width.is_multiple_of(32),
        "参考图片格式有误"
    );
    let image = Image {
        start: 0,
        width,
        height,
        columns: width / 32,
        rows: height / 32,
        rgb: rgb.data().into(),
    };
    let mut model = model()?;
    let Model::Qwen4(qwen) = &mut model else {
        bail!("视觉对照测试需要 Qwen4 模型");
    };
    let vision = qwen.vision.as_mut().context("缺少视觉权重")?;
    let expected = data.tensor("embeddings")?;
    let dim = vision.config.out_hidden_size;
    ensure!(
        expected.dtype() == Dtype::BF16 && expected.shape() == [image.token_count(), dim],
        "图像向量形状有误"
    );
    let target: &[u16] = bytemuck::try_cast_slice(expected.data())?;
    let mut actual = vec![0u16; target.len()];
    let start = std::time::Instant::now();
    let features = vision.encode(qwen.handle, &image, false, &|| Ok(()))?;
    features.read(&mut actual)?;
    let elapsed = start.elapsed();
    let float = |v: u16| f64::from(f32::from_bits(u32::from(v) << 16));
    let mut worst = 0f64;
    for (a, b) in actual.chunks_exact(dim).zip(target.chunks_exact(dim)) {
        let mut diff = 0.;
        let mut norm = 0.;
        for (&v, &w) in a.iter().zip(b) {
            diff += (float(v) - float(w)).powi(2);
            norm += float(w).powi(2);
        }
        let relative = (diff / norm).sqrt();
        ensure!(relative.is_finite(), "图像向量出现异常值");
        worst = worst.max(relative);
    }
    println!(
        "{width}x{height} tokens {} cold {elapsed:?} max relative L2 {worst:.7}",
        image.token_count()
    );
    ensure!(worst < 0.005, "CUDA 视觉输出与 CPU 参考的相对误差过大");
    Ok(())
}

fn winner(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

#[test]
#[ignore = "用真实检查点对照 GPU Top-K、采样提议和完整词表"]
fn sampled_candidates() -> Result<()> {
    let mut model = model()?;
    let root = PathBuf::from(env::var_os("NEUTRON_FLUX_MODEL").context("set NEUTRON_FLUX_MODEL")?);
    let tokenizer = flux_models::text::Tokenizer::open(&root)?;
    let input = tokenizer.encode_ordinary(include_str!("../kernels/attention.cuh"))?;
    let mut prefix = model.new_session()?;
    let first = model.forward(&mut prefix, &input[..80], Output::Last)?;
    let anchor = winner(&first.logits[0]) as u32;
    let mut full = model.fork(&prefix)?;
    let block = &input[80..88];
    let expected = model.verify(&mut full, block, Output::All)?;
    let mask = [
        winner(&expected.logits[0]) as u32,
        winner(&expected.logits[7]) as u32,
    ];
    for k in [1, 20, 64] {
        let mut branch = model.fork(&prefix)?;
        let ranked = model.verify(&mut branch, block, Output::TopK { k, mask })?;
        ensure!(
            ranked.logits.is_empty() && ranked.ranked.len() == 8,
            "候选结果行数有误"
        );
        for (scores, actual) in expected.logits.iter().zip(&ranked.ranked) {
            let mut order = (0..scores.len() as u32)
                .filter(|i| !mask.contains(i))
                .collect::<Vec<_>>();
            order.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]));
            ensure!(actual.len() == k, "Top-K 大小有误");
            for (entry, &id) in actual.iter().zip(&order) {
                ensure!(
                    entry.id == id && entry.score == scores[id as usize],
                    "Top-{k} 与完整词表排序有差异"
                );
            }
        }
    }
    let options = flux_core::Sampling::default();
    let mut branch = model.fork(&prefix)?;
    let proposal = model.propose(&mut branch, anchor, &options, &[0.5; 7], 7)?;
    ensure!(!proposal.tokens.is_empty(), "缺少 MTP 采样候选");
    for (token, row) in proposal.tokens.iter().zip(proposal.distributions) {
        let sum = row.iter().map(|entry| f64::from(entry.1)).sum::<f64>();
        ensure!(
            sum == 1. && row.iter().any(|(id, q)| id == token && *q > 0.),
            "草稿的条件概率有误"
        );
    }
    Ok(())
}

#[test]
#[ignore = "使用 validation/qwen4_router_reference.py 生成的 Qwen4 首层路由参考"]
fn compare_first_layer_router() -> Result<()> {
    const ROWS: usize = 256;
    let path = env::var_os("NEUTRON_FLUX_ROUTER_REFERENCE")
        .context("set NEUTRON_FLUX_ROUTER_REFERENCE")?;
    let bytes = fs::read(path)?;
    let data = SafeTensors::deserialize(&bytes)?;
    let input = data.tensor("input_ids")?;
    let selected = data.tensor("layers.0.route_indices")?;
    let margin = data.tensor("layers.0.route_margin")?;
    ensure!(
        input.dtype() == Dtype::I64
            && input.shape() == [ROWS]
            && selected.dtype() == Dtype::I64
            && selected.shape() == [ROWS, TOP_K]
            && margin.dtype() == Dtype::F64
            && margin.shape() == [ROWS],
        "Qwen4 首层路由参考的形状或精度有误"
    );
    let ids = bytemuck::try_cast_slice::<_, i64>(input.data())?
        .iter()
        .map(|&id| u32::try_from(id))
        .collect::<Result<Vec<_>, _>>()?;
    let expected: &[[i64; TOP_K]] = bytemuck::try_cast_slice(selected.data())?;
    let gaps: &[f64] = bytemuck::try_cast_slice(margin.data())?;
    let mut model = model()?;
    let mut session = model.new_session()?;
    let mut routes = vec![0; LAYERS * ids.len() * TOP_K];
    model.run_with_routes(&mut session, &ids, Output::None, &mut routes)?;
    let first = routes[..ROWS * TOP_K].as_chunks::<TOP_K>().0;
    for (row, (want, got)) in expected.iter().zip(first).enumerate() {
        let mut actual = got.map(i64::from);
        let mut reference = *want;
        actual.sort_unstable();
        reference.sort_unstable();
        ensure!(
            actual == reference,
            "首层第 {row} 行路由不一致，CPU {want:?}，CUDA {got:?}，FP64 边距 {}",
            gaps[row]
        );
    }
    println!("首层 Top-{TOP_K} 路由一致，共 {} 个位置", ids.len());
    Ok(())
}

#[test]
#[ignore = "使用真实检查点和 validation/qwen4_reference.py 的 CPU 参考文件"]
fn compare_reference() -> Result<()> {
    let mut model = model()?;
    for path in
        env::split_paths(&env::var_os("NEUTRON_FLUX_TRACE").context("set NEUTRON_FLUX_TRACE")?)
    {
        let bytes = fs::read(&path)?;
        let data = SafeTensors::deserialize(&bytes)?;
        let ids: Vec<u32> = bytemuck::try_cast_slice::<_, i64>(data.tensor("input_ids")?.data())?
            .iter()
            .map(|&id| u32::try_from(id))
            .collect::<Result<_, _>>()?;
        let mut routes = vec![0; LAYERS * ids.len() * TOP_K];
        let mut session = model.new_session()?;
        let actual = model.run_with_routes(&mut session, &ids, Output::All, &mut routes)?;
        let mut matched = 0;
        for layer in 0..LAYERS {
            let name = format!("layers.{layer}.route_indices");
            let reference = data.tensor(&name)?;
            let expected: &[i64] = bytemuck::try_cast_slice(reference.data())?;
            ensure!(expected.len() == ids.len() * TOP_K, "CPU 专家索引形状有误");
            for (r, selected) in expected.as_chunks::<TOP_K>().0.iter().enumerate() {
                let start = (layer * ids.len() + r) * TOP_K;
                let chosen = &routes[start..start + TOP_K];
                if selected.iter().all(|&i| chosen.contains(&(i as u32))) {
                    matched += 1;
                } else if matched == layer * ids.len() + r {
                    let scores = data.tensor(&format!("layers.{layer}.router_logits"))?;
                    let scores: &[f32] = bytemuck::try_cast_slice(scores.data())?;
                    let count = flux_models::qwen4::EXPERTS;
                    let mut order = scores[r * count..(r + 1) * count].to_vec();
                    order.sort_unstable_by(|a, b| b.total_cmp(a));
                    eprintln!(
                        "layer {layer}, row {r}, CPU {selected:?}, CUDA {chosen:?}, CPU top-8 margin {}",
                        order[TOP_K - 1] - order[TOP_K]
                    );
                }
            }
        }
        let expected = data.tensor("logits")?;
        let values: &[f32] = bytemuck::try_cast_slice(expected.data())?;
        ensure!(values.len() == ids.len() * VOCAB, "CPU logits 形状有误");
        ensure!(
            expected.dtype() == Dtype::F32 && expected.shape() == [ids.len(), VOCAB],
            "参考 logits 需要 [输入长度, 词表宽度] 的 FP32 张量"
        );
        let report = logits::compare(&actual.logits, values.chunks_exact(VOCAB))?;
        let correct = report.matching_top1;
        let max_error = report.max_abs;
        let worst_relative = report.max_relative_l2;
        println!(
            "{path:?}: routes {matched}/{}, argmax {correct}/{}, last {}, max_abs {max_error:.7}, max_relative_l2 {worst_relative:.7}",
            LAYERS * ids.len(),
            ids.len(),
            winner(actual.logits.last().unwrap())
        );
        ensure!(
            matched == LAYERS * ids.len() && correct == ids.len() && worst_relative < 0.005,
            "CUDA 路由或 logits 与参考结果有差异"
        );
    }
    Ok(())
}

#[test]
#[ignore = "用本机 MLX 检查点核对跨页验证、部分提交及分支隔离"]
fn verify_across_page() -> Result<()> {
    let mut model = model()?;
    let root = PathBuf::from(env::var_os("NEUTRON_FLUX_MODEL").context("set NEUTRON_FLUX_MODEL")?);
    let tokenizer = flux_models::text::Tokenizer::open(&root)?;
    let ids = tokenizer.encode_ordinary(include_str!("../kernels/network.cuh"))?;
    let split = model.page_tokens() - 2;
    let mut prefix = model.new_session()?;
    while prefix.len() < split {
        let end = split.min(prefix.len() + model.options().chunk_size);
        model.prefill(&mut prefix, &ids, end, Output::None)?;
    }
    let continuation = &ids[split..split + model.draft_width()];
    let mut serial = model.fork(&prefix)?;
    let mut expected = Vec::new();
    for token in continuation {
        let out = model.forward(&mut serial, &[*token], Output::Last)?;
        expected.push(out.logits.into_iter().next().unwrap());
    }
    for count in 2..=model.draft_width() {
        let mut branch = model.fork(&prefix)?;
        let verified = model.verify(&mut branch, &continuation[..count], Output::All)?;
        for (r, (selected, reference)) in verified.logits.iter().zip(&expected).enumerate() {
            let max_error = selected
                .iter()
                .zip(reference)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            ensure!(
                selected == reference,
                "块长 {count} 位置 {r} 最大误差 {max_error}"
            );
        }
        let accepted = count / 2;
        model.commit(&mut branch, accepted)?;
        for i in accepted..count {
            let step = model.forward(&mut branch, &[continuation[i]], Output::Last)?;
            ensure!(
                step.logits[0] == expected[i],
                "块长 {count} 提交 {accepted} 个 token 后位置 {i} 的 logits 有差异"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "用真实检查点核对跨 2048 页边界的任意分支树验证与树提交逐比特一致"]
fn verify_tree_matches_single_steps() -> Result<()> {
    let mut model = model()?;
    let root = PathBuf::from(env::var_os("NEUTRON_FLUX_MODEL").context("set NEUTRON_FLUX_MODEL")?);
    let tokenizer = flux_models::text::Tokenizer::open(&root)?;
    let ids = tokenizer.encode_ordinary(include_str!("../kernels/network.cuh"))?;
    let split = model.page_tokens() - 2;
    let mut prefix = model.new_session()?;
    while prefix.len() < split {
        let end = split.min(prefix.len() + model.options().chunk_size);
        model.prefill(&mut prefix, &ids, end, Output::None)?;
    }

    // 构造跨 2048 页和 QSA 压缩边界的 8 节点多分支树（含深度 0..3，并有兄弟分叉）。
    let tree_tokens = [
        ids[split],
        ids[split + 1],
        ids[split + 2],
        ids[split + 3],
        ids[split + 4],
        ids[split + 5],
        ids[split + 6],
        ids[split + 7],
    ];
    let parents: [u8; 8] = [0, 0, 0, 0, 1, 1, 2, 4];

    // 逐路径串行单步解码，收集每个节点在真实前缀下的参考 FP32 logits。
    let mut expected = Vec::with_capacity(tree_tokens.len());
    for u in 0..tree_tokens.len() {
        let mut path = Vec::new();
        let mut cur = u;
        loop {
            path.push(tree_tokens[cur]);
            if cur == 0 {
                break;
            }
            cur = usize::from(parents[cur]);
        }
        path.reverse();
        let mut serial = model.fork(&prefix)?;
        let mut last = Vec::new();
        for tok in path {
            let out = model.forward(&mut serial, &[tok], Output::Last)?;
            last = out.logits.into_iter().next().unwrap();
        }
        expected.push(last);
    }

    // 执行一次树验证，核对全部 8 个节点的 248,320 维 FP32 logits 与串行解码逐比特一致。
    let mut branch = model.fork(&prefix)?;
    let verified = model.verify_tree(&mut branch, &tree_tokens, &parents, Output::All)?;
    ensure!(
        verified.logits.len() == tree_tokens.len(),
        "树验证输出行数有误"
    );
    for (u, (got, reference)) in verified.logits.iter().zip(&expected).enumerate() {
        let max_err = got
            .iter()
            .zip(reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        ensure!(
            got == reference,
            "树节点 {u}（parent {}）与串行解码存在偏差，最大误差 {max_err}",
            parents[u]
        );
    }

    // 提交非平凡中间分支 [0, 1, 4, 7]（跨过 2048 页边界），并核对后续串行解码逐比特一致。
    let chosen_path = [0usize, 1, 4, 7];
    model.commit_tree(&mut branch, &chosen_path)?;
    let mut serial = model.fork(&prefix)?;
    for &u in &chosen_path {
        model.forward(&mut serial, &[tree_tokens[u]], Output::None)?;
    }
    for &next_tok in &ids[split + 8..split + 14] {
        let got = model.forward(&mut branch, &[next_tok], Output::Last)?;
        let ref_out = model.forward(&mut serial, &[next_tok], Output::Last)?;
        let max_err = got.logits[0]
            .iter()
            .zip(&ref_out.logits[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        ensure!(
            got.logits[0] == ref_out.logits[0],
            "树提交后续 token {next_tok} 与串行解码存在偏差，最大误差 {max_err}"
        );
    }

    // 核对 commit_tree 后 MTP 缓存与串行解码一致，可正常执行采样提议。
    let sampling = flux_core::Sampling {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        ..flux_core::Sampling::default()
    };
    let anchor = ids[split + 14];
    let p_tree = model.propose(&mut branch, anchor, &sampling, &[0.3; 7], 7)?;
    let p_serial = model.propose(&mut serial, anchor, &sampling, &[0.3; 7], 7)?;
    ensure!(
        p_tree.tokens == p_serial.tokens && p_tree.parents == p_serial.parents,
        "树提交后的 MTP 提议结果与串行解码有差异: {:?} vs {:?}",
        p_tree.tokens,
        p_serial.tokens
    );

    // 最后单独核对树验证的 TopK 输出与完整词表排序完全一致，并验证 prefix 未受污染。
    let mask = [winner(&expected[0]) as u32, winner(&expected[7]) as u32];
    let mut topk_branch = model.fork(&prefix)?;
    let ranked = model.verify_tree(
        &mut topk_branch,
        &tree_tokens,
        &parents,
        Output::TopK { k: 20, mask },
    )?;
    for (scores, actual) in expected.iter().zip(&ranked.ranked) {
        let mut order = (0..scores.len() as u32)
            .filter(|i| !mask.contains(i))
            .collect::<Vec<_>>();
        order.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]));
        ensure!(actual.len() == 20, "树 Top-20 大小有误");
        for (entry, &id) in actual.iter().zip(&order) {
            ensure!(
                entry.id == id && entry.score == scores[id as usize],
                "树 Top-20 与完整词表排序有差异"
            );
        }
    }
    model.commit_tree(&mut topk_branch, &[0])?;
    Ok(())
}

#[test]
#[ignore = "用真实检查点核对异构并发批次解码（混合长短上下文、稠密/QSA、Greedy/TopK/Dense）与独立单步解码一致"]
fn batch_decode_matches_single_steps() -> Result<()> {
    let mut model = model()?;
    let root = PathBuf::from(env::var_os("NEUTRON_FLUX_MODEL").context("set NEUTRON_FLUX_MODEL")?);
    let tokenizer = flux_models::text::Tokenizer::open(&root)?;
    let ids = tokenizer.encode_ordinary(include_str!("../kernels/network.cuh"))?;
    let short_len = 64usize;
    let long_len = model.page_tokens() + 32;
    let mut short_base = model.new_session()?;
    assert_eq!(short_base.private_bytes(), model.session_base_bytes());
    model.prefill(&mut short_base, &ids, short_len, Output::None)?;
    let mut long_base = model.new_session()?;
    while long_base.len() < long_len {
        let end = long_len.min(long_base.len() + model.options().chunk_size);
        model.prefill(&mut long_base, &ids, end, Output::None)?;
    }

    // 测试两种批大小：B=6（<=DraftWidth 快路径）与 B=12（>DraftWidth Tensor Core gemm_k16_batch 路径）。
    for batch_size in [6usize, 12usize] {
        let mut batched = Vec::with_capacity(batch_size);
        let mut serial = Vec::with_capacity(batch_size);
        let mut cursors = Vec::with_capacity(batch_size);
        for r in 0..batch_size {
            let base = if r % 2 == 0 { &short_base } else { &long_base };
            let mut s = model.fork(base)?;
            let extra = (r % 5) + 1;
            let start = base.len();
            model.forward(&mut s, &ids[start..start + extra], Output::None)?;
            let sr = model.fork(&s)?;
            cursors.push(start + extra);
            batched.push(s);
            serial.push(sr);
        }

        let mask = [ids[10], ids[20]];
        let outputs: Vec<Output> = (0..batch_size)
            .map(|r| match r % 4 {
                0 => Output::Last,
                1 => Output::Greedy(mask),
                2 => Output::TopK { k: 20, mask },
                _ => Output::TopK { k: 64, mask },
            })
            .collect();

        for step in 0..4usize {
            let step_tokens: Vec<u32> = cursors.iter().map(|&c| ids[c + step]).collect();
            let mut refs: Vec<&mut Session> = batched.iter_mut().collect();
            let (got, _secs) = model.forward_batch(&mut refs, &step_tokens, &outputs)?;
            for r in 0..batch_size {
                let expected = model.forward(&mut serial[r], &[step_tokens[r]], Output::Last)?;
                let ref_logits = &expected.logits[0];
                match &outputs[r] {
                    Output::Last => {
                        let got_logits = &got[r].logits[0];
                        let mut err2 = 0f64;
                        let mut norm2 = 0f64;
                        for (&a, &b) in got_logits.iter().zip(ref_logits) {
                            err2 += f64::from(a - b).powi(2);
                            norm2 += f64::from(b).powi(2);
                        }
                        let rel = (err2 / norm2).sqrt();
                        ensure!(
                            winner(got_logits) == winner(ref_logits) && rel < 1e-4,
                            "B={batch_size} step={step} slot={r} dense logits 误差过大: rel={rel:.7}"
                        );
                    }
                    Output::Greedy(m) => {
                        let ref_best = (0..ref_logits.len() as u32)
                            .filter(|i| !m.contains(i))
                            .max_by(|&a, &b| {
                                ref_logits[a as usize]
                                    .total_cmp(&ref_logits[b as usize])
                                    .then_with(|| b.cmp(&a))
                            })
                            .unwrap();
                        ensure!(
                            got[r].greedy[0] == ref_best,
                            "B={batch_size} step={step} slot={r} greedy 不一致: {} vs {ref_best}",
                            got[r].greedy[0]
                        );
                    }
                    Output::TopK { k, mask: m } => {
                        let mut order = (0..ref_logits.len() as u32)
                            .filter(|i| !m.contains(i))
                            .collect::<Vec<_>>();
                        order.sort_by(|&a, &b| {
                            ref_logits[b as usize]
                                .total_cmp(&ref_logits[a as usize])
                                .then_with(|| a.cmp(&b))
                        });
                        let actual = &got[r].ranked[0];
                        ensure!(actual.len() == *k, "Top-{k} 长度有误");
                        ensure!(
                            actual[0].id == order[0]
                                && (actual[0].score - ref_logits[order[0] as usize]).abs() < 1e-2,
                            "B={batch_size} step={step} slot={r} Top-{k} top1 不一致: {:?} vs ({}, {})",
                            actual[0],
                            order[0],
                            ref_logits[order[0] as usize]
                        );
                    }
                    _ => {}
                }
            }
        }

        // 验证批解码结束后，每个会话的 MTP KV 与 previous 状态同步完好，可直接无缝切回单流 MTP 提议。
        let sampling = flux_core::Sampling::default();
        for r in [0usize, 1usize] {
            let anchor = ids[cursors[r] + 4];
            let p_batch = model.propose(&mut batched[r], anchor, &sampling, &[0.5; 4], 4)?;
            let p_serial = model.propose(&mut serial[r], anchor, &sampling, &[0.5; 4], 4)?;
            ensure!(
                p_batch.tokens.first() == p_serial.tokens.first(),
                "B={batch_size} slot={r} 批后 MTP 提议首词不一致: {:?} vs {:?}",
                p_batch.tokens,
                p_serial.tokens
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "用真实 Qwen4 检查点核对小工作区的批内 MTP 容量"]
fn batched_mtp_small_workspace() -> Result<()> {
    let root = PathBuf::from(env::var_os("NEUTRON_FLUX_MODEL").context("set NEUTRON_FLUX_MODEL")?);
    let mut model = Model::load(
        &root,
        Options {
            decode: DecodeMode::Mtp,
            context_length: 128,
            chunk_size: 8,
            ..Options::default()
        },
    )?;
    assert_eq!(model.max_spec_batch(), 4);
    let mut base = model.new_session()?;
    let tokens = flux_models::text::Tokenizer::open(&root)?.encode_ordinary("Hello world")?;
    let mask = [u32::MAX; 2];
    let anchor = model
        .prefill(&mut base, &tokens, tokens.len(), Output::Greedy(mask))?
        .greedy[0];
    let mut sessions = (0..5)
        .map(|_| model.fork(&base))
        .collect::<Result<Vec<_>>>()?;
    let mut refs = sessions.iter_mut().collect::<Vec<_>>();
    assert!(
        model
            .speculate_batch_greedy(&mut refs, &[anchor; 5], &[mask; 5], &[true; 5])
            .is_err()
    );
    assert!(refs.iter().all(|s| s.len() == base.len()));
    let (steps, _) =
        model.speculate_batch_greedy(&mut refs[..4], &[anchor; 4], &[mask; 4], &[false; 4])?;
    let expected = model.forward(&mut base, &[anchor], Output::Greedy(mask))?;
    assert_eq!(steps.len(), 4);
    for (draft, result) in steps {
        assert_eq!(draft, None);
        assert_eq!(result.greedy, expected.greedy);
    }
    Ok(())
}

#[test]
#[ignore = "用真实检查点核对中小并发批内 1 步 MTP（含同批内部分接受、部分拒绝混合场景）与串行贪心解码逐词一致"]
fn batched_mtp_matches_single_steps() -> Result<()> {
    let mut model = model()?;
    let root = PathBuf::from(env::var_os("NEUTRON_FLUX_MODEL").context("set NEUTRON_FLUX_MODEL")?);
    let tokenizer = flux_models::text::Tokenizer::open(&root)?;
    let ids = tokenizer.encode_ordinary(include_str!("../kernels/network.cuh"))?;
    let mut base = model.new_session()?;
    model.prefill(&mut base, &ids, 96, Output::None)?;

    let b = 6usize;
    let mut batched = Vec::with_capacity(b);
    let mut serial = Vec::with_capacity(b);
    let mut anchors = Vec::with_capacity(b);
    let mask = [u32::MAX; 2];
    for r in 0..b {
        let mut s = model.fork(&base)?;
        let extra = r + 1;
        let last = model.forward(&mut s, &ids[96..96 + extra], Output::Greedy(mask))?;
        serial.push(model.fork(&s)?);
        batched.push(s);
        anchors.push(last.greedy[0]);
    }

    let masks = vec![mask; b];
    // 故意混入 allow_two = false 的槽位，强制同批内同时测试接受 2 词（零拷贝提交）与拒绝回退（D2D 恢复 state_after_0）。
    let allow_two: Vec<bool> = (0..b).map(|r| r % 3 != 0).collect();
    let mut emitted_batch = vec![Vec::new(); b];
    let mut emitted_serial = vec![Vec::new(); b];
    let mut serial_anchors = anchors.clone();

    for _round in 0..8 {
        let mut refs: Vec<&mut Session> = batched.iter_mut().collect();
        let (steps, _) = model.speculate_batch_greedy(&mut refs, &anchors, &masks, &allow_two)?;
        for r in 0..b {
            let (draft, fwd) = &steps[r];
            let mut produced = 1usize;
            if let Some(d) = *draft {
                emitted_batch[r].push(d);
                produced = 2;
            }
            let next_tok = fwd.greedy[0];
            emitted_batch[r].push(next_tok);
            anchors[r] = next_tok;

            for _ in 0..produced {
                let s_out =
                    model.forward(&mut serial[r], &[serial_anchors[r]], Output::Greedy(mask))?;
                let tok = s_out.greedy[0];
                emitted_serial[r].push(tok);
                serial_anchors[r] = tok;
            }
            ensure!(
                emitted_batch[r] == emitted_serial[r],
                "批内 MTP 槽位 {r} 与串行贪心解码不一致: {:?} vs {:?}",
                emitted_batch[r],
                emitted_serial[r]
            );
        }
    }
    Ok(())
}

fn standard_fixture() -> Result<(Model, PathBuf)> {
    let path = PathBuf::from(env::var_os("NEUTRON_FLUX_MODEL").context("set NEUTRON_FLUX_MODEL")?);
    let kv = match env::var("NEUTRON_FLUX_KV").as_deref() {
        Ok("fp8") => flux_models::execution::KvFormat::Fp8,
        _ => flux_models::execution::KvFormat::Bf16,
    };
    let model = Model::load(
        &path,
        Options {
            decode: DecodeMode::Auto,
            context_length: 4096,
            kv,
            ..Options::default()
        },
    )?;
    Ok((model, path))
}

#[test]
#[ignore = "用标准模型真实权重核对跨页、异长批次和 CUDA Graph 分片切换"]
fn standard_page_decode_graph() -> Result<()> {
    let (mut model, path) = standard_fixture()?;
    let tokenizer = flux_models::text::Tokenizer::open(&path)?;
    let ids = tokenizer
        .encode_ordinary("Compare the output of the two inference paths. ")?
        .into_iter()
        .cycle()
        .take(258)
        .collect::<Vec<_>>();
    let page = model.page_tokens();
    let mut boundaries = vec![page, 64, 128, 256];
    boundaries.sort_unstable();
    boundaries.dedup();
    for boundary in boundaries {
        let mut short = model.new_session()?;
        let mut long = model.new_session()?;
        model.prefill(&mut short, &ids, 15, Output::None)?;
        model.prefill(&mut long, &ids, boundary - 1, Output::None)?;
        let mut ref_short = model.fork(&short)?;
        let mut ref_long = model.fork(&long)?;
        for step in 0..3 {
            let tokens = [ids[short.len()], ids[long.len()]];
            // Dense host output forces eager execution with the same batch geometry.
            let (expected, _) = model.forward_batch(
                &mut [&mut ref_short, &mut ref_long],
                &tokens,
                &[Output::Last; 2],
            )?;
            // On replay, mask the eager winner to exercise dynamic slot data.
            let masks: [u32; 2] = std::array::from_fn(|r| {
                if step == 2 {
                    winner(&expected[r].logits[0]) as u32
                } else {
                    u32::MAX
                }
            });
            let heads = masks.map(|mask| Output::Greedy([mask, u32::MAX]));
            let (got, _) = model.forward_batch(&mut [&mut short, &mut long], &tokens, &heads)?;
            for (r, mask) in masks.into_iter().enumerate() {
                let logits = &expected[r].logits[0];
                let id = got[r].greedy[0];
                ensure!(logits.iter().all(|x| x.is_finite()), "非有限参考输出");
                ensure!(
                    id != mask
                        && logits
                            .iter()
                            .enumerate()
                            .all(|(i, &v)| i as u32 == mask || v <= logits[id as usize]),
                    "page={page} boundary={boundary} step={step} row={r} 图重放与直接执行不一致"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "用任意 Llama/Qwen2/Qwen3/Qwen3-MoE 权重验证单步解码、异构并发批解码及可选 PyTorch 参考对照"]
fn standard_model_batch_and_reference() -> Result<()> {
    let (mut model, path) = standard_fixture()?;
    let kv = model.options().kv;
    if let Some(ref_path) = env::var_os("NEUTRON_FLUX_STD_REFERENCE") {
        let bytes = fs::read(&ref_path)?;
        let data = SafeTensors::deserialize(&bytes)?;
        let ids: Vec<u32> = bytemuck::try_cast_slice::<_, i64>(data.tensor("input_ids")?.data())?
            .iter()
            .map(|&id| u32::try_from(id))
            .collect::<Result<_, _>>()?;
        let logits = data.tensor("logits")?;
        let &[rows, vocab] = logits.shape() else {
            bail!("参考 logits 需要二维张量");
        };
        ensure!(
            logits.dtype() == Dtype::F32 && rows == ids.len() && vocab > 0 && rows > 0,
            "参考 logits 形状或数据类型无效"
        );
        let expected: &[f32] = bytemuck::try_cast_slice(logits.data())?;
        let mut s = model.new_session()?;
        let got = model.forward(&mut s, &ids, Output::All)?;
        let report = logits::compare(&got.logits, expected.chunks_exact(vocab))?;
        let exact = report.matching_top1;
        let worst_rel = report.max_relative_l2;
        println!(
            "Standard ref ({rows} tokens, kv={kv:?}): argmax {exact}/{rows}, max_rel_l2 {worst_rel:.6}, first_mismatch {:?}",
            report.first_mismatch,
        );
        let max_rel = if kv == flux_models::execution::KvFormat::Fp8 {
            0.15
        } else {
            0.08
        };
        ensure!(
            exact * 100 >= ids.len() * 95 && worst_rel < max_rel,
            "Standard 模型与参考 logits 偏差过大: argmax={exact}/{}, rel={worst_rel:.6}",
            ids.len()
        );
    }

    let tokenizer = flux_models::text::Tokenizer::open(&path)?;
    let ids = tokenizer.encode_ordinary(
        "The quick brown fox jumps over the lazy dog. "
            .repeat(16)
            .as_str(),
    )?;
    let mut base = model.new_session()?;
    assert_eq!(base.private_bytes(), model.session_base_bytes());
    model.prefill(&mut base, &ids, 32, Output::None)?;
    let batch_size = 10usize;
    let mut batched = Vec::with_capacity(batch_size);
    let mut serial = Vec::with_capacity(batch_size);
    let mut cursors = Vec::with_capacity(batch_size);
    for r in 0..batch_size {
        let mut s = model.fork(&base)?;
        let extra = (r % 4) + 1;
        model.forward(&mut s, &ids[32..32 + extra], Output::None)?;
        serial.push(model.fork(&s)?);
        batched.push(s);
        cursors.push(32 + extra);
    }
    let outputs: Vec<Output> = (0..batch_size)
        .map(|r| match r % 3 {
            0 => Output::Last,
            1 => Output::Greedy([u32::MAX; 2]),
            _ => Output::TopK {
                k: 20,
                mask: [u32::MAX; 2],
            },
        })
        .collect();
    for step in 0..3 {
        let toks: Vec<u32> = cursors.iter().map(|&c| ids[c + step]).collect();
        let mut refs: Vec<&mut Session> = batched.iter_mut().collect();
        let (got, _) = model.forward_batch(&mut refs, &toks, &outputs)?;
        for r in 0..batch_size {
            let ref_out = model.forward(&mut serial[r], &[toks[r]], Output::Last)?;
            let ref_l = &ref_out.logits[0];
            match outputs[r] {
                Output::Last => {
                    ensure!(
                        winner(&got[r].logits[0]) == winner(ref_l),
                        "Standard batch slot {r} step {step} dense argmax 不一致"
                    );
                }
                Output::Greedy(_) => {
                    ensure!(
                        got[r].greedy[0] == winner(ref_l) as u32,
                        "Standard batch slot {r} step {step} greedy 不一致"
                    );
                }
                Output::TopK { .. } => {
                    ensure!(
                        got[r].ranked[0][0].id == winner(ref_l) as u32,
                        "Standard batch slot {r} step {step} topk top1 不一致"
                    );
                }
                _ => {}
            }
        }
    }

    // 若模型带内置 MTP（如 Qwen3.8-27B），同时验证贪心 MTP 草拟+验证+部分/全量提交与普通单步解码逐 token 100% 一致。
    if model.draft_width() > 1 {
        let mut s_plain = model.new_session()?;
        let mut s_mtp = model.new_session()?;
        let prompt = &ids[..64];
        let p0 = model.forward(&mut s_plain, prompt, Output::Greedy([u32::MAX; 2]))?;
        let m0 = model.forward(&mut s_mtp, prompt, Output::Greedy([u32::MAX; 2]))?;
        ensure!(
            p0.greedy == m0.greedy,
            "MTP 预填充首 token 与普通解码不一致"
        );
        let mut expected = vec![p0.greedy[0]];
        for _ in 0..48 {
            let last = *expected.last().unwrap();
            let step = model.forward(&mut s_plain, &[last], Output::Greedy([u32::MAX; 2]))?;
            expected.push(step.greedy[0]);
        }
        let mut got = vec![m0.greedy[0]];
        let mut rounds = 0usize;
        let mut accepted_drafts = 0usize;
        let mut drafted_total = 0usize;
        let sampling = flux_core::Sampling {
            temperature: 0.0,
            ..flux_core::Sampling::default()
        };
        while got.len() < expected.len() {
            let anchor = *got.last().unwrap();
            let remain = expected.len() - got.len();
            let plan = DraftPlan {
                depth: remain.min(5),
                high_acceptance: true,
            };
            let prop = model.propose(&mut s_mtp, anchor, &sampling, &[0.5; 7], plan)?;
            if let Model::Standard(m) = &model
                && m.fixed_greedy_mtp_depth().is_some()
            {
                assert_eq!(prop.tokens.len(), plan.depth);
            }
            let cnt = prop.tokens.len().min(remain);
            drafted_total += cnt;
            rounds += 1;
            if cnt == 0 {
                let step = model.forward(&mut s_mtp, &[anchor], Output::Greedy([u32::MAX; 2]))?;
                got.push(step.greedy[0]);
                continue;
            }
            let mut blk = Vec::with_capacity(cnt + 1);
            blk.push(anchor);
            blk.extend_from_slice(&prop.tokens[..cnt]);
            let ver = model.verify(&mut s_mtp, &blk, Output::Greedy([u32::MAX; 2]))?;
            let mut committed = 1usize;
            let mut replacement = None;
            for (idx, &dtok) in prop.tokens[..cnt].iter().enumerate() {
                if ver.greedy[idx] == dtok {
                    got.push(dtok);
                    committed += 1;
                    accepted_drafts += 1;
                } else {
                    replacement = Some(ver.greedy[idx]);
                    break;
                }
            }
            model.commit(&mut s_mtp, committed)?;
            if got.len() < expected.len() {
                got.push(replacement.unwrap_or(ver.greedy[cnt]));
            }
        }
        let matched = got.iter().zip(&expected).filter(|(a, b)| a == b).count();
        ensure!(
            got == expected,
            "Standard MTP 贪心输出与普通解码不一致，{matched}/{} 个位置匹配\n got={got:?}\n exp={expected:?}",
            expected.len()
        );
        println!(
            "Standard MTP parity: {matched}/{} tokens exact, rounds={rounds}, drafted={drafted_total}, accepted_drafts={accepted_drafts}, avg_tok/round={:.2}",
            expected.len(),
            (got.len() - 1) as f64 / rounds as f64
        );
    }
    Ok(())
}

#[test]
#[ignore = "真实权重检查分页边界的分叉隔离、历史回读和同路径逐位复现"]
fn standard_kv_fork_isolation() -> Result<()> {
    let (mut model, path) = standard_fixture()?;
    let page = model.page_tokens();
    let ids = flux_models::text::Tokenizer::open(&path)?
        .encode_ordinary("Check that two requests sharing a prefix can take different paths.")?;
    ensure!(ids.len() >= 4);
    let prefix: Vec<_> = ids.iter().copied().cycle().take(page - 1).collect();
    let mut parent = model.new_session()?;
    let mut independent = model.new_session()?;
    ensure!(parent.private_bytes() == model.session_base_bytes());
    model.forward(&mut parent, &prefix, Output::None)?;
    model.forward(&mut independent, &prefix, Output::None)?;
    let mut child = model.fork(&parent)?;
    // Both branches write the last slot of the first page and enter the next.
    model.forward(&mut child, &ids[..2], Output::None)?;
    model.forward(&mut parent, &ids[2..4], Output::None)?;
    model.forward(&mut independent, &ids[..2], Output::None)?;
    let actual = model.forward(&mut child, &ids[..1], Output::Last)?;
    let expected = model.forward(&mut independent, &ids[..1], Output::Last)?;
    let a = &actual.logits[0];
    let b = &expected.logits[0];
    ensure!(!a.is_empty() && a.len() == b.len());
    ensure!(
        a.iter()
            .zip(b)
            .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()),
        "分叉与独立执行的跨页续写结果不同"
    );
    Ok(())
}
