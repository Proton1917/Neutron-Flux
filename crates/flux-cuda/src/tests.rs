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
    let vision = model.vision.as_mut().context("缺少视觉权重")?;
    let expected = data.tensor("embeddings")?;
    let dim = vision.config.out_hidden_size;
    ensure!(
        expected.dtype() == Dtype::BF16 && expected.shape() == [image.token_count(), dim],
        "图像向量形状有误"
    );
    let target: &[u16] = bytemuck::try_cast_slice(expected.data())?;
    let mut actual = vec![0u16; target.len()];
    let start = std::time::Instant::now();
    let features = vision.encode(model.handle, &image, false, &|| Ok(()))?;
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
        let actual = model.run(&mut session, &ids, Output::All, false, Some(&mut routes))?;
        let mut matched = 0;
        for layer in 0..LAYERS {
            let name = format!("layers.{layer}.route_indices");
            let reference = data.tensor(&name)?;
            let expected: &[i64] = bytemuck::try_cast_slice(reference.data())?;
            ensure!(expected.len() == ids.len() * TOP_K, "CPU 专家索引形状有误");
            for (r, selected) in expected.chunks_exact(TOP_K).enumerate() {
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
        let mut correct = 0;
        let mut max_error = 0f32;
        let mut worst_relative = 0f64;
        for (got, reference) in actual.logits.iter().zip(values.chunks_exact(VOCAB)) {
            correct += usize::from(winner(got) == winner(reference));
            let mut error = 0.;
            let mut norm = 0.;
            for (&a, &b) in got.iter().zip(reference) {
                ensure!(a.is_finite() && b.is_finite(), "logit 含有异常值");
                error += f64::from(a - b).powi(2);
                norm += f64::from(b).powi(2);
                max_error = max_error.max((a - b).abs());
            }
            worst_relative = worst_relative.max((error / norm).sqrt());
        }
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
