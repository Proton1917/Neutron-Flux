use super::*;
use crate::{DecodeMode, Model, Options, Output};
use flux_models::text::Tokenizer;
use std::{
    env, fs,
    path::{Path, PathBuf},
};

const ROWS: usize = 273;
const CONTEXT: usize = 8 * PAGE_TOKENS;
const OUT_WIDTH: usize = ATTENTION_HEADS * HEAD_DIM;

#[test]
#[ignore = "需要支持融合预填充的 Apple Silicon 和 Metal"]
fn fused_prefill_matches_baseline() -> Result<()> {
    let gpu = Gpu::with_fused_prefill(true)?;
    let baseline = AttentionScratch::with_prefill(&gpu, ROWS, CONTEXT, false)?;
    let fused = AttentionScratch::with_prefill(&gpu, ROWS, CONTEXT, true)?;
    assert_eq!(fused.scores.resource_id(), fused.partial.resource_id());
    assert!(fused.partial.len() < baseline.partial.len());
    let expected = gpu.alloc(ROWS * OUT_WIDTH * size_of::<f32>())?;
    let actual = gpu.alloc(expected.len())?;
    let unwritten = vec![f32::NAN; ROWS * OUT_WIDTH];
    let norm = gpu.alloc(HEAD_DIM * size_of::<u16>())?;
    norm.write(&[0u16; HEAD_DIM]);

    for format in [KvFormat::Bf16, KvFormat::Int8] {
        let mut reference = AttentionState::new(&gpu, CONTEXT, format)?;
        let mut candidate = AttentionState::new(&gpu, CONTEXT, format)?;
        let mut seed = 0x5eed_u32;
        let mut input = |len: usize| -> Result<Buffer> {
            let values: Vec<_> = (0..len)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    seed as i32 as f32 / i32::MAX as f32
                })
                .collect();
            let buffer = gpu.alloc(len * size_of::<f32>())?;
            buffer.write(&values);
            Ok(buffer)
        };
        let q = input(ROWS * 2 * OUT_WIDTH)?;
        // 依次覆盖 8/9 行分派、SIMD 尾块、页边界和首次稀疏选组。
        for (start, count) in [
            (0, 9),
            (9, 8),
            (17, 65),
            (124, 9),
            (PAGE_TOKENS - 3, 65),
            (2 * PAGE_TOKENS - 20, 8),
            (2 * PAGE_TOKENS - 12, 9),
            (2 * PAGE_TOKENS - 3, 65),
            // 16K 时共享缓冲容纳 268 行索引，最后 5 行改用短批次打分。
            (CONTEXT - ROWS, ROWS),
        ] {
            // 样本之间只在各自的缓存里追加前缀，保留跨块的索引历史。
            while reference.len() < start + count {
                let pos = reference.len();
                let compare = pos == start;
                let rows = if compare {
                    count
                } else {
                    (start - pos).min(ROWS)
                };
                let k = input(rows * KV_HEADS * HEAD_DIM)?;
                let v = input(rows * KV_HEADS * HEAD_DIM)?;
                let index = input(rows * (INDEX_HEADS + 1) * INDEX_DIM)?;
                let enc = gpu.encoder()?;
                for (state, scratch, output) in [
                    (&mut reference, &baseline, &expected),
                    (&mut candidate, &fused, &actual),
                ] {
                    state.prepare(&gpu, pos, rows)?;
                    if compare {
                        output.write(&unwritten);
                    }
                    state.encode(
                        &enc,
                        scratch,
                        pos,
                        rows,
                        &q,
                        &k,
                        &v,
                        &index,
                        &norm,
                        &norm,
                        &norm,
                        &norm,
                        compare.then_some(output),
                    );
                }
                enc.finish()?;
            }
            assert!(!baseline.reported_prefill.get());
            assert_eq!(fused.reported_prefill.replace(false), count > SPLIT_ROWS);
            for row in 0..count {
                let visible = start + row + 1;
                assert_eq!(
                    baseline.selected_groups(row, visible),
                    fused.selected_groups(row, visible),
                    "{format:?} visible={visible}"
                );
            }
            let len = count * OUT_WIDTH;
            let a = expected.read::<f32>(len);
            let b = actual.read::<f32>(len);
            for (i, (a, b)) in a.into_iter().zip(b).enumerate() {
                assert!(
                    a.is_finite() && b.is_finite() && a == b,
                    "{format:?} start={start} count={count} i={i} baseline={a} fused={b}"
                );
            }
        }
    }
    Ok(())
}

fn test_prompt() -> Result<(PathBuf, Vec<u32>)> {
    let root = PathBuf::from(env::var("NEUTRON_FLUX_MODEL")?);
    let corpus = fs::read_to_string(env::var("NEUTRON_FLUX_CORPUS")?)?;
    // 与 validation/metal_prefill.py 使用同一语料前缀，留一个 token 检查续写。
    let text = format!("BENCH-3b3ba19ba6624d8393396a365328364b {corpus}");
    let tokens = Tokenizer::open(&root)?.encode(&text)?;
    ensure!(tokens.len() > CONTEXT, "测试语料须超过 {CONTEXT} 个 token");
    Ok((root, tokens))
}

fn compare_blocks(
    root: &Path,
    tokens: &[u32],
    kv: KvFormat,
    decode: DecodeMode,
    chunk: usize,
    check_each: bool,
) -> Result<()> {
    let options = Options {
        context_length: CONTEXT + 128,
        chunk_size: chunk,
        decode,
        kv,
        ..Options::default()
    };
    let mut model = Model::load(root, options)?;
    let Model::Qwen4(qwen) = &model else {
        anyhow::bail!("需要 Qwen4 MoE 检查点")
    };
    ensure!(qwen.gpu.fused_prefill, "请设置 NFLUX_METAL_PREFILL=fused");
    let mut alternate = AttentionScratch::with_prefill(&qwen.gpu, chunk, CONTEXT + 128, false)?;
    let mut select = |model: &mut Model, path: usize| {
        let Model::Qwen4(qwen) = model else {
            unreachable!()
        };
        if qwen.work.attention.fused_prefill != (path == 1) {
            std::mem::swap(&mut qwen.work.attention, &mut alternate);
        }
    };
    let mut elapsed = [0.0; 2];
    let mut wins = 0;
    let passes = if check_each { 1 } else { 2 };
    for pass in 0..passes {
        let mut sessions = [model.new_session()?, model.new_session()?];
        for (block, end) in (chunk..=CONTEXT).step_by(chunk).enumerate() {
            let output = if check_each || end == CONTEXT {
                Output::Last
            } else {
                Output::None
            };
            let mut logits = [Vec::new(), Vec::new()];
            let mut times = [0.0; 2];
            // 同一份权重，两个独立会话。逐块交替，第二轮反转执行次序。
            let first = (block + pass) % 2;
            for path in [first, 1 - first] {
                select(&mut model, path);
                let result = model.prefill(&mut sessions[path], &tokens[..CONTEXT], end, output)?;
                assert_eq!(sessions[path].len(), end);
                logits[path] = result.logits;
                times[path] = result.gpu_seconds;
                elapsed[path] += times[path];
            }
            wins += usize::from(times[1] < times[0]);
            if output == Output::Last {
                assert_eq!(logits[0].len(), 1);
                assert_eq!(logits[0][0].len(), flux_models::qwen4::VOCAB);
                assert!(logits[0][0].iter().all(|v| v.is_finite()));
            } else {
                assert!(logits[0].is_empty());
            }
            assert!(
                logits[0] == logits[1],
                "{kv:?} {decode:?} 在 {end} 个 token 后的 logits 不一致"
            );
        }
        let mut next = [Vec::new(), Vec::new()];
        for (path, session) in sessions.iter_mut().enumerate() {
            select(&mut model, path);
            next[path] = model
                .forward(session, &[tokens[CONTEXT]], Output::Last)?
                .logits;
        }
        assert_eq!(next[0].len(), 1);
        assert_eq!(next[0][0].len(), flux_models::qwen4::VOCAB);
        assert!(next[0][0].iter().all(|v| v.is_finite()));
        assert!(next[0] == next[1], "{kv:?} {decode:?} 缓存续写分歧");
    }
    if !check_each {
        eprintln!(
            "{kv:?} {decode:?} chunk={chunk} baseline={:.6}s fused={:.6}s faster_blocks={wins}/{}",
            elapsed[0],
            elapsed[1],
            passes * CONTEXT / chunk
        );
    }
    Ok(())
}

#[test]
#[ignore = "用 NEUTRON_FLUX_MODEL 和 NEUTRON_FLUX_CORPUS 逐块比较完整词表"]
fn fused_prefill_preserves_logits_across_pages() -> Result<()> {
    let (root, tokens) = test_prompt()?;
    for kv in [KvFormat::Bf16, KvFormat::Int8] {
        compare_blocks(&root, &tokens, kv, DecodeMode::Plain, 1024, true)?;
    }
    Ok(())
}

#[test]
#[ignore = "需要真实权重、至少 16K 的语料和原生 MTP，逐块交替计时"]
fn paired_prefill_gpu_times() -> Result<()> {
    let (root, tokens) = test_prompt()?;
    for chunk in [1024, 2048] {
        for kv in [KvFormat::Bf16, KvFormat::Int8] {
            for mode in [DecodeMode::Mtp, DecodeMode::Plain] {
                compare_blocks(&root, &tokens, kv, mode, chunk, false)?;
            }
        }
    }
    Ok(())
}
