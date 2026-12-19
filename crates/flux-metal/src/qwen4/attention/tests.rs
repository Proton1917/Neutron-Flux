use super::*;

const ROWS: usize = 65;
const CONTEXT: usize = 2 * PAGE_TOKENS + ROWS;
const OUT_WIDTH: usize = ATTENTION_HEADS * HEAD_DIM;

#[test]
#[ignore = "需要支持融合预填充的 Apple Silicon 和 Metal"]
fn fused_prefill_matches_baseline() -> Result<()> {
    let gpu = Gpu::with_fused_prefill(true)?;
    let baseline = AttentionScratch::with_prefill(&gpu, ROWS, CONTEXT, false)?;
    let fused = AttentionScratch::with_prefill(&gpu, ROWS, CONTEXT, true)?;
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
        // 覆盖分派边界、128 个 token 的尾块、跨页、首次稀疏选组和第二个 64 行分块。
        for (start, count) in [
            (0, 9),
            (9, 8),
            (17, ROWS),
            (124, 9),
            (PAGE_TOKENS - 3, ROWS),
            (2 * PAGE_TOKENS - 20, 8),
            (2 * PAGE_TOKENS - 12, 9),
            (2 * PAGE_TOKENS - 3, ROWS),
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
                    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-4,
                    "{format:?} start={start} count={count} i={i} baseline={a} fused={b}"
                );
            }
        }
    }
    Ok(())
}
