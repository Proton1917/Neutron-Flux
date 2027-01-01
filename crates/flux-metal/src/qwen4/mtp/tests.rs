use super::*;
use crate::{DecodeMode, Model, Output, Session};
use flux_models::qwen4::Model as Checkpoint;
use half::bf16;
use std::{env, path::PathBuf};

#[test]
fn lookup_uses_the_latest_continuation_and_obeys_depth() {
    let mut history: Vec<_> = (1..=11).collect();
    let plan = DraftPlan {
        depth: 2,
        high_acceptance: false,
    };
    assert!(lookup(&history, 8, plan).is_none());
    history.extend(1..=8);
    history.extend([18, 19, 20]);
    history.extend(1..=7);
    let draft = lookup(&history, 8, plan).unwrap();
    assert_eq!(draft.tokens, [18, 19]);
    assert_eq!(draft.distributions, [vec![(18, 1.)], vec![(19, 1.)]]);
    assert!(lookup(&history, 7, plan).is_none());
    assert!(
        lookup(
            &history,
            8,
            DraftPlan {
                high_acceptance: true,
                ..plan
            }
        )
        .is_none()
    );
}

#[test]
#[ignore = "需要 NEUTRON_FLUX_MODEL 指定 MLX 4bit 检查点"]
fn draft_pages_match_full_projection_and_top_k() -> Result<()> {
    let root = PathBuf::from(env::var("NEUTRON_FLUX_MODEL")?);
    let model = Checkpoint::open(&root)?;
    let gpu = Gpu::new()?;
    let mapped = Mapped::new(&gpu, &model, false, 0);
    let head = mapped.matrix("lm_head", VOCAB, HIDDEN)?;
    let recent = [0, 511, 512, 32767, 32768, 220456, 65537, 220456];
    let last = VOCAB as u32 - 1;
    let greedy = DraftHead::new(&head, VOCAB, &recent, last, false);
    assert_eq!(greedy.outputs(), 32768 + 4 * PAGE_ROWS);
    assert!(matches!(
        DraftHead::new(&head, 32768, &recent, last, false),
        DraftHead::Direct(_)
    ));
    let sampled = DraftHead::new(&head, VOCAB, &recent, last, true);
    // 前缀 16 页，三个孤立的页、220456 所在的整个区间以及锚点。
    assert_eq!(sampled.outputs(), (16 + 3 + 8 + 1) * PAGE_ROWS);
    let end = DraftHead::new(&head, VOCAB, &[last], last, true);
    assert_eq!(end.outputs(), (16 + 5) * PAGE_ROWS);
    let raw = gpu.alloc(HIDDEN * 2)?;
    Embedding::open(&model)?.gather(&[525], &raw);
    let x = gpu.alloc(HIDDEN * 4)?;
    x.write(
        &raw.read::<bf16>(HIDDEN)
            .into_iter()
            .map(bf16::to_f32)
            .collect::<Vec<_>>(),
    );
    let scores = gpu.alloc(VOCAB * 4)?;
    let tiles = gpu.alloc(VOCAB.div_ceil(crate::dense::TOPK_TILE) * 20 * size_of::<TopEntry>())?;
    let top = gpu.alloc(20 * size_of::<TopEntry>())?;
    let enc = gpu.encoder()?;
    head.draft_token(&enc, &x, &scores);
    enc.finish()?;
    let reference = scores.read::<f32>(VOCAB);
    for draft in [greedy, sampled] {
        assert_eq!(draft.token(u32::MAX), u32::MAX);
        let enc = gpu.encoder()?;
        draft.encode(&enc, &x, &scores);
        enc.top_k(&scores, &tiles, &top, 1, draft.outputs(), 20, [u32::MAX; 2]);
        enc.finish()?;
        let mut ids: Vec<_> = (0..draft.outputs() as u32)
            .map(|i| draft.token(i))
            .collect();
        assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(ids.last(), Some(&last));
        assert!(recent.iter().all(|id| ids.binary_search(id).is_ok()));
        for (&id, score) in ids.iter().zip(scores.read::<f32>(draft.outputs())) {
            assert_eq!(score, reference[id as usize]);
        }
        ids.sort_unstable_by(|&a, &b| {
            reference[b as usize]
                .total_cmp(&reference[a as usize])
                .then(a.cmp(&b))
        });
        for (&expected, got) in ids.iter().zip(top.read::<TopEntry>(20)) {
            assert_eq!(draft.token(got.token), expected);
            assert_eq!(got.score, reference[expected as usize]);
        }
    }
    Ok(())
}

#[test]
#[ignore = "需要 NEUTRON_FLUX_MODEL 指定带 MTP 的真实检查点"]
fn lookup_partial_commit_matches_single_step_cache() -> Result<()> {
    let root = PathBuf::from(env::var("NEUTRON_FLUX_MODEL")?);
    let mut model = Model::load(
        &root,
        Options {
            context_length: 128,
            decode: DecodeMode::Mtp,
            ..Options::default()
        },
    )?;
    let prompt: Vec<_> = (101..=115).chain(101..=107).collect();
    let mut branch = model.new_session()?;
    model.forward(&mut branch, &prompt, Output::None)?;
    let mut serial = model.fork(&branch)?;
    let sampling = flux_core::Sampling {
        temperature: 0.,
        ..Default::default()
    };
    let draft = model.propose(
        &mut branch,
        108,
        &sampling,
        &[],
        DraftPlan {
            depth: 7,
            high_acceptance: false,
        },
    )?;
    assert_eq!(draft.tokens, [109, 110, 111, 112, 113, 114, 115]);
    let mut block = vec![108];
    block.extend(draft.tokens);
    let verified = model.verify(&mut branch, &block, Output::All)?;
    model.commit(&mut branch, 3)?;
    for (i, token) in block[..3].iter().enumerate() {
        let reference = model.forward(&mut serial, &[*token], Output::Last)?;
        assert!(verified.logits[i] == reference.logits[0]);
    }
    let a = model.forward(&mut branch, &[191], Output::Last)?;
    let b = model.forward(&mut serial, &[191], Output::Last)?;
    assert!(a.logits == b.logits);
    let (Session::Qwen4(a), Session::Qwen4(b)) = (branch, serial) else {
        unreachable!()
    };
    let (a, b) = (a.mtp.unwrap(), b.mtp.unwrap());
    assert_eq!(a.position(), b.position());
    for i in prompt.len() - 1..a.kv.len() {
        assert_eq!(a.kv.cached_kv(i), b.kv.cached_kv(i));
    }
    assert!(a.previous.read::<f32>(WIDTH) == b.previous.read::<f32>(WIDTH));
    Ok(())
}
