//! A deterministic executor exercises the worker without either native SDK.
use std::{cell::RefCell, path::Path, rc::Rc, time::Duration};

use anyhow::Result;
use flux_core::{Event, FinishReason, GenerateRequest, Sampling};
use flux_models::execution::{DecodeMode, DraftPlan, Forward, Options, Output, Proposal};
use tokio_util::sync::CancellationToken;

use crate::{
    Metrics, Runtime,
    batch::Batcher,
    cache::PrefixCache,
    executor::{Backend, Limits, MemoryPolicy, SessionState},
};

fn write_tokenizer(root: &std::path::Path) -> std::io::Result<()> {
    use std::fs::write;

    write(
        root.join("config.json"),
        r#"{"model_type":"llama","hidden_size":8,"num_hidden_layers":1,
            "vocab_size":8,"max_position_embeddings":1024,"eos_token_id":7}"#,
    )?;
    write(
        root.join("tokenizer_config.json"),
        r#"{"chat_template":"{{ messages[0].content }}"}"#,
    )?;
    write(
        root.join("tokenizer.json"),
        r#"{"model":{"type":"WordLevel","unk_token":"<unk>",
            "vocab":{"<unk>":0,"a":1,"b":2,"c":3,"d":4,"e":5,"f":6,"<eos>":7}}}"#,
    )
}

struct State(Vec<u32>);

impl SessionState for State {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn private_bytes(&self) -> usize {
        self.len() * size_of::<u32>()
    }
}

// Neither model nor session needs Clone. Rc also checks thread confinement.
struct Counter<const MANAGED: bool, const SHORT_VERIFY: bool = false> {
    options: Options,
    pressure: bool,
    balances: usize,
    capacity: Rc<usize>,
    omit_batch_row: bool,
}

impl<const M: bool, const SHORT: bool> MemoryPolicy for Counter<M, SHORT> {
    const MANAGES_RESIDENCY: bool = M;
    fn recommended_bytes(&self) -> usize {
        *self.capacity
    }
    fn allocated_bytes(&self) -> usize {
        0
    }
    fn headroom(&self) -> Result<usize> {
        Ok(*self.capacity)
    }
    fn session_base_bytes(&self) -> Option<usize> {
        (!M).then_some(8)
    }
    fn kv_write_lookback(&self) -> usize {
        usize::from(self.options.decode == DecodeMode::Mtp)
    }
    fn under_pressure(&self) -> Result<bool> {
        assert!(M, "fixed-residency backend was polled");
        Ok(self.pressure)
    }
    fn shed_under_pressure(&mut self, _: usize) -> Result<()> {
        assert!(M && self.pressure);
        self.pressure = false;
        Ok(())
    }
    fn balance_memory(&mut self, _: usize, _: usize, _: bool) -> Result<()> {
        assert!(M && !self.pressure);
        self.balances += 1;
        Ok(())
    }
}

fn predict(tokens: &[u32]) -> Forward {
    Forward {
        logits: vec![],
        ranked: vec![],
        greedy: tokens.iter().map(|id| id % 6 + 1).collect(),
        gpu_seconds: 0.,
    }
}

impl<const M: bool, const SHORT: bool> Backend for Counter<M, SHORT> {
    type Session = State;
    const GREEDY_PREFILL: bool = true;
    const LIMITS: Limits = Limits {
        requests: 4,
        active: 2,
        snapshots: 2,
    };

    fn load(_: &Path, options: Options) -> Result<Self> {
        Ok(Self {
            options,
            pressure: M,
            balances: 0,
            capacity: Rc::new(4096),
            omit_batch_row: false,
        })
    }
    fn options(&self) -> &Options {
        &self.options
    }
    fn page_tokens(&self) -> usize {
        4
    }
    fn kv_page_bytes(&self) -> usize {
        16
    }
    fn new_session(&self) -> Result<State> {
        Ok(State(Vec::new()))
    }
    fn fork(&self, source: &State) -> Result<State> {
        Ok(State(source.0.clone()))
    }

    fn prefill(
        &mut self,
        session: &mut State,
        tokens: &[u32],
        end: usize,
        output: Output,
    ) -> Result<Forward> {
        assert!(!self.pressure);
        if M && session.is_empty() {
            assert!(self.balances > 0, "missing initial weight placement");
        }
        assert!(session.len() < end);
        assert_eq!(session.0, tokens[..session.len()]);
        session.0.extend_from_slice(&tokens[session.len()..end]);
        if let Output::Greedy(mask) = output {
            assert_eq!(mask, [u32::MAX; 2]);
            let mut result = predict(&tokens[end - 1..end]);
            // A distinct synthetic time lets the test identify the selected head.
            result.gpu_seconds = 0.125;
            return Ok(result);
        }
        let mut result = predict(&[]);
        if output != Output::None {
            assert_eq!(output, Output::Last);
            let mut logits = vec![0.; 8];
            logits[(tokens[end - 1] % 6 + 1) as usize] = 1.;
            result.logits.push(logits);
        }
        Ok(result)
    }
    fn forward(&mut self, session: &mut State, tokens: &[u32], _: Output) -> Result<Forward> {
        if M {
            assert!(self.balances >= 2, "missing post-prefill adjustment");
        }
        session.0.extend_from_slice(tokens);
        Ok(predict(tokens))
    }
    fn max_batch(&self) -> usize {
        2
    }
    fn forward_batch(
        &mut self,
        sessions: &mut [&mut State],
        tokens: &[u32],
        outputs: &[Output],
    ) -> Result<(Vec<Forward>, f64)> {
        let mut results = Vec::new();
        for ((session, token), &output) in sessions.iter_mut().zip(tokens).zip(outputs) {
            results.push(self.forward(session, std::slice::from_ref(token), output)?);
        }
        if self.omit_batch_row {
            results.pop();
        }
        Ok((results, 0.))
    }
    fn max_spec_batch(&self) -> usize {
        if self.options.decode == DecodeMode::Mtp {
            self.options.chunk_size / 2
        } else {
            0
        }
    }
    fn speculate_batch_greedy(
        &mut self,
        sessions: &mut [&mut State],
        anchors: &[u32],
        _: &[[u32; 2]],
        _: &[bool],
    ) -> Result<flux_models::execution::SpecBatchStep> {
        let mut steps = Vec::new();
        for (session, &anchor) in sessions.iter_mut().zip(anchors) {
            let draft = anchor % 6 + 1;
            session.0.extend([anchor, draft]);
            steps.push((Some(draft), predict(&[draft])));
        }
        Ok((steps, 0.))
    }
    fn draft_width(&self) -> usize {
        if self.options.decode == DecodeMode::Mtp {
            2
        } else {
            1
        }
    }
    fn propose(
        &mut self,
        _: &mut State,
        anchor: u32,
        _: &Sampling,
        _: &[f32],
        plan: DraftPlan,
    ) -> Result<Proposal> {
        assert_eq!(plan.depth, 1);
        Ok(Proposal {
            tokens: vec![anchor % 6 + 1],
            parents: vec![],
            distributions: vec![],
            gpu_seconds: 0.,
        })
    }
    fn verify(&mut self, session: &mut State, tokens: &[u32], _: Output) -> Result<Forward> {
        session.0.extend_from_slice(tokens);
        Ok(predict(if SHORT { &[] } else { tokens }))
    }
    fn commit(&mut self, _: &mut State, accepted: usize) -> Result<f64> {
        assert_eq!(accepted, if SHORT { 1 } else { 2 });
        Ok(0.)
    }
}

fn options(decode: DecodeMode) -> Options {
    Options {
        context_length: 1024,
        ple_cache_bytes: 0,
        chunk_size: 2,
        decode,
        ..Options::default()
    }
}

#[test]
fn registry_keeps_selection_and_worker_type_together() -> Result<()> {
    use crate::Registration;
    use flux_models::backend::{CUDA, METAL};
    let dir = tempfile::tempdir()?;
    write_tokenizer(dir.path())?;
    let entries = [
        Registration::new::<Counter<true>>(&METAL, || Ok(vec![]), |_, _, _, o| Ok(o), |_, _| None),
        Registration::new::<Counter<false>>(&CUDA, || Ok(vec![]), |_, _, _, o| Ok(o), |_, _| None),
    ];
    let mut visited = Vec::new();
    let selected = Registration::select(&entries, "auto", |entry| {
        visited.push(entry.profile.name);
        anyhow::ensure!(
            entry
                .profile
                .supports_kv(flux_models::execution::KvFormat::Fp8),
            "KV"
        );
        Ok(())
    })?;
    assert_eq!(visited, ["metal", "cuda"]);
    let runtime = selected.load(dir.path(), options(DecodeMode::Plain))?;
    assert_eq!(runtime.memory_budget().session_base_bytes, Some(8));
    let manual = Registration::select(&entries, "metal", |_| unreachable!())?;
    assert!(
        manual
            .load(dir.path(), options(DecodeMode::Plain))?
            .memory_budget()
            .session_base_bytes
            .is_none()
    );
    assert!(Registration::select(&entries, "missing", |_| unreachable!()).is_err());
    assert!(Registration::select(&[], "auto", |_| unreachable!()).is_err());
    let failure = Registration::select(&entries, "auto", |_| anyhow::bail!("busy"))
        .err()
        .unwrap()
        .to_string();
    assert!(failure.contains("metal (busy)") && failure.contains("cuda (busy)"));
    Ok(())
}

#[tokio::test]
async fn on_demand_uses_registered_worker_and_reloads_after_idle() -> Result<()> {
    use crate::Registration;
    use flux_core::Engine;
    use flux_models::{ModelInfo, backend::CUDA, execution::KvFormat, ple::PleMode};

    let dir = tempfile::tempdir()?;
    let root = dir.path();
    write_tokenizer(root)?;
    std::fs::write(
        root.join("config.json"),
        r#"{"model_type":"qwen3_5_text","hidden_size":8,"num_hidden_layers":1,
            "vocab_size":8,"max_position_embeddings":1024,"eos_token_id":7,
            "mtp_num_hidden_layers":1}"#,
    )?;
    let info = ModelInfo::open(root)?;
    // The profile allows FP8 and advertises MTP. This worker can only finish
    // a request if Auto reaches the loader instead of forcing verification.
    let entry = Registration::new::<Counter<false, true>>(
        &CUDA,
        || Ok(vec![]),
        |_, _, _, o| Ok(o),
        |_, _| None,
    );
    let config = Options {
        kv: KvFormat::Fp8,
        ple_mode: PleMode::Mmap,
        ..options(DecodeMode::Auto)
    };
    let tokenizer = root.join("tokenizer.json");
    let vocab = std::fs::read(&tokenizer)?;
    std::fs::remove_file(&tokenizer)?;
    let engine = entry.on_demand(root, config, &info)?;
    assert_eq!(engine.context_length(), 1024);
    let request = GenerateRequest {
        messages: vec![serde_json::json!({"role":"user","content":"a"})],
        max_tokens: 3,
        sampling: Sampling {
            temperature: 0.,
            ..Sampling::default()
        },
        ..GenerateRequest::default()
    };
    for _ in 0..2 {
        std::fs::write(&tokenizer, &vocab)?;
        let mut events = engine.generate(request.clone(), CancellationToken::new())?;
        let mut finished = false;
        while let Some(event) = events.recv().await {
            if let Event::Finished { usage, .. } = event? {
                assert_eq!((usage.completion_tokens, usage.cached_tokens), (3, 0));
                finished = true;
            }
        }
        assert!(finished);
        std::fs::remove_file(&tokenizer)?;
        let mut events = engine.generate(request.clone(), CancellationToken::new())?;
        assert!(events.recv().await.unwrap().is_err());
    }
    Ok(())
}

#[test]
fn active_jobs_fit_private_state_and_one_kv_page() {
    let limits = Limits {
        requests: 512,
        active: 256,
        snapshots: 64,
    };
    // Synthetic budgets in MiB: 21 GiB loaded, 1 GiB headroom, 512 MiB PLE.
    let slots = |gib: usize, extra: usize| {
        let available = ((gib - 22) * 1024 - 512).saturating_sub(extra);
        limits.active_for_budget(available, 76, 56)
    };
    assert_eq!(slots(96, 0), 256);
    assert_eq!(slots(32, 0), 73);
    assert_eq!(slots(32, 1024), 65);
    assert_eq!(slots(32, 10 * 1024), 1);
    assert_eq!(limits.active_for_budget(100, 0, 0), 256);
    assert_eq!(limits.active_for_budget(100, usize::MAX, 1), 1);
}

#[test]
fn worker_uses_cache_budget_only_when_backend_opts_in() -> Result<()> {
    let dir = tempfile::tempdir()?;
    write_tokenizer(dir.path())?;
    let mut config = options(DecodeMode::Plain);
    // 8 private bytes plus one 16-byte page per session, with a static cap of 2.
    for (available, expected) in [(48, 2), (47, 1), (0, 1)] {
        config.ple_cache_bytes = 4096 - available;
        let runtime = Runtime::load_with::<Counter<false>>(dir.path(), config.clone())?;
        assert_eq!(runtime.active_limit(), expected);
        let b = runtime.memory_budget();
        assert_eq!(b.active_limit, expected);
        assert_eq!(b.allocated_bytes, 0);
        assert_eq!(b.admission_bytes, Some(available));
        assert_eq!(b.session_base_bytes, Some(8));
        assert_eq!(b.context_kv_bytes, 4096);
        assert_eq!(b.kv.bytes_for(4), Some(16));
        assert_eq!(b.kv.bytes_for(5), Some(32));
        assert_eq!(b.kv.bytes_for(usize::MAX), None);
    }
    let fixed = Runtime::load_with::<Counter<true>>(dir.path(), config)?;
    assert_eq!(fixed.active_limit(), 2);
    assert_eq!(fixed.memory_budget().admission_bytes, None);
    assert_eq!(fixed.memory_budget().session_base_bytes, None);
    Ok(())
}

async fn run(runtime: &Runtime, tokens: &[u32]) -> Result<(Metrics, usize)> {
    run_with_cache(runtime, tokens, true).await
}

async fn run_with_cache(
    runtime: &Runtime,
    tokens: &[u32],
    cache: bool,
) -> Result<(Metrics, usize)> {
    let request = GenerateRequest {
        raw_completion: true,
        max_tokens: 5,
        sampling: Sampling {
            temperature: 0.,
            ..Sampling::default()
        },
        ..GenerateRequest::default()
    };
    let (mut events, report) = runtime.profile(
        request,
        Some(tokens.to_vec()),
        cache,
        CancellationToken::new(),
    )?;
    while let Some(event) = events.recv().await {
        if let Event::Finished { reason, usage } = event? {
            assert_eq!(reason, FinishReason::Length);
            assert_eq!(usage.prompt_tokens, tokens.len());
            assert_eq!(usage.completion_tokens, 5);
            return Ok((report.await?, usage.cached_tokens));
        }
    }
    anyhow::bail!("missing finish event")
}

#[test]
fn shared_kv_lookback_charges_the_preceding_page_only_at_the_boundary() -> Result<()> {
    for mode in [DecodeMode::Plain, DecodeMode::Mtp] {
        let model = Counter::<false>::load(Path::new("."), options(mode))?;
        let cache = PrefixCache::new(&model, model.options());
        assert_eq!(cache.first_shared_write(0), 0);
        for offset in 1usize..=16 {
            let last = (offset + 1).div_ceil(model.page_tokens());
            let writes = last - cache.first_shared_write(offset);
            let crosses = mode == DecodeMode::Mtp && offset.is_multiple_of(model.page_tokens());
            assert_eq!(writes, if crosses { 2 } else { 1 });
        }
    }
    Ok(())
}

#[tokio::test]
async fn snapshot_budget_includes_copy_on_the_next_append() -> Result<()> {
    let dir = tempfile::tempdir()?;
    write_tokenizer(dir.path())?;
    for (mode, budget, expected) in [
        (DecodeMode::Plain, 48, 4),
        (DecodeMode::Mtp, 48, 0),
        (DecodeMode::Mtp, 64, 4),
    ] {
        let mut config = options(mode);
        // 16 private bytes and two future pages. The shifted writer also
        // needs a 16-byte copy of the shared full page on the next step.
        config.ple_cache_bytes = 4096 - budget;
        let runtime = Runtime::load_with::<Counter<false>>(dir.path(), config)?;
        run(&runtime, &[1, 2, 3, 4]).await?;
        let (result, cached) = run(&runtime, &[1, 2, 3, 4, 2]).await?;
        assert_eq!(cached, expected);
        assert_eq!(result.tokens, [3, 4, 5, 6, 1]);
    }
    Ok(())
}

#[tokio::test]
async fn greedy_prefill_keeps_reusable_logits_only_for_cached_requests() -> Result<()> {
    let dir = tempfile::tempdir()?;
    write_tokenizer(dir.path())?;
    let runtime = Runtime::load_with::<Counter<false>>(dir.path(), options(DecodeMode::Plain))?;
    let tokens = [1, 2, 3, 4];
    let (direct, _) = run_with_cache(&runtime, &tokens, false).await?;
    assert_eq!(direct.prefill_gpu_seconds, 0.125);
    let (dense, cached) = run(&runtime, &tokens).await?;
    assert_eq!(cached, 0);
    assert_eq!(dense.prefill_gpu_seconds, 0.);
    assert_eq!(direct.tokens, dense.tokens);
    let (reused, cached) = run(&runtime, &tokens).await?;
    assert_eq!(cached, tokens.len());
    assert_eq!(direct.tokens, reused.tokens);
    Ok(())
}

#[tokio::test]
async fn runtime_forks_cached_session_and_keeps_decode_order() -> Result<()> {
    let dir = tempfile::tempdir()?;
    write_tokenizer(dir.path())?;
    let runtime = Runtime::load_with::<Counter<false>>(dir.path(), options(DecodeMode::Plain))?;
    let (first, cached) = run(&runtime, &[1, 2, 3, 4]).await?;
    assert_eq!(first.tokens, [5, 6, 1, 2, 3]);
    assert_eq!(cached, 0);
    let (next, cached) = run(&runtime, &[1, 2, 3, 4, 2]).await?;
    assert_eq!(cached, 4);
    assert_eq!(next.tokens, [3, 4, 5, 6, 1]);
    Ok(())
}

#[tokio::test]
async fn managed_backend_recovers_before_prefill_and_balances_after_short_prompt() -> Result<()> {
    let dir = tempfile::tempdir()?;
    write_tokenizer(dir.path())?;
    let runtime = Runtime::load_with::<Counter<true>>(dir.path(), options(DecodeMode::Plain))?;
    assert_eq!(run(&runtime, &[1]).await?.0.tokens, [2, 3, 4, 5, 6]);
    Ok(())
}

#[tokio::test]
async fn speculative_rounds_match_plain_decode() -> Result<()> {
    let dir = tempfile::tempdir()?;
    write_tokenizer(dir.path())?;
    let plain = Runtime::load_with::<Counter<false>>(dir.path(), options(DecodeMode::Plain))?;
    let mtp = Runtime::load_with::<Counter<false>>(dir.path(), options(DecodeMode::Mtp))?;
    let (expected, _) = run(&plain, &[1, 2, 3]).await?;
    let (actual, _) = run(&mtp, &[1, 2, 3]).await?;
    assert_eq!(actual.tokens, expected.tokens);
    assert_eq!((actual.mtp_rounds, actual.accepted), (2, 2));
    Ok(())
}

#[tokio::test]
async fn missing_verification_rows_return_an_error_without_killing_the_worker() -> Result<()> {
    let dir = tempfile::tempdir()?;
    write_tokenizer(dir.path())?;
    let runtime = Runtime::load_with::<Counter<false, true>>(dir.path(), options(DecodeMode::Mtp))?;
    for _ in 0..2 {
        let error = run(&runtime, &[1]).await.unwrap_err();
        assert!(error.to_string().contains("验证缺少贪心结果"));
    }
    Ok(())
}

#[tokio::test]
async fn batch_preserves_sessions_and_wakes_every_waiter_on_short_results() -> Result<()> {
    tokio::task::LocalSet::new()
        .run_until(async {
            let model = Rc::new(RefCell::new(Counter::<false>::load(
                Path::new("."),
                options(DecodeMode::Plain),
            )?));
            let batcher = Batcher::new();
            for malformed in [false, true] {
                model.borrow_mut().omit_batch_row = malformed;
                let mut a = Some(State(vec![1]));
                let mut b = Some(State(vec![2]));
                let head = Output::Greedy([u32::MAX; 2]);
                let (x, y) = tokio::time::timeout(Duration::from_secs(2), async {
                    tokio::join!(
                        batcher.step(&model, &mut a, 3, head, false),
                        batcher.step(&model, &mut b, 5, head, false)
                    )
                })
                .await?;
                assert_eq!(a.unwrap().0, [1, 3]);
                assert_eq!(b.unwrap().0, [2, 5]);
                if malformed {
                    assert!(x.is_err() && y.is_err());
                } else {
                    assert_eq!(x?.forward.greedy, [4]);
                    assert_eq!(y?.forward.greedy, [6]);
                }
            }
            Ok(())
        })
        .await
}

#[tokio::test]
async fn batch_falls_back_when_pair_verification_exceeds_capacity() -> Result<()> {
    tokio::task::LocalSet::new()
        .run_until(async {
            for (chunk_size, accepted) in [(4, true), (3, false)] {
                let mut config = options(DecodeMode::Mtp);
                config.chunk_size = chunk_size;
                let model = Rc::new(RefCell::new(Counter::<false>::load(
                    Path::new("."),
                    config,
                )?));
                let batcher = Batcher::new();
                let mut a = Some(State(vec![1]));
                let mut b = Some(State(vec![2]));
                let head = Output::Greedy([u32::MAX; 2]);
                let (x, y) = tokio::try_join!(
                    batcher.step(&model, &mut a, 3, head, true),
                    batcher.step(&model, &mut b, 5, head, true)
                )?;
                assert_eq!(x.accepted_draft, accepted.then_some(4));
                assert_eq!(y.accepted_draft, accepted.then_some(6));
                assert_eq!(
                    a.unwrap().0,
                    if accepted { vec![1, 3, 4] } else { vec![1, 3] }
                );
                assert_eq!(
                    b.unwrap().0,
                    if accepted { vec![2, 5, 6] } else { vec![2, 5] }
                );
            }
            Ok(())
        })
        .await
}
