use std::cell::RefCell;
use std::time::Instant;

use anyhow::{Context, Result};
use flux_core::{Event, Usage};
use flux_metal::{DecodeMode, DraftPlan, Model, Options, Output as Head, Session};
use flux_models::text::Tokenizer;

use crate::cache::Active;
use crate::output::Output;
use crate::sampling::{Decision, Sampler};
use crate::{Job, Metrics};

use crate::depth::{Adaptive, Native};

struct Generation<'a> {
    job: &'a Job,
    sampler: Sampler<'a>,
    output: Output<'a>,
    events: Vec<Event>,
    tokens: Vec<u32>,
    block: Vec<u32>,
    uniforms: Vec<f32>,
    head: Head,
}

impl Generation<'_> {
    fn accept(&mut self, token: u32) -> Result<()> {
        self.sampler.record(token);
        self.tokens.push(token);
        self.output.push(token, &mut self.events)
    }

    fn next(&mut self, logits: &mut [f32]) -> Result<()> {
        let allowed = self.output.constrain(logits);
        let token = self.sampler.sample(logits, allowed)?;
        self.accept(token)
    }

    fn single_step(
        &mut self,
        model: &mut Model,
        session: &mut Session,
        anchor: u32,
        metrics: &mut Metrics,
    ) -> Result<()> {
        let output = match self.head {
            Head::All => Head::Last,
            other => other,
        };
        let result = model.forward(session, &[anchor], output)?;
        metrics.gpu_seconds += result.gpu_seconds;
        if let Some(&id) = result.greedy.first() {
            self.accept(id)
        } else if let Some(pairs) = result.top_k.first() {
            let token = self.sampler.sample_top_k(pairs)?;
            self.accept(token)
        } else {
            let mut logits = result
                .logits
                .into_iter()
                .next()
                .context("单步解码缺少 logits")?;
            self.next(&mut logits)
        }
    }

    fn speculate(
        &mut self,
        model: &mut Model,
        session: &mut Session,
        anchor: u32,
        plan: DraftPlan,
        metrics: &mut Metrics,
    ) -> Result<usize> {
        let start = Instant::now();
        let request = &self.job.request;
        self.sampler.uniforms(&mut self.uniforms);
        let proposal = model.propose(
            session,
            anchor,
            request.sampling.temperature,
            &self.uniforms,
            plan,
        )?;
        metrics.gpu_seconds += proposal.gpu_seconds;
        self.job.check()?;
        let available = request.max_tokens - self.output.usage.completion_tokens;
        let count = available.min(proposal.tokens.len()).min(plan.depth);
        self.block.clear();
        self.block.push(anchor);
        self.block.extend_from_slice(&proposal.tokens[..count]);
        metrics.drafted += count;
        metrics.rounds += 1;
        metrics.draft_seconds += start.elapsed().as_secs_f64();

        let start = Instant::now();
        if count == 0 {
            // 预测头已缓存锚点。主模型只需执行本步，不用写入或回放推测状态。
            self.single_step(model, session, anchor, metrics)?;
            metrics.verify_seconds += start.elapsed().as_secs_f64();
            return Ok(1);
        }
        let mut result = model.verify(session, &self.block, self.head)?;
        metrics.gpu_seconds += result.gpu_seconds;
        // 每行 logits 预测下一位置。修正 token 或全接受后的下一 token 留作下轮锚点。
        let mut committed = 1;
        let decision = (|| -> Result<Option<u32>> {
            for (index, &token) in proposal.tokens[..count].iter().enumerate() {
                self.job.check()?;
                let action = if let Some(&winner) = result.greedy.get(index) {
                    if winner == token {
                        Decision::Accept
                    } else {
                        Decision::Replace(winner)
                    }
                } else if let Some(pairs) = result.top_k.get(index) {
                    self.sampler
                        .verify_top_k(pairs, token, &proposal.distributions[index])?
                } else {
                    let logits = &mut result.logits[index];
                    let allowed = self.output.constrain(logits);
                    self.sampler
                        .verify(logits, allowed, token, &proposal.distributions[index])?
                };
                match action {
                    Decision::Accept => {
                        self.accept(token)?;
                        committed += 1;
                        if self.output.finish.is_some() {
                            return Ok(None);
                        }
                    }
                    Decision::Replace(replacement) => return Ok(Some(replacement)),
                }
            }
            Ok(None)
        })();
        metrics.verify_seconds += start.elapsed().as_secs_f64();

        let start = Instant::now();
        metrics.gpu_seconds += model.commit(session, committed)?;
        metrics.accepted += committed - 1;
        match decision? {
            Some(token) => self.accept(token)?,
            None if self.output.finish.is_none() => {
                if let Some(&token) = result.greedy.get(count) {
                    self.accept(token)?;
                } else if let Some(pairs) = result.top_k.get(count) {
                    let token = self.sampler.sample_top_k(pairs)?;
                    self.accept(token)?;
                } else {
                    self.next(&mut result.logits[count])?;
                }
            }
            None => {}
        }
        metrics.commit_seconds += start.elapsed().as_secs_f64();
        Ok(committed)
    }
}

pub(crate) async fn generate(
    job: &Job,
    tokenizer: &Tokenizer,
    model: &RefCell<Model>,
    options: &Options,
    mut active: Active<'_>,
    metrics: &mut Metrics,
) -> Result<Event> {
    let usage = Usage {
        prompt_tokens: active.session.len(),
        cached_tokens: active.cached,
        ..Usage::default()
    };
    job.send(Event::Usage(usage.clone())).await?;
    let width = model.borrow().draft_width();
    let params = &job.request.sampling;
    let mask = if job.request.raw_completion {
        [u32::MAX; 2]
    } else if let (Some(open), Some(close)) = (tokenizer.tool_open_id(), tokenizer.tool_close_id())
    {
        [open, close]
    } else {
        [u32::MAX; 2]
    };
    let fast_select = params.frequency_penalty == 0.
        && params.presence_penalty == 0.
        && job.request.tools.is_empty();
    let head = if !fast_select {
        Head::All
    } else if params.temperature == 0.0 {
        Head::Greedy(mask)
    } else if (1..=64).contains(&params.top_k) {
        Head::TopK {
            k: params.top_k,
            mask,
        }
    } else {
        Head::All
    };
    let mut generation = Generation {
        job,
        sampler: Sampler::new(&job.request.sampling),
        output: Output::new(tokenizer, &job.request, usage)?,
        events: Vec::with_capacity(2 * width),
        tokens: Vec::with_capacity(width),
        block: Vec::with_capacity(width),
        uniforms: vec![0.0; width - 1],
        head,
    };
    let mut adaptive = (options.decode == DecodeMode::Auto).then(|| Adaptive::new(width - 1));
    let mut native = (options.decode == DecodeMode::Mtp).then(|| Native::new(width - 1));
    let draft_mask = if job.request.tools.is_empty() {
        mask
    } else {
        [u32::MAX; 2]
    };
    generation.next(&mut active.logits)?;
    metrics.first_token_seconds = job.start.elapsed().as_secs_f64();
    loop {
        let anchor = *generation.tokens.last().unwrap();
        if job.metrics.is_some() {
            let elapsed = job.start.elapsed().as_secs_f64();
            for &id in &generation.tokens {
                metrics.tokens.push(id);
                metrics.token_seconds.push(elapsed);
            }
        }
        generation.tokens.clear();
        for event in generation.events.drain(..) {
            job.send(event).await?;
        }
        if let Some(reason) = generation.output.finish {
            metrics.elapsed_seconds = job.start.elapsed().as_secs_f64();
            metrics.decode_seconds = metrics.elapsed_seconds - metrics.first_token_seconds;
            let usage = generation.output.usage;
            metrics.output_tokens = usage.completion_tokens
                - usize::from(!job.request.raw_completion && tokenizer.is_stop(anchor));
            if job.metrics.is_some() {
                let model = model.borrow();
                metrics.allocated_bytes = model.info().allocated_bytes;
                metrics.resident_expert_layers = model.resident_expert_layers();
                metrics.ple = model.ple_stats();
            }
            return Ok(Event::Finished { reason, usage });
        }
        tokio::task::yield_now().await;
        job.check()?;
        if flux_metal::Memory::pressure_level()? != 1 {
            active.relieve_pressure(model, job).await?;
        }
        let page_tokens = model.borrow().page_tokens();
        let next_pos = active.session.len();
        if next_pos.is_multiple_of(page_tokens) && job.request.clamp_max_tokens {
            active.ensure_page_headroom(model, job).await?;
        }
        let session = &mut active.session;
        let slots = options.context_length - session.len();
        let remaining = job.request.max_tokens - generation.output.usage.completion_tokens;
        let mut plan = if width <= 1 || slots < width || remaining <= 1 {
            DraftPlan::from(0)
        } else if let Some(plan) = &adaptive {
            plan.choose(remaining).into()
        } else {
            let limit = (width - 1).min(remaining - 1);
            native
                .as_ref()
                .map_or(limit.into(), |plan| plan.choose(limit))
        };
        plan.top_k = params.top_k;
        plan.top_p = params.top_p;
        plan.mask = draft_mask;
        let depth = plan.depth;
        let mut model = model.borrow_mut();
        let before = metrics.drafted;
        let start = Instant::now();
        let committed = if depth > 0 {
            generation.speculate(&mut model, session, anchor, plan, metrics)?
        } else {
            generation.single_step(&mut model, session, anchor, metrics)?;
            metrics.plain_steps += 1;
            1
        };
        if let Some(plan) = &mut adaptive {
            plan.observe(
                metrics.drafted - before,
                start.elapsed().as_secs_f64(),
                committed,
            );
        } else if let Some(plan) = &mut native
            && depth > 0
        {
            metrics.mtp_rounds += 1;
            plan.record(
                metrics.drafted - before,
                committed,
                start.elapsed().as_secs_f64(),
            );
        }
    }
}
