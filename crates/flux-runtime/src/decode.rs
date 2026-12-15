use std::cell::RefCell;
use std::time::Instant;

use crate::backend::{DecodeMode, DraftPlan, Model, Options, Output as Head, Session};
use anyhow::{Context, Result};
use flux_core::{Event, Usage};
use flux_models::text::Tokenizer;

use crate::cache::{Active, Scores};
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
}

pub(crate) fn output_head(request: &flux_core::GenerateRequest, tokenizer: &Tokenizer) -> Head {
    let params = &request.sampling;
    if params.frequency_penalty != 0. || params.presence_penalty != 0. || !request.tools.is_empty()
    {
        return Head::Last;
    }
    let mask = if request.raw_completion {
        [u32::MAX; 2]
    } else {
        [
            tokenizer.tool_open_id().unwrap_or(u32::MAX),
            tokenizer.tool_close_id().unwrap_or(u32::MAX),
        ]
    };
    if params.temperature == 0. {
        return Head::Greedy(mask);
    }
    #[cfg(target_os = "linux")]
    if (1..=64).contains(&params.top_k) {
        return Head::TopK {
            k: params.top_k,
            mask,
        };
    }
    Head::Last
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

    fn next_row(&mut self, result: &mut crate::backend::Forward, row: usize) -> Result<()> {
        if let Some(&id) = result.greedy.get(row) {
            return self.accept(id);
        }
        #[cfg(target_os = "linux")]
        if let Some(scores) = result.ranked.get(row) {
            self.sampler.ranked(scores)?;
            let id = self.sampler.draw(1.);
            return self.accept(id);
        }
        self.next(result.logits.get_mut(row).context("解码缺少 logits")?)
    }

    fn single_step(
        &mut self,
        model: &mut Model,
        session: &mut Session,
        anchor: u32,
        metrics: &mut Metrics,
    ) -> Result<()> {
        let mut result = model.forward(session, &[anchor], self.job.head)?;
        metrics.gpu_seconds += result.gpu_seconds;
        self.next_row(&mut result, 0)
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
            #[cfg(target_os = "macos")]
            request.sampling.temperature,
            #[cfg(target_os = "linux")]
            &request.sampling,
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
        #[cfg(target_os = "macos")]
        let mut result = model.verify(
            session,
            &self.block,
            match self.job.head {
                Head::Greedy(mask) => Some(mask),
                _ => None,
            },
        )?;
        #[cfg(target_os = "linux")]
        let mut result = model.verify(session, &self.block, self.job.head)?;
        metrics.gpu_seconds += result.gpu_seconds;
        // 每行 logits 预测下一位置。修正 token 或全接受后的下一 token 留作下轮锚点。
        let mut committed = 1;
        let decision = (|| -> Result<Option<u32>> {
            for (index, &token) in proposal.tokens[..count].iter().enumerate() {
                self.job.check()?;
                let action = match self.job.head {
                    Head::Greedy(_) => {
                        let winner = result.greedy[index];
                        if winner == token {
                            Decision::Accept
                        } else {
                            Decision::Replace(winner)
                        }
                    }
                    #[cfg(target_os = "linux")]
                    Head::TopK { .. } => {
                        self.sampler.ranked(&result.ranked[index])?;
                        self.sampler.decide(token, &proposal.distributions[index])?
                    }
                    _ => {
                        let logits = &mut result.logits[index];
                        let allowed = self.output.constrain(logits);
                        self.sampler.verify(
                            logits,
                            allowed,
                            token,
                            &proposal.distributions[index],
                        )?
                    }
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
                self.next_row(&mut result, count)?;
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
    let mut generation = Generation {
        job,
        sampler: Sampler::new(&job.request.sampling),
        output: Output::new(tokenizer, &job.request, usage)?,
        events: Vec::with_capacity(2 * width),
        tokens: Vec::with_capacity(width),
        block: Vec::with_capacity(width),
        uniforms: vec![0.0; width - 1],
    };
    let mut adaptive = (options.decode == DecodeMode::Auto).then(|| Adaptive::new(width - 1));
    let mut native = (options.decode == DecodeMode::Mtp).then(|| Native::new(width - 1));
    match &mut active.logits {
        Scores::Dense(logits) => generation.next(logits)?,
        #[cfg(target_os = "linux")]
        Scores::Ranked(_, scores) => {
            generation.sampler.ranked(scores)?;
            let token = generation.sampler.draw(1.);
            generation.accept(token)?;
        }
    }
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
        #[cfg(target_os = "macos")]
        if crate::backend::Memory::pressure_level()? != 1 {
            active.relieve_pressure(model, job).await?;
        }
        if job.request.clamp_max_tokens {
            let page_tokens = model.borrow().page_tokens();
            let offset = active.session.len() % page_tokens;
            if offset == 0 || offset + width > page_tokens {
                active.ensure_page_headroom(model, job).await?;
            }
        }
        let session = &mut active.session;
        let slots = options.context_length - session.len();
        let remaining = job.request.max_tokens - generation.output.usage.completion_tokens;
        let plan = if width <= 1 || slots < width || remaining <= 1 {
            DraftPlan::from(0)
        } else if let Some(plan) = &adaptive {
            plan.choose(remaining).into()
        } else {
            let limit = (width - 1).min(remaining - 1);
            native
                .as_ref()
                .map_or(limit.into(), |plan| plan.choose(limit))
        };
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
