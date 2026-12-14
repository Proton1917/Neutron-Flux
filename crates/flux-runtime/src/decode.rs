use std::cell::RefCell;
use std::time::Instant;

use anyhow::{Context, Result};
use flux_core::{Event, Usage};
use flux_metal::{DecodeMode, Model, Options, Output as Head, Session};
use flux_models::tokenizer::Tokenizer;

use crate::cache::Active;
use crate::output::Output;
use crate::sampling::{Decision, Sampler};
use crate::{Job, Metrics};

#[derive(Default)]
struct Adaptive {
    plain: f64,
    speculative: f64,
    since_plain: usize,
    since_speculative: usize,
}

impl Adaptive {
    fn use_draft(&self, metrics: &Metrics) -> bool {
        if metrics.plain_steps < 2 || self.since_plain == 16 {
            return false;
        }
        metrics.rounds < 3 || self.since_speculative == 16 || self.speculative < self.plain
    }

    fn observe(&mut self, draft: bool, elapsed: f64, committed: usize) {
        let seconds = elapsed / committed as f64;
        let average = if draft {
            self.since_plain += 1;
            self.since_speculative = 0;
            &mut self.speculative
        } else {
            self.since_plain = 0;
            self.since_speculative += 1;
            &mut self.plain
        };
        // 以实际提交数分摊验证和恢复成本，定期重测另一条路径。
        *average = if *average == 0.0 {
            seconds
        } else {
            0.75 * *average + 0.25 * seconds
        };
    }
}

struct Generation<'a> {
    job: &'a Job,
    sampler: Sampler<'a>,
    output: Output<'a>,
    events: Vec<Event>,
    tokens: Vec<u32>,
    block: Vec<u32>,
    uniforms: Vec<f32>,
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

    fn speculate(
        &mut self,
        model: &mut Model,
        session: &mut Session,
        anchor: u32,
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
        )?;
        metrics.gpu_seconds += proposal.gpu_seconds;
        self.job.check()?;
        let available = request.max_tokens - self.output.usage.completion_tokens;
        let count = available.min(proposal.tokens.len());
        self.block.clear();
        self.block.push(anchor);
        self.block.extend_from_slice(&proposal.tokens[..count]);
        metrics.drafted += count;
        metrics.rounds += 1;
        metrics.draft_seconds += start.elapsed().as_secs_f64();

        let start = Instant::now();
        let mut result = model.verify(session, &self.block)?;
        metrics.gpu_seconds += result.gpu_seconds;
        // 每行 logits 预测下一位置。修正 token 或全接受后的下一 token 留作下轮锚点。
        let mut committed = 1;
        let decision = (|| -> Result<Option<u32>> {
            for (index, &token) in proposal.tokens[..count].iter().enumerate() {
                self.job.check()?;
                let logits = &mut result.logits[index];
                let allowed = self.output.constrain(logits);
                match self
                    .sampler
                    .verify(logits, allowed, token, &proposal.distributions[index])?
                {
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
            None if self.output.finish.is_none() => self.next(&mut result.logits[count])?,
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
    let mut adaptive = Adaptive::default();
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
            metrics.output_tokens =
                usage.completion_tokens - usize::from(tokenizer.is_stop(anchor));
            if job.metrics.is_some() {
                let model = model.borrow();
                metrics.allocated_bytes = model.info().allocated_bytes;
                metrics.ple = model.ple_stats();
            }
            return Ok(Event::Finished { reason, usage });
        }
        tokio::task::yield_now().await;
        job.check()?;
        anyhow::ensure!(
            flux_metal::Memory::pressure_level()? == 1,
            "系统内存压力升高，当前生成已停止"
        );
        let session = &mut active.session;
        let slots = options.context_length - session.len();
        let speculate = width > 1
            && slots >= width
            && (options.decode != DecodeMode::Auto || adaptive.use_draft(metrics));
        let mut model = model.borrow_mut();
        let start = Instant::now();
        let committed = if speculate {
            generation.speculate(&mut model, session, anchor, metrics)?
        } else {
            let result = model.forward(session, &[anchor], Head::Last)?;
            metrics.gpu_seconds += result.gpu_seconds;
            let mut logits = result
                .logits
                .into_iter()
                .next()
                .context("单步解码缺少 logits")?;
            generation.next(&mut logits)?;
            metrics.plain_steps += 1;
            1
        };
        if options.decode == DecodeMode::Auto {
            adaptive.observe(speculate, start.elapsed().as_secs_f64(), committed);
        }
    }
}
