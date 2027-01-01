use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;

use crate::executor::{Backend, SessionState};
use anyhow::{Context, Result, ensure};
use flux_core::{Event, Usage};
use flux_models::execution::{DecodeMode, DraftPlan, Forward, Options, Output as Head};
use flux_models::text::Tokenizer;

use crate::batch::Batcher;
use crate::cache::{Active, Scores};
use crate::output::Output;
use crate::sampling::{BranchDecision, Decision, Sampler};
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
    } else if let (Some(open), Some(close)) = (tokenizer.tool_open_id(), tokenizer.tool_close_id())
    {
        [open, close]
    } else {
        [u32::MAX; 2]
    };
    if params.temperature == 0. {
        return Head::Greedy(mask);
    }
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

    fn next_row(&mut self, result: &mut Forward, row: usize) -> Result<()> {
        if let Some(&id) = result.greedy.get(row) {
            return self.accept(id);
        }
        if let Some(scores) = result.ranked.get(row) {
            self.sampler.ranked(scores)?;
            let id = self.sampler.draw(1.);
            return self.accept(id);
        }
        self.next(result.logits.get_mut(row).context("解码缺少 logits")?)
    }

    fn single_step<B: Backend>(
        &mut self,
        model: &mut B,
        session: &mut B::Session,
        anchor: u32,
        metrics: &mut Metrics,
    ) -> Result<()> {
        let mut result = model.forward(session, &[anchor], self.job.head)?;
        metrics.gpu_seconds += result.gpu_seconds;
        self.next_row(&mut result, 0)
    }

    fn speculate<B: Backend>(
        &mut self,
        model: &mut B,
        session: &mut B::Session,
        anchor: u32,
        plan: DraftPlan,
        metrics: &mut Metrics,
    ) -> Result<(usize, bool)> {
        let start = Instant::now();
        let request = &self.job.request;
        self.sampler.uniforms(&mut self.uniforms);
        let proposal = model.propose(session, anchor, &request.sampling, &self.uniforms, plan)?;
        metrics.gpu_seconds += proposal.gpu_seconds;
        self.job.check()?;
        let available = request.max_tokens - self.output.usage.completion_tokens;

        if !proposal.parents.is_empty() {
            return self.speculate_tree(
                model, session, anchor, proposal, available, plan, start, metrics,
            );
        }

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
            return Ok((1, false));
        }
        let mut result = model.verify(session, &self.block, self.job.head)?;
        metrics.gpu_seconds += result.gpu_seconds;
        // 每行 logits 预测下一位置。修正 token 或全接受后的下一 token 留作下轮锚点。
        let mut committed = 1;
        let decision = (|| -> Result<Option<u32>> {
            for (index, &token) in proposal.tokens[..count].iter().enumerate() {
                self.job.check()?;
                let action = match self.job.head {
                    Head::Greedy(_) => {
                        let winner = *result.greedy.get(index).context("验证缺少贪心结果")?;
                        if winner == token {
                            Decision::Accept
                        } else {
                            Decision::Replace(winner)
                        }
                    }
                    Head::TopK { .. } => {
                        self.sampler
                            .ranked(result.ranked.get(index).context("验证缺少 Top-K 结果")?)?;
                        self.sampler.decide(
                            token,
                            proposal.distributions.get(index).context("缺少草稿分布")?,
                        )?
                    }
                    _ => {
                        let logits = result.logits.get_mut(index).context("验证缺少 logits")?;
                        let allowed = self.output.constrain(logits);
                        self.sampler.verify(
                            logits,
                            allowed,
                            token,
                            proposal.distributions.get(index).context("缺少草稿分布")?,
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
        Ok((committed, false))
    }

    #[allow(clippy::too_many_arguments)]
    fn speculate_tree<B: Backend>(
        &mut self,
        model: &mut B,
        session: &mut B::Session,
        anchor: u32,
        proposal: flux_models::execution::Proposal,
        available: usize,
        plan: DraftPlan,
        draft_start: Instant,
        metrics: &mut Metrics,
    ) -> Result<(usize, bool)> {
        ensure!(
            proposal.parents.len() == proposal.tokens.len()
                && proposal.distributions.len() == proposal.tokens.len(),
            "草稿树节点与父指针或分布数量不一致"
        );
        self.block.clear();
        self.block.push(anchor);
        let mut block_parents = Vec::with_capacity(plan.depth + 1);
        block_parents.push(0u8);
        let mut depths = Vec::with_capacity(plan.depth + 1);
        depths.push(0usize);
        let mut old_to_new = vec![None; proposal.tokens.len() + 1];
        old_to_new[0] = Some(0);
        let mut orig_idx = Vec::with_capacity(plan.depth);

        for i in 0..proposal.tokens.len() {
            if self.block.len() > plan.depth {
                break;
            }
            let old_parent = usize::from(proposal.parents[i]);
            ensure!(old_parent <= i, "草稿树父下标 {old_parent} 非拓扑有序");
            if let Some(new_parent) = old_to_new[old_parent] {
                let d = depths[new_parent] + 1;
                if d <= available {
                    let new_idx = self.block.len();
                    self.block.push(proposal.tokens[i]);
                    block_parents.push(new_parent as u8);
                    depths.push(d);
                    orig_idx.push(i);
                    old_to_new[i + 1] = Some(new_idx);
                }
            }
        }

        let count = self.block.len() - 1;
        metrics.drafted += count;
        metrics.rounds += 1;
        metrics.draft_seconds += draft_start.elapsed().as_secs_f64();

        let start = Instant::now();
        if count == 0 {
            self.single_step(model, session, anchor, metrics)?;
            metrics.verify_seconds += start.elapsed().as_secs_f64();
            return Ok((1, true));
        }

        let mut result = model.verify_tree(session, &self.block, &block_parents, self.job.head)?;
        metrics.gpu_seconds += result.gpu_seconds;

        let mut cur = 0usize;
        let mut accepted_path = Vec::with_capacity(self.block.len());
        accepted_path.push(0);
        let mut children = Vec::with_capacity(count);

        let decision = (|| -> Result<Option<u32>> {
            loop {
                children.clear();
                for node in (cur + 1)..self.block.len() {
                    if usize::from(block_parents[node]) == cur {
                        let prop_idx = orig_idx[node - 1];
                        children.push((
                            node,
                            self.block[node],
                            proposal.distributions[prop_idx].as_slice(),
                        ));
                    }
                }
                if children.is_empty() {
                    return Ok(None);
                }
                self.job.check()?;
                let action = match self.job.head {
                    Head::Greedy(_) => {
                        let winner = *result.greedy.get(cur).context("验证缺少贪心结果")?;
                        if let Some(&(node, tok, _)) =
                            children.iter().find(|&&(_, tok, _)| tok == winner)
                        {
                            BranchDecision::Accept(node, tok)
                        } else {
                            BranchDecision::Replace(winner)
                        }
                    }
                    Head::TopK { .. } => {
                        self.sampler
                            .ranked(result.ranked.get(cur).context("验证缺少 Top-K 结果")?)?;
                        self.sampler.decide_branch(&children)?
                    }
                    _ => {
                        let logits = result.logits.get_mut(cur).context("验证缺少 logits")?;
                        let allowed = self.output.constrain(logits);
                        self.sampler.verify_branch(logits, allowed, &children)?
                    }
                };
                match action {
                    BranchDecision::Accept(next_node, token) => {
                        self.accept(token)?;
                        cur = next_node;
                        accepted_path.push(cur);
                        if self.output.finish.is_some() {
                            return Ok(None);
                        }
                    }
                    BranchDecision::Replace(replacement) => return Ok(Some(replacement)),
                }
            }
        })();
        metrics.verify_seconds += start.elapsed().as_secs_f64();

        let start = Instant::now();
        metrics.gpu_seconds += model.commit_tree(session, &accepted_path)?;
        let committed = accepted_path.len();
        metrics.accepted += committed - 1;
        match decision? {
            Some(token) => self.accept(token)?,
            None if self.output.finish.is_none() => {
                self.next_row(&mut result, cur)?;
            }
            None => {}
        }
        metrics.commit_seconds += start.elapsed().as_secs_f64();
        Ok((committed, true))
    }
}

pub(crate) async fn generate<B: Backend>(
    job: &Job,
    tokenizer: &Tokenizer,
    model: &Rc<RefCell<B>>,
    batcher: &Batcher<B>,
    options: &Options,
    mut active: Active<'_, B>,
    metrics: &mut Metrics,
) -> Result<Event> {
    let usage = Usage {
        prompt_tokens: active.session().len(),
        cached_tokens: active.cached,
        ..Usage::default()
    };
    job.send(Event::Usage(usage.clone())).await?;
    let _decoder = batcher.enter();
    let (width, max_batch) = {
        let m = model.borrow();
        (m.draft_width(), m.max_batch())
    };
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
    let mut native = (options.decode == DecodeMode::Mtp).then(|| {
        let fixed = if job.request.sampling.temperature == 0. {
            model.borrow().fixed_greedy_mtp_depth()
        } else {
            None
        };
        Native::new(width - 1, fixed)
    });
    match &mut active.logits {
        Scores::Dense(logits) => generation.next(logits)?,
        Scores::Ranked(_, scores) => {
            generation.sampler.ranked(scores)?;
            let token = generation.sampler.draw(1.);
            generation.accept(token)?;
        }
        Scores::Greedy(token) => generation.accept(*token)?,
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
                metrics.allocated_bytes = model.allocated_bytes();
                metrics.resident_expert_layers = model.resident_expert_layers();
                metrics.ple = model.ple_stats();
            }
            return Ok(Event::Finished { reason, usage });
        }
        if !batcher.should_batch(max_batch) {
            tokio::task::yield_now().await;
        }
        job.check()?;
        if B::MANAGES_RESIDENCY {
            if model.borrow().under_pressure()? {
                active.relieve_pressure(model, job).await?;
            } else {
                active.balance_decode(model)?;
            }
        }
        if job.request.clamp_max_tokens {
            let page_tokens = model.borrow().page_tokens();
            let offset = active.session().len() % page_tokens;
            if offset == 0 || offset + width > page_tokens {
                active.ensure_page_headroom(model, job).await?;
            }
        }
        if batcher.should_batch(max_batch) {
            let remaining = job.request.max_tokens - generation.output.usage.completion_tokens;
            let allow_spec = remaining >= 2 && job.request.sampling.stop.is_empty();
            let mut outcome = batcher
                .step(model, &mut active.session, anchor, job.head, allow_spec)
                .await?;
            active.record_write();
            metrics.gpu_seconds += outcome.forward.gpu_seconds;
            if let Some(draft_tok) = outcome.accepted_draft {
                metrics.drafted += 1;
                metrics.accepted += 1;
                metrics.mtp_rounds += 1;
                generation.accept(draft_tok)?;
                if generation.output.finish.is_none() {
                    generation.next_row(&mut outcome.forward, 0)?;
                }
            } else {
                generation.next_row(&mut outcome.forward, 0)?;
                metrics.plain_steps += 1;
            }
            continue;
        }
        let session = active.session_mut();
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
        let (committed, is_tree) = if depth > 0 {
            generation.speculate(&mut *model, session, anchor, plan, metrics)?
        } else {
            generation.single_step(&mut *model, session, anchor, metrics)?;
            metrics.plain_steps += 1;
            (1, false)
        };
        active.record_write();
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
                is_tree,
            );
        }
    }
}
