use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};
use std::time::{Duration, Instant};

use crate::executor::{Backend, MemoryBudget, SessionState};
use crate::radix::RadixTree;
use anyhow::{Context, Result};
use flux_models::execution::{Options, Output};
use flux_models::vision::{EncodedPrompt, Image};
use tokio::sync::{Mutex, Notify};

use crate::batch::Batcher;
use crate::{Job, Metrics};

#[derive(Clone)]
pub(crate) enum Scores {
    Dense(Vec<f32>),
    Ranked(Output, Vec<flux_models::execution::RankedToken>),
    Greedy(u32),
}

struct Snapshot<S> {
    images: Rc<[Image]>,
    session: S,
    logits: Scores,
}

impl<S> Snapshot<S> {
    fn matches(&self, matched_len: usize, prompt: &Prompt, expected: Output) -> bool {
        // 继续追加时复用 KV。复用完整提示的末行时，候选数与屏蔽项也要匹配。
        if matched_len == prompt.tokens.len() {
            match &self.logits {
                Scores::Ranked(head, _) if *head != expected => return false,
                Scores::Greedy(_) => return false,
                _ => {}
            }
        }
        // 占位符只能表明图像 token 的数量。比较快照内每张图片的位置和像素，允许在其后追加图片。
        prompt.images.starts_with(&self.images)
            && prompt
                .images
                .get(self.images.len())
                .is_none_or(|next| next.start >= matched_len)
    }
}

struct Prompt {
    tokens: Vec<u32>,
    images: Rc<[Image]>,
    split: Cell<usize>,
    fallback: usize,
}

impl Prompt {
    fn share(&self, length: usize) {
        // 分支快照只保存已经写入 KV 的图片，后续会话可直接在它们之后续写。
        if length < self.tokens.len()
            && length > self.split.get()
            && self.images.last().is_none_or(|image| length >= image.end())
        {
            self.split.set(length);
        }
    }
}

pub(crate) struct PrefixCache<B: Backend> {
    snapshots: Mutex<RadixTree<Snapshot<B::Session>>>,
    pending: RefCell<Vec<Weak<Prompt>>>,
    chunk: usize,
    page_tokens: usize,
    page_bytes: usize,
    write_lookback: usize,
    context_pages: usize,
    limit: usize,
    reserved: Cell<usize>,
    last_balance: Cell<Instant>,
    released: Notify,
}

pub(crate) struct Active<'a, B: Backend> {
    pub(crate) session: Option<B::Session>,
    pub(crate) logits: Scores,
    pub(crate) cached: usize,
    // Outstanding pages form [first_page, planned_pages). Shared writable
    // tails stay reserved until the backend actually materializes a private copy.
    first_page: usize,
    planned_pages: usize,
    owner: &'a PrefixCache<B>,
}

impl<B: Backend> Active<'_, B> {
    pub(crate) fn session(&self) -> &B::Session {
        self.session.as_ref().expect("会话由当前解码任务持有")
    }

    pub(crate) fn session_mut(&mut self) -> &mut B::Session {
        self.session.as_mut().expect("会话由当前解码任务持有")
    }

    fn reservation(&self) -> usize {
        self.planned_pages.saturating_sub(self.first_page) * self.owner.page_bytes
    }

    fn set_first_page(&mut self, first: usize) {
        if first == self.first_page {
            return;
        }
        let previous = self.reservation();
        self.first_page = first;
        let next = self.reservation();
        self.owner.reserved.update(|bytes| bytes - previous + next);
        if next < previous {
            self.owner.released.notify_waiters();
        }
    }

    pub(crate) fn record_write(&mut self) {
        self.set_first_page(self.session().len().div_ceil(self.owner.page_tokens));
    }

    pub(crate) async fn relieve_pressure(&self, model: &RefCell<B>, job: &Job) -> Result<()> {
        self.owner.relieve_pressure(model, job).await
    }

    pub(crate) fn balance_decode(&self, model: &RefCell<B>) -> Result<()> {
        // 多条解码任务共用一次调整。预填充持锁期间，尚未分配的提示页也需要预算。
        let cache = self.owner;
        if cache.last_balance.get().elapsed() < Duration::from_millis(100)
            || cache.snapshots.try_lock().is_err()
        {
            return Ok(());
        }
        let available = cache.available(model)?;
        model
            .borrow_mut()
            .balance_memory(available, cache.reserved.get(), true)?;
        cache.last_balance.set(Instant::now());
        Ok(())
    }

    pub(crate) async fn ensure_page_headroom(&self, model: &RefCell<B>, job: &Job) -> Result<()> {
        let written = self.session().len().div_ceil(self.owner.page_tokens);
        let needed = (written - self.first_page + 1) * self.owner.page_bytes;
        let available = self.owner.available_or_recover(model, job).await?;
        if available < needed {
            if let Ok(mut cache) = self.owner.snapshots.try_lock() {
                cache.clear();
            }
            let free = self.owner.reclaim(model, job, needed).await?;
            anyhow::ensure!(
                free >= needed,
                "解码扩展 KV 缓存需要 {} MiB，当前可用 {} MiB",
                needed >> 20,
                free >> 20
            );
        }
        Ok(())
    }
}

impl<B: Backend> Drop for Active<'_, B> {
    fn drop(&mut self) {
        self.owner
            .reserved
            .update(|bytes| bytes - self.reservation());
        self.owner.released.notify_waiters();
    }
}

impl<B: Backend> PrefixCache<B> {
    pub(crate) fn new(model: &B, options: &Options) -> Self {
        Self {
            snapshots: Mutex::new(RadixTree::new()),
            pending: RefCell::new(Vec::new()),
            chunk: options.chunk_size,
            page_tokens: model.page_tokens(),
            page_bytes: model.kv_page_bytes(),
            write_lookback: model.kv_write_lookback(),
            context_pages: options.context_length.div_ceil(model.page_tokens()),
            limit: model
                .recommended_bytes()
                .saturating_sub(options.ple_cache_bytes),
            reserved: Cell::new(0),
            last_balance: Cell::new(Instant::now()),
            released: Notify::new(),
        }
    }

    pub(crate) fn first_shared_write(&self, offset: usize) -> usize {
        offset.saturating_sub(self.write_lookback) / self.page_tokens
    }

    fn plan(&self, input: EncodedPrompt, message_start: Option<u32>, cache: bool) -> Rc<Prompt> {
        let EncodedPrompt { tokens, images } = input;
        // 单独到达的后续请求常在文档后的末条指令处分支。
        let fallback = if let Some(last) = images.last() {
            (last.end() + 1).min(tokens.len())
        } else if cache && tokens.len() > self.page_tokens {
            tokens
                .iter()
                .enumerate()
                .rev()
                .filter(|&(_, &id)| Some(id) == message_start)
                .nth(1)
                .map(|(index, _)| index)
                .filter(|&index| index >= self.page_tokens)
                .unwrap_or((tokens.len() - 1) / self.page_tokens * self.page_tokens)
        } else {
            0
        };
        let prompt = Rc::new(Prompt {
            tokens,
            images: images.into(),
            split: Cell::new(0),
            fallback,
        });
        if !cache {
            return prompt;
        }
        // 后到的同伴也能在当前预填充越过分支点前登记共同前缀。
        let mut pending = self.pending.borrow_mut();
        pending.retain(|other| {
            let Some(other) = other.upgrade() else {
                return false;
            };
            if prompt.images != other.images {
                return true;
            }
            let shared = prompt
                .tokens
                .iter()
                .zip(&other.tokens)
                .take_while(|(a, b)| a == b)
                .count();
            prompt.share(shared);
            other.share(shared);
            true
        });
        pending.push(Rc::downgrade(&prompt));
        prompt
    }

    pub(crate) fn memory_budget(&self, model: &B) -> Result<MemoryBudget> {
        let allocated_bytes = model.allocated_bytes();
        let session_base_bytes = model.session_base_bytes();
        let admission_bytes = session_base_bytes
            .map(|_| self.remaining(model, allocated_bytes))
            .transpose()?;
        let active_limit = match session_base_bytes.zip(admission_bytes) {
            Some((base, available)) => {
                B::LIMITS.active_for_budget(available, base, self.page_bytes)
            }
            None => B::LIMITS.active,
        };
        let kv = flux_models::backend::KvLayout {
            page_tokens: self.page_tokens,
            page_bytes: self.page_bytes,
        };
        Ok(MemoryBudget {
            recommended_bytes: model.recommended_bytes(),
            allocated_bytes,
            ple_cache_bytes: model.options().ple_cache_bytes,
            session_base_bytes,
            kv,
            context_kv_bytes: kv
                .bytes_for(model.options().context_length)
                .context("上下文 KV 字节数超出地址空间")?,
            admission_bytes,
            active_limit,
        })
    }

    fn remaining(&self, model: &B, allocated: usize) -> Result<usize> {
        Ok(model
            .kv_headroom(allocated)?
            .min(self.limit.saturating_sub(allocated)))
    }

    fn available(&self, model: &RefCell<B>) -> Result<usize> {
        let model = model.borrow();
        self.remaining(&model, model.allocated_bytes())
    }

    async fn wait_pressure_green(model: &RefCell<B>, job: &Job) -> Result<()> {
        model.borrow_mut().shed_under_pressure(4)?;
        for attempt in 0..10 {
            job.check()?;
            if !model.borrow().under_pressure()? {
                return Ok(());
            }
            if attempt == 5 {
                model.borrow_mut().shed_under_pressure(4)?;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        anyhow::ensure!(
            !model.borrow().under_pressure()?,
            "系统内存压力升高，当前生成已停止"
        );
        Ok(())
    }

    async fn available_or_recover(&self, model: &RefCell<B>, job: &Job) -> Result<usize> {
        if B::MANAGES_RESIDENCY && model.borrow().under_pressure()? {
            self.relieve_pressure(model, job).await?;
        }
        self.available(model)
    }

    async fn relieve_pressure(&self, model: &RefCell<B>, job: &Job) -> Result<()> {
        if let Ok(mut cache) = self.snapshots.try_lock() {
            cache.clear();
        }
        Self::wait_pressure_green(model, job).await
    }

    async fn reclaim(&self, model: &RefCell<B>, job: &Job, needed: usize) -> Result<usize> {
        // GPU 命令结束、Metal 释放缓冲区和系统归还固定页是三个时点。
        // 先等待上一批页面归还，再按实际缺口缩减常驻权重。
        let mut available = self.available_or_recover(model, job).await?;
        for attempt in 0..20 {
            if available >= needed {
                break;
            }
            job.check()?;
            if B::MANAGES_RESIDENCY && attempt == 4 {
                model
                    .borrow_mut()
                    .balance_memory(available, needed, false)?;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
            available = self.available_or_recover(model, job).await?;
        }
        Ok(available)
    }

    pub(crate) async fn prefill(
        &self,
        model: &Rc<RefCell<B>>,
        batcher: &Batcher<B>,
        job: &Job,
        input: EncodedPrompt,
        message_start: Option<u32>,
        metrics: &mut Metrics,
    ) -> Result<Active<'_, B>> {
        let prompt = self.plan(input, message_start, job.cache);
        // 持锁至完整快照发布。解码在锁外执行，各路线独立持有递归与卷积状态。
        let mut cache = self.snapshots.lock().await;
        let tokens = &prompt.tokens;
        let cached = if job.cache {
            cache
                .find_longest_matching(tokens, |depth, snapshot| {
                    depth > 0 && snapshot.matches(depth, &prompt, job.head)
                })
                .unwrap_or(0)
        } else {
            0
        };
        let protected = (cached > 0).then(|| &tokens[..cached]);
        // 省略输出上限时默认按 65536 上限生成，但 KV 页按需分配，准入先预留 8192 token 避免挤压前缀缓存。
        let planned_output = if job.request.clamp_max_tokens {
            job.request.max_tokens.min(8192)
        } else {
            job.request.max_tokens
        };
        let total_pages = (tokens.len() + planned_output).div_ceil(self.page_tokens);
        let first_page = self.first_shared_write(cached);
        let pages = total_pages - first_page;
        // 服务空闲时 Metal 可以暂时归还映射页。下一批会重新固定这些页，
        // 不能把此时的空闲读数全部留给两份互不相关的长文。
        if cached == 0 {
            let page_tokens = self.page_tokens;
            let context_pages = self.context_pages;
            cache.retain_with(|depth, _| depth.div_ceil(page_tokens) + pages <= context_pages);
        }
        let mut active = loop {
            job.check()?;
            let start = Instant::now();
            let (session, logits) = match protected.and_then(|key| cache.get(key)) {
                Some(snapshot) => (
                    model.borrow().fork(&snapshot.session)?,
                    snapshot.logits.clone(),
                ),
                None => (model.borrow().new_session()?, Scores::Dense(Vec::new())),
            };
            if B::MANAGES_RESIDENCY && model.borrow().under_pressure()? {
                while cache.len() > usize::from(cached != 0) && cache.evict_lru(protected) {}
                Self::wait_pressure_green(model, job).await?;
            }
            let reservation = pages
                .checked_mul(self.page_bytes)
                .context("单次 KV 预留超出地址空间")?;
            let additional = self
                .reserved
                .get()
                .checked_add(reservation)
                .context("并发 KV 预留超出地址空间")?;
            let mut available = self.available(model)?;
            while cache.len() > usize::from(cached != 0)
                && available < additional
                && cache.evict_lru(protected)
            {
                available = self.available(model)?;
            }
            if self.reserved.get() == 0 && available < additional {
                available = self.reclaim(model, job, additional).await?;
            }
            if available >= additional {
                metrics.queue_seconds = start.duration_since(job.start).as_secs_f64();
                self.reserved.update(|bytes| bytes + reservation);
                break Active {
                    session: Some(session),
                    logits,
                    cached,
                    first_page,
                    planned_pages: total_pages,
                    owner: self,
                };
            }
            anyhow::ensure!(
                self.reserved.get() != 0,
                "KV 缓存需要 {} MiB，释放空闲页后可预留 {} MiB",
                additional >> 20,
                available >> 20
            );
            drop(session);
            self.released.notified().await;
        };

        let has_pending_images = prompt
            .images
            .last()
            .is_some_and(|image| image.end() > cached);
        let tail_len = tokens.len() - cached;
        let max_batch = model.borrow().max_batch();
        if !has_pending_images && cached > 0 && tail_len == 1 && max_batch > 1 {
            // 命中 Radix 前缀且仅剩 1 个差异尾词：立刻释放前缀锁并通过 Batcher 与同伴合并单步推进，
            // 消除高并发突发时的串行持锁前向与无效快照拷贝。
            drop(cache);
            let outcome = batcher
                .step(model, &mut active.session, tokens[cached], job.head, false)
                .await?;
            active.record_write();
            metrics.gpu_seconds += outcome.forward.gpu_seconds;
            job.check()?;
            active.logits = match job.head {
                Output::Greedy(_) => Scores::Greedy(
                    *outcome
                        .forward
                        .greedy
                        .first()
                        .context("批尾词预填充缺少贪心结果")?,
                ),
                Output::TopK { .. } => Scores::Ranked(
                    job.head,
                    outcome
                        .forward
                        .ranked
                        .into_iter()
                        .next()
                        .context("批尾词预填充缺少 Top-K")?,
                ),
                _ => Scores::Dense(
                    outcome
                        .forward
                        .logits
                        .into_iter()
                        .next()
                        .context("批尾词预填充缺少末行 logits")?,
                ),
            };
            metrics.prefill_seconds = job.start.elapsed().as_secs_f64() - metrics.queue_seconds;
            metrics.prefill_gpu_seconds = metrics.gpu_seconds;
            return Ok(active);
        }

        if has_pending_images {
            model.borrow_mut().prepare_images(
                active.session_mut(),
                &prompt.images,
                job.cache,
                &|| job.check(),
            )?;
        }
        let mut offset = cached;
        let mut branched = false;
        while offset < tokens.len() {
            job.check()?;
            let remaining = self.reserved.get();
            if B::MANAGES_RESIDENCY && model.borrow().under_pressure()? {
                cache.clear();
                Self::wait_pressure_green(model, job).await?;
            }
            let mut available = self.available(model)?;
            while !cache.is_empty() && available < remaining && cache.evict_lru(None) {
                available = self.available(model)?;
            }
            if B::MANAGES_RESIDENCY && (offset > cached || (offset == 0 && !has_pending_images)) {
                // 首次文本提交前已经知道实际的提示及输出预算。图像请求先让编码器释放临时缓冲。
                model.borrow_mut().balance_memory(
                    available,
                    remaining,
                    offset - cached <= self.chunk || offset.is_multiple_of(self.page_tokens),
                )?;
            }
            let mut end = (offset + self.chunk).min(tokens.len());
            let split = match prompt.split.get() {
                0 => prompt.fallback,
                common => common,
            };
            let branch = job.cache && !branched && split > offset && split <= end;
            if branch {
                end = split;
                branched = true;
            }
            let next = (end.div_ceil(self.page_tokens) - active.first_page) * self.page_bytes;
            if available < next {
                let free = self.reclaim(model, job, next).await?;
                anyhow::ensure!(
                    free >= next,
                    "追加 KV 缓存需要 {} MiB，当前可用 {} MiB",
                    next >> 20,
                    free >> 20
                );
            }
            let first_chunk = offset == cached;
            let final_chunk = end == tokens.len();
            let output = if final_chunk || branch {
                match job.head {
                    Output::TopK { .. } => job.head,
                    Output::Greedy(_) if B::GREEDY_PREFILL && !job.cache => job.head,
                    _ => Output::Last,
                }
            } else {
                Output::None
            };
            let result = model
                .borrow_mut()
                .prefill(active.session_mut(), tokens, end, output)?;
            metrics.gpu_seconds += result.gpu_seconds;
            active.record_write();
            offset = end;
            job.check()?;
            if final_chunk || branch {
                active.logits = match output {
                    Output::Greedy(_) => {
                        Scores::Greedy(*result.greedy.first().context("预填充缺少贪心结果")?)
                    }
                    Output::TopK { .. } => Scores::Ranked(
                        output,
                        result
                            .ranked
                            .into_iter()
                            .next()
                            .context("预填充缺少 Top-K")?,
                    ),
                    _ => Scores::Dense(
                        result
                            .logits
                            .into_iter()
                            .next()
                            .context("预填充缺少末行 logits")?,
                    ),
                };
                if job.cache
                    && B::LIMITS.snapshots > 0
                    && (branch || cached == 0 || offset - cached > 1)
                {
                    let first = self.first_shared_write(offset);
                    let copy = (active.first_page - first) * self.page_bytes;
                    let model = model.borrow();
                    while cache.len() >= B::LIMITS.snapshots && cache.evict_lru(None) {}
                    let needed = active.session().private_bytes() + copy + self.reserved.get();
                    if model.allocated_bytes() + needed <= self.limit
                        && needed <= model.headroom()?
                    {
                        cache.insert(
                            &tokens[..offset],
                            Snapshot {
                                images: prompt.images.clone(),
                                session: model.fork(active.session())?,
                                logits: active.logits.clone(),
                            },
                        );
                        active.set_first_page(first);
                    }
                }
            }
            if !final_chunk {
                tokio::task::yield_now().await;
            }
            if B::MANAGES_RESIDENCY && final_chunk && first_chunk {
                // 短提示在一个分块内完成，也要在权重实际驻留后按剩余 KV 预算调整专家层。
                let available = self.available(model)?;
                model
                    .borrow_mut()
                    .balance_memory(available, self.reserved.get(), true)?;
            }
        }
        if B::MANAGES_RESIDENCY {
            self.last_balance.set(Instant::now());
        }
        metrics.prefill_seconds = job.start.elapsed().as_secs_f64() - metrics.queue_seconds;
        metrics.prefill_gpu_seconds = metrics.gpu_seconds;
        Ok(active)
    }
}
