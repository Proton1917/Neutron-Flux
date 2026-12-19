use std::cell::RefCell;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll, Waker};

use anyhow::{Context as _, Result};

use crate::executor::{Backend, SessionState};
use flux_models::execution::{Forward, Output as Head};

pub(crate) struct BatchOutcome {
    pub(crate) accepted_draft: Option<u32>,
    pub(crate) forward: Forward,
}

struct Ticket<S> {
    session: Option<S>,
    token: u32,
    head: Head,
    allow_spec: bool,
    result: Option<Result<BatchOutcome>>,
    cancelled: bool,
    waker: Option<Waker>,
}

struct State<S> {
    active_decoders: usize,
    flush_scheduled: bool,
    pending: Vec<Rc<RefCell<Ticket<S>>>>,
}

pub(crate) struct Batcher<B: Backend> {
    state: Rc<RefCell<State<B::Session>>>,
}

impl<B: Backend> Clone for Batcher<B> {
    fn clone(&self) -> Self {
        Self {
            state: Rc::clone(&self.state),
        }
    }
}

pub(crate) struct DecoderGuard<B: Backend> {
    batcher: Batcher<B>,
}

impl<B: Backend> Drop for DecoderGuard<B> {
    fn drop(&mut self) {
        self.batcher.state.borrow_mut().active_decoders -= 1;
    }
}

struct StepFuture<'a, S> {
    session_slot: &'a mut Option<S>,
    ticket: Rc<RefCell<Ticket<S>>>,
}

impl<S> Future for StepFuture<'_, S> {
    type Output = Result<BatchOutcome>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        let mut ticket = this.ticket.borrow_mut();
        if let Some(result) = ticket.result.take() {
            if let Some(session) = ticket.session.take() {
                *this.session_slot = Some(session);
            }
            return Poll::Ready(result);
        }
        ticket.waker = Some(cx.waker().clone());
        Poll::Pending
    }
}

impl<S> Drop for StepFuture<'_, S> {
    fn drop(&mut self) {
        let mut ticket = self.ticket.borrow_mut();
        ticket.cancelled = true;
        ticket.waker = None;
        if let Some(session) = ticket.session.take() {
            *self.session_slot = Some(session);
        }
    }
}

impl<B: Backend> Batcher<B> {
    pub(crate) fn new() -> Self {
        Self {
            state: Rc::new(RefCell::new(State {
                active_decoders: 0,
                flush_scheduled: false,
                pending: Vec::new(),
            })),
        }
    }

    pub(crate) fn enter(&self) -> DecoderGuard<B> {
        self.state.borrow_mut().active_decoders += 1;
        DecoderGuard {
            batcher: self.clone(),
        }
    }

    pub(crate) fn should_batch(&self, max_batch: usize) -> bool {
        max_batch > 1 && self.state.borrow().active_decoders > 1
    }

    pub(crate) async fn step(
        &self,
        model: &Rc<RefCell<B>>,
        session_slot: &mut Option<B::Session>,
        token: u32,
        head: Head,
        allow_spec: bool,
    ) -> Result<BatchOutcome> {
        let session = session_slot.take().context("并发批解码缺少会话状态")?;
        let ticket = Rc::new(RefCell::new(Ticket {
            session: Some(session),
            token,
            head,
            allow_spec,
            result: None,
            cancelled: false,
            waker: None,
        }));
        {
            let mut st = self.state.borrow_mut();
            st.pending.push(Rc::clone(&ticket));
        }
        self.schedule_flush(Rc::clone(model));
        StepFuture {
            session_slot,
            ticket,
        }
        .await
    }

    fn schedule_flush(&self, model: Rc<RefCell<B>>) {
        let mut st = self.state.borrow_mut();
        if st.flush_scheduled {
            return;
        }
        st.flush_scheduled = true;
        drop(st);
        let batcher = self.clone();
        tokio::task::spawn_local(async move {
            batcher.flush_loop(model).await;
        });
    }

    async fn flush_loop(&self, model: Rc<RefCell<B>>) {
        loop {
            // 同批次刚就绪或刚释放前缀锁的同伴任务可能仍在当前 LocalSet 队列中，让出调度直至无新入队或达上限。
            let max_b = model.borrow().max_batch().max(1);
            let mut prev = self.state.borrow().pending.len();
            if prev > 0 && prev < max_b {
                for _ in 0..max_b {
                    tokio::task::yield_now().await;
                    let cur = self.state.borrow().pending.len();
                    if cur == prev || cur >= max_b {
                        break;
                    }
                    prev = cur;
                }
            }
            let batch: Vec<_> = {
                let mut st = self.state.borrow_mut();
                st.pending.retain(|ticket| {
                    let t = ticket.borrow();
                    !t.cancelled && t.session.is_some()
                });
                if st.pending.is_empty() {
                    st.flush_scheduled = false;
                    return;
                }
                let take = st.pending.len().min(max_b);
                st.pending.drain(..take).collect()
            };

            let mut active_tickets = Vec::with_capacity(batch.len());
            let mut sessions = Vec::with_capacity(batch.len());
            let mut tokens = Vec::with_capacity(batch.len());
            let mut heads = Vec::with_capacity(batch.len());
            let mut allow_spec = Vec::with_capacity(batch.len());
            for ticket in batch {
                let mut t = ticket.borrow_mut();
                if t.cancelled {
                    continue;
                }
                if let Some(session) = t.session.take() {
                    sessions.push(session);
                    tokens.push(t.token);
                    heads.push(t.head);
                    allow_spec.push(t.allow_spec);
                    drop(t);
                    active_tickets.push(ticket);
                }
            }

            if !active_tickets.is_empty() {
                let b = active_tickets.len();
                let (can_spec, ctx_limit) = {
                    let m = model.borrow();
                    (m.supports_batched_mtp(), m.options().context_length)
                };
                let use_batched_mtp = can_spec
                    && (2..=16).contains(&b)
                    && heads.iter().all(|h| matches!(h, Head::Greedy(_)))
                    && allow_spec.iter().any(|&ok| ok)
                    && sessions
                        .iter()
                        .all(|s| !s.is_empty() && s.len() + 2 <= ctx_limit);

                let mut outcomes: Vec<Result<BatchOutcome>> = if b == 1 {
                    let res = model
                        .borrow_mut()
                        .forward(&mut sessions[0], &[tokens[0]], heads[0])
                        .map(|forward| BatchOutcome {
                            accepted_draft: None,
                            forward,
                        });
                    vec![res]
                } else if use_batched_mtp {
                    let masks: Vec<[u32; 2]> = heads
                        .iter()
                        .map(|h| match *h {
                            Head::Greedy(m) => m,
                            _ => [u32::MAX; 2],
                        })
                        .collect();
                    let mut refs: Vec<&mut B::Session> = sessions.iter_mut().collect();
                    match model.borrow_mut().speculate_batch_greedy(
                        &mut refs,
                        &tokens,
                        &masks,
                        &allow_spec,
                    ) {
                        Ok((pairs, _secs)) => pairs
                            .into_iter()
                            .map(|(accepted_draft, forward)| {
                                Ok(BatchOutcome {
                                    accepted_draft,
                                    forward,
                                })
                            })
                            .collect(),
                        Err(err) => {
                            let msg = err.to_string();
                            (0..b).map(|_| Err(anyhow::anyhow!("{msg}"))).collect()
                        }
                    }
                } else {
                    let mut refs: Vec<&mut B::Session> = sessions.iter_mut().collect();
                    match model.borrow_mut().forward_batch(&mut refs, &tokens, &heads) {
                        Ok((results, _secs)) => results
                            .into_iter()
                            .map(|forward| {
                                Ok(BatchOutcome {
                                    accepted_draft: None,
                                    forward,
                                })
                            })
                            .collect(),
                        Err(err) => {
                            let msg = err.to_string();
                            (0..b).map(|_| Err(anyhow::anyhow!("{msg}"))).collect()
                        }
                    }
                };

                // zip 遇到短结果会提前结束，剩余请求将一直等不到唤醒。
                if outcomes.len() != b {
                    let actual = outcomes.len();
                    outcomes = (0..b)
                        .map(|_| Err(anyhow::anyhow!("批解码返回 {actual} 个结果，预期 {b} 个")))
                        .collect();
                }
                for ((ticket, session), outcome) in
                    active_tickets.into_iter().zip(sessions).zip(outcomes)
                {
                    let waker = {
                        let mut t = ticket.borrow_mut();
                        t.session = Some(session);
                        t.result = Some(outcome);
                        t.waker.take()
                    };
                    if let Some(waker) = waker {
                        waker.wake();
                    }
                }
            }

            let more = !self.state.borrow().pending.is_empty();
            if !more {
                self.state.borrow_mut().flush_scheduled = false;
                return;
            }
            tokio::task::yield_now().await;
        }
    }
}
