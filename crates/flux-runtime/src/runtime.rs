use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::executor::{Backend, Limits, MemoryBudget};
use anyhow::{Result, ensure};
use flux_core::{Engine, EngineError, Event, GenerateRequest};
use flux_models::execution::{Options, Output};
use flux_models::text::Tokenizer;
use flux_models::{ModelInfo, backend::BackendProfile};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};
use tokio::task::LocalSet;
use tokio_util::sync::CancellationToken;

use crate::{Metrics, batch::Batcher, cache::PrefixCache, decode, output};

const EVENT_BUFFER: usize = 32;

pub struct Runtime {
    tokenizer: Arc<Tokenizer>,
    supports_images: bool,
    options: Options,
    load_seconds: f64,
    memory_budget: MemoryBudget,
    queue: Queue,
}

pub(crate) struct OnDemand {
    context_length: usize,
    supports_images: bool,
    reasoning_efforts: &'static [&'static str],
    queue: Queue,
}

struct Queue {
    sender: mpsc::UnboundedSender<Job>,
    slots: Arc<Semaphore>,
    shutdown: CancellationToken,
    worker: Option<JoinHandle<()>>,
}

pub type Events = mpsc::Receiver<Result<Event>>;

pub(crate) struct Job {
    pub(crate) request: GenerateRequest,
    pub(crate) head: Output,
    pub(crate) start: Instant,
    pub(crate) cache: bool,
    pub(crate) metrics: Option<oneshot::Sender<Metrics>>,
    raw_prompt: Option<Vec<u32>>,
    cancel: CancellationToken,
    events: mpsc::Sender<Result<Event>>,
    _slot: OwnedSemaphorePermit,
}

impl Job {
    pub(crate) fn check(&self) -> Result<()> {
        ensure!(
            !self.cancel.is_cancelled() && !self.events.is_closed(),
            "请求已取消"
        );
        Ok(())
    }

    pub(crate) async fn send(&self, event: Event) -> Result<()> {
        self.check()?;
        self.events
            .send(Ok(event))
            .await
            .map_err(|_| anyhow::anyhow!("接收端已关闭"))
    }
}

impl Runtime {
    #[cfg(feature = "native")]
    fn select(root: &Path, options: &Options) -> Result<&'static crate::Registration> {
        crate::Registration::select(crate::COMPILED_BACKENDS, "auto", |backend| {
            backend.eligible(root, options.clone())
        })
    }

    #[cfg(feature = "native")]
    pub fn load(root: &Path, options: Options) -> Result<Self> {
        Self::select(root, &options)?.load(root, options)
    }

    /// Select the executor at compile time. Only requests and events cross
    /// threads, so the worker can own non-Send device handles and sessions.
    pub fn load_with<B: Backend>(root: &Path, options: Options) -> Result<Self> {
        let start = Instant::now();
        let root = root.to_owned();
        let (ready, loaded) = std::sync::mpsc::sync_channel(1);
        let queue = Queue::start(B::LIMITS, move |jobs, stop| async move {
            match Worker::<B>::load(&root, options) {
                Ok(worker) => {
                    let info = (
                        worker.tokenizer.clone(),
                        worker.options.clone(),
                        worker.model.borrow().vision_config().is_some(),
                        worker.budget,
                    );
                    if ready.send(Ok(info)).is_ok() {
                        Worker::run(jobs, stop, || Ok(Rc::clone(&worker))).await;
                    }
                }
                Err(error) => {
                    let _ = ready.send(Err(error));
                }
            }
        })?;
        let (tokenizer, options, supports_images, memory_budget) =
            loaded.recv().map_err(|_| EngineError::Unavailable)??;
        Ok(Self {
            tokenizer,
            supports_images,
            options,
            load_seconds: start.elapsed().as_secs_f64(),
            memory_budget,
            queue,
        })
    }

    /// 在推理线程中按请求加载模型。并发会话共享同一份权重。
    #[cfg(feature = "native")]
    pub fn on_demand(
        root: &Path,
        options: Options,
        info: &ModelInfo,
    ) -> Result<impl Engine + use<>> {
        Self::select(root, &options)?.on_demand(root, options, info)
    }

    pub(crate) fn on_demand_with<B: Backend>(
        root: &Path,
        options: Options,
        info: &ModelInfo,
        profile: &BackendProfile,
    ) -> Result<OnDemand> {
        // 目录查询只需上下文上限。加载器仍须区分自动选择与显式指定的 MTP。
        let context_length = options
            .clone()
            .resolve_for(root, info, profile)?
            .context_length;
        let supports_images = info.supports_images(root)?;
        let root = root.to_owned();
        let queue = Queue::start(B::LIMITS, move |jobs, stop| async move {
            // 队列只留弱引用。最后一个任务完成或取消时，权重和 KV 随 Worker 一起释放。
            let mut current = std::rc::Weak::new();
            Worker::run(jobs, stop, || {
                if let Some(worker) = current.upgrade() {
                    return Ok(worker);
                }
                let worker = Worker::<B>::load(&root, options.clone())?;
                current = Rc::downgrade(&worker);
                Ok(worker)
            })
            .await;
        })?;
        Ok(OnDemand {
            context_length,
            supports_images,
            reasoning_efforts: info.architecture.reasoning_efforts(),
            queue,
        })
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn load_seconds(&self) -> f64 {
        self.load_seconds
    }

    /// Maximum active jobs selected at load time, including prefill.
    pub fn active_limit(&self) -> usize {
        self.memory_budget.active_limit
    }

    pub fn memory_budget(&self) -> &MemoryBudget {
        &self.memory_budget
    }

    pub fn options(&self) -> &Options {
        &self.options
    }

    pub fn profile(
        &self,
        request: GenerateRequest,
        prompt: Option<Vec<u32>>,
        cache: bool,
        cancel: CancellationToken,
    ) -> Result<(Events, oneshot::Receiver<Metrics>)> {
        let (tx, rx) = oneshot::channel();
        let events = self
            .queue
            .enqueue(request, prompt, cache, cancel, Some(tx))?;
        Ok((events, rx))
    }
}

impl Queue {
    fn start<F: Future<Output = ()>>(
        limits: Limits,
        run: impl FnOnce(mpsc::UnboundedReceiver<Job>, CancellationToken) -> F + Send + 'static,
    ) -> Result<Self> {
        ensure!(
            (1..=Semaphore::MAX_PERMITS).contains(&limits.requests)
                && (1..=limits.requests).contains(&limits.active),
            "后端请求和活跃任务上限无效"
        );
        let scheduler = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .max_blocking_threads(limits.active.min(16))
            .build()?;
        let (sender, receiver) = mpsc::unbounded_channel();
        let shutdown = CancellationToken::new();
        let stop = shutdown.clone();
        let worker = thread::Builder::new()
            .name("flux-inference".into())
            .spawn(move || scheduler.block_on(LocalSet::new().run_until(run(receiver, stop))))?;
        Ok(Self {
            sender,
            slots: Arc::new(Semaphore::new(limits.requests)),
            shutdown,
            worker: Some(worker),
        })
    }

    fn enqueue(
        &self,
        request: GenerateRequest,
        raw_prompt: Option<Vec<u32>>,
        cache: bool,
        cancel: CancellationToken,
        metrics: Option<oneshot::Sender<Metrics>>,
    ) -> Result<Events> {
        // 入队前取许可，等待预填充或客户端读取时也占用同一额度。
        let slot = self
            .slots
            .clone()
            .try_acquire_owned()
            .map_err(|_| EngineError::Busy)?;
        let (events, rx) = mpsc::channel(EVENT_BUFFER);
        let job = Job {
            head: Output::Last,
            request,
            raw_prompt,
            cache,
            cancel,
            metrics,
            events,
            start: Instant::now(),
            _slot: slot,
        };
        self.sender
            .send(job)
            .map_err(|_| EngineError::Unavailable)?;
        Ok(rx)
    }
}

impl Engine for Runtime {
    fn supports_images(&self) -> bool {
        self.supports_images
    }

    fn reasoning_efforts(&self) -> &'static [&'static str] {
        self.tokenizer.reasoning_efforts()
    }

    fn context_length(&self) -> usize {
        self.options.context_length
    }

    fn generate(&self, request: GenerateRequest, cancel: CancellationToken) -> Result<Events> {
        self.queue.enqueue(request, None, true, cancel, None)
    }
}

impl Engine for OnDemand {
    fn supports_images(&self) -> bool {
        self.supports_images
    }

    fn reasoning_efforts(&self) -> &'static [&'static str] {
        self.reasoning_efforts
    }

    fn context_length(&self) -> usize {
        self.context_length
    }

    fn generate(&self, request: GenerateRequest, cancel: CancellationToken) -> Result<Events> {
        self.queue.enqueue(request, None, true, cancel, None)
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        self.shutdown.cancel();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

struct Worker<B: Backend> {
    model: Rc<RefCell<B>>,
    batcher: Batcher<B>,
    tokenizer: Arc<Tokenizer>,
    options: Options,
    cache: PrefixCache<B>,
    active: Arc<Semaphore>,
    budget: MemoryBudget,
}

impl<B: Backend> Worker<B> {
    fn load(root: &Path, options: Options) -> Result<Rc<Self>> {
        // 分词器只读取检查点的文本元数据，可以和设备初始化并行。
        // 模型和会话始终留在推理线程，最后一个任务结束时仍可一起释放。
        let (tokenizer, model) = thread::scope(|scope| -> Result<_> {
            let tokenizer = thread::Builder::new()
                .name("flux-tokenizer".into())
                .spawn_scoped(scope, || Tokenizer::open(root))?;
            let model = B::load(root, options);
            let tokenizer = tokenizer
                .join()
                .map_err(|_| anyhow::anyhow!("分词器初始化线程异常退出"))??;
            Ok((Arc::new(tokenizer), model?))
        })?;
        let options = model.options().clone();
        ensure!(
            options.chunk_size > 0
                && options.context_length > 0
                && model.page_tokens() > 0
                && model.draft_width() > 0
                && model.max_batch() > 0,
            "后端返回的序列、分页或解码配置无效"
        );
        let cache = PrefixCache::new(&model, &options);
        let budget = cache.memory_budget(&model)?;
        let model = Rc::new(RefCell::new(model));
        let worker = Self {
            model,
            batcher: Batcher::new(),
            tokenizer,
            options,
            cache,
            active: Arc::new(Semaphore::new(budget.active_limit)),
            budget,
        };
        Ok(Rc::new(worker))
    }

    async fn run(
        mut jobs: mpsc::UnboundedReceiver<Job>,
        shutdown: CancellationToken,
        mut acquire: impl FnMut() -> Result<Rc<Self>>,
    ) {
        loop {
            tokio::select! {
                biased;
                _ = shutdown.cancelled() => break,
                job = jobs.recv() => {
                    let Some(mut job) = job else { break };
                    if job.check().is_err() {
                        continue;
                    }
                    let worker = match acquire() {
                        Ok(worker) => worker,
                        Err(error) => {
                            let _ = job.events.try_send(Err(error));
                            continue;
                        }
                    };
                    job.head = decode::output_head(&job.request, &worker.tokenizer);
                    tokio::task::spawn_local(async move { worker.dispatch(job).await });
                }
            }
        }
    }

    async fn dispatch(&self, mut job: Job) {
        let cancel = job.cancel.clone();
        let events = job.events.clone();
        // 取消同时覆盖排队、等待缓存、分块预填充和有背压的事件发送。
        tokio::select! {
            biased;
            _ = cancel.cancelled() => {}
            _ = events.closed() => {}
            _ = async {
                let mut metrics = Metrics { backend: B::NAME, ..Metrics::default() };
                let result = self.execute(&mut job, &mut metrics).await;
                if job.cancel.is_cancelled() {
                    return;
                }
                if result.is_ok() && let Some(sender) = job.metrics {
                    let _ = sender.send(metrics);
                }
                let _ = events.send(result).await;
            } => {}
        }
    }

    async fn execute(&self, job: &mut Job, metrics: &mut Metrics) -> Result<Event> {
        let permit = self.active.clone().acquire_owned().await?;
        let tokenizer = self.tokenizer.clone();
        let mut request = std::mem::take(&mut job.request);
        let raw = job.raw_prompt.take();
        let vision = self.model.borrow().vision_config().cloned();
        // 长文本分词期间 GPU 线程继续处理现有会话。取消后，分词结束时归还其许可。
        let (_active, request, prompt) = tokio::task::spawn_blocking(move || {
            let prompt = output::prepare(&mut request, &tokenizer, raw, vision.as_ref())
                .map_err(|error| EngineError::InvalidRequest(error.to_string()))?;
            request.messages = Vec::new();
            Ok::<_, EngineError>((permit, request, prompt))
        })
        .await??;
        job.request = request;
        let limit = self.options.context_length;
        let length = prompt.tokens.len();
        if length >= limit {
            return Err(EngineError::ContextLengthExceeded {
                prompt: length,
                requested: job.request.max_tokens,
                limit,
            }
            .into());
        }
        if job.request.max_tokens > limit - length {
            if job.request.clamp_max_tokens {
                job.request.max_tokens = limit - length;
            } else {
                return Err(EngineError::ContextLengthExceeded {
                    prompt: length,
                    requested: job.request.max_tokens,
                    limit,
                }
                .into());
            }
        }
        let active = self
            .cache
            .prefill(
                &self.model,
                &self.batcher,
                job,
                prompt,
                self.tokenizer.message_start_id(),
                metrics,
            )
            .await?;
        decode::generate(
            job,
            &self.tokenizer,
            &self.model,
            &self.batcher,
            &self.options,
            active,
            metrics,
        )
        .await
    }
}
