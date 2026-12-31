#![cfg(target_os = "linux")]

mod devices;
mod ffi;
mod standard;
#[cfg(test)]
mod tests;
mod vision;

use std::ffi::{CString, c_void};
use std::path::Path;
use std::ptr;

use anyhow::{Context, Result, bail, ensure};
use flux_models::execution::RankedToken;
use flux_models::{
    Architecture,
    ple::{BYTES_PER_TOKEN, PleStats, PleStore},
    qwen4::{LAYERS, Model as Checkpoint, TOP_K, VOCAB},
    vision::VisionConfig,
};
use safetensors::Dtype;

pub use devices::devices;
pub use flux_models::backend::CUDA as BACKEND;
pub use flux_models::execution::{
    DecodeMode, DraftPlan, Forward, KvFormat, Options, Output, Proposal,
};

pub const KIND: flux_models::backend::BackendKind = flux_models::backend::BackendKind::Cuda;

/// Standard pages use the geometry compiled into the CUDA backend. Sparse
/// page size includes native index buffers, reported after model loading.
pub fn kv_layout(
    inventory: &flux_models::Inventory,
    options: &Options,
) -> Option<flux_models::backend::KvLayout> {
    let c = inventory.standard_config()?;
    let layers = c
        .num_full_attn_layers()
        .checked_add(usize::from(options.decode == DecodeMode::Mtp))?;
    flux_models::backend::KvLayout::dense(
        unsafe { ffi::nf_std_page_tokens() },
        layers,
        c.num_key_value_heads,
        c.head_dim,
        options.kv,
    )
}

pub struct Memory {
    pub free: usize,
    pub total: usize,
}

impl Memory {
    pub fn read() -> Result<Self> {
        let mut data = Self { free: 0, total: 0 };
        // 两个输出地址的生存期涵盖本次同步调用。
        ffi::check(unsafe { ffi::nf_memory(&mut data.free, &mut data.total) })?;
        Ok(data)
    }

    // 总预算和实时可用量均为 CUDA 上下文和临时分配保留相同余量。
    const RESERVE_BYTES: usize = 1 << 30;

    fn recommended(total: usize) -> u64 {
        total.saturating_sub(Self::RESERVE_BYTES) as u64
    }

    pub fn headroom(&self) -> usize {
        self.free.saturating_sub(Self::RESERVE_BYTES)
    }
}

pub struct DeviceInfo {
    pub name: String,
    pub recommended_bytes: u64,
    pub max_buffer_bytes: usize,
    pub allocated_bytes: usize,
}

pub struct Gpu {
    info: DeviceInfo,
    caps: ffi::DeviceCaps,
}

impl Gpu {
    pub fn new() -> Result<Self> {
        let (name, caps) = devices::current()?;
        let memory = Memory::read()?;
        Ok(Self {
            caps,
            info: DeviceInfo {
                name,
                recommended_bytes: Memory::recommended(memory.total),
                max_buffer_bytes: memory.total,
                allocated_bytes: 0,
            },
        })
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    pub fn sm_count(&self) -> i32 {
        self.caps.sm_count
    }

    pub fn l2_bytes(&self) -> i32 {
        self.caps.l2_bytes
    }

    pub fn dispatch_mode(&self) -> &'static str {
        if self.caps.baseline != 0 {
            "baseline"
        } else {
            "auto"
        }
    }
}

pub struct Qwen4Session {
    pub(crate) handle: *mut c_void,
    tokens: Vec<u32>,
    pending: usize,
    pending_tree: Vec<u32>,
}

impl Qwen4Session {
    fn len(&self) -> usize {
        self.tokens.len()
    }
    fn private_bytes(&self) -> usize {
        (unsafe { ffi::nf_private_bytes(self.handle) }) + self.tokens.capacity() * size_of::<u32>()
    }
}

impl Drop for Qwen4Session {
    fn drop(&mut self) {
        unsafe { ffi::nf_free_session(self.handle) }
    }
}

pub enum Session {
    Qwen4(Qwen4Session),
    Standard(standard::StandardSession),
}

impl Session {
    pub fn len(&self) -> usize {
        match self {
            Self::Qwen4(s) => s.len(),
            Self::Standard(s) => s.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn private_bytes(&self) -> usize {
        match self {
            Self::Qwen4(s) => s.private_bytes(),
            Self::Standard(s) => s.private_bytes(),
        }
    }
}

pub struct Qwen4Model {
    pub(crate) handle: *mut c_void,
    options: Options,
    storage: PleStore,
    device: Gpu,
    pub(crate) vision: Option<vision::Vision>,
}

impl Drop for Qwen4Model {
    fn drop(&mut self) {
        unsafe { ffi::nf_free_model(self.handle) }
    }
}

impl Qwen4Model {
    fn load(root: &Path, mut options: Options) -> Result<Self> {
        let mtp = options.decode == DecodeMode::Mtp;
        let weights = Checkpoint::open(root)?;
        flux_models::qwen4::prepare_cuda(&mut options, weights.mlx())?;
        let storage = weights.ple_store(options.ple_mode, options.ple_cache_bytes)?;
        let device = Gpu::new()?;
        let mut handle = ptr::null_mut();
        ffi::check(unsafe {
            ffi::nf_create(
                &mut handle,
                options.context_length,
                options.chunk_size,
                mtp,
                &device.caps,
            )
        })?;
        let mut model = Self {
            handle,
            options,
            storage,
            device,
            vision: None,
        };
        Self::upload(handle, &weights, weights.text_tensors(mtp).collect())?;
        ffi::check(unsafe { ffi::nf_build(handle) })?;
        if weights.stats.visual > 0
            && let Some(config) = VisionConfig::open(root)?
        {
            model.vision = Some(vision::Vision::new(config, weights));
        }
        Ok(model)
    }

    pub(crate) fn upload(
        handle: *mut c_void,
        weights: &Checkpoint,
        mut tensors: Vec<(&str, &flux_models::qwen4::Tensor)>,
    ) -> Result<()> {
        tensors.sort_unstable_by_key(|(_, t)| (t.shard, t.offset));
        for (name, t) in tensors {
            let element = match t.dtype {
                Dtype::U32 => 4,
                Dtype::BF16 => 2,
                _ => bail!("CUDA 暂缺 {name} 的 {:?} 实现", t.dtype),
            };
            let data = weights.data(t);
            let key = CString::new(name)?;
            // CUDA 在函数返回前将张量复制到显存。
            ffi::check(unsafe {
                ffi::nf_weight(
                    handle,
                    key.as_ptr(),
                    data.as_ptr(),
                    data.len(),
                    element,
                    t.shape.as_ptr(),
                    t.shape.len(),
                )
            })
            .with_context(|| format!("加载 {name}"))?;
        }
        Ok(())
    }

    fn info(&self) -> DeviceInfo {
        let gpu = self.device.info();
        DeviceInfo {
            name: gpu.name.clone(),
            recommended_bytes: gpu.recommended_bytes,
            max_buffer_bytes: gpu.max_buffer_bytes,
            allocated_bytes: unsafe { ffi::nf_allocated_bytes() },
        }
    }

    fn draft_width(&self) -> usize {
        if self.options.decode == DecodeMode::Mtp {
            8
        } else {
            1
        }
    }

    fn max_batch(&self) -> usize {
        self.options.chunk_size.clamp(self.draft_width(), 256)
    }

    fn new_session(&self) -> Result<Qwen4Session> {
        let mut handle = ptr::null_mut();
        ffi::check(unsafe { ffi::nf_session(self.handle, ptr::null(), &mut handle) })?;
        Ok(Qwen4Session {
            handle,
            tokens: vec![],
            pending: 0,
            pending_tree: vec![],
        })
    }

    fn fork(&self, source: &Qwen4Session) -> Result<Qwen4Session> {
        ensure!(
            source.pending == 0 && source.pending_tree.is_empty(),
            "请先提交验证块"
        );
        let mut handle = ptr::null_mut();
        ffi::check(unsafe { ffi::nf_session(self.handle, source.handle, &mut handle) })?;
        Ok(Qwen4Session {
            handle,
            tokens: source.tokens.clone(),
            pending: 0,
            pending_tree: vec![],
        })
    }

    fn run(
        &mut self,
        state: &mut Qwen4Session,
        tokens: &[u32],
        output: Output,
        verify: bool,
        routes: Option<&mut [u32]>,
    ) -> Result<Forward> {
        let pos = state.len();
        let n = tokens.len();
        ensure!(
            state.pending == 0
                && state.pending_tree.is_empty()
                && n > 0
                && n <= self.options.chunk_size.max(self.draft_width())
                && pos + n <= self.options.context_length,
            "当前批次超出上下文或仍有待提交的验证块"
        );
        let ple = self
            .storage
            .prefetch(&state.tokens[pos.saturating_sub(2)..], tokens)?
            .wait()?;
        ensure!(ple.len() == n * BYTES_PER_TOKEN, "PLE 返回的行数有误");
        let rows = match output {
            Output::None => 0,
            Output::Last => 1,
            Output::TopK { .. } | Output::Greedy(_) if !verify => 1,
            _ => n,
        };
        let mut greedy = vec![];
        let mut flat = vec![];
        let mut selections = Vec::new();
        let (mask, k) = match output {
            Output::Greedy(ids) => {
                greedy.resize(rows, 0);
                (ids, 0)
            }
            Output::TopK { k, mask } => {
                ensure!((1..=64).contains(&k), "GPU Top-K 超出范围");
                selections.resize(rows * k, RankedToken::default());
                (mask, k)
            }
            _ => {
                flat.resize(rows * VOCAB, 0f32);
                ([u32::MAX; 2], 0)
            }
        };
        let mut gpu_seconds = 0.;
        let router = if let Some(indices) = routes {
            ensure!(indices.len() == LAYERS * n * TOP_K, "路由跟踪长度有误");
            indices.as_mut_ptr()
        } else {
            ptr::null_mut()
        };
        ffi::check(unsafe {
            ffi::nf_forward(
                self.handle,
                state.handle,
                pos,
                tokens.as_ptr(),
                ple.as_ptr(),
                n,
                rows,
                if flat.is_empty() {
                    ptr::null_mut()
                } else {
                    flat.as_mut_ptr()
                },
                if greedy.is_empty() {
                    ptr::null_mut()
                } else {
                    greedy.as_mut_ptr()
                },
                mask[0],
                mask[1],
                selections.as_mut_ptr(),
                k,
                verify,
                router,
                &mut gpu_seconds,
            )
        })?;
        state.tokens.extend_from_slice(tokens);
        if verify {
            state.pending = n;
        }
        let logits = if rows == 1 && !flat.is_empty() {
            vec![flat]
        } else {
            flat.as_chunks::<VOCAB>()
                .0
                .iter()
                .map(|row| row.to_vec())
                .collect()
        };
        Ok(Forward {
            logits,
            ranked: selections
                .chunks_exact(k.max(1))
                .map(<[RankedToken]>::to_vec)
                .collect(),
            greedy,
            gpu_seconds,
        })
    }

    fn forward_batch(
        &mut self,
        sessions: &mut [&mut Qwen4Session],
        tokens: &[u32],
        outputs: &[Output],
    ) -> Result<(Vec<Forward>, f64)> {
        let b = sessions.len();
        ensure!(
            b > 0 && b <= self.max_batch() && tokens.len() == b && outputs.len() == b,
            "并发解码批次参数长度不一致或超出容量"
        );
        let mut handles = Vec::with_capacity(b);
        let mut positions = Vec::with_capacity(b);
        let mut flat_rows = Vec::with_capacity(b * flux_models::ple::ROWS_PER_TOKEN);
        let mut mask0 = Vec::with_capacity(b);
        let mut mask1 = Vec::with_capacity(b);
        let mut topk_k = Vec::with_capacity(b);
        let mut dense_row_map = Vec::with_capacity(b);
        let mut dense_count = 0usize;
        let mut any_greedy = false;
        let mut any_topk = false;

        for r in 0..b {
            let s = &sessions[r];
            let pos = s.len();
            ensure!(
                s.pending == 0 && s.pending_tree.is_empty() && pos < self.options.context_length,
                "会话 {r} 超出上下文上限或仍有未提交的验证块"
            );
            handles.push(s.handle);
            positions.push(pos);
            let rows = self
                .storage
                .lookup
                .rows(&s.tokens[pos.saturating_sub(2)..], &[tokens[r]])?;
            flat_rows.extend_from_slice(&rows[0]);
            match outputs[r] {
                Output::Greedy(ids) => {
                    mask0.push(ids[0]);
                    mask1.push(ids[1]);
                    topk_k.push(-1);
                    dense_row_map.push(-1);
                    any_greedy = true;
                }
                Output::TopK { k, mask } => {
                    ensure!((1..=64).contains(&k), "GPU Top-K 超出范围");
                    mask0.push(mask[0]);
                    mask1.push(mask[1]);
                    topk_k.push(k as i32);
                    dense_row_map.push(-1);
                    any_topk = true;
                }
                Output::Last | Output::All => {
                    mask0.push(u32::MAX);
                    mask1.push(u32::MAX);
                    topk_k.push(0);
                    dense_row_map.push(dense_count as i32);
                    dense_count += 1;
                }
                Output::None => {
                    mask0.push(u32::MAX);
                    mask1.push(u32::MAX);
                    topk_k.push(0);
                    dense_row_map.push(-1);
                }
            }
        }

        let ple = self.storage.read_rows(&flat_rows)?.wait()?;
        ensure!(ple.len() == b * BYTES_PER_TOKEN, "批量 PLE 返回的行数有误");

        let mut out_greedy = if any_greedy {
            vec![0u32; b]
        } else {
            Vec::new()
        };
        let mut out_ranked = if any_topk {
            vec![RankedToken::default(); b * 64]
        } else {
            Vec::new()
        };
        let mut out_dense = if dense_count > 0 {
            vec![0f32; dense_count * VOCAB]
        } else {
            Vec::new()
        };
        let mut gpu_seconds = 0.;

        ffi::check(unsafe {
            ffi::nf_forward_batch(
                self.handle,
                handles.as_ptr(),
                positions.as_ptr(),
                tokens.as_ptr(),
                ple.as_ptr(),
                mask0.as_ptr(),
                mask1.as_ptr(),
                topk_k.as_ptr(),
                if out_greedy.is_empty() {
                    ptr::null_mut()
                } else {
                    out_greedy.as_mut_ptr()
                },
                if out_ranked.is_empty() {
                    ptr::null_mut()
                } else {
                    out_ranked.as_mut_ptr()
                },
                if out_dense.is_empty() {
                    ptr::null_mut()
                } else {
                    out_dense.as_mut_ptr()
                },
                dense_row_map.as_ptr(),
                b,
                &mut gpu_seconds,
            )
        })?;

        let mut results = Vec::with_capacity(b);
        let share_seconds = gpu_seconds / b as f64;
        for r in 0..b {
            sessions[r].tokens.push(tokens[r]);
            let fwd = match outputs[r] {
                Output::Greedy(_) => Forward {
                    logits: Vec::new(),
                    ranked: Vec::new(),
                    greedy: vec![out_greedy[r]],
                    gpu_seconds: share_seconds,
                },
                Output::TopK { k, .. } => Forward {
                    logits: Vec::new(),
                    ranked: vec![out_ranked[r * 64..r * 64 + k].to_vec()],
                    greedy: Vec::new(),
                    gpu_seconds: share_seconds,
                },
                Output::Last | Output::All => {
                    let idx = dense_row_map[r] as usize;
                    Forward {
                        logits: vec![out_dense[idx * VOCAB..(idx + 1) * VOCAB].to_vec()],
                        ranked: Vec::new(),
                        greedy: Vec::new(),
                        gpu_seconds: share_seconds,
                    }
                }
                Output::None => Forward {
                    logits: Vec::new(),
                    ranked: Vec::new(),
                    greedy: Vec::new(),
                    gpu_seconds: share_seconds,
                },
            };
            results.push(fwd);
        }
        Ok((results, gpu_seconds))
    }

    fn propose(
        &mut self,
        state: &mut Qwen4Session,
        anchor: u32,
        sampling: &flux_core::Sampling,
        uniforms: &[f32],
        plan: DraftPlan,
    ) -> Result<Proposal> {
        ensure!(
            plan.depth > 0
                && plan.depth < self.draft_width()
                && plan.depth <= uniforms.len()
                && !state.tokens.is_empty()
                && state.pending == 0
                && state.pending_tree.is_empty()
                && state.len() + plan.depth <= self.options.context_length
                && (anchor as usize) < VOCAB,
            "MTP 预测超出范围"
        );
        let mut tokens = vec![0; plan.depth];
        let mut parents = vec![0u8; plan.depth];
        let k = match (sampling.temperature, sampling.top_k) {
            (0., _) => 0,
            (_, 0) => 32,
            (_, limit) => limit.min(64),
        };
        let mut candidates = vec![RankedToken::default(); k * plan.depth];
        let mut count = 0;
        let mut gpu_seconds = 0.;
        ffi::check(unsafe {
            ffi::nf_propose(
                self.handle,
                state.handle,
                state.len(),
                state.tokens.as_ptr(),
                anchor,
                plan.depth,
                plan.high_acceptance,
                sampling.temperature,
                sampling.top_p,
                k,
                uniforms.as_ptr(),
                candidates.as_mut_ptr(),
                tokens.as_mut_ptr(),
                parents.as_mut_ptr(),
                &mut count,
                &mut gpu_seconds,
            )
        })?;
        tokens.truncate(count);
        parents.truncate(count);
        let branching = k > 0
            && parents
                .iter()
                .enumerate()
                .any(|(i, &p)| usize::from(p) != i);
        let parents = if branching { parents } else { Vec::new() };
        let distributions = if k == 0 {
            tokens.iter().map(|&t| vec![(t, 1.)]).collect()
        } else {
            candidates
                .chunks_exact(k)
                .take(count)
                .map(|row| {
                    row.iter()
                        .filter(|p| p.score > 0.)
                        .map(|p| (p.id, p.score))
                        .collect()
                })
                .collect()
        };
        Ok(Proposal {
            tokens,
            parents,
            distributions,
            gpu_seconds,
        })
    }

    fn verify_tree(
        &mut self,
        state: &mut Qwen4Session,
        tokens: &[u32],
        parents: &[u8],
        output: Output,
    ) -> Result<Forward> {
        let pos = state.len();
        let n = tokens.len();
        ensure!(
            self.draft_width() > 1
                && state.pending == 0
                && state.pending_tree.is_empty()
                && n > 0
                && n <= self.draft_width()
                && parents.len() == n
                && parents[0] == 0,
            "草稿树验证参数超出范围或仍有待提交的验证块"
        );
        let output = match output {
            Output::Last => Output::All,
            Output::None => bail!("验证需要输出"),
            head => head,
        };
        let ple = self
            .storage
            .prefetch_tree(&state.tokens[pos.saturating_sub(2)..], tokens, parents)?
            .wait()?;
        ensure!(ple.len() == n * BYTES_PER_TOKEN, "PLE 树返回的行数有误");
        let mut greedy = vec![];
        let mut flat = vec![];
        let mut selections = Vec::new();
        let (mask, k) = match output {
            Output::Greedy(ids) => {
                greedy.resize(n, 0);
                (ids, 0)
            }
            Output::TopK { k, mask } => {
                ensure!((1..=64).contains(&k), "GPU Top-K 超出范围");
                selections.resize(n * k, RankedToken::default());
                (mask, k)
            }
            _ => {
                flat.resize(n * VOCAB, 0f32);
                ([u32::MAX; 2], 0)
            }
        };
        let mut gpu_seconds = 0.;
        ffi::check(unsafe {
            ffi::nf_forward_tree(
                self.handle,
                state.handle,
                pos,
                tokens.as_ptr(),
                parents.as_ptr(),
                ple.as_ptr(),
                n,
                if flat.is_empty() {
                    ptr::null_mut()
                } else {
                    flat.as_mut_ptr()
                },
                if greedy.is_empty() {
                    ptr::null_mut()
                } else {
                    greedy.as_mut_ptr()
                },
                mask[0],
                mask[1],
                selections.as_mut_ptr(),
                k,
                &mut gpu_seconds,
            )
        })?;
        state.pending_tree.clear();
        state.pending_tree.extend_from_slice(tokens);
        let logits = if flat.is_empty() {
            vec![]
        } else {
            flat.as_chunks::<VOCAB>()
                .0
                .iter()
                .map(|row| row.to_vec())
                .collect()
        };
        Ok(Forward {
            logits,
            ranked: selections
                .chunks_exact(k.max(1))
                .map(<[RankedToken]>::to_vec)
                .collect(),
            greedy,
            gpu_seconds,
        })
    }

    fn commit_tree(&mut self, state: &mut Qwen4Session, accepted_path: &[usize]) -> Result<f64> {
        ensure!(
            !state.pending_tree.is_empty()
                && !accepted_path.is_empty()
                && accepted_path.len() <= state.pending_tree.len()
                && accepted_path[0] == 0,
            "无效的树提交路径或缺少待提交的树验证块"
        );
        let mut nodes = Vec::with_capacity(accepted_path.len());
        for &u in accepted_path {
            ensure!(u < state.pending_tree.len(), "树提交节点下标越界");
            nodes.push(u as u8);
        }
        let mut seconds = 0.;
        ffi::check(unsafe {
            ffi::nf_commit_tree(
                self.handle,
                state.handle,
                state.len(),
                nodes.as_ptr(),
                nodes.len(),
                &mut seconds,
            )
        })?;
        for &u in accepted_path {
            let token = state.pending_tree[u];
            state.tokens.push(token);
        }
        state.pending_tree.clear();
        Ok(seconds)
    }

    fn verify(
        &mut self,
        state: &mut Qwen4Session,
        tokens: &[u32],
        output: Output,
    ) -> Result<Forward> {
        ensure!(
            self.draft_width() > 1 && tokens.len() <= self.draft_width(),
            "MTP 验证宽度超出范围"
        );
        self.run(
            state,
            tokens,
            match output {
                Output::Last => Output::All,
                Output::None => bail!("验证需要输出"),
                head => head,
            },
            true,
            None,
        )
    }

    fn commit(&mut self, state: &mut Qwen4Session, accepted: usize) -> Result<f64> {
        ensure!(
            (1..=state.pending).contains(&accepted),
            "接受长度超出验证块"
        );
        let mut seconds = 0.;
        if accepted < state.pending {
            ffi::check(unsafe {
                ffi::nf_commit(self.handle, state.handle, accepted, &mut seconds)
            })?;
            state
                .tokens
                .truncate(state.len() - state.pending + accepted);
        }
        state.pending = 0;
        Ok(seconds)
    }
}

pub enum Model {
    Qwen4(Box<Qwen4Model>),
    Standard(Box<standard::StandardModel>),
}

impl Model {
    pub fn load(root: &Path, options: Options) -> Result<Self> {
        let requested = options.decode;
        let (architecture, options) = crate::BACKEND.prepare(root, options)?;
        match architecture {
            Architecture::Qwen4Moe => Ok(Self::Qwen4(Box::new(Qwen4Model::load(root, options)?))),
            Architecture::Llama
            | Architecture::Qwen2
            | Architecture::Qwen3
            | Architecture::Qwen3Moe
            | Architecture::Qwen35 => Ok(Self::Standard(Box::new(standard::StandardModel::load(
                root, options, requested,
            )?))),
        }
    }

    pub fn options(&self) -> &Options {
        match self {
            Self::Qwen4(m) => &m.options,
            Self::Standard(m) => m.options(),
        }
    }

    pub fn info(&self) -> DeviceInfo {
        match self {
            Self::Qwen4(m) => m.info(),
            Self::Standard(m) => m.info(),
        }
    }

    pub fn ple_stats(&self) -> PleStats {
        match self {
            Self::Qwen4(m) => m.storage.stats(),
            Self::Standard(_) => PleStats::default(),
        }
    }

    pub fn resident_expert_layers(&self) -> Option<usize> {
        match self {
            Self::Qwen4(_) => Some(LAYERS),
            Self::Standard(_) => None,
        }
    }

    pub fn vision_config(&self) -> Option<&VisionConfig> {
        match self {
            Self::Qwen4(m) => m.vision.as_ref().map(|v| &v.config),
            Self::Standard(_) => None,
        }
    }

    pub fn draft_width(&self) -> usize {
        match self {
            Self::Qwen4(m) => m.draft_width(),
            Self::Standard(m) => m.draft_width(),
        }
    }

    pub fn max_batch(&self) -> usize {
        match self {
            Self::Qwen4(m) => m.max_batch(),
            Self::Standard(m) => m.max_batch(),
        }
    }

    /// Device allocation for an empty session, before KV pages or lazy verification buffers.
    pub fn session_base_bytes(&self) -> usize {
        match self {
            Self::Qwen4(m) => unsafe { ffi::nf_session_base_bytes(m.handle) },
            Self::Standard(m) => m.session_base_bytes(),
        }
    }

    pub fn supports_batched_mtp(&self) -> bool {
        self.max_spec_batch() > 1
    }

    pub fn max_spec_batch(&self) -> usize {
        match self {
            Self::Qwen4(m) => unsafe { ffi::nf_max_spec_batch(m.handle) },
            Self::Standard(_) => 0,
        }
    }

    /// 批内 1 步无损贪心 MTP 投机解码：单次并行草拟 + 并行双词验证 + 零重放提交。
    pub fn speculate_batch_greedy(
        &mut self,
        sessions: &mut [&mut Session],
        anchors: &[u32],
        masks: &[[u32; 2]],
        allow_two: &[bool],
    ) -> Result<flux_models::execution::SpecBatchStep> {
        let max_spec_batch = self.max_spec_batch();
        let Self::Qwen4(m) = self else {
            bail!("当前架构不支持批内 MTP 投机解码");
        };
        let b = sessions.len();
        ensure!(
            (1..=max_spec_batch).contains(&b)
                && anchors.len() == b
                && masks.len() == b
                && allow_two.len() == b,
            "批内 MTP 参数超出范围"
        );
        let mut q_sessions = Vec::with_capacity(b);
        for s in sessions.iter_mut() {
            match s {
                Session::Qwen4(qs) => q_sessions.push(qs),
                _ => bail!("批内 MTP 会话架构不匹配"),
            }
        }
        let mut handles = Vec::with_capacity(b);
        let mut positions = Vec::with_capacity(b);
        let mut mask0 = Vec::with_capacity(b);
        let mut mask1 = Vec::with_capacity(b);
        for r in 0..b {
            let s = &q_sessions[r];
            let pos = s.len();
            ensure!(
                pos > 0
                    && s.pending == 0
                    && s.pending_tree.is_empty()
                    && pos + 2 <= m.options.context_length,
                "会话 {r} 状态不满足批内 MTP 投机条件"
            );
            handles.push(s.handle);
            positions.push(pos);
            mask0.push(masks[r][0]);
            mask1.push(masks[r][1]);
        }

        let mut drafts = vec![0u32; b];
        let mut draft_secs = 0.0;
        ffi::check(unsafe {
            ffi::nf_propose_batch_one(
                m.handle,
                handles.as_ptr(),
                positions.as_ptr(),
                anchors.as_ptr(),
                mask0.as_ptr(),
                mask1.as_ptr(),
                drafts.as_mut_ptr(),
                b,
                &mut draft_secs,
            )
        })?;

        let mut pair_tokens = Vec::with_capacity(b * 2);
        let mut flat_rows = Vec::with_capacity(b * 2 * flux_models::ple::ROWS_PER_TOKEN);
        for r in 0..b {
            let s = &q_sessions[r];
            let pos = positions[r];
            let pair = [anchors[r], drafts[r]];
            pair_tokens.extend_from_slice(&pair);
            let rows = m
                .storage
                .lookup
                .rows(&s.tokens[pos.saturating_sub(2)..], &pair)?;
            flat_rows.extend_from_slice(&rows[0]);
            flat_rows.extend_from_slice(&rows[1]);
        }
        let ple = m.storage.read_rows(&flat_rows)?.wait()?;
        ensure!(
            ple.len() == b * 2 * BYTES_PER_TOKEN,
            "批内投机 PLE 行数有误"
        );

        let mut greedy = vec![0u32; b * 2];
        let mut verify_secs = 0.0;
        ffi::check(unsafe {
            ffi::nf_verify_batch_pair(
                m.handle,
                handles.as_ptr(),
                positions.as_ptr(),
                pair_tokens.as_ptr(),
                ple.as_ptr(),
                mask0.as_ptr(),
                mask1.as_ptr(),
                greedy.as_mut_ptr(),
                b,
                &mut verify_secs,
            )
        })?;

        let mut accepted = Vec::with_capacity(b);
        for r in 0..b {
            let w0 = greedy[r * 2];
            if allow_two[r] && w0 == drafts[r] {
                accepted.push(2i32);
            } else {
                accepted.push(1i32);
            }
        }
        let mut commit_secs = 0.0;
        ffi::check(unsafe {
            ffi::nf_commit_batch_pair(
                m.handle,
                handles.as_ptr(),
                accepted.as_ptr(),
                b,
                &mut commit_secs,
            )
        })?;

        let total_secs = draft_secs + verify_secs + commit_secs;
        let share = total_secs / b as f64;
        let mut out = Vec::with_capacity(b);
        for r in 0..b {
            q_sessions[r].tokens.push(anchors[r]);
            if accepted[r] == 2 {
                q_sessions[r].tokens.push(drafts[r]);
                out.push((
                    Some(drafts[r]),
                    Forward {
                        logits: Vec::new(),
                        ranked: Vec::new(),
                        greedy: vec![greedy[r * 2 + 1]],
                        gpu_seconds: share,
                    },
                ));
            } else {
                out.push((
                    None,
                    Forward {
                        logits: Vec::new(),
                        ranked: Vec::new(),
                        greedy: vec![greedy[r * 2]],
                        gpu_seconds: share,
                    },
                ));
            }
        }
        Ok((out, total_secs))
    }

    pub fn page_tokens(&self) -> usize {
        match self {
            Self::Qwen4(_) => unsafe { ffi::nf_page_tokens() },
            Self::Standard(m) => m.page_tokens(),
        }
    }

    pub fn kv_page_bytes(&self) -> usize {
        match self {
            Self::Qwen4(m) => unsafe { ffi::nf_page_bytes(m.handle) },
            Self::Standard(m) => m.kv_page_bytes(),
        }
    }

    pub fn new_session(&self) -> Result<Session> {
        match self {
            Self::Qwen4(m) => Ok(Session::Qwen4(m.new_session()?)),
            Self::Standard(m) => Ok(Session::Standard(m.new_session()?)),
        }
    }

    pub fn fork(&self, source: &Session) -> Result<Session> {
        match (self, source) {
            (Self::Qwen4(m), Session::Qwen4(s)) => Ok(Session::Qwen4(m.fork(s)?)),
            (Self::Standard(m), Session::Standard(s)) => Ok(Session::Standard(m.fork(s)?)),
            _ => bail!("会话与模型架构不一致"),
        }
    }

    pub fn prefill(
        &mut self,
        state: &mut Session,
        tokens: &[u32],
        end: usize,
        output: Output,
    ) -> Result<Forward> {
        ensure!(
            state.len() < end && end <= tokens.len(),
            "预填充范围超出提示长度"
        );
        self.forward(state, &tokens[state.len()..end], output)
    }

    pub fn forward(
        &mut self,
        state: &mut Session,
        tokens: &[u32],
        output: Output,
    ) -> Result<Forward> {
        match (self, state) {
            (Self::Qwen4(m), Session::Qwen4(s)) => m.run(s, tokens, output, false, None),
            (Self::Standard(m), Session::Standard(s)) => m.forward(s, tokens, output),
            _ => bail!("会话与模型架构不一致"),
        }
    }

    pub fn forward_batch(
        &mut self,
        sessions: &mut [&mut Session],
        tokens: &[u32],
        outputs: &[Output],
    ) -> Result<(Vec<Forward>, f64)> {
        match self {
            Self::Qwen4(m) => {
                let mut q_sessions = Vec::with_capacity(sessions.len());
                for s in sessions.iter_mut() {
                    match s {
                        Session::Qwen4(qs) => q_sessions.push(qs),
                        _ => bail!("并发批次包含架构不匹配的会话"),
                    }
                }
                m.forward_batch(&mut q_sessions, tokens, outputs)
            }
            Self::Standard(m) => {
                let mut s_sessions = Vec::with_capacity(sessions.len());
                for s in sessions.iter_mut() {
                    match s {
                        Session::Standard(ss) => s_sessions.push(ss),
                        _ => bail!("并发批次包含架构不匹配的会话"),
                    }
                }
                m.forward_batch(&mut s_sessions, tokens, outputs)
            }
        }
    }

    pub fn propose(
        &mut self,
        state: &mut Session,
        anchor: u32,
        sampling: &flux_core::Sampling,
        uniforms: &[f32],
        plan: impl Into<DraftPlan>,
    ) -> Result<Proposal> {
        match (self, state) {
            (Self::Qwen4(m), Session::Qwen4(s)) => {
                m.propose(s, anchor, sampling, uniforms, plan.into())
            }
            (Self::Standard(m), Session::Standard(s)) => {
                m.propose(s, anchor, sampling, uniforms, plan.into())
            }
            _ => bail!("当前架构没有内置 MTP 草稿预测头"),
        }
    }

    pub fn verify_tree(
        &mut self,
        state: &mut Session,
        tokens: &[u32],
        parents: &[u8],
        output: Output,
    ) -> Result<Forward> {
        match (self, state) {
            (Self::Qwen4(m), Session::Qwen4(s)) => m.verify_tree(s, tokens, parents, output),
            _ => bail!("当前架构不支持草稿树验证"),
        }
    }

    pub fn commit_tree(&mut self, state: &mut Session, accepted_path: &[usize]) -> Result<f64> {
        match (self, state) {
            (Self::Qwen4(m), Session::Qwen4(s)) => m.commit_tree(s, accepted_path),
            _ => bail!("当前架构不支持草稿树提交"),
        }
    }

    pub fn verify(
        &mut self,
        state: &mut Session,
        tokens: &[u32],
        output: Output,
    ) -> Result<Forward> {
        match (self, state) {
            (Self::Qwen4(m), Session::Qwen4(s)) => m.verify(s, tokens, output),
            (Self::Standard(m), Session::Standard(s)) => m.verify(s, tokens, output),
            _ => bail!("当前架构不支持推测验证"),
        }
    }

    pub fn commit(&mut self, state: &mut Session, accepted: usize) -> Result<f64> {
        match (self, state) {
            (Self::Qwen4(m), Session::Qwen4(s)) => m.commit(s, accepted),
            (Self::Standard(m), Session::Standard(s)) => m.commit(s, accepted),
            _ => bail!("当前架构不支持推测提交"),
        }
    }

    #[cfg(test)]
    pub(crate) fn run_with_routes(
        &mut self,
        state: &mut Session,
        tokens: &[u32],
        output: Output,
        routes: &mut [u32],
    ) -> Result<Forward> {
        match (self, state) {
            (Self::Qwen4(m), Session::Qwen4(s)) => m.run(s, tokens, output, false, Some(routes)),
            _ => bail!("路由跟踪仅用于 Qwen4 MoE"),
        }
    }
}
