#![cfg(target_os = "linux")]

mod ffi;
#[cfg(test)]
mod tests;
mod vision;

use std::ffi::{CStr, CString, c_void};
use std::path::Path;
use std::ptr;

use anyhow::{Context, Result, bail, ensure};
use flux_models::execution::RankedToken;
use flux_models::{
    Architecture, ModelInfo,
    ple::{BYTES_PER_TOKEN, PleMode, PleStats, PleStore},
    qwen4::{LAYERS, Model as Checkpoint, TOP_K, VOCAB},
    vision::VisionConfig,
};
use safetensors::Dtype;

pub use flux_models::execution::{
    DecodeMode, DraftPlan, Forward, KvFormat, Options, Output, Proposal,
};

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

    pub fn headroom(&self) -> usize {
        // 留出一个 CUDA 上下文和临时分配的空间。
        self.free.saturating_sub(1 << 30)
    }
}

pub struct DeviceInfo {
    pub name: String,
    pub recommended_bytes: u64,
    pub max_buffer_bytes: usize,
    pub allocated_bytes: usize,
}

pub struct Gpu(DeviceInfo);

impl Gpu {
    pub fn new() -> Result<Self> {
        let mut name = [0; 256];
        ffi::check(unsafe { ffi::nf_device(name.as_mut_ptr(), name.len()) })?;
        let memory = Memory::read()?;
        Ok(Self(DeviceInfo {
            name: unsafe { CStr::from_ptr(name.as_ptr()) }
                .to_str()?
                .to_owned(),
            recommended_bytes: memory.total.saturating_sub(1 << 30) as u64,
            max_buffer_bytes: memory.total,
            allocated_bytes: 0,
        }))
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.0
    }
}

pub struct Session {
    handle: *mut c_void,
    tokens: Vec<u32>,
    pending: usize,
    pending_tree: Vec<u32>,
}

impl Session {
    pub fn len(&self) -> usize {
        self.tokens.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
    pub fn private_bytes(&self) -> usize {
        (unsafe { ffi::nf_private_bytes(self.handle) }) + self.tokens.capacity() * size_of::<u32>()
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        unsafe { ffi::nf_free_session(self.handle) }
    }
}

pub struct Model {
    handle: *mut c_void,
    options: Options,
    storage: PleStore,
    device: Gpu,
    vision: Option<vision::Vision>,
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { ffi::nf_free_model(self.handle) }
    }
}

impl Model {
    pub fn load(root: &Path, options: Options) -> Result<Self> {
        let info = ModelInfo::open(root)?;
        ensure!(
            info.architecture == Architecture::Qwen4Moe,
            "CUDA 后端需要 Qwen4 MoE 架构"
        );
        let mut options = options.resolve(root, &info)?;
        ensure!(
            options.decode == DecodeMode::Mtp || options.decode == DecodeMode::Plain,
            "CUDA 后端支持 plain 和内置 MTP"
        );
        ensure!(
            options.ple_mode == PleMode::Mmap && options.kv == KvFormat::Bf16,
            "CUDA 后端使用 mmap PLE 和 BF16 KV"
        );
        // 每批的 QSA 分数矩阵按上下文容量分配。
        options.chunk_size = options.chunk_size.min(1024);
        let mtp = options.decode == DecodeMode::Mtp;
        let weights = Checkpoint::open(root)?;
        ensure!(weights.mlx(), "CUDA 后端需要 MLX affine 量化权重");
        let storage = weights.ple_store(options.ple_mode, options.ple_cache_bytes)?;
        let device = Gpu::new()?;
        let mut handle = ptr::null_mut();
        ffi::check(unsafe {
            ffi::nf_create(&mut handle, options.context_length, options.chunk_size, mtp)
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

    fn upload(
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

    pub fn options(&self) -> &Options {
        &self.options
    }
    pub fn info(&self) -> DeviceInfo {
        let gpu = self.device.info();
        DeviceInfo {
            name: gpu.name.clone(),
            recommended_bytes: gpu.recommended_bytes,
            max_buffer_bytes: gpu.max_buffer_bytes,
            allocated_bytes: unsafe { ffi::nf_allocated_bytes() },
        }
    }
    pub fn ple_stats(&self) -> PleStats {
        self.storage.stats()
    }
    pub fn resident_expert_layers(&self) -> Option<usize> {
        Some(LAYERS)
    }
    pub fn vision_config(&self) -> Option<&VisionConfig> {
        self.vision.as_ref().map(|v| &v.config)
    }
    pub fn draft_width(&self) -> usize {
        if self.options.decode == DecodeMode::Mtp {
            8
        } else {
            1
        }
    }
    pub fn page_tokens(&self) -> usize {
        unsafe { ffi::nf_page_tokens() }
    }
    pub fn kv_page_bytes(&self) -> usize {
        unsafe { ffi::nf_page_bytes(self.handle) }
    }
    pub fn new_session(&self) -> Result<Session> {
        let mut handle = ptr::null_mut();
        ffi::check(unsafe { ffi::nf_session(self.handle, ptr::null(), &mut handle) })?;
        Ok(Session {
            handle,
            tokens: vec![],
            pending: 0,
            pending_tree: vec![],
        })
    }

    pub fn fork(&self, source: &Session) -> Result<Session> {
        ensure!(
            source.pending == 0 && source.pending_tree.is_empty(),
            "请先提交验证块"
        );
        let mut handle = ptr::null_mut();
        ffi::check(unsafe { ffi::nf_session(self.handle, source.handle, &mut handle) })?;
        Ok(Session {
            handle,
            tokens: source.tokens.clone(),
            pending: 0,
            pending_tree: vec![],
        })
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
        self.run(state, tokens, output, false, None)
    }

    fn run(
        &mut self,
        state: &mut Session,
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
            Output::TopK { .. } if !verify => 1,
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
        // 输入、路由和结果均由 Rust 持有，GPU 工作在本次调用内同步完成。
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
            flat.chunks_exact(VOCAB).map(<[f32]>::to_vec).collect()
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

    pub fn propose(
        &mut self,
        state: &mut Session,
        anchor: u32,
        sampling: &flux_core::Sampling,
        uniforms: &[f32],
        plan: impl Into<DraftPlan>,
    ) -> Result<Proposal> {
        let plan = plan.into();
        ensure!(
            plan.depth > 0
                && plan.depth < self.draft_width()
                && plan.depth <= uniforms.len()
                && !state.is_empty()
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

    pub fn verify_tree(
        &mut self,
        state: &mut Session,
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
            flat.chunks_exact(VOCAB).map(<[f32]>::to_vec).collect()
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

    pub fn commit_tree(&mut self, state: &mut Session, accepted_path: &[usize]) -> Result<f64> {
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

    pub fn verify(
        &mut self,
        state: &mut Session,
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

    pub fn commit(&mut self, state: &mut Session, accepted: usize) -> Result<f64> {
        ensure!(
            (1..=state.pending).contains(&accepted),
            "接受长度超出验证块"
        );
        let mut seconds = 0.;
        if accepted < state.pending {
            // 整块接受时，state->recurrent 已为最终状态（零提交开销）；部分接受时从单份初态备份 L2 重放。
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
