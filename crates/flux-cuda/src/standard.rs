use std::ffi::{CString, c_void};
use std::path::Path;
use std::ptr;

use anyhow::{Context, Result, bail, ensure};
use flux_models::execution::{
    DecodeMode, DraftPlan, Forward, KvFormat, Options, Output, Proposal, RankedToken,
};
use flux_models::gguf::{GgufFile, resolve_gguf_path};
use flux_models::standard::{Checkpoint, QuantFormat};
use safetensors::Dtype;

use crate::{DeviceInfo, Gpu, ffi};

pub struct StandardSession {
    pub(super) handle: *mut c_void,
    pub(super) tokens: Vec<u32>,
    pub(super) pending: usize,
}

impl StandardSession {
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn private_bytes(&self) -> usize {
        (unsafe { ffi::nf_std_private_bytes(self.handle) })
            + self.tokens.capacity() * size_of::<u32>()
    }
}

impl Drop for StandardSession {
    fn drop(&mut self) {
        unsafe { ffi::nf_std_free_session(self.handle) }
    }
}

pub struct StandardModel {
    handle: *mut c_void,
    options: Options,
    vocab: usize,
    has_mtp: bool,
    fixed_greedy_mtp: bool,
    device: Gpu,
}

impl Drop for StandardModel {
    fn drop(&mut self) {
        unsafe { ffi::nf_std_free_model(self.handle) }
    }
}

fn experiment(name: &str) -> Result<bool> {
    match std::env::var_os(name).as_deref() {
        None => Ok(false),
        Some(value) if value == "0" => Ok(false),
        Some(value) if value == "1" => Ok(true),
        _ => bail!("{name} 仅支持 0 或 1"),
    }
}

impl StandardModel {
    pub fn load(root: &Path, mut options: Options, requested: DecodeMode) -> Result<Self> {
        let gguf = match resolve_gguf_path(root) {
            Some(path) => Some(GgufFile::open(&path)?),
            None => None,
        };
        let safetensors = if gguf.is_none() {
            Some(Checkpoint::open(root)?)
        } else {
            None
        };
        let cfg = match (&gguf, &safetensors) {
            (Some(g), _) => &g.config,
            (None, Some(s)) => &s.config,
            _ => unreachable!(),
        };
        options.check_standard_mtp(requested, cfg.has_mtp)?;
        options.chunk_size = options.chunk_size.min(4096);
        let (quant_kind, quant_group, quant_sym, quant_auto_round, fp8_block_n, fp8_block_k) =
            match cfg.quant {
                QuantFormat::Dense => (0, 0, 0, 0, 0, 0),
                QuantFormat::MlxAffine { group_size, .. } => (1, group_size as i32, 0, 0, 0, 0),
                QuantFormat::Awq { group_size, .. } => (2, group_size as i32, 0, 0, 0, 0),
                QuantFormat::Gptq {
                    group_size,
                    sym,
                    auto_round,
                    ..
                } => (
                    3,
                    group_size as i32,
                    i32::from(sym),
                    i32::from(auto_round),
                    0,
                    0,
                ),
                QuantFormat::Fp8 { block_n, block_k } => {
                    (4, 64, 0, 0, block_n as i32, block_k as i32)
                }
                QuantFormat::NvFp4 => (5, 16, 0, 0, 0, 0),
                QuantFormat::Gguf => (6, 32, 0, 0, 0, 0),
                QuantFormat::MxFp4 => (7, 32, 0, 0, 0, 0),
            };
        let mut layer_is_moe = [0u8; 128];
        for (i, &is_moe) in cfg.layer_is_moe.iter().enumerate() {
            layer_is_moe[i] = u8::from(is_moe);
        }
        let mut layer_is_linear = [0u8; 128];
        for (i, &is_lin) in cfg.layer_is_linear.iter().enumerate() {
            layer_is_linear[i] = u8::from(is_lin);
        }
        let has_mtp = cfg.has_mtp && options.decode == DecodeMode::Mtp;
        let nvfp4 = cfg.quant == QuantFormat::NvFp4;
        let tune_lt = nvfp4 && experiment("NFLUX_NVFP4_LT_TUNE")?;
        let fixed_greedy_mtp =
            nvfp4 && has_mtp && cfg.num_experts == 0 && experiment("NFLUX_NVFP4_MTP_FIXED5")?;
        let rs = cfg.rope_scaling.clone().unwrap_or_default();
        let ffi_cfg = ffi::StdConfigFfi {
            hidden: cfg.hidden_size as i32,
            intermediate: cfg.intermediate_size as i32,
            layers: cfg.num_hidden_layers as i32,
            vocab: cfg.vocab_size as i32,
            q_heads: cfg.num_attention_heads as i32,
            kv_heads: cfg.num_key_value_heads as i32,
            head_dim: cfg.head_dim as i32,
            rotary_dim: cfg.rotary_dim() as i32,
            num_experts: cfg.num_experts as i32,
            top_k: cfg.num_experts_per_tok as i32,
            moe_intermediate: cfg.moe_intermediate_size as i32,
            norm_topk_prob: i32::from(cfg.norm_topk_prob),
            has_qk_norm: i32::from(cfg.has_qk_norm),
            has_qkv_bias: i32::from(cfg.has_qkv_bias),
            tie_embeddings: i32::from(cfg.tie_word_embeddings),
            zero_centered_rms: i32::from(cfg.zero_centered_rms),
            attn_output_gate: i32::from(cfg.attn_output_gate),
            num_full_layers: cfg.num_full_attn_layers() as i32,
            num_linear_layers: cfg.num_linear_layers() as i32,
            lin_k_heads: cfg.linear_num_key_heads as i32,
            lin_v_heads: cfg.linear_num_value_heads as i32,
            lin_head_dim: cfg.linear_key_head_dim as i32,
            lin_conv_kernel: cfg.linear_conv_kernel_dim as i32,
            has_mtp: i32::from(has_mtp),
            nvfp4_lt_tune: i32::from(tune_lt),
            fixed_greedy_mtp: i32::from(fixed_greedy_mtp),
            quant_kind,
            quant_group,
            quant_sym,
            quant_auto_round,
            fp8_block_n,
            fp8_block_k,
            fp8_kv: i32::from(options.kv == KvFormat::Fp8),
            rms_eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            rope_factor: rs.factor,
            rope_low_freq: rs.low_freq_factor,
            rope_high_freq: rs.high_freq_factor,
            rope_orig_max: rs.original_max_position_embeddings as i32,
            layer_is_moe,
            layer_is_linear,
        };
        let device = Gpu::new()?;
        let mut handle = ptr::null_mut();
        ffi::check(unsafe {
            ffi::nf_std_create(
                &mut handle,
                &ffi_cfg,
                options.context_length,
                options.chunk_size,
                &device.caps,
            )
        })?;
        let model = Self {
            handle,
            options,
            vocab: cfg.vocab_size,
            has_mtp,
            fixed_greedy_mtp,
            device,
        };
        if let Some(g) = &gguf {
            Self::upload_gguf(handle, g)?;
        } else if let Some(s) = &safetensors {
            Self::upload(handle, s, has_mtp)?;
        }
        ffi::check(unsafe { ffi::nf_std_build(handle) })?;
        Ok(model)
    }

    fn upload_gguf(handle: *mut c_void, gguf: &GgufFile) -> Result<()> {
        let mut items: Vec<_> = gguf.tensors.iter().collect();
        items.sort_unstable_by_key(|(_, t)| t.offset);
        for (name, t) in items {
            let element = t.ggml_type.element_code()?;
            let data = gguf.data(t);
            let key = CString::new(name.as_str())?;
            ffi::check(unsafe {
                ffi::nf_std_weight(
                    handle,
                    key.as_ptr(),
                    data.as_ptr(),
                    data.len(),
                    element,
                    t.shape.as_ptr(),
                    t.shape.len(),
                )
            })
            .with_context(|| format!("加载 GGUF CUDA 权重 {name}"))?;
        }
        Ok(())
    }

    fn upload(handle: *mut c_void, weights: &Checkpoint, load_mtp: bool) -> Result<()> {
        let mut items: Vec<_> = weights.tensors.iter().collect();
        items.sort_unstable_by_key(|(_, t)| (t.shard, t.offset));
        for (name, t) in items {
            if name.contains("rotary_emb")
                || name.starts_with("visual.")
                || name.starts_with("model.visual.")
                || name.starts_with("vision_tower.")
                || (!load_mtp && name.starts_with("mtp."))
                || name.ends_with(".input_scale")
                || name.ends_with(".k_scale")
                || name.ends_with(".v_scale")
                || name.ends_with(".activation_scale")
            {
                continue;
            }
            let element = match t.dtype {
                Dtype::BF16 => 2,
                Dtype::U32 => 4,
                Dtype::F16 => 12,
                Dtype::F32 => 14,
                Dtype::I32 => 15,
                Dtype::F8_E4M3 => 18,
                Dtype::U8 => 19,
                other => bail!("Standard CUDA 暂不支持 {name} 的 {other:?} 权重类型"),
            };
            let data = weights.data(t);
            let key = CString::new(name.as_str())?;
            ffi::check(unsafe {
                ffi::nf_std_weight(
                    handle,
                    key.as_ptr(),
                    data.as_ptr(),
                    data.len(),
                    element,
                    t.shape.as_ptr(),
                    t.shape.len(),
                )
            })
            .with_context(|| format!("加载 Standard CUDA 权重 {name}"))?;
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

    pub fn fixed_greedy_mtp_depth(&self) -> Option<usize> {
        self.fixed_greedy_mtp.then_some(5)
    }

    pub fn draft_width(&self) -> usize {
        if self.has_mtp { 8 } else { 1 }
    }

    pub fn max_batch(&self) -> usize {
        self.options.chunk_size.clamp(1, 256)
    }

    pub fn page_tokens(&self) -> usize {
        unsafe { ffi::nf_std_page_tokens() }
    }

    pub(super) fn session_base_bytes(&self) -> usize {
        unsafe { ffi::nf_std_session_base_bytes(self.handle) }
    }

    pub fn kv_page_bytes(&self) -> usize {
        unsafe { ffi::nf_std_page_bytes(self.handle) }
    }

    pub fn new_session(&self) -> Result<StandardSession> {
        let mut handle = ptr::null_mut();
        ffi::check(unsafe { ffi::nf_std_session(self.handle, ptr::null(), &mut handle) })?;
        Ok(StandardSession {
            handle,
            tokens: Vec::new(),
            pending: 0,
        })
    }

    pub fn fork(&self, source: &StandardSession) -> Result<StandardSession> {
        ensure!(source.pending == 0, "请先提交验证块");
        let mut handle = ptr::null_mut();
        ffi::check(unsafe { ffi::nf_std_session(self.handle, source.handle, &mut handle) })?;
        Ok(StandardSession {
            handle,
            tokens: source.tokens.clone(),
            pending: 0,
        })
    }

    pub fn forward(
        &mut self,
        state: &mut StandardSession,
        tokens: &[u32],
        output: Output,
    ) -> Result<Forward> {
        self.run(state, tokens, output, false)
    }

    pub fn verify(
        &mut self,
        state: &mut StandardSession,
        tokens: &[u32],
        output: Output,
    ) -> Result<Forward> {
        ensure!(
            self.draft_width() > 1 && tokens.len() <= self.draft_width(),
            "Standard MTP 验证宽度超出范围"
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
        )
    }

    pub fn commit(&mut self, state: &mut StandardSession, accepted: usize) -> Result<f64> {
        ensure!(
            (1..=state.pending).contains(&accepted),
            "接受长度超出验证块"
        );
        let mut seconds = 0.0;
        ffi::check(unsafe {
            ffi::nf_std_commit(self.handle, state.handle, accepted, &mut seconds)
        })?;
        if accepted < state.pending {
            state
                .tokens
                .truncate(state.len() - state.pending + accepted);
        }
        state.pending = 0;
        Ok(seconds)
    }

    pub fn propose(
        &mut self,
        state: &mut StandardSession,
        anchor: u32,
        sampling: &flux_core::Sampling,
        uniforms: &[f32],
        plan: DraftPlan,
    ) -> Result<Proposal> {
        ensure!(
            self.has_mtp
                && plan.depth > 0
                && plan.depth < self.draft_width()
                && plan.depth <= uniforms.len()
                && !state.tokens.is_empty()
                && state.pending == 0
                && state.len() + plan.depth <= self.options.context_length
                && (anchor as usize) < self.vocab,
            "Standard MTP 预测超出范围"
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
            ffi::nf_std_propose(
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
            parents: Vec::new(),
            distributions,
            gpu_seconds,
        })
    }

    fn run(
        &mut self,
        state: &mut StandardSession,
        tokens: &[u32],
        output: Output,
        verify: bool,
    ) -> Result<Forward> {
        let pos = state.len();
        let n = tokens.len();
        ensure!(
            state.pending == 0
                && n > 0
                && n <= self.options.chunk_size.max(256)
                && pos + n <= self.options.context_length,
            "Standard CUDA 批次超出上下文或工作区容量"
        );
        let rows = match output {
            Output::None => 0,
            Output::Last => 1,
            Output::TopK { .. } | Output::Greedy(_) if !verify => 1,
            _ => n,
        };
        let mut greedy = Vec::new();
        let mut flat = Vec::new();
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
            Output::Last | Output::All => {
                flat.resize(rows * self.vocab, 0f32);
                ([u32::MAX; 2], 0)
            }
            Output::None => ([u32::MAX; 2], 0),
        };
        let mut gpu_seconds = 0.0;
        ffi::check(unsafe {
            ffi::nf_std_forward(
                self.handle,
                state.handle,
                pos,
                tokens.as_ptr(),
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
            flat.chunks_exact(self.vocab).map(<[f32]>::to_vec).collect()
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

    pub fn forward_batch(
        &mut self,
        sessions: &mut [&mut StandardSession],
        tokens: &[u32],
        outputs: &[Output],
    ) -> Result<(Vec<Forward>, f64)> {
        let b = sessions.len();
        ensure!(
            b > 0 && b <= self.max_batch() && tokens.len() == b && outputs.len() == b,
            "Standard CUDA 并发批次参数不一致或超出容量"
        );
        let mut handles = Vec::with_capacity(b);
        let mut positions = Vec::with_capacity(b);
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
            ensure!(pos < self.options.context_length, "会话 {r} 超出上下文上限");
            handles.push(s.handle);
            positions.push(pos);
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
            vec![0f32; dense_count * self.vocab]
        } else {
            Vec::new()
        };
        let mut gpu_seconds = 0.0;

        ffi::check(unsafe {
            ffi::nf_std_forward_batch(
                self.handle,
                handles.as_ptr(),
                positions.as_ptr(),
                tokens.as_ptr(),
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
        let share = gpu_seconds / b as f64;
        for r in 0..b {
            sessions[r].tokens.push(tokens[r]);
            let fwd = match outputs[r] {
                Output::Greedy(_) => Forward {
                    logits: Vec::new(),
                    ranked: Vec::new(),
                    greedy: vec![out_greedy[r]],
                    gpu_seconds: share,
                },
                Output::TopK { k, .. } => Forward {
                    logits: Vec::new(),
                    ranked: vec![out_ranked[r * 64..r * 64 + k].to_vec()],
                    greedy: Vec::new(),
                    gpu_seconds: share,
                },
                Output::Last | Output::All => {
                    let idx = dense_row_map[r] as usize;
                    Forward {
                        logits: vec![out_dense[idx * self.vocab..(idx + 1) * self.vocab].to_vec()],
                        ranked: Vec::new(),
                        greedy: Vec::new(),
                        gpu_seconds: share,
                    }
                }
                Output::None => Forward {
                    logits: Vec::new(),
                    ranked: Vec::new(),
                    greedy: Vec::new(),
                    gpu_seconds: share,
                },
            };
            results.push(fwd);
        }
        Ok((results, gpu_seconds))
    }
}
