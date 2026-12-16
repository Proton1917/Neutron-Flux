use std::ffi::{CString, c_void};
use std::path::Path;
use std::ptr;

use anyhow::{Context, Result, bail, ensure};
use flux_models::execution::{Forward, KvFormat, Options, Output, RankedToken};
use flux_models::gguf::{GgufFile, resolve_gguf_path};
use flux_models::standard::{Checkpoint, QuantFormat};
use safetensors::Dtype;

use crate::{DeviceInfo, Gpu, ffi};

pub struct StandardSession {
    pub(super) handle: *mut c_void,
    pub(super) tokens: Vec<u32>,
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
    device: Gpu,
}

impl Drop for StandardModel {
    fn drop(&mut self) {
        unsafe { ffi::nf_std_free_model(self.handle) }
    }
}

impl StandardModel {
    pub fn load(root: &Path, mut options: Options) -> Result<Self> {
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
        options.chunk_size = options.chunk_size.min(1024);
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
            };
        let mut layer_is_moe = [0u8; 128];
        for (i, &is_moe) in cfg.layer_is_moe.iter().enumerate() {
            layer_is_moe[i] = u8::from(is_moe);
        }
        let rs = cfg.rope_scaling.clone().unwrap_or_default();
        let ffi_cfg = ffi::StdConfigFfi {
            hidden: cfg.hidden_size as i32,
            intermediate: cfg.intermediate_size as i32,
            layers: cfg.num_hidden_layers as i32,
            vocab: cfg.vocab_size as i32,
            q_heads: cfg.num_attention_heads as i32,
            kv_heads: cfg.num_key_value_heads as i32,
            head_dim: cfg.head_dim as i32,
            num_experts: cfg.num_experts as i32,
            top_k: cfg.num_experts_per_tok as i32,
            moe_intermediate: cfg.moe_intermediate_size as i32,
            norm_topk_prob: i32::from(cfg.norm_topk_prob),
            has_qk_norm: i32::from(cfg.has_qk_norm),
            has_qkv_bias: i32::from(cfg.has_qkv_bias),
            tie_embeddings: i32::from(cfg.tie_word_embeddings),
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
        };
        let device = Gpu::new()?;
        let mut handle = ptr::null_mut();
        ffi::check(unsafe {
            ffi::nf_std_create(
                &mut handle,
                &ffi_cfg,
                options.context_length,
                options.chunk_size,
            )
        })?;
        let model = Self {
            handle,
            options,
            vocab: cfg.vocab_size,
            device,
        };
        if let Some(g) = &gguf {
            Self::upload_gguf(handle, g)?;
        } else if let Some(s) = &safetensors {
            Self::upload(handle, s)?;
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

    fn upload(handle: *mut c_void, weights: &Checkpoint) -> Result<()> {
        let mut items: Vec<_> = weights.tensors.iter().collect();
        items.sort_unstable_by_key(|(_, t)| (t.shard, t.offset));
        for (name, t) in items {
            if name.contains("rotary_emb")
                || name.starts_with("visual.")
                || name.starts_with("model.visual.")
                || name.starts_with("vision_tower.")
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

    pub fn max_batch(&self) -> usize {
        self.options.chunk_size.clamp(1, 256)
    }

    pub fn page_tokens(&self) -> usize {
        unsafe { ffi::nf_std_page_tokens() }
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
        })
    }

    pub fn fork(&self, source: &StandardSession) -> Result<StandardSession> {
        let mut handle = ptr::null_mut();
        ffi::check(unsafe { ffi::nf_std_session(self.handle, source.handle, &mut handle) })?;
        Ok(StandardSession {
            handle,
            tokens: source.tokens.clone(),
        })
    }

    pub fn forward(
        &mut self,
        state: &mut StandardSession,
        tokens: &[u32],
        output: Output,
    ) -> Result<Forward> {
        let pos = state.len();
        let n = tokens.len();
        ensure!(
            n > 0
                && n <= self.options.chunk_size.max(256)
                && pos + n <= self.options.context_length,
            "Standard CUDA 批次超出上下文或工作区容量"
        );
        let rows = match output {
            Output::None => 0,
            Output::Last => 1,
            Output::TopK { .. } => 1,
            Output::Greedy(_) => 1,
            Output::All => n,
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
                &mut gpu_seconds,
            )
        })?;
        state.tokens.extend_from_slice(tokens);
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
