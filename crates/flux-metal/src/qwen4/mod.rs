mod attention;
mod dflash;
mod gdn;
mod hardware;
mod layers;
mod moe;
mod mtp;
mod trace;
mod weights;

use std::path::Path;

use anyhow::{Context, Result, ensure};
use flux_models::{
    ple::{BYTES_PER_TOKEN, PleStore},
    qwen4::{HIDDEN, LAYERS, Model as Checkpoint, STREAMS, TEXT, VOCAB, full_attention},
};

use crate::dense::Matrix;
use crate::device::{Buffer, Encoder, Gpu};
use crate::{DecodeMode, DraftPlan, Forward, Options, Output, Proposal};
pub(crate) use attention::PAGE_TOKENS;
use attention::{AttentionScratch, AttentionState};
use dflash::{DFlash, DFlashSession};
use gdn::{Gdn, Verification};
use layers::{FullAttention, Mixer, Ple, inject};
use moe::{Moe, MoeScratch};
use mtp::{Mtp, MtpState};
use trace::Trace;
use weights::{Embedding, Mapped};

const WIDTH: usize = HIDDEN * STREAMS;
const PLE_LAYER: usize = 1;

#[derive(Clone, Copy)]
struct Batch {
    position: usize,
    rows: usize,
    verify: bool,
}

enum Attention {
    Linear { layer: Gdn, slot: usize },
    Full { layer: FullAttention, slot: usize },
}

struct Layer {
    input: Mixer,
    attention: Attention,
    post: Mixer,
    moe: Moe,
    tap: Option<usize>,
}

impl Layer {
    fn encode(
        &self,
        enc: &mut Encoder<'_>,
        work: &Work,
        state: &State,
        batch: Batch,
        next: Option<&Mixer>,
        mut trace: Option<&mut Trace>,
    ) -> Result<f64> {
        let mut gpu_time = 0.0;
        self.input.mix_normalized(enc, work, batch.rows, self.tap);
        gpu_time += enc.mark("hyper_connections", 0.)?;
        match &self.attention {
            Attention::Linear { layer, slot } => {
                gpu_time += layer.encode(enc, work, state, *slot, batch)?;
            }
            Attention::Full { layer, slot } => {
                layer.encode(enc, work, &state.kv[*slot], batch, false)
            }
        }
        self.post.inject_normalize(enc, work, batch.rows);
        let kind = match self.attention {
            Attention::Linear { .. } => "gdn_output",
            Attention::Full { .. } => "attention",
        };
        gpu_time += enc.mark(kind, 0.)?;
        if let Some(t) = trace.as_mut() {
            gpu_time += enc.synchronize()?;
            t.attention(work, state, &self.attention);
        }
        self.post.mix_normalized(enc, work, batch.rows, None);
        gpu_time += enc.mark("hyper_connections", 0.)?;
        let routed = self
            .moe
            .encode(enc, &work.moe, &work.mixed, &work.block, batch.rows)?;
        if let Some(next) = next {
            next.inject_normalize(enc, work, batch.rows);
        } else {
            inject(enc, work, batch.rows);
        }
        gpu_time += enc.mark("moe", routed)?;
        if let Some(t) = trace {
            gpu_time += enc.synchronize()?;
            t.block(work);
        }
        Ok(gpu_time)
    }
}

struct Work {
    embeddings: Buffer,
    streams: Buffer,
    normalized: Buffer,
    gates: Buffer,
    gains: Buffer,
    low: Buffer,
    mixed: Buffer,
    block: Buffer,
    ple_rows: Buffer,
    qkv: Buffer,
    k: Buffer,
    v: Buffer,
    index: Buffer,
    core: Buffer,
    z: Buffer,
    attention: AttentionScratch,
    moe: MoeScratch,
    verify: Verification,
    features: Buffer,
    logits: Buffer,
    top: Buffer,
    winners: Buffer,
}

impl Work {
    fn new(gpu: &Gpu, rows: usize, context: usize, linear: usize, features: bool) -> Result<Self> {
        let floats = |width| gpu.alloc(rows * width * 4);
        Ok(Self {
            embeddings: gpu.alloc(rows * HIDDEN * 2)?,
            streams: floats(WIDTH)?,
            normalized: floats(WIDTH)?,
            gates: floats(WIDTH)?,
            gains: floats(STREAMS)?,
            low: floats(256)?,
            mixed: floats(HIDDEN)?,
            block: floats(HIDDEN)?,
            ple_rows: gpu.alloc(rows * BYTES_PER_TOKEN)?,
            qkv: floats(WIDTH)?,
            k: floats(512)?,
            v: floats(512)?,
            index: floats(640)?,
            core: floats(4096)?,
            z: floats(4096)?,
            attention: AttentionScratch::new(gpu, rows, context)?,
            moe: MoeScratch::new(gpu, rows)?,
            verify: Verification::new(gpu, linear)?,
            features: floats(if features { dflash::FEATURE_WIDTH } else { 1 })?,
            logits: gpu.alloc(dflash::BLOCK_SIZE * VOCAB * 4)?,
            top: gpu.alloc(dflash::BLOCK_SIZE * VOCAB.div_ceil(2048) * 8)?,
            winners: gpu.alloc(dflash::BLOCK_SIZE * 4)?,
        })
    }
}

pub struct State {
    pub(crate) tokens: Vec<u32>,
    pub(crate) prefetch: Option<(Vec<u32>, flux_models::ple::Pending)>,
    recurrent: Buffer,
    deferred: Option<Verification>,
    conv: Buffer,
    ple_history: Buffer,
    kv: Vec<AttentionState>,
    draft: Option<DFlashSession>,
    mtp: Option<MtpState>,
}

impl State {
    pub(crate) fn private_bytes(&self) -> usize {
        self.recurrent.len()
            + self.deferred.as_ref().map_or(0, |v| v.data.len())
            + self.conv.len()
            + self.ple_history.len()
            + self.kv.len() * (12 * 128 * 4 + self.tokens.len().div_ceil(PAGE_TOKENS) * 8)
            + self.tokens.capacity() * 4
            + self.draft.as_ref().map_or(0, DFlashSession::bytes)
            + usize::from(self.mtp.is_some()) * WIDTH * 4
    }

    pub(crate) fn fork(&self, gpu: &Gpu) -> Result<Self> {
        let copy = |source: &Buffer| -> Result<Buffer> {
            let target = gpu.alloc(source.len())?;
            target.copy_from(source, source.len());
            Ok(target)
        };
        Ok(Self {
            tokens: self.tokens.clone(),
            prefetch: None,
            recurrent: copy(&self.recurrent)?,
            deferred: match &self.deferred {
                Some(v) if v.accepted > 0 => Some(Verification {
                    data: copy(&v.data)?,
                    accepted: v.accepted,
                }),
                _ => None,
            },
            conv: copy(&self.conv)?,
            ple_history: copy(&self.ple_history)?,
            kv: self.kv.clone(),
            draft: self
                .draft
                .as_ref()
                .map(|draft| draft.fork(gpu))
                .transpose()?,
            mtp: self.mtp.as_ref().map(|mtp| mtp.fork(gpu)).transpose()?,
        })
    }
}

struct PendingBlock {
    state: u64,
    tokens: Vec<u32>,
}

pub struct Qwen4 {
    pub(crate) gpu: Gpu,
    pub(crate) options: Options,
    pub(crate) storage: PleStore,
    embedding: Embedding,
    layers: Vec<Layer>,
    ple: Ple,
    mixer: Mixer,
    head: Matrix,
    small_head: Matrix,
    draft_head: Matrix,
    linear: usize,
    full: usize,
    pub(crate) resident_expert_layers: usize,
    staging: Option<std::rc::Rc<moe::Staging>>,
    work: Work,
    draft: Option<DFlash>,
    mtp: Option<Mtp>,
    pending: Option<PendingBlock>,
}

impl Qwen4 {
    pub(crate) fn load(root: &Path, gpu: Gpu, options: Options) -> Result<Self> {
        let model = Checkpoint::open(root)?;
        let use_mtp = options.decode == DecodeMode::Mtp;
        let extra = match options.decode {
            DecodeMode::Mtp => model.stats.mtp,
            DecodeMode::Dflash2 | DecodeMode::Auto => std::fs::metadata(
                options
                    .draft
                    .as_deref()
                    .context("缺少草稿模型目录")?
                    .join("model.safetensors"),
            )?
            .len() as usize,
            DecodeMode::Plain => 0,
        };
        let kv_layers = (0..LAYERS).filter(|&i| full_attention(i)).count() + usize::from(use_mtp);
        let kv_bytes = kv_layers
            * options.context_length.div_ceil(PAGE_TOKENS)
            * attention::page_bytes(options.kv);
        let reserve =
            kv_bytes + options.ple_cache_bytes + (1 << 30) + options.chunk_size * (384 << 10);
        let required = model.stats.text - model.stats.embedding + extra;
        let budget = crate::Memory::weight_budget(required, reserve)?;
        let layer_bytes = moe::routed_bytes(model.mlx());
        ensure!(
            required.saturating_sub((LAYERS - 1) * layer_bytes) <= budget,
            "当前内存不足以同时容纳主干、专家暂存区和 KV 缓存，请缩短上下文或选用 INT8 KV"
        );
        let paged = if required > budget {
            (required - budget).div_ceil(layer_bytes) + 1
        } else {
            0
        };
        let resident = LAYERS.saturating_sub(paged);
        let staging = (resident < LAYERS)
            .then(|| moe::Staging::new(&gpu, model.mlx()))
            .transpose()?
            .map(std::rc::Rc::new);
        let weights = Mapped::new(&gpu, &model, use_mtp, resident);
        let storage = model.ple_store(options.ple_mode, options.ple_cache_bytes)?;
        let embedding = Embedding::open(&model)?;
        let head = weights.matrix("lm_head", VOCAB, HIDDEN)?;
        // 常用字节序列集中在词表前部。缩小草稿搜索范围时仍共享同一份物理权重。
        let draft_head = Matrix {
            outputs: 96 * 1024,
            ..head.clone()
        };
        let small_head = Matrix {
            outputs: 64 * 1024,
            ..head.clone()
        };
        let draft = match options.decode {
            DecodeMode::Dflash2 | DecodeMode::Auto => Some(DFlash::load(
                &gpu,
                options.draft.as_deref().context("缺少草稿模型目录")?,
                &embedding,
            )?),
            DecodeMode::Plain | DecodeMode::Mtp => None,
        };
        let mtp = use_mtp
            .then(|| Mtp::load(&gpu, &weights, &embedding))
            .transpose()?;
        let mut layers = Vec::with_capacity(LAYERS);
        let (mut linear, mut full) = (0, 0);
        for i in 0..LAYERS {
            let prefix = format!("{TEXT}.layers.{i}");
            let attention = if full_attention(i) {
                let layer = FullAttention::load(&weights, &format!("{prefix}.self_attn"))?;
                let slot = full;
                full += 1;
                Attention::Full { layer, slot }
            } else {
                let layer = Gdn::load(&weights, &format!("{prefix}.linear_attn"))?;
                let slot = linear;
                linear += 1;
                Attention::Linear { layer, slot }
            };
            // 草稿训练使用下一层混合后的输入特征，四路残差在此收敛到隐藏维数。
            let tap = draft.as_ref().and_then(|_| {
                dflash::TARGET_LAYERS
                    .iter()
                    .position(|layer| *layer + 1 == i)
            });
            layers.push(Layer {
                input: Mixer::load(&weights, &format!("{prefix}.attn_hyper_connection"), true)?,
                attention,
                post: Mixer::load(&weights, &format!("{prefix}.mlp_hyper_connection"), true)?,
                moe: Moe::load(
                    &gpu,
                    &weights,
                    &format!("{prefix}.mlp"),
                    false,
                    staging.as_ref().filter(|_| i >= resident),
                )?,
                tap,
            });
        }
        let ple = Ple::load(&weights, &format!("{TEXT}.layers.{PLE_LAYER}.ple"))?;
        let mixer = Mixer::load(&weights, &format!("{TEXT}.hyper_connection_mixer"), false)?;
        let rows = options
            .chunk_size
            .max(dflash::BLOCK_SIZE)
            .min(options.context_length);
        let work = Work::new(&gpu, rows, options.context_length, linear, draft.is_some())?;
        Ok(Self {
            gpu,
            options,
            storage,
            embedding,
            layers,
            ple,
            mixer,
            head,
            small_head,
            draft_head,
            linear,
            full,
            resident_expert_layers: resident,
            staging,
            work,
            draft,
            mtp,
            pending: None,
        })
    }

    pub(crate) fn balance(
        &mut self,
        headroom: usize,
        remaining: usize,
        allow_growth: bool,
    ) -> Result<()> {
        ensure!(self.pending.is_none(), "当前还有未提交的验证块");
        if self.head.affine.is_none() {
            return Ok(());
        }
        let bytes = moe::routed_bytes(true);
        // 保留至少两个专家层的余量，避免系统压缩增长时连续换入换出。
        let current = self.resident_expert_layers;
        if headroom < remaining + bytes && current > 0 {
            let drop = (remaining + 2 * bytes - headroom).div_ceil(bytes)
                + usize::from(self.staging.is_none());
            if self.staging.is_none() {
                self.staging = Some(std::rc::Rc::new(moe::Staging::new(&self.gpu, true)?));
            }
            let target = current.saturating_sub(drop);
            while self.resident_expert_layers > target {
                let i = self.resident_expert_layers - 1;
                self.layers[i].moe.place(&self.gpu, self.staging.as_ref())?;
                self.resident_expert_layers = i;
            }
        } else if allow_growth && current < LAYERS && headroom > remaining + 4 * bytes {
            let count = (headroom - remaining - 3 * bytes) / bytes;
            let target = LAYERS.min(current + count);
            while self.resident_expert_layers < target {
                self.layers[self.resident_expert_layers]
                    .moe
                    .place(&self.gpu, None)?;
                self.resident_expert_layers += 1;
            }
            if target == LAYERS {
                self.staging = None;
            }
        }
        Ok(())
    }

    pub(crate) fn session(&self) -> Result<State> {
        let kv = (0..self.full)
            .map(|_| AttentionState::new(&self.gpu, self.options.context_length, self.options.kv))
            .collect::<Result<_>>()?;
        Ok(State {
            tokens: Vec::new(),
            prefetch: None,
            recurrent: self.gpu.alloc(self.linear * gdn::STATE_BYTES)?,
            deferred: None,
            conv: self.gpu.alloc(self.linear * gdn::HISTORY_BYTES)?,
            ple_history: self.gpu.alloc(32 * WIDTH * 4)?,
            kv,
            draft: self
                .draft
                .as_ref()
                .map(|draft| draft.new_session(&self.gpu, 0))
                .transpose()?,
            mtp: self
                .mtp
                .as_ref()
                .map(|_| MtpState::new(&self.gpu, &self.options))
                .transpose()?,
        })
    }

    pub(crate) fn page_bytes(&self) -> usize {
        (self.full + usize::from(self.mtp.is_some())) * attention::page_bytes(self.options.kv)
    }

    pub(crate) fn width(&self) -> usize {
        if self.draft.is_some() || self.mtp.is_some() {
            dflash::BLOCK_SIZE
        } else {
            1
        }
    }

    pub(crate) fn forward(
        &mut self,
        state: &mut State,
        tokens: &[u32],
        output: Output,
        verify: bool,
        mut trace: Option<&mut Trace>,
    ) -> Result<Forward> {
        let pos = state.tokens.len();
        let n = tokens.len();
        let work = &self.work;
        ensure!(
            n > 0
                && n <= work.embeddings.len() / (HIDDEN * 2)
                && n <= self.options.context_length.saturating_sub(pos),
            "批次长度 {n} 超出当前会话范围"
        );
        ensure!(
            tokens.iter().all(|&t| (t as usize) < VOCAB),
            "输入 token 超出模型词表"
        );
        ensure!(self.pending.is_none(), "当前验证块需要先提交");
        let batch = Batch {
            position: pos,
            rows: n,
            verify,
        };
        let pending = match state.prefetch.take() {
            Some((planned, ready)) if planned == tokens => ready,
            _ => self
                .storage
                .prefetch(&state.tokens[pos.saturating_sub(2)..], tokens)?,
        };
        for kv in &mut state.kv {
            kv.prepare(&self.gpu, pos, n)?;
        }
        self.embedding.gather(tokens, &work.embeddings);
        let mut first = self.gpu.encoder()?;
        first.dispatch(
            "embed_streams",
            &[&work.embeddings, &work.streams],
            &[],
            [n, 1, 1],
            256,
        );
        self.layers[0]
            .input
            .normalize(&first, work, &work.streams, n);
        let mut gpu_seconds =
            self.layers[0].encode(&mut first, work, state, batch, None, trace.as_deref_mut())?;
        let mut submitted = vec![first.submit()];
        // 首层不访问 PLE 行。上传完成便可继续编码，同一队列按提交顺序执行。
        work.ple_rows.write(&pending.wait()?);
        let mut enc = self.gpu.encoder()?;
        self.ple.encode(&enc, work, &state.ple_history, batch);
        gpu_seconds += enc.mark("ple", 0.)?;
        if let Some(t) = trace.as_mut() {
            gpu_seconds += enc.synchronize()?;
            t.ple(work, state);
        }
        self.layers[PLE_LAYER]
            .input
            .normalize(&enc, work, &work.streams, n);
        for (index, layer) in self.layers.iter().enumerate().skip(PLE_LAYER) {
            let next = self.layers.get(index + 1).map(|layer| &layer.input);
            gpu_seconds +=
                layer.encode(&mut enc, work, state, batch, next, trace.as_deref_mut())?;
            let early = n <= dflash::BLOCK_SIZE && index == 4;
            let chunk = n > 256 && index % (8192 / n) == 0 && index + 1 < LAYERS;
            if early || chunk {
                submitted.push(enc.submit());
                enc = self.gpu.encoder()?;
            }
        }
        if !verify && let (Some(model), Some(draft)) = (&self.draft, &mut state.draft) {
            model.encode_append(&enc, draft, pos, &work.features, n)?;
            gpu_seconds += enc.mark("draft_kv", 0.)?;
        }
        if !verify && let (Some(model), Some(mtp)) = (&self.mtp, &mut state.mtp) {
            model.encode_extend(&self.gpu, &enc, work, mtp, pos, n)?;
            gpu_seconds += enc.mark("mtp_kv", 0.)?;
        }
        let rows = match output {
            Output::None => 0,
            Output::Last => 1,
            Output::All | Output::Greedy(_) => n,
        };
        let mut logits = Vec::with_capacity(rows);
        let mut greedy = Vec::new();
        if rows > 0 {
            self.mixer.mix(
                &enc,
                work,
                &work.streams.slice((n - rows) * WIDTH * 4),
                rows,
                None,
            );
            for first in (0..rows).step_by(dflash::BLOCK_SIZE) {
                let count = (rows - first).min(dflash::BLOCK_SIZE);
                self.head.encode(
                    &enc,
                    &work.mixed.slice(first * HIDDEN * 4),
                    &work.logits,
                    count,
                );
                if let Output::Greedy(mask) = output {
                    enc.greedy(&work.logits, &work.top, &work.winners, count, VOCAB, mask);
                }
                gpu_seconds += enc.mark("mixer_and_head", 0.)?;
                gpu_seconds += enc.finish()?;
                if let Output::Greedy(_) = output {
                    greedy.extend(work.winners.read::<u32>(count));
                } else {
                    for t in 0..count {
                        logits.push(work.logits.slice(t * VOCAB * 4).read(VOCAB));
                    }
                }
                if first + count == rows {
                    break;
                }
                enc = self.gpu.encoder()?;
            }
        } else {
            gpu_seconds += enc.finish()?;
        }
        for command in submitted {
            gpu_seconds += command.wait()?;
        }
        ensure!(!greedy.contains(&u32::MAX), "输出层缺少有限的候选分数");
        if let Some(previous) = &mut state.deferred {
            previous.accepted = 0;
        }
        if verify {
            self.pending = Some(PendingBlock {
                state: state.recurrent.gpu_address(),
                tokens: tokens.to_vec(),
            });
        } else {
            state.tokens.extend_from_slice(tokens);
        }
        Ok(Forward {
            logits,
            greedy,
            gpu_seconds,
        })
    }

    pub(crate) fn propose(
        &self,
        state: &mut State,
        anchor: u32,
        temperature: f32,
        uniforms: &[f32],
        plan: DraftPlan,
    ) -> Result<Proposal> {
        // 含高位词元的上下文和随机采样都使用完整词表。主模型的验证始终覆盖全部词元。
        let high = state
            .tokens
            .iter()
            .rev()
            .take(32)
            .copied()
            .fold(anchor, u32::max) as usize;
        let head = if temperature != 0.0 || high >= self.draft_head.outputs {
            &self.head
        } else if self.mtp.is_none() || high >= self.small_head.outputs {
            &self.draft_head
        } else {
            &self.small_head
        };
        if let Some(model) = &self.mtp {
            let mtp = state.mtp.as_mut().context("当前会话没有 MTP 缓存")?;
            ensure!(
                mtp.position() == state.tokens.len(),
                "MTP 缓存与主模型位置有差异"
            );
            ensure!((anchor as usize) < VOCAB, "MTP 锚点超出词表");
            return model.propose(&self.gpu, &self.work, mtp, head, anchor, plan);
        }
        let model = self.draft.as_ref().context("当前解码方式缺少草稿模型")?;
        let draft = state.draft.as_ref().context("会话缺少草稿缓存")?;
        ensure!(
            draft.position() == state.tokens.len(),
            "草稿缓存与主模型位置有差异"
        );
        let proposal = model.propose(
            &self.gpu,
            draft,
            head,
            anchor,
            temperature,
            uniforms.try_into()?,
        )?;
        let distributions = proposal
            .candidates
            .into_iter()
            .zip(proposal.probabilities)
            .map(|(ids, probs)| ids.into_iter().zip(probs).collect())
            .collect();
        Ok(Proposal {
            tokens: proposal.tokens.to_vec(),
            distributions,
            gpu_seconds: proposal.gpu_seconds,
        })
    }

    pub(crate) fn commit(&mut self, state: &mut State, accepted: usize) -> Result<f64> {
        let block = self.pending.take().context("缺少待提交的验证块")?;
        ensure!(
            block.state == state.recurrent.gpu_address()
                && (1..=block.tokens.len()).contains(&accepted),
            "会话或接受长度与验证块有差异"
        );
        let pos = state.tokens.len();
        for kv in &mut state.kv {
            kv.truncate(pos + accepted)?;
        }
        let gpu_seconds = if let (Some(model), Some(draft)) = (&self.draft, &mut state.draft) {
            let enc = self.gpu.encoder()?;
            model.encode_append(&enc, draft, pos, &self.work.features, accepted)?;
            enc.finish()?
        } else if let (Some(model), Some(mtp)) = (&self.mtp, &mut state.mtp) {
            if accepted == 1 && mtp.position() == pos + 1 {
                // 锚点的 KV 已在草拟时形成，验证命令已完成，只需复制四路隐藏状态。
                mtp.remember_anchor(&self.work.streams);
                0.
            } else {
                let enc = self.gpu.encoder()?;
                model.encode_extend(&self.gpu, &enc, &self.work, mtp, pos, accepted)?;
                enc.finish()?
            }
        } else {
            0.
        };
        // 增量属于当前会话。下次扫描在寄存器内更新初态，省去整份递归矩阵的读写。
        if state.deferred.is_none() {
            state.deferred = Some(Verification::new(&self.gpu, self.linear)?);
        }
        let previous = state.deferred.as_mut().unwrap();
        std::mem::swap(&mut previous.data, &mut self.work.verify.data);
        previous.accepted = accepted;
        state.tokens.extend_from_slice(&block.tokens[..accepted]);
        Ok(gpu_seconds)
    }
}
