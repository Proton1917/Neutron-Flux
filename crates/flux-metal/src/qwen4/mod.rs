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

use crate::device::{Buffer, Encoder, Gpu};
use crate::{DecodeMode, Forward, Options, Output, Proposal};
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
        mut trace: Option<&mut Trace>,
    ) -> Result<f64> {
        let mut gpu_time = 0.0;
        self.input
            .mix(enc, work, &work.streams, batch.rows, self.tap);
        match &self.attention {
            Attention::Linear { layer, slot } => {
                layer.encode(enc, work, &state.recurrent, &state.conv, *slot, batch)
            }
            Attention::Full { layer, slot } => layer.encode(enc, work, &state.kv[*slot], batch),
        }
        inject(enc, work, batch.rows);
        if let Some(t) = trace.as_mut() {
            gpu_time += enc.synchronize()?;
            t.attention(work, state, &self.attention);
        }
        self.post.mix(enc, work, &work.streams, batch.rows, None);
        gpu_time += self
            .moe
            .encode(enc, &work.moe, &work.mixed, &work.block, batch.rows)?;
        inject(enc, work, batch.rows);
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
        })
    }
}

pub struct State {
    pub(crate) tokens: Vec<u32>,
    recurrent: Buffer,
    conv: Buffer,
    ple_history: Buffer,
    kv: Vec<AttentionState>,
    draft: Option<DFlashSession>,
    mtp: Option<MtpState>,
}

impl State {
    pub(crate) fn private_bytes(&self) -> usize {
        self.recurrent.len()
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
            recurrent: copy(&self.recurrent)?,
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
    options: Options,
    pub(crate) storage: PleStore,
    embedding: Embedding,
    layers: Vec<Layer>,
    ple: Ple,
    mixer: Mixer,
    head: Buffer,
    linear: usize,
    full: usize,
    work: Work,
    draft: Option<DFlash>,
    mtp: Option<Mtp>,
    pending: Option<PendingBlock>,
}

impl Qwen4 {
    pub(crate) fn load(root: &Path, gpu: Gpu, options: Options) -> Result<Self> {
        let model = Checkpoint::open(root)?;
        let memory = crate::Memory::read()?;
        let extra = match options.decode {
            DecodeMode::Mtp => model.stats.mtp,
            DecodeMode::Dflash2 | DecodeMode::Auto => 800_000_000,
            DecodeMode::Plain => 0,
        };
        let budget = memory.weight_budget();
        let required = model.stats.text - VOCAB * HIDDEN * 2 + extra;
        let paged = if required > budget {
            (required - budget).div_ceil(moe::ROUTED_BYTES) + 1
        } else {
            0
        };
        let resident = LAYERS.saturating_sub(paged);
        let staging = (resident < LAYERS)
            .then(|| moe::Staging::new(&gpu))
            .transpose()?
            .map(std::rc::Rc::new);
        let weights = Mapped::new(&gpu, &model, options.decode == DecodeMode::Mtp, resident);
        let storage = model.ple_store(options.ple_mode, options.ple_cache_bytes)?;
        let embedding = Embedding::open(&model)?;
        let head = weights.bf16("lm_head.weight", &[VOCAB, HIDDEN])?;
        let draft = match options.decode {
            DecodeMode::Dflash2 | DecodeMode::Auto => Some(DFlash::load(
                &gpu,
                options.draft.as_deref().context("缺少草稿模型目录")?,
                &embedding,
                &head,
            )?),
            DecodeMode::Plain | DecodeMode::Mtp => None,
        };
        let mtp = (options.decode == DecodeMode::Mtp)
            .then(|| Mtp::load(&gpu, &weights))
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
            linear,
            full,
            work,
            draft,
            mtp,
            pending: None,
        })
    }

    pub(crate) fn session(&self) -> Result<State> {
        let kv = (0..self.full)
            .map(|_| AttentionState::new(&self.gpu, self.options.context_length, self.options.kv))
            .collect::<Result<_>>()?;
        Ok(State {
            tokens: Vec::new(),
            recurrent: self.gpu.alloc(self.linear * gdn::STATE_BYTES)?,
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
        if self.draft.is_some() {
            dflash::BLOCK_SIZE
        } else if self.mtp.is_some() {
            2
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
        let pending = self
            .storage
            .prefetch(&state.tokens[pos.saturating_sub(2)..], tokens)?;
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
        let mut gpu_seconds =
            self.layers[0].encode(&mut first, work, state, batch, trace.as_deref_mut())?;
        let start = first.submit();
        let ple = pending.wait();
        gpu_seconds += start.wait()?;
        work.ple_rows.write(&ple?);
        let mut enc = self.gpu.encoder()?;
        self.ple.encode(&enc, work, &state.ple_history, batch);
        if let Some(t) = trace.as_mut() {
            gpu_seconds += enc.synchronize()?;
            t.ple(work, state);
        }
        for (index, layer) in self.layers.iter().enumerate().skip(1) {
            gpu_seconds += layer.encode(&mut enc, work, state, batch, trace.as_deref_mut())?;
            if n > 256 && index % (8192 / n) == 0 && index + 1 < LAYERS {
                gpu_seconds += enc.finish()?;
                enc = self.gpu.encoder()?;
            }
        }
        if !verify && let (Some(model), Some(draft)) = (&self.draft, &mut state.draft) {
            model.encode_append(&enc, draft, pos, &work.features, n)?;
        }
        let rows = match output {
            Output::None => 0,
            Output::Last => 1,
            Output::All => n,
        };
        let mut logits = Vec::with_capacity(rows);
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
                enc.linear(
                    &self.head,
                    &work.mixed.slice(first * HIDDEN * 4),
                    &work.logits,
                    count,
                    VOCAB,
                    HIDDEN,
                );
                gpu_seconds += enc.finish()?;
                for t in 0..count {
                    logits.push(work.logits.slice(t * VOCAB * 4).read(VOCAB));
                }
                if first + count == rows {
                    break;
                }
                enc = self.gpu.encoder()?;
            }
        } else {
            gpu_seconds += enc.finish()?;
        }
        if verify {
            self.pending = Some(PendingBlock {
                state: state.recurrent.gpu_address(),
                tokens: tokens.to_vec(),
            });
        } else {
            if let (Some(model), Some(mtp)) = (&self.mtp, &mut state.mtp) {
                gpu_seconds += model.extend(&self.gpu, work, mtp, pos, n)?;
            }
            state.tokens.extend_from_slice(tokens);
        }
        Ok(Forward {
            logits,
            gpu_seconds,
        })
    }

    pub(crate) fn propose(
        &self,
        state: &mut State,
        anchor: u32,
        temperature: f32,
        uniforms: &[f32],
    ) -> Result<Proposal> {
        if let (Some(model), Some(mtp)) = (&self.mtp, &mut state.mtp) {
            ensure!((anchor as usize) < VOCAB, "MTP 锚点超出词表");
            self.embedding.gather(&[anchor], &self.work.embeddings);
            return model.predict(&self.gpu, &self.work, mtp, state.tokens.len(), &self.head);
        }
        let model = self.draft.as_ref().context("当前解码方式缺少草稿模型")?;
        let draft = state.draft.as_ref().context("会话缺少草稿缓存")?;
        ensure!(
            draft.position() == state.tokens.len(),
            "草稿缓存与主模型位置有差异"
        );
        let proposal =
            model.propose(&self.gpu, draft, anchor, temperature, uniforms.try_into()?)?;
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
        let enc = self.gpu.encoder()?;
        self.work.verify.commit(&enc, &state.recurrent, accepted);
        if let (Some(model), Some(draft)) = (&self.draft, &mut state.draft) {
            model.encode_append(&enc, draft, pos, &self.work.features, accepted)?;
        }
        for kv in &mut state.kv {
            kv.truncate(pos + accepted)?;
        }
        let mut gpu_seconds = enc.finish()?;
        if let (Some(model), Some(mtp)) = (&self.mtp, &mut state.mtp) {
            gpu_seconds += model.extend(&self.gpu, &self.work, mtp, pos, accepted)?;
        }
        state.tokens.extend_from_slice(&block.tokens[..accepted]);
        Ok(gpu_seconds)
    }
}
