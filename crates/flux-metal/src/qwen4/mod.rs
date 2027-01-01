mod attention;
mod dflash;
mod gdn;
mod hardware;
mod layers;
mod moe;
mod mtp;
mod trace;
mod vision;
mod weights;

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use flux_models::{
    ple::{BYTES_PER_TOKEN, PleStore},
    qwen4::{HIDDEN, LAYERS, Model as Checkpoint, STREAMS, TEXT, VOCAB, full_attention},
    vision::{Image, VisionConfig},
};

use crate::dense::{Matrix, TOPK_MAX, TOPK_TILE, TopEntry};
use crate::device::{Buffer, Encoder, Gpu};
use crate::{DecodeMode, DraftPlan, Forward, Options, Output, Proposal, RankedToken};
pub(crate) use attention::PAGE_TOKENS;
use attention::{AttentionScratch, AttentionState};
use dflash::{DFlash, DFlashSession};
use gdn::{Gdn, Verification};
use layers::{FullAttention, Mixer, Ple, inject};
use moe::{Moe, MoeScratch};
use mtp::{Mtp, MtpState};
use trace::Trace;
use vision::Vision;
use weights::{Embedding, Mapped};

const WIDTH: usize = HIDDEN * STREAMS;
const PLE_HISTORY_BYTES: usize = 32 * WIDTH * size_of::<f32>();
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
    gain_partials: Buffer,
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
    topk_tiles: Buffer,
    topk_out: Buffer,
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
            gain_partials: floats(STREAMS * STREAMS)?,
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
            topk_tiles: gpu.alloc(
                dflash::BLOCK_SIZE * VOCAB.div_ceil(TOPK_TILE) * TOPK_MAX * size_of::<TopEntry>(),
            )?,
            topk_out: gpu.alloc(dflash::BLOCK_SIZE * TOPK_MAX * size_of::<TopEntry>())?,
        })
    }
}

pub struct State {
    pub(crate) tokens: Vec<u32>,
    images: Vec<VisualEmbedding>,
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
            + self
                .kv
                .iter()
                .map(AttentionState::private_bytes)
                .sum::<usize>()
            + self.tokens.capacity() * 4
            + self.draft.as_ref().map_or(0, DFlashSession::bytes)
            + self.mtp.as_ref().map_or(0, MtpState::private_bytes)
    }

    pub(crate) fn fork(&self, gpu: &Gpu) -> Result<Self> {
        let copy = |source: &Buffer| -> Result<Buffer> {
            let target = gpu.alloc(source.len())?;
            target.copy_from(source, source.len());
            Ok(target)
        };
        Ok(Self {
            tokens: self.tokens.clone(),
            images: self.images.clone(),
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

#[derive(Clone)]
struct VisualEmbedding {
    image: Image,
    values: std::rc::Rc<[half::bf16]>,
}

pub struct Qwen4 {
    pub(crate) gpu: Gpu,
    pub(crate) options: Options,
    pub(crate) storage: PleStore,
    embedding: Embedding,
    vision: Option<Vision>,
    last_image: Option<VisualEmbedding>,
    layers: Vec<Layer>,
    ple: Ple,
    mixer: Mixer,
    head: Matrix,
    linear: usize,
    full: usize,
    pub(crate) resident_expert_layers: usize,
    pub(crate) wired_before: usize,
    first_balance: bool,
    growth_cooldown: u8,
    staging: Option<std::rc::Rc<moe::Staging>>,
    work: Work,
    draft: Option<DFlash>,
    mtp: Option<Mtp>,
    pending: Option<PendingBlock>,
}

pub(crate) fn draft_weights(options: &Options) -> Result<Option<(PathBuf, usize)>> {
    if !matches!(options.decode, DecodeMode::Dflash2 | DecodeMode::Auto) {
        return Ok(None);
    }
    let directory = options.draft.as_deref().context("缺少草稿模型目录")?;
    dflash::validate_config(directory)?;
    let path = directory.join("model.safetensors");
    let file = std::fs::metadata(&path).with_context(|| format!("读取 {}", path.display()))?;
    ensure!(
        file.is_file() && file.len() > 0,
        "无效的 DFlash2 权重文件 {}",
        path.display()
    );
    Ok(Some((path, file.len() as usize)))
}

pub(crate) fn kv_layout(options: &Options) -> flux_models::backend::KvLayout {
    let layers = (0..LAYERS).filter(|&i| full_attention(i)).count()
        + usize::from(options.decode == DecodeMode::Mtp);
    flux_models::backend::KvLayout {
        page_tokens: PAGE_TOKENS,
        page_bytes: layers * attention::page_bytes(options.kv),
    }
}

impl Qwen4 {
    pub(crate) fn load(root: &Path, gpu: Gpu, options: Options) -> Result<Self> {
        let model = Checkpoint::open(root)?;
        let use_mtp = options.decode == DecodeMode::Mtp;
        let draft = draft_weights(&options)?;
        let extra = if use_mtp {
            model.stats.mtp
        } else {
            draft.as_ref().map_or(0, |(_, bytes)| *bytes)
        };
        let kv_bytes = kv_layout(&options)
            .bytes_for(options.context_length)
            .context("Qwen4 KV 字节数超出地址空间")?;
        let reserve =
            kv_bytes + options.ple_cache_bytes + (1 << 30) + options.chunk_size * (384 << 10);
        let required = model.stats.text - model.stats.embedding + extra;
        let layer_bytes = moe::routed_bytes(model.mlx());
        // 主干和单层专家暂存区能放下时即可启动。常驻层数仍由实际预算决定。
        let minimum = required.saturating_sub((LAYERS - 1) * layer_bytes);
        let (budget, wired_before) = crate::Memory::weight_budget(minimum, reserve)?;
        ensure!(
            minimum <= budget,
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
        let vision = if model.stats.visual > 0 {
            VisionConfig::open(root)?
                .map(|spec| Vision::load(&weights, &spec))
                .transpose()?
        } else {
            None
        };
        let head = weights.matrix("lm_head", VOCAB, HIDDEN)?;
        let draft = draft
            .map(|(path, _)| DFlash::load(&gpu, &path, &embedding))
            .transpose()?;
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
            vision,
            last_image: None,
            layers,
            ple,
            mixer,
            head,
            linear,
            full,
            resident_expert_layers: resident,
            wired_before,
            first_balance: true,
            growth_cooldown: 0,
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
        // 连续解码时系统归还固定页和压缩器读数都有滞后。至少留四层余量，
        // 不足时退到五层以上，且等待余量超过八层才重新增加映射。
        let current = self.resident_expert_layers;
        let initial = std::mem::take(&mut self.first_balance);
        if headroom < remaining + 4 * bytes && current > 0 {
            self.last_image = None;
            let drop = (remaining + 5 * bytes - headroom).div_ceil(bytes)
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
            self.growth_cooldown = 4;
        } else if allow_growth && current < LAYERS {
            if self.growth_cooldown > 0 {
                self.growth_cooldown -= 1;
            } else if headroom > remaining + 8 * bytes {
                // 初次分配时净增不超过 4 GiB，其余调整每批净增至多两层。
                let limit = if initial { (4usize << 30) / bytes } else { 2 };
                let count = ((headroom - remaining) / bytes - 7).min(limit);
                // 暂存区本身占整整一层。仅剩最后一层时直接映射它并释放暂存区，
                // 避免每轮为这一层等待 GPU 路由和复制专家权重。
                let target = if current + count >= LAYERS - 1 {
                    LAYERS
                } else {
                    current + count
                };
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
        }
        Ok(())
    }

    pub(crate) fn shed_under_pressure(&mut self, drop_layers: usize) -> Result<bool> {
        ensure!(self.pending.is_none(), "当前还有未提交的验证块");
        let mut freed = self.last_image.take().is_some();
        if self.head.affine.is_none() || self.resident_expert_layers == 0 || drop_layers == 0 {
            return Ok(freed);
        }
        if self.staging.is_none() {
            self.staging = Some(std::rc::Rc::new(moe::Staging::new(&self.gpu, true)?));
        }
        let target = self.resident_expert_layers.saturating_sub(drop_layers);
        while self.resident_expert_layers > target {
            let i = self.resident_expert_layers - 1;
            self.layers[i].moe.place(&self.gpu, self.staging.as_ref())?;
            self.resident_expert_layers = i;
            freed = true;
        }
        self.growth_cooldown = 6;
        Ok(freed)
    }

    pub(crate) fn session_base_bytes(&self) -> usize {
        self.linear * (gdn::STATE_BYTES + gdn::HISTORY_BYTES)
            + self.full * AttentionState::BASE_BYTES
            + PLE_HISTORY_BYTES
            + usize::from(self.mtp.is_some()) * MtpState::BASE_BYTES
            + usize::from(self.draft.is_some()) * DFlashSession::BASE_BYTES
    }

    pub(crate) fn session(&self) -> Result<State> {
        let kv = (0..self.full)
            .map(|_| AttentionState::new(&self.gpu, self.options.context_length, self.options.kv))
            .collect::<Result<_>>()?;
        Ok(State {
            tokens: Vec::new(),
            images: Vec::new(),
            prefetch: None,
            recurrent: self.gpu.alloc(self.linear * gdn::STATE_BYTES)?,
            deferred: None,
            conv: self.gpu.alloc(self.linear * gdn::HISTORY_BYTES)?,
            ple_history: self.gpu.alloc(PLE_HISTORY_BYTES)?,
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

    pub(crate) fn vision_config(&self) -> Option<&VisionConfig> {
        self.vision.as_ref().map(|encoder| &encoder.config)
    }

    pub(crate) fn prepare_images(
        &mut self,
        state: &mut State,
        images: &[Image],
        cache: bool,
        check: &impl Fn() -> Result<()>,
    ) -> Result<()> {
        self.first_balance = false;
        let encoder = self.vision.as_ref().context("该模型未提供视觉编码器")?;
        let positions = attention::Positions::new(&self.gpu, images)?;
        // 全部图片决定 M-RoPE 的偏移，历史图片的特征已经进入缓存。
        let pending = &images[images.partition_point(|image| image.end() <= state.tokens.len())..];
        let mut encoded = Vec::with_capacity(pending.len());
        for image in pending {
            check()?;
            ensure!(
                crate::Memory::pressure_level()? == 1,
                "系统内存压力升高，已暂停图片处理"
            );
            // 问题写在图片前或 Pro 路线各有指令时，图像编码与它在文本中的位置相互独立。
            let values = if cache
                && let Some(previous) = &self.last_image
                && previous.image.width == image.width
                && previous.image.height == image.height
                && previous.image.rgb == image.rgb
            {
                previous.values.clone()
            } else {
                objc2::rc::autoreleasepool(|_| encoder.encode(&self.gpu, image, check))?.into()
            };
            let embedding = VisualEmbedding {
                image: image.clone(),
                values,
            };
            if cache {
                // 最多保留一张图片。RGB 和 BF16 向量与活跃会话共享，合计上限 16 MiB。
                let bytes = image.rgb.len() + size_of_val(&*embedding.values);
                self.last_image = (bytes <= 16 << 20).then(|| embedding.clone());
            }
            encoded.push(embedding);
        }
        for kv in &mut state.kv {
            kv.positions = Some(positions.clone());
        }
        if let Some(mtp) = &mut state.mtp {
            mtp.kv.positions = Some(positions);
        }
        state.images = encoded;
        Ok(())
    }

    fn gather_embeddings(&self, state: &State, tokens: &[u32]) {
        let out = &self.work.embeddings;
        if state.images.is_empty() {
            self.embedding.gather(tokens, out);
            return;
        }
        // 保留占位符 ID 供 PLE 使用，按当前分块与各张图片的交集替换词嵌入。
        let pos = state.tokens.len();
        let mut first = 0;
        for VisualEmbedding { image, values } in &state.images {
            let start = image.start.max(pos);
            let end = image.end().min(pos + tokens.len());
            if start >= end {
                continue;
            }
            if start > pos + first {
                self.embedding
                    .gather(&tokens[first..start - pos], &out.slice(first * HIDDEN * 2));
            }
            let values = &values[(start - image.start) * HIDDEN..(end - image.start) * HIDDEN];
            out.write_at((start - pos) * HIDDEN * 2, values);
            first = end - pos;
        }
        if first < tokens.len() {
            self.embedding
                .gather(&tokens[first..], &out.slice(first * HIDDEN * 2));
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
        self.gather_embeddings(state, tokens);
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
        // 普通预填充的中间块只需要最后一层写入 KV。MTP 和外部草稿仍要读取主干状态。
        let cache_tail = work.attention.fused_prefill
            && output == Output::None
            && !verify
            && self.mtp.is_none()
            && self.draft.is_none()
            && trace.is_none();
        for (index, layer) in self.layers.iter().enumerate().skip(PLE_LAYER) {
            let next = self.layers.get(index + 1).map(|layer| &layer.input);
            if cache_tail
                && next.is_none()
                && let Attention::Full {
                    layer: attention,
                    slot,
                } = &layer.attention
            {
                layer.input.mix_normalized(&enc, work, n, layer.tap);
                attention.encode(&enc, work, &state.kv[*slot], batch, true);
                break;
            }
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
        // 验证与常规前向共用 MTP 的缓存更新。主模型确认长度后只需截去被拒绝的尾部。
        if let (Some(model), Some(mtp)) = (&self.mtp, &mut state.mtp) {
            model.encode_extend(&self.gpu, &enc, work, mtp, pos, n)?;
            gpu_seconds += enc.mark("mtp_kv", 0.)?;
        }
        let rows = match output {
            Output::None => 0,
            Output::Last => 1,
            Output::TopK { .. } if !verify => 1,
            Output::All | Output::Greedy(_) | Output::TopK { .. } => n,
        };
        if let Output::TopK { k, .. } = output {
            ensure!(
                (1..=TOPK_MAX).contains(&k),
                "GPU Top-K 仅支持 1 到 {TOPK_MAX}，收到 {k}"
            );
        }
        let mut logits = Vec::with_capacity(if matches!(output, Output::Last | Output::All) {
            rows
        } else {
            0
        });
        let mut greedy = Vec::new();
        let mut ranked = Vec::with_capacity(if matches!(output, Output::TopK { .. }) {
            rows
        } else {
            0
        });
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
                match output {
                    Output::Greedy(mask) => {
                        enc.greedy(&work.logits, &work.top, &work.winners, count, VOCAB, mask);
                    }
                    Output::TopK { k, mask } => {
                        enc.top_k(
                            &work.logits,
                            &work.topk_tiles,
                            &work.topk_out,
                            count,
                            VOCAB,
                            k,
                            mask,
                        );
                    }
                    Output::None | Output::Last | Output::All => {}
                }
                gpu_seconds += enc.mark("mixer_and_head", 0.)?;
                gpu_seconds += enc.finish()?;
                match output {
                    Output::Greedy(_) => {
                        greedy.extend(work.winners.read::<u32>(count));
                    }
                    Output::TopK { k, .. } => {
                        let entries = work.topk_out.read::<TopEntry>(count * k);
                        for chunk in entries.chunks_exact(k) {
                            let row: Vec<_> = chunk
                                .iter()
                                .filter(|entry| {
                                    entry.token != u32::MAX && entry.score > f32::NEG_INFINITY
                                })
                                .map(|entry| RankedToken {
                                    score: entry.score,
                                    id: entry.token,
                                })
                                .collect();
                            ranked.push(row);
                        }
                    }
                    Output::None | Output::Last | Output::All => {
                        for t in 0..count {
                            logits.push(work.logits.slice(t * VOCAB * 4).read(VOCAB));
                        }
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
        ensure!(
            !greedy.contains(&u32::MAX) && ranked.iter().all(|row| !row.is_empty()),
            "输出层缺少有限的候选分数"
        );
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
            if state
                .images
                .last()
                .is_some_and(|embedding| embedding.image.end() <= state.tokens.len())
            {
                state.images.clear();
            }
        }
        Ok(Forward {
            logits,
            ranked,
            greedy,
            gpu_seconds,
        })
    }

    pub(crate) fn propose(
        &self,
        state: &mut State,
        anchor: u32,
        sampling: &flux_core::Sampling,
        uniforms: &[f32],
        plan: DraftPlan,
    ) -> Result<Proposal> {
        let temperature = sampling.temperature;
        // 只改变草稿输出层的行数。主模型仍使用原始矩阵验证整个词表。
        let high = state
            .tokens
            .iter()
            .rev()
            .take(32)
            .copied()
            .fold(anchor, u32::max) as usize;
        let outputs = if self.mtp.is_some() {
            (high + 1).next_multiple_of(16384).clamp(49152, VOCAB)
        } else if temperature != 0.0 {
            VOCAB
        } else if high < 98304 {
            98304
        } else {
            VOCAB
        };
        if let Some(model) = &self.mtp {
            let mtp = state.mtp.as_mut().context("当前会话没有 MTP 缓存")?;
            ensure!(
                mtp.position() == state.tokens.len(),
                "MTP 缓存与主模型位置有差异"
            );
            ensure!((anchor as usize) < VOCAB, "MTP 锚点超出词表");
            if temperature == 0.0
                && let Some(proposal) = mtp::lookup(&state.tokens, anchor, plan)
            {
                // 与单步前向一样，验证时再从主干特征一起写入锚点和后续位置的 MTP KV。
                return Ok(proposal);
            }
            let head =
                mtp::DraftHead::new(&self.head, outputs, &state.tokens, anchor, temperature > 0.);
            return model.propose(
                &self.gpu, &self.work, mtp, &head, anchor, sampling, uniforms, plan,
            );
        }
        let model = self.draft.as_ref().context("当前解码方式缺少草稿模型")?;
        let draft = state.draft.as_ref().context("会话缺少草稿缓存")?;
        let head = Matrix {
            outputs,
            ..self.head.clone()
        };
        ensure!(
            draft.position() == state.tokens.len(),
            "草稿缓存与主模型位置有差异"
        );
        let proposal = model.propose(
            &self.gpu,
            draft,
            &head,
            anchor,
            temperature,
            uniforms.try_into()?,
        )?;
        let tokens = proposal.tokens(self.options.decode == DecodeMode::Auto && temperature == 0.);
        let distributions = proposal
            .candidates
            .into_iter()
            .zip(proposal.probabilities)
            .take(tokens.len())
            .map(|(ids, probs)| ids.into_iter().zip(probs).collect())
            .collect();
        Ok(Proposal {
            tokens,
            parents: Vec::new(),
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
        } else {
            if accepted < block.tokens.len()
                && let Some(mtp) = &mut state.mtp
            {
                let last = self.work.streams.slice((accepted - 1) * WIDTH * 4);
                mtp.truncate(pos + accepted, &last)?;
            }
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
