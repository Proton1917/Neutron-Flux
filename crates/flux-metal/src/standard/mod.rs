//! Text-only standard Qwen family. Full attention shares Llama's paged cache;
//! recurrent layers keep independent, fixed-size state on each branch.
mod attention;
mod gdn;
mod layout;
mod moe;
mod weights;
use super::{
    Forward, Gpu, Options, Output,
    dense::Matrix,
    device::{Buffer, Encoder},
    llama,
};
use anyhow::{Context, Result, ensure};
use flux_models::standard::{Checkpoint, Config};
use std::path::Path;
use weights::Weights;

enum Mixer {
    Attention(attention::Attention),
    Recurrent(gdn::Gdn),
}
enum Mlp {
    Dense {
        gate: Matrix,
        up: Matrix,
        down: Matrix,
    },
    Experts(moe::Moe),
}

struct Layer {
    input_norm: Buffer,
    mixer: Mixer,
    post_norm: Buffer,
    mlp: Mlp,
}

impl Layer {
    fn load(gpu: &Gpu, w: &Weights<'_>, i: usize) -> Result<Self> {
        let c = w.c;
        let h = c.hidden_size;
        let prefix = format!("model.layers.{i}");
        let mlp = format!("{prefix}.mlp");
        Ok(Self {
            input_norm: w.vector(&format!("{prefix}.input_layernorm.weight"), h)?,
            mixer: if c.layer_is_linear[i] {
                Mixer::Recurrent(gdn::Gdn::load(w, i)?)
            } else {
                Mixer::Attention(attention::Attention::load(w, i)?)
            },
            post_norm: w.vector(&format!("{prefix}.post_attention_layernorm.weight"), h)?,
            mlp: if c.layer_is_moe[i] {
                Mlp::Experts(moe::Moe::load(gpu, w, &mlp, c)?)
            } else {
                let m = c.intermediate_size;
                Mlp::Dense {
                    gate: w.matrix(&format!("{mlp}.gate_proj"), m, h)?,
                    up: w.matrix(&format!("{mlp}.up_proj"), m, h)?,
                    down: w.matrix(&format!("{mlp}.down_proj"), h, m)?,
                }
            },
        })
    }
}
pub struct State {
    pub(crate) kv: llama::State,
    linear: Vec<gdn::State>,
    valid: bool,
}

impl State {
    pub(crate) fn private_bytes(&self) -> usize {
        self.kv.private_bytes()
            + self
                .linear
                .iter()
                .map(gdn::State::private_bytes)
                .sum::<usize>()
    }
    pub(crate) fn fork(&self, gpu: &Gpu) -> Result<Self> {
        ensure!(self.valid, "上一次 GPU 计算失败，请重新创建会话");
        Ok(Self {
            valid: true,
            kv: self.kv.clone(),
            linear: self
                .linear
                .iter()
                .map(|s| s.fork(gpu))
                .collect::<Result<_>>()?,
        })
    }
}

struct Work {
    ids: Buffer,
    hidden: Buffer,
    x: Buffer,
    delta: Buffer,
    attention: attention::Work,
    recurrent: Option<gdn::Work>,
    moe: Option<moe::MoeScratch>,
    dense: Option<(Buffer, Buffer)>,
    output: llama::OutputWork,
}

impl Work {
    fn new(gpu: &Gpu, c: &Config, n: usize) -> Result<Self> {
        let batch = |width| gpu.alloc(n * width * 4);
        Ok(Self {
            ids: batch(1)?,
            hidden: batch(c.hidden_size)?,
            x: batch(c.hidden_size)?,
            delta: batch(c.hidden_size)?,
            attention: attention::Work::new(gpu, c, n)?,
            recurrent: c
                .is_hybrid_linear()
                .then(|| gdn::Work::new(gpu, c, n))
                .transpose()?,
            moe: c
                .is_moe()
                .then(|| moe::MoeScratch::new(gpu, n, c))
                .transpose()?,
            dense: if c.layer_is_moe.contains(&false) {
                Some((batch(c.intermediate_size)?, batch(c.intermediate_size)?))
            } else {
                None
            },
            output: llama::OutputWork::new(gpu, c.vocab_size)?,
        })
    }

    fn norm(&self, enc: &Encoder<'_>, c: &Config, weight: &Buffer, n: usize) {
        enc.dispatch(
            "standard_norm",
            &[&self.hidden, weight, &self.x],
            &[
                c.hidden_size as u32,
                c.rms_norm_eps.to_bits(),
                u32::from(c.zero_centered_rms),
            ],
            [n, 1, 1],
            256,
        );
    }
    fn add(&self, enc: &Encoder<'_>, count: usize) {
        enc.dispatch(
            "llama_add",
            &[&self.hidden, &self.delta],
            &[count as u32],
            [count.div_ceil(256), 1, 1],
            256,
        );
    }
}

pub struct Standard {
    pub(crate) gpu: Gpu,
    pub(crate) options: Options,
    config: Config,
    embedding: Matrix,
    layers: Vec<Layer>,
    norm: Buffer,
    head: Matrix,
    work: Work,
}

pub(crate) fn prepare(model: &mut Checkpoint, root: &Path, options: &mut Options) -> Result<()> {
    layout::prepare(model, root)?;
    // Bound the MoE and projection scratch buffers independently of context length.
    options.chunk_size = options.chunk_size.min(llama::PAGE);
    Ok(())
}

impl Standard {
    pub(crate) fn load(root: &Path, gpu: Gpu, mut options: Options) -> Result<Self> {
        let mut model = Checkpoint::open(root)?;
        prepare(&mut model, root, &mut options)?;
        let c = &model.config;
        let w = Weights::open(&gpu, &model)?;
        let embedding = w.matrix("model.embed_tokens", c.vocab_size, c.hidden_size)?;
        let head = if c.tie_word_embeddings {
            embedding.clone()
        } else {
            w.matrix("lm_head", c.vocab_size, c.hidden_size)?
        };
        let layers = (0..c.num_hidden_layers)
            .map(|i| Layer::load(&gpu, &w, i).with_context(|| format!("加载第 {i} 层")))
            .collect::<Result<_>>()?;
        let norm = w.vector("model.norm.weight", c.hidden_size)?;
        let work = Work::new(&gpu, c, options.chunk_size)?;
        Ok(Self {
            gpu,
            options,
            config: model.config,
            embedding,
            layers,
            norm,
            head,
            work,
        })
    }

    pub(crate) fn session(&self) -> Result<State> {
        let linear = (0..self.config.num_linear_layers())
            .map(|_| gdn::State::new(&self.gpu, &self.config))
            .collect::<Result<_>>()?;
        Ok(State {
            valid: true,
            kv: llama::State::default(),
            linear,
        })
    }

    pub(crate) fn session_base_bytes(&self) -> Option<usize> {
        Some(self.config.num_linear_layers() * gdn::State::bytes(&self.config).ok()?)
    }

    pub(crate) fn page_bytes(&self) -> usize {
        llama::PAGE * self.config.num_full_attn_layers() * self.config.kv_width() * 4
    }

    pub(crate) fn forward(
        &self,
        state: &mut State,
        tokens: &[u32],
        output: Output,
    ) -> Result<Forward> {
        let c = &self.config;
        let n = tokens.len();
        let w = &self.work;
        ensure!(state.valid, "上一次 GPU 计算失败，请重新创建会话");
        let start = state.kv.len;
        ensure!(
            n > 0 && n <= self.options.chunk_size && start + n <= self.options.context_length,
            "输入超出分块或会话范围"
        );
        ensure!(
            tokens.iter().all(|&id| (id as usize) < c.vocab_size),
            "输入词元超出词表"
        );
        if let Output::TopK { k, .. } = output {
            ensure!(
                (1..=crate::dense::TOPK_MAX).contains(&k),
                "GPU Top-K 超出支持范围"
            );
        }
        let pages = state.kv.prepare(&self.gpu, self.page_bytes(), n)?.clone();
        let enc = self.gpu.encoder()?;
        for (i, page) in state.kv.pages.iter().enumerate() {
            enc.use_resource(page, i >= start / llama::PAGE);
        }
        w.ids.write(tokens);
        if let Some(a) = &self.embedding.affine {
            enc.dispatch(
                "llama_embed",
                &[&self.embedding.weight, &a.scale, &a.bias, &w.ids, &w.hidden],
                &[
                    c.hidden_size as u32,
                    a.bits as u32,
                    a.group as u32,
                    a.fp16 as u32,
                ],
                [n, 1, 1],
                256,
            );
        } else {
            enc.dispatch(
                "standard_embed",
                &[&self.embedding.weight, &w.ids, &w.hidden],
                &[c.hidden_size as u32],
                [n, 1, 1],
                256,
            );
        }
        let mut full = 0;
        // GPU errors can leave partially updated recurrent state.
        state.valid = false;
        let mut recurrent = state.linear.iter_mut();
        for layer in &self.layers {
            w.norm(&enc, c, &layer.input_norm, n);
            match &layer.mixer {
                Mixer::Attention(attn) => {
                    attn.encode(
                        &enc,
                        c,
                        &w.attention,
                        &w.x,
                        &w.delta,
                        &pages,
                        start,
                        n,
                        full,
                    );
                    full += 1;
                }
                Mixer::Recurrent(gdn) => {
                    gdn.encode(
                        &enc,
                        c,
                        w.recurrent.as_ref().context("缺少 GDN 工作区")?,
                        &w.x,
                        &w.delta,
                        recurrent.next().context("缺少 GDN 状态")?,
                        n,
                    );
                }
            }
            w.add(&enc, n * c.hidden_size / 4);
            w.norm(&enc, c, &layer.post_norm, n);
            match &layer.mlp {
                Mlp::Experts(moe) => moe.encode(
                    &enc,
                    w.moe.as_ref().context("缺少 MoE 工作区")?,
                    &w.x,
                    &w.delta,
                    n,
                ),
                Mlp::Dense { gate, up, down } => {
                    let (g, u) = w.dense.as_ref().context("缺少 MLP 工作区")?;
                    gate.encode(&enc, &w.x, g, n);
                    up.encode(&enc, &w.x, u, n);
                    let count = n * c.intermediate_size / 4;
                    enc.dispatch(
                        "llama_swiglu",
                        &[g, u],
                        &[count as u32],
                        [count.div_ceil(256), 1, 1],
                        256,
                    );
                    down.encode(&enc, g, &w.delta, n);
                }
            }
            w.add(&enc, n * c.hidden_size / 4);
        }
        if output != Output::None {
            w.norm(&enc, c, &self.norm, n);
        }
        let result = w
            .output
            .finish(&self.gpu, enc, &self.head, &w.x, n, output)?;
        state.kv.len += n;
        state.valid = true;
        Ok(result)
    }
}
