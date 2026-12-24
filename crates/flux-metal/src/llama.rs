use crate::{
    Forward, KvFormat, Memory, Options, Output, RankedToken,
    dense::{Affine, Matrix, TOPK_MAX, TOPK_TILE, TopEntry},
    device::{Buffer, Encoder, Gpu},
};
use anyhow::{Context, Result, ensure};
use flux_models::llama::{Checkpoint, Config};
use safetensors::Dtype;
use std::{path::Path, rc::Rc};

pub(crate) const PAGE: usize = 128;

struct Weights<'a> {
    checkpoint: &'a Checkpoint,
    shards: Vec<Buffer>,
}

impl<'a> Weights<'a> {
    fn open(gpu: &Gpu, checkpoint: &'a Checkpoint) -> Result<Self> {
        ensure!(
            checkpoint.stats.text <= Memory::read()?.headroom(),
            "权重超过当前低压力内存余量"
        );
        let mut shards = Vec::new();
        for shard in &checkpoint.shards {
            let data = &shard.data[shard.offset..];
            let buffer = if shard.offset.is_multiple_of(16) {
                gpu.map_range(shard.data.clone(), shard.offset, data.len())?
            } else {
                // 分片的 JSON 头可以落在任意字节边界。只移动载荷，不改量化值。
                let buffer = gpu.alloc(data.len())?;
                buffer.write(data);
                buffer
            };
            shards.push(buffer);
        }
        Ok(Self { checkpoint, shards })
    }

    fn get(&self, name: &str, shape: &[usize], dtype: Dtype) -> Result<Buffer> {
        let t = self
            .checkpoint
            .tensors
            .get(name)
            .with_context(|| format!("缺少张量 {name}"))?;
        ensure!(
            t.shape == shape && t.dtype == dtype && t.offset.is_multiple_of(4),
            "张量 {name} 需要四字节对齐的 {dtype:?} {shape:?}，实际为 {:?} {:?}",
            t.dtype,
            t.shape
        );
        Ok(self.shards[t.shard].range(t.offset, t.size))
    }

    fn coefficients(&self, name: &str) -> Result<Dtype> {
        let dtype = self
            .checkpoint
            .tensors
            .get(name)
            .with_context(|| format!("缺少张量 {name}"))?
            .dtype;
        ensure!(
            matches!(dtype, Dtype::F16 | Dtype::BF16),
            "{name} 需要 FP16 或 BF16"
        );
        Ok(dtype)
    }

    fn norm(&self, name: &str) -> Result<Norm> {
        let name = format!("{name}.weight");
        let dtype = self.coefficients(&name)?;
        Ok(Norm {
            weight: self.get(&name, &[self.checkpoint.config.hidden_size], dtype)?,
            fp16: dtype == Dtype::F16,
        })
    }

    fn matrix(&self, name: &str, outputs: usize, inputs: usize) -> Result<Matrix> {
        let quant = &self.checkpoint.config.quantization;
        let group = quant.group_size;
        let bits = quant.bits;
        let meta = [outputs, inputs / group];
        let scales = format!("{name}.scales");
        let dtype = self.coefficients(&scales)?;
        Ok(Matrix {
            weight: self.get(
                &format!("{name}.weight"),
                &[outputs, inputs * bits / 32],
                Dtype::U32,
            )?,
            affine: Some(Affine {
                scale: self.get(&scales, &meta, dtype)?,
                bias: self.get(&format!("{name}.biases"), &meta, dtype)?,
                bits,
                group,
                fp16: dtype == Dtype::F16,
            }),
            outputs,
            inputs,
        })
    }
}

struct Norm {
    weight: Buffer,
    fp16: bool,
}

impl Norm {
    fn apply(&self, enc: &Encoder<'_>, work: &Work, c: &Config, rows: usize) {
        enc.dispatch(
            "llama_norm",
            &[&work.hidden, &self.weight, &work.x],
            &[
                c.hidden_size as u32,
                c.rms_norm_eps.to_bits(),
                self.fp16 as u32,
            ],
            [rows, 1, 1],
            256,
        );
    }
}

struct Layer {
    attention_norm: Norm,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    out: Matrix,
    mlp_norm: Norm,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}

impl Layer {
    fn load(w: &Weights<'_>, index: usize) -> Result<Self> {
        let c = &w.checkpoint.config;
        let h = c.hidden_size;
        let k = c.kv_width();
        let mid = c.intermediate_size;
        let prefix = format!("model.layers.{index}");
        let projection = |key: &str, n, k| w.matrix(&format!("{prefix}.{key}"), n, k);
        Ok(Self {
            attention_norm: w.norm(&format!("{prefix}.input_layernorm"))?,
            q: projection("self_attn.q_proj", h, h)?,
            k: projection("self_attn.k_proj", k, h)?,
            v: projection("self_attn.v_proj", k, h)?,
            out: projection("self_attn.o_proj", h, h)?,
            mlp_norm: w.norm(&format!("{prefix}.post_attention_layernorm"))?,
            gate: projection("mlp.gate_proj", mid, h)?,
            up: projection("mlp.up_proj", mid, h)?,
            down: projection("mlp.down_proj", h, mid)?,
        })
    }

    fn encode(
        &self,
        enc: &Encoder<'_>,
        work: &Work,
        c: &Config,
        pages: &Buffer,
        p: &[u32],
        n: usize,
    ) {
        let add = |x: &Buffer| {
            let count = n * c.hidden_size / 4;
            enc.dispatch(
                "llama_add",
                &[&work.hidden, x],
                &[count as u32],
                [count.div_ceil(256), 1, 1],
                256,
            );
        };
        self.attention_norm.apply(enc, work, c, n);
        self.q.encode(enc, &work.x, &work.q, n);
        self.k.encode(enc, &work.x, &work.k, n);
        self.v.encode(enc, &work.x, &work.v, n);
        let grid = [c.num_attention_heads, n, 1];
        enc.dispatch(
            "llama_rope",
            &[&work.q, &work.k, &work.v, pages],
            p,
            grid,
            32,
        );
        enc.dispatch(
            if c.head_dim() == 64 {
                "llama_gqa64"
            } else {
                "llama_gqa128"
            },
            &[&work.q, pages, &work.x],
            p,
            grid,
            256,
        );
        self.out.encode(enc, &work.x, &work.q, n);
        add(&work.q);
        self.mlp_norm.apply(enc, work, c, n);
        self.gate.encode(enc, &work.x, &work.gate, n);
        self.up.encode(enc, &work.x, &work.up, n);
        let count = n * c.intermediate_size / 4;
        enc.dispatch(
            "llama_swiglu",
            &[&work.gate, &work.up],
            &[count as u32],
            [count.div_ceil(256), 1, 1],
            256,
        );
        self.down.encode(enc, &work.gate, &work.x, n);
        add(&work.x);
    }
}

struct Work {
    ids: Buffer,
    hidden: Buffer,
    x: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    gate: Buffer,
    up: Buffer,
    output: OutputWork,
}

impl Work {
    fn new(gpu: &Gpu, c: &Config, n: usize) -> Result<Self> {
        let batch = |width| gpu.alloc(n * width * 4);
        Ok(Self {
            ids: batch(1)?,
            hidden: batch(c.hidden_size)?,
            x: batch(c.hidden_size)?,
            q: batch(c.hidden_size)?,
            k: batch(c.kv_width())?,
            v: batch(c.kv_width())?,
            gate: batch(c.intermediate_size)?,
            up: batch(c.intermediate_size)?,
            output: OutputWork::new(gpu, c.vocab_size)?,
        })
    }
}

#[derive(Clone, Default)]
pub struct State {
    pub(crate) len: usize,
    pub(crate) pages: Vec<Rc<Buffer>>,
    table: Option<Buffer>,
}

impl State {
    pub(crate) fn private_bytes(&self) -> usize {
        self.pages.len() * size_of::<u64>()
    }

    pub(crate) fn prepare(&mut self, gpu: &Gpu, bytes: usize, n: usize) -> Result<&Buffer> {
        let used = self.len % PAGE;
        let needed = (self.len + n).div_ceil(PAGE);
        let copy_tail = used > 0 && Rc::strong_count(&self.pages[self.len / PAGE]) > 1;
        if copy_tail || needed > self.pages.len() {
            // Commit pages and addresses together so an allocation failure leaves
            // the old table valid, including on a retry after a fork.
            let mut pages = self.pages.clone();
            if copy_tail {
                let last = &mut pages[self.len / PAGE];
                let page = gpu.alloc(bytes)?;
                page.copy_from(last, used * (bytes / PAGE));
                *last = Rc::new(page);
            }
            while pages.len() < needed {
                pages.push(Rc::new(gpu.alloc(bytes)?));
            }
            let addresses: Vec<_> = pages.iter().map(|p| p.gpu_address()).collect();
            let table = gpu.alloc(size_of_val(addresses.as_slice()))?;
            table.write(&addresses);
            self.pages = pages;
            self.table = Some(table);
        }
        self.table.as_ref().context("注意力缺少 KV 页表")
    }
}

pub struct Llama {
    pub(crate) gpu: Gpu,
    pub(crate) options: Options,
    config: Config,
    embedding: Matrix,
    layers: Vec<Layer>,
    norm: Norm,
    head: Matrix,
    work: Work,
}

impl Llama {
    pub(crate) fn load(root: &Path, gpu: Gpu, options: Options) -> Result<Self> {
        let model = Checkpoint::open(root)?;
        let weights = Weights::open(&gpu, &model)?;
        let c = &model.config;
        let embedding = weights.matrix("model.embed_tokens", c.vocab_size, c.hidden_size)?;
        let head = if c.tie_word_embeddings {
            embedding.clone()
        } else {
            weights.matrix("lm_head", c.vocab_size, c.hidden_size)?
        };
        let layers = (0..c.num_hidden_layers)
            .map(|i| Layer::load(&weights, i))
            .collect::<Result<_>>()?;
        let norm = weights.norm("model.norm")?;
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

    pub(crate) fn page_bytes(&self) -> usize {
        let width = match self.options.kv {
            KvFormat::Bf16 => self.config.head_dim() * 2,
            KvFormat::Int8 | KvFormat::Fp8 => self.config.head_dim() + 4,
        };
        PAGE * self.config.num_hidden_layers * 2 * self.config.num_key_value_heads * width
    }

    pub(crate) fn forward(
        &self,
        state: &mut State,
        tokens: &[u32],
        output: Output,
    ) -> Result<Forward> {
        let c = &self.config;
        let n = tokens.len();
        ensure!(
            n > 0 && n <= self.options.chunk_size && state.len + n <= self.options.context_length,
            "输入超出分块或会话范围"
        );
        ensure!(
            tokens.iter().all(|&t| (t as usize) < c.vocab_size),
            "输入词元超出词表"
        );
        let w = &self.work;
        let pages = state.prepare(&self.gpu, self.page_bytes(), n)?.clone();
        let enc = self.gpu.encoder()?;
        w.ids.write(tokens);
        for (index, page) in state.pages.iter().enumerate() {
            enc.use_resource(page, index >= state.len / PAGE);
        }
        let affine = self
            .embedding
            .affine
            .as_ref()
            .context("嵌入层缺少仿射参数")?;
        enc.dispatch(
            "llama_embed",
            &[
                &self.embedding.weight,
                &affine.scale,
                &affine.bias,
                &w.ids,
                &w.hidden,
            ],
            &[
                c.hidden_size as u32,
                affine.bits as u32,
                affine.group as u32,
                affine.fp16 as u32,
            ],
            [n, 1, 1],
            256,
        );
        for (index, layer) in self.layers.iter().enumerate() {
            let p = [
                state.len as u32,
                index as u32,
                c.num_hidden_layers as u32,
                PAGE as u32,
                c.num_attention_heads as u32,
                c.num_key_value_heads as u32,
                c.head_dim() as u32,
                u32::from(self.options.kv == KvFormat::Int8),
                c.rope_theta.to_bits(),
            ];
            layer.encode(&enc, w, c, &pages, &p, n);
        }
        if output != Output::None {
            self.norm.apply(&enc, w, c, n);
        }
        let result = w
            .output
            .finish(&self.gpu, enc, &self.head, &w.x, n, output)?;
        state.len += n;
        Ok(result)
    }
}

// Shared text projection and sampling for dense Llama and standard Qwen.
pub(crate) struct OutputWork {
    logits: Buffer,
    top: Buffer,
    winner: Buffer,
    topk_tiles: Buffer,
    topk_out: Buffer,
}
impl OutputWork {
    pub(crate) fn new(gpu: &Gpu, vocab: usize) -> Result<Self> {
        Ok(Self {
            logits: gpu.alloc(vocab * 4)?,
            top: gpu.alloc(vocab.div_ceil(2048) * 8)?,
            winner: gpu.alloc(4)?,
            topk_tiles: gpu.alloc(vocab.div_ceil(TOPK_TILE) * TOPK_MAX * size_of::<TopEntry>())?,
            topk_out: gpu.alloc(TOPK_MAX * size_of::<TopEntry>())?,
        })
    }
    pub(crate) fn finish<'a>(
        &self,
        gpu: &'a Gpu,
        mut enc: Encoder<'a>,
        head: &Matrix,
        x: &Buffer,
        n: usize,
        output: Output,
    ) -> Result<Forward> {
        let mut result = Forward {
            logits: Vec::new(),
            ranked: Vec::new(),
            greedy: Vec::new(),
            gpu_seconds: 0.,
        };
        if let Output::TopK { k, .. } = output {
            ensure!(
                (1..=TOPK_MAX).contains(&k) && head.outputs.div_ceil(TOPK_TILE) <= 1024,
                "GPU Top-K 超出支持范围"
            );
        }
        if output != Output::None {
            let start = if matches!(output, Output::Last | Output::TopK { .. }) {
                n - 1
            } else {
                0
            };
            for row in start..n {
                head.encode(&enc, &x.slice(row * head.inputs * 4), &self.logits, 1);
                match output {
                    Output::Greedy(mask) => {
                        enc.greedy(&self.logits, &self.top, &self.winner, 1, head.outputs, mask);
                    }
                    Output::TopK { k, mask } => {
                        enc.top_k(
                            &self.logits,
                            &self.topk_tiles,
                            &self.topk_out,
                            1,
                            head.outputs,
                            k,
                            mask,
                        );
                    }
                    Output::None | Output::Last | Output::All => {}
                }
                result.gpu_seconds += enc.finish()?;
                match output {
                    Output::Greedy(_) => {
                        let id = self.winner.read::<u32>(1)[0];
                        ensure!(id != u32::MAX, "输出层缺少有效候选");
                        result.greedy.push(id);
                    }
                    Output::TopK { k, .. } => {
                        let row: Vec<_> = self
                            .topk_out
                            .read::<TopEntry>(k)
                            .into_iter()
                            .filter(|entry| {
                                entry.token != u32::MAX && entry.score > f32::NEG_INFINITY
                            })
                            .map(|entry| RankedToken {
                                score: entry.score,
                                id: entry.token,
                            })
                            .collect();
                        ensure!(!row.is_empty(), "输出层缺少有效候选");
                        result.ranked.push(row);
                    }
                    Output::None | Output::Last | Output::All => {
                        result.logits.push(self.logits.read(head.outputs));
                    }
                }
                if row + 1 == n {
                    break;
                }
                enc = gpu.encoder()?;
            }
        } else {
            result.gpu_seconds = enc.finish()?;
        }
        Ok(result)
    }
}
