use super::Weights;
use crate::{
    dense::Matrix,
    device::{Buffer, Encoder, Gpu},
    llama::PAGE,
};
use anyhow::{Result, ensure};
use flux_models::{Architecture, standard::Config};

pub(super) struct Attention {
    query: Matrix,
    key: Matrix,
    value: Matrix,
    output: Matrix,
    bias: Option<[Buffer; 3]>,
    norm: Option<[Buffer; 2]>,
}

pub(super) struct Work {
    raw: Buffer,
    key: Buffer,
    value: Buffer,
    query: Buffer,
    context: Buffer,
}

fn query_width(c: &Config) -> usize {
    c.q_width() * (1 + usize::from(c.attn_output_gate))
}

impl Attention {
    pub(super) fn load(w: &Weights<'_>, index: usize) -> Result<Self> {
        let c = w.c;
        let prefix = format!("model.layers.{index}.self_attn");
        let projection = |kind: &str, outputs, inputs| {
            w.matrix(&format!("{prefix}.{kind}_proj"), outputs, inputs)
        };
        let vector = |name: &str, width| w.vector(&format!("{prefix}.{name}"), width);
        let has = |name: &str| w.has(&format!("{prefix}.{name}"));
        let h = c.hidden_size;
        let q = query_width(c);
        let k = c.kv_width();
        ensure!(
            !matches!(
                c.architecture,
                Architecture::Qwen3 | Architecture::Qwen3Moe | Architecture::Qwen35
            ) || c.has_qk_norm,
            "{prefix} 缺少 Q/K 归一化权重"
        );
        let norm = if c.has_qk_norm {
            Some([
                vector("q_norm.weight", c.head_dim)?,
                vector("k_norm.weight", c.head_dim)?,
            ])
        } else {
            ensure!(
                !has("q_norm.weight") && !has("k_norm.weight"),
                "{prefix} Q/K 归一化配置与权重不一致"
            );
            None
        };
        let bias = if c.has_qkv_bias {
            Some([
                vector("q_proj.bias", q)?,
                vector("k_proj.bias", k)?,
                vector("v_proj.bias", k)?,
            ])
        } else {
            ensure!(
                !has("q_proj.bias") && !has("k_proj.bias") && !has("v_proj.bias"),
                "{prefix} QKV 偏置配置与权重不一致"
            );
            None
        };
        ensure!(!has("o_proj.bias"), "{prefix} 暂不支持带偏置的输出投影");
        Ok(Self {
            query: projection("q", q, h)?,
            key: projection("k", k, h)?,
            value: projection("v", k, h)?,
            output: projection("o", h, c.q_width())?,
            bias,
            norm,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode(
        &self,
        enc: &Encoder<'_>,
        c: &Config,
        work: &Work,
        input: &Buffer,
        out: &Buffer,
        pages: &Buffer,
        start: usize,
        n: usize,
        layer: usize,
    ) {
        self.query.encode(enc, input, &work.raw, n);
        self.key.encode(enc, input, &work.key, n);
        self.value.encode(enc, input, &work.value, n);
        work.attend(
            enc,
            c,
            self.bias.as_ref(),
            self.norm.as_ref(),
            pages,
            start,
            n,
            layer,
        );
        self.output.encode(enc, &work.context, out, n);
    }
}

impl Work {
    pub(super) fn new(gpu: &Gpu, c: &Config, n: usize) -> Result<Self> {
        let alloc = |width: usize| gpu.alloc(n * width * size_of::<f32>());
        Ok(Self {
            raw: alloc(query_width(c))?,
            key: alloc(c.kv_width())?,
            value: alloc(c.kv_width())?,
            query: alloc(c.q_width())?,
            context: alloc(c.q_width())?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        enc: &Encoder<'_>,
        c: &Config,
        bias: Option<&[Buffer; 3]>,
        norm: Option<&[Buffer; 2]>,
        pages: &Buffer,
        start: usize,
        n: usize,
        layer: usize,
    ) {
        // 前九项沿用 llama::Attention 的布局。混合模型仅为全注意力层分配 KV。
        let p = [
            start as u32,
            layer as u32,
            c.num_full_attn_layers() as u32,
            PAGE as u32,
            c.num_attention_heads as u32,
            c.num_key_value_heads as u32,
            c.head_dim as u32,
            0,
            c.rope_theta.to_bits(),
            c.rotary_dim() as u32,
            c.rms_norm_eps.to_bits(),
            u32::from(c.zero_centered_rms),
            u32::from(c.attn_output_gate),
            u32::from(bias.is_some()),
            u32::from(norm.is_some()),
        ];
        // 缺省只读形参仍需绑定缓冲区；对应分支由 p 控制。
        let qb = bias.map_or(&self.raw, |b| &b[0]);
        enc.dispatch(
            "standard_prepare_qkv",
            &[
                &self.raw,
                &self.key,
                &self.value,
                &self.query,
                pages,
                qb,
                bias.map_or(&self.key, |b| &b[1]),
                bias.map_or(&self.value, |b| &b[2]),
                norm.map_or(&self.raw, |b| &b[0]),
                norm.map_or(&self.key, |b| &b[1]),
            ],
            &p,
            [c.num_attention_heads + c.num_key_value_heads, n, 1],
            c.head_dim,
        );
        let grid = [c.num_attention_heads, n, 1];
        enc.dispatch(
            match c.head_dim {
                64 => "llama_gqa64",
                128 => "llama_gqa128",
                256 => "standard_gqa256",
                _ => unreachable!("head_dim 已在 standard::Config 中校验"),
            },
            &[&self.query, pages, &self.context],
            &p[..9],
            grid,
            256,
        );
        if c.attn_output_gate {
            enc.dispatch(
                "standard_attention_gate",
                &[&self.raw, qb, &self.context],
                &p,
                grid,
                c.head_dim,
            );
        }
    }
}

#[test]
#[ignore = "需要 Apple Silicon 和 Metal，无需下载权重"]
fn paged_attention_matches_reference() -> Result<()> {
    use serde_json::json;
    let gpu = Gpu::new()?;
    let filled = |n: usize, x: f32| -> Result<Buffer> {
        let buf = gpu.alloc(4 * n)?;
        buf.write(&vec![x; n]);
        Ok(buf)
    };
    for (dim, kind) in [(64usize, "qwen2"), (128, "qwen3"), (256, "qwen3_5_text")] {
        let c = Config::from_json(&json!({
            "model_type":kind, "hidden_size":256, "vocab_size":256,
            "num_attention_heads":2, "num_key_value_heads":1, "head_dim":dim,
            "num_hidden_layers":2, "intermediate_size":256,
            "layer_types":["full_attention", "full_attention"],
            "partial_rotary_factor":if dim == 256 {0.25} else {1.0}
        }))?;
        let work = Work::new(&gpu, &c, 2)?;
        let mut raw = vec![0.0f32; 2 * query_width(&c)];
        let mut key = vec![0.0f32; 2 * dim];
        let mut value = vec![0.0f32; 2 * dim];
        for t in 0..2 {
            for h in 0..2 {
                let a = (2 * t + h) * query_width(&c) / 2;
                raw[a] = if h == 0 { 1.0 } else { -1.0 };
                if c.attn_output_gate {
                    raw[a + dim..a + 2 * dim].fill(1.0 - 2.0 * h as f32);
                }
            }
            key[t * dim] = 1.0;
            value[t * dim..(t + 1) * dim].fill(2.0 - 3.0 * t as f32);
        }
        work.raw.write(&raw);
        work.key.write(&key);
        work.value.write(&value);
        let bias = [filled(2 * dim, 0.0)?, filled(dim, 0.0)?, filled(dim, 0.5)?];
        let gain = if c.zero_centered_rms { -0.5 } else { 0.5 };
        let norm = [filled(dim, gain)?, filled(dim, gain)?];
        // 跨页写入最后两行。前 127 行的键和值均为零，softmax 分母贡献 127。
        let a = filled(PAGE * 2 * dim, 0.)?;
        let b = filled(PAGE * 2 * dim, 0.)?;
        let pages = gpu.alloc(16)?;
        pages.write(&[a.gpu_address(), b.gpu_address()]);
        let enc = gpu.encoder()?;
        enc.use_resource(&a, true);
        enc.use_resource(&b, true);
        work.attend(
            &enc,
            &c,
            c.has_qkv_bias.then_some(&bias),
            c.has_qk_norm.then_some(&norm),
            &pages,
            PAGE - 1,
            2,
            1,
        );
        enc.finish()?;
        let got = work.context.read::<f32>(4 * dim);
        let rot = |t: usize| {
            let r = if c.has_qk_norm {
                0.5 / (1. / dim as f32 + c.rms_norm_eps).sqrt()
            } else {
                1.
            };
            let angle = (PAGE - 1 + t) as f32;
            (r * angle.cos(), r * angle.sin())
        };
        let bf = |x: f32| half::bf16::from_f32(x).to_f32();
        let q = work.query.read::<f32>(4 * dim);
        for t in 0..2 {
            let (x, y) = rot(t);
            for h in 0..2 {
                let sign = 1.0 - 2.0 * h as f32;
                let off = (2 * t + h) * dim;
                assert!((q[off + c.rotary_dim() / 2] - sign * y).abs() < 1e-4);
                let mut sum = 0.;
                let mut mass = (PAGE - 1) as f32;
                for s in 0..=t {
                    let (kx, ky) = rot(s);
                    let weight = (sign * (x * bf(kx) + y * bf(ky)) / (dim as f32).sqrt()).exp();
                    sum += weight * (value[s * dim] + if c.has_qkv_bias { 0.5 } else { 0. });
                    mass += weight;
                }
                let mut expected = sum / mass;
                if c.attn_output_gate {
                    expected /= 1.0 + (-sign).exp();
                }
                for &v in &got[off..off + dim] {
                    assert!(
                        (v - expected).abs() < 1e-4,
                        "dim={dim} t={t} h={h}: {v} vs {expected}"
                    );
                }
            }
        }
    }
    Ok(())
}
