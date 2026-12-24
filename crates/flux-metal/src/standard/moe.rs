//! 路由专家表保留原始分片中的 GPU 地址。共享专家固定在最后，不参与 Top-K。
use super::Weights;
use crate::{
    dense::Matrix,
    device::{Buffer, Encoder, Gpu},
};
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use flux_models::{Architecture, standard::Config};
use safetensors::Dtype;

// 与 standard_moe.metal 的 ExpertProjection 共享布局。
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Projection {
    weight: u64,
    scales: u64,
    biases: u64,
    bits: u32,
    group_size: u32,
    fp16: u32,
    reserved: u32,
}

const _: () = assert!(size_of::<Projection>() == 40);

#[derive(Default)]
struct Resources(Vec<Buffer>);

impl Resources {
    fn retain(&mut self, buffer: Buffer) -> u64 {
        let addr = buffer.gpu_address();
        if !self
            .0
            .iter()
            .any(|b| b.resource_id() == buffer.resource_id())
        {
            self.0.push(buffer);
        }
        addr
    }

    // MLX switch_mlp 按专家堆叠；HF 可以分开保存专家或合并 gate_up。
    fn fill(
        &mut self,
        w: &Weights<'_>,
        table: &mut [[Projection; 3]],
        prefix: &str,
        hidden: usize,
        width: usize,
        stacked: bool,
    ) -> Result<()> {
        let n = table.len();
        let fused = stacked && w.has(&format!("{prefix}.gate_up_proj"));
        for (j, (kind, out, input)) in [
            ("gate", width, hidden),
            ("up", width, hidden),
            ("down", hidden, width),
        ]
        .into_iter()
        .enumerate()
        {
            // HF 合并权重按 [expert, gate | up, input] 排列。只绑定一次，
            // 避免未对齐分片为了 up 再复制整张 gate_up 矩阵。
            if fused && j == 1 {
                continue;
            }
            let name = if fused {
                format!(
                    "{prefix}.{}",
                    if j == 2 { "down_proj" } else { "gate_up_proj" }
                )
            } else {
                format!("{prefix}.{kind}_proj.weight")
            };
            let shape = |cols| {
                if stacked {
                    vec![n, if fused && j < 2 { 2 * out } else { out }, cols]
                } else {
                    vec![out, cols]
                }
            };
            let tensor = |key: &str| {
                w.checkpoint
                    .tensors
                    .get(key)
                    .with_context(|| format!("缺少专家权重 {key}"))
            };
            let raw = tensor(&name)?;
            let mut projection = Projection::zeroed();
            let mut stride_meta = 0;
            if raw.dtype == Dtype::U32 && !fused {
                let scale = format!("{prefix}.{kind}_proj.scales");
                let bias = format!("{prefix}.{kind}_proj.biases");
                let meta = tensor(&scale)?;
                let words = raw.shape.last().copied().unwrap_or(0);
                let groups = meta.shape.last().copied().unwrap_or(0);
                let bits = words.checked_mul(32).context("专家权重宽度溢出")? / input;
                ensure!(
                    matches!(bits, 4 | 8)
                        && words == input * bits / 32
                        && groups > 0
                        && input.is_multiple_of(groups)
                        && matches!(input / groups, 32 | 64 | 128)
                        && matches!(meta.dtype, Dtype::F16 | Dtype::BF16),
                    "{name} 需要 MLX affine 4/8bit、32/64/128 分组和 FP16 或 BF16 系数"
                );
                projection.bits = bits as u32;
                projection.group_size = (input / groups) as u32;
                projection.fp16 = u32::from(meta.dtype == Dtype::F16);
                projection.weight = self.retain(w.get(&name, &shape(words), raw.dtype)?);
                projection.scales = self.retain(w.get(&scale, &shape(groups), meta.dtype)?);
                projection.biases = self.retain(w.get(&bias, &shape(groups), meta.dtype)?);
                stride_meta = out * groups * 2;
            } else {
                ensure!(
                    matches!(raw.dtype, Dtype::BF16 | Dtype::F16),
                    "{name} 不支持 {:?} 专家权重",
                    raw.dtype
                );
                projection.bits = 16;
                projection.fp16 = u32::from(raw.dtype == Dtype::F16);
                projection.weight = self.retain(w.get(&name, &shape(input), raw.dtype)?);
            }
            let stride = out * input * projection.bits as usize / 8;
            for (id, entry) in table.iter_mut().enumerate() {
                let gate_up = fused && j == 0;
                let index = if gate_up { 2 * id } else { id };
                entry[j] = Projection {
                    weight: projection.weight + (index * stride) as u64,
                    scales: projection.scales + (id * stride_meta) as u64,
                    biases: projection.biases + (id * stride_meta) as u64,
                    ..projection
                };
                if gate_up {
                    entry[1] = Projection {
                        weight: entry[0].weight + stride as u64,
                        ..entry[0]
                    };
                }
            }
        }
        Ok(())
    }
}

pub(super) struct MoeScratch {
    logits: Buffer,
    shared: Buffer,
    indices: Buffer,
    weights: Buffer,
    activated: Buffer,
}

impl MoeScratch {
    pub(super) fn new(gpu: &Gpu, rows: usize, c: &Config) -> Result<Self> {
        let slots = c.num_experts_per_tok + 1;
        let alloc = |width: usize| gpu.alloc(rows * width * 4);
        Ok(Self {
            logits: alloc(c.num_experts)?,
            shared: alloc(1)?,
            indices: alloc(slots)?,
            weights: alloc(slots)?,
            activated: alloc(slots * c.moe_intermediate_size)?,
        })
    }
}

pub(super) struct Moe {
    router: Matrix,
    shared_gate: Option<Matrix>,
    experts: Buffer,
    resources: Resources,
    top_k: usize,
    normalize: bool,
    width: usize,
}
impl Moe {
    pub(super) fn load(gpu: &Gpu, w: &Weights<'_>, prefix: &str, c: &Config) -> Result<Self> {
        let n = c.num_experts;
        let top_k = c.num_experts_per_tok;
        let width = c.moe_intermediate_size;
        let h = c.hidden_size;
        ensure!(
            (1..=256).contains(&n)
                && (1..=n.min(16)).contains(&top_k)
                && (64..=65536).contains(&width)
                && width.is_multiple_of(64)
                && (64..=65536).contains(&h)
                && h.is_multiple_of(64),
            "{prefix} 专家维度或 Top-K 超出 Metal 范围"
        );
        let router = w.matrix(&format!("{prefix}.gate"), n, h)?;
        let shared_gate = if c.architecture == Architecture::Qwen35 {
            Some(w.matrix(&format!("{prefix}.shared_expert_gate"), 1, h)?)
        } else {
            None
        };
        let mut table = vec![[Projection::zeroed(); 3]; n + usize::from(shared_gate.is_some())];
        let mut resources = Resources::default();
        if w.has(&format!("{prefix}.switch_mlp.gate_proj.weight")) {
            resources.fill(
                w,
                &mut table[..n],
                &format!("{prefix}.switch_mlp"),
                h,
                width,
                true,
            )?;
        } else if w.has(&format!("{prefix}.experts.gate_up_proj")) {
            resources.fill(
                w,
                &mut table[..n],
                &format!("{prefix}.experts"),
                h,
                width,
                true,
            )?;
        } else {
            for (i, entry) in table[..n].iter_mut().enumerate() {
                resources.fill(
                    w,
                    std::slice::from_mut(entry),
                    &format!("{prefix}.experts.{i}"),
                    h,
                    width,
                    false,
                )?;
            }
        }
        if shared_gate.is_some() {
            resources.fill(
                w,
                &mut table[n..],
                &format!("{prefix}.shared_expert"),
                h,
                width,
                false,
            )?;
        }
        let experts = gpu.alloc(size_of_val(table.as_slice()))?;
        experts.write(&table);
        Ok(Self {
            router,
            shared_gate,
            experts,
            resources,
            top_k,
            normalize: c.norm_topk_prob || c.architecture == Architecture::Qwen35,
            width,
        })
    }

    pub(super) fn encode(
        &self,
        enc: &Encoder<'_>,
        s: &MoeScratch,
        input: &Buffer,
        output: &Buffer,
        rows: usize,
    ) {
        let h = self.router.inputs;
        let shared = usize::from(self.shared_gate.is_some());
        let slots = self.top_k + shared;
        self.router.encode(enc, input, &s.logits, rows);
        if let Some(gate) = &self.shared_gate {
            gate.encode(enc, input, &s.shared, rows);
        }
        enc.dispatch(
            "standard_moe_route",
            &[&s.logits, &s.shared, &s.indices, &s.weights],
            &[
                self.router.outputs as u32,
                self.top_k as u32,
                shared as u32,
                self.normalize as u32,
            ],
            [rows, 1, 1],
            32,
        );
        for shard in &self.resources.0 {
            enc.use_resource(shard, false);
        }
        let dims = [h as u32, self.width as u32, slots as u32, 0];
        enc.dispatch(
            "standard_moe_up",
            &[&self.experts, &s.indices, input, &s.activated],
            &dims,
            [self.width / 4, slots, rows],
            128,
        );
        enc.dispatch(
            "standard_moe_down",
            &[&self.experts, &s.indices, &s.weights, &s.activated, output],
            &dims,
            [h / 4, rows, 1],
            128,
        );
    }
}

#[test]
#[ignore = "需要 Apple Silicon 和 Metal，无需下载权重"]
fn standard_moe_routing_and_projection() -> Result<()> {
    const H: usize = 128;
    let gpu = Gpu::new()?;
    let config = Config::from_json(&serde_json::json!({
        "model_type":"qwen3_moe", "hidden_size":H, "num_attention_heads":1,
        "num_hidden_layers":1, "vocab_size":256, "num_experts":3,
        "num_experts_per_tok":2, "moe_intermediate_size":H
    }))?;
    let scratch = MoeScratch::new(&gpu, 2, &config)?;
    let bf16 = |x| half::bf16::from_f32(x).to_bits();
    let matrix = |coeffs: &[f32]| -> Result<Matrix> {
        let mut data = vec![0u16; coeffs.len() * H];
        for (row, value) in coeffs.iter().enumerate() {
            data[row * H] = bf16(*value);
        }
        let weight = gpu.alloc(data.len() * 2)?;
        weight.write(&data);
        Ok(Matrix {
            weight,
            affine: None,
            outputs: coeffs.len(),
            inputs: H,
        })
    };
    let mut resources = Resources::default();
    let mut one = [0.; H];
    one[0] = 1.;
    let identity = Projection {
        weight: resources.retain(matrix(&one)?.weight),
        bits: 16,
        ..Projection::zeroed()
    };
    // 第一通道的 up 投影系数分别为 1、2、3、4。交错使用 MLX 4/8 位格式。
    let scales = gpu.alloc(H * 2 * 2)?;
    scales.write(&[bf16(1.); H * 2]);
    let biases = gpu.alloc(H * 2 * 2)?;
    biases.write(&[bf16(-8.); H * 2]);
    let scales = resources.retain(scales);
    let biases = resources.retain(biases);
    let mut entries = [[identity; 3]; 4];
    for (i, item) in entries.iter_mut().enumerate() {
        let bits = if i % 2 == 0 { 4 } else { 8 };
        let mut data = vec![if bits == 4 { 0x88888888u32 } else { 0x08080808 }; H * H * bits / 32];
        data[0] += i as u32 + 1;
        let weight = gpu.alloc(data.len() * 4)?;
        weight.write(&data);
        item[1] = Projection {
            weight: resources.retain(weight),
            scales,
            biases,
            bits: bits as u32,
            group_size: 64,
            ..Projection::zeroed()
        };
    }
    let experts = gpu.alloc(size_of_val(&entries))?;
    experts.write(&entries);
    let mut moe = Moe {
        router: matrix(&[-1., 0., 1.])?,
        shared_gate: Some(matrix(&[1.])?),
        experts,
        resources,
        top_k: 2,
        normalize: true,
        width: H,
    };
    let input = gpu.alloc(2 * H * 4)?;
    let output = gpu.alloc(input.len())?;
    let mut x = [0f32; 2 * H];
    x[0] = 1.;
    x[H] = -1.;
    input.write(&x);
    for normalized in [true, false] {
        if !normalized {
            moe.shared_gate = None;
            moe.normalize = false;
        }
        let enc = gpu.encoder()?;
        moe.encode(&enc, &scratch, &input, &output, 2);
        enc.finish()?;
        let indices = scratch.indices.read::<u32>(if normalized { 6 } else { 4 });
        assert_eq!(
            indices,
            if normalized {
                vec![2, 1, 3, 0, 1, 3]
            } else {
                vec![2, 1, 0, 1]
            }
        );
        let actual = output.read::<f32>(2 * H);
        for (r, v) in [1f32, -1.].into_iter().enumerate() {
            let first = if r == 0 { 3. } else { 1. };
            let sigmoid = 1. / (1. + (-v).exp());
            let e = 1f32.exp();
            let routed = (first * e + 2.) / (e + 1. + if normalized { 0. } else { 1. / e });
            let shared = if normalized { 4. * sigmoid } else { 0. };
            let expected = (routed + shared) * sigmoid * v * v;
            assert!(
                (actual[r * H] - expected).abs() < 1e-4,
                "row {r}: {} vs {expected}",
                actual[r * H]
            );
            assert!(actual[r * H + 1..(r + 1) * H].iter().all(|v| *v == 0.));
        }
    }
    Ok(())
}
