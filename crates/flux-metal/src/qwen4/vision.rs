use std::collections::VecDeque;

use anyhow::Result;
use flux_models::vision::{Image, VisionConfig};
use half::bf16;
use safetensors::Dtype;

use super::weights::{HostTensor, Mapped};
use crate::device::{Buffer, Encoder, Gpu, Submission};

pub(super) struct Vision {
    pub(super) config: VisionConfig,
    mlx: bool,
    patch: Layer,
    position: HostTensor,
    blocks: Vec<Block>,
    merger: Mlp,
}

struct Block {
    norm: Layer,
    qkv: Layer,
    projection: Layer,
    mlp: Mlp,
}

struct Mlp {
    norm: Layer,
    up: Layer,
    down: Layer,
}

struct Layer<T = HostTensor> {
    weight: T,
    bias: T,
    outputs: usize,
    inputs: usize,
}

// 视觉内核直接以字节对齐打包类型读取原始权重，所有检查点分片均可零拷贝映射。
fn bind(gpu: &Gpu, tensor: &HostTensor) -> Result<Buffer> {
    tensor.bind(gpu)
}

impl Layer {
    fn bind(&self, gpu: &Gpu) -> Result<Layer<Buffer>> {
        Ok(Layer {
            weight: bind(gpu, &self.weight)?,
            bias: bind(gpu, &self.bias)?,
            inputs: self.inputs,
            outputs: self.outputs,
        })
    }
}

const MODE_FP32: u32 = 0;
const MODE_QKV: u32 = 1;
const MODE_RESIDUAL_FP32: u32 = 2;
const MODE_GELU_TANH: u32 = 3;
const MODE_GELU_EXACT: u32 = 4;
const MODE_BF16: u32 = 5;

impl Layer<Buffer> {
    fn normalize(&self, enc: &Encoder<'_>, x: &Buffer, out: &Buffer, rows: usize) {
        enc.dispatch(
            "vision_norm",
            &[x, &self.weight, &self.bias, out],
            &[self.outputs as u32],
            [rows, 1, 1],
            32,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn project(
        &self,
        enc: &Encoder<'_>,
        x: &Buffer,
        out: &Buffer,
        rows: usize,
        rows_per_head: usize,
        in_stride: usize,
        out_stride: usize,
        mode: u32,
    ) {
        let (kernel, tile_n) = if cfg!(metal4) && enc.has_pipeline("vision_linear_mpp") {
            ("vision_linear_mpp", 64)
        } else {
            ("vision_linear", 32)
        };
        enc.dispatch(
            kernel,
            &[x, &self.weight, &self.bias, out],
            &[
                self.inputs as u32,
                self.outputs as u32,
                rows as u32,
                rows_per_head as u32,
                in_stride as u32,
                out_stride as u32,
                mode,
            ],
            [self.outputs.div_ceil(tile_n), rows.div_ceil(64), 1],
            128,
        );
    }
}

impl Vision {
    pub(super) fn load(weights: &Mapped<'_>, config: &VisionConfig) -> Result<Self> {
        let mlx = weights.mlx();
        let root = if mlx { "vision_tower" } else { "model.visual" };
        let tensor = |name: &str, shape: &[usize]| {
            weights.host(&format!("{root}.{name}"), Dtype::BF16, shape)
        };
        let layer = |name: &str, shape: &[usize]| -> Result<Layer> {
            Ok(Layer {
                weight: tensor(&format!("{name}.weight"), shape)?,
                bias: tensor(&format!("{name}.bias"), &shape[..1])?,
                outputs: shape[0],
                inputs: shape[1..].iter().product(),
            })
        };
        let h = config.hidden_size;
        let f = config.intermediate_size;
        let mut blocks = Vec::with_capacity(config.depth);
        for i in 0..config.depth {
            let b = format!("blocks.{i}");
            blocks.push(Block {
                norm: layer(&format!("{b}.norm1"), &[h])?,
                qkv: layer(&format!("{b}.attn.qkv"), &[3 * h, h])?,
                projection: layer(&format!("{b}.attn.proj"), &[h, h])?,
                mlp: Mlp {
                    norm: layer(&format!("{b}.norm2"), &[h])?,
                    up: layer(&format!("{b}.mlp.linear_fc1"), &[f, h])?,
                    down: layer(&format!("{b}.mlp.linear_fc2"), &[h, f])?,
                },
            });
        }
        let p = config.patch_size;
        let c = config.in_channels;
        let t = config.temporal_patch_size;
        let patch = if mlx {
            [h, t, p, p, c]
        } else {
            [h, c, t, p, p]
        };
        let merged = h * config.spatial_merge_size.pow(2);
        Ok(Self {
            config: config.clone(),
            mlx,
            patch: layer("patch_embed.proj", &patch)?,
            position: tensor("pos_embed.weight", &[config.num_position_embeddings, h])?,
            blocks,
            merger: Mlp {
                norm: layer("merger.norm", &[h])?,
                up: layer("merger.linear_fc1", &[merged, merged])?,
                down: layer("merger.linear_fc2", &[config.out_hidden_size, merged])?,
            },
        })
    }

    pub(super) fn encode(
        &self,
        gpu: &Gpu,
        image: &Image,
        check: &impl Fn() -> Result<()>,
    ) -> Result<Vec<bf16>> {
        let cfg = &self.config;
        let tokens = image.token_count();
        let merge_area = cfg.spatial_merge_size.pow(2);
        let n = tokens * merge_area;
        let h = cfg.hidden_size;
        let f_stride = cfg.intermediate_size.next_multiple_of(64);
        // 保持 FP32 激活与残差流确保精度，按合并后 64 token 对齐供 Metal 4 MPP 块读取。
        let rows = tokens.next_multiple_of(64) * merge_area;
        let state = gpu.alloc(rows * h * 4)?;
        let scratch =
            gpu.alloc((rows * h).max(tokens.next_multiple_of(64) * cfg.out_hidden_size) * 4)?;
        let qkv = gpu.alloc(rows * (3 * h).max(1536) * 4)?;
        let rope = gpu.alloc(n * (h / cfg.num_heads) * 4)?;
        let tile = rows.min(4608);
        let inner = gpu.alloc(tile * f_stride * 4)?;
        // 大图按查询分块以便及时响应取消，每块仍遍历全部键值。
        let chunk = ((1_usize << 25) / rows / 32 * 32).max(32);
        let rgb = gpu.alloc(image.rgb.len())?;
        rgb.write(&image.rgb);
        let patch = self.patch.bind(gpu)?;
        let position = bind(gpu, &self.position)?;
        let w = (image.width / cfg.patch_size) as u32;
        let height = (image.height / cfg.patch_size) as u32;
        let mut params = vec![w, height, self.mlx as u32];
        params.extend(cfg.image_mean.map(f32::to_bits));
        params.extend(cfg.image_std.map(f32::to_bits));
        let enc = gpu.encoder()?;
        enc.dispatch("vision_patches", &[&rgb, &qkv], &params, [n, 1, 1], 128);
        patch.project(&enc, &qkv, &state, n, 0, patch.inputs, h, MODE_FP32);
        enc.dispatch(
            "vision_position",
            &[&state, &position, &rope],
            &[
                w,
                height,
                cfg.num_position_embeddings.isqrt() as u32,
                cfg.rope_theta.to_bits(),
            ],
            [n, 1, 1],
            128,
        );
        let mut inflight: VecDeque<(Submission, Vec<Buffer>)> = VecDeque::with_capacity(3);
        inflight.push_back((enc.submit(), vec![rgb, patch.weight, patch.bias, position]));

        for block in &self.blocks {
            check()?;
            if inflight.len() >= 2
                && let Some((submission, _held)) = inflight.pop_front()
            {
                submission.wait()?;
            }
            let norm = block.norm.bind(gpu)?;
            let attention = block.qkv.bind(gpu)?;
            let projection = block.projection.bind(gpu)?;
            let mlp_norm = block.mlp.norm.bind(gpu)?;
            let up = block.mlp.up.bind(gpu)?;
            let down = block.mlp.down.bind(gpu)?;
            let mut enc = gpu.encoder()?;
            norm.normalize(&enc, &state, &scratch, n);
            attention.project(&enc, &scratch, &qkv, n, rows, h, 3 * h, MODE_QKV);
            enc.dispatch(
                "vision_rotate",
                &[&qkv, &rope],
                &[n as u32, rows as u32],
                [
                    (n * (h / cfg.num_heads / 2)).div_ceil(128),
                    2 * cfg.num_heads,
                    1,
                ],
                128,
            );
            for first in (0..n).step_by(chunk) {
                if first > 0 {
                    let sub = enc.submit();
                    sub.wait()?;
                    check()?;
                    enc = gpu.encoder()?;
                }
                enc.dispatch(
                    "vision_attention",
                    &[&qkv, &scratch],
                    &[n as u32, first as u32, rows as u32],
                    [(n - first).min(chunk).div_ceil(32), cfg.num_heads, 1],
                    128,
                );
            }
            for first in (0..n).step_by(tile) {
                if first > 0 {
                    let sub = enc.submit();
                    sub.wait()?;
                    check()?;
                    enc = gpu.encoder()?;
                }
                let count = tile.min(n - first);
                let x = state.slice(first * h * 4);
                let y = scratch.slice(first * h * 4);
                projection.project(&enc, &y, &x, count, 0, h, h, MODE_RESIDUAL_FP32);
                mlp_norm.normalize(&enc, &x, &y, count);
                up.project(&enc, &y, &inner, count, 0, h, f_stride, MODE_GELU_TANH);
                down.project(&enc, &inner, &x, count, 0, f_stride, h, MODE_RESIDUAL_FP32);
            }
            let held = vec![
                norm.weight,
                norm.bias,
                attention.weight,
                attention.bias,
                projection.weight,
                projection.bias,
                mlp_norm.weight,
                mlp_norm.bias,
                up.weight,
                up.bias,
                down.weight,
                down.bias,
            ];
            inflight.push_back((enc.submit(), held));
        }
        let norm = self.merger.norm.bind(gpu)?;
        let up = self.merger.up.bind(gpu)?;
        let down = self.merger.down.bind(gpu)?;
        let enc = gpu.encoder()?;
        norm.normalize(&enc, &state, &scratch, n);
        up.project(
            &enc,
            &scratch,
            &qkv,
            tokens,
            0,
            up.inputs,
            up.outputs,
            MODE_GELU_EXACT,
        );
        down.project(
            &enc,
            &qkv,
            &scratch,
            tokens,
            0,
            down.inputs,
            cfg.out_hidden_size,
            MODE_BF16,
        );
        enc.finish()?;
        while let Some((submission, _held)) = inflight.pop_front() {
            submission.wait()?;
        }
        let size = tokens * cfg.out_hidden_size;
        Ok(scratch.read(size))
    }
}

#[test]
#[ignore = "通过 NEUTRON_FLUX_MODEL 和 NEUTRON_FLUX_VISION_REFERENCE 指定模型及 vision_reference.py 生成的样本"]
fn vision_matches_pytorch() -> Result<()> {
    use std::{env, fs, path::PathBuf, time::Instant};

    use anyhow::{Context, ensure};
    use flux_models::qwen4::Model;
    use objc2::rc::autoreleasepool;
    use safetensors::SafeTensors;

    let root = PathBuf::from(env::var_os("NEUTRON_FLUX_MODEL").context("set NEUTRON_FLUX_MODEL")?);
    let path = env::var_os("NEUTRON_FLUX_VISION_REFERENCE")
        .context("set NEUTRON_FLUX_VISION_REFERENCE")?;
    let bytes = fs::read(path)?;
    let reference = SafeTensors::deserialize(&bytes)?;
    let pixels = reference.tensor("rgb")?;
    let expected = reference.tensor("embeddings")?;
    let cfg = VisionConfig::open(&root)?.context("缺少视觉配置")?;
    let factor = cfg.patch_size * cfg.spatial_merge_size;
    let &[height, width, 3] = pixels.shape() else {
        anyhow::bail!("需要 RGB 图像")
    };
    ensure!(
        pixels.dtype() == Dtype::U8
            && height.is_multiple_of(factor)
            && width.is_multiple_of(factor),
        "参考图像格式有误"
    );
    let image = Image {
        start: 0,
        width,
        height,
        rgb: pixels.data().into(),
        columns: width / factor,
        rows: height / factor,
    };
    let tokens = image.token_count();
    ensure!(
        expected.dtype() == Dtype::BF16 && expected.shape() == [tokens, cfg.out_hidden_size],
        "图像嵌入形状有误"
    );
    let model = Model::open(&root)?;
    let gpu = Gpu::new()?;
    let weights = Mapped::new(&gpu, &model, false, 0);
    let vision = Vision::load(&weights, &cfg)?;
    let start = Instant::now();
    let actual = autoreleasepool(|_| vision.encode(&gpu, &image, &|| Ok(())))?;
    let elapsed = start.elapsed();
    let expected: &[bf16] = bytemuck::try_cast_slice(expected.data()).unwrap();
    assert_eq!(actual.len(), expected.len());
    let mut max_relative = 0.0_f64;
    let mut exact = 0;
    for (a, b) in actual
        .chunks_exact(cfg.out_hidden_size)
        .zip(expected.chunks_exact(cfg.out_hidden_size))
    {
        let mut delta = 0.;
        let mut norm = 0.;
        for (&x, &y) in a.iter().zip(b) {
            exact += usize::from(x == y);
            delta += (x.to_f64() - y.to_f64()).powi(2);
            norm += y.to_f64().powi(2);
        }
        let relative = (delta / norm).sqrt();
        ensure!(relative.is_finite(), "图像嵌入含异常值");
        max_relative = max_relative.max(relative);
    }
    println!(
        "{width}×{height}, {tokens} tokens, {elapsed:?}, {exact}/{} identical, max relative L2 {max_relative:.6}",
        actual.len()
    );
    ensure!(
        max_relative < 0.005,
        "视觉编码器与 PyTorch 的逐 token 相对误差过大"
    );
    Ok(())
}
