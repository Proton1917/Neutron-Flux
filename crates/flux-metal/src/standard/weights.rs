//! Metal bindings for a Standard Safetensors checkpoint. Large matrices stay
//! in their native packed layout. Small scalar parameters are promoted to f32.
use anyhow::{Context, Result, ensure};
use flux_models::standard::{Checkpoint, Config, Tensor};
use half::{bf16, f16};
use safetensors::Dtype;

use crate::{
    Memory,
    dense::{Affine, Matrix},
    device::{Buffer, Gpu},
};

pub(super) struct Weights<'a> {
    pub(super) c: &'a Config,
    pub(super) checkpoint: &'a Checkpoint,
    gpu: &'a Gpu,
    shards: Vec<Buffer>,
}

impl<'a> Weights<'a> {
    pub(super) fn open(gpu: &'a Gpu, checkpoint: &'a Checkpoint) -> Result<Self> {
        ensure!(
            checkpoint.stats.text <= Memory::read()?.headroom(),
            "Standard 权重超过当前低压力内存余量"
        );
        let shards = checkpoint
            .shards
            .iter()
            .enumerate()
            .map(|(i, shard)| {
                gpu.map(shard.data.clone())
                    .with_context(|| format!("映射 Standard 权重分片 {i}"))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            c: &checkpoint.config,
            checkpoint,
            gpu,
            shards,
        })
    }

    pub(super) fn has(&self, name: &str) -> bool {
        self.checkpoint.tensors.contains_key(name)
    }

    fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.checkpoint
            .tensors
            .get(name)
            .with_context(|| format!("缺少 Standard 张量 {name}"))
    }

    fn checked(&self, name: &str, shape: &[usize], dtype: Dtype) -> Result<(&Tensor, usize)> {
        let t = self.tensor(name)?;
        ensure!(
            t.dtype == dtype && t.shape == shape,
            "{name} 需要 {dtype:?} {shape:?}，实际为 {:?} {:?}",
            t.dtype,
            t.shape
        );
        let bytes = shape
            .iter()
            .try_fold(dtype.bitsize() / 8, |n, &d| n.checked_mul(d));
        let shard = self
            .checkpoint
            .shards
            .get(t.shard)
            .context("无效的 Standard 分片")?;
        let offset = shard.offset.checked_add(t.offset).context("张量偏移溢出")?;
        ensure!(
            dtype.bitsize().is_multiple_of(8)
                && t.size != 0
                && bytes == Some(t.size)
                && offset
                    .checked_add(t.size)
                    .is_some_and(|end| end <= shard.data.len()),
            "{name} 字节数或分片范围无效"
        );
        Ok((t, offset))
    }

    pub(super) fn get(&self, name: &str, shape: &[usize], dtype: Dtype) -> Result<Buffer> {
        let (t, offset) = self.checked(name, shape, dtype)?;
        if offset.is_multiple_of(16) {
            return Ok(self.shards[t.shard].range(offset, t.size));
        }
        // Safetensors permits non-aligned payloads. Give Metal vector loads
        // an aligned base address without modifying the read-only checkpoint.
        ensure!(
            Memory::pressure_level()? == 1,
            "对齐 {name} 时系统内存压力升高"
        );
        let copy = self.gpu.alloc(t.size)?;
        copy.write(self.checkpoint.data(t));
        Ok(copy)
    }

    pub(super) fn vector(&self, name: &str, width: usize) -> Result<Buffer> {
        self.floats(name, &[width])
    }

    pub(super) fn floats(&self, name: &str, shape: &[usize]) -> Result<Buffer> {
        let dtype = self.tensor(name)?.dtype;
        ensure!(
            matches!(dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32),
            "{name} 需要 BF16、FP16 或 FP32 参数，实际为 {dtype:?}"
        );
        let (t, _) = self.checked(name, shape, dtype)?;
        let data = self.checkpoint.data(t);
        let n = data.len() / (dtype.bitsize() / 8);
        ensure!(n <= 2 * 1024 * 1024, "{name} 超出 Metal 辅助参数大小上限");
        let buf = self.gpu.alloc(n * size_of::<f32>())?;
        if dtype == Dtype::F32 {
            buf.write(data);
        } else {
            let values: Vec<f32> = data
                .chunks_exact(2)
                .map(|pair| {
                    let bits = u16::from_le_bytes([pair[0], pair[1]]);
                    if dtype == Dtype::BF16 {
                        bf16::from_bits(bits).to_f32()
                    } else {
                        f16::from_bits(bits).to_f32()
                    }
                })
                .collect();
            buf.write(&values);
        }
        Ok(buf)
    }

    pub(super) fn matrix(&self, prefix: &str, outputs: usize, inputs: usize) -> Result<Matrix> {
        // Matrix kernels use u32 indices in the original, unpacked shape.
        ensure!(
            inputs > 0
                && inputs.is_multiple_of(64)
                && outputs > 0
                && inputs
                    .checked_mul(outputs)
                    .is_some_and(|n| u32::try_from(n).is_ok()),
            "{prefix} 投影维度超出 Metal 范围 [{outputs}, {inputs}]"
        );
        let name = format!("{prefix}.weight");
        let t = self.tensor(&name)?;
        if t.dtype == Dtype::BF16 {
            return Ok(Matrix {
                weight: self.get(&name, &[outputs, inputs], Dtype::BF16)?,
                affine: None,
                outputs,
                inputs,
            });
        }

        // MLX can use a different bit width or group size for the router.
        // Read each projection independently of the global quantization hint.
        ensure!(
            t.dtype == Dtype::U32,
            "{name} 需要 BF16 或 MLX 仿射打包的 U32，实际为 {:?}",
            t.dtype
        );
        let scale_name = format!("{prefix}.scales");
        let scale = self.tensor(&scale_name)?;
        let words = t.shape.get(1).copied().unwrap_or(0);
        let groups = scale.shape.get(1).copied().unwrap_or(0);
        let bits = words.checked_mul(32).context("MLX 打包宽度溢出")? / inputs;
        ensure!(
            matches!(bits, 4 | 8)
                && words == inputs * bits / 32
                && groups > 0
                && inputs.is_multiple_of(groups)
                && matches!(inputs / groups, 32 | 64 | 128)
                && matches!(scale.dtype, Dtype::F16 | Dtype::BF16),
            "{prefix} 需要 MLX 仿射 W4/W8、G32/G64/G128 与 FP16 或 BF16 系数"
        );
        let shape = [outputs, groups];
        Ok(Matrix {
            weight: self.get(&name, &[outputs, words], Dtype::U32)?,
            affine: Some(Affine {
                scale: self.get(&scale_name, &shape, scale.dtype)?,
                bias: self.get(&format!("{prefix}.biases"), &shape, scale.dtype)?,
                bits,
                group: inputs / groups,
                fp16: scale.dtype == Dtype::F16,
            }),
            inputs,
            outputs,
        })
    }
}
