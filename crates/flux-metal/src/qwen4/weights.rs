use std::{cell::OnceCell, ops::Range, sync::Arc};

use anyhow::{Context, Result, ensure};
use flux_models::qwen4::{HIDDEN, Model as Checkpoint, TEXT, VOCAB};
use half::bf16;
use memmap2::Mmap;
use safetensors::Dtype;

use crate::dense::{Affine, Matrix};
use crate::device::{Buffer, Gpu};

pub(crate) struct Mapped<'a> {
    model: &'a Checkpoint,
    gpu: &'a Gpu,
    spans: Vec<Vec<Span>>,
}

#[derive(Clone)]
pub(super) struct HostTensor {
    map: Arc<Mmap>,
    bytes: Range<usize>,
}

impl HostTensor {
    fn open(model: &Checkpoint, name: &str, dtype: Dtype, shape: &[usize]) -> Result<Self> {
        let t = model.tensor(name, dtype, shape)?;
        let map = model.shards[t.shard]
            .map
            .as_ref()
            .context("缺少权重分片")?
            .clone();
        Ok(Self {
            map,
            bytes: t.offset..t.offset + t.bytes,
        })
    }

    pub fn data(&self) -> &[u8] {
        &self.map[self.bytes.clone()]
    }

    pub fn bind(&self, gpu: &Gpu) -> Result<Buffer> {
        gpu.map_range(self.map.clone(), self.bytes.start, self.bytes.len())
    }
}

struct Span {
    bytes: Range<usize>,
    buffer: OnceCell<Buffer>,
    packed: bool,
}

#[derive(Clone)]
pub(super) struct Embedding {
    words: HostTensor,
    metadata: Option<(HostTensor, HostTensor)>,
}

impl Embedding {
    pub fn open(model: &Checkpoint) -> Result<Self> {
        let open = |field, dtype, width| {
            HostTensor::open(
                model,
                &format!("{TEXT}.embed_tokens.{field}"),
                dtype,
                &[VOCAB, width],
            )
        };
        if model.mlx() {
            Ok(Self {
                words: open("weight", Dtype::U32, HIDDEN / 8)?,
                metadata: Some((
                    open("scales", Dtype::BF16, HIDDEN / 64)?,
                    open("biases", Dtype::BF16, HIDDEN / 64)?,
                )),
            })
        } else {
            Ok(Self {
                words: open("weight", Dtype::BF16, HIDDEN)?,
                metadata: None,
            })
        }
    }

    pub fn gather(&self, tokens: &[u32], out: &Buffer) {
        for (i, &id) in tokens.iter().enumerate() {
            if let Some((scales, biases)) = &self.metadata {
                let mut values = [bf16::ZERO; HIDDEN];
                let start = id as usize * HIDDEN / 2;
                let packed = &self.words.data()[start..start + HIDDEN / 2];
                for (index, group) in values.chunks_exact_mut(64).enumerate() {
                    let at = (id as usize * (HIDDEN / 64) + index) * 2;
                    let coefficient = |data: &HostTensor| {
                        bytemuck::pod_read_unaligned::<bf16>(&data.data()[at..at + 2]).to_f32()
                    };
                    let scale = coefficient(scales);
                    let bias = coefficient(biases);
                    for (pair, &q) in group.chunks_exact_mut(2).zip(&packed[index * 32..]) {
                        pair[0] = bf16::from_f32(f32::from(q & 15) * scale + bias);
                        pair[1] = bf16::from_f32(f32::from(q >> 4) * scale + bias);
                    }
                }
                out.write_at(i * HIDDEN * 2, &values);
            } else {
                let start = id as usize * HIDDEN * 2;
                out.write_at(
                    i * HIDDEN * 2,
                    &self.words.data()[start..start + HIDDEN * 2],
                );
            }
        }
    }
}

impl<'a> Mapped<'a> {
    pub(crate) fn new(
        gpu: &'a Gpu,
        model: &'a Checkpoint,
        mtp: bool,
        resident_layers: usize,
    ) -> Self {
        let mut spans: Vec<Vec<Span>> = (0..model.shards.len()).map(|_| Vec::new()).collect();
        let mut tensors: Vec<_> = model.device_tensors(mtp, resident_layers).collect();
        tensors.sort_unstable_by_key(|t| (t.shard, t.offset));
        // 同一文件中的视觉权重、稀疏查找表和整张词嵌入表留在设备映射以外。
        for tensor in tensors {
            let list = &mut spans[tensor.shard];
            let end = tensor.offset + tensor.bytes;
            if let Some(last) = list.last_mut()
                && tensor.offset == last.bytes.end
                && tensor.packed_expert == last.packed
            {
                last.bytes.end = end;
            } else {
                list.push(Span {
                    bytes: tensor.offset..end,
                    buffer: OnceCell::new(),
                    packed: tensor.packed_expert,
                });
            }
        }
        Self { model, gpu, spans }
    }

    pub(super) fn host(&self, name: &str, dtype: Dtype, shape: &[usize]) -> Result<HostTensor> {
        HostTensor::open(self.model, name, dtype, shape)
    }

    pub(crate) fn get(&self, name: &str, dtype: Dtype, shape: &[usize]) -> Result<Buffer> {
        let tensor = self.model.tensor(name, dtype, shape)?;
        let span = self.spans[tensor.shard]
            .iter()
            .find(|span| span.bytes.contains(&tensor.offset))
            .with_context(|| format!("{name} 所属分片未启用"))?;
        let slot = &span.buffer;
        if slot.get().is_none() {
            let shard = &self.model.shards[tensor.shard];
            let map = shard.map.as_ref().context("缺少分片映射")?;
            // 路由专家使用按字节对齐的间接指针，可直接引用 MLX 分片中的奇数偏移。
            let buffer = if span.packed || span.bytes.start.is_multiple_of(8) {
                self.gpu
                    .map_range(map.clone(), span.bytes.start, span.bytes.len())
                    .with_context(|| shard.path.display().to_string())?
            } else {
                ensure!(
                    crate::Memory::pressure_level()? == 1,
                    "对齐权重时系统内存压力升高"
                );
                let aligned = self.gpu.alloc(span.bytes.len())?;
                aligned.write(&map[span.bytes.clone()]);
                aligned
            };
            let _ = slot.set(buffer);
        }
        Ok(slot
            .get()
            .unwrap()
            .range(tensor.offset - span.bytes.start, tensor.bytes))
    }

    pub(crate) fn bf16(&self, name: &str, shape: &[usize]) -> Result<Buffer> {
        self.get(name, Dtype::BF16, shape)
    }

    pub(super) fn mlx(&self) -> bool {
        self.model.mlx()
    }

    pub(super) fn conv(&self, name: &str, channels: usize) -> Result<Buffer> {
        let shape = if self.mlx() {
            [channels, 4, 1]
        } else {
            [channels, 1, 4]
        };
        self.bf16(name, &shape)
    }

    pub(super) fn matrix(&self, prefix: &str, outputs: usize, inputs: usize) -> Result<Matrix> {
        let name = format!("{prefix}.weight");
        let t = self.model.descriptor(&name)?;
        let (weight, affine) = if t.dtype == Dtype::BF16 {
            (self.bf16(&name, &[outputs, inputs])?, None)
        } else {
            let s = self.model.descriptor(&format!("{prefix}.scales"))?;
            ensure!(
                self.mlx()
                    && outputs.is_multiple_of(4)
                    && t.shape.len() == 2
                    && s.shape.len() == 2
                    && s.shape[1] > 0
                    && inputs.is_multiple_of(s.shape[1]),
                "量化投影形状有误 {prefix}"
            );
            let bits = (t.shape[1] * 32) / inputs;
            let group = inputs / s.shape[1];
            ensure!(
                matches!(bits, 4 | 8) && matches!(group, 64 | 128),
                "量化格式 {prefix} W{bits} G{group}"
            );
            let shape = [outputs, inputs / group];
            let w = self.get(&name, Dtype::U32, &[outputs, inputs * bits / 32])?;
            let scale = self.bf16(&format!("{prefix}.scales"), &shape)?;
            let bias = self.bf16(&format!("{prefix}.biases"), &shape)?;
            (
                w,
                Some(Affine {
                    scale,
                    bias,
                    bits,
                    group,
                    fp16: false,
                }),
            )
        };
        Ok(Matrix {
            weight,
            affine,
            outputs,
            inputs,
        })
    }
}
