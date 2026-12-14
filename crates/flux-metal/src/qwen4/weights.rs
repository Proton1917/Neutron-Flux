use std::{cell::OnceCell, ops::Range, sync::Arc};

use anyhow::{Context, Result};
use flux_models::qwen4::{HIDDEN, Model as Checkpoint, TEXT, VOCAB};
use memmap2::Mmap;
use safetensors::Dtype;

use crate::device::{Buffer, Gpu};

pub(crate) struct Mapped<'a> {
    model: &'a Checkpoint,
    gpu: &'a Gpu,
    spans: Vec<Vec<Span>>,
}

pub(super) struct HostTensor {
    map: Arc<Mmap>,
    bytes: Range<usize>,
}

impl HostTensor {
    pub fn data(&self) -> &[u8] {
        &self.map[self.bytes.clone()]
    }
}

struct Span {
    bytes: Range<usize>,
    buffer: OnceCell<Buffer>,
}

#[derive(Clone)]
pub(super) struct Embedding {
    map: Arc<Mmap>,
    start: usize,
}

impl Embedding {
    pub fn open(model: &Checkpoint) -> Result<Self> {
        let tensor = model.tensor(
            &format!("{TEXT}.embed_tokens.weight"),
            Dtype::BF16,
            &[VOCAB, HIDDEN],
        )?;
        let map = model.shards[tensor.shard]
            .map
            .as_ref()
            .context("缺少词嵌入分片")?
            .clone();
        Ok(Self {
            map,
            start: tensor.offset,
        })
    }

    pub fn gather(&self, tokens: &[u32], out: &Buffer) {
        const STRIDE: usize = HIDDEN * 2;
        for (i, &id) in tokens.iter().enumerate() {
            let start = self.start + id as usize * STRIDE;
            out.write_at(i * STRIDE, &self.map[start..start + STRIDE]);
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
            {
                last.bytes.end = end;
            } else {
                list.push(Span {
                    bytes: tensor.offset..end,
                    buffer: OnceCell::new(),
                });
            }
        }
        Self { model, gpu, spans }
    }

    pub(super) fn host(&self, name: &str, dtype: Dtype, shape: &[usize]) -> Result<HostTensor> {
        let t = self.model.tensor(name, dtype, shape)?;
        let map = self.model.shards[t.shard]
            .map
            .as_ref()
            .context("缺少专家分片")?
            .clone();
        Ok(HostTensor {
            map,
            bytes: t.offset..t.offset + t.bytes,
        })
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
            let buffer = self
                .gpu
                .map_range(map.clone(), span.bytes.start, span.bytes.len())
                .with_context(|| shard.path.display().to_string())?;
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
}
