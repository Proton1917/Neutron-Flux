use std::path::Path;

use anyhow::Result;

use crate::execution::{DecodeMode, KvFormat, Options};
use crate::ple::PleMode;
use crate::{Architecture, ModelInfo};

/// Logical bytes for one layer stack of KV pages. A zero-byte page is valid
/// for a recurrent-only model. A zero token count cannot describe a page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct KvLayout {
    pub page_tokens: usize,
    pub page_bytes: usize,
}

impl KvLayout {
    /// K and V are stored separately. Eight-bit layouts use one FP32 scale
    /// per token, head and projection. Extra sparse indices are backend-owned.
    pub fn dense(
        page_tokens: usize,
        layers: usize,
        heads: usize,
        head_dim: usize,
        kv: KvFormat,
    ) -> Option<Self> {
        if page_tokens == 0 || heads == 0 || head_dim == 0 {
            return None;
        }
        let stride = match kv {
            KvFormat::Bf16 => head_dim.checked_mul(size_of::<u16>())?,
            KvFormat::Int8 | KvFormat::Fp8 => head_dim.checked_add(size_of::<f32>())?,
        };
        let page_bytes = [2, page_tokens, layers, heads, stride]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)?;
        Some(Self {
            page_tokens,
            page_bytes,
        })
    }

    pub fn bytes_for(self, tokens: usize) -> Option<usize> {
        if self.page_tokens == 0 {
            return None;
        }
        tokens
            .div_ceil(self.page_tokens)
            .checked_mul(self.page_bytes)
    }
}

/// One device visible to the process. Availability is the result of the
/// backend probe. Checkpoint and execution options are evaluated separately.
#[derive(Debug, serde::Serialize)]
pub struct DeviceReport {
    pub index: usize,
    pub name: String,
    pub is_default: bool,
    pub available: bool,
    pub reason: Option<String>,
    pub total_bytes: Option<u64>,
    pub free_bytes: Option<u64>,
    pub recommended_bytes: Option<u64>,
    pub max_buffer_bytes: Option<u64>,
    pub details: serde_json::Value,
}

impl DeviceReport {
    pub fn default_available(devices: &[Self]) -> Result<&Self> {
        anyhow::ensure!(!devices.is_empty(), "当前进程没有可见设备");
        let device = devices
            .iter()
            .find(|d| d.is_default)
            .ok_or_else(|| anyhow::anyhow!("当前后端未选择默认设备"))?;
        anyhow::ensure!(
            device.available,
            "{}",
            device.reason.as_deref().unwrap_or("默认设备不可用")
        );
        Ok(device)
    }
}

/// A compiled executor's contract. The first PLE mode is its default.
/// Hardware-specific limits (memory, batch size, etc.) belong to the device.
#[derive(Debug)]
pub struct BackendProfile {
    pub name: &'static str,
    pub ple_modes: &'static [PleMode],
    pub models: &'static [ModelSupport],
}

#[derive(Debug)]
pub struct ModelSupport {
    pub architectures: &'static [Architecture],
    pub kv_formats: &'static [KvFormat],
    /// Concrete decoding paths. Auto selects among these at load time.
    pub decoders: &'static [DecodeMode],
}

impl BackendProfile {
    /// Validate model options before a backend opens device resources.
    pub fn prepare(&self, root: &Path, options: Options) -> Result<(Architecture, Options)> {
        let info = ModelInfo::open(root)?;
        Ok((info.architecture, options.resolve_for(root, &info, self)?))
    }

    pub const fn model(&self, arch: Architecture) -> Option<&ModelSupport> {
        let mut models = self.models;
        while let [model, rest @ ..] = models {
            let mut architectures = model.architectures;
            while let [candidate, tail @ ..] = architectures {
                if *candidate as usize == arch as usize {
                    return Some(model);
                }
                architectures = tail;
            }
            models = rest;
        }
        None
    }

    /// Intersect the executor's concrete paths with the checkpoint metadata.
    pub fn can_decode(&self, info: &ModelInfo, mode: DecodeMode) -> bool {
        self.model(info.architecture)
            .is_some_and(|m| m.decoders.contains(&mode))
            && match mode {
                DecodeMode::Plain => true,
                DecodeMode::Mtp => info.supports_mtp(),
                DecodeMode::Dflash2 => info.supports_dflash2(),
                DecodeMode::Auto => false,
            }
    }

    pub fn supports_decoder(&self, mode: DecodeMode) -> bool {
        self.models.iter().any(|m| m.decoders.contains(&mode))
    }

    pub fn supports_kv(&self, kv: KvFormat) -> bool {
        self.models.iter().any(|m| m.kv_formats.contains(&kv))
    }
}

pub const METAL: BackendProfile = BackendProfile {
    name: "metal",
    ple_modes: &[PleMode::Direct, PleMode::Mmap],
    models: &[
        ModelSupport {
            architectures: &[Architecture::Qwen4Moe],
            kv_formats: &[KvFormat::Bf16, KvFormat::Int8],
            decoders: &[DecodeMode::Plain, DecodeMode::Mtp, DecodeMode::Dflash2],
        },
        ModelSupport {
            architectures: &[Architecture::Llama],
            kv_formats: &[KvFormat::Bf16, KvFormat::Int8],
            decoders: &[DecodeMode::Plain],
        },
        ModelSupport {
            architectures: &[
                Architecture::Qwen2,
                Architecture::Qwen3,
                Architecture::Qwen3Moe,
                Architecture::Qwen35,
            ],
            kv_formats: &[KvFormat::Bf16],
            decoders: &[DecodeMode::Plain],
        },
    ],
};

pub const CUDA: BackendProfile = BackendProfile {
    name: "cuda",
    ple_modes: &[PleMode::Mmap],
    models: &[
        ModelSupport {
            architectures: &[Architecture::Qwen4Moe],
            kv_formats: &[KvFormat::Bf16],
            decoders: &[DecodeMode::Plain, DecodeMode::Mtp],
        },
        ModelSupport {
            architectures: &[Architecture::Qwen35],
            kv_formats: &[KvFormat::Bf16, KvFormat::Fp8],
            decoders: &[DecodeMode::Plain, DecodeMode::Mtp],
        },
        ModelSupport {
            architectures: &[
                Architecture::Llama,
                Architecture::Qwen2,
                Architecture::Qwen3,
                Architecture::Qwen3Moe,
            ],
            kv_formats: &[KvFormat::Bf16, KvFormat::Fp8],
            decoders: &[DecodeMode::Plain],
        },
    ],
};

/// 计算后端标识。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Metal,
    Cuda,
    Ascend,
}

/// 多卡并行拓扑配置，当前单卡部署默认 `world_size = 1`，
/// 为未来数据中心多卡集群预留 Tensor Parallel / Expert Parallel / Pipeline Parallel 扩展位。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParallelConfig {
    pub tp_size: usize,
    pub ep_size: usize,
    pub pp_size: usize,
    pub rank: usize,
}

impl ParallelConfig {
    pub const fn single_device() -> Self {
        Self {
            tp_size: 1,
            ep_size: 1,
            pp_size: 1,
            rank: 0,
        }
    }

    pub const fn world_size(&self) -> usize {
        self.tp_size * self.ep_size * self.pp_size
    }
}

/// 硬件能力上限。具体模型的加载选项由执行器的 BackendProfile 校验。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendCapabilities {
    pub kind: BackendKind,
    pub max_batch: usize,
    pub supports_fp8_kv: bool,
    pub supports_int8_kv: bool,
    pub supports_batched_mtp: bool,
    pub supports_gguf: bool,
    pub supports_nvfp4: bool,
    pub supports_mxfp4: bool,
    pub supports_fp8_w8a8: bool,
    pub supports_hybrid_gdn: bool,
    pub parallel: ParallelConfig,
}

impl BackendCapabilities {
    pub const fn for_metal() -> Self {
        Self {
            kind: BackendKind::Metal,
            max_batch: 1,
            supports_fp8_kv: false,
            supports_int8_kv: true,
            supports_batched_mtp: false,
            supports_gguf: false,
            supports_nvfp4: false,
            supports_mxfp4: false,
            supports_fp8_w8a8: false,
            supports_hybrid_gdn: true,
            parallel: ParallelConfig::single_device(),
        }
    }

    pub const fn for_cuda_blackwell(max_batch: usize, batched_mtp: bool) -> Self {
        Self {
            kind: BackendKind::Cuda,
            max_batch,
            supports_fp8_kv: true,
            supports_int8_kv: false,
            supports_batched_mtp: batched_mtp,
            supports_gguf: true,
            supports_nvfp4: true,
            supports_mxfp4: true,
            supports_fp8_w8a8: true,
            supports_hybrid_gdn: true,
            parallel: ParallelConfig::single_device(),
        }
    }

    /// 预留华为昇腾 950PR (CANN / AscendC) 设备标识。接入执行器并验证前保持关闭。
    pub const fn for_ascend_950pr(max_batch: usize) -> Self {
        Self {
            kind: BackendKind::Ascend,
            max_batch,
            supports_fp8_kv: false,
            supports_int8_kv: false,
            supports_batched_mtp: false,
            supports_gguf: false,
            supports_nvfp4: false,
            supports_mxfp4: false,
            supports_fp8_w8a8: false,
            supports_hybrid_gdn: false,
            parallel: ParallelConfig::single_device(),
        }
    }

    pub const fn supports_kv(&self, kv: KvFormat) -> bool {
        if matches!(self.kind, BackendKind::Ascend) {
            return false;
        }
        match kv {
            KvFormat::Bf16 => true,
            KvFormat::Int8 => self.supports_int8_kv,
            KvFormat::Fp8 => self.supports_fp8_kv,
        }
    }

    pub const fn supports_architecture(&self, arch: Architecture) -> bool {
        match self.kind {
            BackendKind::Metal => METAL.model(arch).is_some(),
            BackendKind::Cuda => CUDA.model(arch).is_some(),
            BackendKind::Ascend => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_geometry_includes_both_projections_and_quantized_scales() {
        let bf = KvLayout::dense(256, 17, 4, 256, KvFormat::Bf16).unwrap();
        assert_eq!(bf.page_bytes, 17 << 20);
        assert_eq!(bf.bytes_for(0), Some(0));
        assert_eq!(bf.bytes_for(257), Some(34 << 20));
        assert_eq!(bf.bytes_for(usize::MAX), None);
        for kv in [KvFormat::Int8, KvFormat::Fp8] {
            let q = KvLayout::dense(128, 3, 2, 64, kv).unwrap();
            assert_eq!(q.page_bytes, 128 * 3 * 2 * 2 * 68);
        }
        assert_eq!(
            KvLayout::dense(128, 0, 1, 64, KvFormat::Bf16)
                .unwrap()
                .page_bytes,
            0
        );
        assert!(KvLayout::dense(0, 2, 1, 64, KvFormat::Bf16).is_none());
        assert!(KvLayout::dense(1, usize::MAX, 2, 64, KvFormat::Bf16).is_none());
    }
}
