use crate::Architecture;
use crate::execution::KvFormat;

/// 跨硬件后端标识：面向 Apple Silicon (Metal)、NVIDIA Blackwell (CUDA) 及未来华为昇腾 (Ascend 950PR / CANN)。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Metal,
    Cuda,
    Ascend,
}

/// 各硬件后端统一能力描述，供调度层（连续批处理、RadixAttention、KV 量化、投机解码）按能力自适应启用。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendCapabilities {
    pub kind: BackendKind,
    pub max_batch: usize,
    pub supports_fp8_kv: bool,
    pub supports_int8_kv: bool,
    pub supports_batched_mtp: bool,
    pub supports_gguf: bool,
    pub supports_nvfp4: bool,
    pub supports_fp8_w8a8: bool,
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
            supports_fp8_w8a8: false,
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
            supports_fp8_w8a8: true,
        }
    }

    /// 预留华为昇腾 950PR (CANN / AscendC) 后端能力规格，共享同一套 flux-models 与 flux-runtime 调度器。
    pub const fn for_ascend_950pr(max_batch: usize) -> Self {
        Self {
            kind: BackendKind::Ascend,
            max_batch,
            supports_fp8_kv: true,
            supports_int8_kv: true,
            supports_batched_mtp: true,
            supports_gguf: true,
            supports_nvfp4: true,
            supports_fp8_w8a8: true,
        }
    }

    pub const fn supports_kv(&self, kv: KvFormat) -> bool {
        match kv {
            KvFormat::Bf16 => true,
            KvFormat::Int8 => self.supports_int8_kv,
            KvFormat::Fp8 => self.supports_fp8_kv,
        }
    }

    pub const fn supports_architecture(&self, arch: Architecture) -> bool {
        match self.kind {
            BackendKind::Metal => matches!(arch, Architecture::Qwen4Moe | Architecture::Llama),
            BackendKind::Cuda | BackendKind::Ascend => true,
        }
    }
}
