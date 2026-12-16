use crate::Architecture;
use crate::execution::KvFormat;

/// 跨硬件后端标识：面向 Apple Silicon (Metal)、NVIDIA Blackwell (CUDA) 及未来华为昇腾 (Ascend 950PR / CANN)。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Metal,
    Cuda,
    Ascend,
}

/// 多卡并行拓扑配置：当前单卡部署（M4 Pro / RTX PRO 6000 / RTX 5090 / 昇腾 950PR）默认 `world_size = 1`，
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
            supports_mxfp4: true,
            supports_fp8_w8a8: true,
            supports_hybrid_gdn: true,
            parallel: ParallelConfig::single_device(),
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
