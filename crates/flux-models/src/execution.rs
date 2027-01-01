use crate::{
    ModelInfo,
    backend::{BackendProfile, CUDA, METAL},
    ple::{DEFAULT_PLE_CACHE_BYTES, PleMode},
};
use anyhow::{Context, Result, ensure};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeMode {
    Plain,
    Mtp,
    Dflash2,
    Auto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvFormat {
    Bf16,
    Int8,
    Fp8,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub context_length: usize,
    pub chunk_size: usize,
    pub kv: KvFormat,
    pub ple_mode: PleMode,
    pub ple_cache_bytes: usize,
    pub decode: DecodeMode,
    pub draft: Option<PathBuf>,
}

fn default_backend() -> &'static BackendProfile {
    if cfg!(target_os = "macos") {
        &METAL
    } else {
        &CUDA
    }
}

impl Default for Options {
    fn default() -> Self {
        Self {
            context_length: 0,
            chunk_size: 1024,
            kv: KvFormat::Bf16,
            ple_mode: default_backend().ple_modes[0],
            ple_cache_bytes: DEFAULT_PLE_CACHE_BYTES,
            decode: DecodeMode::Plain,
            draft: None,
        }
    }
}

impl Options {
    /// Reconcile the resolved decoder with the Standard checkpoint tensor table.
    /// Only automatic selection may fall back when a declared head is absent.
    pub fn check_standard_mtp(&mut self, requested: DecodeMode, has_mtp: bool) -> Result<()> {
        if self.decode == DecodeMode::Mtp && !has_mtp {
            ensure!(
                requested == DecodeMode::Auto,
                "检查点缺少 MTP 预测头权重 mtp.fc.weight"
            );
            self.decode = DecodeMode::Plain;
        }
        Ok(())
    }

    pub fn draft_path(&self, root: &Path) -> Result<PathBuf> {
        match &self.draft {
            Some(path) => Ok(path.clone()),
            None => Ok(root.canonicalize()?.with_file_name("Dflash2")),
        }
    }

    /// Compatibility entry point for callers using the platform default.
    pub fn resolve(self, root: &Path, info: &ModelInfo) -> Result<Self> {
        self.resolve_for(root, info, default_backend())
    }

    pub fn resolve_for(
        mut self,
        root: &Path,
        info: &ModelInfo,
        backend: &BackendProfile,
    ) -> Result<Self> {
        let arch = info.architecture;
        let name = backend.name;
        let model = backend
            .model(arch)
            .with_context(|| format!("{name} 后端不支持 {arch:?}"))?;
        ensure!(
            model.kv_formats.contains(&self.kv),
            "{name} 后端的 {arch:?} 不支持 {:?} KV，可选 {:?}",
            self.kv,
            model.kv_formats
        );
        ensure!(
            backend.ple_modes.contains(&self.ple_mode),
            "{name} 后端不支持 {:?} PLE，可选 {:?}",
            self.ple_mode,
            backend.ple_modes
        );
        let max = info.text.max_position_embeddings;
        if self.context_length == 0 {
            self.context_length = max.min(256 * 1024);
        }
        ensure!(
            (2..=max).contains(&self.context_length),
            "上下文长度须在 2 到 {max} 之间"
        );
        ensure!(
            (1..=4096).contains(&self.chunk_size),
            "分块长度须在 1 到 4096 之间"
        );
        self.chunk_size = self.chunk_size.min(self.context_length);
        if arch.is_standard() {
            self.ple_cache_bytes = 0;
        }
        let mtp = backend.can_decode(info, DecodeMode::Mtp);
        let dflash = backend.can_decode(info, DecodeMode::Dflash2);
        // Full benchmarks share the draft path across plain, MTP and DFlash2 runs.
        ensure!(
            self.draft.is_none() || dflash,
            "{name} 后端的 {arch:?} 不支持外部草稿"
        );
        if self.decode == DecodeMode::Auto && self.draft.is_none() {
            if mtp {
                self.decode = DecodeMode::Mtp;
            } else if !dflash || !self.draft_path(root)?.join("config.json").is_file() {
                self.decode = DecodeMode::Plain;
            }
        }
        // Metal keeps Auto for adaptive depth with an external draft.
        match self.decode {
            DecodeMode::Auto | DecodeMode::Dflash2 => {
                ensure!(dflash, "{name} 后端的 {arch:?} 不支持 DFlash2");
                self.draft = Some(self.draft_path(root)?);
            }
            // Qwen4 can have an MTP head in its weight index even when the config omits the count.
            DecodeMode::Mtp => ensure!(
                mtp || (arch == crate::Architecture::Qwen4Moe
                    && model.decoders.contains(&DecodeMode::Mtp)),
                "{name} 后端或 {arch:?} 模型缺少 MTP 支持"
            ),
            DecodeMode::Plain => ensure!(
                model.decoders.contains(&DecodeMode::Plain),
                "{name} 后端的 {arch:?} 不支持普通解码"
            ),
        }
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    None,
    Last,
    All,
    Greedy([u32; 2]),
    TopK { k: usize, mask: [u32; 2] },
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RankedToken {
    pub score: f32,
    pub id: u32,
}

pub struct Forward {
    pub logits: Vec<Vec<f32>>,
    pub ranked: Vec<Vec<RankedToken>>,
    pub greedy: Vec<u32>,
    pub gpu_seconds: f64,
}

pub type SpecBatchStep = (Vec<(Option<u32>, Forward)>, f64);

pub struct Proposal {
    pub tokens: Vec<u32>,
    /// 空表示线性链；非空时长度与 tokens 相同，parents[i] 为该节点在 [anchor, tokens...] 中的父节点下标（0 <= parents[i] <= i）。
    pub parents: Vec<u8>,
    pub distributions: Vec<Vec<(u32, f32)>>,
    pub gpu_seconds: f64,
}

#[derive(Clone, Copy)]
pub struct DraftPlan {
    pub depth: usize,
    pub high_acceptance: bool,
}

impl From<usize> for DraftPlan {
    fn from(depth: usize) -> Self {
        Self {
            depth,
            high_acceptance: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Architecture,
        backend::{BackendCapabilities, ModelSupport},
        config::TextConfig,
    };

    fn info(architecture: Architecture) -> ModelInfo {
        ModelInfo {
            id: "test".into(),
            architecture,
            text: TextConfig {
                model_type: "test".into(),
                hidden_size: 64,
                num_hidden_layers: 2,
                vocab_size: 16,
                max_position_embeddings: 8192,
                eos_token_id: 0.into(),
                mtp_num_hidden_layers: 1,
            },
        }
    }

    fn options() -> Options {
        Options {
            ple_mode: PleMode::Mmap,
            decode: DecodeMode::Auto,
            ..Options::default()
        }
    }

    #[test]
    fn kv_depends_on_executor_and_architecture() {
        for (backend, arch, kv, supported) in [
            (&CUDA, Architecture::Qwen4Moe, KvFormat::Bf16, true),
            (&CUDA, Architecture::Qwen4Moe, KvFormat::Fp8, false),
            (&CUDA, Architecture::Qwen35, KvFormat::Fp8, true),
            (&CUDA, Architecture::Llama, KvFormat::Int8, false),
            (&METAL, Architecture::Llama, KvFormat::Int8, true),
            (&METAL, Architecture::Llama, KvFormat::Fp8, false),
            (&METAL, Architecture::Qwen4Moe, KvFormat::Fp8, false),
            (&METAL, Architecture::Qwen35, KvFormat::Bf16, true),
        ] {
            let result =
                Options { kv, ..options() }.resolve_for(Path::new("."), &info(arch), backend);
            assert_eq!(
                result.is_ok(),
                supported,
                "{} {arch:?} {kv:?}",
                backend.name
            );
        }
    }

    #[test]
    fn metal_standard_only_admits_plain_bf16() {
        for arch in [
            Architecture::Qwen2,
            Architecture::Qwen3,
            Architecture::Qwen3Moe,
            Architecture::Qwen35,
        ] {
            let model = info(arch);
            let resolve = |o: Options| o.resolve_for(Path::new("."), &model, &METAL);
            assert!(BackendCapabilities::for_metal().supports_architecture(arch));
            assert_eq!(resolve(options()).unwrap().decode, DecodeMode::Plain);
            for kv in [KvFormat::Int8, KvFormat::Fp8] {
                assert!(resolve(Options { kv, ..options() }).is_err());
            }
            for decode in [DecodeMode::Mtp, DecodeMode::Dflash2] {
                assert!(
                    resolve(Options {
                        decode,
                        ..options()
                    })
                    .is_err()
                );
            }
        }
    }

    #[test]
    fn auto_intersects_checkpoint_and_backend_support() {
        let mut model = info(Architecture::Qwen35);
        let resolve = |model: &ModelInfo| {
            options()
                .resolve_for(Path::new("."), model, &CUDA)
                .unwrap()
                .decode
        };
        assert_eq!(resolve(&model), DecodeMode::Mtp);
        model.text.mtp_num_hidden_layers = 0;
        assert_eq!(resolve(&model), DecodeMode::Plain);
        let mtp = Options {
            decode: DecodeMode::Mtp,
            ..options()
        };
        assert!(
            mtp.clone()
                .resolve_for(Path::new("."), &model, &CUDA)
                .is_err()
        );
        model.architecture = Architecture::Qwen4Moe;
        assert_eq!(resolve(&model), DecodeMode::Plain);
        assert!(mtp.resolve_for(Path::new("."), &model, &CUDA).is_ok());
    }

    #[test]
    fn external_draft_keeps_adaptive_metal_decode() {
        let model = info(Architecture::Qwen4Moe);
        let draft = Options {
            draft: Some("draft".into()),
            ..options()
        };
        let auto = draft
            .clone()
            .resolve_for(Path::new("."), &model, &METAL)
            .unwrap();
        assert_eq!(auto.decode, DecodeMode::Auto);
        assert_eq!(auto.draft, draft.draft);
        assert!(draft.resolve_for(Path::new("."), &model, &CUDA).is_err());
        let direct = Options {
            ple_mode: PleMode::Direct,
            ..options()
        };
        assert!(direct.resolve_for(Path::new("."), &model, &CUDA).is_err());
    }

    #[test]
    fn third_party_profile_needs_no_host_or_vendor_switch() {
        let backend = BackendProfile {
            name: "test-accelerator",
            ple_modes: &[PleMode::Mmap],
            models: &[ModelSupport {
                architectures: &[Architecture::Qwen4Moe],
                kv_formats: &[KvFormat::Bf16],
                decoders: &[DecodeMode::Plain],
            }],
        };
        let model = info(Architecture::Qwen4Moe);
        let resolved = options()
            .resolve_for(Path::new("missing"), &model, &backend)
            .unwrap();
        assert_eq!(resolved.decode, DecodeMode::Plain);
        let mtp = Options {
            decode: DecodeMode::Mtp,
            ..options()
        };
        assert!(mtp.resolve_for(Path::new("."), &model, &backend).is_err());
    }

    #[test]
    fn reserved_hardware_does_not_advertise_inference() {
        let reserved = BackendCapabilities::for_ascend_950pr(1);
        assert!(!reserved.supports_architecture(Architecture::Qwen4Moe));
        assert!(!reserved.supports_kv(KvFormat::Bf16));
    }
}
