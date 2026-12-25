use std::{
    collections::{BTreeSet, HashMap},
    fs::{self, File},
    path::Path,
    sync::Arc,
};

use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use serde_json::Value;

use crate::{Architecture, WeightStats};

#[derive(Debug, Clone, PartialEq)]
pub enum QuantFormat {
    Dense,
    MlxAffine {
        bits: usize,
        group_size: usize,
    },
    Awq {
        bits: usize,
        group_size: usize,
    },
    Gptq {
        bits: usize,
        group_size: usize,
        sym: bool,
        auto_round: bool,
    },
    Fp8 {
        block_n: usize,
        block_k: usize,
    },
    NvFp4,
    MxFp4,
    Gguf,
}

#[derive(Debug, Clone, Default)]
pub struct RopeScaling {
    pub factor: f32,
    pub low_freq_factor: f32,
    pub high_freq_factor: f32,
    pub original_max_position_embeddings: usize,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub architecture: Architecture,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_scaling: Option<RopeScaling>,
    pub tie_word_embeddings: bool,
    pub has_qk_norm: bool,
    pub has_qkv_bias: bool,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub norm_topk_prob: bool,
    pub layer_is_moe: Vec<bool>,
    pub partial_rotary_factor: f32,
    pub zero_centered_rms: bool,
    pub attn_output_gate: bool,
    pub layer_is_linear: Vec<bool>,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub has_mtp: bool,
    pub quant: QuantFormat,
}

impl Config {
    pub fn kv_width(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn q_width(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn rotary_dim(&self) -> usize {
        ((self.head_dim as f32) * self.partial_rotary_factor).round() as usize
    }

    pub fn is_moe(&self) -> bool {
        self.num_experts > 0 && self.layer_is_moe.iter().any(|&v| v)
    }

    pub fn is_hybrid_linear(&self) -> bool {
        self.layer_is_linear.iter().any(|&v| v)
    }

    pub fn num_full_attn_layers(&self) -> usize {
        self.layer_is_linear.iter().filter(|&&v| !v).count()
    }

    pub fn num_linear_layers(&self) -> usize {
        self.layer_is_linear.iter().filter(|&&v| v).count()
    }

    pub fn from_json(raw: &Value) -> Result<Self> {
        let text = raw.get("text_config").unwrap_or(raw);
        let model_type = text["model_type"]
            .as_str()
            .context("config.json 缺少 model_type")?;
        let architecture = match model_type {
            "llama" | "mistral" => Architecture::Llama,
            "qwen2" => Architecture::Qwen2,
            "qwen3" => Architecture::Qwen3,
            "qwen3_moe" => Architecture::Qwen3Moe,
            "qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" | "qwen3_5_moe_text" => Architecture::Qwen35,
            other => anyhow::bail!("Standard 配置暂不支持 {other}"),
        };
        let get_usize = |k: &str| -> Result<usize> {
            text[k]
                .as_u64()
                .map(|v| v as usize)
                .with_context(|| format!("config.json 缺少整数 {k}"))
        };
        let hidden_size = get_usize("hidden_size")?;
        let num_attention_heads = get_usize("num_attention_heads")?;
        ensure!(num_attention_heads > 0, "num_attention_heads 须为正数");
        let num_key_value_heads = text["num_key_value_heads"]
            .as_u64()
            .map_or(num_attention_heads, |v| v as usize);
        let head_dim = text["head_dim"]
            .as_u64()
            .map_or(hidden_size / num_attention_heads, |v| v as usize);
        let num_hidden_layers = get_usize("num_hidden_layers")?;
        ensure!(
            (1..=128).contains(&num_hidden_layers),
            "Standard 层数超出执行范围"
        );
        let intermediate_size = text["intermediate_size"].as_u64().unwrap_or(0) as usize;
        let vocab_size = get_usize("vocab_size")?;
        let max_position_embeddings = text["max_position_embeddings"]
            .as_u64()
            .map_or(32768, |v| v as usize);
        let rms_norm_eps = text["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32;
        let rope_theta = text["rope_theta"]
            .as_f64()
            .or_else(|| text["rope_parameters"]["rope_theta"].as_f64())
            .unwrap_or(10000.0) as f32;
        let tie_word_embeddings = text["tie_word_embeddings"]
            .as_bool()
            .or_else(|| raw["tie_word_embeddings"].as_bool())
            .unwrap_or(false);

        let rope_scaling = text
            .get("rope_scaling")
            .or_else(|| text.get("rope_parameters"))
            .and_then(|rs| {
                let kind = rs
                    .get("rope_type")
                    .or_else(|| rs.get("type"))
                    .and_then(Value::as_str)?;
                if kind == "llama3" {
                    Some(RopeScaling {
                        factor: rs["factor"].as_f64().unwrap_or(8.0) as f32,
                        low_freq_factor: rs["low_freq_factor"].as_f64().unwrap_or(1.0) as f32,
                        high_freq_factor: rs["high_freq_factor"].as_f64().unwrap_or(4.0) as f32,
                        original_max_position_embeddings: rs["original_max_position_embeddings"]
                            .as_u64()
                            .unwrap_or(8192)
                            as usize,
                    })
                } else {
                    None
                }
            });

        let num_experts = text["num_experts"].as_u64().unwrap_or(0) as usize;
        let num_experts_per_tok = text["num_experts_per_tok"].as_u64().unwrap_or(0) as usize;
        let moe_intermediate_size = text["moe_intermediate_size"].as_u64().unwrap_or(0) as usize;
        let norm_topk_prob = text["norm_topk_prob"].as_bool().unwrap_or(false);
        let sparse_step = text["decoder_sparse_step"].as_u64().unwrap_or(1).max(1) as usize;
        let mlp_only: Vec<usize> = text
            .get("mlp_only_layers")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_u64().map(|n| n as usize))
                    .collect()
            })
            .unwrap_or_default();
        let layer_is_moe = (0..num_hidden_layers)
            .map(|i| {
                num_experts > 0 && !mlp_only.contains(&i) && (i + 1).is_multiple_of(sparse_step)
            })
            .collect();

        let quant = parse_quantization(raw, text);
        let has_qk_norm = matches!(
            architecture,
            Architecture::Qwen3 | Architecture::Qwen3Moe | Architecture::Qwen35
        );
        let has_qkv_bias = text["attention_bias"]
            .as_bool()
            .unwrap_or(matches!(architecture, Architecture::Qwen2));
        let partial_rotary_factor = text["partial_rotary_factor"]
            .as_f64()
            .or_else(|| text["rope_parameters"]["partial_rotary_factor"].as_f64())
            .unwrap_or(1.0) as f32;
        let zero_centered_rms = architecture == Architecture::Qwen35;
        let attn_output_gate = text["attn_output_gate"]
            .as_bool()
            .unwrap_or(architecture == Architecture::Qwen35);
        let layer_is_linear: Vec<bool> = if let Some(arr) = text
            .get("layer_types")
            .and_then(Value::as_array)
            .filter(|a| a.len() == num_hidden_layers)
        {
            arr.iter()
                .map(|v| v.as_str() == Some("linear_attention"))
                .collect()
        } else if architecture == Architecture::Qwen35 {
            let interval = text["full_attention_interval"].as_u64().unwrap_or(4).max(1) as usize;
            (0..num_hidden_layers)
                .map(|i| !(i + 1).is_multiple_of(interval))
                .collect()
        } else {
            vec![false; num_hidden_layers]
        };
        let linear_num_key_heads = text["linear_num_key_heads"].as_u64().unwrap_or(0) as usize;
        let linear_num_value_heads = text["linear_num_value_heads"].as_u64().unwrap_or(0) as usize;
        let linear_key_head_dim = text["linear_key_head_dim"].as_u64().unwrap_or(0) as usize;
        let linear_value_head_dim = text["linear_value_head_dim"].as_u64().unwrap_or(0) as usize;
        let linear_conv_kernel_dim = text["linear_conv_kernel_dim"].as_u64().unwrap_or(4) as usize;
        let has_mtp = text["mtp_num_hidden_layers"].as_u64().unwrap_or(0) > 0;

        let cfg = Self {
            architecture,
            hidden_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            num_hidden_layers,
            intermediate_size,
            vocab_size,
            max_position_embeddings,
            rms_norm_eps,
            rope_theta,
            rope_scaling,
            tie_word_embeddings,
            has_qk_norm,
            has_qkv_bias,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            norm_topk_prob,
            layer_is_moe,
            partial_rotary_factor,
            zero_centered_rms,
            attn_output_gate,
            layer_is_linear,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            has_mtp,
            quant,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        let rdim = self.rotary_dim();
        ensure!(
            self.num_attention_heads > 0
                && self.num_key_value_heads > 0
                && self
                    .num_attention_heads
                    .is_multiple_of(self.num_key_value_heads)
                && matches!(self.head_dim, 64 | 128 | 256)
                && rdim > 0
                && rdim <= self.head_dim
                && rdim.is_multiple_of(2)
                && self.num_hidden_layers > 0
                && self.num_hidden_layers <= 128
                && self.hidden_size.is_multiple_of(64)
                && self.rms_norm_eps > 0.0
                && self.rope_theta > 0.0,
            "Standard Transformer 维度或超参数超出执行范围"
        );
        if self.is_hybrid_linear() {
            ensure!(
                self.linear_num_key_heads > 0
                    && self.linear_num_value_heads > 0
                    && self
                        .linear_num_value_heads
                        .is_multiple_of(self.linear_num_key_heads)
                    && self.linear_key_head_dim == 128
                    && self.linear_value_head_dim == 128
                    && self.linear_conv_kernel_dim == 4,
                "Hybrid GatedDeltaNet 参数超出执行范围"
            );
        }
        if self.is_moe() {
            ensure!(
                self.num_experts <= 256
                    && self.num_experts_per_tok > 0
                    && self.num_experts_per_tok <= 16
                    && self.moe_intermediate_size > 0
                    && self.moe_intermediate_size.is_multiple_of(64),
                "Standard MoE 专家数或维度超出执行范围"
            );
        } else {
            ensure!(
                self.intermediate_size > 0 && self.intermediate_size.is_multiple_of(64),
                "Standard Dense MLP intermediate_size 须为 64 的正倍数"
            );
        }
        Ok(())
    }
}

fn parse_quantization(raw: &Value, text: &Value) -> QuantFormat {
    let q = raw
        .get("quantization")
        .or_else(|| raw.get("quantization_config"))
        .or_else(|| text.get("quantization"))
        .or_else(|| text.get("quantization_config"));
    let Some(q) = q.filter(|v| v.is_object()) else {
        return QuantFormat::Dense;
    };
    let method = q
        .get("quant_method")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let mode = q
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let packing = q
        .get("packing_format")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();

    let algo = q
        .get("quant_algo")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let group0_fmt = q
        .get("config_groups")
        .and_then(|g| g.get("group_0"))
        .and_then(|g| g.get("format"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();

    if group0_fmt.contains("mxfp4") || method == "mxfp4" || algo.contains("mxfp4") {
        return QuantFormat::MxFp4;
    }
    if method == "nvfp4"
        || (method == "modelopt" && algo.contains("nvfp4"))
        || algo == "nvfp4"
        || group0_fmt.contains("nvfp4")
    {
        return QuantFormat::NvFp4;
    }
    if method == "fp8" || mode == "fp8" {
        let (bn, bk) = q
            .get("weight_block_size")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 2)
            .map(|a| {
                (
                    a[0].as_u64().unwrap_or(128) as usize,
                    a[1].as_u64().unwrap_or(128) as usize,
                )
            })
            .unwrap_or((0, 0));
        return QuantFormat::Fp8 {
            block_n: bn,
            block_k: bk,
        };
    }
    if method == "awq" {
        return QuantFormat::Awq {
            bits: q["bits"].as_u64().unwrap_or(4) as usize,
            group_size: q["group_size"].as_u64().unwrap_or(128) as usize,
        };
    }
    if method == "gptq" || method == "auto-round" || packing.contains("gptq") {
        let auto_round = method == "auto-round" || packing.contains("auto_round");
        return QuantFormat::Gptq {
            bits: q["bits"].as_u64().unwrap_or(4) as usize,
            group_size: q["group_size"].as_u64().unwrap_or(128) as usize,
            sym: q["sym"].as_bool().unwrap_or(auto_round),
            auto_round,
        };
    }
    if mode == "affine" || (q.get("bits").is_some() && q.get("group_size").is_some()) {
        return QuantFormat::MlxAffine {
            bits: q["bits"].as_u64().unwrap_or(4) as usize,
            group_size: q["group_size"].as_u64().unwrap_or(64) as usize,
        };
    }
    QuantFormat::Dense
}

// HF nests the text backbone inside model; MLX-VLM wraps both backbone and head.
fn canonical_key(key: &str) -> String {
    if let Some(rest) = key.strip_prefix("model.language_model.") {
        format!("model.{rest}")
    } else {
        key.strip_prefix("language_model.")
            .unwrap_or(key)
            .to_owned()
    }
}

pub struct Tensor {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub shard: usize,
    pub offset: usize,
    pub size: usize,
}

pub struct Shard {
    pub data: Arc<Mmap>,
    pub offset: usize,
}

pub struct Checkpoint {
    pub config: Config,
    pub stats: WeightStats,
    pub shards: Vec<Shard>,
    pub tensors: HashMap<String, Tensor>,
}

impl Checkpoint {
    pub fn open(root: &Path) -> Result<Self> {
        let raw: Value = serde_json::from_slice(
            &fs::read(root.join("config.json")).context("打开 config.json")?,
        )?;
        let mut config = Config::from_json(&raw)?;
        let index_path = root.join("model.safetensors.index.json");
        let index = if index_path.is_file() {
            #[derive(Deserialize)]
            struct Index {
                weight_map: HashMap<String, String>,
            }
            Some(serde_json::from_slice::<Index>(&fs::read(index_path)?)?.weight_map)
        } else {
            None
        };
        let files: BTreeSet<String> = match &index {
            Some(map) => map.values().cloned().collect(),
            None => {
                if root.join("model.safetensors").is_file() {
                    BTreeSet::from(["model.safetensors".to_owned()])
                } else {
                    let mut found = BTreeSet::new();
                    for entry in fs::read_dir(root)? {
                        let name = entry?.file_name().to_string_lossy().into_owned();
                        if name.ends_with(".safetensors") {
                            found.insert(name);
                        }
                    }
                    ensure!(!found.is_empty(), "目录中未找到 .safetensors 权重文件");
                    found
                }
            }
        };

        let mut shards = Vec::with_capacity(files.len());
        let mut tensors = HashMap::new();
        let mut stats = WeightStats::default();
        let mut has_fp8_tensor = false;
        let mut has_nvfp4_tensor = false;
        let mut has_mxfp4_tensor = false;
        for name in &files {
            ensure!(
                Path::new(name).file_name() == Some(name.as_ref()),
                "权重索引中需要分片文件名"
            );
            let file = File::open(root.join(name)).with_context(|| format!("打开 {name}"))?;
            let data = Arc::new(unsafe { Mmap::map(&file)? });
            let (header, metadata) = SafeTensors::read_metadata(&data)?;
            let offset = header + 8;
            for (raw_key, desc) in metadata.tensors() {
                if let Some(map) = &index
                    && let Some(mapped) = map.get(&raw_key)
                {
                    ensure!(mapped == name, "{raw_key} 与权重索引不一致");
                }
                let key = canonical_key(&raw_key);
                if desc.dtype == Dtype::F8_E4M3 {
                    has_fp8_tensor = true;
                }
                if key.ends_with(".weight_scale_2") {
                    has_nvfp4_tensor = true;
                }
                if key.ends_with(".weight_packed") {
                    has_mxfp4_tensor = true;
                }
                let (start, end) = desc.data_offsets;
                let tensor = Tensor {
                    dtype: desc.dtype,
                    shape: desc.shape.clone(),
                    shard: shards.len(),
                    offset: start,
                    size: end - start,
                };
                stats.text += tensor.size;
                if key.starts_with("model.embed_tokens.") {
                    stats.embedding += tensor.size;
                }
                ensure!(
                    tensors.insert(key, tensor).is_none(),
                    "权重分片包含重名张量"
                );
            }
            stats.files += data.len();
            shards.push(Shard { data, offset });
        }
        stats.tensors = tensors.len();
        ensure!(stats.tensors > 0, "权重分片为空");

        // 以实际权重张量表校准 QK-Norm、QKV Bias、绑定词表、MTP 和量化标志。
        let first_full = config
            .layer_is_linear
            .iter()
            .position(|&lin| !lin)
            .unwrap_or(0);
        config.has_qk_norm = tensors.contains_key(&format!(
            "model.layers.{first_full}.self_attn.q_norm.weight"
        ));
        config.has_qkv_bias =
            tensors.contains_key(&format!("model.layers.{first_full}.self_attn.q_proj.bias"));
        config.has_mtp = config.has_mtp && tensors.contains_key("mtp.fc.weight");
        if !tensors.contains_key("lm_head.weight")
            && !tensors.contains_key("lm_head.qweight")
            && !tensors.contains_key("lm_head.weight_packed")
            && (tensors.contains_key("model.embed_tokens.weight")
                || tensors.contains_key("model.embed_tokens.qweight"))
        {
            config.tie_word_embeddings = true;
        }
        if config.quant == QuantFormat::Dense && has_mxfp4_tensor {
            config.quant = QuantFormat::MxFp4;
        } else if config.quant == QuantFormat::Dense && has_nvfp4_tensor {
            config.quant = QuantFormat::NvFp4;
        } else if config.quant == QuantFormat::Dense && has_fp8_tensor {
            config.quant = QuantFormat::Fp8 {
                block_n: 128,
                block_k: 128,
            };
        }
        Ok(Self {
            config,
            stats,
            shards,
            tensors,
        })
    }

    pub fn data(&self, tensor: &Tensor) -> &[u8] {
        let shard = &self.shards[tensor.shard];
        let start = shard.offset + tensor.offset;
        &shard.data[start..start + tensor.size]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_llama_qwen2_qwen3_and_quant_formats() -> Result<()> {
        let llama = Config::from_json(&json!({
            "model_type": "llama",
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "num_hidden_layers": 32,
            "intermediate_size": 14336,
            "vocab_size": 128256,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "rope_scaling": {
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192
            },
            "quantization_config": {
                "quant_method": "awq",
                "bits": 4,
                "group_size": 128
            }
        }))?;
        assert_eq!(llama.architecture, Architecture::Llama);
        assert_eq!(llama.head_dim, 128);
        assert!(llama.rope_scaling.is_some());
        assert_eq!(
            llama.quant,
            QuantFormat::Awq {
                bits: 4,
                group_size: 128
            }
        );

        let qwen3_moe = Config::from_json(&json!({
            "model_type": "qwen3_moe",
            "hidden_size": 2048,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "num_hidden_layers": 48,
            "intermediate_size": 6144,
            "moe_intermediate_size": 768,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "norm_topk_prob": true,
            "vocab_size": 151936,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128]
            }
        }))?;
        assert_eq!(qwen3_moe.architecture, Architecture::Qwen3Moe);
        assert!(qwen3_moe.is_moe());
        assert!(qwen3_moe.has_qk_norm);
        assert_eq!(qwen3_moe.head_dim, 128);
        assert_eq!(
            qwen3_moe.quant,
            QuantFormat::Fp8 {
                block_n: 128,
                block_k: 128
            }
        );

        let qwen38 = Config::from_json(&json!({
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "quantization_config": {
                "config_groups": {
                    "group_0": {
                        "format": "mxfp4-pack-quantized"
                    }
                }
            },
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 5120,
                "intermediate_size": 17408,
                "num_hidden_layers": 64,
                "full_attention_interval": 4,
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "attn_output_gate": true,
                "partial_rotary_factor": 0.25,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 48,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "mtp_num_hidden_layers": 1,
                "rms_norm_eps": 1e-6,
                "rope_parameters": { "rope_theta": 10000000.0, "partial_rotary_factor": 0.25 },
                "vocab_size": 248320,
                "max_position_embeddings": 262144
            }
        }))?;
        assert_eq!(qwen38.architecture, Architecture::Qwen35);
        assert!(qwen38.is_hybrid_linear());
        assert_eq!(qwen38.num_linear_layers(), 48);
        assert_eq!(qwen38.num_full_attn_layers(), 16);
        assert_eq!(qwen38.rotary_dim(), 64);
        assert!(qwen38.zero_centered_rms);
        assert!(qwen38.attn_output_gate);
        assert!(qwen38.has_mtp);
        assert_eq!(qwen38.quant, QuantFormat::MxFp4);
        Ok(())
    }
}
