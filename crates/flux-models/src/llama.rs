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

use crate::WeightStats;

#[derive(Deserialize)]
pub struct Quantization {
    pub bits: usize,
    pub group_size: usize,
    mode: Option<String>,
}

#[derive(Deserialize)]
pub struct Config {
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub tie_word_embeddings: bool,
    pub quantization: Quantization,
    head_dim: Option<usize>,
    rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    rope_interleaved: bool,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    mlp_bias: bool,
    hidden_act: String,
}

impl Config {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
    pub fn kv_width(&self) -> usize {
        self.num_key_value_heads * self.head_dim()
    }
    fn validate(&self) -> Result<()> {
        let q = &self.quantization;
        ensure!(
            matches!(q.bits, 4 | 8)
                && matches!(q.group_size, 64 | 128)
                && q.mode.as_deref().is_none_or(|mode| mode == "affine"),
            "Llama 需要 MLX 仿射量化，支持 4 或 8 位权重和 64 或 128 元素分组"
        );
        ensure!(
            self.num_attention_heads > 0
                && self.num_key_value_heads > 0
                && self
                    .num_attention_heads
                    .is_multiple_of(self.num_key_value_heads)
                && self.hidden_size.is_multiple_of(self.num_attention_heads)
                && matches!(self.head_dim(), 64 | 128)
                && self.head_dim.is_none_or(|d| d == self.head_dim())
                && self.hidden_size.is_multiple_of(q.group_size)
                && self.intermediate_size > 0
                && self.intermediate_size.is_multiple_of(q.group_size)
                && self.vocab_size.is_multiple_of(32),
            "Llama 注意力或仿射矩阵维数与执行计划不符"
        );
        ensure!(
            self.hidden_act == "silu"
                && !self.attention_bias
                && !self.mlp_bias
                && self.rms_norm_eps > 0.
                && self.rope_theta > 0.
                && self.rope_scaling.is_none()
                && !self.rope_interleaved,
            "需要标准 Llama RMSNorm、RoPE 和无偏置 SwiGLU"
        );
        Ok(())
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
    pub(crate) fn read_config(root: &Path) -> Result<Config> {
        let mut raw: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("config.json"))?)?;
        ensure!(raw["model_type"] == "llama", "需要 Llama 文本模型");
        if raw.get("quantization").is_none() {
            raw["quantization"] = raw["quantization_config"].take();
        }
        let config: Config = serde_json::from_value(raw).context("读取 Llama MLX 配置")?;
        config.validate()?;
        Ok(config)
    }

    pub fn open(root: &Path) -> Result<Self> {
        let config = Self::read_config(root)?;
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
        let files: BTreeSet<&str> = match &index {
            Some(map) => map.values().map(String::as_str).collect(),
            None => BTreeSet::from(["model.safetensors"]),
        };
        let mut shards = Vec::new();
        let mut tensors = HashMap::new();
        let mut stats = WeightStats::default();
        for name in files {
            ensure!(
                Path::new(name).file_name() == Some(name.as_ref()),
                "权重索引中需要分片文件名"
            );
            let file = File::open(root.join(name)).with_context(|| format!("打开 {name}"))?;
            // 模型文件保持只读，映射由所有引用该分片的 Metal 缓冲区共同持有。
            let data = Arc::new(unsafe { Mmap::map(&file)? });
            let (header, metadata) = SafeTensors::read_metadata(&data)?;
            let offset = header + 8;
            for (key, desc) in metadata.tensors() {
                if let Some(map) = &index {
                    ensure!(
                        map.get(&key).map(String::as_str) == Some(name),
                        "{key} 与权重索引不一致"
                    );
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
        ensure!(
            stats.tensors > 0 && index.is_none_or(|map| map.len() == stats.tensors),
            "权重分片与索引数量不一致"
        );
        Ok(Self {
            config,
            stats,
            shards,
            tensors,
        })
    }
}
