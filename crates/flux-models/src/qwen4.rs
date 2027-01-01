use std::{
    collections::{BTreeSet, HashMap},
    fs::{self, File},
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::ple::{MlxPart, PleLookup, PleMode, PlePart, PleStore, ROW_BYTES};

pub const HIDDEN: usize = 2048;
pub const STREAMS: usize = 4;
pub const VOCAB: usize = 248320;
pub const LAYERS: usize = 40;
pub const EXPERTS: usize = 256;
pub const TOP_K: usize = 8;
pub const EXPERT_WIDTH: usize = 512;
pub const TEXT: &str = "model.language_model";
const PLE: &str = "model.language_model.layers.1.ple.ple_embedding";

#[derive(Deserialize)]
struct Index {
    metadata: IndexInfo,
    weight_map: HashMap<String, String>,
}

impl Index {
    fn open(root: &Path) -> Result<Self> {
        Ok(serde_json::from_slice(&fs::read(
            root.join("model.safetensors.index.json"),
        )?)?)
    }
}

pub(crate) fn has_vision_weights(root: &Path) -> Result<bool> {
    Ok(Index::open(root)?
        .weight_map
        .keys()
        .any(|name| component(name) == Component::Vision))
}

#[derive(Deserialize)]
struct IndexInfo {
    total_shards: Option<usize>,
    total_size: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Component {
    Text,
    Ple,
    Mtp,
    Vision,
}

fn canonical_name(name: String) -> String {
    if let Some(tail) = name.strip_prefix("language_model.model.") {
        format!("{TEXT}.{tail}")
    } else if let Some(tail) = name.strip_prefix("language_model.lm_head.") {
        format!("lm_head.{tail}")
    } else {
        name
    }
}

fn component(name: &str) -> Component {
    if name.starts_with("mtp.") {
        Component::Mtp
    } else if name.starts_with("model.visual.") || name.starts_with("vision_tower.") {
        Component::Vision
    } else if name.starts_with(PLE) && name.contains(".ngram_embedding.") {
        Component::Ple
    } else {
        Component::Text
    }
}

pub struct Shard {
    pub path: PathBuf,
    pub map: Option<Arc<Mmap>>,
    pub text: bool,
    pub mtp: bool,
}

pub struct Tensor {
    pub shard: usize,
    pub offset: usize,
    pub bytes: usize,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub packed_expert: bool,
}

pub use crate::WeightStats;

enum Parts {
    SplitHalf(Vec<PlePart>),
    Affine(Vec<MlxPart>),
}

pub struct Model {
    pub shards: Vec<Shard>,
    pub stats: WeightStats,
    tensors: HashMap<String, Tensor>,
    ple_parts: Parts,
    ple_lookup: PleLookup,
}

fn check_config(root: &Path) -> Result<(u32, bool)> {
    let config: Value = serde_json::from_slice(&fs::read(root.join("config.json"))?)?;
    let text = &config["text_config"];
    let quant = &config["quantization_config"];
    ensure!(config["model_type"] == "qwen4_moe", "需要 Qwen4 MoE 模型");
    for (key, value) in [
        ("hidden_size", HIDDEN),
        ("hc_count", STREAMS),
        ("hc_lowrank", 256),
        ("num_hidden_layers", LAYERS),
        ("vocab_size", VOCAB),
        ("head_dim", 256),
        ("num_attention_heads", 16),
        ("num_key_value_heads", 2),
        ("linear_num_key_heads", 16),
        ("linear_num_value_heads", 32),
        ("linear_key_head_dim", 128),
        ("linear_value_head_dim", 128),
        ("linear_conv_kernel_dim", 4),
        ("num_experts", EXPERTS),
        ("num_experts_per_tok", TOP_K),
        ("moe_intermediate_size", EXPERT_WIDTH),
        ("shared_expert_intermediate_size", EXPERT_WIDTH),
        ("indexer_budget", 2048),
        ("indexer_head_dim", 128),
        ("indexer_n_heads", 4),
        ("indexer_kv_heads", 1),
        ("indexer_compress_ratio", 4),
        ("ngram_size", 3),
        ("heads_per_ngram", 8),
        ("ple_embed_dim", HIDDEN),
        ("ple_conv_kernel_size", 4),
        ("split_ngram_parts", 128),
    ] {
        ensure!(
            text[key] == value,
            "text_config.{key} 期望 {value}，实际为 {}",
            text[key]
        );
    }
    for layer in 0..LAYERS {
        let kind = if full_attention(layer) {
            "full_attention"
        } else {
            "linear_attention"
        };
        ensure!(
            text["layer_types"][layer] == kind,
            "第 {layer} 层需要 {kind}"
        );
    }
    ensure!(
        text["rms_norm_eps"].as_f64() == Some(1e-6)
            && text["rope_parameters"]["rope_theta"].as_f64() == Some(1e7)
            && text["rope_parameters"]["partial_rotary_factor"].as_f64() == Some(0.25)
            && text["hidden_act"] == "silu"
            && text["output_gate_type"] == "sigmoid"
            && text["norm_topk_prob"] != false,
        "模型归一化、门控或位置编码配置与 Qwen4-35B-A3B 有差异"
    );
    ensure!(
        text["ple_layer_ids"] == json!([2]),
        "当前 PLE 执行位置需要第 2 层"
    );
    let mlx = quant["mode"] == "affine";
    if mlx {
        ensure!(
            quant["group_size"] == 64 && quant["bits"] == 4,
            "需要 MLX affine 4bit G64 主权重"
        );
    } else {
        ensure!(
            quant["bits"] == 4
                && quant["group_size"] == 128
                && quant["sym"] == true
                && quant["packing_format"] == "auto_round:auto_gptq",
            "需要 AutoRound GPTQ W4A16 G128 或 MLX affine G64"
        );
        let ple = &text["ple_quant_config"];
        ensure!(
            ple["format"] == "int4_asym_g32"
                && ple["layout"] == "split_half_64b_packed_then_4fp16_scales_4fp16_mins"
                && ple["group_size"] == 32
                && ple["row_bytes"] == ROW_BYTES,
            "需要 PLE INT4 G32 半行布局"
        );
    }
    let eos = text["eos_token_id"]
        .as_u64()
        .context("PLE 需要文本配置中的 EOS")?;
    Ok((u32::try_from(eos)?, mlx))
}

pub fn full_attention(layer: usize) -> bool {
    (layer + 1).is_multiple_of(4)
}

pub fn prepare_cuda(options: &mut crate::execution::Options, mlx: bool) -> Result<()> {
    ensure!(mlx, "CUDA 后端需要 MLX affine 量化权重");
    // 每批的 QSA 分数矩阵按上下文容量分配。
    options.chunk_size = options.chunk_size.min(2048);
    Ok(())
}

impl Model {
    pub fn open(root: &Path) -> Result<Self> {
        let (eos, mlx) =
            check_config(root).with_context(|| format!("检查 {} 的模型配置", root.display()))?;
        let index = Index::open(root)?;
        let files: BTreeSet<_> = index.weight_map.values().collect();
        ensure!(
            index
                .metadata
                .total_shards
                .is_none_or(|total| files.len() == total),
            "Safetensors 分片计数与索引有差异"
        );
        let mut tensors = HashMap::with_capacity(index.weight_map.len());
        let mut shards = Vec::with_capacity(files.len());
        let mut stats = WeightStats::default();
        for filename in files {
            ensure!(
                Path::new(filename).file_name() == Some(filename.as_ref()),
                "索引中的分片名应为文件名"
            );
            let path = root.join(filename);
            let file = File::open(&path).with_context(|| format!("打开 {}", path.display()))?;
            // 模型以只读方式持有，在所有会话和设备命令释放前，原权重文件保持不变。
            let map = unsafe { Mmap::map(&file)? };
            let (header, metadata) = SafeTensors::read_metadata(&map)
                .with_context(|| format!("读取 {filename} 的 Safetensors 元数据"))?;
            let mut text = false;
            let mut mtp = false;
            let mut vision = false;
            for (name, info) in metadata.tensors() {
                ensure!(
                    index.weight_map.get(&name) == Some(filename),
                    "{name} 所在的分片与索引有差异"
                );
                let name = canonical_name(name);
                let (start, end) = info.data_offsets;
                let bytes = end - start;
                match component(&name) {
                    Component::Text => {
                        text = true;
                        stats.text += bytes;
                        if name.contains(".embed_tokens.") {
                            stats.embedding += bytes;
                        }
                    }
                    Component::Ple => stats.ple += bytes,
                    Component::Mtp => {
                        mtp = true;
                        stats.mtp += bytes;
                    }
                    Component::Vision => {
                        vision = true;
                        stats.visual += bytes;
                    }
                }
                let tensor = Tensor {
                    shard: shards.len(),
                    offset: 8 + header + start,
                    bytes,
                    dtype: info.dtype,
                    shape: info.shape.clone(),
                    packed_expert: mlx && name.contains(".mlp.switch_mlp."),
                };
                tensors.insert(name, tensor);
            }
            stats.files += map.len();
            shards.push(Shard {
                path,
                map: (text || mtp || vision).then(|| Arc::new(map)),
                text,
                mtp,
            });
        }
        stats.tensors = tensors.len();
        ensure!(
            tensors.len() == index.weight_map.len(),
            "Safetensors 张量数量与索引有差异"
        );
        ensure!(
            stats.text + stats.ple + stats.mtp + stats.visual == index.metadata.total_size,
            "张量总字节数与索引有差异"
        );
        let part = |name: String, dtype: Dtype, width| -> Result<PlePart> {
            let part = tensors.get(&name).with_context(|| format!("缺少 {name}"))?;
            ensure!(
                part.dtype == dtype && part.shape.len() == 2 && part.shape[1] == width,
                "{name} 的 PLE 行布局有误"
            );
            Ok(PlePart {
                path: shards[part.shard].path.clone(),
                offset: part.offset as u64,
                rows: part.shape[0],
            })
        };
        let ple_parts = if mlx {
            let mut parts = Vec::with_capacity(128);
            for i in 0..128 {
                let stem = format!("{PLE}.ngram_embedding.shards.{i}");
                parts.push(MlxPart {
                    weights: part(format!("{stem}.weight"), Dtype::U32, 16)?,
                    scales: part(format!("{stem}.scales"), Dtype::BF16, 2)?,
                    biases: part(format!("{stem}.biases"), Dtype::BF16, 2)?,
                });
            }
            Parts::Affine(parts)
        } else {
            Parts::SplitHalf(
                (0..128)
                    .map(|i| {
                        part(
                            format!("{PLE}.ngram_embedding.shard_{i}.weight"),
                            Dtype::U8,
                            ROW_BYTES,
                        )
                    })
                    .collect::<Result<_>>()?,
            )
        };
        let integers = |field: &str| -> Result<Vec<i64>> {
            let name = format!("{PLE}.{field}");
            let t = tensors.get(&name).with_context(|| format!("缺少 {name}"))?;
            ensure!(t.dtype == Dtype::I64, "{name} 需要 I64 数据");
            let map = shards[t.shard]
                .map
                .as_deref()
                .context("缺少 PLE 索引缓冲区")?;
            Ok(map[t.offset..t.offset + t.bytes]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|chunk| bytemuck::pod_read_unaligned(chunk))
                .collect())
        };
        let ple_lookup = PleLookup::new(
            VOCAB as u32,
            eos,
            integers("layer_multipliers")?.as_slice().try_into()?,
            integers("ngram_heads_offsets")?.as_slice().try_into()?,
            integers("ngram_heads_vocab_sizes")?.as_slice().try_into()?,
        )?;
        Ok(Self {
            shards,
            stats,
            tensors,
            ple_parts,
            ple_lookup,
        })
    }

    pub fn mlx(&self) -> bool {
        matches!(self.ple_parts, Parts::Affine(_))
    }

    pub fn descriptor(&self, name: &str) -> Result<&Tensor> {
        self.tensors
            .get(name)
            .with_context(|| format!("缺少权重 {name}"))
    }

    pub fn tensor(&self, name: &str, dtype: Dtype, shape: &[usize]) -> Result<&Tensor> {
        let t = self.descriptor(name)?;
        ensure!(
            t.dtype == dtype && t.shape == shape,
            "{name} 期望 {dtype:?}{shape:?}，实际为 {:?}{:?}",
            t.dtype,
            t.shape
        );
        Ok(t)
    }

    pub fn data(&self, tensor: &Tensor) -> &[u8] {
        let map = self.shards[tensor.shard]
            .map
            .as_ref()
            .expect("PLE 表由 PleStore 读取");
        &map[tensor.offset..tensor.offset + tensor.bytes]
    }

    pub fn text_tensors(&self, mtp: bool) -> impl Iterator<Item = (&str, &Tensor)> {
        self.tensors.iter().filter_map(move |(name, tensor)| {
            let keep = match component(name) {
                Component::Text => !name.starts_with(PLE),
                Component::Mtp => mtp,
                Component::Ple | Component::Vision => false,
            };
            keep.then_some((name.as_str(), tensor))
        })
    }

    pub fn vision_tensors(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.tensors.iter().filter_map(|(name, tensor)| {
            (component(name) == Component::Vision).then_some((name.as_str(), tensor))
        })
    }

    pub fn device_tensors(
        &self,
        mtp: bool,
        resident_layers: usize,
    ) -> impl Iterator<Item = &Tensor> {
        self.text_tensors(mtp).filter_map(move |(name, tensor)| {
            let streamed = name
                .split_once(".mlp.experts.")
                .or_else(|| name.split_once(".mlp.switch_mlp."))
                .and_then(|(prefix, _)| prefix.rsplit('.').next())
                .and_then(|layer| layer.parse::<usize>().ok())
                .is_some_and(|layer| layer >= resident_layers);
            (component(name) == Component::Mtp || (!name.contains(".embed_tokens.") && !streamed))
                .then_some(tensor)
        })
    }

    pub fn ple_store(&self, mode: PleMode, cache_bytes: usize) -> Result<PleStore> {
        match &self.ple_parts {
            Parts::SplitHalf(parts) => {
                PleStore::open(parts.clone(), self.ple_lookup.clone(), mode, cache_bytes)
            }
            Parts::Affine(parts) => {
                PleStore::open_mlx(parts.clone(), self.ple_lookup.clone(), mode, cache_bytes)
            }
        }
    }
}
