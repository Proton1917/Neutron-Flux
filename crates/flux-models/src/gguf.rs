use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;

use crate::standard::{Config, QuantFormat};
use crate::{Architecture, WeightStats};

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF"
const DEFAULT_ALIGNMENT: usize = 32;

/// GGUF 原始张量量化类型编号（遵循 ggml_type 定义）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q8_0,
    Q4K,
    Q6K,
    Bf16,
    Other(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            14 => Self::Q6K,
            30 => Self::Bf16,
            other => Self::Other(other),
        }
    }

    /// 映射到 CUDA/通用后端加载器统一 element 编号。
    pub fn element_code(self) -> Result<usize> {
        Ok(match self {
            Self::Bf16 => 2,
            Self::F16 => 12,
            Self::F32 => 14,
            Self::Q4_0 => 102,
            Self::Q8_0 => 108,
            Self::Q4K => 112,
            Self::Q6K => 114,
            Self::Other(code) => bail!("暂不支持 GGUF ggml_type={code}"),
        })
    }

    pub fn byte_size(self, n_elements: usize) -> Result<usize> {
        let (block_elems, block_bytes) = match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q8_0 => (32, 34),
            Self::Q4K => (256, 144),
            Self::Q6K => (256, 210),
            Self::Other(code) => bail!("暂不支持 GGUF ggml_type={code}"),
        };
        ensure!(
            n_elements.is_multiple_of(block_elems),
            "GGUF 张量元素数 {n_elements} 未对齐块大小 {block_elems}"
        );
        Ok((n_elements / block_elems) * block_bytes)
    }
}

#[derive(Debug, Clone)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(Vec<MetaValue>),
}

impl MetaValue {
    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            Self::U8(v) => Some(usize::from(v)),
            Self::U16(v) => Some(usize::from(v)),
            Self::U32(v) => Some(v as usize),
            Self::I32(v) if v >= 0 => Some(v as usize),
            Self::U64(v) => usize::try_from(v).ok(),
            Self::I64(v) if v >= 0 => usize::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_str_array(&self) -> Option<Vec<String>> {
        match self {
            Self::Array(items) => items
                .iter()
                .map(|v| v.as_str().map(ToOwned::to_owned))
                .collect(),
            _ => None,
        }
    }
}

pub struct GgufTensor {
    pub ggml_type: GgmlType,
    /// 行优先（与 HuggingFace 一致，已将 GGUF 反序 dims 反转）。
    pub shape: Vec<usize>,
    pub offset: usize,
    pub size: usize,
}

pub struct GgufFile {
    pub path: std::path::PathBuf,
    pub data: Arc<Mmap>,
    pub metadata: HashMap<String, MetaValue>,
    pub tensors: HashMap<String, GgufTensor>,
    pub config: Config,
    pub stats: WeightStats,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).context("GGUF 偏移溢出")?;
        ensure!(end <= self.buf.len(), "GGUF 文件意外截断");
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn i8(&mut self) -> Result<i8> {
        Ok(self.take(1)?[0] as i8)
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String> {
        let len = usize::try_from(self.u64()?)?;
        let bytes = self.take(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn value(&mut self, ty: u32) -> Result<MetaValue> {
        Ok(match ty {
            0 => MetaValue::U8(self.u8()?),
            1 => MetaValue::I8(self.i8()?),
            2 => MetaValue::U16(self.u16()?),
            3 => MetaValue::I16(self.i16()?),
            4 => MetaValue::U32(self.u32()?),
            5 => MetaValue::I32(self.i32()?),
            6 => MetaValue::F32(self.f32()?),
            7 => MetaValue::Bool(self.u8()? != 0),
            8 => MetaValue::Str(self.string()?),
            9 => {
                let elem_ty = self.u32()?;
                let len = usize::try_from(self.u64()?)?;
                let mut items = Vec::with_capacity(len.min(1 << 20));
                for _ in 0..len {
                    items.push(self.value(elem_ty)?);
                }
                MetaValue::Array(items)
            }
            10 => MetaValue::U64(self.u64()?),
            11 => MetaValue::I64(self.i64()?),
            12 => MetaValue::F64(self.f64()?),
            other => bail!("未知 GGUF 元数据类型 {other}"),
        })
    }
}

/// 将 GGUF 规范张量名映射到标准 HuggingFace 名称，以便与 Standard CUDA 引擎零缝合对接。
pub fn map_gguf_tensor_name(name: &str) -> String {
    match name {
        "token_embd.weight" => return "model.embed_tokens.weight".to_owned(),
        "output_norm.weight" => return "model.norm.weight".to_owned(),
        "output.weight" => return "lm_head.weight".to_owned(),
        _ => {}
    }
    if let Some(rest) = name.strip_prefix("blk.")
        && let Some((layer, tail)) = rest.split_once('.')
    {
        let mapped = match tail {
            "attn_norm.weight" => "input_layernorm.weight",
            "ffn_norm.weight" => "post_attention_layernorm.weight",
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_q.bias" => "self_attn.q_proj.bias",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_k.bias" => "self_attn.k_proj.bias",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_v.bias" => "self_attn.v_proj.bias",
            "attn_output.weight" => "self_attn.o_proj.weight",
            "attn_q_norm.weight" => "self_attn.q_norm.weight",
            "attn_k_norm.weight" => "self_attn.k_norm.weight",
            "ffn_gate.weight" => "mlp.gate_proj.weight",
            "ffn_up.weight" => "mlp.up_proj.weight",
            "ffn_down.weight" => "mlp.down_proj.weight",
            "ffn_gate_inp.weight" => "mlp.gate.weight",
            "ffn_gate_exps.weight" => "mlp.switch_mlp.gate_proj.weight",
            "ffn_up_exps.weight" => "mlp.switch_mlp.up_proj.weight",
            "ffn_down_exps.weight" => "mlp.switch_mlp.down_proj.weight",
            other => other,
        };
        return format!("model.layers.{layer}.{mapped}");
    }
    name.to_owned()
}

pub fn resolve_gguf_path(path: &Path) -> Option<std::path::PathBuf> {
    if path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        return Some(path.to_path_buf());
    }
    if path.is_dir() && !path.join("config.json").is_file() {
        let mut found: Vec<_> = std::fs::read_dir(path)
            .ok()?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            })
            .collect();
        found.sort();
        return found.into_iter().next();
    }
    None
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("打开 GGUF {}", path.display()))?;
        let data = Arc::new(unsafe { Mmap::map(&file)? });
        let mut rd = Reader::new(&data);

        ensure!(rd.u32()? == GGUF_MAGIC, "无效的 GGUF 魔数");
        let version = rd.u32()?;
        ensure!(
            matches!(version, 2 | 3),
            "仅支持 GGUF v2/v3，实际 v{version}"
        );
        let tensor_count = usize::try_from(rd.u64()?)?;
        let kv_count = usize::try_from(rd.u64()?)?;

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = rd.string()?;
            let ty = rd.u32()?;
            let val = rd.value(ty)?;
            metadata.insert(key, val);
        }

        let mut raw_tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = rd.string()?;
            let ndims = rd.u32()? as usize;
            let mut dims = Vec::with_capacity(ndims);
            for _ in 0..ndims {
                dims.push(usize::try_from(rd.u64()?)?);
            }
            // GGUF 维序为列优先（ne[0] 最快变），反转后与 HuggingFace [out, in] 行优先一致。
            dims.reverse();
            let ggml_type = GgmlType::from_u32(rd.u32()?);
            let rel_offset = usize::try_from(rd.u64()?)?;
            raw_tensors.push((name, dims, ggml_type, rel_offset));
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(MetaValue::as_usize)
            .unwrap_or(DEFAULT_ALIGNMENT)
            .max(1);
        let data_offset = rd.pos.div_ceil(alignment) * alignment;

        let mut tensors = HashMap::with_capacity(tensor_count);
        let mut stats = WeightStats {
            files: data.len(),
            tensors: tensor_count,
            ..WeightStats::default()
        };
        for (raw_name, shape, ggml_type, rel_offset) in raw_tensors {
            let n_elems: usize = shape.iter().product();
            let size = ggml_type.byte_size(n_elems)?;
            let offset = data_offset + rel_offset;
            ensure!(
                offset + size <= data.len(),
                "GGUF 张量 {raw_name} 超出文件末尾"
            );
            let mapped = map_gguf_tensor_name(&raw_name);
            stats.text += size;
            if mapped.starts_with("model.embed_tokens.") {
                stats.embedding += size;
            }
            tensors.insert(
                mapped,
                GgufTensor {
                    ggml_type,
                    shape,
                    offset,
                    size,
                },
            );
        }

        let config = Self::build_config(&metadata, &tensors)?;
        Ok(Self {
            path: path.to_path_buf(),
            data,
            metadata,
            tensors,
            config,
            stats,
        })
    }

    fn build_config(
        meta: &HashMap<String, MetaValue>,
        tensors: &HashMap<String, GgufTensor>,
    ) -> Result<Config> {
        let arch_str = meta
            .get("general.architecture")
            .and_then(MetaValue::as_str)
            .context("GGUF 缺少 general.architecture")?;
        let architecture = match arch_str {
            "llama" | "mistral" => Architecture::Llama,
            "qwen2" => Architecture::Qwen2,
            "qwen3" => Architecture::Qwen3,
            "qwen3moe" => Architecture::Qwen3Moe,
            other => bail!("GGUF 暂不支持架构 {other}"),
        };
        let get_u = |suffix: &str| -> Option<usize> {
            meta.get(&format!("{arch_str}.{suffix}"))
                .and_then(MetaValue::as_usize)
        };
        let get_f = |suffix: &str| -> Option<f32> {
            meta.get(&format!("{arch_str}.{suffix}"))
                .and_then(MetaValue::as_f32)
        };

        let hidden_size = get_u("embedding_length").context("GGUF 缺少 embedding_length")?;
        let num_hidden_layers = get_u("block_count").context("GGUF 缺少 block_count")?;
        let num_attention_heads =
            get_u("attention.head_count").context("GGUF 缺少 attention.head_count")?;
        let num_key_value_heads = get_u("attention.head_count_kv").unwrap_or(num_attention_heads);
        let head_dim = get_u("attention.key_length").unwrap_or(hidden_size / num_attention_heads);
        let intermediate_size = get_u("feed_forward_length").unwrap_or(0);
        let max_position_embeddings = get_u("context_length").unwrap_or(32768);
        let rms_norm_eps = get_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let rope_theta = get_f("rope.freq_base").unwrap_or(10000.0);

        let vocab_size = tensors
            .get("model.embed_tokens.weight")
            .and_then(|t| t.shape.first().copied())
            .or_else(|| {
                meta.get("tokenizer.ggml.tokens").and_then(|v| match v {
                    MetaValue::Array(a) => Some(a.len()),
                    _ => None,
                })
            })
            .context("GGUF 缺少词表大小")?;

        let num_experts = get_u("expert_count").unwrap_or(0);
        let num_experts_per_tok = get_u("expert_used_count").unwrap_or(0);
        let moe_intermediate_size =
            get_u("expert_feed_forward_length").unwrap_or(intermediate_size);
        let layer_is_moe = (0..num_hidden_layers).map(|_| num_experts > 0).collect();

        let has_qk_norm = tensors.contains_key("model.layers.0.self_attn.q_norm.weight");
        let has_qkv_bias = tensors.contains_key("model.layers.0.self_attn.q_proj.bias");
        let tie_word_embeddings = !tensors.contains_key("lm_head.weight");

        Ok(Config {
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
            rope_scaling: None,
            tie_word_embeddings,
            has_qk_norm,
            has_qkv_bias,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            norm_topk_prob: architecture == Architecture::Qwen3Moe,
            layer_is_moe,
            partial_rotary_factor: 1.0,
            zero_centered_rms: false,
            attn_output_gate: false,
            layer_is_linear: vec![false; num_hidden_layers],
            linear_num_key_heads: 0,
            linear_num_value_heads: 0,
            linear_key_head_dim: 0,
            linear_value_head_dim: 0,
            linear_conv_kernel_dim: 4,
            has_mtp: false,
            quant: QuantFormat::Gguf,
        })
    }

    pub fn data(&self, tensor: &GgufTensor) -> &[u8] {
        &self.data[tensor.offset..tensor.offset + tensor.size]
    }

    pub fn eos_token_id(&self) -> u32 {
        self.metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(MetaValue::as_usize)
            .unwrap_or(2) as u32
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.metadata
            .get("tokenizer.chat_template")
            .and_then(MetaValue::as_str)
    }

    pub fn vocab_tokens(&self) -> Option<Vec<String>> {
        self.metadata
            .get("tokenizer.ggml.tokens")
            .and_then(MetaValue::as_str_array)
    }

    pub fn bpe_merges(&self) -> Vec<(String, String)> {
        self.metadata
            .get("tokenizer.ggml.merges")
            .and_then(MetaValue::as_str_array)
            .unwrap_or_default()
            .into_iter()
            .filter_map(|line| {
                let (a, b) = line.split_once(' ')?;
                Some((a.to_owned(), b.to_owned()))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn parses_minimal_gguf_v3_and_maps_tensors() -> Result<()> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes()); // v3
        buf.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors
        buf.extend_from_slice(&6u64.to_le_bytes()); // 6 kv

        // general.architecture = "qwen3"
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "qwen3");

        for (k, v) in [
            ("qwen3.embedding_length", 64u32),
            ("qwen3.block_count", 1u32),
            ("qwen3.attention.head_count", 1u32),
            ("qwen3.attention.head_count_kv", 1u32),
            ("qwen3.feed_forward_length", 128u32),
        ] {
            push_str(&mut buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }

        // Tensor 0: token_embd.weight [64, 16] F16 (2048 bytes)
        push_str(&mut buf, "token_embd.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&64u64.to_le_bytes());
        buf.extend_from_slice(&16u64.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes()); // F16
        buf.extend_from_slice(&0u64.to_le_bytes());

        // Tensor 1: blk.0.attn_q.weight [64, 64] Q4_0 (128 blocks * 18 = 2304 bytes)
        push_str(&mut buf, "blk.0.attn_q.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&64u64.to_le_bytes());
        buf.extend_from_slice(&64u64.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes()); // Q4_0
        buf.extend_from_slice(&2048u64.to_le_bytes());

        // Align to 32 bytes and append payload
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        buf.resize(buf.len() + 2048 + 2304, 0);

        let path =
            std::env::temp_dir().join(format!("nflux-gguf-test-{}.gguf", std::process::id()));
        std::fs::write(&path, &buf)?;
        let res = GgufFile::open(&path);
        let _ = std::fs::remove_file(&path);
        let gguf = res?;
        assert_eq!(gguf.config.architecture, Architecture::Qwen3);
        assert_eq!(gguf.config.hidden_size, 64);
        assert_eq!(gguf.config.vocab_size, 16);
        assert!(gguf.config.tie_word_embeddings);
        assert_eq!(
            gguf.tensors["model.layers.0.self_attn.q_proj.weight"].ggml_type,
            GgmlType::Q4_0
        );
        assert_eq!(
            gguf.tensors["model.layers.0.self_attn.q_proj.weight"].shape,
            vec![64, 64]
        );
        Ok(())
    }
}
