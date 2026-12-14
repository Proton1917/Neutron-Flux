mod chat;
mod decode;

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use rustc_hash::FxHashMap;
use serde::Deserialize;
use tiktoken_rs::CoreBPE;

pub use chat::{ChatOptions, ReasoningEffort};
pub use decode::Decoder;

const PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";

#[derive(Deserialize)]
struct TokenizerConfig {
    added_tokens_decoder: FxHashMap<u32, AddedToken>,
}

#[derive(Deserialize)]
struct AddedToken {
    content: String,
}

#[derive(Deserialize)]
struct GenerationConfig {
    eos_token_id: EosTokenIds,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum EosTokenIds {
    One(u32),
    Many(Vec<u32>),
}

pub struct Tokenizer {
    bpe: CoreBPE,
    controls: Controls,
    stop_ids: Vec<u32>,
    vocab_size: usize,
}

struct Controls {
    message_start: u32,
    think_close: u32,
    tool_open: u32,
    tool_close: u32,
}

impl Tokenizer {
    pub fn open(root: &Path) -> Result<Self> {
        let vocab_size = crate::ModelInfo::open(root)?.text.vocab_size;
        let config: TokenizerConfig = read_json(&root.join("tokenizer_config.json"))?;
        let base = *config
            .added_tokens_decoder
            .keys()
            .min()
            .context("词表缺少控制符")?;
        let limit = u32::try_from(vocab_size)?;
        ensure!(base >= 256 && base < limit, "基础词表与控制符边界有误");
        let original = root.join("tiktoken.model");
        let ranks = if original.is_file() {
            read_ranks(&original, base)?
        } else {
            read_byte_level(&root.join("vocab.json"), base)?
        };
        let specials: FxHashMap<_, _> = (base..limit)
            .map(|id| {
                let text = config.added_tokens_decoder.get(&id).map_or_else(
                    || format!("<|reserved_token_{id}|>"),
                    |token| token.content.clone(),
                );
                (text, id)
            })
            .collect();
        ensure!(
            specials.len() == (limit - base) as usize,
            "duplicate Qwen4 special tokens"
        );
        let control = |name: &str| {
            specials
                .get(name)
                .copied()
                .with_context(|| format!("missing Qwen4 control token {name}"))
        };
        for name in [
            IM_START,
            IM_END,
            THINK_OPEN,
            "<|vision_start|>",
            "<|vision_end|>",
            "<|image_pad|>",
            "<|video_pad|>",
            "<|audio_start|>",
            "<|audio_end|>",
            "<|audio_pad|>",
        ] {
            control(name)?;
        }
        let controls = Controls {
            message_start: control(IM_START)?,
            think_close: control(THINK_CLOSE)?,
            tool_open: control(TOOL_OPEN)?,
            tool_close: control(TOOL_CLOSE)?,
        };

        let generation: GenerationConfig = read_json(&root.join("generation_config.json"))?;
        let stop_ids = match generation.eos_token_id {
            EosTokenIds::One(id) => vec![id],
            EosTokenIds::Many(ids) => ids,
        };
        ensure!(
            !stop_ids.is_empty() && stop_ids.iter().all(|&id| id < limit),
            "invalid Qwen4 EOS token IDs"
        );

        Ok(Self {
            bpe: CoreBPE::new(ranks, specials, PATTERN)?,
            controls,
            stop_ids,
            vocab_size,
        })
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.bpe.encode_with_special_tokens(text)
    }

    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        self.bpe.encode_ordinary(text)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let bytes = self.bpe.decode_bytes(ids)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn is_stop(&self, token: u32) -> bool {
        self.stop_ids.contains(&token)
    }

    pub fn stop_ids(&self) -> &[u32] {
        &self.stop_ids
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn tool_open_id(&self) -> Option<u32> {
        Some(self.controls.tool_open)
    }

    pub fn tool_close_id(&self) -> Option<u32> {
        Some(self.controls.tool_close)
    }

    pub fn message_start_id(&self) -> Option<u32> {
        Some(self.controls.message_start)
    }
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    serde_json::from_reader(BufReader::new(file))
        .with_context(|| format!("read {}", path.display()))
}

fn read_byte_level(path: &Path, base: u32) -> Result<FxHashMap<Vec<u8>, u32>> {
    let vocab: FxHashMap<String, u32> = read_json(path)?;
    ensure!(
        vocab.len() == base as usize,
        "ByteLevel 词表数量与分词配置有差异"
    );
    // Qwen4 的 ByteLevel 文件沿用 GPT-2 的前 256 个字节秩，随后各项直接给出 BPE 秩。
    let bytes = tiktoken_rs::r50k_base_singleton();
    let mut alphabet = FxHashMap::default();
    for (symbol, &id) in &vocab {
        if id < 256 {
            let mut chars = symbol.chars();
            let key = chars.next().context("ByteLevel 字母表含空符号")?;
            ensure!(chars.next().is_none(), "ByteLevel 单字节项含多个字符");
            alphabet.insert(key, bytes.decode_bytes(&[id])?[0]);
        }
    }
    ensure!(alphabet.len() == 256, "ByteLevel 字母表缺少字节");
    let mut ranks = FxHashMap::with_capacity_and_hasher(vocab.len(), Default::default());
    let mut seen = vec![false; base as usize];
    for (symbol, id) in vocab {
        ensure!(id < base && !seen[id as usize], "BPE 秩冲突或越界 {id}");
        seen[id as usize] = true;
        let data = symbol
            .chars()
            .map(|c| {
                alphabet
                    .get(&c)
                    .copied()
                    .context("词表中存在字母表以外的字符")
            })
            .collect::<Result<Vec<_>>>()?;
        ranks.insert(data, id);
    }
    Ok(ranks)
}

fn read_ranks(path: &Path, base: u32) -> Result<FxHashMap<Vec<u8>, u32>> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut ranks = FxHashMap::with_capacity_and_hasher(base as usize, Default::default());
    let mut seen = vec![false; base as usize];
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    let mut number = 0;
    while reader.read_line(&mut line)? > 0 {
        number += 1;
        let mut fields = line.split_ascii_whitespace();
        let (encoded, rank) = (fields.next(), fields.next());
        if let (Some(encoded), Some(rank), None) = (encoded, rank, fields.next()) {
            let bytes = STANDARD
                .decode(encoded)
                .with_context(|| format!("invalid Qwen4 rank bytes on line {number}"))?;
            let rank: u32 = rank
                .parse()
                .with_context(|| format!("invalid Qwen4 rank on line {number}"))?;
            ensure!(
                rank < base && !seen[rank as usize],
                "duplicate or out-of-range Qwen4 rank {rank} on line {number}"
            );
            seen[rank as usize] = true;
            ensure!(
                ranks.insert(bytes, rank).is_none(),
                "duplicate Qwen4 token bytes on line {number}"
            );
        } else {
            ensure!(encoded.is_none(), "invalid Qwen4 rank on line {number}");
        }
        line.clear();
    }
    ensure!(
        ranks.len() == base as usize,
        "expected {base} Qwen4 BPE ranks, got {}",
        ranks.len()
    );
    ensure!(
        (0..=u8::MAX).all(|byte| ranks.contains_key([byte].as_slice())),
        "incomplete Qwen4 single-byte vocabulary"
    );
    Ok(ranks)
}
