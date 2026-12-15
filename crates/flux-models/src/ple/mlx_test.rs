use safetensors::SafeTensors;

use super::*;
use crate::ModelInfo;

const PREFIX: &str = "language_model.model.layers.1.ple.ple_embedding";

#[test]
#[ignore = "需要 NEUTRON_FLUX_MODEL 指向 Unbound MLX 4bit 权重目录"]
fn split_affine_rows_match_source_tensors() -> Result<()> {
    let root =
        PathBuf::from(std::env::var_os("NEUTRON_FLUX_MODEL").context("set NEUTRON_FLUX_MODEL")?);
    let index: serde_json::Value =
        serde_json::from_reader(File::open(root.join("model.safetensors.index.json"))?)?;
    let file_for = |name: &str| -> Result<PathBuf> {
        Ok(root.join(
            index["weight_map"][name]
                .as_str()
                .context("missing tensor in MLX index")?,
        ))
    };
    let name = |id: usize, field: &str| format!("{PREFIX}.ngram_embedding.shards.{id}.{field}");
    // 第 35 组的偏置与量化权重位于两个独立的 Safetensors 文件。
    let weights = file_for(&name(35, "weight"))?;
    let biases = file_for(&name(35, "biases"))?;
    assert_ne!(weights, biases);
    let mut files = HashMap::new();
    for path in [weights, biases] {
        let file = File::open(&path)?;
        // SAFETY: 测试直接读取已完成下载的只读检查点。
        files.insert(path, unsafe { Mmap::map(&file)? });
    }
    let sources = files
        .iter()
        .map(|(path, map)| Ok((path, SafeTensors::deserialize(map)?)))
        .collect::<Result<HashMap<_, _>>>()?;
    let tensor = |key: &str| -> Result<_> { Ok(sources[&file_for(key)?].tensor(key)?) };
    let integers = |key: &str| -> Result<&[u8]> { Ok(tensor(&format!("{PREFIX}.{key}"))?.data()) };
    let text = ModelInfo::open(&root)?.text;
    let lookup = PleLookup::new(
        text.vocab_size.try_into()?,
        serde_json::from_value(text.eos_token_id)?,
        bytemuck::pod_read_unaligned(integers("layer_multipliers")?),
        bytemuck::pod_read_unaligned(integers("ngram_heads_offsets")?),
        bytemuck::pod_read_unaligned(integers("ngram_heads_vocab_sizes")?),
    )?;
    let part = |key: String| -> Result<PlePart> {
        let path = file_for(&key)?;
        let view = tensor(&key)?;
        let offset = view.data().as_ptr() as usize - files[&path].as_ptr() as usize;
        Ok(PlePart {
            path,
            offset: offset as u64,
            rows: view.shape()[0],
        })
    };
    let mut parts = Vec::new();
    let mut ids = Vec::new();
    let mut expected = Vec::new();
    let mut first = 0;
    for id in 0..=35 {
        let weights = part(name(id, "weight"))?;
        for row in [weights.rows - 1, 1, 0, 1] {
            ids.push((first + row) as u32);
            for (field, bytes) in [("weight", 64), ("scales", 4), ("biases", 4)] {
                let view = tensor(&name(id, field))?;
                expected.extend_from_slice(&view.data()[row * bytes..(row + 1) * bytes]);
            }
            expected.extend_from_slice(&[0; 8]);
        }
        first += weights.rows;
        parts.push(MlxPart {
            weights,
            scales: part(name(id, "scales"))?,
            biases: part(name(id, "biases"))?,
        });
    }
    let verify = |mode| -> Result<()> {
        let storage = Storage::open_mlx(parts.clone(), mode)?;
        let mut reader = Reader::new(storage, lookup.clone(), mode, 512 * 1024)?;
        let mut stats = PleStats::default();
        assert_eq!(reader.read(Query::Rows(ids.clone()), &mut stats)?, expected);
        let reads = stats.storage_reads;
        assert_eq!(reader.read(Query::Rows(ids.clone()), &mut stats)?, expected);
        assert_eq!(stats.storage_reads, reads);
        assert_eq!(stats.cache_hit_rows, 3 * parts.len() as u64);
        Ok(())
    };
    #[cfg(target_os = "macos")]
    verify(PleMode::Direct)?;
    verify(PleMode::Mmap)
}
