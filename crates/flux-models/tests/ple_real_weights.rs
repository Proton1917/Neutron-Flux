use std::path::PathBuf;

use anyhow::{Context, Result};
use flux_models::ple::{BYTES_PER_TOKEN, PleMode, ROW_BYTES, dequantize_row};
use flux_models::qwen4::Model;
use half::bf16;

// 原始 Qwen4 tokenizer 编码“你好，世界”、EOS 和“流式”。行号采用 Transformers 2b15259 的计算语义。
const TOKENS: [u32; 6] = [109266, 3709, 96748, 248044, 96114, 96102];
const ROWS: [[u32; 16]; 6] = [
    [
        5853311, 12944447, 29093307, 37196466, 43292060, 52487509, 63434065, 70923435, 83299438,
        92143781, 107722669, 112597619, 122553973, 136268524, 149629368, 150916325,
    ],
    [
        5344192, 11636867, 29586348, 37585353, 40187282, 56933587, 60308264, 72924123, 83942380,
        92177072, 108434931, 117705637, 123802631, 137071504, 148365546, 152376629,
    ],
    [
        9274284, 19344959, 28199393, 36649868, 49508574, 59604609, 69624356, 75269289, 82706359,
        97022544, 105862213, 114106189, 126625717, 134729866, 140992641, 150174904,
    ],
    [
        3359256, 11515944, 26315333, 35990689, 40873615, 56923015, 67250753, 72500697, 84065184,
        90536670, 103312497, 115358452, 120809445, 134857261, 140488485, 159203064,
    ],
    [
        1003082, 12672276, 25016582, 38653082, 44613421, 50110548, 61933290, 78793814, 88028295,
        98903165, 101794954, 116181817, 120618531, 139609654, 147434552, 153586206,
    ],
    [
        7834652, 11523884, 28708416, 34487494, 42744362, 58259389, 68678770, 79791965, 89139923,
        91110300, 106658829, 115054138, 122079624, 139877182, 140809757, 155218754,
    ],
];

const LANES: [usize; 12] = [0, 29, 31, 32, 47, 63, 64, 77, 95, 96, 105, 127];

// 原始分片的首尾行和文件交界，BF16 位表示来自 NumPy 解包和 PyTorch 舍入。
const WEIGHT_ROWS: [(u32, [u8; 8], [u16; 12]); 6] = [
    (
        0,
        [139, 154, 8, 126, 70, 169, 106, 132],
        [
            16006, 48776, 48913, 16126, 48675, 48575, 15890, 16161, 48650, 15968, 48845, 48641,
        ],
    ),
    (
        40_000_895,
        [62, 135, 136, 117, 127, 155, 217, 104],
        [
            16028, 15744, 15868, 48650, 16022, 15879, 48871, 15782, 48832, 15738, 48872, 48575,
        ],
    ),
    (
        40_000_896,
        [115, 141, 200, 115, 61, 214, 135, 50],
        [
            48790, 48896, 48790, 16158, 15840, 48402, 48393, 48598, 48598, 15827, 15969, 15671,
        ],
    ),
    (
        80_001_792,
        [209, 124, 188, 151, 172, 123, 191, 223],
        [
            48857, 15850, 15736, 48726, 15886, 48527, 16022, 48542, 15760, 15914, 16101, 47926,
        ],
    ),
    (
        120_002_688,
        [128, 185, 134, 61, 129, 141, 151, 74],
        [
            48893, 15805, 48478, 15756, 15966, 15890, 15288, 15873, 16029, 15947, 48673, 16034,
        ],
    ),
    (
        160_003_583,
        [45, 163, 165, 101, 88, 189, 184, 138],
        [
            15554, 47989, 14648, 47954, 48095, 14800, 48296, 15411, 48267, 15155, 48311, 47571,
        ],
    ),
];

#[test]
#[ignore = "通过 NEUTRON_FLUX_MODEL 指定原始 AutoRound INT4 PLE 检查点。"]
fn ple_reads_original_rows_and_preserves_ngram_order() -> Result<()> {
    let path = std::env::var_os("NEUTRON_FLUX_MODEL").context("set NEUTRON_FLUX_MODEL")?;
    let model = Model::open(&PathBuf::from(path))?;
    let mmap = model.ple_store(PleMode::Mmap, 0)?;
    #[cfg(target_os = "macos")]
    let store = model.ple_store(PleMode::Direct, 512 * 1024)?;
    #[cfg(not(target_os = "macos"))]
    let store = model.ple_store(PleMode::Mmap, 512 * 1024)?;

    let adjacent = [1_250_028, 1_250_027, 1_250_028];
    let merged = store.read_rows(&adjacent)?.wait()?;
    assert_eq!(merged.len(), ROW_BYTES * adjacent.len());
    let snapshot = store.stats();
    assert_eq!(snapshot.requested_rows, 3);
    assert_eq!(snapshot.unique_rows, 2);
    assert_eq!(snapshot.storage_reads, 1);
    assert_eq!(snapshot.storage_bytes, 2 * ROW_BYTES as u64);
    assert_eq!(store.read_rows(&adjacent)?.wait()?, merged);
    assert_eq!(store.stats().cache_hit_rows, 2);
    assert_eq!(store.stats().storage_reads, 1);

    let expected_rows = WEIGHT_ROWS.map(|(row, _, _)| row);
    let packed = store.read_rows(&expected_rows)?.wait()?;
    assert_eq!(packed, mmap.read_rows(&expected_rows)?.wait()?);
    for (data, (row, prefix, values)) in packed.chunks_exact(ROW_BYTES).zip(WEIGHT_ROWS) {
        assert_eq!(data[..prefix.len()], prefix, "packed PLE row {row}");
        let output = dequantize_row(data.try_into()?);
        let actual = LANES.map(|lane| bf16::from_f32(output[lane]).to_bits());
        assert_eq!(actual, values, "BF16 PLE row {row}");
    }

    let expected = mmap.read_rows(ROWS.as_flattened())?.wait()?;
    assert_eq!(expected.len(), BYTES_PER_TOKEN * TOKENS.len());
    assert_eq!(store.prefetch(&[], &TOKENS)?.wait()?, expected);
    let after_eos = store.prefetch(&TOKENS[2..4], &TOKENS[4..])?;
    let through_eos = store.prefetch(&TOKENS[..1], &TOKENS[1..4])?;
    assert_eq!(
        through_eos.wait()?,
        expected[BYTES_PER_TOKEN..4 * BYTES_PER_TOKEN]
    );
    assert_eq!(after_eos.wait()?, expected[4 * BYTES_PER_TOKEN..]);
    Ok(())
}
