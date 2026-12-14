use anyhow::Result;
use flux_models::{qwen4::Model, tokenizer::Tokenizer};
use serde_json::Value;

#[cfg(target_os = "macos")]
pub fn bench(model: &Model, tokenizer: &Tokenizer) -> Result<Value> {
    macos::bench(model, tokenizer)
}

#[cfg(not(target_os = "macos"))]
pub fn bench(_model: &Model, _tokenizer: &Tokenizer) -> Result<Value> {
    anyhow::bail!("PLE benchmark requires macOS F_NOCACHE and process I/O counters")
}

#[cfg(target_os = "macos")]
mod macos {
    use std::hint::black_box;
    use std::mem::MaybeUninit;
    use std::process::Command;
    use std::time::{Duration, Instant};

    use anyhow::{Context, ensure};
    use flux_models::ple::{
        DEFAULT_PLE_CACHE_BYTES, MLX_ROW_BYTES, PleMode, PleStats, PleStore, ROW_BYTES,
    };
    use serde_json::json;

    use super::*;

    const PREFILL_TOKENS: usize = 512;
    const DECODE_TOKENS: usize = 128;
    const ROW_BATCH: usize = 32;
    const WARMUPS: usize = 2;
    const REPEATS: usize = 7;
    const INPUT: &str = concat!(
        include_str!("../../../README.md"),
        "\n\n",
        include_str!("../../../docs/ARCHITECTURE.md"),
        "\n\n",
        include_str!("../../../docs/QWEN4.md"),
        "\n\n",
        include_str!("../../../validation/README.md"),
    );

    pub(super) fn bench(model: &Model, tokenizer: &Tokenizer) -> Result<Value> {
        let tokens = tokenizer.encode_ordinary(INPUT);
        let tokens = tokens
            .get(..PREFILL_TOKENS + DECODE_TOKENS)
            .context("PLE benchmark documents must span 640 tokens")?;
        let table_rows = u32::try_from(
            model.stats.ple
                / if model.mlx() {
                    MLX_ROW_BYTES
                } else {
                    ROW_BYTES
                },
        )?;
        let mut modes = Vec::new();
        for (label, mode) in [("direct", PleMode::Direct), ("mmap", PleMode::Mmap)] {
            let uncached = model.ple_store(mode, 0)?;
            let first_uncached = measure_text(&uncached, tokens, 1)?;
            warm_text(&uncached, tokens)?;
            let repeated_uncached = measure_text(&uncached, tokens, REPEATS)?;
            let consecutive_rows = measure_rows(&uncached, table_rows, true)?;
            let dispersed_rows = measure_rows(&uncached, table_rows, false)?;
            drop(uncached);

            let cache = model.ple_store(mode, DEFAULT_PLE_CACHE_BYTES)?;
            let first_cached = measure_text(&cache, tokens, 1)?;
            warm_text(&cache, tokens)?;
            let repeated_cached = measure_text(&cache, tokens, REPEATS)?;
            modes.push(json!({
                "mode": label,
                "cache_disabled_first_pass": first_uncached,
                "cache_disabled_repeated_passes": repeated_uncached,
                "cold_row_cache": first_cached,
                "warm_row_cache": repeated_cached,
                "consecutive_rows": consecutive_rows,
                "dispersed_rows": dispersed_rows,
            }));
        }
        Ok(json!({
            "table_bytes": model.stats.ple,
            "table_rows": table_rows,
            "prefill_tokens": PREFILL_TOKENS,
            "decode_tokens": DECODE_TOKENS,
            "control_batch_rows": ROW_BATCH,
            "warmups": WARMUPS,
            "repeats": REPEATS,
            "text_source": "README.md、docs/ARCHITECTURE.md、docs/QWEN4.md、validation/README.md",
            "timing": "从提交读请求到取得原始行字节。先整批读取前缀，再带两项历史逐 token 查表。",
            "cache_state": "冷缓存指空的应用行缓存。各测量沿用当时的系统文件缓存，文件页可能已有缓存。",
            "io_counters": "storage 统计读取范围和字节数。process 统计 macOS 归于此进程的磁盘读取、缺页载入及物理内存占用。system_file_backed_bytes 为全系统文件映射页。",
            "modes": modes,
        }))
    }

    fn warm_text(store: &PleStore, tokens: &[u32]) -> Result<()> {
        let mut prefill = Vec::new();
        let mut decode = Vec::new();
        for _ in 0..WARMUPS {
            text_pass(store, tokens, &mut prefill, &mut decode)?;
        }
        Ok(())
    }

    fn measure_text(store: &PleStore, tokens: &[u32], passes: usize) -> Result<Value> {
        let before = Snapshot::read(store)?;
        let mut prefill = Vec::with_capacity(passes);
        let mut decode = Vec::with_capacity(passes * DECODE_TOKENS);
        for _ in 0..passes {
            text_pass(store, tokens, &mut prefill, &mut decode)?;
        }
        let after = Snapshot::read(store)?;
        Ok(json!({
            "prefill_latency_us": latency(&mut prefill),
            "decode_row_fetch_latency_us": latency(&mut decode),
            "counters": after.delta(before),
        }))
    }

    fn text_pass(
        store: &PleStore,
        tokens: &[u32],
        prefill: &mut Vec<Duration>,
        decode: &mut Vec<Duration>,
    ) -> Result<()> {
        let start = Instant::now();
        black_box(store.prefetch(&[], &tokens[..PREFILL_TOKENS])?.wait()?);
        prefill.push(start.elapsed());
        for position in PREFILL_TOKENS..tokens.len() {
            let start = Instant::now();
            black_box(
                store
                    .prefetch(
                        &tokens[position - 2..position],
                        &tokens[position..=position],
                    )?
                    .wait()?,
            );
            decode.push(start.elapsed());
        }
        Ok(())
    }

    fn measure_rows(store: &PleStore, table_rows: u32, consecutive: bool) -> Result<Value> {
        let before = Snapshot::read(store)?;
        let mut samples = Vec::with_capacity(REPEATS);
        let stride = table_rows / (REPEATS * ROW_BATCH) as u32;
        for batch in 0..REPEATS {
            let rows: [u32; ROW_BATCH] = std::array::from_fn(|index| {
                if consecutive {
                    (batch as u32 + 1) * 4096 + index as u32
                } else {
                    ((index * REPEATS + batch) as u32) * stride
                }
            });
            let start = Instant::now();
            black_box(store.read_rows(&rows)?.wait()?);
            samples.push(start.elapsed());
        }
        let after = Snapshot::read(store)?;
        Ok(json!({"latency_us": latency(&mut samples), "counters": after.delta(before)}))
    }

    fn latency(samples: &mut [Duration]) -> Value {
        samples.sort_unstable();
        let percentile = |rank: usize| {
            let position = (samples.len() * rank).div_ceil(100) - 1;
            samples[position].as_secs_f64() * 1e6
        };
        json!({"samples": samples.len(), "p50": percentile(50), "p95": percentile(95)})
    }

    struct Snapshot {
        stats: PleStats,
        disk_read_bytes: u64,
        pageins: u64,
        footprint_bytes: u64,
        file_backed_bytes: u64,
    }

    impl Snapshot {
        fn read(store: &PleStore) -> Result<Self> {
            let file_backed_bytes = file_backed_bytes()?;
            let mut usage = MaybeUninit::<libc::rusage_info_v4>::uninit();
            // SAFETY: RUSAGE_INFO_V4 将结果写入与该版本对应的缓冲区。
            let result = unsafe {
                libc::proc_pid_rusage(
                    libc::getpid(),
                    libc::RUSAGE_INFO_V4,
                    usage.as_mut_ptr().cast(),
                )
            };
            if result != 0 {
                return Err(std::io::Error::last_os_error())
                    .context("read PLE process I/O counters");
            }
            // SAFETY: proc_pid_rusage 成功后填充了整个 rusage_info_v4。
            let usage = unsafe { usage.assume_init() };
            Ok(Self {
                stats: store.stats(),
                disk_read_bytes: usage.ri_diskio_bytesread,
                pageins: usage.ri_pageins,
                footprint_bytes: usage.ri_phys_footprint,
                file_backed_bytes,
            })
        }

        fn delta(self, before: Self) -> Value {
            let now = self.stats;
            let old = before.stats;
            json!({
                "requests": now.requests - old.requests,
                "requested_rows": now.requested_rows - old.requested_rows,
                "unique_rows_per_request_sum": now.unique_rows - old.unique_rows,
                "cached_unique_row_hits": now.cache_hit_rows - old.cache_hit_rows,
                "cache_capacity_bytes": now.cache_capacity_bytes,
                "cache_rows_before": old.cached_rows,
                "cache_rows_after": now.cached_rows,
                "storage_ranges": now.storage_reads - old.storage_reads,
                "storage_bytes": now.storage_bytes - old.storage_bytes,
                "process_disk_read_bytes": self.disk_read_bytes - before.disk_read_bytes,
                "process_pageins": self.pageins - before.pageins,
                "process_footprint_before_bytes": before.footprint_bytes,
                "process_footprint_after_bytes": self.footprint_bytes,
                "system_file_backed_before_bytes": before.file_backed_bytes,
                "system_file_backed_after_bytes": self.file_backed_bytes,
            })
        }
    }

    fn file_backed_bytes() -> Result<u64> {
        let sample = Command::new("/usr/bin/vm_stat")
            .output()
            .context("run vm_stat")?;
        ensure!(
            sample.status.success(),
            "vm_stat exited with {}",
            sample.status
        );
        let stdout = std::str::from_utf8(&sample.stdout)?;
        let pages = stdout
            .lines()
            .find_map(|line| line.strip_prefix("File-backed pages:"))
            .context("vm_stat File-backed pages")?
            .trim()
            .trim_end_matches('.')
            .parse::<u64>()?;
        // SAFETY: _SC_PAGESIZE 只查询本进程的页大小。
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        ensure!(page_size > 0, "read system page size");
        Ok(pages * page_size as u64)
    }
}
