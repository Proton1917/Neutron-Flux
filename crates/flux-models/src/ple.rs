mod cache;
mod direct;
#[cfg(test)]
mod mlx_test;

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use half::f16;
use memmap2::{Advice, Mmap, MmapOptions};

use self::cache::RowCache;
use self::direct::DirectReads;

pub const ROW_BYTES: usize = 80;
pub const ROW_FEATURES: usize = 128;
pub const ROWS_PER_TOKEN: usize = 16;
pub const BYTES_PER_TOKEN: usize = ROWS_PER_TOKEN * ROW_BYTES;
pub const DEFAULT_PLE_CACHE_BYTES: usize = 512 * 1024 * 1024;
const HEADS_PER_NGRAM: usize = ROWS_PER_TOKEN / 2;
const MAX_READ_BYTES: usize = 1024 * 1024;
const MLX_QUANT_BYTES: usize = ROW_FEATURES / 2;
const MLX_PAIR_BYTES: usize = 2 * size_of::<u16>();
/// MLX 磁盘上每行的权重、比例和偏置总字节数。设备输入步长为 ROW_BYTES。
pub const MLX_ROW_BYTES: usize = MLX_QUANT_BYTES + 2 * MLX_PAIR_BYTES;

#[derive(Clone, Debug)]
pub struct PlePart {
    pub path: PathBuf,
    pub offset: u64,
    pub rows: usize,
}

#[derive(Clone, Debug)]
pub struct MlxPart {
    pub weights: PlePart,
    pub scales: PlePart,
    pub biases: PlePart,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PleMode {
    #[default]
    Direct,
    Mmap,
}

#[derive(Clone, Debug)]
pub struct PleLookup {
    vocab_size: u32,
    eos: u32,
    multipliers: [i64; 3],
    offsets: [i64; ROWS_PER_TOKEN],
    vocab_sizes: [i64; ROWS_PER_TOKEN],
    table_rows: u32,
}

impl PleLookup {
    pub fn new(
        vocab_size: u32,
        eos: u32,
        multipliers: [i64; 3],
        offsets: [i64; ROWS_PER_TOKEN],
        vocab_sizes: [i64; ROWS_PER_TOKEN],
    ) -> Result<Self> {
        ensure!(
            eos < vocab_size,
            "PLE EOS token {eos} exceeds vocabulary {vocab_size}"
        );
        let mut table_rows = 0i64;
        for (&offset, &vocab) in offsets.iter().zip(&vocab_sizes) {
            ensure!(offset == table_rows && vocab > 0, "invalid PLE head range");
            table_rows = offset
                .checked_add(vocab)
                .context("PLE head range overflow")?;
        }
        Ok(Self {
            vocab_size,
            eos,
            multipliers,
            offsets,
            vocab_sizes,
            table_rows: u32::try_from(table_rows).context("PLE table exceeds u32 row index")?,
        })
    }

    pub fn rows(&self, history: &[u32], tokens: &[u32]) -> Result<Vec<[u32; ROWS_PER_TOKEN]>> {
        Ok(self.row_indices(history, tokens)?.collect())
    }

    /// 按拓扑有序树节点计算 PLE 行号。parents[0] 须为 0，其余节点满足 parents[u] < u。
    pub fn tree_rows(
        &self,
        history: &[u32],
        tokens: &[u32],
        parents: &[u8],
    ) -> Result<Vec<[u32; ROWS_PER_TOKEN]>> {
        ensure!(history.len() <= 2, "PLE history holds at most two tokens");
        ensure!(
            !tokens.is_empty() && tokens.len() == parents.len(),
            "PLE tree tokens and parents length mismatch"
        );
        ensure!(parents[0] == 0, "PLE tree root parent must be 0");
        let mut out = Vec::with_capacity(tokens.len());
        for (u, &token) in tokens.iter().enumerate() {
            let ctx: [u32; 2];
            let ctx_slice: &[u32] = if u == 0 {
                history
            } else {
                let p1 = usize::from(parents[u]);
                ensure!(
                    p1 < u,
                    "PLE tree parent {p1} out of topological order at {u}"
                );
                if p1 == 0 {
                    if let Some(&prev) = history.last() {
                        ctx = [prev, tokens[0]];
                        &ctx
                    } else {
                        ctx = [tokens[0], 0];
                        &ctx[..1]
                    }
                } else {
                    let p2 = usize::from(parents[p1]);
                    ctx = [tokens[p2], tokens[p1]];
                    &ctx
                }
            };
            let row = self
                .row_indices(ctx_slice, std::slice::from_ref(&token))?
                .next()
                .expect("single token yields one PLE row set");
            out.push(row);
        }
        Ok(out)
    }

    fn row_indices<'a>(
        &'a self,
        history: &[u32],
        tokens: &'a [u32],
    ) -> Result<impl Iterator<Item = [u32; ROWS_PER_TOKEN]> + 'a> {
        ensure!(history.len() <= 2, "PLE history holds at most two tokens");
        if let Some(&token) = history
            .iter()
            .chain(tokens)
            .find(|&&token| token >= self.vocab_size)
        {
            anyhow::bail!("PLE token {token} exceeds vocabulary {}", self.vocab_size);
        }

        let mut context = [self.eos; 2];
        context[2 - history.len()..].copy_from_slice(history);
        Ok(tokens.iter().map(move |&token| {
            // 前一个 token 为 EOS 时，三元组的两项历史均从新段落起点填充。
            let older = if context[1] == self.eos {
                self.eos
            } else {
                context[0]
            };
            let [current, previous, older] = [token, context[1], older].map(i64::from);
            let bigram = current.wrapping_mul(self.multipliers[0])
                ^ previous.wrapping_mul(self.multipliers[1]);
            let trigram = bigram ^ older.wrapping_mul(self.multipliers[2]);
            context = [context[1], token];
            std::array::from_fn(|head| {
                let mixed = if head < HEADS_PER_NGRAM {
                    bigram
                } else {
                    trigram
                };
                (self.offsets[head] + mixed.rem_euclid(self.vocab_sizes[head])) as u32
            })
        }))
    }
}

pub fn dequantize_row(row: &[u8; ROW_BYTES]) -> [f32; ROW_FEATURES] {
    let coefficient = |offset| f16::from_le_bytes([row[offset], row[offset + 1]]).to_f32();
    let mut output = [0.0; ROW_FEATURES];
    for (group, elements) in output.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let scale = coefficient(64 + 2 * group);
        let minimum = coefficient(72 + 2 * group);
        let packed_offset = (group % 2) * 32;
        let shift = (group / 2) * 4;
        for (index, element) in elements.iter_mut().enumerate() {
            let quantized = (row[packed_offset + index] >> shift) & 15;
            *element = f32::from(quantized).mul_add(scale, minimum);
        }
    }
    output
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PleStats {
    pub requests: u64,
    pub requested_rows: u64,
    pub unique_rows: u64,
    pub cache_hit_rows: u64,
    pub storage_reads: u64,
    pub storage_bytes: u64,
    pub cached_rows: usize,
    pub cache_capacity_bytes: usize,
    pub worker_time: Duration,
}

pub struct Pending {
    receiver: Receiver<Result<Vec<u8>>>,
}

impl Pending {
    pub fn wait(self) -> Result<Vec<u8>> {
        self.receiver
            .recv()
            .context("PLE worker stopped before delivering rows")?
    }
}

pub struct PleStore {
    pub lookup: PleLookup,
    worker: Option<(SyncSender<Request>, JoinHandle<()>)>,
    stats: Arc<Mutex<PleStats>>,
}

impl PleStore {
    /// parts 按逻辑分片编号排列，offset 为文件内绝对字节偏移。
    pub fn open(
        parts: Vec<PlePart>,
        lookup: PleLookup,
        mode: PleMode,
        cache_bytes: usize,
    ) -> Result<Self> {
        let packed = parts.into_iter().map(|part| (part, None));
        let storage = Storage::open(packed, ROW_BYTES, mode)?;
        Self::start(storage, lookup, mode, cache_bytes)
    }

    /// MLX G64 的三组张量分别定位。上传时依次放入权重、比例、偏置和八个零字节。
    pub fn open_mlx(
        parts: Vec<MlxPart>,
        lookup: PleLookup,
        mode: PleMode,
        cache_bytes: usize,
    ) -> Result<Self> {
        let storage = Storage::open_mlx(parts, mode)?;
        Self::start(storage, lookup, mode, cache_bytes)
    }

    fn start(
        storage: Storage,
        lookup: PleLookup,
        mode: PleMode,
        cache_bytes: usize,
    ) -> Result<Self> {
        ensure!(
            storage.rows >= lookup.table_rows,
            "PLE file ranges contain {} rows, lookup requires {}",
            storage.rows,
            lookup.table_rows
        );
        let mut reader = Reader::new(storage, lookup.clone(), mode, cache_bytes)?;
        let mut state = PleStats {
            cache_capacity_bytes: reader.cache.capacity_bytes(),
            ..PleStats::default()
        };
        let stats = Arc::new(Mutex::new(state));
        let worker_stats = Arc::clone(&stats);
        let (sender, receiver) = mpsc::sync_channel::<Request>(2);
        let thread = thread::Builder::new()
            .name("flux-ple-io".into())
            .spawn(move || {
                while let Ok(Request { query, reply }) = receiver.recv() {
                    let start = Instant::now();
                    state.requests += 1;
                    let result = reader.read(query, &mut state);
                    state.cached_rows = reader.cache.len();
                    state.worker_time += start.elapsed();
                    *worker_stats.lock().expect("PLE stats lock") = state;
                    let _ = reply.send(result);
                }
            })
            .context("start PLE I/O worker")?;
        Ok(Self {
            lookup,
            worker: Some((sender, thread)),
            stats,
        })
    }

    /// history 从旧到新排列。返回的字节按 token、二元组头、三元组头排列。
    pub fn prefetch(&self, history: &[u32], tokens: &[u32]) -> Result<Pending> {
        ensure!(history.len() <= 2, "PLE history holds at most two tokens");
        let mut context = [0; 2];
        context[..history.len()].copy_from_slice(history);
        self.enqueue(Query::Tokens {
            context,
            context_len: history.len(),
            tokens: tokens.to_vec(),
        })
    }

    /// 按拓扑有序树节点预取 PLE 行。parents[0] 须为 0，其余节点满足 parents[u] < u。
    pub fn prefetch_tree(
        &self,
        history: &[u32],
        tokens: &[u32],
        parents: &[u8],
    ) -> Result<Pending> {
        let rows: Vec<u32> = self
            .lookup
            .tree_rows(history, tokens, parents)?
            .into_iter()
            .flatten()
            .collect();
        self.read_rows(&rows)
    }

    /// 读取指定逻辑行，按调用者给出的次序返回设备输入字节。
    pub fn read_rows(&self, rows: &[u32]) -> Result<Pending> {
        self.enqueue(Query::Rows(rows.to_vec()))
    }

    pub fn stats(&self) -> PleStats {
        *self.stats.lock().expect("PLE stats lock")
    }

    fn enqueue(&self, query: Query) -> Result<Pending> {
        let (reply, receiver) = mpsc::channel();
        let (sender, _) = self.worker.as_ref().expect("PLE worker owned by store");
        sender
            .send(Request { query, reply })
            .map_err(|_| anyhow::anyhow!("PLE I/O worker stopped"))?;
        Ok(Pending { receiver })
    }
}

impl Drop for PleStore {
    fn drop(&mut self) {
        if let Some((sender, thread)) = self.worker.take() {
            drop(sender);
            let _ = thread.join();
        }
    }
}

struct Request {
    query: Query,
    reply: mpsc::Sender<Result<Vec<u8>>>,
}

enum Query {
    Tokens {
        context: [u32; 2],
        context_len: usize,
        tokens: Vec<u32>,
    },
    Rows(Vec<u32>),
}

struct Storage {
    files: Vec<Shard>,
    ranges: Vec<PartRange>,
    rows: u32,
    stride: usize,
}

struct PartRange {
    start: u32,
    file_index: usize,
    offset: u64,
    affine: Option<[Mmap; 2]>,
}

#[derive(Clone, Copy)]
struct Location {
    file_index: usize,
    offset: u64,
    part: usize,
}

impl PlePart {
    fn check_range(&self, rows: u32, stride: usize, file_len: u64) -> Result<()> {
        ensure!(
            self.rows == rows as usize,
            "inconsistent PLE row count in {}",
            self.path.display()
        );
        let end = self
            .offset
            .checked_add(u64::from(rows) * stride as u64)
            .context("PLE part offset overflow")?;
        ensure!(
            end <= file_len,
            "PLE part at {} extends past {}",
            self.offset,
            self.path.display()
        );
        Ok(())
    }

    fn map_pairs(&self, rows: u32) -> Result<Mmap> {
        // 比例和偏置按张量范围只读映射。量化权重单独打开，沿用 Direct 或 Mmap 策略。
        let file = File::open(&self.path)
            .with_context(|| format!("open PLE coefficients {}", self.path.display()))?;
        self.check_range(rows, MLX_PAIR_BYTES, file.metadata()?.len())?;
        // SAFETY: 范围已按分片大小验证，运行期间原始权重以只读方式保留。
        let map = unsafe {
            MmapOptions::new()
                .offset(self.offset)
                .len(self.rows * MLX_PAIR_BYTES)
                .map(&file)
        }
        .with_context(|| format!("map PLE coefficients {}", self.path.display()))?;
        map.advise(Advice::Random)?;
        Ok(map)
    }
}

struct Shard {
    path: PathBuf,
    len: u64,
    backing: Backing,
}

enum Backing {
    Direct(File),
    Mmap(Mmap),
}

impl Storage {
    fn open_mlx(parts: Vec<MlxPart>, mode: PleMode) -> Result<Self> {
        let planes = parts
            .into_iter()
            .map(|part| (part.weights, Some([part.scales, part.biases])));
        Self::open(planes, MLX_QUANT_BYTES, mode)
    }

    fn open(
        parts: impl ExactSizeIterator<Item = (PlePart, Option<[PlePart; 2]>)>,
        stride: usize,
        mode: PleMode,
    ) -> Result<Self> {
        let mut files = Vec::new();
        let mut indices = HashMap::new();
        let mut ranges = Vec::with_capacity(parts.len());
        let mut rows = 0u32;
        for (part, planes) in parts {
            let file_index = match indices.get(&part.path) {
                Some(&file_index) => file_index,
                None => {
                    let file_index = files.len();
                    files.push(Shard::open(&part.path, mode)?);
                    indices.insert(part.path.clone(), file_index);
                    file_index
                }
            };
            let file = &files[file_index];
            let part_rows = u32::try_from(part.rows).context("PLE part exceeds u32 row index")?;
            ensure!(part_rows > 0, "empty PLE part in {}", file.path.display());
            part.check_range(part_rows, stride, file.len)?;
            let affine = match planes {
                Some([scales, biases]) => {
                    Some([scales.map_pairs(part_rows)?, biases.map_pairs(part_rows)?])
                }
                None => None,
            };
            ranges.push(PartRange {
                start: rows,
                file_index,
                offset: part.offset,
                affine,
            });
            rows = rows
                .checked_add(part_rows)
                .context("PLE table exceeds u32 row index")?;
        }
        Ok(Self {
            files,
            ranges,
            rows,
            stride,
        })
    }

    fn location(&self, row: u32) -> Location {
        let part = self.ranges.partition_point(|range| range.start <= row) - 1;
        let range = &self.ranges[part];
        Location {
            file_index: range.file_index,
            offset: range.offset + u64::from(row - range.start) * self.stride as u64,
            part,
        }
    }

    fn pack(&self, location: Location, data: &[u8], row: &mut [u8; ROW_BYTES]) {
        row[..self.stride].copy_from_slice(data);
        let part = &self.ranges[location.part];
        if let Some([scales, biases]) = &part.affine {
            let index = (location.offset - part.offset) as usize / MLX_QUANT_BYTES;
            let range = index * MLX_PAIR_BYTES..(index + 1) * MLX_PAIR_BYTES;
            let bias_start = MLX_QUANT_BYTES + MLX_PAIR_BYTES;
            row[MLX_QUANT_BYTES..bias_start].copy_from_slice(&scales[range.clone()]);
            row[bias_start..MLX_ROW_BYTES].copy_from_slice(&biases[range]);
            row[MLX_ROW_BYTES..].fill(0);
        }
    }

    fn count_coefficients(&self, count: usize, stats: &mut PleStats) {
        if self.stride == MLX_QUANT_BYTES {
            stats.storage_reads += 2 * count as u64;
            stats.storage_bytes += (2 * count * MLX_PAIR_BYTES) as u64;
        }
    }
}

impl Shard {
    fn open(path: &Path, mode: PleMode) -> Result<Self> {
        let file =
            File::open(path).with_context(|| format!("open PLE shard {}", path.display()))?;
        let len = file.metadata()?.len();
        let backing = match mode {
            PleMode::Direct => {
                set_no_cache(&file)
                    .with_context(|| format!("configure direct I/O for {}", path.display()))?;
                Backing::Direct(file)
            }
            PleMode::Mmap => {
                // SAFETY: 模型分片遵循项目的只读约定，映射期间保持内容和长度。
                let map = unsafe { MmapOptions::new().map(&file) }
                    .with_context(|| format!("map PLE shard {}", path.display()))?;
                Backing::Mmap(map)
            }
        };
        Ok(Self {
            path: path.to_path_buf(),
            len,
            backing,
        })
    }

    fn read<'a>(&'a self, offset: u64, bytes: usize, scratch: &'a mut Vec<u8>) -> Result<&'a [u8]> {
        match &self.backing {
            Backing::Direct(file) => {
                scratch.resize(bytes, 0);
                file.read_exact_at(scratch, offset).with_context(|| {
                    format!(
                        "read {bytes} PLE bytes at {offset} from {}",
                        self.path.display()
                    )
                })?;
                Ok(scratch)
            }
            Backing::Mmap(map) => Ok(&map[offset as usize..offset as usize + bytes]),
        }
    }
}

#[cfg(target_os = "macos")]
fn set_no_cache(file: &File) -> Result<()> {
    use std::io;
    use std::os::fd::AsRawFd;

    // SAFETY: 文件描述符由 file 保持，F_NOCACHE 接收 int 参数。
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1 as libc::c_int) } == -1 {
        return Err(io::Error::last_os_error().into());
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn set_no_cache(_file: &File) -> Result<()> {
    anyhow::bail!("direct PLE reads require macOS F_NOCACHE")
}

struct Reader {
    lookup: PleLookup,
    storage: Arc<Storage>,
    cache: RowCache,
    scratch: Vec<u8>,
    parallel: Option<DirectReads>,
}

struct Miss<'a> {
    requests: &'a [(u32, usize)],
    location: Location,
}

impl Reader {
    fn new(storage: Storage, lookup: PleLookup, mode: PleMode, cache_bytes: usize) -> Result<Self> {
        let storage = Arc::new(storage);
        let cache = RowCache::new(cache_bytes, storage.rows as usize);
        let parallel = match mode {
            PleMode::Direct => Some(DirectReads::new(&storage)?),
            PleMode::Mmap => None,
        };
        Ok(Self {
            lookup,
            storage,
            cache,
            scratch: Vec::new(),
            parallel,
        })
    }

    fn read(&mut self, query: Query, stats: &mut PleStats) -> Result<Vec<u8>> {
        let mut requests: Vec<(u32, usize)> = match query {
            Query::Tokens {
                context,
                context_len,
                tokens,
            } => self
                .lookup
                .row_indices(&context[..context_len], &tokens)?
                .flatten()
                .enumerate()
                .map(|(slot, row)| (row, slot))
                .collect(),
            Query::Rows(rows) => {
                if let Some(&row) = rows.iter().find(|&&row| row >= self.storage.rows) {
                    anyhow::bail!(
                        "PLE row {row} exceeds storage of {} rows",
                        self.storage.rows
                    );
                }
                rows.into_iter()
                    .enumerate()
                    .map(|(slot, row)| (row, slot))
                    .collect()
            }
        };
        let mut output = vec![0; requests.len() * ROW_BYTES];
        requests.sort_unstable_by_key(|&(row, _)| row);
        stats.requested_rows += requests.len() as u64;
        let mut misses = Vec::new();
        for requests in requests.chunk_by(|left, right| left.0 == right.0) {
            stats.unique_rows += 1;
            let row = requests[0].0;
            if let Some(data) = self.cache.get(row) {
                stats.cache_hit_rows += 1;
                copy_row(&mut output, requests, data);
            } else {
                misses.push(Miss {
                    requests,
                    location: self.storage.location(row),
                });
            }
        }
        // 同一物理文件内的 tensor 次序可以不同于逻辑分片次序。
        misses.sort_unstable_by_key(|miss| (miss.location.file_index, miss.location.offset));
        if let Some(parallel) = &mut self.parallel
            && misses.len() > 1
        {
            parallel.fetch(&misses, stats, |miss, data| {
                self.cache.insert(miss.requests[0].0, data);
                copy_row(&mut output, miss.requests, data);
            })?;
            self.storage.count_coefficients(misses.len(), stats);
            return Ok(output);
        }
        let mut remaining = misses.as_slice();
        let stride = self.storage.stride;
        while let Some(first) = remaining.first() {
            let rows = 1 + remaining[1..]
                .iter()
                .take(MAX_READ_BYTES / stride - 1)
                .enumerate()
                .take_while(|(index, miss)| {
                    miss.location.file_index == first.location.file_index
                        && miss.location.offset
                            == first.location.offset + ((*index + 1) * stride) as u64
                })
                .count();
            let (run, rest) = remaining.split_at(rows);
            let bytes = rows * stride;
            let data = self.storage.files[first.location.file_index].read(
                first.location.offset,
                bytes,
                &mut self.scratch,
            )?;
            stats.storage_reads += 1;
            stats.storage_bytes += bytes as u64;
            self.storage.count_coefficients(rows, stats);
            let mut row = [0; ROW_BYTES];
            for (miss, data) in run.iter().zip(data.chunks_exact(stride)) {
                self.storage.pack(miss.location, data, &mut row);
                self.cache.insert(miss.requests[0].0, &row);
                copy_row(&mut output, miss.requests, &row);
            }
            remaining = rest;
        }
        Ok(output)
    }
}

fn copy_row(output: &mut [u8], requests: &[(u32, usize)], data: &[u8]) {
    for &(_, slot) in requests {
        let start = slot * ROW_BYTES;
        output[start..start + ROW_BYTES].copy_from_slice(data);
    }
}

#[cfg(test)]
mod tree_tests {
    use super::*;

    fn test_lookup() -> PleLookup {
        let mut offsets = [0i64; ROWS_PER_TOKEN];
        let mut vocab_sizes = [0i64; ROWS_PER_TOKEN];
        let mut cursor = 0i64;
        for head in 0..ROWS_PER_TOKEN {
            let size = 97 + (head as i64) * 13;
            offsets[head] = cursor;
            vocab_sizes[head] = size;
            cursor += size;
        }
        PleLookup::new(
            1024,
            2,
            [1315423911, 2654435761, 2246822519],
            offsets,
            vocab_sizes,
        )
        .expect("valid test PLE lookup")
    }

    #[test]
    fn tree_rows_match_serial_branches() -> Result<()> {
        let lookup = test_lookup();
        let tokens = [10u32, 20, 30, 40, 50, 60, 70, 80];
        let linear_parents = [0u8, 0, 1, 2, 3, 4, 5, 6];
        for history in [&[][..], &[7][..], &[5, 7][..], &[5, 2][..]] {
            assert_eq!(
                lookup.tree_rows(history, &tokens, &linear_parents)?,
                lookup.rows(history, &tokens)?
            );
        }

        // 含 EOS 锚点与多分支的 8 节点树，核对每个节点与其唯一根到节点路径的串行结果完全一致。
        let branch_tokens = [2u32, 11, 22, 33, 44, 55, 66, 77];
        let branch_parents = [0u8, 0, 0, 0, 1, 1, 2, 4];
        for history in [&[][..], &[9][..], &[8, 9][..]] {
            let got = lookup.tree_rows(history, &branch_tokens, &branch_parents)?;
            for (u, expected_row) in got.iter().enumerate() {
                let mut path = Vec::new();
                let mut cur = u;
                loop {
                    path.push(branch_tokens[cur]);
                    if cur == 0 {
                        break;
                    }
                    cur = usize::from(branch_parents[cur]);
                }
                path.reverse();
                let serial = lookup.rows(history, &path)?;
                assert_eq!(expected_row, serial.last().unwrap(), "node {u}");
            }
        }
        Ok(())
    }
}
