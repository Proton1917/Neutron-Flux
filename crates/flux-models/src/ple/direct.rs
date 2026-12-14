use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread::{self, JoinHandle};

use anyhow::{Context, Result, ensure};

use super::{MAX_ROWS_PER_READ, Miss, PleStats, ROW_BYTES, Storage};

const DEPTH: usize = 32;

pub(super) struct DirectReads {
    lanes: Vec<Lane>,
    page: u64,
}

impl DirectReads {
    pub(super) fn new(storage: &Arc<Storage>) -> Result<Self> {
        // SAFETY: sysconf 查询操作系统页大小。
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        ensure!(page > 0, "read page size for PLE I/O");
        let page = page as u64;
        let lanes = (0..DEPTH)
            .map(|id| Lane::start(storage.clone(), id, page))
            .collect::<Result<_>>()?;
        Ok(Self { lanes, page })
    }

    pub(super) fn fetch(
        &mut self,
        mut misses: &[Miss<'_>],
        stats: &mut PleStats,
        mut emit: impl FnMut(&Miss<'_>, &[u8]),
    ) -> Result<()> {
        let all = misses;
        let width = self.lanes.len().min(misses.len());
        let mut started = 0;
        for (index, lane) in self.lanes[..width].iter_mut().enumerate() {
            let mut count = misses.len().div_ceil(width - index);
            // 同一物理页上的查询由同一个线程读取，保留连续区间的合并机会。
            while count < misses.len() {
                let previous = &misses[count - 1];
                let next = &misses[count];
                if previous.file_index != next.file_index
                    || !overlap(previous.offset, next.offset, self.page)
                {
                    break;
                }
                count += 1;
            }
            let (part, rest) = misses.split_at(count);
            lane.submit(part)?;
            started += 1;
            if rest.is_empty() {
                break;
            }
            misses = rest;
        }
        // 先取回全部批次。出现 I/O 错误时，下一次请求从空队列开始。
        let lanes = &mut self.lanes[..started];
        let mut result = Ok(());
        for lane in &mut *lanes {
            let (batch, status) = lane.done.recv().context("PLE read thread stopped")?;
            lane.batch = batch;
            stats.storage_reads += lane.batch.reads;
            stats.storage_bytes += lane.batch.bytes;
            result = result.and(status);
        }
        result?;
        for (miss, row) in all
            .iter()
            .zip(lanes.iter().flat_map(|lane| &lane.batch.rows))
        {
            emit(miss, row);
        }
        Ok(())
    }
}

fn overlap(previous: u64, next: u64, page: u64) -> bool {
    previous + ROW_BYTES as u64 == next || (previous + ROW_BYTES as u64 - 1) / page == next / page
}

struct Lane {
    worker: Option<(SyncSender<Batch>, JoinHandle<()>)>,
    done: Receiver<(Batch, Result<()>)>,
    batch: Batch,
}

impl Lane {
    fn start(storage: Arc<Storage>, id: usize, page: u64) -> Result<Self> {
        let (send, requests) = mpsc::sync_channel::<Batch>(1);
        let (reply, done) = mpsc::sync_channel(1);
        let thread = thread::Builder::new()
            .name(format!("flux-ple-read-{id}"))
            .spawn(move || {
                let mut scratch = Vec::new();
                while let Ok(mut batch) = requests.recv() {
                    let result = batch.read(&storage, page, &mut scratch);
                    if reply.send((batch, result)).is_err() {
                        break;
                    }
                }
            })
            .context("start PLE read thread")?;
        Ok(Self {
            worker: Some((send, thread)),
            done,
            batch: Batch::default(),
        })
    }

    fn submit(&mut self, misses: &[Miss<'_>]) -> Result<()> {
        let mut batch = std::mem::take(&mut self.batch);
        batch.locations.clear();
        batch
            .locations
            .extend(misses.iter().map(|m| (m.file_index, m.offset)));
        let (send, _) = self.worker.as_ref().expect("PLE read thread owned by lane");
        send.send(batch)
            .map_err(|_| anyhow::anyhow!("PLE read thread stopped"))
    }
}

impl Drop for Lane {
    fn drop(&mut self) {
        if let Some((sender, thread)) = self.worker.take() {
            drop(sender);
            let _ = thread.join();
        }
    }
}

#[derive(Default)]
struct Batch {
    locations: Vec<(usize, u64)>,
    rows: Vec<[u8; ROW_BYTES]>,
    reads: u64,
    bytes: u64,
}

impl Batch {
    fn read(&mut self, storage: &Storage, page: u64, scratch: &mut Vec<u8>) -> Result<()> {
        self.rows.resize(self.locations.len(), [0; ROW_BYTES]);
        self.reads = 0;
        self.bytes = 0;
        let mut start = 0;
        while start < self.locations.len() {
            let (file, offset) = self.locations[start];
            let mut end = start + 1;
            while end < self.locations.len() {
                let (next_file, next) = self.locations[end];
                if next_file != file
                    || next - offset > ((MAX_ROWS_PER_READ - 1) * ROW_BYTES) as u64
                    || !overlap(self.locations[end - 1].1, next, page)
                {
                    break;
                }
                end += 1;
            }
            let bytes = (self.locations[end - 1].1 - offset) as usize + ROW_BYTES;
            let data = storage.files[file].read(offset, bytes, scratch)?;
            self.reads += 1;
            self.bytes += bytes as u64;
            for i in start..end {
                let begin = (self.locations[i].1 - offset) as usize;
                self.rows[i].copy_from_slice(&data[begin..begin + ROW_BYTES]);
            }
            start = end;
        }
        Ok(())
    }
}
