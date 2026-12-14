use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread::{self, JoinHandle};

use anyhow::{Context, Result, ensure};

use super::{Location, MAX_READ_BYTES, Miss, PleStats, ROW_BYTES, Storage};

const DEPTH: usize = 32;

pub(super) struct DirectReads {
    lanes: Vec<Lane>,
    page: u64,
    stride: u64,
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
        Ok(Self {
            lanes,
            page,
            stride: storage.stride as u64,
        })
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
                let previous = misses[count - 1].location;
                let next = misses[count].location;
                if !overlap(previous, next, self.page, self.stride) {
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

fn overlap(previous: Location, next: Location, page: u64, stride: u64) -> bool {
    previous.file_index == next.file_index
        && (previous.offset + stride == next.offset
            || (previous.offset + stride - 1) / page == next.offset / page)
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
        batch.locations.extend(misses.iter().map(|m| m.location));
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
    locations: Vec<Location>,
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
        let stride = storage.stride;
        while start < self.locations.len() {
            let first = self.locations[start];
            let mut end = start + 1;
            while end < self.locations.len() {
                let next = self.locations[end];
                if !overlap(self.locations[end - 1], next, page, stride as u64)
                    || next.offset - first.offset > (MAX_READ_BYTES - stride) as u64
                {
                    break;
                }
                end += 1;
            }
            let bytes = (self.locations[end - 1].offset - first.offset) as usize + stride;
            let data = storage.files[first.file_index].read(first.offset, bytes, scratch)?;
            self.reads += 1;
            self.bytes += bytes as u64;
            for i in start..end {
                let location = self.locations[i];
                let begin = (location.offset - first.offset) as usize;
                storage.pack(location, &data[begin..begin + stride], &mut self.rows[i]);
            }
            start = end;
        }
        Ok(())
    }
}
