use std::{sync::mpsc, thread, time::Duration};

use anyhow::{Result, anyhow};
use flux_metal::Memory;
use serde_json::{Value, json};

pub struct Monitor {
    stop: mpsc::Sender<()>,
    worker: thread::JoinHandle<Result<Value>>,
}

impl Monitor {
    pub fn start() -> Result<Self> {
        let initial = Memory::read()?;
        let (stop, receiver) = mpsc::channel();
        let worker = thread::Builder::new().name("flux-memory".into()).spawn(move || {
            let mut high = initial;
            let mut low = initial.headroom();
            let mut samples = 0;
            loop {
                let done = !matches!(receiver.recv_timeout(Duration::from_millis(50)),Err(mpsc::RecvTimeoutError::Timeout));
                let current = Memory::read()?;
                samples += 1;
                high.pressure = high.pressure.max(current.pressure);
                high.wired = high.wired.max(current.wired);
                high.compressed = high.compressed.max(current.compressed);
                high.file_backed = high.file_backed.max(current.file_backed);
                high.swap = high.swap.max(current.swap);
                low = low.min(current.headroom());
                if done {
                    return Ok(json!({
                        "samples": samples, "pressure_peak": high.pressure,
                        "minimum_headroom_bytes":low, "process_footprint_peak_bytes":current.peak_footprint,
                        "wired_peak_bytes":high.wired,"wired_before_bytes":initial.wired,
                        "compressed_peak_bytes":high.compressed, "compressed_before_bytes":initial.compressed,
                        "file_backed_peak_bytes":high.file_backed,
                        "swap_peak_delta_bytes":high.swap.saturating_sub(initial.swap),
                        "swap_delta_bytes":current.swap as i64-initial.swap as i64
                    }));
                }
            }
        })?;
        Ok(Self { stop, worker })
    }

    pub fn finish(self) -> Result<Value> {
        drop(self.stop);
        self.worker
            .join()
            .map_err(|_| anyhow!("内存测量线程异常退出"))?
    }
}
