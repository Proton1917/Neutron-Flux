use anyhow::Result;
use flux_runtime::backend::Memory;
use serde_json::{Value, json};

pub struct Monitor {
    start: Memory,
}

impl Monitor {
    pub fn start() -> Result<Self> {
        Ok(Self {
            start: Memory::read()?,
        })
    }

    pub fn finish(self) -> Result<Value> {
        let end = Memory::read()?;
        Ok(json!({
            "device_total_bytes": end.total,
            "device_free_before_bytes": self.start.free,
            "device_free_after_bytes": end.free,
        }))
    }
}
