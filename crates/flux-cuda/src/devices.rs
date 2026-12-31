use std::ffi::{CStr, OsStr};

use anyhow::{Result, anyhow, ensure};
use flux_models::backend::DeviceReport;
use serde_json::json;

use crate::{Memory, ffi};

fn current_index() -> Result<i32> {
    let mut index = -1;
    ffi::check(unsafe { ffi::nf_current_device(&mut index) })?;
    Ok(index)
}

fn properties(index: i32) -> Result<(String, ffi::DeviceProperties)> {
    let mut name = [0; 256];
    let mut properties = ffi::DeviceProperties::default();
    // The synchronous probe copies the name into our buffer and terminates it.
    ffi::check(unsafe {
        ffi::nf_device_properties(index, name.as_mut_ptr(), name.len(), &mut properties)
    })?;
    let name = unsafe { CStr::from_ptr(name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Ok((name, properties))
}

fn dispatch(mode: Option<&OsStr>) -> Option<&'static str> {
    match mode {
        None => Some("auto"),
        Some(m) if m == "auto" => Some("auto"),
        Some(m) if m == "baseline" => Some("baseline"),
        _ => None,
    }
}

fn capabilities(p: &ffi::DeviceProperties, mode: Option<&str>) -> Result<ffi::DeviceCaps> {
    ensure!(
        p.major >= 8,
        "CUDA 后端需要计算能力 8.0 或更高的 GPU，当前为 {}.{}",
        p.major,
        p.minor
    );
    ensure!(p.prohibited == 0, "当前 GPU 的计算模式禁止 CUDA 计算");
    ensure!(
        mode.is_some(),
        "NFLUX_CUDA_DISPATCH 仅支持 auto 或 baseline"
    );
    Ok(ffi::DeviceCaps {
        major: p.major,
        sm_count: p.sm_count,
        l2_bytes: p.l2_bytes,
        baseline: i32::from(mode == Some("baseline")),
    })
}

pub(super) fn current() -> Result<(String, ffi::DeviceCaps)> {
    let (name, p) = properties(current_index()?)?;
    let mode = dispatch(std::env::var_os("NFLUX_CUDA_DISPATCH").as_deref());
    Ok((name, capabilities(&p, mode)?))
}

fn version(code: i32) -> Option<String> {
    (code > 0).then(|| format!("{}.{}", code / 1000, code % 1000 / 10))
}

struct Inventory {
    current: Result<i32>,
    driver_cuda: i32,
    runtime: i32,
    dispatch: Option<&'static str>,
}

impl Inventory {
    fn report(
        &self,
        index: i32,
        probe: Result<(String, ffi::DeviceProperties)>,
        read_memory: impl FnOnce() -> Result<Memory>,
    ) -> DeviceReport {
        let mut report = DeviceReport {
            index: index as usize,
            name: format!("CUDA {index}"),
            is_default: self.current.as_ref().ok() == Some(&index),
            available: false,
            reason: None,
            total_bytes: None,
            free_bytes: None,
            recommended_bytes: None,
            max_buffer_bytes: None,
            details: json!({
                "driver_supported_cuda_version": version(self.driver_cuda),
                "runtime_version": version(self.runtime),
                "dispatch": self.dispatch,
            }),
        };
        if let Err(error) = &self.current {
            report.details["current_device_error"] = json!(error.to_string());
        }
        let (name, p) = match probe {
            Ok(data) => data,
            Err(error) => {
                report.reason = Some(format!("读取 CUDA 设备属性失败，{error}"));
                return report;
            }
        };
        report.name = name;
        report.total_bytes = Some(p.total_bytes as u64);
        let details = &mut report.details;
        details["compute_capability"] = json!(format!("{}.{}", p.major, p.minor));
        details["sm_count"] = json!(p.sm_count);
        details["l2_bytes"] = json!(p.l2_bytes);
        details["warp_size"] = json!(p.warp_size);
        details["max_threads_per_block"] = json!(p.threads_per_block);
        details["max_threads_per_sm"] = json!(p.threads_per_sm);
        details["shared_memory_per_block_bytes"] = json!(p.shared_per_block);
        details["shared_memory_per_block_optin_bytes"] = json!(p.shared_per_block_optin);
        details["shared_memory_per_sm_bytes"] = json!(p.shared_per_sm);
        if let Err(error) = capabilities(&p, self.dispatch) {
            report.reason = Some(error.to_string());
            return report;
        }

        // cudaMemGetInfo is scoped to the calling thread's current device.
        let total = if report.is_default {
            match read_memory() {
                Ok(memory) => {
                    report.total_bytes = Some(memory.total as u64);
                    report.free_bytes = Some(memory.free as u64);
                    memory.total
                }
                Err(error) => {
                    report.reason = Some(format!("读取 CUDA 显存失败，{error}"));
                    return report;
                }
            }
        } else {
            details["free_bytes_reason"] = json!("仅查询当前 CUDA 设备的实时可用显存");
            p.total_bytes
        };
        report.available = true;
        report.recommended_bytes = Some(Memory::recommended(total));
        report.max_buffer_bytes = Some(total as u64);
        report
    }
}

/// Report devices visible to this process without changing the active CUDA device.
/// Availability checks the backend's device requirements, not a particular model's memory fit.
pub fn devices() -> Result<Vec<DeviceReport>> {
    let (mut count, mut driver_cuda, mut runtime) = (0, 0, 0);
    ffi::check(unsafe { ffi::nf_device_count(&mut count, &mut driver_cuda, &mut runtime) })
        .map_err(|error| anyhow!("CUDA 设备枚举失败，{error}"))?;
    ensure!(
        count > 0,
        "当前进程没有可见的 CUDA 设备，请检查 GPU 和 CUDA_VISIBLE_DEVICES"
    );
    let inventory = Inventory {
        current: current_index(),
        driver_cuda,
        runtime,
        dispatch: dispatch(std::env::var_os("NFLUX_CUDA_DISPATCH").as_deref()),
    };
    Ok((0..count)
        .map(|index| inventory.report(index, properties(index), Memory::read))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inventory() -> Inventory {
        Inventory {
            current: Ok(1),
            driver_cuda: 13020,
            runtime: 12080,
            dispatch: dispatch(Some(OsStr::new("baseline"))),
        }
    }

    fn device() -> ffi::DeviceProperties {
        ffi::DeviceProperties {
            total_bytes: 8 << 30,
            major: 8,
            minor: 6,
            sm_count: 42,
            l2_bytes: 4 << 20,
            shared_per_block_optin: 96 << 10,
            ..Default::default()
        }
    }

    #[test]
    fn only_current_device_queries_free_memory() {
        let list = inventory();
        let other = list.report(0, Ok(("other".into(), device())), || unreachable!());
        assert!(other.available && !other.is_default);
        assert_eq!(other.free_bytes, None);
        assert_eq!(other.total_bytes, Some(8 << 30));
        assert_eq!(other.details["driver_supported_cuda_version"], "13.2");
        assert_eq!(other.details["runtime_version"], "12.8");
        assert_eq!(other.details["compute_capability"], "8.6");
        assert_eq!(other.details["dispatch"], "baseline");
        assert_eq!(other.details["sm_count"], 42);
        assert_eq!(other.details["l2_bytes"], 4 << 20);
        let current = list.report(1, Ok(("current".into(), device())), || {
            Ok(Memory {
                free: 3 << 30,
                total: 8 << 30,
            })
        });
        assert!(current.available && current.is_default);
        assert_eq!(current.free_bytes, Some(3 << 30));
        assert_eq!(current.recommended_bytes, Some(7 << 30));
    }

    #[test]
    fn rejection_preserves_visible_device_and_default() {
        let list = inventory();
        let old = ffi::DeviceProperties {
            major: 7,
            ..device()
        };
        let row = list.report(1, Ok(("old".into(), old)), || unreachable!());
        assert!(row.is_default && !row.available);
        assert_eq!(row.name, "old");
        assert_eq!(row.total_bytes, Some(8 << 30));
        assert!(row.reason.unwrap().contains("8.0"));
        let blocked = ffi::DeviceProperties {
            prohibited: 1,
            ..device()
        };
        assert!(capabilities(&blocked, list.dispatch).is_err());
        assert!(capabilities(&device(), dispatch(Some(OsStr::new("bad")))).is_err());
        assert_eq!(capabilities(&device(), dispatch(None)).unwrap().baseline, 0);
        assert_eq!(capabilities(&device(), list.dispatch).unwrap().baseline, 1);
    }

    #[test]
    fn failures_do_not_invent_device_zero_or_memory() {
        let failed = Inventory {
            current: Err(anyhow!("no current device")),
            ..inventory()
        };
        let row = failed.report(0, Err(anyhow!("properties failed")), || unreachable!());
        assert!(!row.available && !row.is_default);
        assert!(row.total_bytes.is_none());
        assert!(row.reason.unwrap().contains("properties failed"));
        assert_eq!(row.details["current_device_error"], "no current device");
        let row = inventory().report(1, Ok(("GPU".into(), device())), || {
            Err(anyhow!("memory failed"))
        });
        assert!(!row.available && row.is_default);
        assert!(row.free_bytes.is_none());
        assert!(row.reason.unwrap().contains("memory failed"));
    }
}
