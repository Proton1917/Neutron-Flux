use std::{
    cell::RefCell, collections::BTreeMap, ffi::c_void, mem::size_of_val, ptr::NonNull, sync::Arc,
};

use anyhow::{Context, Result, anyhow, ensure};
use block2::RcBlock;
use bytemuck::Pod;
use dispatch2::DispatchData;
use flux_models::backend::DeviceReport;
use memmap2::Mmap;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::*;
use rustc_hash::FxHashMap;

type Handle<T> = Retained<ProtocolObject<T>>;

#[derive(Debug)]
pub struct DeviceInfo {
    pub name: String,
    pub recommended_bytes: u64,
    pub max_buffer_bytes: usize,
    pub allocated_bytes: usize,
}

fn device_info(device: &ProtocolObject<dyn MTLDevice>) -> DeviceInfo {
    DeviceInfo {
        name: device.name().to_string(),
        recommended_bytes: device.recommendedMaxWorkingSetSize(),
        max_buffer_bytes: device.maxBufferLength(),
        allocated_bytes: device.currentAllocatedSize(),
    }
}

fn check_device(unified_memory: bool) -> Result<()> {
    ensure!(unified_memory, "当前后端需要统一内存");
    Ok(())
}

/// Report hardware eligibility without creating a queue or specializing pipelines.
pub fn devices() -> Result<Vec<DeviceReport>> {
    let default_id = MTLCreateSystemDefaultDevice().map(|d| d.registryID());
    let visible = MTLCopyAllDevices();
    ensure!(!visible.is_empty(), "系统找不到 Metal 设备");
    let mut reports = Vec::with_capacity(visible.len());
    for (index, device) in visible.iter().enumerate() {
        let registry_id = device.registryID();
        let unified = device.hasUnifiedMemory();
        let info = device_info(&device);
        let reason = check_device(unified).err().map(|error| error.to_string());
        reports.push(DeviceReport {
            index,
            name: info.name,
            is_default: Some(registry_id) == default_id,
            available: reason.is_none(),
            reason,
            // Metal reports a working-set recommendation for shared system memory.
            total_bytes: None,
            free_bytes: None,
            recommended_bytes: Some(info.recommended_bytes),
            max_buffer_bytes: Some(info.max_buffer_bytes as u64),
            details: serde_json::json!({
                "registry_id": registry_id,
                "unified_memory": unified,
                "supports_metal3": device.supportsFamily(MTLGPUFamily::Metal3),
                "supports_metal4": device.supportsFamily(MTLGPUFamily::Metal4),
            }),
        });
    }
    Ok(reports)
}

pub struct Gpu {
    device: Handle<dyn MTLDevice>,
    queue: Handle<dyn MTLCommandQueue>,
    pipelines: FxHashMap<String, Handle<dyn MTLComputePipelineState>>,
    pub(crate) fused_prefill: bool,
    pub(crate) timings: Option<RefCell<BTreeMap<&'static str, f64>>>,
}

impl Gpu {
    pub fn new() -> Result<Self> {
        let fused = match std::env::var_os("NFLUX_METAL_PREFILL").as_deref() {
            None => false,
            Some(mode) if mode == "baseline" => false,
            Some(mode) if mode == "fused" => true,
            _ => anyhow::bail!("NFLUX_METAL_PREFILL 仅支持 baseline 或 fused"),
        };
        Self::with_fused_prefill(fused)
    }

    pub(crate) fn with_fused_prefill(fused_prefill: bool) -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().context("系统找不到 Metal 设备")?;
        check_device(device.hasUnifiedMemory())?;
        let queue = device
            .newCommandQueue()
            .context("创建 Metal 命令队列失败")?;
        let data = DispatchData::from_static_bytes(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/flux.metallib"
        )));
        let library = device
            .newLibraryWithData_error(&data)
            .map_err(|e| anyhow!("{e}"))?;
        let mut pipelines = FxHashMap::default();
        for name in library.functionNames().iter() {
            let key = name.to_string();
            let prefill = key.starts_with("sparse_prefill_");
            if prefill && !fused_prefill {
                continue;
            }
            let function = library
                .newFunctionWithName(&name)
                .with_context(|| format!("缺少 Metal 函数 {name}"))?;
            // Some drivers can load Metal 4 libraries but cannot specialize
            // cooperative tensors. Only skip kernels with a Metal 3.2 fallback.
            let optional = matches!(
                key.as_str(),
                "vision_linear_mpp"
                    | "affine4_mpp32"
                    | "affine4_mpp64"
                    | "hc_expand"
                    | "hc_down"
                    | "hc_affine_mix"
            );
            let state = match device.newComputePipelineStateWithFunction_error(&function) {
                Ok(state) => state,
                Err(_) if optional => continue,
                Err(e) => return Err(anyhow!("{name}: {e}")),
            };
            ensure!(
                state.threadExecutionWidth() == 32,
                "{name} 需要宽度为 32 的 SIMD 组"
            );
            if prefill {
                ensure!(
                    state.maxTotalThreadsPerThreadgroup() >= 256,
                    "{name} 需要至少 256 个线程"
                );
            }
            pipelines.insert(key, state);
        }
        if fused_prefill {
            for name in ["sparse_prefill_bf16", "sparse_prefill_int8"] {
                ensure!(pipelines.contains_key(name), "缺少 Metal 函数 {name}");
            }
        }
        Ok(Self {
            device,
            queue,
            pipelines,
            fused_prefill,
            timings: None,
        })
    }

    pub fn info(&self) -> DeviceInfo {
        device_info(&self.device)
    }

    pub(crate) fn alloc(&self, bytes: usize) -> Result<Buffer> {
        let raw = self
            .device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
            .with_context(|| format!("分配 {bytes} 字节 Metal 缓冲区失败"))?;
        Ok(Buffer {
            raw,
            offset: 0,
            bytes,
            mapped: false,
        })
    }

    pub(crate) fn map(&self, mmap: Arc<Mmap>) -> Result<Buffer> {
        let bytes = mmap.len();
        self.map_range(mmap, 0, bytes)
    }

    pub(crate) fn map_range(&self, mmap: Arc<Mmap>, offset: usize, bytes: usize) -> Result<Buffer> {
        ensure!(
            bytes > 0 && offset <= mmap.len() && bytes <= mmap.len() - offset,
            "映射范围超出文件长度"
        );
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let padding = offset % page;
        let ptr = NonNull::from(&mmap[offset - padding]).cast();
        let allocation = (padding + bytes).next_multiple_of(page);
        ensure!(
            allocation <= self.device.maxBufferLength(),
            "映射范围超出 Metal 单缓冲区上限"
        );
        // Metal 按页登记映射，最后一个逻辑张量止于文件末尾。回调随最后一个设备引用释放映射。
        let release = RcBlock::new(move |_: NonNull<c_void>, _: usize| {
            let _keep_alive = &mmap;
        });
        let raw = unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    ptr,
                    allocation,
                    MTLResourceOptions::StorageModeShared,
                    Some(&release),
                )
        }
        .with_context(|| format!("Metal 映射 {bytes} 字节的只读分片失败"))?;
        Ok(Buffer {
            raw,
            offset: padding,
            bytes,
            mapped: true,
        })
    }

    pub(crate) fn encoder(&self) -> Result<Encoder<'_>> {
        let command = self
            .queue
            .commandBuffer()
            .context("创建 Metal 命令缓冲区失败")?;
        let raw = command
            .computeCommandEncoder()
            .context("创建 Metal 计算编码器失败")?;
        Ok(Encoder {
            command,
            raw,
            gpu: self,
        })
    }
}

#[derive(Clone)]
pub(crate) struct Buffer {
    raw: Handle<dyn MTLBuffer>,
    offset: usize,
    bytes: usize,
    mapped: bool,
}

impl Buffer {
    pub(crate) fn len(&self) -> usize {
        self.bytes
    }

    pub(crate) fn slice(&self, offset: usize) -> Self {
        self.range(offset, self.bytes - offset)
    }

    pub(crate) fn range(&self, offset: usize, bytes: usize) -> Self {
        assert!(offset <= self.bytes && bytes <= self.bytes - offset);
        Self {
            raw: self.raw.clone(),
            offset: self.offset + offset,
            bytes,
            mapped: self.mapped,
        }
    }

    pub(crate) fn gpu_address(&self) -> u64 {
        self.resource_id() + self.offset as u64
    }

    pub(crate) fn resource_id(&self) -> u64 {
        self.raw.gpuAddress()
    }

    fn ptr(&self) -> *mut u8 {
        unsafe { self.raw.contents().cast::<u8>().as_ptr().add(self.offset) }
    }

    // 共享内存由单个调度线程持有。CPU 读写限定在前一命令完成与下一命令提交之间。
    pub(crate) fn read<T: Pod>(&self, len: usize) -> Vec<T> {
        assert!(len <= self.bytes / size_of::<T>());
        let mut values = vec![T::zeroed(); len];
        unsafe {
            self.ptr()
                .copy_to_nonoverlapping(values.as_mut_ptr().cast(), len * size_of::<T>())
        };
        values
    }

    pub(crate) fn write<T: Pod>(&self, values: &[T]) {
        self.write_at(0, values);
    }

    pub(crate) fn write_at<T: Pod>(&self, offset: usize, values: &[T]) {
        assert!(!self.mapped && offset <= self.bytes && size_of_val(values) <= self.bytes - offset);
        unsafe {
            self.ptr()
                .add(offset)
                .copy_from_nonoverlapping(values.as_ptr().cast(), size_of_val(values))
        };
    }

    pub(crate) fn copy_from(&self, src: &Buffer, bytes: usize) {
        assert!(!self.mapped && bytes <= self.bytes && bytes <= src.bytes);
        unsafe { self.ptr().copy_from(src.ptr(), bytes) };
    }

    /// 调用方须等待设备结束上次访问，并在回调期间独占整段缓冲区。
    pub(crate) unsafe fn fill(&self, op: impl FnOnce(&mut [u8])) {
        assert!(!self.mapped);
        op(unsafe { std::slice::from_raw_parts_mut(self.ptr(), self.len()) });
    }
}

pub(crate) struct Encoder<'a> {
    command: Handle<dyn MTLCommandBuffer>,
    raw: Handle<dyn MTLComputeCommandEncoder>,
    gpu: &'a Gpu,
}

impl Encoder<'_> {
    pub(crate) fn has_pipeline(&self, name: &str) -> bool {
        self.gpu.pipelines.contains_key(name)
    }

    pub(crate) fn mark(&mut self, name: &'static str, prior: f64) -> Result<f64> {
        let Some(times) = &self.gpu.timings else {
            return Ok(prior);
        };
        let elapsed = self.synchronize()? + prior;
        *times.borrow_mut().entry(name).or_default() += elapsed * 1e3;
        Ok(elapsed)
    }

    pub(crate) fn synchronize(&mut self) -> Result<f64> {
        let next = self.gpu.encoder()?;
        std::mem::replace(self, next).finish()
    }

    pub(crate) fn use_resource(&self, buffer: &Buffer, write: bool) {
        let usage = if write {
            MTLResourceUsage::Read | MTLResourceUsage::Write
        } else {
            MTLResourceUsage::Read
        };
        self.raw
            .useResource_usage(ProtocolObject::from_ref(&*buffer.raw), usage);
    }

    pub(crate) fn dispatch(
        &self,
        name: &'static str,
        buffers: &[&Buffer],
        params: &[u32],
        groups: [usize; 3],
        threads: usize,
    ) {
        let state = &self.gpu.pipelines[name];
        debug_assert!(threads <= state.maxTotalThreadsPerThreadgroup());
        self.raw.setComputePipelineState(state);
        for (index, buffer) in buffers.iter().enumerate() {
            unsafe {
                self.raw
                    .setBuffer_offset_atIndex(Some(&buffer.raw), buffer.offset, index)
            };
        }
        if !params.is_empty() {
            unsafe {
                self.raw.setBytes_length_atIndex(
                    NonNull::from(&params[0]).cast(),
                    size_of_val(params),
                    buffers.len(),
                );
            }
        }
        self.raw.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: groups[0],
                height: groups[1],
                depth: groups[2],
            },
            MTLSize {
                width: threads,
                height: 1,
                depth: 1,
            },
        );
    }

    pub(crate) fn dispatch_indirect(
        &self,
        name: &'static str,
        buffers: &[&Buffer],
        params: &[u32],
        indirect: &Buffer,
        threads: usize,
    ) {
        let state = &self.gpu.pipelines[name];
        debug_assert!(threads <= state.maxTotalThreadsPerThreadgroup());
        self.raw.setComputePipelineState(state);
        for (index, buffer) in buffers.iter().enumerate() {
            unsafe {
                self.raw
                    .setBuffer_offset_atIndex(Some(&buffer.raw), buffer.offset, index)
            };
        }
        if !params.is_empty() {
            unsafe {
                self.raw.setBytes_length_atIndex(
                    NonNull::from(&params[0]).cast(),
                    size_of_val(params),
                    buffers.len(),
                );
            }
        }
        unsafe {
            self.raw
                .dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                    &indirect.raw,
                    indirect.offset,
                    MTLSize {
                        width: threads,
                        height: 1,
                        depth: 1,
                    },
                );
        }
    }

    pub(crate) fn submit(self) -> Submission {
        self.raw.endEncoding();
        self.command.commit();
        Submission(self.command)
    }

    pub(crate) fn finish(self) -> Result<f64> {
        self.submit().wait()
    }
}

pub(crate) struct Submission(Handle<dyn MTLCommandBuffer>);

impl Drop for Submission {
    fn drop(&mut self) {
        // 若后续编码或 I/O 提前失败，下一次请求复用共享缓冲区之前仍需等待已提交的命令。
        if !matches!(
            self.0.status(),
            MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
        ) {
            self.0.waitUntilCompleted();
        }
    }
}

impl Submission {
    pub(crate) fn wait(self) -> Result<f64> {
        self.0.waitUntilCompleted();
        ensure!(
            self.0.status() == MTLCommandBufferStatus::Completed,
            "Metal 命令执行失败 {:?}",
            self.0.error()
        );
        Ok(self.0.GPUEndTime() - self.0.GPUStartTime())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_reports_use_registry_identity_and_shared_memory_limits() -> Result<()> {
        let Some(default) = MTLCreateSystemDefaultDevice() else {
            return Ok(());
        };
        let reports = devices()?;
        let report = reports
            .iter()
            .find(|r| r.is_default)
            .context("缺少默认 Metal 设备")?;
        assert_eq!(report.details["registry_id"], default.registryID());
        assert_eq!(report.name, default.name().to_string());
        assert_eq!(report.available, default.hasUnifiedMemory());
        assert_eq!(report.reason.is_none(), report.available);
        assert_eq!(
            report.recommended_bytes,
            Some(default.recommendedMaxWorkingSetSize())
        );
        assert_eq!(
            report.max_buffer_bytes,
            Some(default.maxBufferLength() as u64)
        );
        assert_eq!((report.total_bytes, report.free_bytes), (None, None));
        Ok(())
    }
}
