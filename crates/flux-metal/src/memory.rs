use std::{ffi::CStr, io, mem::MaybeUninit, ptr, sync::OnceLock};

use anyhow::{Context, Result, ensure};

#[derive(Debug, Clone, Copy)]
pub struct Memory {
    pub pressure: u32,
    pub available: usize,
    pub compressed: usize,
    pub file_backed: usize,
    pub wired: usize,
    pub swap: u64,
    pub footprint: u64,
    pub peak_footprint: u64,
}

fn sysctl<T>(key: &CStr) -> io::Result<T> {
    let mut value = MaybeUninit::<T>::uninit();
    let mut size = size_of::<T>();
    // 键与返回类型采用 macOS 的 sysctl 定义。读取成功且长度相符时才解释返回值。
    let status = unsafe {
        libc::sysctlbyname(
            key.as_ptr(),
            value.as_mut_ptr().cast(),
            &mut size,
            ptr::null_mut(),
            0,
        )
    };
    if status != 0 {
        return Err(io::Error::last_os_error());
    }
    if size != size_of::<T>() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            key.to_string_lossy().into_owned(),
        ));
    }
    Ok(unsafe { value.assume_init() })
}

impl Memory {
    pub fn pressure_level() -> Result<u32> {
        sysctl(c"kern.memorystatus_vm_pressure_level").context("读取 macOS 内存压力")
    }

    pub fn read() -> Result<Self> {
        static HOST: OnceLock<libc::mach_port_t> = OnceLock::new();
        let host = *HOST.get_or_init(|| unsafe { mach2::mach_init::mach_host_self() });
        let mut vm = MaybeUninit::<libc::vm_statistics64>::zeroed();
        let mut count = libc::HOST_VM_INFO64_COUNT;
        let status = unsafe {
            libc::host_statistics64(
                host,
                libc::HOST_VM_INFO64,
                vm.as_mut_ptr().cast(),
                &mut count,
            )
        };
        ensure!(status == 0, "host_statistics64 返回 {status}");
        let vm = unsafe { vm.assume_init() };
        let mut usage = MaybeUninit::<libc::rusage_info_v4>::uninit();
        let result = unsafe {
            libc::proc_pid_rusage(
                libc::getpid(),
                libc::RUSAGE_INFO_V4,
                usage.as_mut_ptr().cast(),
            )
        };
        if result != 0 {
            return Err(io::Error::last_os_error()).context("读取进程物理内存");
        }
        let usage = unsafe { usage.assume_init() };
        let swap = sysctl::<libc::xsw_usage>(c"vm.swapusage")?;
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        Ok(Self {
            pressure: Self::pressure_level()?,
            available: (vm.active_count as usize
                + vm.inactive_count as usize
                + vm.free_count as usize)
                * page,
            compressed: vm.compressor_page_count as usize * page,
            file_backed: vm.external_page_count as usize * page,
            wired: vm.wire_count as usize * page,
            swap: swap.xsu_used,
            footprint: usage.ri_phys_footprint,
            peak_footprint: usage.ri_lifetime_max_phys_footprint,
        })
    }

    // XNU 在可回收页接近压缩器占用时开始发出警告。给操作系统和其他应用预留空间。
    pub fn headroom(&self) -> usize {
        self.available.saturating_sub(self.compressed + (1 << 30))
    }

    pub fn weight_budget(&self) -> usize {
        // 给文件回收、压缩增长、会话分叉和 GPU 临时缓冲区保留余量。
        (self.available / 2).min(self.headroom().saturating_sub(4 << 30))
    }
}
