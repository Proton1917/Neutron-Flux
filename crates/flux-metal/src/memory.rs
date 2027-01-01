use std::{ffi::CStr, io, mem::MaybeUninit, ptr, sync::OnceLock, time::Duration};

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

    pub(crate) fn mapped_headroom(&self, allocated: usize, wired_before: usize) -> usize {
        // Metal 在两次提交之间可以归还映射页。系统原有的固定页不属于本模型。
        let wired = self.wired.saturating_sub(wired_before);
        self.headroom()
            .saturating_sub(allocated.saturating_sub(wired))
    }

    pub(crate) fn weight_budget(minimum: usize, reserve: usize) -> Result<(usize, usize)> {
        Self::read()?.wait_for_weights(minimum, reserve, || {
            std::thread::sleep(Duration::from_millis(100));
            Self::read()
        })
    }

    fn wait_for_weights(
        mut self,
        minimum: usize,
        reserve: usize,
        mut poll: impl FnMut() -> Result<Self>,
    ) -> Result<(usize, usize)> {
        let budget = |memory: &Self| {
            (memory.available * 3 / 5).min(memory.headroom().saturating_sub(reserve))
        };
        let mut stable = 0;
        for _ in 0..20 {
            if self.pressure != 1 || budget(&self) >= minimum || stable == 6 {
                break;
            }
            let next = poll()?;
            // macOS 会缓存 host_statistics64 的读数。相同快照不能证明 Metal 已停止归还固定页。
            if self.wired.saturating_sub(next.wired) >= 32 << 20 {
                stable = 0;
            } else if (
                self.wired,
                self.available,
                self.compressed,
                self.file_backed,
            ) != (
                next.wired,
                next.available,
                next.compressed,
                next.file_backed,
            ) {
                stable += 1;
            }
            self = next;
        }
        ensure!(self.pressure == 1, "系统内存压力较高，已暂停加载模型");
        Ok((budget(&self), self.wired))
    }
}

#[test]
fn idle_mappings_do_not_inflate_the_next_batch_budget() {
    const GIB: usize = 1 << 30;
    let mut memory = Memory {
        pressure: 1,
        available: 10 * GIB,
        compressed: 4 * GIB,
        file_backed: 0,
        wired: 22 * GIB,
        swap: 0,
        footprint: 0,
        peak_footprint: 0,
    };
    let prior = 4 * GIB;
    let allocated = 18 * GIB;
    assert_eq!(memory.mapped_headroom(allocated, prior), 5 * GIB);
    // Metal 暂时归还 6 GiB，下一次提交仍需要全部模型页。
    memory.wired -= 6 * GIB;
    memory.available += 6 * GIB;
    assert_eq!(memory.mapped_headroom(allocated, prior), 5 * GIB);
    memory.compressed += 6 * GIB;
    assert_eq!(memory.mapped_headroom(allocated, prior), 0);
}

#[test]
fn cached_vm_samples_do_not_end_reload_early() -> Result<()> {
    const GIB: usize = 1 << 30;
    let busy = Memory {
        pressure: 1,
        available: 19 * GIB,
        compressed: 10 * GIB,
        file_backed: 12 * GIB,
        wired: 19 * GIB,
        swap: 0,
        footprint: 0,
        peak_footprint: 0,
    };
    let free = Memory {
        available: 32 * GIB,
        wired: 6 * GIB,
        ..busy
    };
    let mut polls = 0;
    let (budget, wired) = busy.wait_for_weights(2 * GIB, 8 * GIB, || {
        polls += 1;
        Ok(if polls <= 7 { busy } else { free })
    })?;
    assert_eq!(polls, 8);
    assert_eq!(wired, free.wired);
    assert!(budget >= 2 * GIB);

    let mut polls = 0;
    let (budget, _) = busy.wait_for_weights(2 * GIB, 8 * GIB, || {
        polls += 1;
        Ok(busy)
    })?;
    assert_eq!(polls, 20);
    assert_eq!(budget, 0);
    assert!(
        busy.wait_for_weights(2 * GIB, 8 * GIB, || Ok(Memory {
            pressure: 2,
            ..free
        }))
        .is_err()
    );
    Ok(())
}
