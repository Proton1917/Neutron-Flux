use std::ffi::{CString, c_char, c_int};
use std::io;
use std::net::{Ipv4Addr, SocketAddr, TcpListener};
use std::os::fd::{FromRawFd, OwnedFd};
use std::ptr;

use anyhow::{Context, Result, ensure};

unsafe extern "C" {
    fn launch_activate_socket(
        name: *const c_char,
        fds: *mut *mut c_int,
        count: *mut usize,
    ) -> c_int;
}

pub fn listener(name: &str, port: u16) -> Result<tokio::net::TcpListener> {
    let name = CString::new(name)?;
    let mut fds = ptr::null_mut();
    let mut count = 0;
    // launchd 返回由调用方接管的描述符，数组本身须单独 free。
    let error = unsafe { launch_activate_socket(name.as_ptr(), &mut fds, &mut count) };
    if error != 0 {
        return Err(io::Error::from_raw_os_error(error)).context("未能接管 launchd 监听端口");
    }
    let mut sockets = Vec::with_capacity(count);
    for index in 0..count {
        sockets.push(unsafe { OwnedFd::from_raw_fd(*fds.add(index)) });
    }
    unsafe { libc::free(fds.cast()) };
    ensure!(count == 1, "launchd 需要提供一个 TCP 监听端口");
    let socket = TcpListener::from(sockets.pop().unwrap());
    let expected = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    ensure!(
        socket.local_addr()? == expected,
        "launchd 监听地址必须是 {expected}"
    );
    socket.set_nonblocking(true)?;
    Ok(tokio::net::TcpListener::from_std(socket)?)
}
