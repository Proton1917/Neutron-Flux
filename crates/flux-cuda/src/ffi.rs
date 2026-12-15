use anyhow::{Result, bail};
use flux_models::execution::RankedToken;
use std::ffi::{CStr, c_char, c_void};

type Error = *const c_char;
type Handle = *mut c_void;

pub(super) fn check(error: Error) -> Result<()> {
    if !error.is_null() {
        // 错误字符串保存在调用线程上，下一次 CUDA 调用前复制到 Rust。
        bail!("{}", unsafe { CStr::from_ptr(error) }.to_string_lossy());
    }
    Ok(())
}

unsafe extern "C" {
    pub(super) fn nf_memory(free: *mut usize, total: *mut usize) -> Error;
    pub(super) fn nf_device(name: *mut c_char, len: usize) -> Error;
    pub(super) fn nf_create(out: *mut Handle, context: usize, chunk: usize, mtp: bool) -> Error;
    pub(super) fn nf_weight(
        model: Handle,
        key: *const c_char,
        data: *const u8,
        bytes: usize,
        element: usize,
        shape: *const usize,
        rank: usize,
    ) -> Error;
    pub(super) fn nf_build(model: Handle) -> Error;
    pub(super) fn nf_vision_load(model: Handle) -> Error;
    pub(super) fn nf_vision_start(
        model: Handle,
        rgb: *const u8,
        width: i32,
        height: i32,
        mean: *const f32,
        stdev: *const f32,
        theta: f32,
        out: *mut Handle,
    ) -> Error;
    pub(super) fn nf_vision_step(model: Handle, task: Handle, layer: usize) -> Error;
    pub(super) fn nf_vision_finish(model: Handle, task: Handle, out: *mut Handle) -> Error;
    #[cfg(test)]
    pub(super) fn nf_vision_read(features: Handle, values: *mut u16, count: usize) -> Error;
    pub(super) fn nf_vision_free_task(task: Handle);
    pub(super) fn nf_vision_free_features(features: Handle);
    pub(super) fn nf_positions(
        state: Handle,
        triples: *const u32,
        end: usize,
        delta: usize,
    ) -> Error;
    pub(super) fn nf_attach(state: Handle, start: usize, features: Handle) -> Error;
    pub(super) fn nf_session(model: Handle, source: *const c_void, out: *mut Handle) -> Error;
    pub(super) fn nf_forward(
        model: Handle,
        state: Handle,
        pos: usize,
        ids: *const u32,
        ple: *const u8,
        n: usize,
        rows: usize,
        logits: *mut f32,
        greedy: *mut u32,
        mask0: u32,
        mask1: u32,
        selected: *mut RankedToken,
        k: usize,
        verify: bool,
        routes: *mut u32,
        seconds: *mut f64,
    ) -> Error;
    pub(super) fn nf_propose(
        model: Handle,
        state: Handle,
        pos: usize,
        history: *const u32,
        anchor: u32,
        depth: usize,
        high: bool,
        temperature: f32,
        top_p: f32,
        k: usize,
        uniforms: *const f32,
        candidates: *mut RankedToken,
        ids: *mut u32,
        parents: *mut u8,
        count: *mut usize,
        seconds: *mut f64,
    ) -> Error;
    pub(super) fn nf_forward_tree(
        model: Handle,
        state: Handle,
        pos: usize,
        ids: *const u32,
        parents: *const u8,
        ple: *const u8,
        n: usize,
        logits: *mut f32,
        greedy: *mut u32,
        mask0: u32,
        mask1: u32,
        selected: *mut RankedToken,
        k: usize,
        seconds: *mut f64,
    ) -> Error;
    pub(super) fn nf_commit_tree(
        model: Handle,
        state: Handle,
        pos: usize,
        accepted_nodes: *const u8,
        len: usize,
        seconds: *mut f64,
    ) -> Error;
    pub(super) fn nf_commit(
        model: Handle,
        state: Handle,
        accepted: usize,
        seconds: *mut f64,
    ) -> Error;
    pub(super) fn nf_free_model(model: Handle);
    pub(super) fn nf_free_session(state: Handle);
    pub(super) fn nf_allocated_bytes() -> usize;
    pub(super) fn nf_page_tokens() -> usize;
    pub(super) fn nf_page_bytes(model: Handle) -> usize;
    pub(super) fn nf_private_bytes(state: Handle) -> usize;
}
