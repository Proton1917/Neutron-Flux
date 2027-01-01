use anyhow::{Result, bail};
use flux_models::execution::RankedToken;
use std::ffi::{CStr, c_char, c_void};

type Error = *const c_char;
type Handle = *mut c_void;

// Shared with kernels/dispatch.h. Computed once on the inference thread.
#[repr(C)]
#[derive(Default)]
pub(super) struct DeviceCaps {
    pub major: i32,
    pub sm_count: i32,
    pub l2_bytes: i32,
    pub baseline: i32,
}

// Shared with kernels/model.cu. cudaDeviceProp itself varies by toolkit.
#[repr(C)]
#[derive(Default)]
pub(super) struct DeviceProperties {
    pub total_bytes: usize,
    pub shared_per_block: usize,
    pub shared_per_block_optin: usize,
    pub shared_per_sm: usize,
    pub major: i32,
    pub minor: i32,
    pub sm_count: i32,
    pub l2_bytes: i32,
    pub threads_per_block: i32,
    pub threads_per_sm: i32,
    pub warp_size: i32,
    pub prohibited: i32,
}

#[repr(C)]
pub(super) struct StdConfigFfi {
    pub hidden: i32,
    pub intermediate: i32,
    pub layers: i32,
    pub vocab: i32,
    pub q_heads: i32,
    pub kv_heads: i32,
    pub head_dim: i32,
    pub rotary_dim: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub moe_intermediate: i32,
    pub norm_topk_prob: i32,
    pub has_qk_norm: i32,
    pub has_qkv_bias: i32,
    pub tie_embeddings: i32,
    pub zero_centered_rms: i32,
    pub attn_output_gate: i32,
    pub num_full_layers: i32,
    pub num_linear_layers: i32,
    pub lin_k_heads: i32,
    pub lin_v_heads: i32,
    pub lin_head_dim: i32,
    pub lin_conv_kernel: i32,
    pub has_mtp: i32,
    pub nvfp4_lt_tune: i32,
    pub fixed_greedy_mtp: i32,
    pub quant_kind: i32,
    pub quant_group: i32,
    pub quant_sym: i32,
    pub quant_auto_round: i32,
    pub fp8_block_n: i32,
    pub fp8_block_k: i32,
    pub fp8_kv: i32,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub rope_factor: f32,
    pub rope_low_freq: f32,
    pub rope_high_freq: f32,
    pub rope_orig_max: i32,
    pub layer_is_moe: [u8; 128],
    pub layer_is_linear: [u8; 128],
}

pub(super) fn check(error: Error) -> Result<()> {
    if !error.is_null() {
        // 错误字符串保存在调用线程上，下一次 CUDA 调用前复制到 Rust。
        bail!("{}", unsafe { CStr::from_ptr(error) }.to_string_lossy());
    }
    Ok(())
}

unsafe extern "C" {
    pub(super) fn nf_memory(free: *mut usize, total: *mut usize) -> Error;
    pub(super) fn nf_device_count(
        count: *mut i32,
        driver_cuda: *mut i32,
        runtime: *mut i32,
    ) -> Error;
    pub(super) fn nf_current_device(index: *mut i32) -> Error;
    pub(super) fn nf_device_properties(
        index: i32,
        name: *mut c_char,
        len: usize,
        properties: *mut DeviceProperties,
    ) -> Error;
    pub(super) fn nf_create(
        out: *mut Handle,
        context: usize,
        chunk: usize,
        mtp: bool,
        caps: *const DeviceCaps,
    ) -> Error;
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
    pub(super) fn nf_forward_batch(
        model: Handle,
        states: *const Handle,
        positions: *const usize,
        ids: *const u32,
        ple: *const u8,
        mask0: *const u32,
        mask1: *const u32,
        topk_k: *const i32,
        out_greedy: *mut u32,
        out_ranked: *mut RankedToken,
        out_dense_logits: *mut f32,
        dense_row_map: *const i32,
        b: usize,
        seconds: *mut f64,
    ) -> Error;
    pub(super) fn nf_propose_batch_one(
        model: Handle,
        states: *const Handle,
        positions: *const usize,
        anchors: *const u32,
        mask0: *const u32,
        mask1: *const u32,
        out_drafts: *mut u32,
        b: usize,
        seconds: *mut f64,
    ) -> Error;
    pub(super) fn nf_verify_batch_pair(
        model: Handle,
        states: *const Handle,
        positions: *const usize,
        pair_tokens: *const u32,
        ple: *const u8,
        mask0: *const u32,
        mask1: *const u32,
        out_greedy: *mut u32,
        b: usize,
        seconds: *mut f64,
    ) -> Error;
    pub(super) fn nf_commit_batch_pair(
        model: Handle,
        states: *const Handle,
        accepted: *const i32,
        b: usize,
        seconds: *mut f64,
    ) -> Error;
    pub(super) fn nf_free_model(model: Handle);
    pub(super) fn nf_free_session(state: Handle);
    pub(super) fn nf_allocated_bytes() -> usize;
    pub(super) fn nf_page_tokens() -> usize;
    pub(super) fn nf_page_bytes(model: Handle) -> usize;
    pub(super) fn nf_max_spec_batch(model: Handle) -> usize;
    pub(super) fn nf_session_base_bytes(model: Handle) -> usize;
    pub(super) fn nf_private_bytes(state: Handle) -> usize;

    pub(super) fn nf_std_create(
        out: *mut Handle,
        cfg: *const StdConfigFfi,
        context: usize,
        chunk: usize,
        caps: *const DeviceCaps,
    ) -> Error;
    pub(super) fn nf_std_weight(
        model: Handle,
        key: *const c_char,
        data: *const u8,
        bytes: usize,
        element: usize,
        shape: *const usize,
        rank: usize,
    ) -> Error;
    pub(super) fn nf_std_build(model: Handle) -> Error;
    pub(super) fn nf_std_session(model: Handle, source: *const c_void, out: *mut Handle) -> Error;
    pub(super) fn nf_std_forward(
        model: Handle,
        state: Handle,
        pos: usize,
        ids: *const u32,
        n: usize,
        rows: usize,
        logits: *mut f32,
        greedy: *mut u32,
        mask0: u32,
        mask1: u32,
        selected: *mut RankedToken,
        k: usize,
        verify: bool,
        seconds: *mut f64,
    ) -> Error;
    pub(super) fn nf_std_propose(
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
    pub(super) fn nf_std_commit(
        model: Handle,
        state: Handle,
        accepted: usize,
        seconds: *mut f64,
    ) -> Error;
    pub(super) fn nf_std_forward_batch(
        model: Handle,
        states: *const Handle,
        positions: *const usize,
        ids: *const u32,
        mask0: *const u32,
        mask1: *const u32,
        topk_k: *const i32,
        out_greedy: *mut u32,
        out_ranked: *mut RankedToken,
        out_dense_logits: *mut f32,
        dense_row_map: *const i32,
        b: usize,
        seconds: *mut f64,
    ) -> Error;
    pub(super) fn nf_std_free_model(model: Handle);
    pub(super) fn nf_std_free_session(state: Handle);
    pub(super) fn nf_std_page_tokens() -> usize;
    pub(super) fn nf_std_page_bytes(model: Handle) -> usize;
    pub(super) fn nf_std_session_base_bytes(model: Handle) -> usize;
    pub(super) fn nf_std_private_bytes(state: Handle) -> usize;
}
