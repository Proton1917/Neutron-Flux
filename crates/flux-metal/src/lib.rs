mod dense;
mod device;
mod memory;
mod model;
mod qwen4;

pub use device::{DeviceInfo, Gpu};
pub use memory::Memory;
pub use model::{DecodeMode, Forward, Model, Options, Output, Proposal, Session};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvFormat {
    Bf16,
    Int8,
}
