#![cfg(target_os = "macos")]

mod dense;
mod device;
mod llama;
mod memory;
mod model;
mod qwen4;
mod standard;

pub use device::{DeviceInfo, Gpu};
pub use flux_models::backend::METAL as BACKEND;
pub use flux_models::execution::{
    DecodeMode, DraftPlan, Forward, KvFormat, Options, Output, Proposal, RankedToken,
};
pub use memory::Memory;
pub use model::{Model, Session};
