pub mod backend;
mod compatibility;
mod config;
pub mod execution;
pub mod gguf;
pub mod llama;
pub mod ple;
pub mod qwen4;
pub mod standard;
pub mod text;
pub mod tokenizer;
pub mod vision;

pub use compatibility::Inventory;
pub use config::{Architecture, ModelInfo};

#[derive(Clone, Debug, Default)]
pub struct WeightStats {
    pub text: usize,
    pub ple: usize,
    pub mtp: usize,
    pub visual: usize,
    pub files: usize,
    pub tensors: usize,
    pub embedding: usize,
}
