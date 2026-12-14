mod config;
pub mod ple;
pub mod qwen4;
pub mod tokenizer;

pub use config::{Architecture, ModelInfo};

#[derive(Debug, Default)]
pub struct WeightStats {
    pub text: usize,
    pub ple: usize,
    pub mtp: usize,
    pub visual: usize,
    pub files: usize,
    pub tensors: usize,
    pub embedding: usize,
}
