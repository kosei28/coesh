//! Pure-Rust Apple Metal 4.0 runtime for Gemma 4 E4B (GGUF Q4_0 / Q6_K / F16).

mod engine;
mod prompt;
mod provider;
mod speculative;
mod thought_filter;

pub use provider::Gemma4MetalLlmProvider;
