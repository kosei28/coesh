//! Pure-Rust Apple Metal 4.0 ASR runtime for official
//! `CohereLabs/cohere-transcribe-2.0-nano` (450M) and `CohereLabs/cohere-transcribe-2.0` (2B).

mod alignment;
mod decode;
mod encode;
mod engine;
mod provider;
mod weight_pack;

pub use provider::CohereMetalAsrProvider;
