//! A tiny CPU inference engine for GGUF language models.
//!
//! - [`model`]: a GGUF model's shape and weights, read in place from the file.
//! - [`blocks`]: the weight formats (F32, F16, Q4_0 ... Q8_0, Q4_K, Q5_K, Q6_K).
//! - [`quant`]: the integer matrix kernels, chosen from the CPU at start-up.
//! - [`infer`]: the forward pass, the key/value cache interface and sampling.
//! - [`pool`]: the threads the matrix-vector products are shared out between.
//! - [`tokenizer`]: byte-level BPE as llama.cpp does it.
//! - [`quality`]: the quality gate, comparing two runs' next-token distributions
//!   (KL divergence, top-1 agreement, perplexity), against each other or
//!   against a llama.cpp reference.
//!
//! One optional dependency (`memmap2`, the `mmap` feature, on by default).

pub mod blocks;
pub mod gguf;
pub mod infer;
pub mod model;
pub mod pool;
pub mod quality;
pub mod quant;
mod simd;
pub mod tokenizer;
pub mod weights;

pub use infer::{Engine, KvStore, Sampler, VecKv};
pub use model::{Model, ModelError};
pub use quant::Kernel;
pub use tokenizer::Tokenizer;
