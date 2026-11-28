//! A tiny CPU inference engine for GGUF language models.
//!
//! - [`model`]: a GGUF model's shape and weights, read in place from the file.
//! - [`quant`]: the integer matrix kernels, chosen from the CPU at start-up.
//! - [`infer`]: the forward pass, the key/value cache interface and sampling.
//! - [`tokenizer`]: byte-level BPE as llama.cpp does it.
//! - [`quality`]: the quality gate, comparing two runs' next-token distributions
//!   (KL divergence, top-1 agreement, perplexity), against each other or
//!   against a llama.cpp reference.
//!
//! One optional dependency (`memmap2`, the `mmap` feature, on by default).

pub mod gguf;
pub mod infer;
pub mod model;
pub mod quality;
pub mod quant;
pub mod tokenizer;
pub mod weights;

pub use infer::{Engine, KvStore, Sampler, VecKv};
pub use model::{Model, ModelError};
pub use quant::Kernel;
pub use tokenizer::Tokenizer;
