//! A tiny CPU inference engine for GGUF language models.
//!
//! - [`model`]: a GGUF model's shape and weights, read in place from the file.
//! - [`blocks`]: the weight formats (F32, F16, Q4_0 ... Q8_0, Q4_K, Q5_K, Q6_K).
//! - [`quant`]: the integer matrix kernels, chosen from the CPU at start-up.
//! - [`i8mm`]: the SMMLA kernel for Q8_0, and the startup probe that finds it
//!   where the OS hides it ([`probe_main_hook`]).
//! - [`infer`]: the forward pass, the key/value cache interface and sampling.
//! - [`kvcache`]: how the attention cache stores keys and values (f32, int8, rotated int8).
//! - [`pool`]: the threads the matrix-vector products are shared out between.
//! - [`draft`]: drafting the next tokens from the context (prompt lookup).
//! - [`expf`]: e^x for f32, correctly rounded, the same on every target, four
//!   lanes at a time (softmaxes, SiLU, sampling).
//! - [`sample`]: choosing tokens (penalties, top-k/p, min-p, temperature, seeds, stop strings).
//! - [`tokenizer`]: byte-level BPE as llama.cpp does it.
//! - [`grammar`]: structured output: a JSON Schema compiled to a byte grammar,
//!   and for each step the mask of tokens that keep the output inside it.
//! - [`json`]: a small JSON parser and writer, for those schemas.
//! - [`work`]: what a pass asks of the machine (multiply-adds, bytes), for device models.
//! - [`device`]: a device described by a few numbers, and its predicted speed.
//! - [`quality`]: the quality gate, comparing two runs' next-token distributions
//!   (KL divergence, top-1 agreement, perplexity), against each other or
//!   against a llama.cpp reference.
//!
//! One optional dependency (`memmap2`, the `mmap` feature, on by default).

mod attention;
pub mod blocks;
pub mod device;
pub mod draft;
pub mod expf;
pub mod gguf;
pub mod i8mm;
pub mod grammar;
pub mod infer;
pub mod kvcache;
pub mod json;
pub mod model;
pub mod pool;
pub mod quality;
pub mod quant;
pub mod sample;
mod simd;
pub mod tokenizer;
pub mod weights;
pub mod work;

pub use infer::{Engine, ForwardError, KvStore, Slots, VecKv};
pub use sample::{Sampler, Sampling};
pub use model::{Model, ModelError};
pub use quant::Kernel;
pub use i8mm::probe_main_hook;
pub use tokenizer::Tokenizer;
