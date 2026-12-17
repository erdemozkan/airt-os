//! A GGUF language model as the CPU engine sees it: its shape (from the file's
//! metadata) and its weight tensors, read in place from the mapped file.
//!
//! Supported: decoder-only "llama family" models (RMSNorm, rotary positions,
//! grouped-query attention, SwiGLU) as llama.cpp writes them, with weights
//! stored as F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K or Q6_K
//! (products of quantized weights run on the integer kernels in `quant` and
//! `simd`). Qwen3's per-head query/key norms are applied
//! when the file has them.

use crate::gguf::{GgufError, GgufHeader, GgufValue};
pub use crate::blocks::DType;
use crate::blocks::dequant_block;
use crate::i8mm::{self, Q8Pairs};
use crate::quant::{self, f16_scale, Kernel, Q8Batch, Q8Vec, Q8_BLOCK_BYTES, QK as Q8_BLOCK};
use crate::kvcache::{KvFormat, KvLayout};
use crate::pool::{Padded, Pool, SyncPtr};
use crate::weights::Weights;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::path::Path;

thread_local! {
    /// The calling thread's paired inputs for the i8mm kernel (see `matmuls`).
    static PAIRS: std::cell::RefCell<Q8Pairs> = std::cell::RefCell::new(Q8Pairs::default());
}

#[derive(Debug)]
pub enum ModelError {
    Io(std::io::Error),
    Gguf(GgufError),
    Missing(String),
    Unsupported(String),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelError::Io(e) => write!(f, "I/O error: {e}"),
            ModelError::Gguf(e) => write!(f, "not a usable GGUF file: {e}"),
            ModelError::Missing(name) => write!(f, "the model file has no `{name}`"),
            ModelError::Unsupported(what) => write!(f, "unsupported model: {what}"),
        }
    }
}

impl std::error::Error for ModelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ModelError::Io(e) => Some(e),
            ModelError::Gguf(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for ModelError {
    fn from(e: std::io::Error) -> Self {
        ModelError::Io(e)
    }
}

impl From<GgufError> for ModelError {
    fn from(e: GgufError) -> Self {
        ModelError::Gguf(e)
    }
}

/// A matrix of `rows` x `cols` inside the mapped file (row-major).
#[derive(Debug, Clone, Copy)]
pub struct Mat {
    off: usize,
    pub rows: usize,
    pub cols: usize,
    pub dtype: DType,
    row_bytes: usize,
}

impl Mat {
    /// Bytes of the matrix in the file (what one matvec reads).
    pub fn bytes(&self) -> usize {
        self.rows * self.row_bytes
    }
}

impl Model {
    /// Weight bytes one forward pass reads, with and without the output projection.
    pub fn weight_bytes_per_token(&self, with_logits: bool) -> usize {
        let layers: usize = self.layers.iter().map(|l| [l.wq, l.wk, l.wv, l.wo, l.w_gate, l.w_up, l.w_down].iter().map(Mat::bytes).sum::<usize>()).sum();
        layers + if with_logits { self.out.bytes() } else { 0 }
    }
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub arch: String,
    pub name: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub n_ctx: usize,
    pub n_vocab: usize,
    pub rms_eps: f32,
    pub rope_base: f32,
    /// Rotary pairs are (i, i + head_dim/2) instead of (2i, 2i+1), as llama.cpp does for Qwen.
    pub rope_neox: bool,
    /// Per-pair divisors of the rotary frequencies (`rope_freqs.weight`, Llama 3's
    /// long-context scaling); empty when the file has none.
    pub rope_factors: Vec<f32>,
}

impl ModelConfig {
    /// Floats of keys (or of values) one token adds to the cache in one layer.
    pub fn kv_dim(&self) -> usize {
        self.n_kv_head * self.head_dim
    }

}

pub struct Layer {
    pub attn_norm: Vec<f32>,
    pub wq: Mat,
    pub wk: Mat,
    pub wv: Mat,
    pub wo: Mat,
    /// Qwen3: RMSNorm weights applied to each head's query and key (length head_dim).
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub w_gate: Mat,
    pub w_up: Mat,
    pub w_down: Mat,
}

pub struct Model {
    weights: Weights,
    pub header: GgufHeader,
    pub cfg: ModelConfig,
    pub tok_embd: Mat,
    pub layers: Vec<Layer>,
    pub out_norm: Vec<f32>,
    /// The output projection; the token embedding again when the model ties them.
    pub out: Mat,
    /// How Q8_0 matrix-vector products are computed (see `quant`); from
    /// `AIRT_KERNEL` or the CPU when the model is opened. Always one this CPU
    /// can run: it is set only through `set_kernel`, which checks.
    kernel: Kernel,
    /// How the attention cache stores keys and values (see `kvcache`); from
    /// `AIRT_KV` when the model is opened.
    pub kv: KvLayout,
}

#[inline]
pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal: shift the fraction up until its top bit is the implicit one.
            let shift = frac.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | ((frac << shift) & 0x3ff) << 13
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Sum of `q[i] * x[i]` over one 32-value block, in 8 independent lanes so the
/// compiler can use SIMD without reordering any single lane's additions.
#[inline]
fn dot_q8_block(q: &[u8], x: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    for (qc, xc) in q.chunks_exact(8).zip(x.chunks_exact(8)) {
        for j in 0..8 {
            acc[j] += (qc[j] as i8) as f32 * xc[j];
        }
    }
    (acc[0] + acc[4]) + (acc[1] + acc[5]) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
}

#[inline]
fn dot_f32_bytes(w: &[u8], x: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let mut wc = w.chunks_exact(32);
    let mut xc = x.chunks_exact(8);
    for (wb, xb) in (&mut wc).zip(&mut xc) {
        for j in 0..8 {
            acc[j] += f32::from_le_bytes([wb[4 * j], wb[4 * j + 1], wb[4 * j + 2], wb[4 * j + 3]]) * xb[j];
        }
    }
    let mut s = (acc[0] + acc[4]) + (acc[1] + acc[5]) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (wb, xv) in wc.remainder().chunks_exact(4).zip(xc.remainder()) {
        s += f32::from_le_bytes([wb[0], wb[1], wb[2], wb[3]]) * xv;
    }
    s
}

impl Model {
    /// Open a GGUF file (memory-mapped where the platform allows).
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, ModelError> {
        Self::from_weights(Weights::open(path)?)
    }

    /// A model from a GGUF file already in memory (for targets without files,
    /// such as WebAssembly in a browser).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, ModelError> {
        Self::from_weights(Weights::Owned(bytes))
    }

    fn from_weights(weights: Weights) -> Result<Self, ModelError> {
        let header = GgufHeader::parse(weights.as_bytes())?;
        let arch = header.architecture().ok_or_else(|| ModelError::Missing("general.architecture".into()))?.to_string();

        let meta = |key: &str| -> Result<&GgufValue, ModelError> {
            let full = format!("{arch}.{key}");
            header.metadata.get(&full).ok_or(ModelError::Missing(full))
        };
        let int = |key: &str| -> Result<usize, ModelError> {
            meta(key)?.as_usize().ok_or_else(|| ModelError::Unsupported(format!("{arch}.{key} is not an integer")))
        };

        let n_layer = int("block_count")?;
        let n_embd = int("embedding_length")?;
        let n_ff = int("feed_forward_length")?;
        let n_head = int("attention.head_count")?;
        let n_kv_head = int("attention.head_count_kv").unwrap_or(n_head);
        let head_dim = int("attention.key_length").unwrap_or(n_embd / n_head.max(1));
        let n_ctx = int("context_length").unwrap_or(2048);
        let rms_eps = meta("attention.layer_norm_rms_epsilon").ok().and_then(GgufValue::as_f32).unwrap_or(1e-5);
        let rope_base = meta("rope.freq_base").ok().and_then(GgufValue::as_f32).unwrap_or(10000.0);
        // Every layer has at least nine tensors, so the file bounds the layer count.
        if n_layer == 0 || n_layer > header.tensors.len() / 9 {
            return Err(ModelError::Unsupported(format!("{n_layer} layers in a file of {} tensors", header.tensors.len())));
        }
        if n_embd == 0 || n_ff == 0 || n_ctx == 0 {
            return Err(ModelError::Unsupported(format!("width {n_embd}, feed-forward width {n_ff}, context {n_ctx}")));
        }
        // The f32 cache reads keys eight values at a time (`KvLayout::key_dot`).
        if n_head == 0 || n_kv_head == 0 || n_head % n_kv_head != 0 || head_dim == 0 || head_dim % 8 != 0 {
            return Err(ModelError::Unsupported(format!("attention shape {n_head} heads, {n_kv_head} key/value heads, head size {head_dim}")));
        }
        let (Some(kv), Some(qd)) = (n_kv_head.checked_mul(head_dim), n_head.checked_mul(head_dim)) else {
            return Err(ModelError::Unsupported(format!("attention shape {n_head} heads of {head_dim}")));
        };
        let name = header.metadata.get("general.name").and_then(GgufValue::as_str).unwrap_or(&arch).to_string();

        let bytes = weights.as_bytes();
        let mat = |name: &str, rows: usize, cols: usize| -> Result<Mat, ModelError> {
            let info = header.tensors.get(name).ok_or_else(|| ModelError::Missing(name.to_string()))?;
            // GGUF lists the innermost dimension first: a [rows, cols] matrix is stored as dims [cols, rows].
            if info.dims.len() != 2 || info.dims[0] != cols as u64 || info.dims[1] != rows as u64 {
                return Err(ModelError::Unsupported(format!("{name} has shape {:?}, expected [{cols}, {rows}]", info.dims)));
            }
            let dtype = DType::from_ggml(info.ggml_type).ok_or_else(|| {
                let names: Vec<&str> = DType::ALL.iter().map(|d| d.name()).collect();
                ModelError::Unsupported(format!("{name} uses GGML weight format {}; supported: {}", info.ggml_type, names.join(", ")))
            })?;
            let row_bytes = dtype
                .row_bytes(cols)
                .ok_or_else(|| ModelError::Unsupported(format!("{name}: {cols} columns are not whole {dtype} blocks")))?;
            let off = usize::try_from(info.offset)
                .ok()
                .and_then(|o| header.data_offset.checked_add(o))
                .ok_or_else(|| ModelError::Unsupported(format!("{name} offset")))?;
            let end = rows.checked_mul(row_bytes).and_then(|n| off.checked_add(n));
            if end.is_none_or(|e| e > bytes.len()) {
                return Err(ModelError::Unsupported(format!("{name} runs past the end of the file")));
            }
            Ok(Mat { off, rows, cols, dtype, row_bytes })
        };
        let vec = |name: &str, len: usize| -> Result<Vec<f32>, ModelError> {
            let info = header.tensors.get(name).ok_or_else(|| ModelError::Missing(name.to_string()))?;
            let byte_len = len.checked_mul(4);
            if info.dims.len() != 1 || info.dims[0] != len as u64 || info.ggml_type != 0 || byte_len.is_none() {
                return Err(ModelError::Unsupported(format!("{name}: expected {len} f32 values")));
            }
            let raw = header.tensor_slice(bytes, name, byte_len.unwrap_or(0)).ok_or_else(|| ModelError::Unsupported(format!("{name} runs past the end of the file")))?;
            Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let opt_vec = |name: &str, len: usize| -> Result<Option<Vec<f32>>, ModelError> {
            if header.tensors.contains_key(name) { vec(name, len).map(Some) } else { Ok(None) }
        };

        let n_vocab = header.tensors.get("token_embd.weight").map(|t| t.dims.get(1).copied().unwrap_or(0))
            .ok_or_else(|| ModelError::Missing("token_embd.weight".into()))?;
        let n_vocab = usize::try_from(n_vocab).ok().filter(|&n| n > 0)
            .ok_or_else(|| ModelError::Unsupported(format!("a vocabulary of {n_vocab} tokens")))?;
        let tok_embd = mat("token_embd.weight", n_vocab, n_embd)?;
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            layers.push(Layer {
                attn_norm: vec(&p("attn_norm.weight"), n_embd)?,
                wq: mat(&p("attn_q.weight"), qd, n_embd)?,
                wk: mat(&p("attn_k.weight"), kv, n_embd)?,
                wv: mat(&p("attn_v.weight"), kv, n_embd)?,
                wo: mat(&p("attn_output.weight"), n_embd, qd)?,
                q_norm: opt_vec(&p("attn_q_norm.weight"), head_dim)?,
                k_norm: opt_vec(&p("attn_k_norm.weight"), head_dim)?,
                ffn_norm: vec(&p("ffn_norm.weight"), n_embd)?,
                w_gate: mat(&p("ffn_gate.weight"), n_ff, n_embd)?,
                w_up: mat(&p("ffn_up.weight"), n_ff, n_embd)?,
                w_down: mat(&p("ffn_down.weight"), n_embd, n_ff)?,
            });
        }
        let out_norm = vec("output_norm.weight", n_embd)?;
        let out = if header.tensors.contains_key("output.weight") { mat("output.weight", n_vocab, n_embd)? } else { tok_embd };

        let rope_neox = matches!(arch.as_str(), "qwen2" | "qwen3");
        let rope_factors = opt_vec("rope_freqs.weight", head_dim / 2)?.unwrap_or_default();
        let cfg = ModelConfig { arch, name, n_layer, n_embd, n_ff, n_head, n_kv_head, head_dim, n_ctx, n_vocab, rms_eps, rope_base, rope_neox, rope_factors };
        let kv = KvLayout::new(KvFormat::from_env(), cfg.n_kv_head, cfg.head_dim);
        Ok(Self { weights, header, cfg, tok_embd, layers, out_norm, out, kernel: Kernel::from_env(), kv })
    }

    /// The kernel the matrix products run on.
    pub fn kernel(&self) -> Kernel {
        self.kernel
    }

    /// Run the matrix products on `kernel` from now on, if this CPU can run
    /// it; otherwise an error and the kernel stays as it was.
    pub fn set_kernel(&mut self, kernel: Kernel) -> Result<(), ModelError> {
        if !kernel.available() {
            return Err(ModelError::Unsupported(format!("the {kernel} kernel on this CPU")));
        }
        self.kernel = kernel;
        Ok(())
    }

    /// Bytes of cache one token occupies: keys and values of every layer.
    pub fn kv_bytes_per_token(&self) -> usize {
        self.cfg.n_layer * self.kv.slot_bytes()
    }

    /// Store the cache in `format` from now on (before any cache is filled).
    pub fn set_kv_format(&mut self, format: KvFormat) {
        self.kv = KvLayout::new(format, self.cfg.n_kv_head, self.cfg.head_dim);
    }

    pub fn file_bytes(&self) -> usize {
        self.weights.len()
    }

    #[inline]
    fn row_bytes(&self, m: &Mat, r: usize) -> &[u8] {
        let start = m.off + r * m.row_bytes;
        &self.weights.as_bytes()[start..start + m.row_bytes]
    }

    /// Whether matrix-vector products take a quantized input (`matvec_q`).
    pub fn quantizes(&self) -> bool {
        self.kernel != Kernel::Float
    }

    /// `y = m * x`. Quantizes `x` for this call; to share one quantized input
    /// between several matrices, use `matvec_q`.
    pub fn matvec(&self, m: &Mat, x: &[f32], y: &mut [f32]) {
        let mut qx = Q8Vec::new();
        if self.quantizes() && m.dtype.is_quantized() {
            qx.quantize(x);
        }
        self.matvec_q(m, x, &qx, y);
    }

    /// `y = m * x`, where `qx` is `x` quantized (`Q8Vec::quantize`) when
    /// `quantizes()` is true; it is only read for quantized matrices.
    pub fn matvec_q(&self, m: &Mat, x: &[f32], qx: &Q8Vec, y: &mut [f32]) {
        self.check(m, x, std::slice::from_ref(qx), 1, y.len());
        self.rows_into(m, 0, m.rows, x, std::slice::from_ref(qx), None, None, 1, y.as_mut_ptr());
    }

    /// Several products with the same input; see `matmuls`.
    pub fn matvecs(&self, pool: &Pool, jobs: &mut [(&Mat, &mut [f32])], x: &[f32], qx: &Q8Vec) {
        self.matmuls(pool, jobs, x, std::slice::from_ref(qx), 1);
    }

    /// Products of up to four matrices with the same `n` inputs (`xs`: n rows
    /// of `cols`; `qxs`: each quantized, as for `matvec_q`), into outputs of
    /// n rows of `m.rows` each. The matrix rows are shared out between
    /// `pool`'s threads in small chunks from a common counter, so faster
    /// cores take more; each weight row is read once for all `n` inputs, which
    /// is what makes a batch of tokens cheaper than one token at a time when
    /// memory is the limit; with quantized inputs each block of weights is
    /// also decoded once per four inputs (`Q8Batch`). Each output is computed
    /// whole by one thread, in the same order as for a single input, so the
    /// result depends neither on the number of threads nor on the batch.
    pub fn matmuls(&self, pool: &Pool, jobs: &mut [(&Mat, &mut [f32])], xs: &[f32], qxs: &[Q8Vec], n: usize) {
        for (m, y) in jobs.iter() {
            self.check(m, xs, qxs, n, y.len());
        }
        // The i8mm kernel takes a batch's inputs in pairs for every quantized
        // format (`Q8Pairs`, laid out in this thread's buffer, kept between calls).
        let pairs = self.kernel == Kernel::I8mm && n > 1 && jobs.iter().any(|(m, _)| m.dtype.is_quantized());
        let tiles = |m: &Mat| m.dtype.is_quantized() && !pairs;
        let batch = (n > 1 && self.quantizes() && jobs.iter().any(|(m, _)| tiles(m))).then(|| Q8Batch::new(qxs));
        let batch = batch.as_ref();
        if pairs {
            PAIRS.with_borrow_mut(|p| {
                p.fill(qxs);
                self.matmuls_with(pool, jobs, xs, qxs, batch, Some(p), n);
            });
        } else {
            self.matmuls_with(pool, jobs, xs, qxs, batch, None, n);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn matmuls_with(&self, pool: &Pool, jobs: &mut [(&Mat, &mut [f32])], xs: &[f32], qxs: &[Q8Vec], batch: Option<&Q8Batch>, pairs: Option<&Q8Pairs>, n: usize) {
        let threads = pool.threads();
        if threads == 1 {
            for (m, y) in jobs.iter_mut() {
                self.rows_into(m, 0, m.rows, xs, qxs, batch, pairs, n, y.as_mut_ptr());
            }
            return;
        }
        const MAX_JOBS: usize = 4;
        assert!(jobs.len() <= MAX_JOBS, "matmuls: at most {MAX_JOBS} matrices at once");
        // Per matrix: rows per chunk and the first chunk number.
        let mut plan = [(0usize, 0usize); MAX_JOBS];
        let mut total = 0;
        for (j, (m, _)) in jobs.iter().enumerate() {
            let rows = m.rows.div_ceil(threads * 4).next_multiple_of(8).max(16);
            plan[j] = (rows, total);
            total += m.rows.div_ceil(rows);
        }
        let outs: [SyncPtr<f32>; MAX_JOBS] = std::array::from_fn(|j| SyncPtr(jobs.get_mut(j).map_or(std::ptr::null_mut(), |(_, y)| y.as_mut_ptr())));
        let mats: [Option<&Mat>; MAX_JOBS] = std::array::from_fn(|j| jobs.get(j).map(|(m, _)| *m));
        let next = Padded(AtomicUsize::new(0));
        let n_jobs = jobs.len();
        pool.run(&|_| loop {
            let c = next.fetch_add(1, Ordering::Relaxed);
            if c >= total {
                break;
            }
            let j = (0..n_jobs).rev().find(|&j| plan[j].1 <= c).unwrap_or(0);
            let (m, (rows, first)) = (mats[j].unwrap(), plan[j]);
            let start = (c - first) * rows;
            let end = (start + rows).min(m.rows);
            self.rows_into(m, start, end - start, xs, qxs, batch, pairs, n, outs[j].get());
        });
    }

    fn check(&self, m: &Mat, xs: &[f32], qxs: &[Q8Vec], n: usize, out: usize) {
        assert!(xs.len() == n * m.cols && out == n * m.rows, "matmul shape");
        if m.dtype.is_quantized() && self.quantizes() {
            assert!(qxs.len() == n && qxs.iter().all(|q| q.len() == m.cols), "matmul: the quantized inputs do not match the matrix's {} columns", m.cols);
        }
    }

    /// Rows `first .. first + count` of `m` times each of the `n` inputs, into
    /// `out` (n rows of `m.rows`). Callers hand out disjoint row ranges.
    /// `batch` (the quantized inputs in tiles) is used for quantized matrices,
    /// `pairs` (the same in pairs) instead on the i8mm kernel.
    #[allow(clippy::too_many_arguments)]
    fn rows_into(&self, m: &Mat, first: usize, count: usize, xs: &[f32], qxs: &[Q8Vec], batch: Option<&Q8Batch>, pairs: Option<&Q8Pairs>, n: usize, out: *mut f32) {
        let quant = m.dtype.is_quantized() && self.quantizes();
        if quant && self.kernel == Kernel::I8mm && (pairs.is_some() || m.dtype == DType::Q8_0 && n == 1) {
            // Four rows at a time, the rows of this range one after another in the file.
            let start = m.off + first * m.row_bytes;
            let rows = &self.weights.as_bytes()[start..start + count * m.row_bytes];
            // SAFETY: as below.
            let at = |r: usize, t: usize| unsafe { out.add(t * m.rows + first + r) };
            match pairs {
                // SAFETY: as below.
                Some(p) => i8mm::rows(m.dtype, rows, m.row_bytes, p, |r, t, v| unsafe { *at(r, t) = v }),
                // SAFETY: as below.
                None => i8mm::rows_q8_one(rows, m.row_bytes, &qxs[0], |r, v| unsafe { *at(r, 0) = v }),
            }
            return;
        }
        if quant && m.dtype == DType::Q8_0 && quant::tiles_rows(self.kernel) {
            // A few rows at a time (avx2, simd128).
            let start = m.off + first * m.row_bytes;
            let rows = &self.weights.as_bytes()[start..start + count * m.row_bytes];
            // SAFETY: as below.
            quant::rows_q8(self.kernel, rows, m.row_bytes, qxs, batch, |r, t, v| unsafe { *out.add(t * m.rows + first + r) = v });
            return;
        }
        for r in first..first + count {
            let row = self.row_bytes(m, r);
            if let Some(batch) = batch.filter(|_| quant) {
                // SAFETY: as below.
                batch.dot_row(self.kernel, m.dtype, row, |t, v| unsafe { *out.add(t * m.rows + r) = v });
                continue;
            }
            for t in 0..n {
                let v = if quant { quant::dot_row(self.kernel, m.dtype, row, &qxs[t]) } else { self.dot_row(m, r, &xs[t * m.cols..(t + 1) * m.cols]) };
                // SAFETY: row r of input t is written by this call only (see
                // `matmuls`), and `out` holds n * m.rows values.
                unsafe { *out.add(t * m.rows + r) = v };
            }
        }
    }

    /// Dot product of row `r` of `m` with `x` in floats (the reference path).
    #[inline]
    pub fn dot_row(&self, m: &Mat, r: usize, x: &[f32]) -> f32 {
        let row = self.row_bytes(m, r);
        match m.dtype {
            DType::Q8_0 => {
                let mut s = 0f32;
                for (blk, xb) in row.chunks_exact(Q8_BLOCK_BYTES).zip(x.chunks_exact(Q8_BLOCK)) {
                    let scale = f16_scale(u16::from_le_bytes([blk[0], blk[1]]));
                    s += scale * dot_q8_block(&blk[2..], xb);
                }
                s
            }
            DType::F32 => dot_f32_bytes(row, x),
            DType::F16 => {
                let mut s = 0f32;
                for (wb, xv) in row.chunks_exact(2).zip(x) {
                    s += f16_to_f32(u16::from_le_bytes([wb[0], wb[1]])) * xv;
                }
                s
            }
            dt => {
                // Decode a block at a time, then multiply in floats.
                let mut w = [0f32; 256];
                let (bv, bb) = (dt.block_values(), dt.block_bytes());
                let mut s = 0f32;
                for (blk, xb) in row.chunks_exact(bb).zip(x.chunks_exact(bv)) {
                    dequant_block(dt, blk, &mut w[..bv]);
                    s += w[..bv].iter().zip(xb).map(|(a, b)| a * b).sum::<f32>();
                }
                s
            }
        }
    }

    /// Row `r` of `m` as f32 (a token's embedding).
    pub fn row(&self, m: &Mat, r: usize, out: &mut [f32]) {
        assert!(out.len() == m.cols && r < m.rows, "row shape");
        let row = self.row_bytes(m, r);
        match m.dtype {
            DType::Q8_0 => {
                for (blk, ob) in row.chunks_exact(Q8_BLOCK_BYTES).zip(out.chunks_exact_mut(Q8_BLOCK)) {
                    let scale = f16_scale(u16::from_le_bytes([blk[0], blk[1]]));
                    for (o, &q) in ob.iter_mut().zip(&blk[2..]) {
                        *o = (q as i8) as f32 * scale;
                    }
                }
            }
            DType::F32 => {
                for (o, c) in out.iter_mut().zip(row.chunks_exact(4)) {
                    *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
            DType::F16 => {
                for (o, c) in out.iter_mut().zip(row.chunks_exact(2)) {
                    *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                }
            }
            dt => {
                for (blk, ob) in row.chunks_exact(dt.block_bytes()).zip(out.chunks_exact_mut(dt.block_values())) {
                    dequant_block(dt, blk, ob);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats_convert_exactly() {
        for (h, f) in [(0x0000u16, 0.0f32), (0x3c00, 1.0), (0xc000, -2.0), (0x3555, 0.333_251_95), (0x0001, 5.960_464_5e-8), (0x7bff, 65504.0), (0x0400, 6.103_515_6e-5)] {
            assert_eq!(f16_to_f32(h), f, "{h:#06x}");
        }
        assert!(f16_to_f32(0x7c00).is_infinite() && f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn q8_block_dot_matches_plain_sum() {
        // Wrapping, as a release build computes it: the bytes cover the whole i8 range.
        let q: Vec<u8> = (0..32).map(|i| (i as i8).wrapping_mul(7).wrapping_sub(100) as u8).collect();
        let x: Vec<f32> = (0..32).map(|i| (i as f32 - 15.5) * 0.25).collect();
        let want: f32 = q.iter().zip(&x).map(|(&a, &b)| (a as i8) as f32 * b).sum();
        assert!((dot_q8_block(&q, &x) - want).abs() < 1e-2);
    }

    /// A GGUF file with `general.architecture = llama`, these u64 values and
    /// nine empty tensors (as many as one layer has).
    fn file(meta: &[(&str, u64)]) -> Vec<u8> {
        let mut buf = Vec::new();
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&9u64.to_le_bytes());
        buf.extend_from_slice(&(meta.len() as u64 + 1).to_le_bytes());
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "llama");
        for (k, v) in meta {
            push_str(&mut buf, k);
            buf.extend_from_slice(&10u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for i in 0..9 {
            push_str(&mut buf, &format!("t{i}"));
            buf.extend_from_slice(&0u32.to_le_bytes()); // no dimensions
            buf.extend_from_slice(&0u32.to_le_bytes()); // f32
            buf.extend_from_slice(&0u64.to_le_bytes()); // offset
        }
        buf
    }

    #[test]
    fn a_shape_the_file_cannot_have_is_an_error() {
        let shape = |layers: u64, embd: u64, heads: u64, key: u64| {
            file(&[
                ("llama.block_count", layers),
                ("llama.embedding_length", embd),
                ("llama.feed_forward_length", 64),
                ("llama.attention.head_count", heads),
                ("llama.attention.key_length", key),
            ])
        };
        for (bytes, want) in [
            (shape(1 << 40, 64, 2, 32), "layers"),
            (shape(u64::MAX, 64, 2, 32), "layers"),
            (shape(0, 64, 2, 32), "layers"),
            (shape(2, 64, 2, 32), "layers"), // tensors for one layer only
            (shape(1, 0, 2, 32), "width 0"),
            (shape(1, 64, 0, 32), "attention shape"),
            (shape(1, 64, 2, 0), "attention shape"),
            (shape(1, 64, 2, 12), "attention shape"),
            (shape(1, 64, 1 << 62, 32), "attention shape"),
            (shape(1, 64, 2, 32), "token_embd.weight"), // the shape is fine; the tensors are not there
            (file(&[("llama.block_count", 1)]), "embedding_length"),
            (file(&[("general.alignment", 0)]), "power of two"),
        ] {
            let e = match Model::from_bytes(bytes) {
                Ok(_) => panic!("loaded"),
                Err(e) => e.to_string(),
            };
            assert!(e.contains(want), "{e}");
        }
    }
}
