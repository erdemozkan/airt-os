//! From-scratch `wgpu` GPU compute engine (Metal on M3, Vulkan on Linux/2017 MBP)
//! + zero-copy `mmap` GGUF weight file mapping.

pub mod gguf;
pub mod infer;
pub mod model;
pub mod quant;
pub mod tokenizer;

use memmap2::Mmap;
use std::fs::File;
use std::path::Path;
use thiserror::Error;

#[cfg(feature = "gpu")]
use bytemuck::{Pod, Zeroable};
#[cfg(feature = "gpu")]
use wgpu::util::DeviceExt;

#[cfg(feature = "gpu")]
const MATVEC_WGSL: &str = include_str!("shaders/matvec.wgsl");
#[cfg(feature = "gpu")]
const RMSNORM_WGSL: &str = include_str!("shaders/rmsnorm.wgsl");
#[cfg(feature = "gpu")]
const ROPE_WGSL: &str = include_str!("shaders/rope.wgsl");
#[cfg(feature = "gpu")]
const SWIGLU_WGSL: &str = include_str!("shaders/swiglu.wgsl");
#[cfg(feature = "gpu")]
const SOFTMAX_WGSL: &str = include_str!("shaders/softmax.wgsl");

#[derive(Debug, Error)]
pub enum ComputeError {
    #[error("no compatible GPU adapter found")]
    NoAdapter,
    #[error("GPU device request failed: {0}")]
    DeviceRequest(String),
    #[error("dimension mismatch: {0}")]
    Shape(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[cfg(feature = "gpu")]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatVecDims {
    rows: u32,
    cols: u32,
    _pad0: u32,
    _pad1: u32,
}

#[cfg(feature = "gpu")]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RmsNormParams {
    len: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
}

#[cfg(feature = "gpu")]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RopeParams {
    total_pairs: u32,
    head_dim: u32,
    pos: u32,
    theta_base: f32,
}

#[cfg(feature = "gpu")]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LenParams {
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

/// Zero-copy memory-mapped model weight file (GGUF / raw tensor archive).
pub struct MappedWeights {
    mmap: Mmap,
}

impl MappedWeights {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, ComputeError> {
        let file = File::open(path)?;
        // SAFETY: read-only mapping of an immutable weight file.
        let mmap = unsafe { Mmap::map(&file)? };
        Ok(Self { mmap })
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.mmap
    }

    pub fn len(&self) -> usize {
        self.mmap.len()
    }

    pub fn is_empty(&self) -> bool {
        self.mmap.is_empty()
    }
}

/// From-scratch GPU compute engine backed by `wgpu` (Metal / Vulkan).
#[cfg(feature = "gpu")]
pub struct WgpuEngine {
    adapter_name: String,
    backend_name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    matvec_pipeline: wgpu::ComputePipeline,
    rmsnorm_pipeline: wgpu::ComputePipeline,
    rope_pipeline: wgpu::ComputePipeline,
    swiglu_pipeline: wgpu::ComputePipeline,
    softmax_pipeline: wgpu::ComputePipeline,
}

#[cfg(feature = "gpu")]
impl WgpuEngine {
    pub fn init() -> Result<Self, ComputeError> {
        pollster::block_on(Self::init_async())
    }

    fn build_pipeline(device: &wgpu::Device, label: &str, wgsl: &str) -> wgpu::ComputePipeline {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    }

    async fn init_async() -> Result<Self, ComputeError> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or(ComputeError::NoAdapter)?;

        let info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default(), None)
            .await
            .map_err(|e| ComputeError::DeviceRequest(e.to_string()))?;

        let matvec_pipeline = Self::build_pipeline(&device, "airt_matvec", MATVEC_WGSL);
        let rmsnorm_pipeline = Self::build_pipeline(&device, "airt_rmsnorm", RMSNORM_WGSL);
        let rope_pipeline = Self::build_pipeline(&device, "airt_rope", ROPE_WGSL);
        let swiglu_pipeline = Self::build_pipeline(&device, "airt_swiglu", SWIGLU_WGSL);
        let softmax_pipeline = Self::build_pipeline(&device, "airt_softmax", SOFTMAX_WGSL);

        Ok(Self {
            adapter_name: info.name,
            backend_name: format!("{:?}", info.backend),
            device,
            queue,
            matvec_pipeline,
            rmsnorm_pipeline,
            rope_pipeline,
            swiglu_pipeline,
            softmax_pipeline,
        })
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    pub fn backend_name(&self) -> &str {
        &self.backend_name
    }

    /// Execute `y = A * x` on the GPU via our custom WGSL kernel.
    pub fn matvec(&self, a: &[f32], x: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>, ComputeError> {
        if a.len() != rows * cols || x.len() != cols {
            return Err(ComputeError::Shape("matvec dimension mismatch".into()));
        }
        let dims = MatVecDims { rows: rows as u32, cols: cols as u32, _pad0: 0, _pad1: 0 };
        let dims_buf = self.uniform_buf("matvec_dims", bytemuck::bytes_of(&dims));
        let a_buf = self.storage_buf("matvec_a", bytemuck::cast_slice(a));
        let x_buf = self.storage_buf("matvec_x", bytemuck::cast_slice(x));
        let (out_buf, out_bytes) = self.out_buf("matvec_y", rows);

        let bgl = self.matvec_pipeline.get_bind_group_layout(0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("matvec_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: a_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });
        self.dispatch_and_read(&self.matvec_pipeline, &bg, &out_buf, out_bytes, (rows as u32).div_ceil(64))
    }

    /// Execute RMSNorm on the GPU via our custom WGSL kernel.
    pub fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>, ComputeError> {
        if x.len() != weight.len() || x.is_empty() {
            return Err(ComputeError::Shape("rmsnorm length mismatch".into()));
        }
        let len = x.len();
        let params = RmsNormParams { len: len as u32, eps, _pad0: 0, _pad1: 0 };
        let p_buf = self.uniform_buf("rmsnorm_params", bytemuck::bytes_of(&params));
        let x_buf = self.storage_buf("rmsnorm_x", bytemuck::cast_slice(x));
        let w_buf = self.storage_buf("rmsnorm_w", bytemuck::cast_slice(weight));
        let (out_buf, out_bytes) = self.out_buf("rmsnorm_out", len);

        let bgl = self.rmsnorm_pipeline.get_bind_group_layout(0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rmsnorm_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: w_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });
        self.dispatch_and_read(&self.rmsnorm_pipeline, &bg, &out_buf, out_bytes, (len as u32).div_ceil(64))
    }

    /// Apply Rotary Positional Embeddings (RoPE) on the GPU.
    pub fn rope(&self, x: &[f32], head_dim: usize, pos: u32, theta_base: f32) -> Result<Vec<f32>, ComputeError> {
        if head_dim == 0 || !head_dim.is_multiple_of(2) || !x.len().is_multiple_of(head_dim) {
            return Err(ComputeError::Shape("rope requires even head_dim dividing x.len()".into()));
        }
        let total_pairs = (x.len() / 2) as u32;
        let params = RopeParams { total_pairs, head_dim: head_dim as u32, pos, theta_base };
        let p_buf = self.uniform_buf("rope_params", bytemuck::bytes_of(&params));
        let x_buf = self.storage_buf("rope_in", bytemuck::cast_slice(x));
        let (out_buf, out_bytes) = self.out_buf("rope_out", x.len());

        let bgl = self.rope_pipeline.get_bind_group_layout(0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rope_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: out_buf.as_entire_binding() },
            ],
        });
        self.dispatch_and_read(&self.rope_pipeline, &bg, &out_buf, out_bytes, total_pairs.div_ceil(64))
    }

    /// Execute SwiGLU (`silu(gate) * up`) on the GPU.
    pub fn swiglu(&self, gate: &[f32], up: &[f32]) -> Result<Vec<f32>, ComputeError> {
        if gate.len() != up.len() || gate.is_empty() {
            return Err(ComputeError::Shape("swiglu length mismatch".into()));
        }
        let len = gate.len();
        let params = LenParams { len: len as u32, _pad0: 0, _pad1: 0, _pad2: 0 };
        let p_buf = self.uniform_buf("swiglu_params", bytemuck::bytes_of(&params));
        let g_buf = self.storage_buf("swiglu_gate", bytemuck::cast_slice(gate));
        let u_buf = self.storage_buf("swiglu_up", bytemuck::cast_slice(up));
        let (out_buf, out_bytes) = self.out_buf("swiglu_out", len);

        let bgl = self.swiglu_pipeline.get_bind_group_layout(0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("swiglu_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: g_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });
        self.dispatch_and_read(&self.swiglu_pipeline, &bg, &out_buf, out_bytes, (len as u32).div_ceil(64))
    }

    /// Execute numerically-stable Softmax on the GPU.
    pub fn softmax(&self, x: &[f32]) -> Result<Vec<f32>, ComputeError> {
        if x.is_empty() {
            return Err(ComputeError::Shape("softmax requires non-empty slice".into()));
        }
        let len = x.len();
        let params = LenParams { len: len as u32, _pad0: 0, _pad1: 0, _pad2: 0 };
        let p_buf = self.uniform_buf("softmax_params", bytemuck::bytes_of(&params));
        let x_buf = self.storage_buf("softmax_x", bytemuck::cast_slice(x));
        let (out_buf, out_bytes) = self.out_buf("softmax_out", len);

        let bgl = self.softmax_pipeline.get_bind_group_layout(0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("softmax_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: out_buf.as_entire_binding() },
            ],
        });
        self.dispatch_and_read(&self.softmax_pipeline, &bg, &out_buf, out_bytes, (len as u32).div_ceil(64))
    }

    fn uniform_buf(&self, label: &str, contents: &[u8]) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: wgpu::BufferUsages::UNIFORM,
        })
    }

    fn storage_buf(&self, label: &str, contents: &[u8]) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: wgpu::BufferUsages::STORAGE,
        })
    }

    fn out_buf(&self, label: &str, len: usize) -> (wgpu::Buffer, u64) {
        let bytes = (len * std::mem::size_of::<f32>()) as u64;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        (buf, bytes)
    }

    fn dispatch_and_read(
        &self,
        pipeline: &wgpu::ComputePipeline,
        bg: &wgpu::BindGroup,
        out_buf: &wgpu::Buffer,
        out_bytes: u64,
        workgroups: u32,
    ) -> Result<Vec<f32>, ComputeError> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging_readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("airt_compute_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("airt_compute_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(out_buf, 0, &staging, 0, out_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| ComputeError::DeviceRequest(e.to_string()))?
            .map_err(|e| ComputeError::DeviceRequest(e.to_string()))?;

        let data = slice.get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        Ok(out)
    }
}

/// Exact CPU reference implementations for verifying GPU shaders.
pub fn cpu_matvec(a: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..rows)
        .map(|r| (0..cols).map(|c| a[r * cols + c] * x[c]).sum::<f32>())
        .collect()
}

pub fn cpu_rmsnorm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    x.iter().zip(weight.iter()).map(|(v, w)| v * inv_rms * w).collect()
}

pub fn cpu_rope(x: &[f32], head_dim: usize, pos: u32, theta_base: f32) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    let half = head_dim / 2;
    for pair in 0..(x.len() / 2) {
        let dim_pair = pair % half;
        let freq = theta_base.powf(-2.0 * (dim_pair as f32) / (head_dim as f32));
        let angle = (pos as f32) * freq;
        let (s, c) = angle.sin_cos();
        let (v0, v1) = (x[pair * 2], x[pair * 2 + 1]);
        out[pair * 2] = v0 * c - v1 * s;
        out[pair * 2 + 1] = v0 * s + v1 * c;
    }
    out
}

pub fn cpu_swiglu(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect()
}

pub fn cpu_softmax(x: &[f32]) -> Vec<f32> {
    let max_v = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = x.iter().map(|&v| (v - max_v).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;

    fn assert_close(gpu: &[f32], cpu: &[f32]) {
        assert_eq!(gpu.len(), cpu.len());
        for (g, c) in gpu.iter().zip(cpu.iter()) {
            assert!((g - c).abs() < 1e-4, "gpu={g} cpu={c}");
        }
    }

    #[test]
    fn gpu_transformer_kernels_match_cpu_reference() {
        let engine = WgpuEngine::init().expect("GPU adapter required on M3 Mac");

        // 1. MatVec
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let x = [10.0, 20.0, 30.0];
        assert_close(&engine.matvec(&a, &x, 2, 3).unwrap(), &cpu_matvec(&a, &x, 2, 3));

        // 2. RMSNorm
        let rx = [1.0, -2.0, 3.0, -4.0];
        let rw = [0.5, 1.0, 1.5, 2.0];
        assert_close(&engine.rmsnorm(&rx, &rw, 1e-5).unwrap(), &cpu_rmsnorm(&rx, &rw, 1e-5));

        // 3. RoPE (2 heads, head_dim = 4, pos = 7)
        let q = [0.5, -0.25, 1.0, 0.75, -1.2, 0.3, 0.8, -0.4];
        assert_close(&engine.rope(&q, 4, 7, 10000.0).unwrap(), &cpu_rope(&q, 4, 7, 10000.0));

        // 4. SwiGLU
        let gate = [-1.5, 0.0, 0.75, 2.0];
        let up = [0.5, 1.0, -2.0, 3.0];
        assert_close(&engine.swiglu(&gate, &up).unwrap(), &cpu_swiglu(&gate, &up));

        // 5. Softmax
        let logits = [1.0, 2.5, -0.5, 4.0];
        let sm = engine.softmax(&logits).unwrap();
        assert_close(&sm, &cpu_softmax(&logits));
        let sum: f32 = sm.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4);
    }
}
