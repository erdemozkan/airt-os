//! Just enough Vulkan for compute benchmarks, by raw FFI: the library is
//! opened at run time (libvulkan.so.1 in the guest, or a driver such as
//! MoltenVK named by GPU_BENCH_VULKAN), every entry point comes from
//! vkGetInstanceProcAddr. One device, one queue, host-visible coherent
//! buffers (on Apple's unified memory, also device-local), pipelines with
//! storage buffers and push constants, timestamp queries.

#![allow(clippy::missing_safety_doc)]

use std::ffi::{c_char, c_void, CStr};
use std::ptr::{null, null_mut};

pub type Handle = *mut c_void;
type PfnVoid = unsafe extern "C" fn();
type Gipa = unsafe extern "C" fn(Handle, *const c_char) -> Option<PfnVoid>;

extern "C" {
    fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

pub fn fail(what: &str) -> ! {
    println!("FAIL: {what}");
    std::process::exit(1)
}

fn check(r: i32, what: &str) {
    if r != 0 {
        fail(&format!("{what}: VkResult {r}"));
    }
}

#[repr(C)]
struct AppInfo { s_type: u32, p_next: *const c_void, app: *const c_char, app_v: u32, eng: *const c_char, eng_v: u32, api: u32 }
#[repr(C)]
struct InstanceInfo { s_type: u32, p_next: *const c_void, flags: u32, app: *const AppInfo, nl: u32, l: *const *const c_char, ne: u32, e: *const *const c_char }
#[repr(C)]
struct QueueInfo { s_type: u32, p_next: *const c_void, flags: u32, family: u32, count: u32, prio: *const f32 }
#[repr(C)]
struct DeviceInfo { s_type: u32, p_next: *const c_void, flags: u32, nq: u32, q: *const QueueInfo, nl: u32, l: *const *const c_char, ne: u32, e: *const *const c_char, features: *const [u32; 64] }
#[repr(C)]
struct BufferInfo { s_type: u32, p_next: *const c_void, flags: u32, size: u64, usage: u32, sharing: u32, nf: u32, f: *const u32 }
#[repr(C)]
#[derive(Default)]
struct MemReq { size: u64, align: u64, bits: u32 }
#[repr(C)]
struct AllocInfo { s_type: u32, p_next: *const c_void, size: u64, ty: u32 }
#[repr(C)]
#[derive(Clone, Copy)]
struct MemType { flags: u32, heap: u32 }
#[repr(C)]
struct MemProps { nt: u32, t: [MemType; 32], nh: u32, h: [[u64; 2]; 16] }
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct QueueFamily { flags: u32, count: u32, ts_bits: u32, gran: [u32; 3] }
#[repr(C)]
struct ExtProps { name: [u8; 256], v: u32 }
#[repr(C)]
struct ModuleInfo { s_type: u32, p_next: *const c_void, flags: u32, size: usize, code: *const u32 }
#[repr(C)]
struct Binding { binding: u32, kind: u32, count: u32, stages: u32, samplers: *const c_void }
#[repr(C)]
struct SetLayoutInfo { s_type: u32, p_next: *const c_void, flags: u32, n: u32, b: *const Binding }
#[repr(C)]
struct PushRange { stages: u32, offset: u32, size: u32 }
#[repr(C)]
struct LayoutInfo { s_type: u32, p_next: *const c_void, flags: u32, ns: u32, s: *const u64, np: u32, p: *const PushRange }
#[repr(C)]
struct StageInfo { s_type: u32, p_next: *const c_void, flags: u32, stage: u32, module: u64, name: *const c_char, spec: *const c_void }
#[repr(C)]
struct PipelineInfo { s_type: u32, p_next: *const c_void, flags: u32, stage: StageInfo, layout: u64, base: u64, base_i: i32 }
#[repr(C)]
struct PoolSize { kind: u32, count: u32 }
#[repr(C)]
struct DescPoolInfo { s_type: u32, p_next: *const c_void, flags: u32, max: u32, n: u32, s: *const PoolSize }
#[repr(C)]
struct SetAllocInfo { s_type: u32, p_next: *const c_void, pool: u64, n: u32, l: *const u64 }
#[repr(C)]
struct DescBuf { buffer: u64, offset: u64, range: u64 }
#[repr(C)]
struct WriteSet { s_type: u32, p_next: *const c_void, set: u64, binding: u32, elem: u32, n: u32, kind: u32, img: *const c_void, buf: *const DescBuf, tex: *const c_void }
#[repr(C)]
struct CmdPoolInfo { s_type: u32, p_next: *const c_void, flags: u32, family: u32 }
#[repr(C)]
struct CmdAllocInfo { s_type: u32, p_next: *const c_void, pool: u64, level: u32, n: u32 }
#[repr(C)]
struct BeginInfo { s_type: u32, p_next: *const c_void, flags: u32, inh: *const c_void }
#[repr(C)]
struct Barrier { s_type: u32, p_next: *const c_void, src: u32, dst: u32 }
#[repr(C)]
struct SubmitInfo { s_type: u32, p_next: *const c_void, nw: u32, w: *const u64, ws: *const u32, nc: u32, c: *const Handle, ns: u32, s: *const u64 }
#[repr(C)]
struct FenceInfo { s_type: u32, p_next: *const c_void, flags: u32 }
#[repr(C)]
struct QueryPoolInfo { s_type: u32, p_next: *const c_void, flags: u32, ty: u32, n: u32, stats: u32 }
#[repr(C, align(8))]
struct Props2 { s_type: u32, p_next: *mut c_void, p: [u8; 1024] }
#[repr(C)]
struct DriverProps { s_type: u32, p_next: *mut c_void, id: u32, name: [u8; 256], info: [u8; 256], conf: [u8; 4] }
#[repr(C)]
struct FloatControls { s_type: u32, p_next: *mut c_void, denorm_indep: u32, round_indep: u32, b: [u32; 15] }

const MEM_HOST_VISIBLE: u32 = 2;
const MEM_HOST_COHERENT: u32 = 4;
const STORAGE_BUFFER: u32 = 7;
const STAGE_COMPUTE: u32 = 0x20;
const BIND_COMPUTE: u32 = 1;
const PIPE_COMPUTE: u32 = 0x800;
const PIPE_TOP: u32 = 0x1;
const PIPE_BOTTOM: u32 = 0x2000;
const PIPE_HOST: u32 = 0x4000;
const ACCESS_SHADER_READ: u32 = 0x20;
const ACCESS_SHADER_WRITE: u32 = 0x40;
const ACCESS_HOST_READ: u32 = 0x2000;
const ACCESS_HOST_WRITE: u32 = 0x4000;

macro_rules! fns {
    ($($name:ident : fn($($a:ty),*) $(-> $r:ty)?;)*) => {
        #[allow(non_snake_case)]
        struct Fns { $($name: unsafe extern "C" fn($($a),*) $(-> $r)?,)* }
        impl Fns {
            unsafe fn load(gipa: Gipa, inst: Handle) -> Fns {
                Fns { $($name: {
                    let n = concat!(stringify!($name), "\0");
                    match gipa(inst, n.as_ptr() as *const c_char) {
                        Some(f) => std::mem::transmute::<PfnVoid, unsafe extern "C" fn($($a),*) $(-> $r)?>(f),
                        None => fail(&format!("no entry point {}", stringify!($name))),
                    }
                },)* }
            }
        }
    };
}

fns! {
    vkEnumeratePhysicalDevices: fn(Handle, *mut u32, *mut Handle) -> i32;
    vkGetPhysicalDeviceProperties2: fn(Handle, *mut Props2);
    vkGetPhysicalDeviceMemoryProperties: fn(Handle, *mut MemProps);
    vkGetPhysicalDeviceQueueFamilyProperties: fn(Handle, *mut u32, *mut QueueFamily);
    vkEnumerateDeviceExtensionProperties: fn(Handle, *const c_char, *mut u32, *mut ExtProps) -> i32;
    vkCreateDevice: fn(Handle, *const DeviceInfo, *const c_void, *mut Handle) -> i32;
    vkGetDeviceQueue: fn(Handle, u32, u32, *mut Handle);
    vkCreateBuffer: fn(Handle, *const BufferInfo, *const c_void, *mut u64) -> i32;
    vkGetBufferMemoryRequirements: fn(Handle, u64, *mut MemReq);
    vkAllocateMemory: fn(Handle, *const AllocInfo, *const c_void, *mut u64) -> i32;
    vkBindBufferMemory: fn(Handle, u64, u64, u64) -> i32;
    vkMapMemory: fn(Handle, u64, u64, u64, u32, *mut *mut c_void) -> i32;
    vkDestroyBuffer: fn(Handle, u64, *const c_void);
    vkFreeMemory: fn(Handle, u64, *const c_void);
    vkCreateShaderModule: fn(Handle, *const ModuleInfo, *const c_void, *mut u64) -> i32;
    vkCreateDescriptorSetLayout: fn(Handle, *const SetLayoutInfo, *const c_void, *mut u64) -> i32;
    vkCreatePipelineLayout: fn(Handle, *const LayoutInfo, *const c_void, *mut u64) -> i32;
    vkCreateComputePipelines: fn(Handle, u64, u32, *const PipelineInfo, *const c_void, *mut u64) -> i32;
    vkCreateDescriptorPool: fn(Handle, *const DescPoolInfo, *const c_void, *mut u64) -> i32;
    vkAllocateDescriptorSets: fn(Handle, *const SetAllocInfo, *mut u64) -> i32;
    vkUpdateDescriptorSets: fn(Handle, u32, *const WriteSet, u32, *const c_void);
    vkCreateCommandPool: fn(Handle, *const CmdPoolInfo, *const c_void, *mut u64) -> i32;
    vkAllocateCommandBuffers: fn(Handle, *const CmdAllocInfo, *mut Handle) -> i32;
    vkBeginCommandBuffer: fn(Handle, *const BeginInfo) -> i32;
    vkEndCommandBuffer: fn(Handle) -> i32;
    vkCmdBindPipeline: fn(Handle, u32, u64);
    vkCmdBindDescriptorSets: fn(Handle, u32, u64, u32, u32, *const u64, u32, *const u32);
    vkCmdPushConstants: fn(Handle, u64, u32, u32, u32, *const c_void);
    vkCmdDispatch: fn(Handle, u32, u32, u32);
    vkCmdPipelineBarrier: fn(Handle, u32, u32, u32, u32, *const Barrier, u32, *const c_void, u32, *const c_void);
    vkCmdResetQueryPool: fn(Handle, u64, u32, u32);
    vkCmdWriteTimestamp: fn(Handle, u32, u64, u32);
    vkCreateQueryPool: fn(Handle, *const QueryPoolInfo, *const c_void, *mut u64) -> i32;
    vkGetQueryPoolResults: fn(Handle, u64, u32, u32, usize, *mut c_void, u64, u32) -> i32;
    vkCreateFence: fn(Handle, *const FenceInfo, *const c_void, *mut u64) -> i32;
    vkResetFences: fn(Handle, u32, *const u64) -> i32;
    vkGetFenceStatus: fn(Handle, u64) -> i32;
    vkWaitForFences: fn(Handle, u32, *const u64, u32, u64) -> i32;
    vkQueueSubmit: fn(Handle, u32, *const SubmitInfo, u64) -> i32;
}

pub struct Gpu {
    f: Fns,
    pub dev: Handle,
    pub queue: Handle,
    mem_type: u32,
    desc_pool: u64,
    cmd_pool: u64,
    fence: u64,
    query_pool: u64,
    /// Nanoseconds per timestamp tick.
    pub ts_period: f64,
    pub name: String,
    pub driver: String,
    /// shaderDenormPreserveFloat32, shaderRoundingModeRTEFloat32,
    /// shaderSignedZeroInfNanPreserveFloat32, and whether the extension is on.
    pub float_controls: (bool, bool, bool, bool),
    pub subgroup_size: u32,
    /// The device's extension names.
    pub exts: Vec<String>,
    exec_barriers: bool,
}

pub struct Buf {
    pub buf: u64,
    mem: u64,
    pub ptr: *mut u8,
    pub size: u64,
}

impl Buf {
    pub fn as_slice<T: Copy>(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const T, self.size as usize / size_of::<T>()) }
    }
    pub fn as_mut<T: Copy>(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.size as usize / size_of::<T>()) }
    }
    pub fn write<T: Copy>(&mut self, v: &[T]) {
        assert!(std::mem::size_of_val(v) as u64 <= self.size, "buffer too small");
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, self.ptr, std::mem::size_of_val(v)) };
    }
}

pub struct Pipe {
    pub pipeline: u64,
    pub layout: u64,
    set_layout: u64,
    nbind: u32,
}

pub struct Cmd {
    pub cb: Handle,
}

impl Gpu {
    /// Open the Vulkan library (GPU_BENCH_VULKAN, else libvulkan.so.1) and the first device.
    pub unsafe fn new() -> Gpu {
        let lib_name = std::env::var("GPU_BENCH_VULKAN").unwrap_or_else(|_| "libvulkan.so.1".into());
        let cname = std::ffi::CString::new(lib_name.clone()).unwrap();
        let lib = dlopen(cname.as_ptr(), 2);
        if lib.is_null() {
            fail(&format!("dlopen {lib_name}: {}", CStr::from_ptr(dlerror()).to_string_lossy()));
        }
        let sym = dlsym(lib, c"vkGetInstanceProcAddr".as_ptr());
        if sym.is_null() {
            fail("no vkGetInstanceProcAddr");
        }
        let gipa: Gipa = std::mem::transmute::<*mut c_void, Gipa>(sym);
        type CreateInstance = unsafe extern "C" fn(*const InstanceInfo, *const c_void, *mut Handle) -> i32;
        let ci: CreateInstance = std::mem::transmute::<PfnVoid, CreateInstance>(gipa(null_mut(), c"vkCreateInstance".as_ptr()).expect("vkCreateInstance"));
        let app = AppInfo { s_type: 0, p_next: null(), app: c"airt-gpu-bench".as_ptr(), app_v: 0, eng: c"airt".as_ptr(), eng_v: 0, api: (1 << 22) | (1 << 12) };
        let ii = InstanceInfo { s_type: 1, p_next: null(), flags: 0, app: &app, nl: 0, l: null(), ne: 0, e: null() };
        let mut inst = null_mut();
        check(ci(&ii, null(), &mut inst), "vkCreateInstance");
        let f = Fns::load(gipa, inst);

        let mut n = 0u32;
        check((f.vkEnumeratePhysicalDevices)(inst, &mut n, null_mut()), "vkEnumeratePhysicalDevices");
        if n == 0 {
            fail("no physical device");
        }
        let mut pds = vec![null_mut(); n as usize];
        check((f.vkEnumeratePhysicalDevices)(inst, &mut n, pds.as_mut_ptr()), "vkEnumeratePhysicalDevices");
        let pd = pds[0];

        let mut fc = FloatControls { s_type: 1000197000, p_next: null_mut(), denorm_indep: 0, round_indep: 0, b: [0; 15] };
        let mut sub = [0u32; 8]; // VkPhysicalDeviceSubgroupProperties: sType, pad, pNext(2), size, stages, ops, quad
        sub[0] = 1000094000;
        sub[2..4].copy_from_slice(&[(&mut fc as *mut FloatControls as u64) as u32, ((&mut fc as *mut FloatControls as u64) >> 32) as u32]);
        let mut drv = DriverProps { s_type: 1000196000, p_next: sub.as_mut_ptr() as *mut c_void, id: 0, name: [0; 256], info: [0; 256], conf: [0; 4] };
        let mut p2 = Props2 { s_type: 1000059001, p_next: &mut drv as *mut _ as *mut c_void, p: [0; 1024] };
        (f.vkGetPhysicalDeviceProperties2)(pd, &mut p2);
        let u32_at = |o: usize| u32::from_le_bytes(p2.p[o..o + 4].try_into().unwrap());
        let cstr = |b: &[u8]| String::from_utf8_lossy(&b[..b.iter().position(|&c| c == 0).unwrap_or(b.len())]).into_owned();
        let name = cstr(&p2.p[20..276]);
        let driver = format!("{} ({})", cstr(&drv.name), cstr(&drv.info));
        // VkPhysicalDeviceLimits starts at 296; timestampPeriod is its float at 424.
        let ts_period = f32::from_bits(u32_at(296 + 424)) as f64;
        let subgroup_size = sub[4];

        let mut ne = 0u32;
        check((f.vkEnumerateDeviceExtensionProperties)(pd, null(), &mut ne, null_mut()), "extensions");
        let mut exts: Vec<ExtProps> = (0..ne).map(|_| ExtProps { name: [0; 256], v: 0 }).collect();
        check((f.vkEnumerateDeviceExtensionProperties)(pd, null(), &mut ne, exts.as_mut_ptr()), "extensions");
        let names: Vec<String> = exts.iter().map(|e| cstr(&e.name)).collect();
        let mut want: Vec<*const c_char> = Vec::new();
        let has_fc = names.iter().any(|n| n == "VK_KHR_shader_float_controls");
        if has_fc {
            want.push(c"VK_KHR_shader_float_controls".as_ptr());
        }
        if names.iter().any(|n| n == "VK_KHR_portability_subset") {
            want.push(c"VK_KHR_portability_subset".as_ptr());
        }
        // fc.b: SignedZeroInfNanPreserve f16/32/64, DenormPreserve 16/32/64, FTZ 16/32/64, RTE 16/32/64, RTZ ...
        let float_controls = (fc.b[4] != 0, fc.b[10] != 0, fc.b[1] != 0, has_fc);

        let mut nq = 0u32;
        (f.vkGetPhysicalDeviceQueueFamilyProperties)(pd, &mut nq, null_mut());
        let mut qf = vec![QueueFamily::default(); nq as usize];
        (f.vkGetPhysicalDeviceQueueFamilyProperties)(pd, &mut nq, qf.as_mut_ptr());
        let family = qf.iter().position(|q| q.flags & 2 != 0).unwrap_or_else(|| fail("no compute queue")) as u32;

        let prio = 1.0f32;
        let qi = QueueInfo { s_type: 2, p_next: null(), flags: 0, family, count: 1, prio: &prio };
        let mut feats = [0u32; 64];
        feats[40] = 1; // shaderInt64
        let di = DeviceInfo { s_type: 3, p_next: null(), flags: 0, nq: 1, q: &qi, nl: 0, l: null(), ne: want.len() as u32, e: want.as_ptr(), features: &feats };
        let mut dev = null_mut();
        check((f.vkCreateDevice)(pd, &di, null(), &mut dev), "vkCreateDevice");
        let mut queue = null_mut();
        (f.vkGetDeviceQueue)(dev, family, 0, &mut queue);

        let mut mp: MemProps = std::mem::zeroed();
        (f.vkGetPhysicalDeviceMemoryProperties)(pd, &mut mp);
        let hv = MEM_HOST_VISIBLE | MEM_HOST_COHERENT;
        // Prefer device-local and host-visible (unified memory), else any host-visible coherent type.
        let mem_type = (0..mp.nt)
            .find(|&i| mp.t[i as usize].flags & (hv | 1) == (hv | 1))
            .or_else(|| (0..mp.nt).find(|&i| mp.t[i as usize].flags & hv == hv))
            .unwrap_or_else(|| fail("no host-visible memory"));

        let sizes = [PoolSize { kind: STORAGE_BUFFER, count: 32768 }];
        let dpi = DescPoolInfo { s_type: 33, p_next: null(), flags: 0, max: 8192, n: 1, s: sizes.as_ptr() };
        let mut desc_pool = 0;
        check((f.vkCreateDescriptorPool)(dev, &dpi, null(), &mut desc_pool), "vkCreateDescriptorPool");
        let cpi = CmdPoolInfo { s_type: 39, p_next: null(), flags: 2, family };
        let mut cmd_pool = 0;
        check((f.vkCreateCommandPool)(dev, &cpi, null(), &mut cmd_pool), "vkCreateCommandPool");
        let fi = FenceInfo { s_type: 8, p_next: null(), flags: 0 };
        let mut fence = 0;
        check((f.vkCreateFence)(dev, &fi, null(), &mut fence), "vkCreateFence");
        let qpi = QueryPoolInfo { s_type: 11, p_next: null(), flags: 0, ty: 2, n: 64, stats: 0 };
        let mut query_pool = 0;
        check((f.vkCreateQueryPool)(dev, &qpi, null(), &mut query_pool), "vkCreateQueryPool");
        let _ = mp.h;
        Gpu { f, dev, queue, mem_type, desc_pool, cmd_pool, fence, query_pool, ts_period, name, driver, float_controls, subgroup_size, exts: names, exec_barriers: std::env::var("GPU_BENCH_BARRIER").is_ok_and(|v| v == "exec") }
    }

    /// A host-visible buffer of at least `size` bytes (rounded up to 16 KiB,
    /// the page the Mac maps guest GPU memory in), zeroed.
    pub fn buffer(&self, size: u64) -> Buf {
        let size = size.max(1).next_multiple_of(16384);
        unsafe {
            let bi = BufferInfo { s_type: 12, p_next: null(), flags: 0, size, usage: 0x20, sharing: 0, nf: 0, f: null() };
            let mut buf = 0;
            check((self.f.vkCreateBuffer)(self.dev, &bi, null(), &mut buf), "vkCreateBuffer");
            let mut req = MemReq::default();
            (self.f.vkGetBufferMemoryRequirements)(self.dev, buf, &mut req);
            if req.bits & (1 << self.mem_type) == 0 {
                fail("the buffer cannot use the host-visible memory type");
            }
            let ai = AllocInfo { s_type: 5, p_next: null(), size: req.size.next_multiple_of(16384), ty: self.mem_type };
            let mut mem = 0;
            check((self.f.vkAllocateMemory)(self.dev, &ai, null(), &mut mem), &format!("vkAllocateMemory {size}"));
            check((self.f.vkBindBufferMemory)(self.dev, buf, mem, 0), "vkBindBufferMemory");
            let mut p = null_mut();
            check((self.f.vkMapMemory)(self.dev, mem, 0, !0, 0, &mut p), "vkMapMemory");
            std::ptr::write_bytes(p as *mut u8, 0, size as usize);
            Buf { buf, mem, ptr: p as *mut u8, size }
        }
    }

    pub fn free(&self, b: Buf) {
        unsafe {
            (self.f.vkDestroyBuffer)(self.dev, b.buf, null());
            (self.f.vkFreeMemory)(self.dev, b.mem, null());
        }
    }

    /// A compute pipeline from SPIR-V bytes with `nbind` storage buffers
    /// (bindings 0..nbind of set 0) and `push` bytes of push constants.
    pub fn pipeline(&self, spv: &[u8], nbind: u32, push: u32) -> Pipe {
        self.try_pipeline(spv, nbind, push).unwrap_or_else(|r| fail(&format!("pipeline: VkResult {r}")))
    }

    /// `pipeline`, or the failing VkResult.
    pub fn try_pipeline(&self, spv: &[u8], nbind: u32, push: u32) -> Result<Pipe, i32> {
        assert!(spv.len() % 4 == 0);
        let words: Vec<u32> = spv.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let ok = |r: i32| if r == 0 { Ok(()) } else { Err(r) };
        unsafe {
            let mi = ModuleInfo { s_type: 16, p_next: null(), flags: 0, size: spv.len(), code: words.as_ptr() };
            let mut module = 0;
            ok((self.f.vkCreateShaderModule)(self.dev, &mi, null(), &mut module))?;
            let b: Vec<Binding> = (0..nbind).map(|i| Binding { binding: i, kind: STORAGE_BUFFER, count: 1, stages: STAGE_COMPUTE, samplers: null() }).collect();
            let sli = SetLayoutInfo { s_type: 32, p_next: null(), flags: 0, n: nbind, b: b.as_ptr() };
            let mut set_layout = 0;
            ok((self.f.vkCreateDescriptorSetLayout)(self.dev, &sli, null(), &mut set_layout))?;
            let pr = PushRange { stages: STAGE_COMPUTE, offset: 0, size: push.max(4) };
            let li = LayoutInfo { s_type: 30, p_next: null(), flags: 0, ns: 1, s: &set_layout, np: (push > 0) as u32, p: &pr };
            let mut layout = 0;
            ok((self.f.vkCreatePipelineLayout)(self.dev, &li, null(), &mut layout))?;
            let pi = PipelineInfo {
                s_type: 29,
                p_next: null(),
                flags: 0,
                stage: StageInfo { s_type: 18, p_next: null(), flags: 0, stage: STAGE_COMPUTE, module, name: c"main".as_ptr(), spec: null() },
                layout,
                base: 0,
                base_i: -1,
            };
            let mut pipeline = 0;
            ok((self.f.vkCreateComputePipelines)(self.dev, 0, 1, &pi, null(), &mut pipeline))?;
            Ok(Pipe { pipeline, layout, set_layout, nbind })
        }
    }

    /// A descriptor set for `p` with these buffers at bindings 0, 1, ...
    pub fn set(&self, p: &Pipe, bufs: &[&Buf]) -> u64 {
        assert_eq!(bufs.len() as u32, p.nbind);
        unsafe {
            let ai = SetAllocInfo { s_type: 34, p_next: null(), pool: self.desc_pool, n: 1, l: &p.set_layout };
            let mut set = 0;
            check((self.f.vkAllocateDescriptorSets)(self.dev, &ai, &mut set), "vkAllocateDescriptorSets");
            let infos: Vec<DescBuf> = bufs.iter().map(|b| DescBuf { buffer: b.buf, offset: 0, range: !0 }).collect();
            let w: Vec<WriteSet> = (0..bufs.len())
                .map(|i| WriteSet { s_type: 35, p_next: null(), set, binding: i as u32, elem: 0, n: 1, kind: STORAGE_BUFFER, img: null(), buf: &infos[i], tex: null() })
                .collect();
            (self.f.vkUpdateDescriptorSets)(self.dev, w.len() as u32, w.as_ptr(), 0, null());
            set
        }
    }

    pub fn cmd(&self) -> Cmd {
        unsafe {
            let ai = CmdAllocInfo { s_type: 40, p_next: null(), pool: self.cmd_pool, level: 0, n: 1 };
            let mut cb = null_mut();
            check((self.f.vkAllocateCommandBuffers)(self.dev, &ai, &mut cb), "vkAllocateCommandBuffers");
            Cmd { cb }
        }
    }

    /// Start recording (the buffer may be submitted many times).
    pub fn begin(&self, c: &Cmd) {
        let bi = BeginInfo { s_type: 42, p_next: null(), flags: 0, inh: null() };
        unsafe {
            check((self.f.vkBeginCommandBuffer)(c.cb, &bi), "vkBeginCommandBuffer");
            // Host writes before the first dispatch; queries reset.
            let b = Barrier { s_type: 46, p_next: null(), src: ACCESS_HOST_WRITE, dst: ACCESS_SHADER_READ };
            (self.f.vkCmdPipelineBarrier)(c.cb, PIPE_HOST, PIPE_COMPUTE, 0, 1, &b, 0, null(), 0, null());
            (self.f.vkCmdResetQueryPool)(c.cb, self.query_pool, 0, 64);
        }
    }

    pub fn dispatch(&self, c: &Cmd, p: &Pipe, set: u64, push: &[u32], groups: (u32, u32, u32)) {
        unsafe {
            (self.f.vkCmdBindPipeline)(c.cb, BIND_COMPUTE, p.pipeline);
            (self.f.vkCmdBindDescriptorSets)(c.cb, BIND_COMPUTE, p.layout, 0, 1, &set, 0, null());
            if !push.is_empty() {
                (self.f.vkCmdPushConstants)(c.cb, p.layout, STAGE_COMPUTE, 0, (push.len() * 4) as u32, push.as_ptr() as *const c_void);
            }
            (self.f.vkCmdDispatch)(c.cb, groups.0, groups.1, groups.2);
        }
    }

    /// Later dispatches see earlier ones' writes: a global memory barrier
    /// (GPU_BENCH_BARRIER=exec: an execution dependency only, for comparison).
    pub fn barrier(&self, c: &Cmd) {
        let b = Barrier { s_type: 46, p_next: null(), src: ACCESS_SHADER_WRITE, dst: ACCESS_SHADER_READ | ACCESS_SHADER_WRITE };
        let n = if self.exec_barriers { 0 } else { 1 };
        unsafe { (self.f.vkCmdPipelineBarrier)(c.cb, PIPE_COMPUTE, PIPE_COMPUTE, 0, n, &b, 0, null(), 0, null()) };
    }

    /// Timestamp `i` (0..64): at the top of the pipe when `top`, else after all earlier work.
    pub fn stamp(&self, c: &Cmd, i: u32, top: bool) {
        unsafe { (self.f.vkCmdWriteTimestamp)(c.cb, if top { PIPE_TOP } else { PIPE_BOTTOM }, self.query_pool, i) };
    }

    pub fn end(&self, c: &Cmd) {
        let b = Barrier { s_type: 46, p_next: null(), src: ACCESS_SHADER_WRITE, dst: ACCESS_HOST_READ };
        unsafe {
            (self.f.vkCmdPipelineBarrier)(c.cb, PIPE_COMPUTE, PIPE_HOST, 0, 1, &b, 0, null(), 0, null());
            check((self.f.vkEndCommandBuffer)(c.cb), "vkEndCommandBuffer");
        }
    }

    /// Submit and wait on the fence; or, with `poll`, spin on its status.
    pub fn run(&self, c: &Cmd, poll: bool) {
        let si = SubmitInfo { s_type: 4, p_next: null(), nw: 0, w: null(), ws: null(), nc: 1, c: &c.cb, ns: 0, s: null() };
        unsafe {
            check((self.f.vkResetFences)(self.dev, 1, &self.fence), "vkResetFences");
            check((self.f.vkQueueSubmit)(self.queue, 1, &si, self.fence), "vkQueueSubmit");
            if poll {
                loop {
                    match (self.f.vkGetFenceStatus)(self.dev, self.fence) {
                        0 => break,
                        1 => std::hint::spin_loop(),
                        r => fail(&format!("vkGetFenceStatus: {r}")),
                    }
                }
            } else {
                check((self.f.vkWaitForFences)(self.dev, 1, &self.fence, 1, 60_000_000_000), "vkWaitForFences");
            }
        }
    }

    /// Timestamps 0..n of the last run, in nanoseconds from the first (NaN for
    /// one before the first: seen in the guest, where the pair is not always ordered).
    pub fn stamps(&self, n: u32) -> Vec<f64> {
        let mut v = vec![0u64; n as usize];
        unsafe {
            check((self.f.vkGetQueryPoolResults)(self.dev, self.query_pool, 0, n, n as usize * 8, v.as_mut_ptr() as *mut c_void, 8, 1 | 2), "vkGetQueryPoolResults");
        }
        v.iter().map(|&t| if t >= v[0] { (t - v[0]) as f64 * self.ts_period } else { f64::NAN }).collect()
    }
}
