//! gpu-probe: GPU phase 0. Lists the Vulkan physical
//! devices the guest sees and runs one compute shader (c[i] = a[i] + b[i]
//! over f32 arrays), checking every element bit for bit against the CPU.
//!
//! Raw FFI: libvulkan.so.1 is opened with dlopen at run time and every entry
//! point comes from vkGetInstanceProcAddr, so the binary needs no Vulkan at
//! build time. It must be a dynamically linked musl executable (a static
//! musl binary cannot dlopen); experiments/gpu-probe/build.sh builds it.
//!
//! Exit status: 0 the shader ran and every element matched, 1 a Vulkan step
//! failed or a result differed, 2 no Vulkan loader or no physical device.
//!
//! `gpu-probe --blob SIZE...` instead tests the step below Vulkan: host
//! mapping of Venus blobs of the given sizes (src/blob.rs).

mod blob;

use std::ffi::{c_char, c_void, CStr};
use std::ptr::{null, null_mut};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Vulkan types (64-bit layout). Dispatchable handles are pointers,
// non-dispatchable ones u64.

type VkResult = i32;
type Handle = *mut c_void;
type PfnVoid = unsafe extern "C" fn();

const VK_SUCCESS: i32 = 0;

const ST_APPLICATION_INFO: u32 = 0;
const ST_INSTANCE_CREATE_INFO: u32 = 1;
const ST_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const ST_DEVICE_CREATE_INFO: u32 = 3;
const ST_SUBMIT_INFO: u32 = 4;
const ST_MEMORY_ALLOCATE_INFO: u32 = 5;
const ST_FENCE_CREATE_INFO: u32 = 8;
const ST_BUFFER_CREATE_INFO: u32 = 12;
const ST_SHADER_MODULE_CREATE_INFO: u32 = 16;
const ST_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const ST_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const ST_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const ST_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const ST_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const ST_WRITE_DESCRIPTOR_SET: u32 = 35;
const ST_COMMAND_POOL_CREATE_INFO: u32 = 39;
const ST_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const ST_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const ST_MEMORY_BARRIER: u32 = 46;
const ST_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: u32 = 1000094000;
const ST_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1000059001;
const ST_PHYSICAL_DEVICE_DRIVER_PROPERTIES: u32 = 1000196000;

const QUEUE_GRAPHICS: u32 = 0x1;
const QUEUE_COMPUTE: u32 = 0x2;
const QUEUE_TRANSFER: u32 = 0x4;

const MEM_DEVICE_LOCAL: u32 = 0x1;
const MEM_HOST_VISIBLE: u32 = 0x2;
const MEM_HOST_COHERENT: u32 = 0x4;
const MEM_HOST_CACHED: u32 = 0x8;
const HEAP_DEVICE_LOCAL: u32 = 0x1;

const BUFFER_USAGE_STORAGE: u32 = 0x20;
const DESCRIPTOR_STORAGE_BUFFER: u32 = 7;
const STAGE_COMPUTE: u32 = 0x20;
const BIND_POINT_COMPUTE: u32 = 1;
const PIPELINE_STAGE_COMPUTE_SHADER: u32 = 0x800;
const PIPELINE_STAGE_HOST: u32 = 0x4000;
const ACCESS_SHADER_WRITE: u32 = 0x40;
const ACCESS_HOST_READ: u32 = 0x2000;
const WHOLE_SIZE: u64 = !0;

#[repr(C)]
struct ApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    app_name: *const c_char,
    app_version: u32,
    engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct InstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    app_info: *const ApplicationInfo,
    layer_count: u32,
    layers: *const *const c_char,
    ext_count: u32,
    exts: *const *const c_char,
}

/// VkPhysicalDeviceProperties as bytes: the fields read are at fixed
/// offsets (apiVersion 0, driverVersion 4, vendorID 8, deviceID 12,
/// deviceType 16, deviceName 20..276; limits from 296). 1024 bytes is more
/// than its real size (824).
#[repr(C, align(8))]
struct RawProps([u8; 1024]);

impl RawProps {
    fn u32_at(&self, off: usize) -> u32 {
        u32::from_le_bytes(self.0[off..off + 4].try_into().unwrap())
    }
    fn name(&self) -> String {
        cstr_bytes(&self.0[20..276])
    }
}

#[repr(C)]
struct Properties2 {
    s_type: u32,
    p_next: *mut c_void,
    props: RawProps,
}

#[repr(C)]
struct DriverProperties {
    s_type: u32,
    p_next: *mut c_void,
    driver_id: u32,
    driver_name: [u8; 256],
    driver_info: [u8; 256],
    conformance: [u8; 4],
}

#[repr(C)]
struct SubgroupProperties {
    s_type: u32,
    p_next: *mut c_void,
    subgroup_size: u32,
    supported_stages: u32,
    supported_ops: u32,
    quad_ops_all_stages: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MemoryType {
    flags: u32,
    heap: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MemoryHeap {
    size: u64,
    flags: u32,
}

#[repr(C)]
struct MemoryProperties {
    type_count: u32,
    types: [MemoryType; 32],
    heap_count: u32,
    heaps: [MemoryHeap; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct QueueFamily {
    flags: u32,
    count: u32,
    timestamp_bits: u32,
    granularity: [u32; 3],
}

#[repr(C)]
struct ExtensionProperties {
    name: [u8; 256],
    spec_version: u32,
}

#[repr(C)]
struct DeviceQueueCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    family: u32,
    count: u32,
    priorities: *const f32,
}

#[repr(C)]
struct DeviceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_info_count: u32,
    queue_infos: *const DeviceQueueCreateInfo,
    layer_count: u32,
    layers: *const *const c_char,
    ext_count: u32,
    exts: *const *const c_char,
    features: *const c_void,
}

#[repr(C)]
struct BufferCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    size: u64,
    usage: u32,
    sharing: u32,
    family_count: u32,
    families: *const u32,
}

#[repr(C)]
#[derive(Default)]
struct MemoryRequirements {
    size: u64,
    alignment: u64,
    type_bits: u32,
}

#[repr(C)]
struct MemoryAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    size: u64,
    type_index: u32,
}

#[repr(C)]
struct ShaderModuleCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    code_size: usize,
    code: *const u32,
}

#[repr(C)]
struct DescriptorSetLayoutBinding {
    binding: u32,
    kind: u32,
    count: u32,
    stages: u32,
    samplers: *const c_void,
}

#[repr(C)]
struct DescriptorSetLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    binding_count: u32,
    bindings: *const DescriptorSetLayoutBinding,
}

#[repr(C)]
struct PipelineLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    set_layout_count: u32,
    set_layouts: *const u64,
    push_range_count: u32,
    push_ranges: *const c_void,
}

#[repr(C)]
struct PipelineShaderStageCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: u32,
    module: u64,
    name: *const c_char,
    specialization: *const c_void,
}

#[repr(C)]
struct ComputePipelineCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: PipelineShaderStageCreateInfo,
    layout: u64,
    base: u64,
    base_index: i32,
}

#[repr(C)]
struct DescriptorPoolSize {
    kind: u32,
    count: u32,
}

#[repr(C)]
struct DescriptorPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    max_sets: u32,
    size_count: u32,
    sizes: *const DescriptorPoolSize,
}

#[repr(C)]
struct DescriptorSetAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    pool: u64,
    count: u32,
    layouts: *const u64,
}

#[repr(C)]
struct DescriptorBufferInfo {
    buffer: u64,
    offset: u64,
    range: u64,
}

#[repr(C)]
struct WriteDescriptorSet {
    s_type: u32,
    p_next: *const c_void,
    set: u64,
    binding: u32,
    array_element: u32,
    count: u32,
    kind: u32,
    image_info: *const c_void,
    buffer_info: *const DescriptorBufferInfo,
    texel_views: *const c_void,
}

#[repr(C)]
struct CommandPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    family: u32,
}

#[repr(C)]
struct CommandBufferAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    pool: u64,
    level: u32,
    count: u32,
}

#[repr(C)]
struct CommandBufferBeginInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    inheritance: *const c_void,
}

#[repr(C)]
struct MemoryBarrier {
    s_type: u32,
    p_next: *const c_void,
    src: u32,
    dst: u32,
}

#[repr(C)]
struct SubmitInfo {
    s_type: u32,
    p_next: *const c_void,
    wait_count: u32,
    waits: *const u64,
    wait_stages: *const u32,
    cmd_count: u32,
    cmds: *const Handle,
    signal_count: u32,
    signals: *const u64,
}

#[repr(C)]
struct FenceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
}

// ---------------------------------------------------------------------------
// The shader, hand-assembled SPIR-V 1.0 (Vulkan 1.0), equivalent to
//
//   #version 450
//   layout(local_size_x = 64) in;
//   layout(set = 0, binding = 0) buffer A { float a[]; };
//   layout(set = 0, binding = 1) buffer B { float b[]; };
//   layout(set = 0, binding = 2) buffer C { float c[]; };
//   void main() { uint i = gl_GlobalInvocationID.x; c[i] = a[i] + b[i]; }
//
// No bounds check: the host dispatches exactly N / 64 groups. Storage
// buffers in the SPIR-V 1.0 way (Uniform storage class, BufferBlock).
// Ids: 1 void, 2 fn type, 3 uint, 4 float, 5 uvec3, 6 *Input uvec3,
// 7 gl_GlobalInvocationID, 8 float[], 9 struct{float[]}, 10 *Uniform struct,
// 11-13 a b c, 14 *Uniform float, 15 uint 0, 16 *Input uint, 17 main,
// 18 label, 19-26 the body.

const fn op(words: u32, opcode: u32) -> u32 {
    (words << 16) | opcode
}

const SPIRV_ADD: &[u32] = &[
    0x0723_0203, 0x0001_0000, 0, 27, 0, // magic, version 1.0, generator, bound, schema
    op(2, 17), 1,                                   // OpCapability Shader
    op(3, 14), 0, 1,                                // OpMemoryModel Logical GLSL450
    op(6, 15), 5, 17, 0x6E69_616D, 0, 7,            // OpEntryPoint GLCompute %17 "main" %7
    op(6, 16), 17, 17, 64, 1, 1,                    // OpExecutionMode %17 LocalSize 64 1 1
    op(4, 71), 7, 11, 28,                           // OpDecorate %7 BuiltIn GlobalInvocationId
    op(4, 71), 8, 6, 4,                             // OpDecorate %8 ArrayStride 4
    op(5, 72), 9, 0, 35, 0,                         // OpMemberDecorate %9 0 Offset 0
    op(3, 71), 9, 3,                                // OpDecorate %9 BufferBlock
    op(4, 71), 11, 34, 0,                           // OpDecorate %11 DescriptorSet 0
    op(4, 71), 11, 33, 0,                           // OpDecorate %11 Binding 0
    op(4, 71), 12, 34, 0,                           // OpDecorate %12 DescriptorSet 0
    op(4, 71), 12, 33, 1,                           // OpDecorate %12 Binding 1
    op(4, 71), 13, 34, 0,                           // OpDecorate %13 DescriptorSet 0
    op(4, 71), 13, 33, 2,                           // OpDecorate %13 Binding 2
    op(2, 19), 1,                                   // %1 = OpTypeVoid
    op(3, 33), 2, 1,                                // %2 = OpTypeFunction %1
    op(4, 21), 3, 32, 0,                            // %3 = OpTypeInt 32 0
    op(3, 22), 4, 32,                               // %4 = OpTypeFloat 32
    op(4, 23), 5, 3, 3,                             // %5 = OpTypeVector %3 3
    op(4, 32), 6, 1, 5,                             // %6 = OpTypePointer Input %5
    op(4, 59), 6, 7, 1,                             // %7 = OpVariable %6 Input
    op(3, 29), 8, 4,                                // %8 = OpTypeRuntimeArray %4
    op(3, 30), 9, 8,                                // %9 = OpTypeStruct %8
    op(4, 32), 10, 2, 9,                            // %10 = OpTypePointer Uniform %9
    op(4, 59), 10, 11, 2,                           // %11 = OpVariable %10 Uniform
    op(4, 59), 10, 12, 2,                           // %12 = OpVariable %10 Uniform
    op(4, 59), 10, 13, 2,                           // %13 = OpVariable %10 Uniform
    op(4, 32), 14, 2, 4,                            // %14 = OpTypePointer Uniform %4
    op(4, 43), 3, 15, 0,                            // %15 = OpConstant %3 0
    op(4, 32), 16, 1, 3,                            // %16 = OpTypePointer Input %3
    op(5, 54), 1, 17, 0, 2,                         // %17 = OpFunction %1 None %2
    op(2, 248), 18,                                 // %18 = OpLabel
    op(5, 65), 16, 19, 7, 15,                       // %19 = OpAccessChain %16 %7 %15
    op(4, 61), 3, 20, 19,                           // %20 = OpLoad %3 %19
    op(6, 65), 14, 21, 11, 15, 20,                  // %21 = OpAccessChain %14 %11 %15 %20
    op(4, 61), 4, 22, 21,                           // %22 = OpLoad %4 %21
    op(6, 65), 14, 23, 12, 15, 20,                  // %23 = OpAccessChain %14 %12 %15 %20
    op(4, 61), 4, 24, 23,                           // %24 = OpLoad %4 %23
    op(5, 129), 4, 25, 22, 24,                      // %25 = OpFAdd %4 %22 %24
    op(6, 65), 14, 26, 13, 15, 20,                  // %26 = OpAccessChain %14 %13 %15 %20
    op(3, 62), 26, 25,                              // OpStore %26 %25
    op(1, 253),                                     // OpReturn
    op(1, 56),                                      // OpFunctionEnd
];

// The SPIR-V's own consistency: every instruction's word count adds up to
// the array's length (a miscounted word would shift everything after it).
const _: () = {
    let mut i = 5;
    while i < SPIRV_ADD.len() {
        let n = (SPIRV_ADD[i] >> 16) as usize;
        assert!(n > 0);
        i += n;
    }
    assert!(i == SPIRV_ADD.len());
};

// 4096 f32 = 16 KiB per buffer: a multiple of the Mac's 16 KiB page, which the host
// needs for every guest-mappable allocation (src/blob.rs tests that).
const N: usize = 4096;
const LOCAL_SIZE: usize = 64;

// ---------------------------------------------------------------------------
// The loader.

extern "C" {
    fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: i32 = 2;

type GetInstanceProcAddr = unsafe extern "C" fn(Handle, *const c_char) -> Option<PfnVoid>;

struct Vk {
    gipa: GetInstanceProcAddr,
    instance: Handle,
}

impl Vk {
    /// An entry point by name (NUL-terminated), as a function pointer of type F.
    unsafe fn get<F: Copy>(&self, name: &str) -> F {
        assert!(name.ends_with('\0'));
        assert_eq!(std::mem::size_of::<F>(), std::mem::size_of::<PfnVoid>());
        match (self.gipa)(self.instance, name.as_ptr() as *const c_char) {
            Some(f) => std::mem::transmute_copy(&f),
            None => fail(&format!("no entry point {}", name.trim_end_matches('\0'))),
        }
    }
}

fn fail(what: &str) -> ! {
    println!("FAIL: {what}");
    std::process::exit(1)
}

fn check(r: VkResult, what: &str) {
    if r != VK_SUCCESS {
        fail(&format!("{what}: VkResult {r} ({})", result_name(r)));
    }
}

fn result_name(r: VkResult) -> &'static str {
    match r {
        0 => "VK_SUCCESS",
        1 => "VK_NOT_READY",
        2 => "VK_TIMEOUT",
        5 => "VK_INCOMPLETE",
        -1 => "VK_ERROR_OUT_OF_HOST_MEMORY",
        -2 => "VK_ERROR_OUT_OF_DEVICE_MEMORY",
        -3 => "VK_ERROR_INITIALIZATION_FAILED",
        -4 => "VK_ERROR_DEVICE_LOST",
        -5 => "VK_ERROR_MEMORY_MAP_FAILED",
        -6 => "VK_ERROR_LAYER_NOT_PRESENT",
        -7 => "VK_ERROR_EXTENSION_NOT_PRESENT",
        -8 => "VK_ERROR_FEATURE_NOT_PRESENT",
        -9 => "VK_ERROR_INCOMPATIBLE_DRIVER",
        -13 => "VK_ERROR_UNKNOWN",
        _ => "?",
    }
}

fn cstr_bytes(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).into_owned()
}

fn version(v: u32) -> String {
    format!("{}.{}.{}", (v >> 22) & 0x7f, (v >> 12) & 0x3ff, v & 0xfff)
}

fn mib(bytes: u64) -> String {
    format!("{:.0} MiB", bytes as f64 / (1024.0 * 1024.0))
}

fn ms(t: Instant) -> String {
    format!("{:.1} ms", t.elapsed().as_secs_f64() * 1e3)
}

fn mem_flags(f: u32) -> String {
    let mut s = Vec::new();
    if f & MEM_DEVICE_LOCAL != 0 { s.push("DEVICE_LOCAL"); }
    if f & MEM_HOST_VISIBLE != 0 { s.push("HOST_VISIBLE"); }
    if f & MEM_HOST_COHERENT != 0 { s.push("HOST_COHERENT"); }
    if f & MEM_HOST_CACHED != 0 { s.push("HOST_CACHED"); }
    if f & !0xf != 0 { s.push("other"); }
    if s.is_empty() { "-".into() } else { s.join("|") }
}

fn queue_flags(f: u32) -> String {
    let mut s = Vec::new();
    if f & QUEUE_GRAPHICS != 0 { s.push("GRAPHICS"); }
    if f & QUEUE_COMPUTE != 0 { s.push("COMPUTE"); }
    if f & QUEUE_TRANSFER != 0 { s.push("TRANSFER"); }
    if f & !0x7 != 0 { s.push("other"); }
    s.join("|")
}

fn device_type(t: u32) -> &'static str {
    match t {
        1 => "integrated GPU",
        2 => "discrete GPU",
        3 => "virtual GPU",
        4 => "CPU",
        _ => "other",
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--blob") {
        let sizes: Vec<u64> = args[2..]
            .iter()
            .map(|a| match a.strip_prefix("0x") {
                Some(h) => u64::from_str_radix(h, 16),
                None => a.parse(),
            })
            .collect::<Result<_, _>>()
            .unwrap_or_else(|_| fail("--blob wants sizes in bytes (decimal or 0x hex)"));
        std::process::exit(blob::run(&sizes));
    }
    let t_all = Instant::now();
    println!("gpu-probe: Vulkan through Venus, phase 0");
    match std::fs::read_dir("/dev/dri") {
        Ok(d) => {
            let mut names: Vec<String> = d.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
            names.sort();
            println!("/dev/dri: {}", names.join(" "));
        }
        Err(e) => println!("/dev/dri: {e} (no virtio-gpu device?)"),
    }

    unsafe { run(t_all) }
}

unsafe fn run(t_all: Instant) {
    // Loader and instance.
    let t = Instant::now();
    let lib = dlopen(c"libvulkan.so.1".as_ptr(), RTLD_NOW);
    if lib.is_null() {
        println!("FAIL: dlopen libvulkan.so.1: {}", CStr::from_ptr(dlerror()).to_string_lossy());
        std::process::exit(2);
    }
    let sym = dlsym(lib, c"vkGetInstanceProcAddr".as_ptr());
    if sym.is_null() {
        println!("FAIL: no vkGetInstanceProcAddr in libvulkan.so.1");
        std::process::exit(2);
    }
    let mut vk = Vk { gipa: std::mem::transmute::<*mut c_void, GetInstanceProcAddr>(sym), instance: null_mut() };

    let enumerate_version: Option<unsafe extern "C" fn(*mut u32) -> VkResult> =
        (vk.gipa)(null_mut(), c"vkEnumerateInstanceVersion".as_ptr()).map(|f| std::mem::transmute(f));
    let mut loader_version = 1 << 22;
    if let Some(f) = enumerate_version {
        check(f(&mut loader_version), "vkEnumerateInstanceVersion");
    }
    println!("loader: Vulkan {}", version(loader_version));

    let create_instance: unsafe extern "C" fn(*const InstanceCreateInfo, *const c_void, *mut Handle) -> VkResult =
        vk.get("vkCreateInstance\0");
    let app = ApplicationInfo {
        s_type: ST_APPLICATION_INFO,
        p_next: null(),
        app_name: c"airt-gpu-probe".as_ptr(),
        app_version: 0,
        engine_name: c"airt".as_ptr(),
        engine_version: 0,
        api_version: (1 << 22) | (1 << 12), // 1.1: properties2 is core
    };
    let ici = InstanceCreateInfo {
        s_type: ST_INSTANCE_CREATE_INFO,
        p_next: null(),
        flags: 0,
        app_info: &app,
        layer_count: 0,
        layers: null(),
        ext_count: 0,
        exts: null(),
    };
    let mut instance: Handle = null_mut();
    check(create_instance(&ici, null(), &mut instance), "vkCreateInstance");
    vk.instance = instance;
    println!("instance: created in {}", ms(t));

    // Physical devices.
    let enumerate_devices: unsafe extern "C" fn(Handle, *mut u32, *mut Handle) -> VkResult =
        vk.get("vkEnumeratePhysicalDevices\0");
    let mut count = 0u32;
    let r = enumerate_devices(instance, &mut count, null_mut());
    if r != VK_SUCCESS {
        // The loader's answer when no driver finds a device.
        println!("FAIL: vkEnumeratePhysicalDevices: VkResult {r} ({}): no Vulkan device", result_name(r));
        std::process::exit(2);
    }
    let mut pdevs = vec![null_mut(); count as usize];
    check(enumerate_devices(instance, &mut count, pdevs.as_mut_ptr()), "vkEnumeratePhysicalDevices");
    pdevs.truncate(count as usize);
    println!("physical devices: {count}");
    if count == 0 {
        println!("FAIL: no Vulkan physical device");
        std::process::exit(2);
    }

    let get_props2: unsafe extern "C" fn(Handle, *mut Properties2) = vk.get("vkGetPhysicalDeviceProperties2\0");
    let get_mem: unsafe extern "C" fn(Handle, *mut MemoryProperties) = vk.get("vkGetPhysicalDeviceMemoryProperties\0");
    let get_queues: unsafe extern "C" fn(Handle, *mut u32, *mut QueueFamily) =
        vk.get("vkGetPhysicalDeviceQueueFamilyProperties\0");
    let get_features: unsafe extern "C" fn(Handle, *mut [u32; 64]) = vk.get("vkGetPhysicalDeviceFeatures\0");
    let enumerate_dev_exts: unsafe extern "C" fn(Handle, *const c_char, *mut u32, *mut ExtensionProperties) -> VkResult =
        vk.get("vkEnumerateDeviceExtensionProperties\0");

    // The device to run on: the first one with a compute queue.
    let mut chosen: Option<(usize, u32)> = None;
    for (i, &pd) in pdevs.iter().enumerate() {
        let mut sub = SubgroupProperties {
            s_type: ST_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
            p_next: null_mut(),
            subgroup_size: 0,
            supported_stages: 0,
            supported_ops: 0,
            quad_ops_all_stages: 0,
        };
        let mut drv = DriverProperties {
            s_type: ST_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
            p_next: &mut sub as *mut _ as *mut c_void,
            driver_id: 0,
            driver_name: [0; 256],
            driver_info: [0; 256],
            conformance: [0; 4],
        };
        let mut p2 = Properties2 {
            s_type: ST_PHYSICAL_DEVICE_PROPERTIES_2,
            p_next: &mut drv as *mut _ as *mut c_void,
            props: RawProps([0; 1024]),
        };
        get_props2(pd, &mut p2);
        let p = &p2.props;
        println!("device {i}: {}", p.name());
        println!("  type          : {}", device_type(p.u32_at(16)));
        println!("  api version   : {}", version(p.u32_at(0)));
        println!("  driver version: {:#x}", p.u32_at(4));
        println!("  vendor/device : {:#06x} / {:#06x}", p.u32_at(8), p.u32_at(12));
        println!(
            "  driver        : {} ({}), id {}, conformance {}",
            cstr_bytes(&drv.driver_name),
            cstr_bytes(&drv.driver_info),
            drv.driver_id,
            drv.conformance.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(".")
        );
        // VkPhysicalDeviceLimits starts at offset 296 of the properties.
        let lim = |off: usize| p.u32_at(296 + off);
        println!(
            "  limits        : maxStorageBufferRange {}, maxComputeSharedMemorySize {}, maxComputeWorkGroupInvocations {}, maxComputeWorkGroupSize {}x{}x{}, maxComputeWorkGroupCount {}x{}x{}",
            lim(28), lim(216), lim(232), lim(236), lim(240), lim(244), lim(220), lim(224), lim(228)
        );
        println!(
            "  subgroups     : size {}, stages {:#x}, operations {:#x}",
            sub.subgroup_size, sub.supported_stages, sub.supported_ops
        );
        let mut feats = [0u32; 64];
        get_features(pd, &mut feats);
        println!(
            "  features      : shaderFloat64 {}, shaderInt64 {}, shaderInt16 {}",
            feats[39], feats[40], feats[41]
        );

        let mut mem: MemoryProperties = std::mem::zeroed();
        get_mem(pd, &mut mem);
        for h in 0..mem.heap_count as usize {
            let heap = mem.heaps[h];
            let local = if heap.flags & HEAP_DEVICE_LOCAL != 0 { " DEVICE_LOCAL" } else { "" };
            println!("  memory heap {h} : {}{local}", mib(heap.size));
        }
        for t in 0..mem.type_count as usize {
            let ty = mem.types[t];
            println!("  memory type {t} : heap {}, {}", ty.heap, mem_flags(ty.flags));
        }

        let mut qn = 0u32;
        get_queues(pd, &mut qn, null_mut());
        let mut qf = vec![QueueFamily::default(); qn as usize];
        get_queues(pd, &mut qn, qf.as_mut_ptr());
        for (q, f) in qf.iter().enumerate().take(qn as usize) {
            println!("  queue family {q}: {} x{}, timestamp bits {}", queue_flags(f.flags), f.count, f.timestamp_bits);
            if chosen.is_none() && f.flags & QUEUE_COMPUTE != 0 {
                chosen = Some((i, q as u32));
            }
        }

        let mut en = 0u32;
        check(enumerate_dev_exts(pd, null(), &mut en, null_mut()), "vkEnumerateDeviceExtensionProperties");
        let mut exts: Vec<ExtensionProperties> = (0..en).map(|_| ExtensionProperties { name: [0; 256], spec_version: 0 }).collect();
        check(enumerate_dev_exts(pd, null(), &mut en, exts.as_mut_ptr()), "vkEnumerateDeviceExtensionProperties");
        let names: Vec<String> = exts.iter().take(en as usize).map(|e| cstr_bytes(&e.name)).collect();
        println!("  extensions    : {en}");
        for want in [
            "VK_KHR_shader_float16_int8",
            "VK_KHR_16bit_storage",
            "VK_KHR_8bit_storage",
            "VK_KHR_shader_integer_dot_product",
            "VK_EXT_subgroup_size_control",
            "VK_KHR_shader_float_controls",
            "VK_KHR_external_memory_fd",
            "VK_EXT_external_memory_dma_buf",
        ] {
            println!("    {want}: {}", if names.iter().any(|n| n == want) { "yes" } else { "no" });
        }
    }

    let Some((dev_index, family)) = chosen else {
        println!("FAIL: no device has a compute queue");
        std::process::exit(1);
    };
    let pd = pdevs[dev_index];
    println!("compute test on device {dev_index}, queue family {family}: c[i] = a[i] + b[i], {N} f32");

    // Logical device and queue.
    let t = Instant::now();
    let create_device: unsafe extern "C" fn(Handle, *const DeviceCreateInfo, *const c_void, *mut Handle) -> VkResult =
        vk.get("vkCreateDevice\0");
    let priority = 1.0f32;
    let qci = DeviceQueueCreateInfo {
        s_type: ST_DEVICE_QUEUE_CREATE_INFO,
        p_next: null(),
        flags: 0,
        family,
        count: 1,
        priorities: &priority,
    };
    let dci = DeviceCreateInfo {
        s_type: ST_DEVICE_CREATE_INFO,
        p_next: null(),
        flags: 0,
        queue_info_count: 1,
        queue_infos: &qci,
        layer_count: 0,
        layers: null(),
        ext_count: 0,
        exts: null(),
        features: null(),
    };
    let mut device: Handle = null_mut();
    check(create_device(pd, &dci, null(), &mut device), "vkCreateDevice");
    let get_queue: unsafe extern "C" fn(Handle, u32, u32, *mut Handle) = vk.get("vkGetDeviceQueue\0");
    let mut queue: Handle = null_mut();
    get_queue(device, family, 0, &mut queue);
    println!("device: created in {}", ms(t));

    // Three host-visible, coherent storage buffers.
    let t = Instant::now();
    let create_buffer: unsafe extern "C" fn(Handle, *const BufferCreateInfo, *const c_void, *mut u64) -> VkResult =
        vk.get("vkCreateBuffer\0");
    let buffer_reqs: unsafe extern "C" fn(Handle, u64, *mut MemoryRequirements) = vk.get("vkGetBufferMemoryRequirements\0");
    let allocate: unsafe extern "C" fn(Handle, *const MemoryAllocateInfo, *const c_void, *mut u64) -> VkResult =
        vk.get("vkAllocateMemory\0");
    let bind: unsafe extern "C" fn(Handle, u64, u64, u64) -> VkResult = vk.get("vkBindBufferMemory\0");
    let map: unsafe extern "C" fn(Handle, u64, u64, u64, u32, *mut *mut c_void) -> VkResult = vk.get("vkMapMemory\0");
    let mut mem_props: MemoryProperties = std::mem::zeroed();
    get_mem(pd, &mut mem_props);

    let bytes = (N * 4) as u64;
    let mut buffers = [0u64; 3];
    let mut ptrs = [null_mut::<f32>(); 3];
    let mut used_type = 0;
    for k in 0..3 {
        let bci = BufferCreateInfo {
            s_type: ST_BUFFER_CREATE_INFO,
            p_next: null(),
            flags: 0,
            size: bytes,
            usage: BUFFER_USAGE_STORAGE,
            sharing: 0,
            family_count: 0,
            families: null(),
        };
        check(create_buffer(device, &bci, null(), &mut buffers[k]), "vkCreateBuffer");
        let mut req = MemoryRequirements::default();
        buffer_reqs(device, buffers[k], &mut req);
        let want = MEM_HOST_VISIBLE | MEM_HOST_COHERENT;
        let Some(ti) = (0..mem_props.type_count).find(|&i| req.type_bits & (1 << i) != 0 && mem_props.types[i as usize].flags & want == want)
        else {
            fail("no HOST_VISIBLE|HOST_COHERENT memory type for a storage buffer");
        };
        used_type = ti;
        let mai = MemoryAllocateInfo { s_type: ST_MEMORY_ALLOCATE_INFO, p_next: null(), size: req.size, type_index: ti };
        let mut memory = 0u64;
        check(allocate(device, &mai, null(), &mut memory), "vkAllocateMemory");
        check(bind(device, buffers[k], memory, 0), "vkBindBufferMemory");
        let mut p: *mut c_void = null_mut();
        check(map(device, memory, 0, WHOLE_SIZE, 0, &mut p), "vkMapMemory");
        ptrs[k] = p as *mut f32;
    }
    println!(
        "buffers: 3 x {bytes} bytes, memory type {used_type} ({}), mapped, in {}",
        mem_flags(mem_props.types[used_type as usize].flags),
        ms(t)
    );

    // Inputs whose sums round (not just small integers), and the CPU's answer.
    let a: Vec<f32> = (0..N).map(|i| (i as f32) * 0.1 + 1.0 / 3.0).collect();
    let b: Vec<f32> = (0..N).map(|i| 1.0e3 / ((i as f32) + 7.0) - (i as f32) * 1.0e-3).collect();
    let want: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
    std::ptr::copy_nonoverlapping(a.as_ptr(), ptrs[0], N);
    std::ptr::copy_nonoverlapping(b.as_ptr(), ptrs[1], N);
    for i in 0..N {
        *ptrs[2].add(i) = f32::from_bits(0x7fc0_dead); // a NaN the shader must overwrite
    }

    // Shader, layouts, pipeline.
    let t = Instant::now();
    let create_shader: unsafe extern "C" fn(Handle, *const ShaderModuleCreateInfo, *const c_void, *mut u64) -> VkResult =
        vk.get("vkCreateShaderModule\0");
    let smci = ShaderModuleCreateInfo {
        s_type: ST_SHADER_MODULE_CREATE_INFO,
        p_next: null(),
        flags: 0,
        code_size: SPIRV_ADD.len() * 4,
        code: SPIRV_ADD.as_ptr(),
    };
    let mut module = 0u64;
    check(create_shader(device, &smci, null(), &mut module), "vkCreateShaderModule");

    let create_dsl: unsafe extern "C" fn(Handle, *const DescriptorSetLayoutCreateInfo, *const c_void, *mut u64) -> VkResult =
        vk.get("vkCreateDescriptorSetLayout\0");
    let bindings: Vec<DescriptorSetLayoutBinding> = (0..3)
        .map(|k| DescriptorSetLayoutBinding { binding: k, kind: DESCRIPTOR_STORAGE_BUFFER, count: 1, stages: STAGE_COMPUTE, samplers: null() })
        .collect();
    let dslci = DescriptorSetLayoutCreateInfo {
        s_type: ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        p_next: null(),
        flags: 0,
        binding_count: 3,
        bindings: bindings.as_ptr(),
    };
    let mut set_layout = 0u64;
    check(create_dsl(device, &dslci, null(), &mut set_layout), "vkCreateDescriptorSetLayout");

    let create_pl: unsafe extern "C" fn(Handle, *const PipelineLayoutCreateInfo, *const c_void, *mut u64) -> VkResult =
        vk.get("vkCreatePipelineLayout\0");
    let plci = PipelineLayoutCreateInfo {
        s_type: ST_PIPELINE_LAYOUT_CREATE_INFO,
        p_next: null(),
        flags: 0,
        set_layout_count: 1,
        set_layouts: &set_layout,
        push_range_count: 0,
        push_ranges: null(),
    };
    let mut layout = 0u64;
    check(create_pl(device, &plci, null(), &mut layout), "vkCreatePipelineLayout");

    let create_cp: unsafe extern "C" fn(Handle, u64, u32, *const ComputePipelineCreateInfo, *const c_void, *mut u64) -> VkResult =
        vk.get("vkCreateComputePipelines\0");
    let cpci = ComputePipelineCreateInfo {
        s_type: ST_COMPUTE_PIPELINE_CREATE_INFO,
        p_next: null(),
        flags: 0,
        stage: PipelineShaderStageCreateInfo {
            s_type: ST_PIPELINE_SHADER_STAGE_CREATE_INFO,
            p_next: null(),
            flags: 0,
            stage: STAGE_COMPUTE,
            module,
            name: c"main".as_ptr(),
            specialization: null(),
        },
        layout,
        base: 0,
        base_index: -1,
    };
    let mut pipeline = 0u64;
    check(create_cp(device, 0, 1, &cpci, null(), &mut pipeline), "vkCreateComputePipelines");
    println!("pipeline: created in {}", ms(t));

    // Descriptor set.
    let create_pool: unsafe extern "C" fn(Handle, *const DescriptorPoolCreateInfo, *const c_void, *mut u64) -> VkResult =
        vk.get("vkCreateDescriptorPool\0");
    let size = DescriptorPoolSize { kind: DESCRIPTOR_STORAGE_BUFFER, count: 3 };
    let dpci = DescriptorPoolCreateInfo {
        s_type: ST_DESCRIPTOR_POOL_CREATE_INFO,
        p_next: null(),
        flags: 0,
        max_sets: 1,
        size_count: 1,
        sizes: &size,
    };
    let mut pool = 0u64;
    check(create_pool(device, &dpci, null(), &mut pool), "vkCreateDescriptorPool");
    let alloc_sets: unsafe extern "C" fn(Handle, *const DescriptorSetAllocateInfo, *mut u64) -> VkResult =
        vk.get("vkAllocateDescriptorSets\0");
    let dsai = DescriptorSetAllocateInfo {
        s_type: ST_DESCRIPTOR_SET_ALLOCATE_INFO,
        p_next: null(),
        pool,
        count: 1,
        layouts: &set_layout,
    };
    let mut set = 0u64;
    check(alloc_sets(device, &dsai, &mut set), "vkAllocateDescriptorSets");
    let infos: Vec<DescriptorBufferInfo> =
        buffers.iter().map(|&b| DescriptorBufferInfo { buffer: b, offset: 0, range: WHOLE_SIZE }).collect();
    let writes: Vec<WriteDescriptorSet> = (0..3)
        .map(|k| WriteDescriptorSet {
            s_type: ST_WRITE_DESCRIPTOR_SET,
            p_next: null(),
            set,
            binding: k as u32,
            array_element: 0,
            count: 1,
            kind: DESCRIPTOR_STORAGE_BUFFER,
            image_info: null(),
            buffer_info: &infos[k],
            texel_views: null(),
        })
        .collect();
    let update_sets: unsafe extern "C" fn(Handle, u32, *const WriteDescriptorSet, u32, *const c_void) =
        vk.get("vkUpdateDescriptorSets\0");
    update_sets(device, 3, writes.as_ptr(), 0, null());

    // Command buffer: bind, dispatch, make the writes visible to the host.
    let create_cmd_pool: unsafe extern "C" fn(Handle, *const CommandPoolCreateInfo, *const c_void, *mut u64) -> VkResult =
        vk.get("vkCreateCommandPool\0");
    let cpi = CommandPoolCreateInfo { s_type: ST_COMMAND_POOL_CREATE_INFO, p_next: null(), flags: 0, family };
    let mut cmd_pool = 0u64;
    check(create_cmd_pool(device, &cpi, null(), &mut cmd_pool), "vkCreateCommandPool");
    let alloc_cmds: unsafe extern "C" fn(Handle, *const CommandBufferAllocateInfo, *mut Handle) -> VkResult =
        vk.get("vkAllocateCommandBuffers\0");
    let cbai = CommandBufferAllocateInfo {
        s_type: ST_COMMAND_BUFFER_ALLOCATE_INFO,
        p_next: null(),
        pool: cmd_pool,
        level: 0,
        count: 1,
    };
    let mut cmd: Handle = null_mut();
    check(alloc_cmds(device, &cbai, &mut cmd), "vkAllocateCommandBuffers");

    let begin: unsafe extern "C" fn(Handle, *const CommandBufferBeginInfo) -> VkResult = vk.get("vkBeginCommandBuffer\0");
    let bind_pipeline: unsafe extern "C" fn(Handle, u32, u64) = vk.get("vkCmdBindPipeline\0");
    let bind_sets: unsafe extern "C" fn(Handle, u32, u64, u32, u32, *const u64, u32, *const u32) =
        vk.get("vkCmdBindDescriptorSets\0");
    let dispatch: unsafe extern "C" fn(Handle, u32, u32, u32) = vk.get("vkCmdDispatch\0");
    let barrier: unsafe extern "C" fn(Handle, u32, u32, u32, u32, *const MemoryBarrier, u32, *const c_void, u32, *const c_void) =
        vk.get("vkCmdPipelineBarrier\0");
    let end: unsafe extern "C" fn(Handle) -> VkResult = vk.get("vkEndCommandBuffer\0");

    let cbbi = CommandBufferBeginInfo { s_type: ST_COMMAND_BUFFER_BEGIN_INFO, p_next: null(), flags: 1, inheritance: null() };
    check(begin(cmd, &cbbi), "vkBeginCommandBuffer");
    bind_pipeline(cmd, BIND_POINT_COMPUTE, pipeline);
    bind_sets(cmd, BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, null());
    dispatch(cmd, (N / LOCAL_SIZE) as u32, 1, 1);
    let mb = MemoryBarrier { s_type: ST_MEMORY_BARRIER, p_next: null(), src: ACCESS_SHADER_WRITE, dst: ACCESS_HOST_READ };
    barrier(cmd, PIPELINE_STAGE_COMPUTE_SHADER, PIPELINE_STAGE_HOST, 0, 1, &mb, 0, null(), 0, null());
    check(end(cmd), "vkEndCommandBuffer");

    // Submit and wait.
    let create_fence: unsafe extern "C" fn(Handle, *const FenceCreateInfo, *const c_void, *mut u64) -> VkResult =
        vk.get("vkCreateFence\0");
    let fci = FenceCreateInfo { s_type: ST_FENCE_CREATE_INFO, p_next: null(), flags: 0 };
    let mut fence = 0u64;
    check(create_fence(device, &fci, null(), &mut fence), "vkCreateFence");
    let submit: unsafe extern "C" fn(Handle, u32, *const SubmitInfo, u64) -> VkResult = vk.get("vkQueueSubmit\0");
    let wait: unsafe extern "C" fn(Handle, u32, *const u64, u32, u64) -> VkResult = vk.get("vkWaitForFences\0");
    let si = SubmitInfo {
        s_type: ST_SUBMIT_INFO,
        p_next: null(),
        wait_count: 0,
        waits: null(),
        wait_stages: null(),
        cmd_count: 1,
        cmds: &cmd,
        signal_count: 0,
        signals: null(),
    };
    let t = Instant::now();
    check(submit(queue, 1, &si, fence), "vkQueueSubmit");
    check(wait(device, 1, &fence, 1, 10_000_000_000), "vkWaitForFences (10 s)");
    println!("dispatch: {} groups of {LOCAL_SIZE}, submit + wait {}", N / LOCAL_SIZE, ms(t));

    // Every element, bit for bit.
    let got = std::slice::from_raw_parts(ptrs[2], N);
    let mut bad = 0;
    for i in 0..N {
        if got[i].to_bits() != want[i].to_bits() {
            if bad < 8 {
                println!(
                    "  c[{i}] = {} ({:#010x}), want {} ({:#010x})",
                    got[i], got[i].to_bits(), want[i], want[i].to_bits()
                );
            }
            bad += 1;
        }
    }
    println!("check: c[0] = {}, c[{}] = {}", got[0], N - 1, got[N - 1]);
    if bad != 0 {
        fail(&format!("{bad} of {N} elements differ from the CPU's a + b"));
    }

    let device_wait_idle: unsafe extern "C" fn(Handle) -> VkResult = vk.get("vkDeviceWaitIdle\0");
    check(device_wait_idle(device), "vkDeviceWaitIdle");
    let destroy_device: unsafe extern "C" fn(Handle, *const c_void) = vk.get("vkDestroyDevice\0");
    destroy_device(device, null());
    let destroy_instance: unsafe extern "C" fn(Handle, *const c_void) = vk.get("vkDestroyInstance\0");
    destroy_instance(instance, null());
    println!("PASS: all {N} elements of a + b match the CPU bit for bit (total {})", ms(t_all));
}
