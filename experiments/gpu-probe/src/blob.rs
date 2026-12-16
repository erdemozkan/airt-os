//! `gpu-probe --blob SIZE...`: Venus's first step below Vulkan, by hand.
//! Opens /dev/dri/renderD128, makes a Venus context (capset 4) and creates
//! host-visible blobs (HOST3D, blob id 0: shared memory the host allocates)
//! of the given sizes, keeping each one, so they sit one after another in the
//! host memory window. Each blob is mapped into the window by the host when
//! it is created (RESOURCE_MAP_BLOB); mmap of it then succeeds only if that
//! map did. This shows which sizes and window offsets the host can map.

use std::ffi::c_void;

extern "C" {
    fn open(path: *const std::ffi::c_char, flags: i32, ...) -> i32;
    fn ioctl(fd: i32, request: i32, ...) -> i32;
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn close(fd: i32) -> i32;
}

const O_RDWR: i32 = 2;
const O_CLOEXEC: i32 = 0o2000000;
const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_SHARED: i32 = 1;

/// _IOWR('d', nr, size) on Linux arm64.
const fn iowr(nr: u32, size: u32) -> i32 {
    ((3u32 << 30) | (size << 16) | (0x64 << 8) | nr) as i32
}

#[repr(C)]
struct ContextSetParam {
    param: u64,
    value: u64,
}

#[repr(C)]
struct ContextInit {
    num_params: u32,
    pad: u32,
    params: u64,
}

#[repr(C)]
#[derive(Default)]
struct CreateBlob {
    blob_mem: u32,
    blob_flags: u32,
    bo_handle: u32,
    res_handle: u32,
    size: u64,
    pad: u32,
    cmd_size: u32,
    cmd: u64,
    blob_id: u64,
}

#[repr(C)]
#[derive(Default)]
struct Map {
    offset: u64,
    handle: u32,
    pad: u32,
}

const DRM_COMMAND_BASE: u32 = 0x40;
const IOCTL_VIRTGPU_MAP: i32 = iowr(DRM_COMMAND_BASE + 0x01, 16);
const IOCTL_VIRTGPU_CREATE_BLOB: i32 = iowr(DRM_COMMAND_BASE + 0x0a, 48);
const IOCTL_VIRTGPU_CONTEXT_INIT: i32 = iowr(DRM_COMMAND_BASE + 0x0b, 16);
const CONTEXT_PARAM_CAPSET_ID: u64 = 1;
const CAPSET_VENUS: u64 = 4;
const BLOB_MEM_HOST3D: u32 = 2;
const BLOB_FLAG_USE_MAPPABLE: u32 = 1;

fn errno() -> std::io::Error {
    std::io::Error::last_os_error()
}

pub fn run(sizes: &[u64]) -> i32 {
    unsafe {
        let fd = open(c"/dev/dri/renderD128".as_ptr(), O_RDWR | O_CLOEXEC);
        if fd < 0 {
            println!("FAIL: open /dev/dri/renderD128: {}", errno());
            return 2;
        }
        let p = ContextSetParam { param: CONTEXT_PARAM_CAPSET_ID, value: CAPSET_VENUS };
        let ci = ContextInit { num_params: 1, pad: 0, params: &p as *const _ as u64 };
        if ioctl(fd, IOCTL_VIRTGPU_CONTEXT_INIT, &ci as *const ContextInit) != 0 {
            println!("FAIL: VIRTGPU_CONTEXT_INIT (Venus): {}", errno());
            return 1;
        }
        println!("blob test: Venus context on renderD128");
        let mut failed = 0;
        for &size in sizes {
            let mut cb = CreateBlob {
                blob_mem: BLOB_MEM_HOST3D,
                blob_flags: BLOB_FLAG_USE_MAPPABLE,
                size,
                ..Default::default()
            };
            if ioctl(fd, IOCTL_VIRTGPU_CREATE_BLOB, &mut cb as *mut CreateBlob) != 0 {
                println!("  blob {size:#x}: CREATE_BLOB failed: {}", errno());
                failed += 1;
                continue;
            }
            let mut m = Map { handle: cb.bo_handle, ..Default::default() };
            if ioctl(fd, IOCTL_VIRTGPU_MAP, &mut m as *mut Map) != 0 {
                println!("  blob {size:#x} (res {}): VIRTGPU_MAP failed: {}", cb.res_handle, errno());
                failed += 1;
                continue;
            }
            let len = size as usize;
            let ptr = mmap(std::ptr::null_mut(), len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, m.offset as i64);
            if ptr as isize == -1 {
                println!("  blob {size:#x} (res {}): mmap failed: {} (the host could not map it)", cb.res_handle, errno());
                failed += 1;
                continue;
            }
            // Touch the first and last word.
            let w = ptr as *mut u32;
            w.write_volatile(0x1234_5678);
            w.add(len / 4 - 1).write_volatile(0x9abc_def0);
            let ok = w.read_volatile() == 0x1234_5678 && w.add(len / 4 - 1).read_volatile() == 0x9abc_def0;
            println!(
                "  blob {size:#x} (res {}): mapped, write/read {}",
                cb.res_handle,
                if ok { "ok" } else { "WRONG" }
            );
            munmap(ptr, len);
            // Kept open (no GEM_CLOSE), so the next blob lands after it.
        }
        close(fd);
        if failed == 0 { 0 } else { 1 }
    }
}
