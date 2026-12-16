//! libblob16k.so: an LD_PRELOAD workaround for Mesa's Venus driver in a
//! libkrun guest on a Mac (GPU phase 0).
//!
//! The Mac host maps each host-visible blob into the guest with
//! Hypervisor.framework, which needs the guest address and the size to be
//! multiples of its 16 KiB page. Venus asks for blobs whose size is a
//! multiple of the guest's 4 KiB page only (its command ring, for example,
//! is 0x200c4 bytes), so the host's map fails and vkCreateInstance returns
//! VK_ERROR_OUT_OF_HOST_MEMORY. This library:
//!
//! - rounds the size of every DRM_IOCTL_VIRTGPU_RESOURCE_CREATE_BLOB up to
//!   16 KiB. With every blob a multiple of 16 KiB, the guest kernel's
//!   first-fit placement in the host window keeps every offset a multiple of
//!   16 KiB too;
//! - lengthens an mmap of a DRM device (major 226) to the next 16 KiB, since
//!   the kernel refuses a mapping of a host-visible blob that is shorter
//!   than the blob, and munmap of such a mapping to match.
//!
//! The real fix belongs in Mesa (round host-visible blob sizes to the host's
//! page); this only shows that it is enough. Environment: BLOB16K_DEBUG=1
//! prints each change, BLOB16K_TRACE=1 every DRM ioctl and its result.
//!
//! On arm64 Linux a variadic argument is passed like a fixed one, so ioctl's
//! third argument is taken as a plain pointer.

use std::ffi::c_void;
use std::sync::Mutex;

extern "C" {
    fn syscall(n: i64, ...) -> i64;
    fn fstat(fd: i32, st: *mut u8) -> i32;
    fn __errno_location() -> *mut i32;
}

const SYS_IOCTL: i64 = 29;
const SYS_MUNMAP: i64 = 215;
const SYS_MMAP: i64 = 222;
const PAGE: u64 = 16 * 1024;
const DRM_MAJOR: u64 = 226;

/// DRM_IOCTL_VIRTGPU_RESOURCE_CREATE_BLOB by type and number only: Mesa's
/// copy of the struct is 56 bytes, the kernel's 48; the size field is at
/// byte 16 in both, the blob id at 40.
const CREATE_BLOB: u32 = (0x64 << 8) | 0x4a;

/// Lengthened mappings: (address, length as mapped).
static MAPS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

fn env(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| !v.is_empty())
}

fn round_up(n: u64) -> u64 {
    (n + PAGE - 1) & !(PAGE - 1)
}

#[no_mangle]
pub unsafe extern "C" fn ioctl(fd: i32, req: i32, arg: *mut c_void) -> i32 {
    let req = req as u32;
    if req & 0xffff == CREATE_BLOB && !arg.is_null() {
        let size = (arg as *mut u8).add(16) as *mut u64;
        let old = size.read_unaligned();
        let new = round_up(old);
        if new != old {
            size.write_unaligned(new);
            if env("BLOB16K_DEBUG") {
                let blob_id = ((arg as *const u8).add(40) as *const u64).read_unaligned();
                eprintln!("blob16k: CREATE_BLOB size {old:#x} -> {new:#x} (blob id {blob_id})");
            }
        }
    }
    let r = syscall(SYS_IOCTL, fd as i64, req as i64, arg);
    if env("BLOB16K_TRACE") && (req >> 8) & 0xff == 0x64 {
        let e = if r < 0 { *__errno_location() } else { 0 };
        eprintln!("blob16k: ioctl {req:#x} -> {r} (errno {e})");
    }
    r as i32
}

#[no_mangle]
pub unsafe extern "C" fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void {
    let mut l = len;
    if fd >= 0 && len as u64 % PAGE != 0 {
        let mut st = [0u8; 256];
        if fstat(fd, st.as_mut_ptr()) == 0 {
            // struct stat on arm64: st_rdev is the u64 at byte 32.
            let rdev = u64::from_le_bytes(st[32..40].try_into().unwrap());
            let major = ((rdev >> 8) & 0xfff) | ((rdev >> 32) & !0xfff);
            if major == DRM_MAJOR {
                l = round_up(len as u64) as usize;
                if env("BLOB16K_DEBUG") {
                    eprintln!("blob16k: mmap of a DRM blob {len:#x} -> {l:#x}");
                }
            }
        }
    }
    let p = syscall(SYS_MMAP, addr, l, prot as i64, flags as i64, fd as i64, off);
    if p < 0 {
        return -1isize as *mut c_void; // MAP_FAILED; errno set by syscall()
    }
    if l != len {
        MAPS.lock().unwrap().push((p as usize, l));
    }
    p as *mut c_void
}

#[no_mangle]
pub unsafe extern "C" fn munmap(addr: *mut c_void, len: usize) -> i32 {
    let mut l = len;
    {
        let mut maps = MAPS.lock().unwrap();
        if let Some(i) = maps.iter().position(|&(a, _)| a == addr as usize) {
            l = maps.swap_remove(i).1;
        }
    }
    syscall(SYS_MUNMAP, addr, l) as i32
}
