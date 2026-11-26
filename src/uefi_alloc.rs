//! Global allocator backed by UEFI BootServices AllocatePool/FreePool.
//! Required by stela-engine's `alloc` collections in the no_std build.

use crate::efi::{BootServices, Status};
use core::alloc::{GlobalAlloc, Layout};
use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

#[used]
#[link_section = ".data.alloc"]
pub static ALLOC_FN: AtomicUsize = AtomicUsize::new(0x1);
#[used]
#[link_section = ".data.alloc"]
static FREE_FN: AtomicUsize = AtomicUsize::new(0x1);

pub static ALLOC_CALLS: AtomicU64 = AtomicU64::new(0);
pub static ALLOC_FAILS: AtomicU64 = AtomicU64::new(0);
pub static ALLOC_LAST_STATUS: AtomicUsize = AtomicUsize::new(0);
pub static ALLOC_LAST_PTR: AtomicUsize = AtomicUsize::new(0);
pub static ALLOC_LAST_FN: AtomicUsize = AtomicUsize::new(0);
pub static BUILD_MARK: AtomicUsize = AtomicUsize::new(0);
pub static SNAP0: AtomicUsize = AtomicUsize::new(0);
pub static SNAP1: AtomicUsize = AtomicUsize::new(0);
pub static SNAP2: AtomicUsize = AtomicUsize::new(0);
pub static SNAP3: AtomicUsize = AtomicUsize::new(0);
pub static SNAP4: AtomicUsize = AtomicUsize::new(0);

type AllocFn = extern "efiapi" fn(usize, usize, *mut *mut c_void) -> Status;
type FreeFn = extern "efiapi" fn(*mut c_void) -> Status;

pub unsafe fn init(bs: &BootServices) {
    ALLOC_FN.store(bs.slot(6), Ordering::Relaxed);
    FREE_FN.store(bs.slot(7), Ordering::Relaxed);
}

pub struct UefiAlloc;

unsafe impl GlobalAlloc for UefiAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        let f_raw = ALLOC_FN.load(Ordering::Relaxed);
        ALLOC_LAST_FN.store(f_raw, Ordering::Relaxed);
        if f_raw == 0 {
            ALLOC_FAILS.fetch_add(1, Ordering::Relaxed);
            return ptr::null_mut();
        }
        let f: AllocFn = core::mem::transmute::<usize, AllocFn>(f_raw);
        if layout.align() <= 8 {
            let mut p: *mut c_void = ptr::null_mut();
            let status = f(2, layout.size().max(1), &mut p);
            ALLOC_LAST_STATUS.store(status, Ordering::Relaxed);
            ALLOC_LAST_PTR.store(p as usize, Ordering::Relaxed);
            if status != 0 || p.is_null() {
                ALLOC_FAILS.fetch_add(1, Ordering::Relaxed);
                return ptr::null_mut();
            }
            return p.cast::<u8>();
        }
        let total = layout.size().max(1) + layout.align() + 8;
        let mut raw: *mut c_void = ptr::null_mut();
        if f(2, total, &mut raw) != 0 || raw.is_null() {
            ALLOC_FAILS.fetch_add(1, Ordering::Relaxed);
            return ptr::null_mut();
        }
        let base = raw as usize;
        let aligned = (base + 8 + layout.align() - 1) & !(layout.align() - 1);
        *(aligned as *mut usize).sub(1) = base;
        aligned as *mut u8
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let f_raw = FREE_FN.load(Ordering::Relaxed);
        if f_raw == 0 || ptr.is_null() {
            return;
        }
        let f: FreeFn = core::mem::transmute::<usize, FreeFn>(f_raw);
        let raw = if layout.align() <= 8 {
            ptr as *mut c_void
        } else {
            *((ptr as *mut usize).sub(1)) as *mut c_void
        };
        f(raw);
    }
}

#[cfg(target_os = "uefi")]
#[global_allocator]
pub static ALLOCATOR: UefiAlloc = UefiAlloc;
