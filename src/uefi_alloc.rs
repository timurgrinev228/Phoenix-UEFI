//! Global allocator backed by UEFI BootServices AllocatePool/FreePool.
//! Required by stela-engine's `alloc` collections in the no_std build.

use crate::efi::{BootServices, Status};
use crate::thunks::AllocatePagesFn;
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
#[used]
#[link_section = ".data.alloc"]
static PAGES_FN: AtomicUsize = AtomicUsize::new(0);
#[used]
#[link_section = ".data.alloc"]
static FREE_PAGES_FN: AtomicUsize = AtomicUsize::new(0);

/// Post-ExitBootServices bump arena. Reserved with AllocatePages before the
/// Linux handoff, outside guest RAM and the native code window, so engine
/// allocations never re-enter firmware after our CR3 is installed.
static POST_EBS_ACTIVE: AtomicUsize = AtomicUsize::new(0);
static POST_EBS_BASE: AtomicUsize = AtomicUsize::new(0);
static POST_EBS_CURSOR: AtomicUsize = AtomicUsize::new(0);
static POST_EBS_END: AtomicUsize = AtomicUsize::new(0);
pub static POST_EBS_EXHAUSTED: AtomicU64 = AtomicU64::new(0);

/// Tiny lock-free ring of the last post-EBS allocations. No heap, so the
/// log itself cannot consume the arena it is measuring.
const LOG_SLOTS: usize = 64;
static mut LOG_SIZE: [u64; LOG_SLOTS] = [0; LOG_SLOTS];
static mut LOG_INDEX: [u64; LOG_SLOTS] = [0; LOG_SLOTS];
static mut LOG_CURSOR: [u64; LOG_SLOTS] = [0; LOG_SLOTS];
static LOG_NEXT: AtomicUsize = AtomicUsize::new(0);
static LOG_DUMPED: AtomicUsize = AtomicUsize::new(0);

/// Size classes for transient post-EBS allocations: 16..=1 MiB. The engine
/// allocates and frees far more than the small classes hold, and a bump-only
/// path for larger blocks exhausts the arena before Linux reaches userspace.
/// Over-aligned blocks keep the original never-reused bump path.
const CLASS_MIN: usize = 16;
const CLASS_MAX: usize = 1 << 20;
const CLASS_COUNT: usize = (CLASS_MAX.trailing_zeros() - CLASS_MIN.trailing_zeros() + 1) as usize;
static FREE_HEADS: [AtomicUsize; CLASS_COUNT] = [const { AtomicUsize::new(0) }; CLASS_COUNT];
static CLASS_ALLOC: [AtomicU64; CLASS_COUNT] = [const { AtomicU64::new(0) }; CLASS_COUNT];
static CLASS_REUSED: [AtomicU64; CLASS_COUNT] = [const { AtomicU64::new(0) }; CLASS_COUNT];
static CLASS_BUMPED: [AtomicU64; CLASS_COUNT] = [const { AtomicU64::new(0) }; CLASS_COUNT];

fn class_of(layout: Layout) -> Option<usize> {
    if layout.align() > CLASS_MIN || layout.size() > CLASS_MAX {
        return None;
    }
    let size = layout.size().max(CLASS_MIN);
    let class = size.next_power_of_two();
    if class > CLASS_MAX {
        None
    } else {
        Some(class.trailing_zeros() as usize - CLASS_MIN.trailing_zeros() as usize)
    }
}

#[cfg(target_os = "uefi")]
fn dump_post_ebs_once() {
    if LOG_DUMPED.swap(1, Ordering::Relaxed) != 0 {
        return;
    }
    let base = POST_EBS_BASE.load(Ordering::Relaxed) as u64;
    let cursor = POST_EBS_CURSOR.load(Ordering::Relaxed) as u64;
    let end = POST_EBS_END.load(Ordering::Relaxed) as u64;
    let calls = ALLOC_CALLS.load(Ordering::Relaxed);
    let slog = crate::thunks::slog;
    use crate::thunks::slog_u64;
    slog(b"\nARENA-DUMP base=0x");
    slog_u64(base);
    slog(b" cursor=0x");
    slog_u64(cursor);
    slog(b" end=0x");
    slog_u64(end);
    slog(b" calls=");
    slog_u64(calls);
    slog(b"\n");
    let next = LOG_NEXT.load(Ordering::Relaxed);
    for offset in 0..24usize.min(next.min(LOG_SLOTS)) {
        let slot = (next + LOG_SLOTS - 1 - offset) % LOG_SLOTS;
        slog(b"ARENA-LOG i=");
        slog_u64(unsafe { (*core::ptr::addr_of!(LOG_INDEX))[slot] });
        slog(b" size=");
        slog_u64(unsafe { (*core::ptr::addr_of!(LOG_SIZE))[slot] });
        slog(b" cursor=0x");
        slog_u64(unsafe { (*core::ptr::addr_of!(LOG_CURSOR))[slot] });
        slog(b"\n");
    }
    for class in 0..CLASS_COUNT {
        let size = CLASS_MIN << class;
        slog(b"ARENA-CLASS size=");
        slog_u64(size as u64);
        slog(b" alloc=");
        slog_u64(CLASS_ALLOC[class].load(Ordering::Relaxed));
        slog(b" reused=");
        slog_u64(CLASS_REUSED[class].load(Ordering::Relaxed));
        slog(b" bumped=");
        slog_u64(CLASS_BUMPED[class].load(Ordering::Relaxed));
        slog(b" free=");
        slog_u64((FREE_HEADS[class].load(Ordering::Relaxed) != 0) as u64);
        slog(b"\n");
    }
}

type FreePagesFn = extern "efiapi" fn(u64) -> Status;

/// Reserve the arena and switch the global allocator over. Must be called
/// after all staging and ConOut use, immediately before `run_linux_image`.
pub unsafe fn activate_post_ebs() {
    if POST_EBS_ACTIVE.load(Ordering::Acquire) != 0 {
        return;
    }
    let f_raw = PAGES_FN.load(Ordering::Relaxed);
    if f_raw == 0 {
        return;
    }
    let f: AllocatePagesFn = core::mem::transmute::<usize, AllocatePagesFn>(f_raw);
    // Guest RAM 0x40000000..0x70000000 and code window 0x70000000..0x70100000
    // are off limits. AllocateAnyPages normally returns high memory, but
    // verify and release a bad range before retrying.
    let forbidden = 0x4000_0000u64..0x7010_0000u64;
    for mib in [256usize, 128, 64] {
        let pages = mib * 256;
        let mut base = 0u64;
        if f(0, 2, pages, &mut base) != 0 || base == 0 {
            continue;
        }
        let end = base.wrapping_add((pages as u64) << 12);
        if base < forbidden.end && end > forbidden.start {
            let ff = FREE_PAGES_FN.load(Ordering::Relaxed);
            if ff != 0 {
                let free: FreePagesFn = core::mem::transmute::<usize, FreePagesFn>(ff);
                free(base);
            }
            continue;
        }
        POST_EBS_BASE.store(base as usize, Ordering::Relaxed);
        POST_EBS_CURSOR.store(base as usize, Ordering::Relaxed);
        POST_EBS_END.store(end as usize, Ordering::Relaxed);
        #[cfg(target_os = "uefi")]
        {
            crate::thunks::slog(b"POST-EBS-ARENA base=0x");
            crate::thunks::slog_u64(base);
            crate::thunks::slog(b" size=0x");
            crate::thunks::slog_u64((pages as u64) << 12);
            crate::thunks::slog(b"\n");
        }
        POST_EBS_ACTIVE.store(1, Ordering::Release);
        return;
    }
    #[cfg(target_os = "uefi")]
    crate::thunks::slog(b"POST-EBS-ARENA unavailable\n");
}

unsafe fn log_allocation(size: usize, index: u64, cursor: usize) {
    let slot = LOG_NEXT.fetch_add(1, Ordering::Relaxed) % LOG_SLOTS;
    (*core::ptr::addr_of_mut!(LOG_SIZE))[slot] = size as u64;
    (*core::ptr::addr_of_mut!(LOG_INDEX))[slot] = index;
    (*core::ptr::addr_of_mut!(LOG_CURSOR))[slot] = cursor as u64;
}

/// Bump `size` bytes with a power-of-two alignment. Failure is terminal for
/// the arena (the caller reports it and dumps the log).
unsafe fn bump(size: usize, align: usize) -> Option<(*mut u8, usize)> {
    let end = POST_EBS_END.load(Ordering::Relaxed);
    loop {
        let old = POST_EBS_CURSOR.load(Ordering::Relaxed);
        let start = (old + align - 1) & !(align - 1);
        let next = match start.checked_add(size.max(1)) {
            Some(next) if next <= end => next,
            _ => return None,
        };
        if POST_EBS_CURSOR
            .compare_exchange_weak(old, next, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            return Some((start as *mut u8, next));
        }
    }
}

unsafe fn post_ebs_alloc(layout: Layout) -> *mut u8 {
    if let Some(class) = class_of(layout) {
        let class_size = CLASS_MIN << class;
        CLASS_ALLOC[class].fetch_add(1, Ordering::Relaxed);
        loop {
            let head = FREE_HEADS[class].load(Ordering::Acquire);
            if head != 0 {
                let next = *(head as *const usize);
                if FREE_HEADS[class]
                    .compare_exchange_weak(head, next, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
                {
                    CLASS_REUSED[class].fetch_add(1, Ordering::Relaxed);
                    log_allocation(layout.size(), ALLOC_CALLS.load(Ordering::Relaxed), POST_EBS_CURSOR.load(Ordering::Relaxed));
                    return head as *mut u8;
                }
                continue;
            }
            match bump(class_size, class_size) {
                Some((ptr, cursor)) => {
                    CLASS_BUMPED[class].fetch_add(1, Ordering::Relaxed);
                    log_allocation(layout.size(), ALLOC_CALLS.load(Ordering::Relaxed), cursor);
                    return ptr;
                }
                None => {
                    POST_EBS_EXHAUSTED.fetch_add(1, Ordering::Relaxed);
                    #[cfg(target_os = "uefi")]
                    dump_post_ebs_once();
                    return ptr::null_mut();
                }
            }
        }
    }
    let base = POST_EBS_BASE.load(Ordering::Relaxed);
    let end = POST_EBS_END.load(Ordering::Relaxed);
    let align = layout.align().max(16);
    loop {
        let old = POST_EBS_CURSOR.load(Ordering::Relaxed);
        let start = (old + align - 1) & !(align - 1);
        let next = match start.checked_add(layout.size().max(1)) {
            Some(n) if n <= end => n,
            _ => {
                POST_EBS_EXHAUSTED.fetch_add(1, Ordering::Relaxed);
                #[cfg(target_os = "uefi")]
                dump_post_ebs_once();
                return ptr::null_mut();
            }
        };
        if POST_EBS_CURSOR
            .compare_exchange_weak(old, next, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            log_allocation(layout.size(), ALLOC_CALLS.load(Ordering::Relaxed), next);
            let _ = base;
            return start as *mut u8;
        }
    }
}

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
    PAGES_FN.store(bs.slot(3), Ordering::Relaxed);
    FREE_PAGES_FN.store(bs.slot(4), Ordering::Relaxed);
}

pub struct UefiAlloc;

unsafe impl GlobalAlloc for UefiAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        {
            static N: AtomicUsize = AtomicUsize::new(0);
            if cfg!(feature = "trace") && N.fetch_add(1, Ordering::Relaxed) < 3000 {
                crate::thunks::slog(b"ALLOC sz=");
                crate::thunks::slog_u64(layout.size() as u64);
                crate::thunks::slog(b" al=");
                crate::thunks::slog_u64(layout.align() as u64);
                crate::thunks::slog(b"\n");
            }
        }
        if POST_EBS_ACTIVE.load(Ordering::Acquire) != 0 {
            return post_ebs_alloc(layout);
        }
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
        if POST_EBS_ACTIVE.load(Ordering::Acquire) != 0 {
            // Only arena-owned blocks can be recycled; a pre-EBS pointer
            // freed after activation is simply dropped, as before.
            let address = ptr as usize;
            let base = POST_EBS_BASE.load(Ordering::Relaxed);
            let end = POST_EBS_END.load(Ordering::Relaxed);
            if address < base || address >= end {
                return;
            }
            if let Some(class) = class_of(layout) {
                loop {
                    let head = FREE_HEADS[class].load(Ordering::Acquire);
                    *(ptr as *mut usize) = head;
                    if FREE_HEADS[class]
                        .compare_exchange_weak(head, address, Ordering::AcqRel, Ordering::Relaxed)
                        .is_ok()
                    {
                        return;
                    }
                }
            }
            return;
        }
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

pub fn post_ebs_state() -> (u64, u64, u64, u64) {
    (
        POST_EBS_ACTIVE.load(Ordering::Relaxed) as u64,
        POST_EBS_BASE.load(Ordering::Relaxed) as u64,
        POST_EBS_CURSOR.load(Ordering::Relaxed) as u64,
        POST_EBS_END.load(Ordering::Relaxed) as u64,
    )
}

#[cfg(target_os = "uefi")]
#[global_allocator]
pub static ALLOCATOR: UefiAlloc = UefiAlloc;
