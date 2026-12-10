//! Minimal `Host` for `Machine::run` on x86_64 UEFI.
//! Flat 1:1 RAM, RDTSC clock, UEFI `EfiLoaderCode` code window, no devices.

use crate::clock::rdtsc;
use crate::efi::Con;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use stela_compiler::x86_64::flag_word;
use stela_compiler::GuestState;
use stela_engine::machine::engine::{CodeWindow, Event, HostClock};
use stela_engine::machine::mmu::placement::Placement;
use stela_engine::machine::system::Register;
use stela_engine::machine::{Cpu, Host, InstallError, NativeCode, NativeExit, Regime};
#[cfg(feature = "linux-boot")]
use crate::efi::{BootServices, SUCCESS};
#[cfg(feature = "linux-boot")]
use crate::thunks::AllocatePagesFn;
#[cfg(feature = "linux-boot")]
use stela_engine::machine::{DeviceError, Devices, Lines, NoDevices};

/// Known-good MXCSR for native blocks: all exception masks, nearest rounding.
static MXCSR: u32 = 0x1f80;

// Native block entry: load the pinned guest registers from GuestState, call
// the generated x86 block, write them back and return its BlockExit.
core::arch::global_asm!(
    r#"
.global uefi_enter_block
uefi_enter_block:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rdi
    push rsi
    push rdx
    sub rsp, 8
    mov rax, rsi
    stmxcsr [rsp]
    ldmxcsr [{mxcsr}]
    mov ecx, [rdi + {nzcv}]
    shr ecx, {arm_shift}
    imul ecx, ecx, {pack}
    and ecx, {word_mask}
    mov [rdi + {nzcv}], ecx
    mov rbx, [rdi + {sp}]
    mov rsi, [rdi + 64]
    mov r14, [rdi + 152]
    mov r15, [rdi + 0]
    mov rbp, [rdi + 8]
    mov r12, [rdi + 128]
    mov r13, [rdi + {account}]
    lea r11, [rsp - 8]
    mov [rdi + {exit_rsp}], r11
    # A native fault abandons the block's frame; restore this wrapper's RSP.
    mov [rip + {resume_rsp}], rsp
    call rax
    mov rdi, [rsp + 24]
    mov [rdi + {sp}], rbx
    mov [rdi + 64], rsi
    mov [rdi + 152], r14
    mov [rdi + 0], r15
    mov [rdi + 8], rbp
    mov [rdi + 128], r12
    mov [rdi + {account}], r13
    ldmxcsr [rsp]
    mov ecx, [rdi + {nzcv}]
    and ecx, {word_mask}
    imul ecx, ecx, {unpack}
    and ecx, {arm_mask}
    mov [rdi + {nzcv}], ecx
    # RDX carries the block exit kind; skip saved RDX/RSI/RDI.
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

.global phx_fault_resume
phx_fault_resume:
    ldmxcsr [rsp]
    xor eax, eax
    mov edx, 0xffff
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
"#,
    mxcsr = sym MXCSR,
    nzcv = const core::mem::offset_of!(GuestState, nzcv),
    sp = const core::mem::offset_of!(GuestState, sp),
    account = const core::mem::offset_of!(GuestState, account),
    exit_rsp = const core::mem::offset_of!(GuestState, exit_rsp),
    arm_shift = const flag_word::ARM_SHIFT,
    pack = const flag_word::PACK_MULTIPLIER,
    unpack = const flag_word::UNPACK_MULTIPLIER,
    word_mask = const flag_word::WORD_MASK,
    arm_mask = const flag_word::ARM_MASK,
    resume_rsp = sym FAULT_RESUME_RSP,
);

#[repr(C)]
#[derive(Clone, Copy)]
struct BlockExit {
    next_pc: u64,
    kind: u64,
}

unsafe extern "sysv64" {
    fn uefi_enter_block(guest: *mut GuestState, code: usize) -> BlockExit;
}

static CON: AtomicUsize = AtomicUsize::new(0);

/// Frequency of the guest's virtual counter (`CNTFRQ_EL0`), and so of every
/// native `mrs cntvct_el0`, which scales the host TSC into these ticks.
/// Tests and the EFI guest use this default; the Linux chain sets it to half
/// the measured TSC rate (`set_counter_hz`), which keeps native and engine
/// count reads in the same units and above the host's timing noise.
pub const GUEST_COUNTER_HZ: u64 = 62_500_000;

/// The counter frequency this boot uses; [`GUEST_COUNTER_HZ`] until set.
static COUNTER_HZ: AtomicU64 = AtomicU64::new(GUEST_COUNTER_HZ);

/// Set the guest counter to `hz` ticks a second. The engine's count reads are
/// half-TSC ticks, so the Linux chain picks half the measured TSC rate; a
/// value that does not fit `CNTFRQ_EL0`'s or the DT cell's 32 bits is
/// ignored.
pub fn set_counter_hz(hz: u64) {
    if (1_000_000..=u32::MAX as u64).contains(&hz) {
        COUNTER_HZ.store(hz, Ordering::Relaxed);
    }
}

/// The guest counter's frequency, as [`set_counter_hz`] last set it.
pub fn counter_hz() -> u64 {
    COUNTER_HZ.load(Ordering::Relaxed)
}

pub fn set_con(con: &Con) { CON.store(con.0 as usize, Ordering::Relaxed); }

#[cfg(feature = "linux-boot")]
static ALLOC_RING_INDEX: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
static ALLOC_RING_PGD: [core::sync::atomic::AtomicU64; 64] = [const { core::sync::atomic::AtomicU64::new(0) }; 64];
#[cfg(feature = "linux-boot")]
static ALLOC_RING_PUD: [core::sync::atomic::AtomicU64; 64] = [const { core::sync::atomic::AtomicU64::new(0) }; 64];
#[cfg(feature = "linux-boot")]
static ALLOC_RING_DESC: [core::sync::atomic::AtomicU64; 64] = [const { core::sync::atomic::AtomicU64::new(0) }; 64];
#[cfg(feature = "linux-boot")]
static ALLOC_RING_VIRT: [core::sync::atomic::AtomicU64; 64] = [const { core::sync::atomic::AtomicU64::new(0) }; 64];

#[cfg(feature = "linux-boot")]
pub fn dump_alloc_ring() {
    let count = ALLOC_RING_INDEX.load(Ordering::Relaxed);
    crate::thunks::slog(b"ALLOC-RING n=");
    crate::thunks::slog_u64(count as u64);
    crate::thunks::slog(b"\n");
    for slot in 0..count.min(64) {
        crate::thunks::slog(b"RING ");
        crate::thunks::slog_u64(slot as u64);
        crate::thunks::slog(b" pgdidx=");
        crate::thunks::slog_u64(ALLOC_RING_PGD[slot].load(Ordering::Relaxed));
        crate::thunks::slog(b" pudidx=");
        crate::thunks::slog_u64(ALLOC_RING_PUD[slot].load(Ordering::Relaxed));
        crate::thunks::slog(b" desc=0x");
        crate::thunks::slog_u64(ALLOC_RING_DESC[slot].load(Ordering::Relaxed));
        crate::thunks::slog(b" virt=0x");
        crate::thunks::slog_u64(ALLOC_RING_VIRT[slot].load(Ordering::Relaxed));
        crate::thunks::slog(b"\n");
    }
}

pub fn con() -> Con {
    #[cfg(feature = "linux-boot")]
    if linux_mmu_ready() {
        // Our PML4 no longer maps firmware's high half: never call ConOut
        // while it is loaded. Diagnostics go to COM1 through slog instead.
        return Con(core::ptr::null_mut());
    }
    Con(unsafe { CON.load(Ordering::Relaxed) as *mut crate::efi::TextOut })
}

/// Minimal board for direct ARM64 Linux. The engine already models the arch
/// timer's CNTPCT/CNTV_CTL/CNTC_CVAL and the GICv3 ICC system registers; this
/// board only covers the MMIO a minimal kernel probes plus a PL011 on ConOut.
#[cfg(feature = "linux-boot")]
pub struct LinuxDevices {
    inner: NoDevices,
}

#[cfg(feature = "linux-boot")]
impl LinuxDevices {
    pub fn new() -> Self {
        Self { inner: NoDevices }
    }
}

#[cfg(feature = "linux-boot")]
const UART_BASE: u64 = 0x0900_0000;
#[cfg(feature = "linux-boot")]
const UART_SIZE: u64 = 0x1000;
#[cfg(feature = "linux-boot")]
const GICD_BASE: u64 = 0x0800_0000;
#[cfg(feature = "linux-boot")]
const GICD_SIZE: u64 = 0x1_0000;
#[cfg(feature = "linux-boot")]
const GICR_BASE: u64 = 0x080a_0000;
#[cfg(feature = "linux-boot")]
const GICR_SIZE: u64 = 0x2_0000;

#[cfg(feature = "linux-boot")]
fn gicd_read(offset: u64) -> u64 {
    match offset {
        // Native QEMU virt GICv3 reports ITLinesNumber 8 (288 SPIs).
        0x0004 => 0x08,
        // GICD_IIDR, matching the native reference.
        0x0008 => 0x043b,
        // GICD_IGROUPRn: PPIs and SPIs are group 1 (IRQ), so a timer tick
        // cannot arrive as an FIQ with no root FIQ handler.
        0x0080..=0x00a0 => 0xffff_ffff,
        // GICD_PIDR2 reports a GICv3 implementation.
        0x0fe8 | 0xffe8 => 0x3b,
        _ => 0,
    }
}

#[cfg(feature = "linux-boot")]
fn gicr_read(offset: u64) -> u64 {
    match offset {
        // GICR_TYPER: processor 0 and the LAST redistributor.
        0x0008 => 1 << 4,
        0x000c => 0,
        // GICR_IGROUPR0: PPIs are group 1, not FIQ.
        0x0080 | 0x0084 => 0xffff_ffff,
        0xff68 | 0xffe8 => 0x3b,
        _ => 0,
    }
}

#[cfg(feature = "linux-boot")]
impl Devices for LinuxDevices {
    fn read(&mut self, _cpu: usize, physical: u64, _bytes: u8, _now: u64) -> Result<u64, DeviceError> {
        if (UART_BASE..UART_BASE + UART_SIZE).contains(&physical) {
            let offset = physical - UART_BASE;
            // UARTFR: TXFE | RXFE, so the kernel never blocks on a drain.
            if offset == 0x18 {
                return Ok((1 << 7) | (1 << 4));
            }
            return Ok(0);
        }
        if (GICD_BASE..GICD_BASE + GICD_SIZE).contains(&physical) {
            return Ok(gicd_read(physical - GICD_BASE));
        }
        if (GICR_BASE..GICR_BASE + GICR_SIZE).contains(&physical) {
            return Ok(gicr_read(physical - GICR_BASE));
        }
        self.inner.read(_cpu, physical, _bytes, _now)
    }

    fn write(
        &mut self,
        _cpu: usize,
        physical: u64,
        _bytes: u8,
        value: u64,
        _now: u64,
    ) -> Result<(), DeviceError> {
        if (UART_BASE..UART_BASE + UART_SIZE).contains(&physical) {
            if physical == UART_BASE && _bytes == 1 {
                static FORWARDED: AtomicUsize = AtomicUsize::new(0);
                if FORWARDED.fetch_add(1, Ordering::Relaxed) < 4096 {
                    con().puts(&[(value & 0xff) as u8]);
                }
            }
            return Ok(());
        }
        if (GICD_BASE..GICD_BASE + GICD_SIZE).contains(&physical)
            || (GICR_BASE..GICR_BASE + GICR_SIZE).contains(&physical)
        {
            // Redistributor WAKER, group/priority and enable writes need no
            // state for this single-PE board; the ICC handles ack/EOI.
            return Ok(());
        }
        self.inner.write(_cpu, physical, _bytes, value, _now)
    }

    fn lines(&mut self, _cpu: usize, _now: u64) -> Lines {
        Lines::default()
    }

    fn device_name(&self, physical: u64) -> Option<&'static str> {
        if (UART_BASE..UART_BASE + UART_SIZE).contains(&physical) {
            Some("pl011")
        } else if (GICD_BASE..GICD_BASE + GICD_SIZE).contains(&physical) {
            Some("gicd")
        } else if (GICR_BASE..GICR_BASE + GICR_SIZE).contains(&physical) {
            Some("gicr")
        } else {
            None
        }
    }
}

// ---- Linux high-half alias -------------------------------------------------
// The ARM kernel runs from `0xffff8000...`. Stela's FiveLevel placement calls
// those addresses native, so native code dereferences them directly. UEFI has
// no x86 mapping there. We add one: alias the guest RAM's ARM linear window
// onto the same physical pages, and point GIC/UART windows at a bouncing RAM
// area we can service after each Machine::run slice.

#[cfg(feature = "linux-boot")]
const HIGH_VA: u64 = 0xffff_8000_0000_0000;
/// Host window for the ARM64 linear map: host VA = base + physical address.
/// It fills the unused 2 GiB modules range exactly, so it never collides with
/// the guest image/vmalloc range that starts at `HIGH_VA + 2 GiB`.
#[cfg(feature = "linux-boot")]
const LINEAR_ALIAS_BASE: u64 = 0xffff_8000_0000_0000;

/// A two-page window whose PTEs the user translation helper repoints at the
/// two guest pages of an access that crosses a page boundary but whose
/// leaves are not physically adjacent. A single host access then reaches
/// both guest pages.
#[cfg(feature = "linux-boot")]
const CROSS_BASE: u64 = 0xffff_8000_c000_0000;
#[cfg(feature = "linux-boot")]
static CROSS_PT: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "linux-boot")]
unsafe fn invalidate_host_page(va: u64) {
    unsafe {
        core::arch::asm!("invlpg [{}]", in(reg) va, options(nostack, preserves_flags));
    }
}
/// Guest VAs below this are the statically mapped image.
#[cfg(feature = "linux-boot")]
const IMAGE_VA_END: u64 = 0xffff_8000_8212_0000;
/// First guest VA block backed by the host page-table pool and resolved from
/// the guest's own stage-1 tables on a host #PF.
#[cfg(feature = "linux-boot")]
const VMALLOC_HOST_END: u64 = 0xffff_8000_c000_0000;
#[cfg(feature = "linux-boot")]
pub fn linux_ram_base() -> u64 {
    LINUX_RAM_BASE.load(Ordering::Relaxed) as u64
}

/// Base of the host window backing the ARM64 linear map, `base + phys`.
#[cfg(feature = "linux-boot")]
pub fn linux_linear_alias_base() -> u64 {
    LINEAR_ALIAS_BASE
}

#[cfg(feature = "linux-boot")]
static FIX_DTB_PHYS: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "linux-boot")]
static LINUX_PML4: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "linux-boot")]
const PGTABLE_POOL_BASE: u64 = 0x4380_0000;
#[cfg(feature = "linux-boot")]
const PGTABLE_POOL_PAGES: u64 = 2_048; // 8 MiB, covered by the DTB reservation
#[cfg(feature = "linux-boot")]
static PGTABLE_POOL_CURSOR: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
static PGTABLE_POOL_EXHAUSTED: AtomicU64 = AtomicU64::new(0);

/// Stable allocator cache: one zeroed page per logical page-table identity.
#[cfg(feature = "linux-boot")]
const PTCACHE_SLOTS: usize = 4096;
#[cfg(feature = "linux-boot")]
static PTCACHE_KEYS: [AtomicU64; PTCACHE_SLOTS] = [const { AtomicU64::new(0) }; PTCACHE_SLOTS];
#[cfg(feature = "linux-boot")]
static PTCACHE_PHYS: [AtomicU64; PTCACHE_SLOTS] = [const { AtomicU64::new(0) }; PTCACHE_SLOTS];
#[cfg(feature = "linux-boot")]
static PTCACHE_HITS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "linux-boot")]
static PTCACHE_MISSES: AtomicU64 = AtomicU64::new(0);

/// Supply one zeroed page for a guest early page-table allocator call.
/// Uses the 4096-slot stable cache keyed by shift and caller stack words.
#[cfg(feature = "linux-boot")]
pub fn supply_pgtable_page(host: &mut UefiHost, guest: &GuestState) -> Option<u64> {
    use stela_engine::machine::Host as _;
    let alias = 0xffff_8000_0000_0000u64
        .wrapping_add(LINUX_RAM_BASE.load(Ordering::Relaxed) as u64);
    let mut sw = |off: u64| -> u64 {
        let mut w = [0u8; 8];
        let p = guest.sp.wrapping_add(off).wrapping_sub(alias);
        if host.read_ram(p, &mut w) { u64::from_le_bytes(w) } else { 0 }
    };
    let mut key = (guest.x[0] as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ sw(24).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ sw(32).wrapping_mul(0x85eb_ca6b)
        ^ sw(40).wrapping_mul(0xc2b2_ae35)
        ^ sw(48);
    if key == 0 { key = 1; }
    let slot = (key as usize).wrapping_mul(0x9e37_79b9_7f4a_7c15) & (PTCACHE_SLOTS - 1);
    for probe in 0..PTCACHE_SLOTS {
        let s = (slot + probe) & (PTCACHE_SLOTS - 1);
        let k = PTCACHE_KEYS[s].load(Ordering::Relaxed);
        if k == key {
            PTCACHE_HITS.fetch_add(1, Ordering::Relaxed);
            return Some(PTCACHE_PHYS[s].load(Ordering::Relaxed));
        }
        if k == 0 { break; }
    }
    let phys = pool_page()?;
    let _ = host.write_ram(phys, &[0u8; 4096]);
    let s = (slot + PTCACHE_MISSES.fetch_add(1, Ordering::Relaxed) as usize)
        & (PTCACHE_SLOTS - 1);
    PTCACHE_PHYS[s].store(phys, Ordering::Relaxed);
    PTCACHE_KEYS[s].store(key, Ordering::Release);
    Some(phys)
}

#[cfg(feature = "linux-boot")]
pub fn pgtable_cache_hits() -> u64 { PTCACHE_HITS.load(Ordering::Relaxed) }

/// Log the current pgtable allocator cache/cursor state.
#[cfg(feature = "linux-boot")]
pub fn log_pgtable_alloc(hit: bool, key: u64, phys: u64) {
    let calls = PTCACHE_HITS.load(Ordering::Relaxed) + PTCACHE_MISSES.load(Ordering::Relaxed);
    if calls <= 8 || calls % 4096 == 0 {
        crate::thunks::slog(if hit { b"ALLOC-HOOK hit" } else { b"ALLOC-HOOK miss" });
        crate::thunks::slog(b" fn=early_pgtable_alloc key=0x"); crate::thunks::slog_u64(key);
        crate::thunks::slog(b" phys=0x"); crate::thunks::slog_u64(phys);
        crate::thunks::slog(b" hits=0x"); crate::thunks::slog_u64(PTCACHE_HITS.load(Ordering::Relaxed));
        crate::thunks::slog(b" cursor=0x"); crate::thunks::slog_u64(PGTABLE_POOL_CURSOR.load(Ordering::Relaxed) as u64);
        crate::thunks::slog(b"\n");
    }
}

/// Allocate zeroed pages from guest RAM that is NOT in the DTB memreserve
/// list, so the kernel's own linear map covers them.
#[cfg(feature = "linux-boot")]
pub fn alloc_unreserved_pages(count: u64) -> Option<u64> {
    static CUR: AtomicU64 = core::sync::atomic::AtomicU64::new(0x4310_0000);
    const END: u64 = 0x4370_0000;
    let base = CUR.fetch_add(count.wrapping_mul(4096), Ordering::Relaxed);
    if base.wrapping_add(count.wrapping_mul(4096)) > END {
        return None;
    }
    unsafe { core::ptr::write_bytes(base as *mut u8, 0, (count.wrapping_mul(4096)) as usize) };
    Some(base)
}

/// Allocate `count` contiguous zeroed pages from the monotonic pool.
#[cfg(feature = "linux-boot")]
pub fn alloc_pool_pages(count: u64) -> Option<u64> {
    use stela_engine::machine::Host as _;
    let first = loop {
        let n = PGTABLE_POOL_CURSOR.load(Ordering::Relaxed);
        if n as u64 + count > PGTABLE_POOL_PAGES {
            PGTABLE_POOL_EXHAUSTED.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        if PGTABLE_POOL_CURSOR
            .compare_exchange_weak(n, n + count as usize, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            break n as u64;
        }
    };
    let base = PGTABLE_POOL_BASE.wrapping_add(first.wrapping_mul(4096));
    let bytes = (count.wrapping_mul(4096)) as usize;
    unsafe { core::ptr::write_bytes(base as *mut u8, 0, bytes) };
    Some(base)
}

/// Hand out the next never-before-used page from the reserved guest-RAM pool.
#[cfg(feature = "linux-boot")]
fn pool_page() -> Option<u64> {
    loop {
        let n = PGTABLE_POOL_CURSOR.load(Ordering::Relaxed);
        if n as u64 >= PGTABLE_POOL_PAGES {
            PGTABLE_POOL_EXHAUSTED.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        if PGTABLE_POOL_CURSOR
            .compare_exchange_weak(n, n + 1, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            return Some(PGTABLE_POOL_BASE.wrapping_add(n as u64 * 4096));
        }
    }
}

#[cfg(feature = "linux-boot")]
pub fn linux_pml4() -> u64 { LINUX_PML4.load(Ordering::Relaxed) }

fn linux_linear_phys(va: u64) -> Option<u64> {
    let base = LINUX_RAM_BASE.load(Ordering::Relaxed) as u64;
    if (0xffff_0000_0000_0000..0xffff_8000_0000_0000).contains(&va) {
        return Some(va.wrapping_sub(0xffff_0000_0000_0000).wrapping_add(base));
    }
    // Host alias for the linear map: phys 0..2 GiB at LINEAR_ALIAS_BASE.
    if (LINEAR_ALIAS_BASE..HIGH_VA + 0x8000_0000).contains(&va) {
        return Some(va.wrapping_sub(LINEAR_ALIAS_BASE));
    }
    // Static kernel image window.
    let image = 0xffff_8000_4000_0000u64;
    (0xffff_8000_8000_0000..IMAGE_VA_END).contains(&va).then_some(va - image)
}

/// TTBR1 of the guest, refreshed before every native block. The #PF resolver
/// runs in interrupt context and cannot borrow `Machine`, so it reads this.
#[cfg(feature = "linux-boot")]
static GUEST_TTBR1: AtomicU64 = AtomicU64::new(0);

/// Keep the #PF resolver's copy of TTBR1 in sync with the guest.
#[cfg(feature = "linux-boot")]
pub fn set_guest_ttbr1(value: u64) {
    GUEST_TTBR1.store(value, Ordering::Relaxed);
}

/// Level of the guest translation fault a failed #PF hit, plus one. Zero
/// means the resolver did not diagnose a plain translation fault.
#[cfg(feature = "linux-boot")]
static PF_GUEST_LEVEL: core::sync::atomic::AtomicI64 =
    core::sync::atomic::AtomicI64::new(0);

#[cfg(feature = "linux-boot")]
pub fn take_pf_guest_level() -> Option<i8> {
    let value = PF_GUEST_LEVEL.swap(0, Ordering::Relaxed);
    (value != 0).then_some((value - 1) as i8)
}

/// Walk the guest's stage-1 tables and report the level at which a
/// translation fault occurs, or `None` if every level is present.
#[cfg(feature = "linux-boot")]
fn guest_va_fault_level(ttbr1: u64, va: u64) -> Option<i8> {
    let mut table = ttbr1 & 0x0000_ffff_ffff_f000;
    for (shift, level) in [(39u32, 0i8), (30, 1), (21, 2)] {
        let entry = unsafe { ram_word(table.wrapping_add(((va >> shift) & 0x1ff) * 8)) }?;
        if entry & 1 == 0 {
            return Some(level);
        }
        if entry & 2 == 0 {
            return None;
        }
        table = entry & 0x0000_ffff_ffff_f000;
    }
    let pte = unsafe { ram_word(table.wrapping_add(((va >> 12) & 0x1ff) * 8)) }?;
    (pte & 1 == 0).then_some(3)
}

/// #PF resolver entry. Runs on a private stack from `phx_pf_handler`.
/// Returns 1 after publishing a host PTE for the faulting vmalloc address,
/// 0 when the fault belongs to the guest and must go to the engine.
#[cfg(feature = "linux-boot")]
#[unsafe(no_mangle)]
pub extern "C" fn phx_pf_resolve(cr2: u64) -> u64 {
    PF_GUEST_LEVEL.store(0, Ordering::Relaxed);
    let resolved = resolve_vmalloc_page(cr2);
    if !resolved && (IMAGE_VA_END..VMALLOC_HOST_END).contains(&cr2) {
        let ttbr1 = GUEST_TTBR1.load(Ordering::Relaxed);
        if let Some(level) = guest_va_fault_level(ttbr1, cr2) {
            PF_GUEST_LEVEL.store(level as i64 + 1, Ordering::Relaxed);
        }
    }
    static LOGS: AtomicUsize = AtomicUsize::new(0);
    if LOGS.fetch_add(1, Ordering::Relaxed) < 8 {
        crate::thunks::slog(b"PFRES cr2=0x");
        crate::thunks::slog_u64(cr2);
        crate::thunks::slog(b" ttbr1=0x");
        crate::thunks::slog_u64(GUEST_TTBR1.load(Ordering::Relaxed));
        crate::thunks::slog(b" ok=");
        crate::thunks::slog_u64(resolved as u64);
        crate::thunks::slog(b"\n");
    }
    resolved as u64
}

#[cfg(feature = "linux-boot")]
#[inline]
unsafe fn ram_word(physical: u64) -> Option<u64> {
    // The low identity mapping covers all QEMU RAM and the page-table pool.
    if physical >= 0x1_0000_0000 {
        return None;
    }
    Some(unsafe { core::ptr::read_volatile(physical as *const u64) })
}

/// Walk the guest's four-level 4 KiB stage-1 tables for `va`.
#[cfg(feature = "linux-boot")]
fn guest_va_phys(ttbr1: u64, va: u64) -> Option<u64> {
    let mut table = ttbr1 & 0x0000_ffff_ffff_f000;
    for shift in [39u32, 30, 21] {
        let entry = unsafe { ram_word(table.wrapping_add(((va >> shift) & 0x1ff) * 8)) }?;
        if entry & 1 == 0 {
            return None;
        }
        if entry & 2 == 0 {
            // 1 GiB or 2 MiB block. vmalloc uses 4 KiB leaves, but the
            // image tail may resolve to a block if the kernel merges it.
            return match shift {
                30 => Some(
                    (entry & 0x0000_ffff_c000_0000)
                        | (va & 0x3fff_ffff),
                ),
                21 => Some(
                    (entry & 0x0000_ffff_ffe0_0000)
                        | (va & 0x1f_ffff),
                ),
                _ => None,
            };
        }
        table = entry & 0x0000_ffff_ffff_f000;
    }
    let pte = unsafe { ram_word(table.wrapping_add(((va >> 12) & 0x1ff) * 8)) }?;
    (pte & 1 != 0).then_some(pte & 0x0000_ffff_ffff_f000)
}

/// Read a guest kernel VA through the guest's TTBR1 tables, for diagnostics
/// that run on the host side.
#[cfg(feature = "linux-boot")]
pub fn read_guest_va(va: u64) -> Option<u64> {
    let ttbr1 = GUEST_TTBR1.load(Ordering::Relaxed);
    let physical = guest_va_phys(ttbr1, va)?;
    if physical >= 0x1_0000_0000 {
        return None;
    }
    Some(unsafe { core::ptr::read_volatile(physical as *const u64) })
}

/// Host PTE slot backing `va` in the demand-mapped vmalloc window.
#[cfg(feature = "linux-boot")]
fn host_pte_slot(va: u64) -> Option<*mut u64> {
    let pml4 = LINUX_PML4.load(Ordering::Relaxed);
    if pml4 == 0 {
        return None;
    }
    let pml4e = unsafe { ram_word(pml4.wrapping_add(((va >> 39) & 0x1ff) * 8)) }?;
    if pml4e & 1 == 0 {
        return None;
    }
    let pdpt = pml4e & 0x000f_ffff_ffff_f000;
    let pdpte = unsafe { ram_word(pdpt.wrapping_add(((va >> 30) & 0x1ff) * 8)) }?;
    if pdpte & 1 == 0 {
        return None;
    }
    let pd = pdpte & 0x000f_ffff_ffff_f000;
    let pde = unsafe { ram_word(pd.wrapping_add(((va >> 21) & 0x1ff) * 8)) }?;
    if pde & 1 == 0 || pde & 0x80 != 0 {
        return None;
    }
    let pt = pde & 0x000f_ffff_ffff_f000;
    Some(pt.wrapping_add(((va >> 12) & 0x1ff) * 8) as *mut u64)
}

/// Resolve one host #PF in the guest image/vmalloc window from the guest's
/// stage-1 tables. Returns true after publishing the final host PTE. The
/// upper-level host tables are all pre-built at install time, so no paging
/// structure changes here: the faulting access had no cached translation.
#[cfg(feature = "linux-boot")]
pub fn resolve_vmalloc_page(va: u64) -> bool {
    if va < IMAGE_VA_END || va >= VMALLOC_HOST_END {
        return false;
    }
    let base = LINUX_RAM_BASE.load(Ordering::Relaxed) as u64;
    let size = LINUX_RAM_SIZE.load(Ordering::Relaxed) as u64;
    if base == 0 || size == 0 {
        return false;
    }
    let ttbr1 = GUEST_TTBR1.load(Ordering::Relaxed);
    let Some(phys) = guest_va_phys(ttbr1, va) else {
        return false;
    };
    // ioremap() gives the kernel a vmalloc VA whose guest PTE names device
    // MMIO. Native accesses to that VA must reach the same bounce pages the
    // linear alias uses, so GIC/UART emulation stays coherent.
    let host_phys = if (base..base.wrapping_add(size)).contains(&phys) {
        phys
    } else if let Some(back) = device_bounce_phys(phys) {
        back
    } else {
        return false;
    };
    let Some(slot) = host_pte_slot(va) else {
        return false;
    };
    unsafe { core::ptr::write_volatile(slot, host_pte_word(host_phys & !0xfff, 0)) };
    true
}

/// Host bounce frame backing a device MMIO physical address, if any.
#[cfg(feature = "linux-boot")]
pub(crate) fn device_bounce_phys(physical: u64) -> Option<u64> {
    let base = BOUNCE_PTR.load(Ordering::Relaxed) as u64;
    if base == 0 {
        return None;
    }
    if (GICD_BASE..GICD_BASE + GICD_SIZE).contains(&physical) {
        return Some(base.wrapping_add(physical - GICD_BASE));
    }
    if (GICR_BASE..GICR_BASE + 0x2_0000).contains(&physical) {
        return Some(base.wrapping_add(GICR_BLOCK_OFFSET as u64 + (physical - GICR_BASE)));
    }
    if (UART_BASE..UART_BASE + UART_SIZE).contains(&physical) {
        return Some(base.wrapping_add(UART_BLOCK_OFFSET as u64 + (physical - UART_BASE)));
    }
    None
}

/// Drop host PTEs for a freed vmalloc range. Runs at a block boundary, where
/// a full CR3 reload is safe; stale host translations must not outlive the
/// guest's own unmap.
#[cfg(feature = "linux-boot")]
pub fn unmap_vmalloc_range(start: u64, end: u64) -> u64 {
    let mut va = start & !0xfff;
    let end = end.saturating_add(0xfff) & !0xfff;
    let mut n = 0u64;
    while va < end {
        if (IMAGE_VA_END..VMALLOC_HOST_END).contains(&va) {
            if let Some(slot) = host_pte_slot(va) {
                unsafe { core::ptr::write_volatile(slot, 0u64) };
                n += 1;
            }
        }
        va = va.wrapping_add(0x1000);
    }
    n
}

#[cfg(feature = "linux-boot")]
pub fn flush_host_tlb() {
    unsafe {
        core::arch::asm!("mov rax, cr3", "mov cr3, rax", out("rax") _, options(nostack));
    }
}
#[cfg(feature = "linux-boot")]
const TWO_MIB: u64 = 2 * 1024 * 1024;
/// `FIX_FDT` for this kernel: `FIXADDR_TOP - FIX_FDT * PAGE_SIZE`.
#[cfg(feature = "linux-boot")]
const FIX_FDT_VA: u64 = 0xffff_ffff_ff5f_e000;
/// Host huge-page window over the ARM64 vmemmap. Native guest accesses reach
/// these scratch frames, so engine-mediated exclusives must use them too.
#[cfg(feature = "linux-boot")]
const HOST_VMEM_LO: u64 = 0xffff_fdff_c000_0000;
#[cfg(feature = "linux-boot")]
const HOST_VMEM_BACK: u64 = 0x1e00_0000;
#[cfg(feature = "linux-boot")]
const HOST_VMEM_SIZE: u64 = 0x0200_0000;
/// Guest RAM pages holding the fixmap stage-1 tables. Host PTEs for the
/// fixmap window point at these pages (with our own x86 flags), so native
/// guest writes and stage-1 reads see the same bytes.
#[cfg(feature = "linux-boot")]
const BM_PUD_VA: u64 = 0xffff_8000_817f_d000;
#[cfg(feature = "linux-boot")]
const BM_PMD_VA: u64 = 0xffff_8000_817f_e000;
#[cfg(feature = "linux-boot")]
const BM_PTE_VA: u64 = 0xffff_8000_817f_f000;
#[cfg(feature = "linux-boot")]
const UART_BLOCK_OFFSET: usize = 96 * 4096;
/// Offset inside the bounce UART page the kernel's receive load is patched
/// to read. TX keeps using the real DR at 0x00, so an echoed byte can never
/// overwrite a staged receive byte.
const UART_RX_OFFSET: usize = 0xf00;
const GICR_BLOCK_OFFSET: usize = 64 * 4096;
const BOUNCE_PAGES: usize = 97;
const TABLE_PAGES: usize = 24;
#[cfg(feature = "linux-boot")]
static HOST_BOOT_SERVICES: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
static BOUNCE_PTR: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
static LINUX_MMU_READY: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
static LINUX_RAM_BASE: AtomicUsize = AtomicUsize::new(0);
static LINUX_RAM_SIZE: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
/// Host 4 KiB tables and guest `bm_pte` tables for the six 2 MiB blocks
/// that hold the arm64 fixmap (`pd_fix` indices 506..511).
#[cfg(feature = "linux-boot")]
const FIX_PD_FIRST: usize = 506;
#[cfg(feature = "linux-boot")]
const FIX_SLOTS: usize = 6;
#[cfg(feature = "linux-boot")]
static HOST_FIXMAP_PTS: [AtomicUsize; FIX_SLOTS] = [
    AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0),
    AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0),
];
#[cfg(feature = "linux-boot")]
static GUEST_FIXMAP_PTES: [AtomicUsize; FIX_SLOTS] = [
    AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0),
    AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0),
];
#[cfg(feature = "linux-boot")]
static HOST_FIXMAP_BACKING: [AtomicUsize; FIX_SLOTS] = [
    AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0),
    AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0),
];

#[cfg(any(feature = "linux-boot", feature = "diag"))]
static GPC_LOG: AtomicUsize = AtomicUsize::new(0);

#[cfg(any(feature = "linux-boot", feature = "diag"))]
pub fn reset_gpc_log() {
    GPC_LOG.store(0, Ordering::Relaxed);
}

// ---- Shadow paging ---------------------------------------------------------
// Native x86 blocks bypass the engine MMU. Guest ARM64 page-table writes must
// therefore be mirrored into *our* x86 tables. The mirror never copies ARM
// attribute bits: x86 treats several of them as reserved and faults with #PF.

/// Host huge-page bit, set internally by the 2 MiB granule. Caller flags are
/// ignored; this constant is exposed only for diagnostics and tests.
#[cfg(feature = "linux-boot")]
pub const SHADOW_FLAG_PS: u64 = 1 << 7;
#[cfg(feature = "linux-boot")]
const X86_PHYS_MASK: u64 = 0x000f_ffff_ffff_f000;
#[cfg(feature = "linux-boot")]
const ARM_PHYS_MASK_4K: u64 = 0x0000_ffff_ffff_f000;
#[cfg(feature = "linux-boot")]
const ARM_PHYS_MASK_2M: u64 = 0x0000_ffff_ffe0_0000;
#[cfg(feature = "linux-boot")]
const SHADOW_PENDING_LEN: usize = 64;
#[cfg(feature = "linux-boot")]
const SHADOW_PT_SLOTS: usize = 3;
/// Last user syscalls seen by the exception reporter.
#[cfg(feature = "linux-boot")]
static SVC_RING: [AtomicU64; 48] = [const { AtomicU64::new(0) }; 48];

/// write(2)-family syscalls seen; the run loop watches it to shorten its
/// slices while the kernel drains the tty onto the emulated PL011.
#[cfg(feature = "linux-boot")]
pub static CONSOLE_WRITES: AtomicU64 = AtomicU64::new(0);

/// Print the last eight syscalls (pc, nr, x0..x3) to the serial log.
#[cfg(feature = "linux-boot")]
pub fn dump_svc_ring() {
    crate::thunks::slog(b"SVC-RING\n");
    for slot in 0..8usize {
        crate::thunks::slog(b" SVC pc=0x");
        crate::thunks::slog_u64(SVC_RING[slot * 6].load(Ordering::Relaxed));
        crate::thunks::slog(b" nr=");
        crate::thunks::slog_u64(SVC_RING[slot * 6 + 1].load(Ordering::Relaxed));
        for i in 2..6usize {
            crate::thunks::slog(b" a");
            crate::thunks::slog_u64((i - 2) as u64);
            crate::thunks::slog(b"=0x");
            crate::thunks::slog_u64(SVC_RING[slot * 6 + i].load(Ordering::Relaxed));
        }
        crate::thunks::slog(b"\n");
    }
}

/// Forward bytes the guest's ttyAMA0 console driver wrote into the UART/// bounce page. After `ExitBootServices` firmware ConOut is gone, so guest
/// console text reaches the serial log through the same `slog` path as host
/// diagnostics. The driver polls TXFF, which stays clear, and writes DR; a
/// sentinel after each forwarded byte makes repeated characters visible.
#[cfg(feature = "linux-boot")]
pub fn poll_console() {
    let base = BOUNCE_PTR.load(Ordering::Relaxed) as u64;
    if base == 0 {
        return;
    }
    let uart = base.wrapping_add(UART_BLOCK_OFFSET as u64);
    // The driver clears the interrupt by writing ICR. Mirror that into the
    // status registers and, for RXINTR, back into FR's RXFE bit so the next
    // `pl011_rx_chars` loop stops when the FIFO is drained.
    unsafe {
        let icr = core::ptr::read_unaligned((uart + 0x44) as *const u32);
        if icr != 0 {
            let ris = core::ptr::read_unaligned((uart + 0x3c) as *const u32);
            let mis = core::ptr::read_unaligned((uart + 0x40) as *const u32);
            core::ptr::write_unaligned((uart + 0x3c) as *mut u32, (ris & !icr).to_le());
            core::ptr::write_unaligned((uart + 0x40) as *mut u32, (mis & !icr).to_le());
            core::ptr::write_unaligned((uart + 0x44) as *mut u32, 0u32.to_le());
            if icr & 0x10 != 0 {
                let fr = core::ptr::read_unaligned((uart + 0x18) as *const u32);
                core::ptr::write_unaligned((uart + 0x18) as *mut u32, (fr | 0x10).to_le());
            }
        }
    }
    let dr = uart as *mut u8;
    // SAFETY: the bounce block is host-owned RAM.
    let byte = unsafe { core::ptr::read_volatile(dr) };
    if byte == 0 || byte == 0xff {
        return;
    }
    unsafe { core::ptr::write_volatile(dr, 0xff) };
    // The driver wrote one byte into the transmit holding register. Mark
    // TXINTR in the raw and masked status registers of the bounce PL011 so
    // its interrupt handler drains the rest of the tty buffer, and ask the
    // run loop to inject the UART's SPI into the virtual GIC.
    unsafe {
        let ris = core::ptr::read_unaligned((uart + 0x3c) as *const u32);
        let mis = core::ptr::read_unaligned((uart + 0x40) as *const u32);
        core::ptr::write_unaligned((uart + 0x3c) as *mut u32, (ris | 0x20).to_le());
        core::ptr::write_unaligned((uart + 0x40) as *mut u32, (mis | 0x20).to_le());
    }
    UART_PENDING.store(1, Ordering::Relaxed);
    note_console_tx(byte);
    crate::thunks::console_putc(byte);
}

/// Track the console byte stream and answer the line editor's `ESC[6n`
/// cursor-position query, which it sends at every prompt and waits on
/// before reading a line. Called for every byte the guest transmits,
/// whether sampled from DR or forwarded at its store.
#[cfg(feature = "linux-boot")]
pub fn note_console_tx(byte: u8) {
    static WINDOW: AtomicUsize = AtomicUsize::new(0);
    let window = ((WINDOW.load(Ordering::Relaxed) << 8) | byte as usize) & 0xffff_ffff;
    WINDOW.store(window, Ordering::Relaxed);
    if window == 0x1b5b_366e {
        SHELL_READY.store(1, Ordering::Relaxed);
        push_terminal_response();
    }
}

/// Reply bytes for the line editor's `ESC[6n` cursor-position query.
#[cfg(feature = "linux-boot")]
static TERM_REPLY: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "linux-boot")]
static TERM_REPLY_LEN: AtomicUsize = AtomicUsize::new(0);

/// Queue `ESC[1;1R` for the guest's receive FIFO.
#[cfg(feature = "linux-boot")]
fn push_terminal_response() {
    if TERM_REPLY_LEN.load(Ordering::Relaxed) != 0 {
        return;
    }
    let mut packed = 0u64;
    for (i, b) in b"\x1b[1;1R".iter().enumerate() {
        packed |= (*b as u64) << (i * 8);
    }
    TERM_REPLY.store(packed, Ordering::Relaxed);
    TERM_REPLY_LEN.store(6, Ordering::Relaxed);
}

/// A terminal reply is being drained by the receive ISR. The poll must not
/// stage a user byte into the single mailbox slot while that sequence is in
/// flight, or the reply would be delivered with gaps and the line editor's
/// 50 ms `ESC [ row ; col R` parser would time out.
#[cfg(feature = "linux-boot")]
static TERM_ACTIVE: AtomicUsize = AtomicUsize::new(0);

/// Next queued terminal reply byte, if any. Only used to stage the first
/// byte of a reply; the rest are fed directly at the receive breakpoint.
#[cfg(feature = "linux-boot")]
pub fn take_terminal_response() -> Option<u8> {
    if RX_PENDING.load(Ordering::Relaxed) != 0 {
        // A user byte is already staged. Consuming the reply here would
        // lose its first byte when the single mailbox slot refuses the
        // stage; wait until that byte drains.
        return None;
    }
    let len = TERM_REPLY_LEN.load(Ordering::Relaxed);
    if len == 0 || TERM_ACTIVE.load(Ordering::Relaxed) != 0 {
        return None;
    }
    let packed = TERM_REPLY.load(Ordering::Relaxed);
    let index = 6 - len;
    TERM_REPLY_LEN.store(len - 1, Ordering::Relaxed);
    TERM_ACTIVE.store(1, Ordering::Relaxed);
    Some(((packed >> (index * 8)) & 0xff) as u8)
}

/// A reply sequence is being delivered inside one receive interrupt.
#[cfg(feature = "linux-boot")]
pub fn term_reply_active() -> bool {
    TERM_ACTIVE.load(Ordering::Relaxed) != 0
}

/// More reply bytes remain after the staged first one.
#[cfg(feature = "linux-boot")]
pub fn terminal_reply_pending() -> bool {
    TERM_REPLY_LEN.load(Ordering::Relaxed) != 0
}

/// Next reply byte for the receive ISR. Returns the byte and whether it is
/// the last one; the caller keeps the FIFO marked non-empty until then so
/// the whole sequence arrives within the line editor's poll window.
#[cfg(feature = "linux-boot")]
pub fn take_terminal_reply_byte() -> Option<(u8, bool)> {
    let len = TERM_REPLY_LEN.load(Ordering::Relaxed);
    if len == 0 {
        TERM_ACTIVE.store(0, Ordering::Relaxed);
        return None;
    }
    let packed = TERM_REPLY.load(Ordering::Relaxed);
    let index = 6 - len;
    TERM_REPLY_LEN.store(len - 1, Ordering::Relaxed);
    let byte = ((packed >> (index * 8)) & 0xff) as u8;
    let last = len == 1;
    if last {
        TERM_ACTIVE.store(0, Ordering::Relaxed);
    }
    Some((byte, last))
}

/// A byte reached the PL011 transmit register: the run loop delivers the
/// UART's SPI so the driver's interrupt handler drains the rest.
#[cfg(feature = "linux-boot")]
pub static UART_PENDING: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// The interactive line editor asked the terminal for its cursor position
/// (`ESC [ 6 n`). At this point the kernel's IRQ vectors and tty layer are
/// live, so the run loop can start delivering virtual interrupts.
#[cfg(feature = "linux-boot")]
pub static SHELL_READY: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// A receive byte is sitting in the bounce DR. The transmit drainer must not
/// mistake it for console output and replace it with its sentinel.
#[cfg(feature = "linux-boot")]
pub static RX_PENDING: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Host COM1 (the QEMU `-serial pty` backend) has a byte for the guest's
/// emulated PL011 receive FIFO.
#[cfg(feature = "linux-boot")]
pub fn host_serial_read() -> Option<u8> {
    if RX_PENDING.load(Ordering::Relaxed) != 0 {
        return None;
    }
    unsafe {
        let lsr: u8;
        core::arch::asm!("in al, dx", in("dx") 0x3fdu16, out("al") lsr,
            options(nostack, preserves_flags));
        if lsr & 1 == 0 {
            return None;
        }
        let byte: u8;
        core::arch::asm!("in al, dx", in("dx") 0x3f8u16, out("al") byte,
            options(nostack, preserves_flags));
        crate::thunks::slog(b"COM1-RX 0x");
        crate::thunks::slog_u64(byte as u64);
        crate::thunks::slog(b"\n");
        Some(byte)
    }
}

/// Stage `byte` in the bounce PL011 receive register and mark RXINTR so the
/// driver's interrupt handler takes it. Returns false before the bounce page
/// exists.
#[cfg(feature = "linux-boot")]
pub fn stage_guest_rx(byte: u8) -> bool {
    let base = BOUNCE_PTR.load(Ordering::Relaxed) as u64;
    if base == 0 {
        return false;
    }
    if RX_PENDING.load(Ordering::Relaxed) != 0 {
        return false;
    }
    let slot = base.wrapping_add(UART_BLOCK_OFFSET as u64);
    RX_PENDING.store(1, Ordering::Relaxed);
    unsafe {
        core::ptr::write_volatile((slot + UART_RX_OFFSET as u64) as *mut u8, byte);
        // RXFE must read clear while a byte is available.
        let fr = core::ptr::read_unaligned((slot + 0x18) as *const u32);
        core::ptr::write_unaligned((slot + 0x18) as *mut u32, (fr & !0x10u32).to_le());
        let ris = core::ptr::read_unaligned((slot + 0x3c) as *const u32);
        let mis = core::ptr::read_unaligned((slot + 0x40) as *const u32);
        core::ptr::write_unaligned((slot + 0x3c) as *mut u32, (ris | 0x10).to_le());
        core::ptr::write_unaligned((slot + 0x40) as *mut u32, (mis | 0x10).to_le());
    }
    true
}

/// The staged byte in the bounce PL011 receive mailbox, if one is pending.
#[cfg(feature = "linux-boot")]
pub fn pending_guest_rx() -> Option<u8> {
    if RX_PENDING.load(Ordering::Relaxed) == 0 {
        return None;
    }
    let base = BOUNCE_PTR.load(Ordering::Relaxed) as u64;
    if base == 0 {
        return None;
    }
    let slot = base.wrapping_add(UART_BLOCK_OFFSET as u64);
    Some(unsafe { core::ptr::read_volatile((slot + UART_RX_OFFSET as u64) as *const u8) })
}

/// The guest drained one RX byte from the bounce PL011: mark the FIFO empty
/// again so the driver's `pl011_fifo_to_tty` loop stops after this char.
#[cfg(feature = "linux-boot")]
pub fn uart_rx_drained() {
    let base = BOUNCE_PTR.load(Ordering::Relaxed) as u64;
    if base == 0 {
        return;
    }
    let slot = base.wrapping_add(UART_BLOCK_OFFSET as u64);
    RX_PENDING.store(0, Ordering::Relaxed);
    unsafe {
        core::ptr::write_volatile((slot + UART_RX_OFFSET as u64) as *mut u8, 0u8);
        let fr = core::ptr::read_unaligned((slot + 0x18) as *const u32);
        core::ptr::write_unaligned((slot + 0x18) as *mut u32, (fr | 0x10u32).to_le());
        let ris = core::ptr::read_unaligned((slot + 0x3c) as *const u32);
        let mis = core::ptr::read_unaligned((slot + 0x40) as *const u32);
        core::ptr::write_unaligned((slot + 0x3c) as *mut u32, (ris & !0x10u32).to_le());
        core::ptr::write_unaligned((slot + 0x40) as *mut u32, (mis & !0x10u32).to_le());
    }
}

/// Keep the guest's PL011 FIFO flagged non-empty between the bytes of a
/// terminal reply, or end the loop after the last one. The driver's ISR
/// re-reads FR before every character, so this is what lets all six reply
/// bytes arrive inside one interrupt and one 50 ms parser window.
#[cfg(feature = "linux-boot")]
pub fn uart_rx_reply_available(available: bool) {
    let base = BOUNCE_PTR.load(Ordering::Relaxed) as u64;
    if base == 0 {
        return;
    }
    let slot = base.wrapping_add(UART_BLOCK_OFFSET as u64);
    RX_PENDING.store(0, Ordering::Relaxed);
    unsafe {
        core::ptr::write_volatile((slot + UART_RX_OFFSET as u64) as *mut u8, 0u8);
        let fr = core::ptr::read_unaligned((slot + 0x18) as *const u32);
        let fr = if available { fr & !0x10u32 } else { fr | 0x10u32 };
        core::ptr::write_unaligned((slot + 0x18) as *mut u32, fr.to_le());
        if !available {
            let ris = core::ptr::read_unaligned((slot + 0x3c) as *const u32);
            let mis = core::ptr::read_unaligned((slot + 0x40) as *const u32);
            core::ptr::write_unaligned((slot + 0x3c) as *mut u32, (ris & !0x10u32).to_le());
            core::ptr::write_unaligned((slot + 0x40) as *mut u32, (mis & !0x10u32).to_le());
        }
    }
}

/// Page in the UEFI allocation used to store the global `ShadowMmu` object.
#[cfg(feature = "linux-boot")]
const SHADOW_OBJ_PAGE: usize = 23;
/// Canonical VA of the first 2 MiB fixmap block (PML4/PDPT index 511, PD
/// index `FIX_PD_FIRST`). Shifts alone give the non-canonical low-half form;
/// `contains()` needs the real high-half address the guest uses.
#[cfg(feature = "linux-boot")]
const FIX_WINDOW_BASE: u64 = 0xffff_ffff_ff40_0000;
#[cfg(feature = "linux-boot")]
const FIX_WINDOW_SIZE: u64 = 6 * TWO_MIB;

/// Build one host x86 4 KiB PTE. ARM attributes, x86-reserved high bits and
/// caller-supplied flags are all discarded: only the physical frame and
/// present/RW/user survive. `flags` is accepted for API compatibility.
#[cfg(feature = "linux-boot")]
pub const fn host_pte_word(phys: u64, flags: u64) -> u64 {
    let _ = flags;
    (phys & X86_PHYS_MASK) | 0x7
}

/// Build one host x86 2 MiB leaf PTE with the same sanitisation. The PS bit is
/// selected by the granule, never by caller flags.
#[cfg(feature = "linux-boot")]
pub const fn host_huge_pte_word(phys: u64, flags: u64) -> u64 {
    let _ = flags;
    (phys & X86_PHYS_MASK) | 0x87
}

#[cfg(feature = "linux-boot")]
const fn arm_pte_phys_4k(arm: u64) -> u64 {
    arm & ARM_PHYS_MASK_4K
}

#[cfg(feature = "linux-boot")]
const fn arm_pte_phys_2m(arm: u64) -> u64 {
    arm & ARM_PHYS_MASK_2M
}

/// Granularity of a shadow VA window. The fixmap window uses 4 KiB pages;
/// the ARM linear RAM alias uses 2 MiB leaves.
#[cfg(feature = "linux-boot")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowGranule {
    FourKiB,
    TwoMiB,
}

/// Host-side shadow paging layer for one contiguous VA window.
///
/// The struct owns the four-level x86 table pages that back the window. It
/// only ever writes table *data*: `map_page`, `unmap_page` and
/// `sync_from_guest_pte` queue an invalidation instead of executing `invlpg`
/// inside a native block (that faults in our context). `flush()` performs the
/// CR3 reload and must only be called from a safe run-loop boundary.
#[cfg(feature = "linux-boot")]
pub struct ShadowMmu {
    pml4: u64,
    pdpt: u64,
    pd: u64,
    pts: [u64; SHADOW_PT_SLOTS],
    pt_count: usize,
    window_base: u64,
    window_size: u64,
    granule: ShadowGranule,
    pending: [u64; SHADOW_PENDING_LEN],
    pending_len: usize,
    flush_all: bool,
    flushes: u64,
}

#[cfg(feature = "linux-boot")]
impl ShadowMmu {
    /// `pts` holds one 4 KiB PT page per 2 MiB block in the window. Pass an
    /// empty slice for a 2 MiB-granule window (its PD entries are leaves).
    pub fn new(
        pml4: u64,
        pdpt: u64,
        pd: u64,
        pts: &[u64],
        window_base: u64,
        window_size: u64,
        granule: ShadowGranule,
    ) -> Self {
        let mut pt_array = [0u64; SHADOW_PT_SLOTS];
        let count = pts.len().min(SHADOW_PT_SLOTS);
        pt_array[..count].copy_from_slice(&pts[..count]);
        Self {
            pml4,
            pdpt,
            pd,
            pts: pt_array,
            pt_count: count,
            window_base,
            window_size,
            granule,
            pending: [0; SHADOW_PENDING_LEN],
            pending_len: 0,
            flush_all: false,
            flushes: 0,
        }
    }

    fn align(&self, va: u64) -> u64 {
        match self.granule {
            ShadowGranule::FourKiB => va & !0xfff,
            ShadowGranule::TwoMiB => va & !(TWO_MIB - 1),
        }
    }

    fn base_pd_index(&self) -> usize {
        ((self.window_base >> 21) & 0x1ff) as usize
    }

    /// Whether `guest_va` lies inside this shadow window.
    pub fn contains(&self, guest_va: u64) -> bool {
        self.window_size != 0
            && guest_va >= self.window_base
            && guest_va.wrapping_sub(self.window_base) < self.window_size
    }

    unsafe fn read_entry(table: u64, index: usize) -> u64 {
        core::ptr::read_volatile(table.wrapping_add(index as u64 * 8) as *const u64)
    }

    unsafe fn write_entry(table: u64, index: usize, value: u64) {
        core::ptr::write_volatile(table.wrapping_add(index as u64 * 8) as *mut u64, value);
    }

    fn record_invalidation(&mut self, guest_va: u64) {
        if self.pending_len < SHADOW_PENDING_LEN {
            self.pending[self.pending_len] = self.align(guest_va);
            self.pending_len += 1;
        } else {
            // Ring overflow: the reload at the boundary flushes everything.
            self.flush_all = true;
        }
    }

    /// Number of queued per-page invalidations.
    pub fn pending_count(&self) -> usize {
        self.pending_len
    }

    /// True if a CR3 reload is required at the next safe boundary.
    pub fn needs_flush(&self) -> bool {
        self.flush_all || self.pending_len != 0
    }

    /// Reload CR3 from our PML4 and clear the invalidation ring.
    ///
    /// This is the only place that executes a translation invalidation. It
    /// must never be called from within a chained native block.
    pub fn flush(&mut self) -> u64 {
        let did_flush = u64::from(self.needs_flush());
        #[cfg(target_os = "uefi")]
        if did_flush != 0 && self.pml4 != 0 {
            unsafe {
                core::arch::asm!("mov cr3, {}", in(reg) self.pml4, options(nostack));
            }
        }
        self.pending_len = 0;
        self.flush_all = false;
        self.flushes = self.flushes.wrapping_add(did_flush);
        self.flushes
    }

    /// Total CR3 reloads performed by this instance (diagnostics).
    pub fn flush_count(&self) -> u64 {
        self.flushes
    }

    /// Map `guest_va` at `guest_phys` in the host x86 table.
    ///
    /// `flags` is accepted for API compatibility but ignored: PTE attributes
    /// are fixed to present/RW/user/cacheable, and the granule (not the caller)
    /// selects the 2 MiB PS bit. Returns false for an out-of-window VA or a
    /// missing PT page.
    pub fn map_page(&mut self, guest_va: u64, guest_phys: u64, flags: u64) -> bool {
        static MAPLOG: core::sync::atomic::AtomicUsize =
            core::sync::atomic::AtomicUsize::new(0);
        if MAPLOG.fetch_add(1, Ordering::Relaxed) < 12 {
            crate::thunks::slog(b"MAP-PAGE va=0x");
            crate::thunks::slog_u64(guest_va);
            crate::thunks::slog(b" pa=0x");
            crate::thunks::slog_u64(guest_phys);
            crate::thunks::slog(b"\n");
        }
        if !self.contains(guest_va) {
            return false;
        }
        // Device MMIO (GIC/UART) has no host MMIO behind it: every host
        // mapping of that physical range must reach the bounce frames the
        // device emulation and `poll_console` read, including the fixmap
        // slot the early console writes through before ioremap exists.
        let guest_phys = device_bounce_phys(guest_phys).unwrap_or(guest_phys);
        let pml4_i = ((guest_va >> 39) & 0x1ff) as usize;
        let pdpt_i = ((guest_va >> 30) & 0x1ff) as usize;
        let pd_i = ((guest_va >> 21) & 0x1ff) as usize;
        match self.granule {
            ShadowGranule::FourKiB => {
                let slot = pd_i.wrapping_sub(self.base_pd_index());
                if slot >= self.pt_count || self.pts[slot] == 0 {
                    return false;
                }
                let pt_i = ((guest_va >> 12) & 0x1ff) as usize;
                let pte = host_pte_word(guest_phys, flags);
                unsafe {
                    if Self::read_entry(self.pml4, pml4_i) != self.pdpt | 0x7 {
                        Self::write_entry(self.pml4, pml4_i, self.pdpt | 0x7);
                    }
                    if Self::read_entry(self.pdpt, pdpt_i) != self.pd | 0x7 {
                        Self::write_entry(self.pdpt, pdpt_i, self.pd | 0x7);
                    }
                    let pd_entry = self.pts[slot] | 0x7;
                    if Self::read_entry(self.pd, pd_i) != pd_entry {
                        Self::write_entry(self.pd, pd_i, pd_entry);
                    }
                    let pt = self.pts[slot];
                    if Self::read_entry(pt, pt_i) != pte {
                        Self::write_entry(pt, pt_i, pte);
                    }
                }
            }
            ShadowGranule::TwoMiB => {
                if guest_va & (TWO_MIB - 1) != 0 {
                    return false;
                }
                let pde = host_huge_pte_word(guest_phys, flags);
                unsafe {
                    if Self::read_entry(self.pml4, pml4_i) != self.pdpt | 0x7 {
                        Self::write_entry(self.pml4, pml4_i, self.pdpt | 0x7);
                    }
                    if Self::read_entry(self.pdpt, pdpt_i) != self.pd | 0x7 {
                        Self::write_entry(self.pdpt, pdpt_i, self.pd | 0x7);
                    }
                    if Self::read_entry(self.pd, pd_i) != pde {
                        Self::write_entry(self.pd, pd_i, pde);
                    }
                }
            }
        }
        self.record_invalidation(guest_va);
        true
    }

    /// Clear the host mapping for `guest_va` and queue its invalidation.
    pub fn unmap_page(&mut self, guest_va: u64) -> bool {
        if !self.contains(guest_va) {
            return false;
        }
        match self.granule {
            ShadowGranule::FourKiB => {
                let pd_i = ((guest_va >> 21) & 0x1ff) as usize;
                let slot = pd_i.wrapping_sub(self.base_pd_index());
                if slot >= self.pt_count || self.pts[slot] == 0 {
                    return false;
                }
                let pt_i = ((guest_va >> 12) & 0x1ff) as usize;
                unsafe { Self::write_entry(self.pts[slot], pt_i, 0) };
            }
            ShadowGranule::TwoMiB => {
                if guest_va & (TWO_MIB - 1) != 0 {
                    return false;
                }
                let pd_i = ((guest_va >> 21) & 0x1ff) as usize;
                unsafe { Self::write_entry(self.pd, pd_i, 0) };
            }
        }
        self.record_invalidation(guest_va);
        true
    }

    /// Mirror one guest ARM64 PTE word into the host x86 table.
    ///
    /// Only the ARM physical frame is consumed. ARM attribute/permission bits
    /// are discarded and rebuilt as x86 present/RW/user, so reserved-bit #PF
    /// cannot occur. A non-present or out-of-window descriptor unmaps the VA.
    pub fn sync_from_guest_pte(&mut self, guest_va: u64, guest_pte_word: u64) -> bool {
        if guest_pte_word & 1 == 0 {
            return self.unmap_page(guest_va);
        }
        let phys = match self.granule {
            ShadowGranule::FourKiB => arm_pte_phys_4k(guest_pte_word),
            ShadowGranule::TwoMiB => arm_pte_phys_2m(guest_pte_word),
        };
        self.map_page(guest_va, phys, 0)
    }
}

#[cfg(feature = "linux-boot")]
const _: () = assert!(core::mem::size_of::<ShadowMmu>() <= 4096);

/// Pointer to the installed shadow MMU. Agent hook for guest page-table write
/// traps: call `sync_from_guest_pte` on the returned instance.
#[cfg(feature = "linux-boot")]
pub fn shadow_mmu() -> Option<&'static mut ShadowMmu> {
    let ptr = SHADOW_PTR.load(Ordering::Acquire);
    if ptr == 0 {
        None
    } else {
        Some(unsafe { &mut *(ptr as *mut ShadowMmu) })
    }
}

/// Flush queued shadow invalidations. Call this ONLY from the run-loop
/// boundary in `src/linux.rs`, never from a native block or a trap handler.
#[cfg(feature = "linux-boot")]
pub fn flush_pending() -> u64 {
    if !linux_mmu_ready() {
        return 0;
    }
    match shadow_mmu() {
        Some(mmu) if mmu.needs_flush() => mmu.flush(),
        _ => 0,
    }
}

#[cfg(feature = "linux-boot")]
static SHADOW_PTR: AtomicUsize = AtomicUsize::new(0);

#[cfg(feature = "linux-boot")]
pub fn linux_mmu_ready() -> bool {
    LINUX_MMU_READY.load(Ordering::Relaxed) != 0
}

#[cfg(feature = "linux-boot")]
pub fn set_boot_services(bs: *mut BootServices) {
    HOST_BOOT_SERVICES.store(bs as usize, Ordering::Relaxed);
}

#[cfg(feature = "linux-boot")]
unsafe fn poke_u32(base: *mut u8, offset: usize, value: u32) {
    core::ptr::write_unaligned(base.add(offset).cast::<u32>(), value.to_le());
}

#[cfg(feature = "linux-boot")]
unsafe fn init_device_bounce(base: *mut u8) {
    // GICD_TYPER, GICD_PIDR2 at both v2 and v3 offsets.
    poke_u32(base, 0x0004, 0x08);
    poke_u32(base, 0x0008, 0x043b);
    for off in (0x0080..=0x00a0).step_by(4) {
        poke_u32(base, off, 0xffff_ffff);
    }
    poke_u32(base, 0x0fe8, 0x3b);
    poke_u32(base, 0xffe8, 0x3b);
    // One GICR: TYPER LAST and PIDR2.
    poke_u32(base, GICR_BLOCK_OFFSET + 0x0008, 1 << 4);
    poke_u32(base, GICR_BLOCK_OFFSET + 0x000c, 0);
    poke_u32(base, GICR_BLOCK_OFFSET + 0x0080, 0xffff_ffff);
    poke_u32(base, GICR_BLOCK_OFFSET + 0x0084, 0xffff_ffff);
    poke_u32(base, GICR_BLOCK_OFFSET + 0xff68, 0x3b);
    poke_u32(base, GICR_BLOCK_OFFSET + 0xffe8, 0x3b);
    // PL011 UARTFR: TXFE | RXFE.
    poke_u32(base, UART_BLOCK_OFFSET + 0x18, (1 << 7) | (1 << 4));
    // PL011 PrimeCell/Cell IDs, matching the QEMU virt UART (0x00041011).
    // Without them the AMBA bus binds no driver and there is no ttyAMA0.
    for (offset, value) in [
        (0xfe0, 0x11),
        (0xfe4, 0x10),
        (0xfe8, 0x04),
        (0xfec, 0x00),
        (0xff0, 0x0d),
        (0xff4, 0xf0),
        (0xff8, 0x05),
        (0xffc, 0xb1),
    ] {
        poke_u32(base, UART_BLOCK_OFFSET + offset, value);
    }
}

/// Install an x86 mapping for the ARM kernel's high-half linear window.
/// Returns false (leaving CR3 untouched) if UEFI cannot supply the pages.
#[cfg(feature = "linux-boot")]
pub unsafe fn install_linux_mmu(
    con: &Con,
    ram_base: u64,
    ram_size: usize,
    dtb_phys: u64,
) -> bool {
    let bs_ptr = HOST_BOOT_SERVICES.load(Ordering::Relaxed);
    if bs_ptr == 0 {
        con.puts(b"LINUX MMU: no BootServices\r\n");
        return false;
    }
    let bs = &*(bs_ptr as *mut BootServices);
    let allocate: AllocatePagesFn = core::mem::transmute::<usize, AllocatePagesFn>(bs.slot(3));
    // One extra empty PT page per 2 MiB block of the demand-mapped vmalloc
    // window. These tables must live outside guest RAM: the guest's linear map
    // covers the whole bank, so a translated linear access would otherwise
    // zero host page tables stored in the DTB-reserved pool.
    const VMALLOC_PT_PAGES: usize = 512 - 16;
    const CROSS_PAGES: usize = 2;
    let total_pages = TABLE_PAGES + BOUNCE_PAGES + VMALLOC_PT_PAGES + CROSS_PAGES;
    let mut tables = 0u64;
    if allocate(0, 2, total_pages, &mut tables) != SUCCESS || tables == 0 {
        con.puts(b"LINUX MMU: AllocatePages failed\r\n");
        return false;
    }
    let pml4 = tables;
    let pdpt = tables + 4096;
    let pd_gic = tables + 8192;
    let pd_ram = tables + 12288;
    let pd_ram_spill = tables + 4 * 4096;
    let pt_gic = tables + 5 * 4096;
    let pt_uart = tables + 6 * 4096;
    let pdpt_low = tables + 7 * 4096;
    let pt_fix = [
        tables + 8 * 4096,
        tables + 9 * 4096,
        tables + 10 * 4096,
        tables + 11 * 4096,
        tables + 12 * 4096,
        tables + 13 * 4096,
    ];
    let pd_fix = tables + 14 * 4096;
    let fix_backing = tables + 15 * 4096;
    let shadow_ptr = tables.wrapping_add(SHADOW_OBJ_PAGE as u64 * 4096);
    let bounce = tables + (TABLE_PAGES as u64) * 4096;
    let vm_pts = bounce + (BOUNCE_PAGES as u64) * 4096;
    let cross_pd = vm_pts + (VMALLOC_PT_PAGES as u64) * 4096;
    let cross_pt = cross_pd + 4096;
    BOUNCE_PTR.store(bounce as usize, Ordering::Relaxed);
    crate::thunks::slog(b"MMU-TABLES=0x");
    crate::thunks::slog_u64(tables);
    crate::thunks::slog(b" pd_fix=0x");
    crate::thunks::slog_u64(pd_fix);
    crate::thunks::slog(b" pt0=0x");
    crate::thunks::slog_u64(pt_fix[0]);
    crate::thunks::slog(b" pt5=0x");
    crate::thunks::slog_u64(pt_fix[5]);
    crate::thunks::slog(b"\n");
    crate::thunks::slog(b"BOUNCE-PTR=0x");
    crate::thunks::slog_u64(bounce);
    crate::thunks::slog(b"\n");
    core::ptr::write_bytes(tables as *mut u8, 0, total_pages * 4096);

    let mut cr3: u64 = 0;
    core::arch::asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack));
    let old_pml4 = cr3 & !0xfffu64;
    core::ptr::copy_nonoverlapping(old_pml4 as *const u8, pml4 as *mut u8, 4096);
    // Copy the PDPT behind firmware's pml4[511] as well. Our PDPT replaces
    // that entry, but its other descriptors still point at firmware's high-
    // half page tables until they are overwritten by our own mappings.
    let old_pdpt = core::ptr::read_volatile((old_pml4.wrapping_add(511 * 8)) as *const u64)
        & !0xfffu64;
    if old_pdpt != 0 {
        core::ptr::copy_nonoverlapping(old_pdpt as *const u8, pdpt as *mut u8, 4096);
    }

    let va_offset = LINEAR_ALIAS_BASE;
    LINUX_RAM_BASE.store(ram_base as usize, Ordering::Relaxed);
    LINUX_RAM_SIZE.store(ram_size, Ordering::Relaxed);
    FIX_DTB_PHYS.store(dtb_phys, Ordering::Relaxed);
    // Guest image window: 0xffff80008000_0000.
    let va_ram = HIGH_VA.wrapping_add(0x8000_0000);
    // The linear alias maps physical 0..2 GiB into the unused modules range.
    let va_gic = LINEAR_ALIAS_BASE.wrapping_add(0x0800_0000);
    let va_uart = LINEAR_ALIAS_BASE.wrapping_add(0x0900_0000);
    let pml4_index = ((va_ram >> 39) & 0x1ff) as usize;
    let pdpt_ram_index = ((va_ram >> 30) & 0x1ff) as usize;
    let pd_gic_index = ((va_gic >> 21) & 0x1ff) as usize;
    let pd_uart_index = ((va_uart >> 21) & 0x1ff) as usize;

    init_device_bounce(bounce as *mut u8);
    let set = |table: u64, index: usize, value: u64| unsafe {
        core::ptr::write((table as *mut u64).add(index), value)
    };
    set(pml4, pml4_index, pdpt | 0x7);
    // pdpt[0..2] hold the linear alias (phys 0..2 GiB); pdpt[2] holds the
    // guest image/vmalloc window. pdpt[3] stays empty so an access above the
    // 1 GiB vmalloc window faults instead of silently aliasing RAM.
    set(pdpt, 0, pd_gic | 0x7);
    set(pdpt, 1, pd_ram_spill | 0x7);
    set(pdpt, pdpt_ram_index, pd_ram | 0x7);
    // pdpt[3] normally stays empty, above the 1 GiB vmalloc window. Its
    // first two pages are the translation helper's crossing window.
    set(pdpt, 3, cross_pd | 0x7);
    set(cross_pd, 0, cross_pt | 0x7);
    CROSS_PT.store(cross_pt, Ordering::Relaxed);
    for i in 0..512usize {
        set(pd_gic, i, host_huge_pte_word(i as u64 * TWO_MIB, 0));
        set(
            pd_ram_spill,
            i,
            host_huge_pte_word(0x4000_0000u64.wrapping_add(i as u64 * TWO_MIB), 0),
        );
    }
    set(pd_gic, pd_gic_index, pt_gic | 0x7);
    set(pd_gic, pd_uart_index, pt_uart | 0x7);
    // GICD 64 KiB and GICR 128 KiB in the same 2 MiB VA block.
    for i in 0..16 {
        set(pt_gic, i, bounce.wrapping_add(i as u64 * 4096) | 0x7);
    }
    // GICR redistributor frames live at GICR_BASE (0x080a_0000), 0xa0000
    // above GICD. Map them at their true offsets in the same 2 MiB PT.
    let gicr_index = ((GICR_BASE - GICD_BASE) >> 12) as usize;
    for i in 0..32 {
        set(
            pt_gic,
            gicr_index + i,
            bounce.wrapping_add(GICR_BLOCK_OFFSET as u64 + i as u64 * 4096) | 0x7,
        );
    }
    set(pt_uart, 0, bounce.wrapping_add(UART_BLOCK_OFFSET as u64) | 0x7);
    // The arm64 fixmap sits in the last PML4 entry. Native code reads and
    // writes through those VAs directly, so a scratch alias would hide the
    // guest's own fixmap PTEs. Install 4 KiB tables for the three 2 MiB blocks
    // the kernel uses. Firmware's PML4 was copied verbatim above; pml4[511]
    // becomes our PDPT, whose copied entries keep the firmware high half
    // reachable until the console is switched off.
    set(pml4, 511, pdpt | 0x7);
    set(pdpt, 511, pd_fix | 0x7);
    // Pre-seed the one vmalloc 2 MiB leaf the kernel touches early. The
    // guest installs its own PTE later; a private zeroed host page keeps the
    // first native access from faulting while staying off guest RAM.
    const VM2_VA: u64 = 0xffff_ffff_c20d_0500;
    // Fixed 2 MiB-aligned frame outside guest RAM. It must stay below
    // POST_EBS_BASE: the JIT arena grows upward from there and overwrites
    // any fixed window inside [0x30000000, 0x40000000) with native code.
    let vm2_backing = 0x2000_0000u64;
    {
        core::ptr::write_bytes(vm2_backing as *mut u8, 0, 0x20_0000);
        let vm2_pte = vm2_backing | 0x8f;
        set(pd_fix, ((VM2_VA >> 21) & 0x1ff) as usize, vm2_pte);
        crate::thunks::slog(b"VM2-PRESEED va=0x");
        crate::thunks::slog_u64(VM2_VA);
        crate::thunks::slog(b" phys=0x");
        crate::thunks::slog_u64(vm2_backing);
        crate::thunks::slog(b" host_pte=0x");
        crate::thunks::slog_u64(vm2_pte);
        crate::thunks::slog(b"\n");

        // Build the matching guest hierarchy for that one 2 MiB block so
        // interpreted accesses translate to the same scratch backing.
        const GP0: u64 = 0x4142_a000; // swapper_pg_dir guest physical (TTBR1)
        let pgd_entry = GP0 + 511 * 8;
        let old_pgd = unsafe { core::ptr::read_volatile(pgd_entry as *const u64) };
        if old_pgd & 1 == 0 {
            if let Some(pdpt) = alloc_unreserved_pages(1) {
                unsafe { core::ptr::write_bytes(pdpt as *mut u8, 0, 4096) };
                let pgd_desc = pdpt | 0x3;
                let pud_desc = 0x0068_0000_0000_0000u64 | vm2_backing | 0x701;
                unsafe { core::ptr::write_volatile(pgd_entry as *mut u64, pgd_desc) };
                unsafe { core::ptr::write_volatile((pdpt + 511 * 8) as *mut u64, pud_desc) };
                crate::thunks::slog(b"GUEST-PT vmalloc va=0x");
                crate::thunks::slog_u64(VM2_VA);
                crate::thunks::slog(b" pgd=0x");
                crate::thunks::slog_u64(pgd_desc);
                crate::thunks::slog(b" pud=0x");
                crate::thunks::slog_u64(pud_desc);
                crate::thunks::slog(b"\n");
            }
        }
    }
    // Pre-seed host mappings for the ARM64 vmalloc window the kernel uses
    // while unflattening/sparsely populating memory. The backing and its page
    // tables must stay below POST_EBS_BASE; the bump arena grows upward and
    // overwrites fixed windows inside [0x30000000, 0x40000000). 16 x 2 MiB huge PTEs.
    {
        const VM_HI: u64 = HOST_VMEM_LO + HOST_VMEM_SIZE;
        // Page tables also have to sit below POST_EBS_BASE; the arena's
        // bump allocator reached the old 0x3ffe/0x3fff window during boot.
        const VM_PDPT: u64 = 0x2100_0000;
        const VM_PD: u64 = 0x2100_1000;
        core::ptr::write_bytes(VM_PDPT as *mut u8, 0, 4096);
        core::ptr::write_bytes(VM_PD as *mut u8, 0, 4096);
        core::ptr::write_bytes(HOST_VMEM_BACK as *mut u8, 0, HOST_VMEM_SIZE as usize);
        set(pml4, ((HOST_VMEM_LO >> 39) & 0x1ff) as usize, VM_PDPT | 0x7);
        set(VM_PDPT, ((HOST_VMEM_LO >> 30) & 0x1ff) as usize, VM_PD | 0x7);
        for i in 0..(HOST_VMEM_SIZE / 0x20_0000) {
            set(VM_PD, i as usize, HOST_VMEM_BACK.wrapping_add(i * 0x20_0000) | 0x87);
        }
        crate::thunks::slog(b"VMALLOC-MAP lo=0x"); crate::thunks::slog_u64(HOST_VMEM_LO);
        crate::thunks::slog(b" hi=0x"); crate::thunks::slog_u64(VM_HI);
        crate::thunks::slog(b" pte=0x"); crate::thunks::slog_u64(HOST_VMEM_BACK | 0x87);
        crate::thunks::slog(b"\n");
    }
    // The guest runs the idmap TTBR1-swap trampoline through its low 1:1
    // alias at 0x41427540. Ensure the host has a leaf for that one 4 KiB
    // page, without replacing firmware's existing low-half PML4 entry.
    {
        const TRAMP: u64 = 0x4142_7000;
        const SPARE: [u64; 3] = [0x2140_0000, 0x2140_1000, 0x2140_2000];
        let mut table = pml4;
        let mut spare = 0usize;
        let mut huge = false;
        for shift in [39u32, 30, 21] {
            let index = ((TRAMP >> shift) & 0x1ff) as usize;
            let entry = unsafe { core::ptr::read_volatile((table + index as u64 * 8) as *const u64) };
            if entry & 1 == 0 {
                let fresh = SPARE[spare];
                spare += 1;
                unsafe { core::ptr::write_bytes(fresh as *mut u8, 0, 4096) };
                set(table, index, fresh | 0x7);
                table = fresh;
            } else if entry & 0x80 != 0 {
                huge = true;
                break;
            } else {
                table = entry & 0x000f_ffff_ffff_f000;
            }
        }
        if !huge {
            set(table, ((TRAMP >> 12) & 0x1ff) as usize, TRAMP | 0x7);
        }
        crate::thunks::slog(b"IDMAP-TRAMP va=0x41427000 leaf=0x");
        crate::thunks::slog_u64(TRAMP | 0x7);
        crate::thunks::slog(b" huge=");
        crate::thunks::slog_u64(huge as u64);
        crate::thunks::slog(b"\n");
    }
    for (slot, table) in pt_fix.into_iter().enumerate() {
        HOST_FIXMAP_PTS[slot].store(table as usize, Ordering::Relaxed);
        set(pd_fix, FIX_PD_FIRST + slot, table | 0x7);
        // Until the guest installs a PTE for a slot, keep it backed by a
        // private UEFI page so an early fixmap access cannot #PF the host.
        let backing = fix_backing.wrapping_add(slot as u64 * 4096);
        HOST_FIXMAP_BACKING[slot].store(backing as usize, Ordering::Relaxed);
        for i in 0..512usize {
            set(table, i, backing | 0x7);
        }
    }
    // The shadow layer owns the fixmap hierarchy. Guest page-table writes are
    // mirrored through it; invalidation is queued, never done in-slice.
    let shadow = ShadowMmu::new(
        pml4,
        pdpt,
        pd_fix,
        &pt_fix,
        FIX_WINDOW_BASE,
        FIX_WINDOW_SIZE,
        ShadowGranule::FourKiB,
    );
    core::ptr::write(shadow_ptr as *mut ShadowMmu, shadow);
    SHADOW_PTR.store(shadow_ptr as usize, Ordering::Release);
    let shadow = &mut *(shadow_ptr as *mut ShadowMmu);
    // Pre-seed the DTB fixmap slot. The guest installs the same PTE when it
    // calls `fixmap_remap_fdt`, but if that write is lost or not mirrored in
    // time the native read of the FDT header must still reach our staged DTB.
    let fdt_slot = (((FIX_FDT_VA >> 21) & 0x1ff) as usize).saturating_sub(FIX_PD_FIRST);
    if fdt_slot < HOST_FIXMAP_PTS.len() {
        let index = ((FIX_FDT_VA >> 12) & 0x1ff) as usize;
        // The full-FDT remap spans `offset + size` bytes, so cover the next
        // page too; both point at the staged/patched DTB in guest RAM.
        for page in 0..2usize {
            shadow.map_page(
                FIX_FDT_VA.wrapping_add(page as u64 * 4096),
                dtb_phys.wrapping_add(page as u64 * 4096),
                0,
            );
        }
        let magic = core::ptr::read_volatile(dtb_phys as *const u32);
        crate::thunks::slog(b"DTB-HDR phys=");
        crate::thunks::slog_u64(dtb_phys);
        crate::thunks::slog(b" magic=");
        crate::thunks::slog_u64(magic as u64);
        let total = core::ptr::read_volatile((dtb_phys + 4) as *const u32);
        crate::thunks::slog(b" total=");
        crate::thunks::slog_u64(total.swap_bytes() as u64);
        crate::thunks::slog(b" slot=");
        crate::thunks::slog_u64(fdt_slot as u64);
        crate::thunks::slog(b" pte=");
        crate::thunks::slog_u64(index as u64);
        crate::thunks::slog(b"\n");
    }
    // Static guest image: 2 MiB leaves for every block wholly below
    // 0xffff80008200_0000.
    for i in 0..16usize {
        set(
            pd_ram,
            i,
            host_huge_pte_word(ram_base.wrapping_add(i as u64 * TWO_MIB), 0),
        );
    }
    // Block 16 contains the image tail (bss, init stack) plus the first vmap
    // stacks. Map only through `_end` with 4 KiB PTEs; everything above it
    // is resolved from the guest's stage-1 tables on demand.
    {
        const IMAGE_TAIL_BLOCK: usize = 16;
        const IMAGE_TAIL_PTES: usize = 0x120;
        let pt = vm_pts;
        let phys0 = ram_base.wrapping_add(IMAGE_TAIL_BLOCK as u64 * TWO_MIB);
        for j in 0..IMAGE_TAIL_PTES {
            set(pt, j, host_pte_word(phys0.wrapping_add(j as u64 * 4096), 0));
        }
        set(pd_ram, IMAGE_TAIL_BLOCK, pt | 0x7);
    }
    // The rest of the first 1 GiB vmalloc window gets an empty PT per 2 MiB
    // block. A native access fills the final PTE from the guest's stage-1
    // mapping; the PML4/PDPT/PD entries never change at run time.
    for i in 17..512usize {
        let pt = vm_pts.wrapping_add((i as u64 - 16) * 4096);
        set(pd_ram, i, pt | 0x7);
    }
    crate::thunks::slog(b"VMALLOC-PTS pd=0x");
    crate::thunks::slog_u64(pd_ram);
    crate::thunks::slog(b" vm_pts=0x");
    crate::thunks::slog_u64(vm_pts);
    crate::thunks::slog(b"\n");
    // Sparse usemap code also reads the same backing through the kernel's
    // vmemmap-style alias 0xffffffffef3ff000. Map that one 2 MiB block with
    // 4 KiB PTEs from the still-unused pdpt_low page.
    {
        const VMEM_ALIAS: u64 = 0xffff_ffff_ef3f_f000;
        const BACK: u64 = 0x2f20_0000;
        let pd_i = ((VMEM_ALIAS >> 21) & 0x1ff) as usize;
        core::ptr::write_bytes(pdpt_low as *mut u8, 0, 4096);
        for i in 0..512usize {
            set(pdpt_low, i, (BACK.wrapping_add(i as u64 * 4096)) | 0x7);
        }
        set(pd_fix, pd_i, pdpt_low | 0x7);
        crate::thunks::slog(b"VMEM-MAP va=0x"); crate::thunks::slog_u64(VMEM_ALIAS);
        crate::thunks::slog(b" pd=0x"); crate::thunks::slog_u64(pd_i as u64);
        crate::thunks::slog(b"\n");
    }
    // CR3 is installed once here. Every later relocation change is mirrored
    // into the shadow tables and made visible by `flush_pending()` at a
    // run-loop boundary.
    LINUX_PML4.store(pml4 as u64, Ordering::Relaxed);
    core::arch::asm!("mov cr3, {}", in(reg) pml4, options(nostack));
    // Verify the staged DTB is visible through the pre-seeded fixmap slot
    // before the guest scans it.
    let fixed_magic = unsafe { core::ptr::read_volatile(FIX_FDT_VA as *const u32) };
    crate::thunks::slog(b"FIXDTB va=0x");
    crate::thunks::slog_u64(FIX_FDT_VA);
    crate::thunks::slog(b" magic=0x");
    crate::thunks::slog_u64(fixed_magic as u64);
    crate::thunks::slog(b"\n");
    con.puts(b"LINUX MMU alias=");
    con.hex(va_offset, 16);
    con.puts(b" pml4=");
    con.hex(pml4, 16);
    con.puts(b"\r\n");
    LINUX_MMU_READY.store(1, Ordering::Relaxed);
    true
}

/// Emit bytes the kernel wrote into the aliased PL011 DR.
#[cfg(feature = "linux-boot")]
pub fn flush_linux_uart() {
    let base = BOUNCE_PTR.load(Ordering::Relaxed);
    if base == 0 {
        return;
    }
    let dr = unsafe { (base as *mut u8).add(UART_BLOCK_OFFSET) };
    let byte = unsafe { *dr };
    if byte != 0 {
        con().puts(&[byte]);
        unsafe { *dr = 0 };
    }
}

pub struct UefiHost {
    pub exec_base: usize,
    pub code_bytes: usize,
    pub tsc_hz: u64,
    /// The owning Machine's CPU, set immediately after Machine::new so
    /// nested run_image calls cannot leave a dangling global pointer.
    pub cpu: *const Cpu,
}

impl UefiHost {
    #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
    fn install_vm2_guest_pmd(&mut self) {
        use stela_engine::machine::system::Register as SysReg;
        const VA: u64 = 0xffff_ffff_c20d_0500;
        const BACK: u64 = 0x2000_0000;
        static DONE: AtomicBool = AtomicBool::new(false);
        if DONE.load(Ordering::Relaxed) || self.cpu.is_null() || !linux_mmu_ready() {
            return;
        }
        let mut table = unsafe { (*self.cpu).registers.get(SysReg::TTBR1_EL1, 0) }
            & 0x0000_ffff_ffff_f000;
        let mut bytes = [0u8; 8];
        for (index, shift) in [39u32, 30].iter().enumerate() {
            if !self.read_ram(table.wrapping_add(((VA >> shift) & 0x1ff) * 8), &mut bytes) {
                return;
            }
            let word = u64::from_le_bytes(bytes);
            if word & 3 != 3 {
                return;
            }
            table = word & 0x0000_ffff_ffff_f000;
            let _ = index;
        }
        let slot = table.wrapping_add(((VA >> 21) & 0x1ff) * 8);
        if !self.read_ram(slot, &mut bytes) {
            return;
        }
        let old = u64::from_le_bytes(bytes);
        if old & 1 != 0 {
            DONE.store(true, Ordering::Release);
            return;
        }
        let desc = 0x0068_0000_0000_0000u64 | BACK | 0x701;
        if self.write_ram(slot, &desc.to_le_bytes()) {
            DONE.store(true, Ordering::Release);
            crate::thunks::slog(b"GUEST-PMD-FIX va=0x");
            crate::thunks::slog_u64(VA);
            crate::thunks::slog(b" slot=0x");
            crate::thunks::slog_u64(slot);
            crate::thunks::slog(b" desc=0x");
            crate::thunks::slog_u64(desc);
            crate::thunks::slog(b"\n");
        }
    }

    /// Physical page of a guest `clear_page()` destination. Linear aliases
    /// are a direct subtraction; the fixmap window is walked through TTBR1.
    #[cfg(feature = "linux-boot")]
    pub fn clear_page_phys(&mut self, va: u64) -> Option<u64> {
        use stela_engine::machine::Host as _;
        let ram_base = LINUX_RAM_BASE.load(Ordering::Relaxed) as u64;
        let ram_size = LINUX_RAM_SIZE.load(Ordering::Relaxed) as u64;
        if (0xffff_0000_0000_0000..0xffff_8000_0000_0000).contains(&va) {
            let phys = va.wrapping_sub(0xffff_0000_0000_0000).wrapping_add(ram_base);
            if phys >= ram_base && phys.wrapping_sub(ram_base) < ram_size {
                return Some(phys & !0xfff);
            }
        }
        if (LINEAR_ALIAS_BASE..HIGH_VA + 0x8000_0000).contains(&va) {
            let phys = va.wrapping_sub(LINEAR_ALIAS_BASE);
            if phys >= ram_base && phys.wrapping_sub(ram_base) < ram_size {
                return Some(phys & !0xfff);
            }
        }
        // Rebuilt kernel: clear_page() destinations are fixmap VAs whose
        // guest PTE lives in bm_pte. Read that PTE from guest RAM and use
        // its PFN, never the host scratch leaf backing the fixmap slot.
        const BM_PTE_PHYS: u64 = 0x4174_f000;
        if va >= FIX_WINDOW_BASE
            && va.wrapping_sub(FIX_WINDOW_BASE) < FIX_WINDOW_SIZE
        {
            let slot = ((va >> 12) & 0x1ff) * 8;
            let ptep = BM_PTE_PHYS.wrapping_add(slot);
            let mut w = [0u8; 8];
            if self.read_ram(ptep, &mut w) {
                let pte = u64::from_le_bytes(w);
                if pte & 1 != 0 {
                    let phys = pte & 0x0000_ffff_ffff_f000;
                    if phys >= ram_base && phys.wrapping_sub(ram_base) < 0x3000_0000 {
                        static CFIX: AtomicUsize = AtomicUsize::new(0);
                        if CFIX.fetch_add(1, Ordering::Relaxed) < 16 {
                            crate::thunks::slog(b"CLEAR-FIX slot=0x");
                            crate::thunks::slog_u64(slot / 8);
                            crate::thunks::slog(b" pte=0x");
                            crate::thunks::slog_u64(pte);
                            crate::thunks::slog(b" phys=0x");
                            crate::thunks::slog_u64(phys);
                            crate::thunks::slog(b"\n");
                        }
                        return Some(phys);
                    }
                }
            }
        }
        if self.cpu.is_null() {
            return None;
        }
        let mut guest_walk = || -> Option<u64> {
            let mut table = unsafe { (*self.cpu).registers.get(Register::TTBR1_EL1, 0) }
                & 0x0000_ffff_ffff_f000;
            for shift in [39u32, 30, 21] {
                let mut word = [0u8; 8];
                if !self.read_ram(
                    table.wrapping_add(((va >> shift) & 0x1ff) * 8),
                    &mut word,
                ) {
                    return None;
                }
                let descriptor = u64::from_le_bytes(word);
                if descriptor & 3 != 3 {
                    return None;
                }
                table = descriptor & 0x0000_ffff_ffff_f000;
            }
            let mut word = [0u8; 8];
            if !self.read_ram(table.wrapping_add(((va >> 12) & 0x1ff) * 8), &mut word) {
                return None;
            }
            Some(u64::from_le_bytes(word) & 0x0000_ffff_ffff_f000)
        };
        if let Some(phys) = guest_walk() {
            return Some(phys);
        }
        // Rebuilt kernel clear_page() runs on fixmap VAs whose guest tables
        // are not yet mirrored into guest RAM at a slice boundary. The host
        // fixmap PTE already carries the true guest-RAM frame.
        if va >= FIX_WINDOW_BASE
            && va.wrapping_sub(FIX_WINDOW_BASE) < FIX_WINDOW_SIZE
        {
            let slot = ((va.wrapping_sub(FIX_WINDOW_BASE)) >> 21) as usize;
            if slot < HOST_FIXMAP_PTS.len() {
                let table = HOST_FIXMAP_PTS[slot].load(Ordering::Relaxed) as u64;
                if table != 0 {
                    let index = ((va >> 12) & 0x1ff) * 8;
                    let mut w = [0u8; 8];
                    if self.read_ram(table.wrapping_add(index), &mut w) {
                        let leaf = u64::from_le_bytes(w);
                        if leaf & 1 != 0 {
                            return Some((leaf & X86_PHYS_MASK) & !0xfff);
                        }
                    }
                }
            }
        }
        // The shadow MMU is authoritative for fixmap VAs whose guest PTE is
        // no longer valid in RAM. Fall back to the host x86 translation.
        let cr3: u64;
        unsafe { core::arch::asm!("mov {}, cr3", out(reg) cr3, options(nostack)) };
        let mut table = cr3 & 0x000f_ffff_ffff_f000;
        let mut leaf = 0u64;
        for shift in [39u32, 30, 21, 12] {
            leaf = unsafe {
                core::ptr::read_volatile(
                    (table.wrapping_add(((va >> shift) & 0x1ff) * 8)) as *const u64,
                )
            };
            if leaf & 1 == 0 || shift == 12 {
                break;
            }
            table = leaf & 0x000f_ffff_ffff_f000;
        }
        (leaf & 1 != 0).then_some(leaf & 0x000f_ffff_ffff_f000)
    }

    pub fn new(exec_base: usize, code_bytes: usize, tsc_hz: u64) -> Self {
        Self { exec_base, code_bytes, tsc_hz, cpu: core::ptr::null() }
    }

    /// Find the guest's `bm_pte` tables by walking its TTBR1 descriptors
    /// for the fixmap VA blocks. Native code must see the same pages.
    #[cfg(feature = "linux-boot")]
    fn discover_fixmap(&mut self, cpu: &stela_engine::machine::Cpu) {
        use stela_engine::machine::Host as _;
        for slot in 0..FIX_SLOTS {
            let pd = FIX_PD_FIRST + slot;
            let va = if slot == 0 {
                0xffff_ffff_ff5f_c000u64
            } else {
                (0x1ffu64 << 39) | (0x1ffu64 << 30) | ((pd as u64) << 21)
            };
            let mut table = cpu.registers.get(Register::TTBR1_EL1, 0) & 0x0000_ffff_ffff_f000;
            for shift in [39u32, 30, 21] {
                let mut word = [0u8; 8];
                if !self.read_ram(table.wrapping_add(((va >> shift) & 0x1ff) * 8), &mut word) {
                    break;
                }
                let entry = u64::from_le_bytes(word);
                if entry & 3 != 3 {
                    table = 0;
                    break;
                }
                table = entry & 0x0000_ffff_ffff_f000;
            }
            if table != 0 {
                GUEST_FIXMAP_PTES[slot].store(table as usize, Ordering::Relaxed);
            }
        }
    }

    /// Mirror the guest's fixmap PTEs into the host's 4 KiB tables. Each
    /// block's upper three descriptors are shared by all 512 slots, so only
    /// the final PTE is read per slot. Re-reading TTBR1 also follows the
    /// kernel if it replaces `swapper_pg_dir` during boot.
    #[cfg(feature = "linux-boot")]
    pub fn sync_fixmap(&mut self) {
        self.sync_fixmap_slots(&[0, 1, 2, 3, 4, 5]);
    }

    /// Mirror only the requested fixmap blocks. Page-table code writes one
    /// block at a time, so a full three-block refresh on every native block
    /// would cost far more than it buys.
    #[cfg(feature = "linux-boot")]
    pub fn sync_fixmap_slots(&mut self, slots: &[usize]) {
        use stela_engine::machine::Host as _;
        if self.cpu.is_null() {
            return;
        }
        let cpu = unsafe { &*(self.cpu as *const stela_engine::machine::Cpu) };
        let ttbr = cpu.registers.get(Register::TTBR1_EL1, 0) & 0x0000_ffff_ffff_f000;
        let mut shadow = shadow_mmu();
        for &slot in slots {
            let host = HOST_FIXMAP_PTS[slot].load(Ordering::Relaxed) as u64;
            if host == 0 {
                continue;
            }
            let pd = FIX_PD_FIRST + slot;
            let mut table = ttbr;
            for shift in [39u32, 30, 21] {
                let va = (0x1ffu64 << 39) | (0x1ffu64 << 30) | ((pd as u64) << 21);
                let mut word = [0u8; 8];
                if !self.read_ram(table.wrapping_add(((va >> shift) & 0x1ff) * 8), &mut word) {
                    table = 0;
                    break;
                }
                let entry = u64::from_le_bytes(word);
                if entry & 3 != 3 {
                    table = 0;
                    break;
                }
                table = entry & 0x0000_ffff_ffff_f000;
            }
            if table == 0 {
                table = GUEST_FIXMAP_PTES[slot].load(Ordering::Relaxed) as u64;
            }
            if table == 0 {
                continue;
            }
            GUEST_FIXMAP_PTES[slot].store(table as usize, Ordering::Relaxed);
            let backing = HOST_FIXMAP_BACKING[slot].load(Ordering::Relaxed) as u64;
            for i in 0..512usize {
                // The FDT window is pre-seeded at install time. Never let a
                // guest-side zero in bm_pte clear it at a slice boundary.
                if slot == 0 && (510..512).contains(&i) {
                    continue;
                }
                let mut word = [0u8; 8];
                if !self.read_ram(table.wrapping_add(i as u64 * 8), &mut word) {
                    continue;
                }
                let arm = u64::from_le_bytes(word);
                let va = FIX_WINDOW_BASE
                    .wrapping_add(slot as u64 * TWO_MIB)
                    .wrapping_add(i as u64 * 4096);
                // Only the PFN crosses into the host PTE; ARM attribute bits
                // are x86-reserved and would fault.
                let desired = if arm & 1 != 0 {
                    host_pte_word(device_bounce_phys(arm_pte_phys_4k(arm)).unwrap_or(arm_pte_phys_4k(arm)), 0)
                } else {
                    host_pte_word(backing, 0)
                };
                let pte = unsafe { (host.wrapping_add(i as u64 * 8)) as *mut u64 };
                if unsafe { core::ptr::read_volatile(pte) } != desired {
                    static MIRROR_LOG: AtomicUsize = AtomicUsize::new(0);
                    if slot == 0 && MIRROR_LOG.fetch_add(1, Ordering::Relaxed) < 24 {
                        crate::thunks::slog(b"FIXMAP-SLOT ");
                        crate::thunks::slog_u64(i as u64);
                        crate::thunks::slog(b" arm=0x");
                        crate::thunks::slog_u64(arm);
                        crate::thunks::slog(b" host=0x");
                        crate::thunks::slog_u64(desired);
                        crate::thunks::slog(b"\n");
                    }
                    if let Some(mmu) = shadow.as_deref_mut() {
                        if arm & 1 != 0 {
                            mmu.sync_from_guest_pte(va, arm);
                        } else {
                            mmu.map_page(va, backing, 0);
                        }
                    } else {
                        unsafe { core::ptr::write_volatile(pte, desired) };
                    }
                    // No in-slice invlpg: it faults here. The CR3 reload is
                    // deferred to `flush_pending()` at the run-loop boundary.
                }
            }
        }
    }

    /// Walk the guest's stage-1 table for a fallback page and log each
    /// descriptor. A zero descriptor means the guest cannot reach the page.
    #[cfg(feature = "linux-boot")]
    fn log_pool_stage1(&mut self, cpu: &stela_engine::machine::Cpu, phys: u64) {
        use stela_engine::machine::Host as _;
        let va = 0xffff_8000_0000_0000u64 | phys;
        let mut table = cpu.registers.get(Register::TTBR1_EL1, 0) & 0x0000_ffff_ffff_f000;
        crate::thunks::slog(b"PGMAP va=");
        crate::thunks::slog_u64(va);
        for &(shift, label) in &[(39u32, b"PGD" as &[u8]), (30, b"PUD"), (21, b"PMD")] {
            let mut word = [0u8; 8];
            if !self.read_ram(table.wrapping_add(((va >> shift) & 0x1ff) * 8), &mut word) {
                crate::thunks::slog(b" unreadable\n");
                return;
            }
            let entry = u64::from_le_bytes(word);
            crate::thunks::slog(b" ");
            crate::thunks::slog(label);
            crate::thunks::slog(b"=");
            crate::thunks::slog_u64(entry);
            if entry & 3 != 3 {
                break;
            }
            table = entry & 0x0000_ffff_ffff_f000;
        }
        crate::thunks::slog(b"\n");
    }
}

impl Host for UefiHost {
    fn read_ram(&mut self, physical: u64, buffer: &mut [u8]) -> bool {
        if buffer.is_empty() { return true; }
        unsafe {
            core::ptr::copy_nonoverlapping(physical as *const u8, buffer.as_mut_ptr(), buffer.len());
        }
        true
    }

    fn write_ram(&mut self, physical: u64, data: &[u8]) -> bool {
        #[cfg(feature = "linux-boot")]
        {
            static WRITES: AtomicUsize = AtomicUsize::new(0);
            if false && WRITES.fetch_add(1, Ordering::Relaxed) < 96 {
                let base = LINUX_RAM_BASE.load(Ordering::Relaxed) as u64;
                let word = data.get(..8).and_then(|s| s.try_into().ok()).map_or(0, u64::from_le_bytes);
                crate::thunks::slog(b"WR-RAM phys=0x");
                crate::thunks::slog_u64(physical);
                crate::thunks::slog(b" rel=0x");
                crate::thunks::slog_u64(physical.wrapping_sub(base));
                crate::thunks::slog(b" len=");
                crate::thunks::slog_u64(data.len() as u64);
                crate::thunks::slog(b" val=0x");
                crate::thunks::slog_u64(word);
                crate::thunks::slog(b"\n");
            }
        }
        if data.is_empty() { return true; }
        #[cfg(feature = "linux-boot")]
        {
            let dt = FIX_DTB_PHYS.load(Ordering::Relaxed);
            if dt != 0 && physical >= dt && physical < dt.wrapping_add(0x800) {
                static DTBW: AtomicUsize = AtomicUsize::new(0);
                if DTBW.fetch_add(1, Ordering::Relaxed) < 12 {
                    crate::thunks::slog(b"DTB-WRITE phys=0x");
                    crate::thunks::slog_u64(physical);
                    crate::thunks::slog(b" len=");
                    crate::thunks::slog_u64(data.len() as u64);
                    crate::thunks::slog(b" first=");
                    crate::thunks::slog_u64(data.get(..8).and_then(|s| s.try_into().ok()).map_or(0, u64::from_le_bytes));
                    crate::thunks::slog(b" pc=0x");
                    let pc = if self.cpu.is_null() { 0 } else { unsafe { (*self.cpu).pc } };
                    crate::thunks::slog_u64(pc);
                    crate::thunks::slog(b"\n");
                }
            }
        }
        unsafe {
            core::ptr::copy_nonoverlapping(data.as_ptr(), physical as *mut u8, data.len());
        }
        true
    }

    fn counter(&mut self) -> u64 {
        // The guest counter runs at half the TSC rate: 1.0 is 1 << 64 in the
        // 64.64 scale native count thunks use, and a saturated scale of
        // u64::MAX is minus one, so native reads would fall and clamp. Half
        // is exactly representable (1 << 63), and this reader then agrees
        // with those thunks.
        rdtsc() >> 1
    }

    fn tsc_counter(&self) -> Option<(u64, u64)> {
        if self.tsc_hz == 0 { return None; }
        // The base is 0, never this call's TSC: [`Host::counter`] is the raw
        // TSC, and a base that moved with each compiled block would reset
        // the count below `Count::last`, which clamps every native read to a
        // value that then stands still. The guest counter ticks at half the
        // TSC rate (the Linux chain sets it), a scale of exactly 1 << 63,
        // which a native read applies without the saturation 1.0 needs.
        let scaled = ((crate::host::counter_hz() as u128) << 64) / self.tsc_hz as u128;
        Some((0, scaled.min(1u128 << 63) as u64))
    }

    fn serialized_ticks_per_block(&self) -> u64 {
        // A translated block takes far longer than one TSC tick, so the
        // default one-tick-per-block bound would leave every serialized
        // slice in lag and freeze the guest counter. A high bound keeps the
        // guest's count on the host's real time, which Linux's entropy
        // collection and timers need.
        1 << 20
    }

    fn clock(&self) -> HostClock {
        let (ticks, scaled) = self.tsc_counter().unwrap_or((0, 1));
        HostClock {
            actual: ticks,
            reference: (ticks as u128 * scaled as u128 >> 64) as u64,
            counters: true,
            ..HostClock::default()
        }
    }
    fn arm_timer(&mut self, _deadline: Option<u64>) {}
    fn wait_for_interrupt(&mut self) { core::hint::spin_loop(); }
    fn set_regime(&mut self, regime: &Regime) {
        let controls = regime.controls;
        let previous = USER_TTBR0.swap(controls.ttbr0, Ordering::Relaxed);
        let previous_tcr = USER_TCR.swap(controls.tcr, Ordering::Relaxed);
        if previous != controls.ttbr0 || previous_tcr != controls.tcr {
            // A new TTBR0 (a context switch) or new walk geometry: cached
            // host addresses no longer describe the guest's mappings.
            user_tlb_clear();
        }
        USER_EL.store(regime.requester.el as u64, Ordering::Relaxed);
        USER_PAN.store(regime.requester.pan as u64, Ordering::Relaxed);
        USER_UNPRIV.store(regime.requester.unprivileged as u64, Ordering::Relaxed);
    }
    fn invalidate_translations(&mut self) {
        user_tlb_clear();
    }

    fn placement(&self) -> Placement { Placement::SplitLowerWindow }

    fn translation_helper(&self) -> Option<u64> {
        let slot = &TRANSLATION_HELPER_SLOT as *const AtomicU64 as u64;
        TRANSLATION_HELPER_SLOT.store(phx_translation_helper as usize as u64, Ordering::Relaxed);
        Some(slot)
    }

    fn guest_alias_phys(&self, va: u64) -> Option<u64> {
        // The host page tables map the vmemmap window with 2 MiB leaves onto
        // scratch below RAM. Native struct-page accesses reach those frames,
        // so an exclusive the engine performs must not walk the guest's
        // page tables to a different backing.
        if (HOST_VMEM_LO..HOST_VMEM_LO + HOST_VMEM_SIZE).contains(&va) {
            return Some(HOST_VMEM_BACK.wrapping_add(va - HOST_VMEM_LO));
        }
        let base = LINUX_RAM_BASE.load(Ordering::Relaxed) as u64;
        let size = LINUX_RAM_SIZE.load(Ordering::Relaxed) as u64;
        if base == 0 || size == 0 {
            return None;
        }
        // The ARM linear map starts at PAGE_OFFSET (0xffff0000_...): its
        // virtual address is `PAGE_OFFSET + phys - base`.
        if (0xffff_0000_0000_0000..0xffff_8000_0000_0000).contains(&va) {
            let phys = va.wrapping_sub(0xffff_0000_0000_0000).wrapping_add(base);
            return (phys >= base && phys - base < size).then_some(phys);
        }
        // Host alias window for physical 0..2 GiB.
        if (LINEAR_ALIAS_BASE..HIGH_VA + 0x8000_0000).contains(&va) {
            let phys = va.wrapping_sub(LINEAR_ALIAS_BASE);
            return (phys >= base && phys - base < size).then_some(phys);
        }
        // Static image pages. Everything past `_end` (vmalloc, vmap stacks)
        // must go through the guest's own stage-1 tables, never a by-VA
        // linear shortcut.
        if (0xffff_8000_8000_0000..IMAGE_VA_END).contains(&va) {
            let phys = va.wrapping_sub(0xffff_8000_4000_0000);
            return (phys >= base && phys - base < size).then_some(phys);
        }
        None
    }

    fn log_exclusive_alias(&mut self, va: u64, phys: u64) {
        static LOG: AtomicUsize = AtomicUsize::new(0);
        if LOG.fetch_add(1, Ordering::Relaxed) < 40 {
            crate::thunks::slog(b"EXCL-ACCEPT va=0x");
            crate::thunks::slog_u64(va);
            crate::thunks::slog(b" phys=0x");
            crate::thunks::slog_u64(phys);
            crate::thunks::slog(b"\n");
        }
    }

    fn code_window(&self) -> Option<CodeWindow> {
        Some(CodeWindow {
            exec: self.exec_base,
            write: self.exec_base,
            bytes: self.code_bytes,
        })
    }

    fn serialize_code(&mut self) {
        // A serializing instruction is required when publishing native code;
        // an SeqCst fence is not enough on x86.
        unsafe {
            core::arch::asm!(
                "push rbx",
                "cpuid",
                "pop rbx",
                inlateout("eax") 0u32 => _,
                lateout("ecx") _,
                lateout("edx") _,
                options(preserves_flags),
            );
        }
    }

    fn install(&mut self, _code: &[u8]) -> Result<NativeCode, InstallError> {
        Err(InstallError::Full)
    }
    fn patch(&mut self, _code: NativeCode, _bytes: &[u8]) {}
    fn discard_code(&mut self) {}

    unsafe fn execute(&mut self, code: NativeCode, guest: &mut GuestState) -> NativeExit {
        #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
        self.install_vm2_guest_pmd();
        #[cfg(feature = "linux-boot")]
        if !self.cpu.is_null() {
            let pc = (*self.cpu).pc;
            core::ptr::write_volatile(0x6_0000usize as *mut u64, pc);
            core::ptr::write_volatile(0x6_0008usize as *mut u64, guest.x.as_ptr() as u64);
            core::ptr::write_volatile(0x6_0010usize as *mut u64, core::ptr::addr_of!(guest.x[30]) as u64);
        }
        #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
        {
            use crate::linux::ShadowMmuBridge as _;
            // early_memremap() writes a guest fixmap PTE and reads through it
            // in the same run slice. Stage and commit guest PTE changes before
            // each native block so the kernel sees the real backing frame.
            crate::linux::sync_shadow_fixmap(self);
            self.flush_pending();
        }
        #[cfg(feature = "linux-boot")]
        if crate::host::linux_mmu_ready() && !self.cpu.is_null() {
            use stela_compiler::block::ExitKind;
            let pc = (*self.cpu).pc;
            // Original Alpine 6.12.115-0-virt early_pgtable_alloc. Supply a
            // zeroed page directly instead of letting memblock run dry; the
            // caller's LR is the proven return site (function +0x54 is the
            // success path after bl memblock_phys_alloc_range).
            #[cfg(target_os = "uefi")]
            if (0xffff_8000_8144_2d00..0xffff_8000_8144_2e50).contains(&pc) {
                static PG: AtomicUsize = AtomicUsize::new(0);
                if PG.fetch_add(1, Ordering::Relaxed) < 12 {
                    crate::thunks::slog(b"PT-GUEST pc=0x"); crate::thunks::slog_u64(pc);
                    crate::thunks::slog(b" nat=0x"); crate::thunks::slog_u64(code.0 as u64);
                    crate::thunks::slog(b"\n");
                }
            }
            #[cfg(target_os = "uefi")]
            let at_entry = pc == 0xffff_8000_8144_2dbc;
            #[cfg(target_os = "uefi")]
            if at_entry || (0xffff_8000_8144_2dbc..0xffff_8000_8144_2e10).contains(&pc) {
                let alias = 0xffff_8000_0000_0000u64
                    .wrapping_add(LINUX_RAM_BASE.load(Ordering::Relaxed) as u64);
                let mut sw = |off: u64| -> u64 {
                    let mut w = [0u8; 8];
                    let p = guest.sp.wrapping_add(off).wrapping_sub(alias);
                    if self.read_ram(p, &mut w) { u64::from_le_bytes(w) } else { 0 }
                };
                let mut key = (guest.x[0] as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    ^ sw(24).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    ^ sw(32).wrapping_mul(0x85eb_ca6b)
                    ^ sw(40).wrapping_mul(0xc2b2_ae35)
                    ^ sw(48);
                if key == 0 { key = 1; }
                let slot = (key as usize).wrapping_mul(0x9e37_79b9_7f4a_7c15) & (PTCACHE_SLOTS - 1);
                let mut phys = 0u64;
                let mut hit = false;
                for probe in 0..PTCACHE_SLOTS {
                    let s = (slot + probe) & (PTCACHE_SLOTS - 1);
                    let k = PTCACHE_KEYS[s].load(Ordering::Relaxed);
                    if k == key {
                        phys = PTCACHE_PHYS[s].load(Ordering::Relaxed);
                        hit = true;
                        break;
                    }
                    if k == 0 { break; }
                }
                if hit {
                    PTCACHE_HITS.fetch_add(1, Ordering::Relaxed);
                } else {
                    phys = match pool_page() {
                        Some(p) => p,
                        None => {
                            PGTABLE_POOL_EXHAUSTED.fetch_add(1, Ordering::Relaxed);
                            return NativeExit::Exit { next_pc: pc, kind: ExitKind::Return as u64 };
                        }
                    };
                    let _ = self.write_ram(phys, &[0u8; 4096]);
                    let s = (slot + PTCACHE_MISSES.fetch_add(1, Ordering::Relaxed) as usize)
                        & (PTCACHE_SLOTS - 1);
                    PTCACHE_PHYS[s].store(phys, Ordering::Relaxed);
                    PTCACHE_KEYS[s].store(key, Ordering::Release);
                }
                guest.x[0] = phys;
                let calls = PTCACHE_HITS.load(Ordering::Relaxed) + PTCACHE_MISSES.load(Ordering::Relaxed);
                if calls % 4096 == 0 || calls < 8 {
                    crate::thunks::slog(if hit { b"PTALLOC hit" } else { b"PTALLOC miss" });
                    crate::thunks::slog(b" key=0x"); crate::thunks::slog_u64(key);
                    crate::thunks::slog(b" phys=0x"); crate::thunks::slog_u64(phys);
                    crate::thunks::slog(b" hits=0x"); crate::thunks::slog_u64(PTCACHE_HITS.load(Ordering::Relaxed));
                    crate::thunks::slog(b" cursor=0x"); crate::thunks::slog_u64(PGTABLE_POOL_CURSOR.load(Ordering::Relaxed) as u64);
                    crate::thunks::slog(b"\n");
                }
                return if at_entry {
                    NativeExit::Exit { next_pc: guest.x[30], kind: ExitKind::Return as u64 }
                } else {
                    // Prologue already ran; continue on the success path so
                    // the function epilogue restores the stack correctly.
                    NativeExit::Exit { next_pc: 0xffff_8000_8144_2e10, kind: ExitKind::Direct as u64 }
                };
            }
            {
                let start = code.0 as u64;
                let end = start.wrapping_add(self.code_bytes as u64);
                const AT: u64 = 0x0000_7000_93a00;
                if start <= AT.wrapping_add(0x300) && end > AT {
                    static DUMP: AtomicUsize = AtomicUsize::new(0);
                    if DUMP.fetch_add(1, Ordering::Relaxed) == 0 {
                        crate::thunks::slog(b"FATAL-BLOCK guest=0x");
                        crate::thunks::slog_u64(pc);
                        crate::thunks::slog(b" native=0x");
                        crate::thunks::slog_u64(start);
                        for i in 0..256u64 {
                            let b = unsafe { core::ptr::read_volatile((AT.wrapping_sub(16).wrapping_add(i)) as *const u8) };
                            crate::thunks::slog_u64(b as u64);
                            crate::thunks::slog(b",");
                        }
                        crate::thunks::slog(b"\n");
                    }
                }
            }
            static CPG_LOG: AtomicUsize = AtomicUsize::new(0);
            if pc == 0xffff_8000_8003_9500
                && CPG_LOG.fetch_add(1, Ordering::Relaxed) < 40
            {
                crate::thunks::slog(b"CPG-ARGS pgd=0x");
                crate::thunks::slog_u64(guest.x[0]);
                crate::thunks::slog(b" phys=0x");
                crate::thunks::slog_u64(guest.x[1]);
                crate::thunks::slog(b" virt=0x");
                crate::thunks::slog_u64(guest.x[2]);
                crate::thunks::slog(b" size=0x");
                crate::thunks::slog_u64(guest.x[3]);
                crate::thunks::slog(b" prot=0x");
                crate::thunks::slog_u64(guest.x[4]);
                crate::thunks::slog(b" alloc=0x");
                crate::thunks::slog_u64(guest.x[5]);
                crate::thunks::slog(b" flags=0x");
                crate::thunks::slog_u64(guest.x[6]);
                crate::thunks::slog(b"\n");
            }
            // Rebuilt early_pgtable_alloc: return a pre-zeroed ring page
            // instead of consuming a fresh memblock page for every level.
            if pc == 0xffff_8000_813e_a19c {
                // Key from the caller's saved mapping arguments. These are
                // stable for the same logical table across repeated walks.
                let alias = 0xffff_8000_0000_0000u64.wrapping_add(
                    LINUX_RAM_BASE.load(Ordering::Relaxed) as u64,
                );
                let mut sw = |off: u64| -> u64 {
                    let mut w = [0u8; 8];
                    let p = guest.sp.wrapping_add(off).wrapping_sub(alias);
                    if self.read_ram(p, &mut w) { u64::from_le_bytes(w) } else { 0 }
                };
                let mut key = (guest.x[0] as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    ^ sw(24).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    ^ sw(32).wrapping_mul(0x85eb_ca6b)
                    ^ sw(40).wrapping_mul(0xc2b2_ae35)
                    ^ sw(48);
                if key == 0 { key = 1; }
                let slot = (key as usize).wrapping_mul(0x9e37_79b9_7f4a_7c15) & (PTCACHE_SLOTS - 1);
                let mut phys = 0u64;
                let mut hit = false;
                for probe in 0..PTCACHE_SLOTS {
                    let s = (slot + probe) & (PTCACHE_SLOTS - 1);
                    let k = PTCACHE_KEYS[s].load(Ordering::Relaxed);
                    if k == key {
                        phys = PTCACHE_PHYS[s].load(Ordering::Relaxed);
                        hit = true;
                        break;
                    }
                    if k == 0 { break; }
                }
                if hit {
                    PTCACHE_HITS.fetch_add(1, Ordering::Relaxed);
                } else {
                    phys = match pool_page() {
                        Some(p) => p,
                        None => return NativeExit::Exit {
                            next_pc: 0xffff_8000_813e_a19cu64,
                            kind: ExitKind::Return as u64,
                        },
                    };
                    self.write_ram(phys, &[0u8; 4096]);
                    let s = (slot + PTCACHE_MISSES.fetch_add(1, Ordering::Relaxed) as usize)
                        & (PTCACHE_SLOTS - 1);
                    PTCACHE_PHYS[s].store(phys, Ordering::Relaxed);
                    PTCACHE_KEYS[s].store(key, Ordering::Release);
                }
                guest.x[0] = phys;
                let calls = PTCACHE_HITS.load(Ordering::Relaxed)
                    + PTCACHE_MISSES.load(Ordering::Relaxed);
                if calls % 4096 == 0 {
                    crate::thunks::slog(b"PTCACHE ");
                    crate::thunks::slog(if hit { b"hit" } else { b"miss" });
                    crate::thunks::slog(b" key=0x");
                    crate::thunks::slog_u64(key);
                    crate::thunks::slog(b" phys=0x");
                    crate::thunks::slog_u64(phys);
                    crate::thunks::slog(b" hits=0x");
                    crate::thunks::slog_u64(PTCACHE_HITS.load(Ordering::Relaxed));
                    crate::thunks::slog(b"\n");
                }
                return NativeExit::Exit {
                    next_pc: guest.x[30],
                    kind: ExitKind::Return as u64,
                };
            }
            if (0xffff_8000_80bb_721c..0xffff_8000_80bb_7290).contains(&pc)
                || (0xffff_8000_80bf_5340..0xffff_8000_80bf_5390).contains(&pc)
            {
                let base = LINUX_RAM_BASE.load(Ordering::Relaxed) as u64;
                if let Some(phys) = self.clear_page_phys(guest.x[0])
                    .filter(|&p| p >= base && p.wrapping_sub(base) < 0x3000_0000)
                {
                    self.write_ram(phys, &[0u8; 4096]);
                    static FAST: AtomicUsize = AtomicUsize::new(0);
                    let n = FAST.fetch_add(1, Ordering::Relaxed);
                    if n % 1024 == 0 {
                        crate::thunks::slog(b"CLEAR-FAST #");
                        crate::thunks::slog_u64(n as u64);
                        crate::thunks::slog(b" va=0x");
                        crate::thunks::slog_u64(guest.x[0]);
                        crate::thunks::slog(b" phys=0x");
                        crate::thunks::slog_u64(phys);
                        crate::thunks::slog(b" curr=0x");
                        crate::thunks::slog_u64(guest.x[8]);
                        crate::thunks::slog(b" end=0x");
                        crate::thunks::slog_u64(guest.x[9]);
                        crate::thunks::slog(b" base=0x");
                        crate::thunks::slog_u64(guest.x[15]);
                        crate::thunks::slog(b"\n");
                    }
                    return NativeExit::Exit {
                        next_pc: guest.x[30],
                        kind: ExitKind::Return as u64,
                    };
                }
            }
        }
        #[cfg(all(feature = "diag", not(feature = "linux-boot")))]
        {
            let n = GPC_LOG.fetch_add(1, Ordering::Relaxed);
            if n < 200 {
                let cpu = self.cpu;
                let pc = if cpu.is_null() { 0 } else { unsafe { (*cpu).pc } };
                let mut word = [0u8; 4];
                let ok = self.read_ram(pc, &mut word);
                crate::thunks::slog(b"GPC ");
                crate::thunks::slog_u64(pc);
                crate::thunks::slog(b" word=");
                crate::thunks::slog_u64(if ok {
                    u32::from_le_bytes(word) as u64
                } else {
                    0
                });
                crate::thunks::slog(b"\n");
                for delta in [-32isize, -28, -24, -20, -16, -12, -8, -4, 4, 8, 12, 16, 20, 24, 28, 32] {
                    let address = (pc as i64).wrapping_add(delta as i64) as u64;
                    let mut bytes = [0u8; 4];
                    let ok = self.read_ram(address, &mut bytes);
                    crate::thunks::slog(b"WIN ");
                    crate::thunks::slog_u64(address);
                    crate::thunks::slog(b" ");
                    crate::thunks::slog_u64(if ok {
                        u32::from_le_bytes(bytes) as u64
                    } else {
                        0
                    });
                    crate::thunks::slog(b"\n");
                }
                if pc == 0x7880_1478 {
                    let mut slot = [0u8; 8];
                    let stack_word = if self.read_ram(guest.sp + 32, &mut slot) {
                        u64::from_le_bytes(slot)
                    } else {
                        0
                    };
                    let mut method = [0u8; 8];
                    let method_word = if self.read_ram(stack_word + 8, &mut method) {
                        u64::from_le_bytes(method)
                    } else {
                        0
                    };
                    crate::thunks::slog(b"CTX sp=");
                    crate::thunks::slog_u64(guest.sp);
                    crate::thunks::slog(b" x30=");
                    crate::thunks::slog_u64(guest.x[30]);
                    crate::thunks::slog(b" sp32=");
                    crate::thunks::slog_u64(stack_word);
                    crate::thunks::slog(b" method=");
                    crate::thunks::slog_u64(method_word);
                    crate::thunks::slog(b"\n");
                }
            }
        }
        #[cfg(feature = "linux-boot")]
        {
            let cpu = self.cpu;
            let pc = if cpu.is_null() { 0 } else { unsafe { (*cpu).pc } };
            // Sparse argument trace at __create_pgd_mapping entry. A near-
            // infinite loop here usually means virt/size is negative or a
            // huge range, not a slow body.
            static MAP_ARGS: AtomicUsize = AtomicUsize::new(0);
            static mut SEEN_ARGS: [[u64; 6]; 50] = [[0; 6]; 50];
            if false && (pc == 0xffff_8000_8003_b9f0 || pc == 0xffff_8000_8003_b2a8) {
                let tuple = [
                    guest.x[0], guest.x[1], guest.x[2], guest.x[3], guest.x[4], guest.x[5],
                ];
                let mut known = false;
                let count = MAP_ARGS.load(Ordering::Relaxed);
                for slot in unsafe { SEEN_ARGS.iter() }.take(count.min(50)) {
                    if *slot == tuple {
                        known = true;
                        break;
                    }
                }
                if !known {
                    let index = MAP_ARGS.fetch_add(1, Ordering::Relaxed);
                    if index < 50 {
                        unsafe {
                            core::ptr::write_volatile(
                                core::ptr::addr_of_mut!(SEEN_ARGS[index]),
                                tuple,
                            )
                        };
                        crate::thunks::slog(b"MAP-ARG #");
                        crate::thunks::slog_u64(index as u64);
                        for (label, value) in [
                            (b" pgd=" as &[u8], tuple[0]),
                            (b" phys=", tuple[1]),
                            (b" virt=", tuple[2]),
                            (b" size=", tuple[3]),
                            (b" prot=", tuple[4]),
                            (b" alloc=", tuple[5]),
                        ] {
                            crate::thunks::slog(label);
                            crate::thunks::slog_u64(value);
                        }
                        crate::thunks::slog(b"\n");
                    }
                }
            }
            // Compare what the guest sees through its fixmap pointer with
            // both the raw guest RAM bytes and our host x86 mirror PTE.
            static PTE_CMP: AtomicUsize = AtomicUsize::new(0);
            if false && pc == 0xffff_8000_8003_b658 && PTE_CMP.fetch_add(1, Ordering::Relaxed) < 24 {
                use stela_engine::machine::Host as _;
                let va = guest.x[4];
                let direct = unsafe { core::ptr::read_volatile(va as *const u64) };
                let mut table = (*self.cpu).registers.get(Register::TTBR1_EL1, 0)
                    & 0x0000_ffff_ffff_f000;
                for shift in [39u32, 30, 21] {
                    let mut word = [0u8; 8];
                    if !self.read_ram(
                        table.wrapping_add(((va >> shift) & 0x1ff) * 8),
                        &mut word,
                    ) {
                        break;
                    }
                    let descriptor = u64::from_le_bytes(word);
                    if descriptor & 3 != 3 {
                        break;
                    }
                    table = descriptor & 0x0000_ffff_ffff_f000;
                }
                let mut word = [0u8; 8];
                let window = if self.read_ram(
                    table.wrapping_add(((va >> 12) & 0x1ff) * 8),
                    &mut word,
                ) {
                    u64::from_le_bytes(word)
                } else {
                    0
                };
                let target_phys =
                    (window & 0x0000_ffff_ffff_f000).wrapping_add(va & 0xfff);
                let mut target_word = [0u8; 8];
                let raw = if self.read_ram(target_phys, &mut target_word) {
                    u64::from_le_bytes(target_word)
                } else {
                    0
                };
                let index = (va >> 12) & 0x1ff;
                let host_pt = HOST_FIXMAP_PTS[0].load(Ordering::Relaxed) as u64;
                let mirror = unsafe {
                    core::ptr::read_volatile((host_pt.wrapping_add(index * 8)) as *const u64)
                };
                crate::thunks::slog(b"PTE-CMP va=0x");
                crate::thunks::slog_u64(va);
                crate::thunks::slog(b" x5=0x");
                crate::thunks::slog_u64(guest.x[5]);
                crate::thunks::slog(b" direct=0x");
                crate::thunks::slog_u64(direct);
                crate::thunks::slog(b" raw=0x");
                crate::thunks::slog_u64(raw);
                crate::thunks::slog(b" mirror=0x");
                crate::thunks::slog_u64(mirror);
                crate::thunks::slog(b" window=0x");
                crate::thunks::slog_u64(window);
                crate::thunks::slog(b"\n");
            }
            // Sample the PTE write loop. x1 at +0x3b0 is the value just
            // read back from [x4], so it is the expected guest-RAM word.
            static PTE_SAMPLE: AtomicUsize = AtomicUsize::new(0);
            if pc == 0xffff_8000_8003_b658 {
                let n = PTE_SAMPLE.fetch_add(1, Ordering::Relaxed);
                let ptr = guest.x[4];
                let alias = 0xffff_8000_0000_0000u64
                    .wrapping_add(LINUX_RAM_BASE.load(Ordering::Relaxed) as u64);
                let phys = if ptr >= alias && ptr.wrapping_sub(alias) < 0x2000_0000 {
                    ptr.wrapping_sub(alias)
                } else {
                    0
                };
                crate::linux::PTE_WRITE_PHYS.store(phys, Ordering::Relaxed);
                crate::linux::PTE_WRITE_VALUE.store(guest.x[1], Ordering::Relaxed);
                if false && n % 512 == 0 {
                    let cr3: u64;
                    unsafe { core::arch::asm!("mov {}, cr3", out(reg) cr3, options(nostack)) };
                    let mut table = cr3 & 0x000f_ffff_ffff_f000;
                    let mut leaf = 0u64;
                    for shift in [39u32, 30, 21, 12] {
                        leaf = unsafe {
                            core::ptr::read_volatile(
                                (table.wrapping_add(((ptr >> shift) & 0x1ff) * 8)) as *const u64,
                            )
                        };
                        if leaf & 1 == 0 || shift == 12 { break; }
                        table = leaf & 0x000f_ffff_ffff_f000;
                    }
                    let direct = unsafe { core::ptr::read_volatile(ptr as *const u64) };
                    let mut word = [0u8; 8];
                    let back = (leaf & 0x000f_ffff_ffff_f000).wrapping_add(ptr & 0xfff);
                    let raw = if self.read_ram(back, &mut word) {
                        u64::from_le_bytes(word)
                    } else {
                        0
                    };
                    crate::thunks::slog(b"PTE-WR ptr=0x");
                    crate::thunks::slog_u64(ptr);
                    crate::thunks::slog(b" back=0x");
                    crate::thunks::slog_u64(back);
                    crate::thunks::slog(b" direct=0x");
                    crate::thunks::slog_u64(direct);
                    crate::thunks::slog(b" raw=0x");
                    crate::thunks::slog_u64(raw);
                    crate::thunks::slog(b" x86pte=0x");
                    crate::thunks::slog_u64(leaf);
                    crate::thunks::slog(b"\n");
                }
            }
            // Inner PTE loop state: does the mapped VA advance monotonically?
            static LOOP_STATE: AtomicUsize = AtomicUsize::new(0);
            if false && pc == 0xffff_8000_8003_b658 {
                let n = LOOP_STATE.fetch_add(1, Ordering::Relaxed);
                if n % 1024 == 0 {
                    crate::thunks::slog(b"MAP-LOOP #");
                    crate::thunks::slog_u64(n as u64);
                    for (label, value) in [
                        (b" x4=" as &[u8], guest.x[4]),
                        (b" x5=", guest.x[5]),
                        (b" x6=", guest.x[6]),
                        (b" x7=", guest.x[7]),
                        (b" x8=", guest.x[8]),
                        (b" x0=", guest.x[0]),
                        (b" x1=", guest.x[1]),
                    ] {
                        crate::thunks::slog(label);
                        crate::thunks::slog_u64(value);
                    }
                    crate::thunks::slog(b"\n");
                }
            }
            // The init_pmd() BUG_ON was NOPed at handoff. Record the two
            // descriptors it compared so a later failure can be attributed
            // to a stale old PMD rather than a bad new mapping.
            static PMD_BUG_LOG: AtomicUsize = AtomicUsize::new(0);
            if pc == 0xffff_8000_8003_b950
                && PMD_BUG_LOG.fetch_add(1, Ordering::Relaxed) < 16
            {
                crate::thunks::slog(b"PMD-BUG new=0x");
                crate::thunks::slog_u64(guest.x[19]);
                crate::thunks::slog(b" old=0x");
                crate::thunks::slog_u64(guest.x[21]);
                crate::thunks::slog(b"\n");
            }
            static CPG_LOG: AtomicUsize = AtomicUsize::new(0);
            if pc == 0xffff_8000_8003_b9f0 {
                let n = CPG_LOG.fetch_add(1, Ordering::Relaxed);
                if n % 64 == 0 && n < 64 * 40 {
                    crate::thunks::slog(b"CPG #");
                    crate::thunks::slog_u64(n as u64);
                    for i in 0..7u64 {
                        crate::thunks::slog(b" x");
                        crate::thunks::slog_u64(i);
                        crate::thunks::slog(b"=0x");
                        crate::thunks::slog_u64(guest.x[i as usize]);
                    }
                    crate::thunks::slog(b"\n");
                }
            }
            static MAP2_LOG: AtomicUsize = AtomicUsize::new(0);
            if pc == 0xffff_8000_8003_b2e0
                && MAP2_LOG.fetch_add(1, Ordering::Relaxed) < 48
            {
                crate::thunks::slog(b"MAP2 ");
                for i in 0..6u64 {
                    crate::thunks::slog(b" x");
                    crate::thunks::slog_u64(i);
                    crate::thunks::slog(b"=0x");
                    crate::thunks::slog_u64(guest.x[i as usize]);
                }
                crate::thunks::slog(b"\n");
            }
            static ALLOCS: AtomicUsize = AtomicUsize::new(0);
            if pc == 0xffff_8000_8144_2dbc {
                let n = ALLOCS.fetch_add(1, Ordering::Relaxed);
                use stela_engine::machine::Host as _;
                let alias = 0xffff_8000_0000_0000u64
                    .wrapping_add(LINUX_RAM_BASE.load(Ordering::Relaxed) as u64);
                let mut word = [0u8; 8];
                macro_rules! read_off {
                    ($offset:expr) => {{
                        let mut w = [0u8; 8];
                        let phys = guest.sp.wrapping_add($offset).wrapping_sub(alias);
                        if self.read_ram(phys, &mut w) { u64::from_le_bytes(w) } else { 0 }
                    }};
                }
                let pgd = read_off!(24u64);
                let virt = read_off!(40u64);
                let pidx = (virt >> 39) & 0x1ff;
                let uidx = (virt >> 30) & 0x1ff;
                let desc_ptr = pgd.wrapping_add(pidx * 8);
                let mut dbuf = [0u8; 8];
                let desc = if self.read_ram(desc_ptr, &mut dbuf) {
                    u64::from_le_bytes(dbuf)
                } else {
                    0
                };
                unsafe {
                    let slot = ALLOC_RING_INDEX.fetch_add(1, Ordering::Relaxed) % 64;
                    ALLOC_RING_PGD[slot].store(pidx, Ordering::Relaxed);
                    ALLOC_RING_PUD[slot].store(uidx, Ordering::Relaxed);
                    ALLOC_RING_DESC[slot].store(desc, Ordering::Relaxed);
                    ALLOC_RING_VIRT[slot].store(virt, Ordering::Relaxed);
                }
                if n < 24 || n % 4096 == 0 {
                    crate::thunks::slog(b"ALLOC-MAP #");
                    crate::thunks::slog_u64(n as u64);
                    crate::thunks::slog(b" lr=0x");
                    crate::thunks::slog_u64(guest.x[30]);
                    let mut fp = guest.sp;
                    for level in 0..4u64 {
                        let mut lr = [0u8; 8];
                        let mut nx = [0u8; 8];
                        let a = self.read_ram(fp.wrapping_sub(alias), &mut nx);
                        let b = self.read_ram(fp.wrapping_add(8).wrapping_sub(alias), &mut lr);
                        if !a || !b { break; }
                        let ret = u64::from_le_bytes(lr);
                        if ret == 0 { break; }
                        crate::thunks::slog(b" f");
                        crate::thunks::slog_u64(level);
                        crate::thunks::slog(b"=0x");
                        crate::thunks::slog_u64(ret);
                        let prev = u64::from_le_bytes(nx);
                        if prev == 0 || prev <= fp { break; }
                        fp = prev;
                    }
                    for off in [16u64, 24, 32, 40, 48, 56, 64, 72] {
                        crate::thunks::slog(b" s");
                        crate::thunks::slog_u64(off);
                        crate::thunks::slog(b"=0x");
                        crate::thunks::slog_u64(read_off!(off));
                    }
                    crate::thunks::slog(b"\n");
                }
                if n % 512 == 0 {
                    crate::thunks::slog(b"LOOPREG #");
                    crate::thunks::slog_u64(n as u64);
                    crate::thunks::slog(b" x19=0x");
                    crate::thunks::slog_u64(guest.x[19]);
                    crate::thunks::slog(b" x21=0x");
                    crate::thunks::slog_u64(guest.x[21]);
                    crate::thunks::slog(b" x23=0x");
                    crate::thunks::slog_u64(guest.x[23]);
                    crate::thunks::slog(b" x28=0x");
                    crate::thunks::slog_u64(guest.x[28]);
                    crate::thunks::slog(b" x2=0x");
                    crate::thunks::slog_u64(guest.x[2]);
                    crate::thunks::slog(b"\n");
                }
                let _ = word;
            }
            static ALLOC_RET: AtomicUsize = AtomicUsize::new(0);
            if false && pc == 0xffff_8000_8144_2e10 {
                let n = ALLOC_RET.fetch_add(1, Ordering::Relaxed);
                if n < 64 {
                    crate::thunks::slog(b"ALLOC-RET #");
                    crate::thunks::slog_u64(n as u64);
                    crate::thunks::slog(b" x0=0x");
                    crate::thunks::slog_u64(guest.x[0]);
                    crate::thunks::slog(b"\n");
                }
            }
            static KPTI_LOG: AtomicUsize = AtomicUsize::new(0);
            if false && ((0xffff_8000_8003_b2a8..0xffff_8000_8003_b420).contains(&pc)
                || (0xffff_8000_8143_aa00..0xffff_8000_8143_aa40).contains(&pc))
                && KPTI_LOG.fetch_add(1, Ordering::Relaxed) < 64
            {
                use stela_engine::machine::Host as _;
                crate::thunks::slog(b"KPTI pc=");
                crate::thunks::slog_u64(pc);
                crate::thunks::slog(b" x0=");
                crate::thunks::slog_u64(guest.x[0]);
                crate::thunks::slog(b" x1=");
                crate::thunks::slog_u64(guest.x[1]);
                crate::thunks::slog(b" x2=");
                crate::thunks::slog_u64(guest.x[2]);
                crate::thunks::slog(b" x3=");
                crate::thunks::slog_u64(guest.x[3]);
                crate::thunks::slog(b" x4=");
                crate::thunks::slog_u64(guest.x[4]);
                crate::thunks::slog(b" x5=");
                crate::thunks::slog_u64(guest.x[5]);
                crate::thunks::slog(b" x6=");
                crate::thunks::slog_u64(guest.x[6]);
                crate::thunks::slog(b" sp=");
                crate::thunks::slog_u64(guest.sp);
                if let Some(physical) = linux_linear_phys(guest.sp) {
                    let mut word = [0u8; 8];
                    let callback = if self.read_ram(physical + 104, &mut word) {
                        u64::from_le_bytes(word)
                    } else {
                        u64::MAX
                    };
                    crate::thunks::slog(b" slot=");
                    crate::thunks::slog_u64(callback);
                }
                crate::thunks::slog(b"\n");
            }
            static DELAY_LOG: AtomicUsize = AtomicUsize::new(0);
            if false && (pc == 0xffff_8000_80bf_5c2c || pc == 0xffff_8000_80bf_5ce0 || pc == 0xffff_8000_80bf_5dc0)
                && DELAY_LOG.fetch_add(1, Ordering::Relaxed) < 20
            {
                crate::thunks::slog(b"DELAY pc=");
                crate::thunks::slog_u64(pc);
                crate::thunks::slog(b" x0=");
                crate::thunks::slog_u64(guest.x[0]);
                crate::thunks::slog(b" x30=");
                crate::thunks::slog_u64(guest.x[30]);
                crate::thunks::slog(b"\n");
            }
        }
        #[cfg(feature = "linux-boot")]
        {
            let cpu = self.cpu;
            let pc = if cpu.is_null() { 0 } else { unsafe { (*cpu).pc } };
            static RET_LOG: AtomicUsize = AtomicUsize::new(0);
            if false && pc == 0xffff_8000_803b_42c && RET_LOG.fetch_add(1, Ordering::Relaxed) < 6 {
                crate::thunks::slog(b"ALLOC-RET x0=");
                crate::thunks::slog_u64(guest.x[0]);
                crate::thunks::slog(b"\n");
            }
        }
        #[cfg(feature = "linux-boot")]
        {
            let cpu = self.cpu;
            let pc = if cpu.is_null() { 0 } else { unsafe { (*cpu).pc } };
            static MEMSET_LOG: AtomicUsize = AtomicUsize::new(0);
            if false && pc == 0xffff_8000_80bf_87c8 && MEMSET_LOG.fetch_add(1, Ordering::Relaxed) < 8 {
                crate::thunks::slog(b"MEMSET dst=");
                crate::thunks::slog_u64(guest.x[8]);
                crate::thunks::slog(b" left=");
                crate::thunks::slog_u64(guest.x[2]);
                crate::thunks::slog(b" fill=");
                crate::thunks::slog_u64(guest.x[7]);
                crate::thunks::slog(b" lr=");
                crate::thunks::slog_u64(guest.x[30]);
                crate::thunks::slog(b"\n");
            }
        }
        #[cfg(feature = "linux-boot")]
        {
            let cpu = self.cpu;
            let pc = if cpu.is_null() { 0 } else { unsafe { (*cpu).pc } };
            static UD_LOG: AtomicUsize = AtomicUsize::new(0);
            if false && pc == 0xffff_8000_80bf_5dc0 && UD_LOG.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::thunks::slog(b"UDELAY-LIVE cycles=");
                crate::thunks::slog_u64(guest.x[0]);
                crate::thunks::slog(b" sp=");
                crate::thunks::slog_u64(guest.sp);
                use stela_engine::machine::Host as _;
                let mut word = [0u8; 8];
                let mut fp = guest.sp;
                for level in 0..4u64 {
                    let prev = if self.read_ram(fp, &mut word) { u64::from_le_bytes(word) } else { 0 };
                    let lr = if self.read_ram(fp.wrapping_add(8), &mut word) { u64::from_le_bytes(word) } else { 0 };
                    crate::thunks::slog(b" frame");
                    crate::thunks::slog_u64(level);
                    crate::thunks::slog(b" lr=");
                    crate::thunks::slog_u64(lr);
                    crate::thunks::slog(b"\n");
                    if prev == 0 || prev <= fp { break; }
                    fp = prev;
                }
            }
        }
        // The guest can rewrite a fixmap PTE and read through it inside one
        // chained native block. Mirroring only between `Machine::run` slices
        // leaves the host x86 table stale long enough for page-table walks
        // (notably `init_pte` in `paging_init`) to read an old PTE.
        #[cfg(feature = "linux-boot")]
        {
            let cpu = self.cpu;
            let pc = if cpu.is_null() { 0 } else { unsafe { (*cpu).pc } };
            // `__create_pgd_mapping_locked` reads PTEs through the `pte_set_fixmap`
            // window (block 506) immediately after writing them.
        }
        #[cfg(feature = "linux-boot")]
        {
            let pc = if self.cpu.is_null() { 0 } else { unsafe { (*self.cpu).pc } };
            static PINNED: AtomicUsize = AtomicUsize::new(0);
            if (0xffff_8000_8003_b2e0..0xffff_8000_8003_b360).contains(&pc)
                && {
                    let n = PINNED.fetch_add(1, Ordering::Relaxed);
                    n % 1024 == 0 && n < 1024 * 40
                }
            {
                use stela_engine::machine::Host as _;
                let pinned = unsafe {
                    core::ptr::read_unaligned(
                        (guest as *mut GuestState as *const u8).add(0xb8) as *const u64,
                    )
                };
                let mut word = [0u8; 8];
                let raw = if self.read_ram(pinned, &mut word) {
                    u64::from_le_bytes(word)
                } else {
                    0
                };
                let cpu_x23 = if self.cpu.is_null() { 0 } else { unsafe { (*self.cpu).state.x[23] } };
                crate::thunks::slog(b"PINNED pc=0x");
                crate::thunks::slog_u64(pc);
                crate::thunks::slog(b" slot=0x");
                crate::thunks::slog_u64(pinned);
                crate::thunks::slog(b" raw=0x");
                crate::thunks::slog_u64(raw);
                crate::thunks::slog(b" guestx23=0x");
                crate::thunks::slog_u64(guest.x[23]);
                crate::thunks::slog(b" cpux23=0x");
                crate::thunks::slog_u64(cpu_x23);
                crate::thunks::slog(b"\n");
            }
            static ENTERED: AtomicUsize = AtomicUsize::new(0);
            if (0xffff_8000_8003_b200..0xffff_8000_8003_b400).contains(&pc)
                && pc != 0xffff_8000_8003_b3a0
                && pc != 0xffff_8000_8003_b3ec
                && ENTERED.fetch_add(1, Ordering::Relaxed) < 200
            {
                crate::thunks::slog(b"NATIVE-ENTER pc=0x");
                crate::thunks::slog_u64(pc);
                crate::thunks::slog(b" x0=0x");
                crate::thunks::slog_u64(guest.x[0]);
                crate::thunks::slog(b" code=0x");
                crate::thunks::slog_u64(code.0 as u64);
                if pc == 0xffff_8000_8003_b2e0 {
                    static DUMPED: AtomicUsize = AtomicUsize::new(0);
                    if DUMPED.fetch_add(1, Ordering::Relaxed) == 0 {
                        crate::thunks::slog(b" bytes=");
                        let bytes = unsafe {
                            core::slice::from_raw_parts(code.0 as *const u8, 512)
                        };
                        for byte in bytes {
                            crate::thunks::slog_u64(*byte as u64);
                            crate::thunks::slog(b",");
                        }
                    }
                }
                crate::thunks::slog(b"\n");
            }
        }
        #[cfg(feature = "linux-boot")]
        {
            let start = code.0 as u64;
            let end = start.wrapping_add(self.code_bytes as u64);
            const FAULT_NATIVE: u64 = 0x0000_7000_2ab5;
            if start <= FAULT_NATIVE && end > FAULT_NATIVE {
                static BM: AtomicUsize = AtomicUsize::new(0);
                if false && BM.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::thunks::slog(b"BLKMAP native=0x");
                    crate::thunks::slog_u64(start);
                    crate::thunks::slog(b" end=0x");
                    crate::thunks::slog_u64(end);
                    crate::thunks::slog(b" guest=0x");
                    crate::thunks::slog_u64(if self.cpu.is_null() { 0 } else { unsafe { (*self.cpu).pc } });
                    crate::thunks::slog(b" x0=0x");
                    crate::thunks::slog_u64(guest.x[0]);
                    crate::thunks::slog(b" x1=0x");
                    crate::thunks::slog_u64(guest.x[1]);
                    crate::thunks::slog(b" x2=0x");
                    crate::thunks::slog_u64(guest.x[2]);
                    crate::thunks::slog(b"\n");
                }
            }
        }
        // A previous fault's record must never be mistaken for this block's.
        unsafe { reset_fault() };
        let exit = unsafe { uefi_enter_block(guest, code.0) };
        if exit.kind == FAULT_KIND {
            let fault = take_fault();
            let faults = NAT_FAULT_COUNT.fetch_add(1, Ordering::Relaxed);
            let offset = fault.rip.wrapping_sub(code.0 as u64) as usize;
            if faults < 64 || faults % 4096 == 0 {
                crate::thunks::slog(b"NAT-FAULT rip=0x");
                crate::thunks::slog_u64(fault.rip);
                crate::thunks::slog(b" off=0x");
                crate::thunks::slog_u64(offset as u64);
                crate::thunks::slog(b" trap=");
                crate::thunks::slog_u64(fault.trap);
                crate::thunks::slog(b"\n");
            }
            // Diagnostic: the fault's host GPRs settled into a guest frame.
            static REGS_LOG: AtomicUsize = AtomicUsize::new(0);
            if REGS_LOG.fetch_add(1, Ordering::Relaxed) < 8 {
                use stela_compiler::x86_64::pinned::settle;
                let mut staged = guest.clone();
                settle(&HostGprSnapshot::legacy(fault.gprs), &mut staged);
                let alias = 0xffff_8000_0000_0000u64;
                let ram = crate::host::linux_ram_base();
                let phys = |va: u64| va.wrapping_sub(alias).wrapping_sub(ram);
                let readable = |va: u64| -> bool {
                    va >= alias && phys(va) < 0x8000_0000
                };
                macro_rules! rd64 {
                    ($va:expr) => {{
                        let p = phys($va);
                        let mut w = [0u8; 8];
                        if p < 0x8000_0000 && self.read_ram(p, &mut w) {
                            u64::from_le_bytes(w)
                        } else { 0 }
                    }};
                }
                let x = &staged.x;
                crate::thunks::slog(b"NAT-REGS far=0x");
                crate::thunks::slog_u64(fault.cr2);
                for i in [0usize, 1, 19, 22] {
                    crate::thunks::slog(b" x");
                    crate::thunks::slog_u64(i as u64);
                    crate::thunks::slog(b"=0x");
                    crate::thunks::slog_u64(x[i]);
                }
                crate::thunks::slog(b" sp=0x");
                crate::thunks::slog_u64(staged.sp);
                crate::thunks::slog(b" x29=0x");
                crate::thunks::slog_u64(x[29]);
                crate::thunks::slog(b" x30=0x");
                crate::thunks::slog_u64(x[30]);
                crate::thunks::slog(b"\n");
                for start in (0..31).step_by(8) {
                    crate::thunks::slog(b"NAT-X ");
                    for i in start..(start + 8).min(31) {
                        crate::thunks::slog_u64(i as u64);
                        crate::thunks::slog(b"=0x");
                        crate::thunks::slog_u64(x[i]);
                        crate::thunks::slog(b" ");
                    }
                    crate::thunks::slog(b"\n");
                }
                let idx_va = x[22].wrapping_add(6720);
                let idx_p = phys(idx_va);
                let mut idx_bytes = [0u8; 8];
                let idx_ok = idx_p < 0x8000_0000
                    && self.read_ram(idx_p, &mut idx_bytes);
                let idx_s32 = if idx_ok {
                    i32::from_le_bytes(idx_bytes[..4].try_into().unwrap()) as i64 as u64
                } else { u64::MAX };
                crate::thunks::slog(b"NAT-FIELD idxva=0x");
                crate::thunks::slog_u64(idx_va);
                crate::thunks::slog(b" phys=0x");
                crate::thunks::slog_u64(idx_p);
                crate::thunks::slog(b" s32=");
                crate::thunks::slog_u64(idx_s32);
                crate::thunks::slog(b" raw8=0x");
                crate::thunks::slog_u64(if idx_ok {
                    u64::from_le_bytes(idx_bytes)
                } else { 0 });
                crate::thunks::slog(b"\n");
                let flags = if readable(x[19]) { rd64!(x[19]) } else { 0 };
                let memcg = if readable(x[19]) { rd64!(x[19].wrapping_add(56)) } else { 0 };
                let node_va = 0xffff_8000_818c_d1e0u64
                    .wrapping_add((flags >> 62).wrapping_mul(8));
                crate::thunks::slog(b"NAT-OBJ x0map=");
                crate::thunks::slog_u64(readable(x[0]) as u64);
                crate::thunks::slog(b" x0[0]=0x");
                crate::thunks::slog_u64(if readable(x[0]) { rd64!(x[0]) } else { 0 });
                crate::thunks::slog(b" x0[d6]=0x");
                crate::thunks::slog_u64(if readable(x[0]) {
                    rd64!(x[0].wrapping_add(0xd6 * 8))
                } else { 0 });
                crate::thunks::slog(b" x19flags=0x");
                crate::thunks::slog_u64(flags);
                crate::thunks::slog(b" memcg_data=0x");
                crate::thunks::slog_u64(memcg);
                crate::thunks::slog(b" nodeva=0x");
                crate::thunks::slog_u64(node_va);
                crate::thunks::slog(b" nodephys=0x");
                crate::thunks::slog_u64(phys(node_va));
                crate::thunks::slog(b" node=0x");
                crate::thunks::slog_u64(if readable(node_va) { rd64!(node_va) } else { 0 });
                crate::thunks::slog(b"\n");
            }
            let (cause, trap, error_code) = if fault.trap == 14 {
                // #PF the resolver did not claim. If the guest's own walk
                // reports a translation fault, project it as a guest data
                // abort (the vmalloc fault handler maps the page and retries).
                match take_pf_guest_level() {
                    Some(level) => (
                        FaultCause::Guest(stela_engine::machine::mmu::Fault {
                            kind: stela_engine::machine::mmu::FaultKind::Translation,
                            level,
                            second_stage: None,
                        }),
                        14u16,
                        fault.error,
                    ),
                    None => (FaultCause::NonCanonical, 14u16, fault.error),
                }
            } else if fault.trap == 13 {
                // #GP from an x86 non-canonical address: the guest touched
                // 0xffff0000_... or another tag range this host cannot map.
                (FaultCause::NonCanonical, 13u16, fault.error)
            } else {
                (FaultCause::InvalidOpcode, 6u16, 0)
            };
            return NativeExit::Fault(NativeFault {
                origin: NativeFaultOrigin::Exception,
                offset,
                address: fault.cr2,
                write: fault.error & 2 != 0,
                cause,
                trap,
                error_code,
                spills: HostSpillSnapshot::new(),
                registers: HostGprSnapshot::legacy(fault.gprs),
            });
        }
        NativeExit::Exit { next_pc: exit.next_pc, kind: exit.kind }
    }

    fn report(&mut self, event: &Event) {
        let con_ptr = CON.load(Ordering::Relaxed);
        if con_ptr == 0 && !crate::host::linux_mmu_ready() { return; }
        // BRK hooks still need to run after the Linux PML4 is loaded, but
        // firmware ConOut is no longer safe to call there.
        let con = if crate::host::linux_mmu_ready() {
            Con(core::ptr::null_mut())
        } else {
            Con(con_ptr as *mut crate::efi::TextOut)
        };
        if let Event::Exception { syndrome, return_address, fault_address, .. } = event {
            let class = *syndrome >> 26;
            #[cfg(feature = "linux-boot")]
            {
                if class == 0x15 {
                    // Keep the last syscalls in a small ring; the PC-HB dump
                    // shows where userspace stopped when the machine idles.
                    static SVC_AT: AtomicUsize = AtomicUsize::new(0);
                    let at = SVC_AT.fetch_add(1, Ordering::Relaxed);
                    if !self.cpu.is_null() {
                        let cpu = unsafe { &*self.cpu };
                        let slot = at & 7;
                        SVC_RING[slot * 6].store(*return_address, Ordering::Relaxed);
                        SVC_RING[slot * 6 + 1].store(cpu.state.x[8], Ordering::Relaxed);
                        SVC_RING[slot * 6 + 2].store(cpu.state.x[0], Ordering::Relaxed);
                        SVC_RING[slot * 6 + 3].store(cpu.state.x[1], Ordering::Relaxed);
                        SVC_RING[slot * 6 + 4].store(cpu.state.x[2], Ordering::Relaxed);
                        SVC_RING[slot * 6 + 5].store(cpu.state.x[3], Ordering::Relaxed);
                        // write(2), writev(2), pwrite64(2): the console
                        // output path follows, and the run loop shortens
                        // slices so every byte written to UART DR is seen.
                        if matches!(cpu.state.x[8], 64 | 66 | 68) {
                            CONSOLE_WRITES.fetch_add(1, Ordering::Relaxed);
                            // User space writes to the console: IRQ vectors
                            // and the tty layer are live, arm the UART.
                            SHELL_READY.store(1, Ordering::Relaxed);
                        }
                        // A process is waiting on stdin: the line editor,
                        // getty or the shell is up. Arm the receive path.
                        if cpu.state.x[8] == 63 && (cpu.state.x[0] as i64) <= 0 {
                            SHELL_READY.store(1, Ordering::Relaxed);
                        }
                    }
                }
                // A fault taken from EL0: the user PC, its code and the
                // registers it read identify the failing access.
                if *return_address < 0x0001_0000_0000_0000
                    && (class == 0x20 || class == 0x24)
                {
                    static UFAULTS: core::sync::atomic::AtomicUsize =
                        core::sync::atomic::AtomicUsize::new(0);
                    if UFAULTS.fetch_add(1, Ordering::Relaxed) < 6 && !self.cpu.is_null() {
                        let cpu = unsafe { &*self.cpu };
                        let pc = *return_address;
                        crate::thunks::slog(b"UFAULT pc=0x");
                        crate::thunks::slog_u64(pc);
                        crate::thunks::slog(b" sp=0x");
                        crate::thunks::slog_u64(cpu.state.sp);
                        for i in 0..8usize {
                            crate::thunks::slog(b" x");
                            crate::thunks::slog_u64(i as u64);
                            crate::thunks::slog(b"=0x");
                            crate::thunks::slog_u64(cpu.state.x[i]);
                        }
                        crate::thunks::slog(b" x29=0x");
                        crate::thunks::slog_u64(cpu.state.x[29]);
                        crate::thunks::slog(b" x30=0x");
                        crate::thunks::slog_u64(cpu.state.x[30]);
                        crate::thunks::slog(b" tcr=0x");
                        crate::thunks::slog_u64(USER_TCR.load(Ordering::Relaxed));
                        crate::thunks::slog(b" ttbr0=0x");
                        crate::thunks::slog_u64(USER_TTBR0.load(Ordering::Relaxed));
                        crate::thunks::slog(b"\n");
                        let ttbr0 = USER_TTBR0.load(Ordering::Relaxed);
                        let tcr = USER_TCR.load(Ordering::Relaxed);
                        if let Some((pa, ap1, ap2)) = user_walk(ttbr0, tcr, pc) {
                            let base = pa | (pc & 0xfff);
                            let w0 = user_phys_word(base);
                            let w1 = user_phys_word(base.wrapping_add(8));
                            crate::thunks::slog(b"UCODE pa=0x");
                            crate::thunks::slog_u64(base);
                            crate::thunks::slog(b" ap=");
                            crate::thunks::slog_u64(u64::from(ap1) | (u64::from(ap2) << 1));
                            crate::thunks::slog(b" w0=0x");
                            crate::thunks::slog_u64(w0);
                            crate::thunks::slog(b" w1=0x");
                            crate::thunks::slog_u64(w1);
                            crate::thunks::slog(b"\n");
                        } else {
                            crate::thunks::slog(b"UCODE unmatched\n");
                        }
                    }
                }
            }
            let iss = *syndrome & 0x00ff_ffff;
            let x0 = unsafe {
                let cpu = self.cpu;
                if cpu.is_null() { 0 } else { (*cpu).state.x[0] }
            };
            // The event's return_address is the faulting guest PC; cpu.pc has
            // already advanced to the VBAR vector by the time report runs.
            let gpc = *return_address;
            #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
            if class == 0x25
                && *fault_address == Some(0xffff_8000_6f3f_d840)
            {
                use stela_engine::machine::Host as _;
                static WLK: core::sync::atomic::AtomicUsize =
                    core::sync::atomic::AtomicUsize::new(0);
                if WLK.fetch_add(1, Ordering::Relaxed) < 3 {
                    let far = 0xffff_8000_6f3f_d840u64;
                    let mut q = |p: u64| -> u64 {
                        let mut b = [0u8; 8];
                        if self.read_ram(p, &mut b) { u64::from_le_bytes(b) } else { 0 }
                    };
                    let i0 = ((far >> 39) & 0x1ff) as u64;
                    let i1 = ((far >> 30) & 0x1ff) as u64;
                    let i2 = ((far >> 21) & 0x1ff) as u64;
                    let i3 = ((far >> 12) & 0x1ff) as u64;
                    let d0 = q(0x4142_b000u64.wrapping_add(i0 * 8));
                    let pud = d0 & 0x000f_ffff_ffff_f000;
                    let d1 = q(pud.wrapping_add(i1 * 8));
                    let pmd = d1 & 0x000f_ffff_ffff_f000;
                    let d2 = q(pmd.wrapping_add(i2 * 8));
                    let pt = d2 & 0x000f_ffff_ffff_f000;
                    let d3 = q(pt.wrapping_add(i3 * 8));
                    crate::thunks::slog(b"LOWWALK idx=0x"); crate::thunks::slog_u64(i0);
                    crate::thunks::slog(b","); crate::thunks::slog_u64(i1);
                    crate::thunks::slog(b","); crate::thunks::slog_u64(i2);
                    crate::thunks::slog(b","); crate::thunks::slog_u64(i3);
                    crate::thunks::slog(b" pgd=0x"); crate::thunks::slog_u64(d0);
                    crate::thunks::slog(b" pud=0x"); crate::thunks::slog_u64(d1);
                    crate::thunks::slog(b" pmd=0x"); crate::thunks::slog_u64(d2);
                    crate::thunks::slog(b" pte=0x"); crate::thunks::slog_u64(d3);
                    crate::thunks::slog(b"\n");
                }
            }
            #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
            if class == 0x3c && gpc == 0xffff_8000_8065_a424 && !self.cpu.is_null() {
                static LLOG: core::sync::atomic::AtomicUsize =
                    core::sync::atomic::AtomicUsize::new(0);
                if LLOG.fetch_add(1, Ordering::Relaxed) < 512 {
                    use stela_engine::machine::Host as _;
                    let cpu = unsafe { &mut *(self.cpu as *mut stela_engine::machine::Cpu) };
                    let head = cpu.state.x[19];
                    let base = 0xffff_8000_8311_c000u64;
                    if cpu.state.x[20] == 0
                        && head >= base && head < base.wrapping_add(0x4000)
                    {
                        let phys = head.wrapping_sub(0xffff_8000_0000_0000)
                            .wrapping_sub(LINUX_RAM_BASE.load(Ordering::Relaxed) as u64);
                        let _ = self.write_ram(phys, &head.to_le_bytes());
                        let _ = self.write_ram(phys.wrapping_add(8), &head.to_le_bytes());
                        cpu.state.x[20] = head;
                        cpu.state.x[21] = head;
                        cpu.state.x[0] = 1;
                        cpu.pc = 0xffff_8000_8065_a3ecu64;
                        crate::thunks::slog(b"LIST-REPAIR head=0x");
                        crate::thunks::slog_u64(head);
                        crate::thunks::slog(b"\n");
                        return;
                    }
                    let alias = 0xffff_8000_0000_0000u64
                        .wrapping_add(LINUX_RAM_BASE.load(Ordering::Relaxed) as u64);
                    let mut sw = |off: u64| -> u64 {
                        let mut b = [0u8; 8];
                        let p = cpu.state.sp.wrapping_add(off).wrapping_sub(alias);
                        if self.read_ram(p, &mut b) { u64::from_le_bytes(b) } else { 0 }
                    };
                    crate::thunks::slog(b"LISTBUG lr=0x"); crate::thunks::slog_u64(cpu.state.x[30]);
                    for i in [19u64, 20, 21] {
                        crate::thunks::slog(b" x"); crate::thunks::slog_u64(i);
                        crate::thunks::slog(b"=0x"); crate::thunks::slog_u64(cpu.state.x[i as usize]);
                    }
                    for off in [0u64, 8, 16, 24, 32, 40, 48, 56] {
                        crate::thunks::slog(b" s"); crate::thunks::slog_u64(off);
                        crate::thunks::slog(b"=0x"); crate::thunks::slog_u64(sw(off));
                    }
                    crate::thunks::slog(b"\n");
                }
            }
            #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
            if class == 0 && gpc == 0xffff_8000_803b_f250 && !self.cpu.is_null() {
                static ALOG: core::sync::atomic::AtomicUsize =
                    core::sync::atomic::AtomicUsize::new(0);
                if ALOG.fetch_add(1, Ordering::Relaxed) < 2 {
                    use stela_engine::machine::Host as _;
                    let cpu = unsafe { &*(self.cpu as *const stela_engine::machine::Cpu) };
                    let alias = 0xffff_8000_0000_0000u64
                        .wrapping_add(LINUX_RAM_BASE.load(Ordering::Relaxed) as u64);
                    let mut sw = |off: u64| -> u64 {
                        let mut b = [0u8; 8];
                        let p = cpu.state.sp.wrapping_add(off).wrapping_sub(alias);
                        if self.read_ram(p, &mut b) { u64::from_le_bytes(b) } else { 0 }
                    };
                    crate::thunks::slog(b"ALLOCF pc=0x"); crate::thunks::slog_u64(gpc);
                    for i in 0..8u64 {
                        crate::thunks::slog(b" x"); crate::thunks::slog_u64(i);
                        crate::thunks::slog(b"=0x"); crate::thunks::slog_u64(cpu.state.x[i as usize]);
                    }
                    for off in [0u64, 8, 16, 24] {
                        crate::thunks::slog(b" s"); crate::thunks::slog_u64(off);
                        crate::thunks::slog(b"=0x"); crate::thunks::slog_u64(sw(off));
                    }
                    crate::thunks::slog(b"\n");
                }
            }
            #[cfg(feature = "linux-boot")]
            if class == 0x3c
                && iss == 0x800
                && matches!(
                    *return_address,
                    0xffff_8000_8003_b918
                        | 0xffff_8000_8003_b920
                        | 0xffff_8000_8003_b924
                        | 0xffff_8000_8003_b928
                        | 0xffff_8000_8003_b92c
                        | 0xffff_8000_8003_9ba8
                        | 0xffff_8000_8003_9bb4
                        | 0xffff_8000_8003_9bb8
                        | 0xffff_8000_8003_9bbc
                        | 0xffff_8000_8003_9bb0
                        | 0xffff_8000_8003_9b58
                        | 0xffff_8000_8003_9b5c
                        | 0xffff_8000_8003_9b60
                        | 0xffff_8000_8003_9c70
                        | 0xffff_8000_8003_9c80
                )
                && !self.cpu.is_null()
            {
                use stela_engine::machine::Host as _;
                static PAGES: AtomicUsize = AtomicUsize::new(0);
                let count = PAGES.fetch_add(1, Ordering::Relaxed);
                let cpu = unsafe { &mut *(self.cpu as *mut stela_engine::machine::Cpu) };
                // Capture the still-live caller frame. These BRKs are the
                // only point where the mapping arguments have not yet been
                // clobbered by the allocator path.
                {
                    let alias = 0xffff_8000_0000_0000u64
                        .wrapping_add(LINUX_RAM_BASE.load(Ordering::Relaxed) as u64);
                    macro_rules! sp_word {
                        ($offset:expr) => {{
                            let mut w = [0u8; 8];
                            let phys = cpu.state.sp.wrapping_add($offset).wrapping_sub(alias);
                            if self.read_ram(phys, &mut w) { u64::from_le_bytes(w) } else { 0 }
                        }};
                    }
                    let pgd = sp_word!(24u64);
                    let phys = sp_word!(32u64);
                    let virt = sp_word!(40u64);
                    let size = sp_word!(48u64);
                    let prot = sp_word!(56u64);
                    let alloc = sp_word!(64u64);
                    let pidx = (virt >> 39) & 0x1ff;
                    let desc_ptr = pgd.wrapping_add(pidx * 8);
                    let mut dbuf = [0u8; 8];
                    let desc = if self.read_ram(desc_ptr, &mut dbuf) {
                        u64::from_le_bytes(dbuf)
                    } else { 0 };
                    static BRK_ARGS: AtomicUsize = AtomicUsize::new(0);
                    let seq = BRK_ARGS.fetch_add(1, Ordering::Relaxed);
                    if seq < 4 {
                        crate::thunks::slog(b"BRK-STACK sp=0x");
                        crate::thunks::slog_u64(cpu.state.sp);
                        for off in 0u64..16 {
                            let byte = off * 8;
                            crate::thunks::slog(b" s");
                            crate::thunks::slog_u64(byte);
                            crate::thunks::slog(b"=0x");
                            crate::thunks::slog_u64(sp_word!(byte));
                        }
                        crate::thunks::slog(b"\n");
                    }
                    if seq < 40 {
                        crate::thunks::slog(b"BRK-ARG #");
                        crate::thunks::slog_u64(count as u64);
                        crate::thunks::slog(b" pc=0x");
                        crate::thunks::slog_u64(*return_address);
                        crate::thunks::slog(b" lr=0x");
                        crate::thunks::slog_u64(cpu.state.x[30]);
                        crate::thunks::slog(b" pgd=0x");
                        crate::thunks::slog_u64(pgd);
                        crate::thunks::slog(b" phys=0x");
                        crate::thunks::slog_u64(phys);
                        crate::thunks::slog(b" virt=0x");
                        crate::thunks::slog_u64(virt);
                        crate::thunks::slog(b" size=0x");
                        crate::thunks::slog_u64(size);
                        crate::thunks::slog(b" prot=0x");
                        crate::thunks::slog_u64(prot);
                        crate::thunks::slog(b" alloc=0x");
                        crate::thunks::slog_u64(alloc);
                        crate::thunks::slog(b" desc=0x");
                        crate::thunks::slog_u64(desc);
                        crate::thunks::slog(b"\n");
                    }
                }
                // Resume just after the indirect allocator call: x0 already
                // holds the page we supply, so no callback in [sp+104] is
                // needed. Page pools are zeroed before the run loop starts.
                let resume = match *return_address {
                    0xffff_8000_8003_b918 => 0xffff_8000_8003_b68c, // PUD level
                    0xffff_8000_8003_b920 => 0xffff_8000_8003_b42c, // PMD level
                    0xffff_8000_8003_b924 => 0xffff_8000_8003_b70c, // bad PUD
                    0xffff_8000_8003_b928 => 0xffff_8000_8003_b758, // bad PMD
                    0xffff_8000_8003_b92c => 0xffff_8000_8003_b57c, // PTE level
                    0xffff_8000_8003_9ba8 => 0xffff_8000_8003_98e4, // PMD level
                    0xffff_8000_8003_9bb4 => 0xffff_8000_8003_9690, // PUD level
                    0xffff_8000_8003_9bb8 => 0xffff_8000_8003_97d8, // PTE level
                    0xffff_8000_8003_9bbc => 0xffff_8000_8003_9bc0, // bad table
                    0xffff_8000_8003_9bb0 => 0xffff_8000_8003_9bc0, // bad table
                    0xffff_8000_8003_9b58 => 0xffff_8000_8003_965c, // PUD level
                    0xffff_8000_8003_9b5c => 0xffff_8000_8003_97a4, // PMD level
                    0xffff_8000_8003_9b60 => 0xffff_8000_8003_9a48, // bad PTE
                    0xffff_8000_8003_9c70 => 0xffff_8000_8003_9a48, // stale PGD
                    0xffff_8000_8003_9c80 => 0xffff_8000_8003_9b84, // stale PMD
                    _ => 0xffff_8000_8003_b42c,
                };
                let page = match pool_page() {
                    Some(p) => p,
                    None => {
                        static EX: AtomicUsize = AtomicUsize::new(0);
                        if EX.fetch_add(1, Ordering::Relaxed) == 0 {
                            crate::thunks::slog(b"POOL-EXHAUSTED\n");
                        }
                        return;
                    }
                };
                let _ = self.write_ram(page, &[0u8; 4096]);
                if count % 4096 == 0 {
                    crate::thunks::slog(b"POOL-BRK #");
                    crate::thunks::slog_u64(count as u64);
                    crate::thunks::slog(b" phys=0x");
                    crate::thunks::slog_u64(page);
                    crate::thunks::slog(b"\n");
                }
                // The pool lives at RAM+0x3800000, well past the kernel's
                // swapper/bm_p*/text tables near RAM+0x14..0x18 MiB.
                let zeroes = [0u8; 4096];
                let ok = self.write_ram(page, &zeroes);
                let mut check = [0u8; 8];
                let clean = self.read_ram(page, &mut check)
                    && check.iter().all(|&byte| byte == 0);
                cpu.state.x[0] = page;
                // Full guest state at the BRK for decoding the FDT fixmap VA
                // the rebuilt kernel actually uses.
                {
                    static REG_LOG: AtomicUsize = AtomicUsize::new(0);
                    if matches!(
                        *return_address,
                        0xffff_8000_8003_9ba8
                            | 0xffff_8000_8003_9bb4
                            | 0xffff_8000_8003_9bb8
                        | 0xffff_8000_8003_9bbc
                        | 0xffff_8000_8003_9bb0
                    ) && REG_LOG.fetch_add(1, Ordering::Relaxed) < 4
                    {
                        crate::thunks::slog(b"BRK-REGS pc=0x");
                        crate::thunks::slog_u64(*return_address);
                        let word_phys = (*return_address).wrapping_sub(0xffff_8000_4000_0000u64);
                        let mut wb = [0u8; 4];
                        let w = if self.read_ram(word_phys, &mut wb) {
                            u32::from_le_bytes(wb)
                        } else { 0 };
                        crate::thunks::slog(b" word=0x");
                        crate::thunks::slog_u64(w as u64);
                        for i in 0..31u64 {
                            crate::thunks::slog(b" x");
                            crate::thunks::slog_u64(i);
                            crate::thunks::slog(b"=0x");
                            crate::thunks::slog_u64(cpu.state.x[i as usize]);
                        }
                        crate::thunks::slog(b"\n");
                    }
                }
                // The rebuilt kernel writes bm_pte[510] and reads through
                // the FDT fixmap inside one native block. Publish that one
                // slot now, while the guest is stopped in the exception
                // handler; no general in-slice invlpg is needed.
                if matches!(
                    *return_address,
                    0xffff_8000_8003_9ba8
                        | 0xffff_8000_8003_9bb4
                        | 0xffff_8000_8003_9bb8
                        | 0xffff_8000_8003_9bbc
                        | 0xffff_8000_8003_9bb0
                ) {
                    let fdt_va = 0xffff_ffff_ff5f_e000u64;
                    let dt = FIX_DTB_PHYS.load(Ordering::Relaxed);
                    let slot = ((fdt_va >> 12) & 0x1ff) * 8;
                    let pte: u64 = (dt & 0x0000_ffff_ffff_f000) | 0x703;
                    let bm = 0x4174_f000u64.wrapping_add(slot);
                    let ok = self.write_ram(bm, &pte.to_le_bytes());
                    if let Some(mmu) = shadow_mmu() {
                        mmu.sync_from_guest_pte(fdt_va, pte);
                    }
                    // Full x86 walk for the FDT VA, before and after the
                    // direct leaf write, plus the staged DTB bytes.
                    let cr3: u64;
                    unsafe { core::arch::asm!("mov {}, cr3", out(reg) cr3, options(nostack)) };
                    static WALK_LOG: AtomicUsize = AtomicUsize::new(0);
                    let trace = WALK_LOG.fetch_add(1, Ordering::Relaxed) < 2;
                    let leaf_phys = |host: &mut Self, va: u64, dump: bool, tag: &[u8]| {
                        let mut table = cr3 & 0x000f_ffff_ffff_f000;
                        let mut leaf_addr = 0u64;
                        for (level, shift) in [39u32, 30, 21, 12].into_iter().enumerate() {
                            let addr = table.wrapping_add(((va >> shift) & 0x1ff) * 8);
                            let mut wb = [0u8; 8];
                            let entry = if host.read_ram(addr, &mut wb) {
                                u64::from_le_bytes(wb)
                            } else { 0 };
                            if dump {
                                crate::thunks::slog(tag);
                                crate::thunks::slog(b" L");
                                crate::thunks::slog_u64(level as u64);
                                crate::thunks::slog(b" idx=0x");
                                crate::thunks::slog_u64((va >> shift) & 0x1ff);
                                crate::thunks::slog(b" addr=0x");
                                crate::thunks::slog_u64(addr);
                                crate::thunks::slog(b" val=0x");
                                crate::thunks::slog_u64(entry);
                                crate::thunks::slog(b"\n");
                            }
                            if shift == 12 { leaf_addr = addr; break; }
                            if entry & 1 == 0 || entry & 0x80 != 0 { break; }
                            table = entry & 0x000f_ffff_ffff_f000;
                        }
                        leaf_addr
                    };
                    let before = self.read_ram(cr3, &mut [0u8; 8]);
                    if trace {
                        crate::thunks::slog(b"XWALK cr3=0x");
                        crate::thunks::slog_u64(cr3);
                        crate::thunks::slog(b" ok=");
                        crate::thunks::slog_u64(before as u64);
                        crate::thunks::slog(b"\n");
                    }
                    let _ = leaf_phys(self, fdt_va, trace, b"XWALK-BEFORE");
                    let mut dtb_bytes = [0u8; 16];
                    let dtb_ok = self.read_ram(dt, &mut dtb_bytes);
                    if trace {
                        crate::thunks::slog(b"DTB-BYTES ok=");
                        crate::thunks::slog_u64(dtb_ok as u64);
                        for byte in dtb_bytes {
                            crate::thunks::slog_u64(byte as u64);
                            crate::thunks::slog(b",");
                        }
                        crate::thunks::slog(b"\n");
                    }
                    let wanted = host_pte_word(dt, 0);
                    let mut table = cr3 & 0x000f_ffff_ffff_f000;
                    for shift in [39u32, 30, 21] {
                        let addr = table.wrapping_add(((fdt_va >> shift) & 0x1ff) * 8);
                        let mut wb = [0u8; 8];
                        let entry = if self.read_ram(addr, &mut wb) { u64::from_le_bytes(wb) } else { 0 };
                        if entry & 1 == 0 || entry & 0x80 != 0 { break; }
                        table = entry & 0x000f_ffff_ffff_f000;
                    }
                    let leaf_addr = table.wrapping_add(((fdt_va >> 12) & 0x1ff) * 8);
                    self.write_ram(leaf_addr, &wanted.to_le_bytes());
                    if trace {
                        crate::thunks::slog(b"XWALK-WRITE leaf=0x");
                        crate::thunks::slog_u64(leaf_addr);
                        crate::thunks::slog(b" val=0x");
                        crate::thunks::slog_u64(wanted);
                        crate::thunks::slog(b"\n");
                    }
                    let _ = leaf_phys(self, fdt_va, trace, b"XWALK-AFTER");
                    unsafe {
                        core::arch::asm!("invlpg [{}]", in(reg) fdt_va, options(nostack));
                    }
                    let m = unsafe { core::ptr::read_volatile(fdt_va as *const u32) };
                    let sz = unsafe { core::ptr::read_volatile(fdt_va.wrapping_add(4) as *const u32) };
                    let mut bw = [0u8; 8];
                    let live = if self.read_ram(bm, &mut bw) { u64::from_le_bytes(bw) } else { 0 };
                    static FDT_SYNC: AtomicUsize = AtomicUsize::new(0);
                    if FDT_SYNC.fetch_add(1, Ordering::Relaxed) < 8 {
                        crate::thunks::slog(b"FDT-SYNC bm=0x");
                        crate::thunks::slog_u64(bm);
                        crate::thunks::slog(b" pte=0x");
                        crate::thunks::slog_u64(pte);
                        crate::thunks::slog(b" ok=");
                        crate::thunks::slog_u64(ok as u64);
                        crate::thunks::slog(b" live=0x");
                        crate::thunks::slog_u64(live);
                        crate::thunks::slog(b" magic=0x");
                        crate::thunks::slog_u64(m as u64);
                        crate::thunks::slog(b" size=0x");
                        crate::thunks::slog_u64(sz.swap_bytes() as u64);
                        crate::thunks::slog(b"\n");
                    }
                }
                self.log_pool_stage1(cpu, page);
                self.discover_fixmap(cpu);
                self.sync_fixmap();
                let resumed = cpu.exception_return(resume).is_ok();
                static BRK_TRACE: AtomicUsize = AtomicUsize::new(0);
                if BRK_TRACE.fetch_add(1, Ordering::Relaxed) < 40 {
                    crate::thunks::slog(b"BRK-RESUME fault=0x");
                    crate::thunks::slog_u64(*return_address);
                    crate::thunks::slog(b" resume=0x");
                    crate::thunks::slog_u64(resume);
                    crate::thunks::slog(b" x0=0x");
                    crate::thunks::slog_u64(cpu.state.x[0]);
                    crate::thunks::slog(b" elr=0x");
                    crate::thunks::slog_u64(cpu.registers.get(Register::ELR_EL1, 0));
                    crate::thunks::slog(b"\n");
                }
                con.puts(b"BRK-PAGE #");
                con.u64dec(count as u64);
                con.puts(b" pc=0x");
                con.hex(*return_address, 16);
                con.puts(b" page=0x");
                con.hex(page, 16);
                con.puts(b" write=");
                con.hex(ok as u64, 1);
                con.puts(b" zero=");
                con.hex(clean as u64, 1);
                con.puts(b" ERET=");
                con.hex(resumed as u64, 1);
                con.puts(b"\r\n");
                return;
            }
            #[cfg(feature = "linux-boot")]
            if class == 0x3c && iss == 0x800 && !self.cpu.is_null() {
                use stela_engine::machine::Host as _;
                let cpu = unsafe { &*self.cpu };
                crate::thunks::slog(b"BRK-DIAG vbar=");
                crate::thunks::slog_u64(cpu.registers.get(Register::VBAR_EL1, 0));
                crate::thunks::slog(b" sp=");
                crate::thunks::slog_u64(cpu.state.sp);
                for (index, value) in cpu.state.x.iter().enumerate() {
                    crate::thunks::slog(b" x");
                    crate::thunks::slog_u64(index as u64);
                    crate::thunks::slog(b"=");
                    crate::thunks::slog_u64(*value);
                }
                if let Some(physical) = linux_linear_phys(cpu.state.sp) {
                    let mut word = [0u8; 8];
                    let callback = if self.read_ram(physical + 104, &mut word) {
                        u64::from_le_bytes(word)
                    } else {
                        u64::MAX
                    };
                    crate::thunks::slog(b" callback_slot=");
                    crate::thunks::slog_u64(callback);
                } else {
                    crate::thunks::slog(b" callback_slot=unmapped");
                }
                // Kallsyms of this kernel: swapper_pg_dir, bm_pud, bm_pmd and
                // bm_pte. Dump the guest's own fixmap descriptors; the BUG is
                // `BUG_ON(!pgtable_alloc)` because one of them is absent.
                let alias = 0xffff_8000_0000_0000u64.wrapping_add(
                    LINUX_RAM_BASE.load(Ordering::Relaxed) as u64,
                );
                let sym = |va: u64| va.wrapping_sub(alias);
                let mut entry = |va: u64| -> u64 {
                    let mut word = [0u8; 8];
                    if self.read_ram(sym(va), &mut word) {
                        u64::from_le_bytes(word)
                    } else {
                        u64::MAX
                    }
                };
                crate::thunks::slog(b" pgd511=");
                crate::thunks::slog_u64(entry(0xffff_8000_8142_b000 + 511 * 8));
                crate::thunks::slog(b" bm_pud511=");
                crate::thunks::slog_u64(entry(0xffff_8000_817f_d000 + 511 * 8));
                crate::thunks::slog(b" bm_pmd1fa=");
                crate::thunks::slog_u64(entry(0xffff_8000_817f_e000 + 0x1fa * 8));
                if *return_address == 0xffff_8000_8003_b65c {
                    crate::thunks::slog(b" ATTR ptep=");
                    crate::thunks::slog_u64(cpu.state.x[4]);
                    crate::thunks::slog(b" new=");
                    crate::thunks::slog_u64(cpu.state.x[8]);
                    crate::thunks::slog(b" pte=");
                    let index = (cpu.state.x[4] >> 12) & 0x1ff;
                    // Read the PTE the guest sees through the fixmap window,
                    // then the host x86 PTE we mirror for the same slot.
                    let guest_pte = unsafe { core::ptr::read_volatile(cpu.state.x[4] as *const u64) };
                    let host_pt = HOST_FIXMAP_PTS[0].load(Ordering::Relaxed) as u64;
                    let host_pte = unsafe {
                        core::ptr::read_volatile((host_pt.wrapping_add(index * 8)) as *const u64)
                    };
                    crate::thunks::slog_u64(guest_pte);
                    crate::thunks::slog(b" host=");
                    crate::thunks::slog_u64(host_pte);
                    // Re-walk the guest's stage-1 fixmap table: the host may
                    // be mirroring a table the kernel has since replaced.
                    let mut table = cpu.registers.get(Register::TTBR1_EL1, 0)
                        & 0x0000_ffff_ffff_f000;
                    for shift in [39u32, 30, 21] {
                        let mut word = [0u8; 8];
                        if !self.read_ram(
                            table.wrapping_add(((cpu.state.x[4] >> shift) & 0x1ff) * 8),
                            &mut word,
                        ) {
                            break;
                        }
                        let descriptor = u64::from_le_bytes(word);
                        if descriptor & 3 != 3 {
                            break;
                        }
                        table = descriptor & 0x0000_ffff_ffff_f000;
                    }
                    let mut guest_word = [0u8; 8];
                    crate::thunks::slog(b" walk=");
                    crate::thunks::slog_u64(table);
                    crate::thunks::slog(b" val=");
                    let window = if self.read_ram(
                        table.wrapping_add(index * 8),
                        &mut guest_word,
                    ) {
                        u64::from_le_bytes(guest_word)
                    } else {
                        0
                    };
                    crate::thunks::slog_u64(window);
                    let pte_phys = (window & 0x0000_ffff_ffff_f000)
                        .wrapping_add(((cpu.state.x[5] >> 12) & 0x1ff) * 8);
                    let mut old_word = [0u8; 8];
                    crate::thunks::slog(b" old=");
                    crate::thunks::slog_u64(if self.read_ram(pte_phys, &mut old_word) {
                        u64::from_le_bytes(old_word)
                    } else {
                        0
                    });
                    crate::thunks::slog(b" new=");
                    crate::thunks::slog_u64(
                        cpu.state.x[7].wrapping_add(cpu.state.x[5]) | cpu.state.x[8],
                    );
                    // Walk the x86 tables CR3 is actually using for x4.
                    let cr3: u64;
                    unsafe { core::arch::asm!("mov {}, cr3", out(reg) cr3, options(nostack)) };
                    let mut table = cr3 & 0x000f_ffff_ffff_f000;
                    for shift in [39u32, 30, 21, 12] {
                        let entry = unsafe {
                            core::ptr::read_volatile(
                                (table.wrapping_add(
                                    ((cpu.state.x[4] >> shift) & 0x1ff) * 8,
                                )) as *const u64,
                            )
                        };
                        crate::thunks::slog(b" X86[");
                        crate::thunks::slog_u64(shift as u64);
                        crate::thunks::slog(b"]=");
                        crate::thunks::slog_u64(entry);
                        if entry & 1 == 0 || shift == 12 {
                            break;
                        }
                        table = entry & 0x000f_ffff_ffff_f000;
                    }
                }
                crate::thunks::slog(b"\n");
            }
            // All other BRK #0x800 traps are genuine kernel BUG()s and reach
            // Linux's own vector handler.
            if class == 0x15 {
                con.puts(b" unhandled svc slot=");
                con.u64dec((*syndrome >> 5) & 0xffff);
            }
            con.puts(b"\r\n");
        }
    }
}

// ---- Fault recovery -------------------------------------------------------
// A translated #UD/#PF is captured here, the host frame is restored with a
// longjmp, and Host::execute converts it into NativeExit::Fault.

use stela_compiler::block::{HostGprSnapshot, HostSpillSnapshot};
use stela_engine::machine::{FaultCause, NativeFault, NativeFaultOrigin};

const FAULT_KIND: u64 = 0xffff;

#[repr(C, packed)]
struct Idtr {
    limit: u16,
    base: u64,
}

static mut IDT: [u64; 512] = [0; 512];
static mut OLD_IDT: Idtr = Idtr { limit: 0, base: 0 };

unsafe fn set_gate(index: usize, handler: u64) {
    set_gate_cs(index, handler, 0x38);
}

unsafe fn set_gate_cs(index: usize, handler: u64, cs: u64) {
    let lo = (handler & 0xffff) as u64;
    let mid = ((handler >> 16) & 0xffff) as u64;
    let hi = (handler >> 32) as u64;
    IDT[index * 2] = lo | (cs << 16) | (0x8Eu64 << 40) | (mid << 48);
    IDT[index * 2 + 1] = hi;
}

#[repr(C)]
struct FaultContext {
    rsp: u64,
    rbp: u64,
    rbx: u64,
    r12: u64,
    r13: u64,
    r14: u64,
    r15: u64,
    resume: u64,
    out_ptr: u64,
}

#[repr(C)]
pub struct FaultRecord {
    active: u64,
    trap: u64,
    rip: u64,
    error: u64,
    cr2: u64,
    gprs: [u64; 16],
}

static mut FAULT_CTX: FaultContext = FaultContext {
    rsp: 0, rbp: 0, rbx: 0, r12: 0, r13: 0, r14: 0, r15: 0, resume: 0, out_ptr: 0,
};
static mut FAULT: FaultRecord = FaultRecord {
    active: 0, trap: 0, rip: 0, error: 0, cr2: 0, gprs: [0; 16],
};
/// RSP just after `uefi_enter_block`'s prologue, before `call rax`.
static FAULT_RESUME_RSP: AtomicU64 = AtomicU64::new(0);
static CTX_PTR: AtomicUsize = AtomicUsize::new(0);

/// Slot holding [`phx_translation_helper`]'s address, which the generated
/// translated-variant check loads and calls.
static TRANSLATION_HELPER_SLOT: AtomicU64 = AtomicU64::new(0);

// ---- User-space translation for the translated variant ---------------------
// Stela's SplitLowerWindow placement covers guest `[0, 2^47)` and
// `[0xFFFF8000_0000_0000, 2^64)` natively. An arm64 48-bit kernel also maps
// user space in `[2^47, 2^48)`, which x86 four-level paging cannot address.
// The translated variant calls `phx_translation_helper` for those accesses;
// it walks the guest's TTBR0 tables and returns the page through the host's
// linear alias of guest RAM.

/// The guest's TTBR0, TCR and requester, published by [`Host::set_regime`]
/// for the helper, which cannot borrow the machine.
static USER_TTBR0: AtomicU64 = AtomicU64::new(0);
static USER_TCR: AtomicU64 = AtomicU64::new(0);
static USER_EL: AtomicU64 = AtomicU64::new(0);
static USER_PAN: AtomicU64 = AtomicU64::new(0);
static USER_UNPRIV: AtomicU64 = AtomicU64::new(0);

/// Direct-mapped cache of user translations: guest VA page -> host address
/// (bit 0 set when the guest leaf is read-only).
const USER_TLB_ENTRIES: usize = 4096;
#[derive(Clone, Copy)]
struct UserTlbEntry {
    page: u64,
    host: u64,
}
static mut USER_TLB: [UserTlbEntry; USER_TLB_ENTRIES] =
    [UserTlbEntry { page: 0, host: 0 }; USER_TLB_ENTRIES];

fn user_tlb_clear() {
    // SAFETY: the engine is single-threaded and the helper only runs inside
    // `Machine::run`, never while this clears.
    unsafe {
        for entry in (&raw mut USER_TLB).as_mut().unwrap().iter_mut() {
            *entry = UserTlbEntry { page: 0, host: 0 };
        }
    }
}

fn user_tlb_lookup(page: u64) -> Option<u64> {
    let slot = ((page >> 12) as usize) % USER_TLB_ENTRIES;
    // SAFETY: as in `user_tlb_clear`.
    let entry = unsafe { *(&raw const USER_TLB).as_ref().unwrap().get_unchecked(slot) };
    (entry.page == page && entry.host != 0).then_some(entry.host)
}

fn user_tlb_fill(page: u64, host: u64) {
    let slot = ((page >> 12) as usize) % USER_TLB_ENTRIES;
    // SAFETY: as in `user_tlb_clear`.
    unsafe {
        let entry = (&raw mut USER_TLB).as_mut().unwrap().get_unchecked_mut(slot);
        *entry = UserTlbEntry { page, host };
    }
}

/// Read a guest physical word for the page-table walk.
fn user_phys_word(physical: u64) -> u64 {
    if physical >= 0x1_0000_0000 {
        return 0;
    }
    // SAFETY: the host identity-maps all guest RAM below 4 GiB.
    unsafe { core::ptr::read_volatile(physical as *const u64) }
}

/// The leaf a guest TTBR0 walk finds for `va`: (physical, EL0-accessible,
/// read-only). `None` for a translation, access-flag or unsupported fault.
fn user_walk(ttbr0: u64, tcr: u64, va: u64) -> Option<(u64, bool, bool)> {
    // 4 KiB granule (TG0 = 0) only; the kernel runs 4 KiB pages.
    if (tcr >> 14) & 3 != 0 {
        return None;
    }
    let t0sz = (tcr & 0x3f) as u32;
    let bits = 64 - t0sz;
    let first = match bits {
        48 => 39u32,
        52 => 48,
        _ => return None,
    };
    const MASK: u64 = 0x0000_ffff_ffff_f000;
    let mut table = ttbr0 & MASK;
    let mut shift = first;
    while shift > 12 {
        let entry = user_phys_word(table.wrapping_add(((va >> shift) & 0x1ff) * 8));
        if entry & 1 == 0 {
            return None;
        }
        if entry & 2 == 0 {
            // A level 1 (1 GiB) or level 2 (2 MiB) block.
            let (mask, offset) = match shift {
                30 => (0x0000_ffff_c000_0000u64, 0x3fff_ffffu64),
                21 => (0x0000_ffff_ffe0_0000u64, 0x1f_ffffu64),
                _ => return None,
            };
            if entry & (1 << 10) == 0 {
                return None;
            }
            let physical = (entry & mask) | (va & offset);
            return Some((
                physical & !0xfff,
                entry & (1 << 6) != 0,
                entry & (1 << 7) != 0,
            ));
        }
        table = entry & MASK;
        shift -= 9;
    }
    let entry = user_phys_word(table.wrapping_add(((va >> 12) & 0x1ff) * 8));
    if entry & 1 == 0 || entry & (1 << 10) == 0 {
        return None;
    }
    Some((
        entry & MASK,
        entry & (1 << 6) != 0,
        entry & (1 << 7) != 0,
    ))
}

/// Translate a guest user VA in `[2^47, 2^48)` for the translated variant.
/// Returns the host address of the access, or 0 to let the access fault so
/// the engine delivers the guest's own abort (unmapped, read-only write,
/// PAN, privileged-only page).
#[unsafe(no_mangle)]
pub extern "C" fn phx_translate_user(va: u64, write: u64, bytes: u64) -> u64 {
    let host = translate_user(va, write, bytes);
    #[cfg(feature = "linux-boot")]
    {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        static FAILS: AtomicUsize = AtomicUsize::new(0);
        let el = USER_EL.load(Ordering::Relaxed);
        if host == 0 && (0x0000_8000_0000_0000..0x0001_0000_0000_0000).contains(&va) {
            let n = FAILS.fetch_add(1, Ordering::Relaxed);
            if n < 512 {
                crate::thunks::slog(b"UFAIL va=0x");
                crate::thunks::slog_u64(va);
                crate::thunks::slog(b" w=");
                crate::thunks::slog_u64(write);
                crate::thunks::slog(b" b=");
                crate::thunks::slog_u64(bytes);
                crate::thunks::slog(b" el=");
                crate::thunks::slog_u64(el);
                if (va & 0xfff) + bytes > 0x1000 {
                    crate::thunks::slog(b" xpage next=");
                    if let Some((nleaf, _, nap2)) = user_walk(
                        USER_TTBR0.load(Ordering::Relaxed),
                        USER_TCR.load(Ordering::Relaxed),
                        (va & !0xfff).wrapping_add(0x1000),
                    ) {
                        crate::thunks::slog_u64(nleaf);
                        crate::thunks::slog(b" ap2=");
                        crate::thunks::slog_u64(u64::from(nap2));
                    } else {
                        crate::thunks::slog(b"none");
                    }
                }
                if let Some((leaf, ap1, ap2)) = user_walk(
                    USER_TTBR0.load(Ordering::Relaxed),
                    USER_TCR.load(Ordering::Relaxed),
                    va,
                ) {
                    crate::thunks::slog(b" leaf=0x");
                    crate::thunks::slog_u64(leaf);
                    crate::thunks::slog(b" ap=");
                    crate::thunks::slog_u64(u64::from(ap1) | (u64::from(ap2) << 1));
                }
                crate::thunks::slog(b"\n");
            }
        }
        if el == 0 && (0x0000_ffff_0000_0000..0x0001_0000_0000_0000).contains(&va) {
            let n = CALLS.fetch_add(1, Ordering::Relaxed);
            if n < 32 {
                crate::thunks::slog(b"UCALL va=0x");
                crate::thunks::slog_u64(va);
                crate::thunks::slog(b" w=");
                crate::thunks::slog_u64(write);
                crate::thunks::slog(b" b=");
                crate::thunks::slog_u64(bytes);
                crate::thunks::slog(b" host=0x");
                crate::thunks::slog_u64(host);
                crate::thunks::slog(b" ttbr0=0x");
                crate::thunks::slog_u64(USER_TTBR0.load(Ordering::Relaxed));
                if let Some((leaf, ap1, ap2)) = user_walk(
                    USER_TTBR0.load(Ordering::Relaxed),
                    USER_TCR.load(Ordering::Relaxed),
                    va,
                ) {
                    crate::thunks::slog(b" leaf=0x");
                    crate::thunks::slog_u64(leaf);
                    crate::thunks::slog(b" ap=");
                    crate::thunks::slog_u64(u64::from(ap1) | (u64::from(ap2) << 1));
                    if host != 0 {
                        let word = unsafe {
                            core::ptr::read_volatile((host & !7) as *const u64)
                        };
                        crate::thunks::slog(b" word=0x");
                        crate::thunks::slog_u64(word);
                    }
                }
                crate::thunks::slog(b"\n");
            }
        }
    }
    host
}

fn translate_user(va: u64, write: u64, bytes: u64) -> u64 {
    // Only the non-native low window; anything else the asm helper handles.
    if va >= 0x0001_0000_0000_0000 || va < 0x0000_8000_0000_0000 {
        return 0;
    }
    let ttbr0 = USER_TTBR0.load(Ordering::Relaxed);
    let tcr = USER_TCR.load(Ordering::Relaxed);
    if ttbr0 == 0 || tcr == 0 {
        return 0;
    }
    let page = va & !0xfff;
    let ro;
    let physical;
    if let Some(cached) = user_tlb_lookup(page) {
        physical = cached & !0xfff;
        ro = cached & 1 != 0;
    } else {
        let Some((leaf, ap1, ap2)) = user_walk(ttbr0, tcr, va) else {
            return 0;
        };
        let el = USER_EL.load(Ordering::Relaxed);
        let as_el0 = el == 0 || USER_UNPRIV.load(Ordering::Relaxed) != 0;
        if as_el0 && !ap1 {
            return 0;
        }
        if !as_el0 && USER_PAN.load(Ordering::Relaxed) != 0 && ap1 {
            return 0;
        }
        if write != 0 && ap2 {
            return 0;
        }
        physical = leaf;
        ro = ap2;
        user_tlb_fill(page, physical | u64::from(ro));
    }
    if write != 0 && ro {
        return 0;
    }
    let offset = va & 0xfff;
    let crossing = bytes != 0 && offset + bytes > 0x1000;
    if crossing {
        let Some((next, next_ap1, next_ap2)) = user_walk(ttbr0, tcr, page.wrapping_add(0x1000))
        else {
            return 0;
        };
        let el = USER_EL.load(Ordering::Relaxed);
        let as_el0 = el == 0 || USER_UNPRIV.load(Ordering::Relaxed) != 0;
        if as_el0 && !next_ap1 {
            return 0;
        }
        if !as_el0 && USER_PAN.load(Ordering::Relaxed) != 0 && next_ap1 {
            return 0;
        }
        if write != 0 && next_ap2 {
            return 0;
        }
        if next != physical + 0x1000 || physical >= 0x8000_0000 {
            // Two guest pages the linear alias cannot reach with one host
            // access: point the crossing window's two PTEs at them.
            let pt = CROSS_PT.load(Ordering::Relaxed);
            if pt == 0 {
                return 0;
            }
            // SAFETY: the window's PD/PT are host-owned tables installed by
            // `install_linux_mmu`.
            unsafe {
                core::ptr::write_volatile(pt as *mut u64, physical | 0x3);
                core::ptr::write_volatile((pt as *mut u64).add(1), next | 0x3);
                invalidate_host_page(CROSS_BASE);
                invalidate_host_page(CROSS_BASE + 0x1000);
            }
            return CROSS_BASE + offset;
        }
    } else if physical >= 0x8000_0000 {
        // A single page above the alias: use the crossing window's first page.
        let pt = CROSS_PT.load(Ordering::Relaxed);
        if pt == 0 {
            return 0;
        }
        // SAFETY: as above.
        unsafe {
            core::ptr::write_volatile(pt as *mut u64, physical | 0x3);
            invalidate_host_page(CROSS_BASE);
        }
        return CROSS_BASE + offset;
    }
    LINEAR_ALIAS_BASE.wrapping_add(physical | offset)
}

core::arch::global_asm!(
    r#"
.global phx_translation_helper
phx_translation_helper:
    # RCX is the guest address; [rsp] points at the two descriptor bytes
    # the caller placed after the call. The caller expects RAX to hold the
    # host address and every other register (and the flags) to survive:
    # RDX holds guest x2, so clobbering it corrupts the guest's pointer.
    # Every caller-saved register is saved: a Rust call may use all of them.
    pushfq
    push rbx
    push r11
    push r10
    push r9
    push r8
    push rdi
    push rsi
    push rdx
    push rcx
    mov rax, rcx
    mov r11, 0xffff000000000000
    cmp rcx, r11
    jb 3f
    mov r11, 0xffff800000000000
    cmp rcx, r11
    jae 2f
    # ARM direct map: host alias = LINEAR_ALIAS_BASE + phys. The guest VA
    # encodes phys - ram_base, so add (LINEAR_ALIAS_BASE - PAGE_OFFSET) plus
    # ram_base. ram_base is 1 GiB-aligned and fixed for this boot.
    mov r11, 0x0000800040000000
    add rax, r11
    jmp 2f
3:
    # A low address outside the host's native windows: a user page in
    # [2^47, 2^48) that x86 cannot address. Walk the guest's TTBR0 tables.
    # UEFI uses the Windows x64 ABI: va in RCX, write in RDX, bytes in R8.
    mov r11, [rsp + 80]
    movzx edx, byte ptr [r11 + 1]
    and edx, 1
    movzx r8d, byte ptr [r11]
    mov rbx, rsp
    and rsp, -16
    sub rsp, 32
    cld
    call phx_translate_user
    mov rsp, rbx
    test rax, rax
    jnz 2f
    # No host address: leave the guest address. The access faults and the
    # engine delivers the guest's own abort. RCX may be clobbered by the
    # call; the saved copy is at [rsp].
    mov rax, [rsp]
2:
    # Skip the descriptor bytes without touching the saved flags.
    mov r11, [rsp + 80]
    add r11, 2
    mov [rsp + 80], r11
    pop rcx
    pop rdx
    pop rsi
    pop rdi
    pop r8
    pop r9
    pop r10
    pop r11
    pop rbx
    popfq
    ret
"#
);

/// Number of native faults handed to the engine, for the run loop's log.
pub static NAT_FAULT_COUNT: AtomicU64 = AtomicU64::new(0);

unsafe fn reset_fault() {
    unsafe { (*core::ptr::addr_of_mut!(FAULT)).active = 0; }
}

fn fault_active() -> bool {
    unsafe { (*core::ptr::addr_of!(FAULT)).active != 0 }
}

fn take_fault() -> FaultRecord {
    unsafe { core::ptr::read(core::ptr::addr_of!(FAULT)) }
}

#[unsafe(no_mangle)]
pub extern "C" fn phx_fault_capture(
    trap: u64,
    rip: u64,
    error: u64,
    cr2: u64,
    saved: *const u64,
) {
    unsafe {
        let f = core::ptr::addr_of_mut!(FAULT);
        (*f).trap = trap;
        (*f).rip = rip;
        (*f).error = error;
        (*f).cr2 = cr2;
        // x86 encoding order: RAX RCX RDX RBX RSP RBP RSI RDI R8..R15
        let order = [0usize, 1, 2, 3, 5, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        for (i, src) in order.iter().enumerate() {
            (*f).gprs[i] = *saved.add(*src);
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        (*f).active = 1;
    }
}

core::arch::global_asm!(
    r#"
.global phx_ud_handler
phx_ud_handler:
    # No pushes: the CPU frame stays at RSP. Fault-time RSP is at +24.
    # All GPRs are captured in x86 encoding order before any is reused.
    mov [rip + {fault} + {gprs} + 0], rax
    mov [rip + {fault} + {gprs} + 8], rcx
    mov [rip + {fault} + {gprs} + 16], rdx
    mov [rip + {fault} + {gprs} + 24], rbx
    mov [rip + {fault} + {gprs} + 40], rbp
    mov [rip + {fault} + {gprs} + 48], rsi
    mov [rip + {fault} + {gprs} + 56], rdi
    mov [rip + {fault} + {gprs} + 64], r8
    mov [rip + {fault} + {gprs} + 72], r9
    mov [rip + {fault} + {gprs} + 80], r10
    mov [rip + {fault} + {gprs} + 88], r11
    mov [rip + {fault} + {gprs} + 96], r12
    mov [rip + {fault} + {gprs} + 104], r13
    mov [rip + {fault} + {gprs} + 112], r14
    mov [rip + {fault} + {gprs} + 120], r15
    lea rax, [rsp + 24]
    mov [rip + {fault} + {gprs} + 32], rax
    mov rax, [rsp]
    mov [rip + {fault} + {rip}], rax
    mov qword ptr [rip + {fault} + {trap}], 6
    mov qword ptr [rip + {fault} + {error}], 0
    mov qword ptr [rip + {fault} + {cr2}], 0
    mov qword ptr [rip + {fault} + {active}], 1
    mov rsp, [rip + {resume_rsp}]
    jmp phx_fault_resume
.global phx_gp_handler
phx_gp_handler:
    # #GP pushes an error code: [rsp]=error, +8=RIP, +16=CS, +24=RFLAGS,
    # +32=RSP, +40=SS.
    mov [rip + {fault} + {gprs} + 0], rax
    mov [rip + {fault} + {gprs} + 8], rcx
    mov [rip + {fault} + {gprs} + 16], rdx
    mov [rip + {fault} + {gprs} + 24], rbx
    mov [rip + {fault} + {gprs} + 40], rbp
    mov [rip + {fault} + {gprs} + 48], rsi
    mov [rip + {fault} + {gprs} + 56], rdi
    mov [rip + {fault} + {gprs} + 64], r8
    mov [rip + {fault} + {gprs} + 72], r9
    mov [rip + {fault} + {gprs} + 80], r10
    mov [rip + {fault} + {gprs} + 88], r11
    mov [rip + {fault} + {gprs} + 96], r12
    mov [rip + {fault} + {gprs} + 104], r13
    mov [rip + {fault} + {gprs} + 112], r14
    mov [rip + {fault} + {gprs} + 120], r15
    lea rax, [rsp + 32]
    mov [rip + {fault} + {gprs} + 32], rax
    mov rax, [rsp + 8]
    mov [rip + {fault} + {rip}], rax
    mov qword ptr [rip + {fault} + {trap}], 13
    mov rax, [rsp]
    mov [rip + {fault} + {error}], rax
    mov qword ptr [rip + {fault} + {cr2}], 0
    mov qword ptr [rip + {fault} + {active}], 1
    mov rsp, [rip + {resume_rsp}]
    jmp phx_fault_resume
.global phx_pf_handler
phx_pf_handler:
    # #PF pushes an error code: same frame shape as #GP. Capture first, then
    # ask the resolver whether the faulting vmalloc VA has a guest PTE now.
    mov [rip + {fault} + {gprs} + 0], rax
    mov [rip + {fault} + {gprs} + 8], rcx
    mov [rip + {fault} + {gprs} + 16], rdx
    mov [rip + {fault} + {gprs} + 24], rbx
    mov [rip + {fault} + {gprs} + 40], rbp
    mov [rip + {fault} + {gprs} + 48], rsi
    mov [rip + {fault} + {gprs} + 56], rdi
    mov [rip + {fault} + {gprs} + 64], r8
    mov [rip + {fault} + {gprs} + 72], r9
    mov [rip + {fault} + {gprs} + 80], r10
    mov [rip + {fault} + {gprs} + 88], r11
    mov [rip + {fault} + {gprs} + 96], r12
    mov [rip + {fault} + {gprs} + 104], r13
    mov [rip + {fault} + {gprs} + 112], r14
    mov [rip + {fault} + {gprs} + 120], r15
    lea rax, [rsp + 32]
    mov [rip + {fault} + {gprs} + 32], rax
    mov rax, [rsp + 8]
    mov [rip + {fault} + {rip}], rax
    mov rax, [rsp]
    mov [rip + {fault} + {error}], rax
    mov rax, cr2
    mov [rip + {fault} + {cr2}], rax
    mov qword ptr [rip + {fault} + {trap}], 14
    # Resolve on a private, aligned stack; R15 (guest value already saved)
    # carries the return frame across the call.
    mov r15, rsp
    # uefi's x86_64 ABI is Win64: the first argument is RCX and the callee
    # may use 32 bytes of shadow space above the return address.
    lea rsp, [rip + {pf_stack} + 16384 - 64]
    mov rcx, cr2
    call phx_pf_resolve
    mov rsp, r15
    test eax, eax
    jz 1f
    # Mapped: restore every guest register and retry the instruction.
    mov rax, [rip + {fault} + {gprs} + 0]
    mov rcx, [rip + {fault} + {gprs} + 8]
    mov rdx, [rip + {fault} + {gprs} + 16]
    mov rbx, [rip + {fault} + {gprs} + 24]
    mov rbp, [rip + {fault} + {gprs} + 40]
    mov rsi, [rip + {fault} + {gprs} + 48]
    mov rdi, [rip + {fault} + {gprs} + 56]
    mov r8, [rip + {fault} + {gprs} + 64]
    mov r9, [rip + {fault} + {gprs} + 72]
    mov r10, [rip + {fault} + {gprs} + 80]
    mov r11, [rip + {fault} + {gprs} + 88]
    mov r12, [rip + {fault} + {gprs} + 96]
    mov r13, [rip + {fault} + {gprs} + 104]
    mov r14, [rip + {fault} + {gprs} + 112]
    mov r15, [rip + {fault} + {gprs} + 120]
    # #PF pushed an error code ahead of the IRET frame; discard it.
    add rsp, 8
    iretq
1:
    mov qword ptr [rip + {fault} + {active}], 1
    mov rsp, [rip + {resume_rsp}]
    jmp phx_fault_resume
.global phx_db_handler
phx_db_handler:
    push rax
    push rcx
    push rdx
    push r9
    mov rax, cr0
    mov r9, rax
    xor rax, rax
    mov dr7, rax
    mov dx, 0x3f8
    mov al, 0x44
    out dx, al
    mov rax, [rsp+32]
    mov rcx, 16
db_rip_hex:
    rol rax, 4
    mov r9, rax
    and r9, 0xf
    add r9b, 0x30
    cmp r9b, 0x39
    jbe db_rip_put
    add r9b, 7
db_rip_put:
    mov al, r9b
    out dx, al
    loop db_rip_hex
    mov rax, dr6
    mov rcx, 8
db_dr6_hex:
    rol rax, 4
    mov r9, rax
    and r9, 0xf
    add r9b, 0x30
    cmp r9b, 0x39
    jbe db_dr6_put
    add r9b, 7
db_dr6_put:
    mov al, r9b
    out dx, al
    loop db_dr6_hex
    mov rax, 0x41800000
    mov eax, [rax]
    mov rcx, 8
db_mem_hex:
    rol rax, 4
    mov r9, rax
    and r9, 0xf
    add r9b, 0x30
    cmp r9b, 0x39
    jbe db_mem_put
    add r9b, 7
db_mem_put:
    mov al, r9b
    out dx, al
    loop db_mem_hex
    mov al, 10
    out dx, al
    pop r9
    pop rdx
    pop rcx
    pop rax
    iretq
"#,
    fault = sym FAULT,
    gprs = const core::mem::offset_of!(FaultRecord, gprs),
    rip = const core::mem::offset_of!(FaultRecord, rip),
    trap = const core::mem::offset_of!(FaultRecord, trap),
    error = const core::mem::offset_of!(FaultRecord, error),
    cr2 = const core::mem::offset_of!(FaultRecord, cr2),
    active = const core::mem::offset_of!(FaultRecord, active),
    resume_rsp = sym FAULT_RESUME_RSP,
    pf_stack = sym PF_STACK,
);

#[repr(align(16))]
struct PfStack([u8; 16_384]);
static mut PF_STACK: PfStack = PfStack([0; 16_384]);

/// One-shot write watchpoint on the staged DTB. Leave the firmware IDT
/// alone: its own #DB handler prints RIP/DR6 to serial for us.
pub unsafe fn install_dtb_watch(addr: u64) {
    core::arch::asm!("mov dr0, {}", in(reg) addr, options(nostack));
    // Local write breakpoint, 4-byte length: L0=1, R/W0=01, LEN0=00.
    core::arch::asm!("mov dr7, {}", in(reg) 0x10001u64, options(nostack));
}

pub unsafe fn clear_dtb_watch() {
    core::arch::asm!("mov rax, 0", out("rax") _, options(nostack));
    core::arch::asm!("xor rax, rax; mov dr7, rax", options(nostack));
}

/// EDK II's protocol-list walker dereferences a NULL list link and takes a
/// #PF at -16 once a translated guest fires its first firmware event. Add a
/// NULL check to that one comparison; leave the rest untouched. Called from
/// the UEFI entry point before any firmware service can walk the list, and
/// again (idempotently) with the JIT's fault IDT.
pub unsafe fn patch_firmware_null_link() {
    unsafe {
        let patch: [u8; 8] = [0x48, 0x85, 0xf6, 0x74, 0x2d, 0x90, 0x90, 0x90];
        let mut cr0: u64;
        core::arch::asm!("mov {}, cr0", out(reg) cr0, options(nomem, nostack));
        let saved = cr0;
        cr0 &= !(1u64 << 16); // CR0.WP: allow writing the firmware code page
        core::arch::asm!("mov cr0, {}", in(reg) cr0, options(nomem, nostack));
        core::ptr::copy_nonoverlapping(
            patch.as_ptr(),
            0x7fb8_8944usize as *mut u8,
            patch.len(),
        );
        core::arch::asm!("mov cr0, {}", in(reg) saved, options(nomem, nostack));
    }
}

pub unsafe fn install_fault_idt() {
    unsafe {
        core::arch::asm!("sidt [rdi]", in("rdi") core::ptr::addr_of_mut!(OLD_IDT), options(nostack));
        // Copy the live firmware IDT and redirect only #UD and #PF. A private
        // table containing just those two gates would turn the first timer
        // interrupt into #GP -> #DF -> triple fault reset.
        let src = OLD_IDT.base as *const u64;
        let words = ((OLD_IDT.limit as usize) + 1).min(core::mem::size_of_val(&IDT)) / 8;
        for (i, slot) in IDT.iter_mut().enumerate().take(words) {
            *slot = core::ptr::read_volatile(src.add(i));
        }
        for (vector, handler) in [
            (6usize, phx_ud_handler as u64),
            (13usize, phx_gp_handler as u64),
            (14usize, phx_pf_handler as u64),
        ] {
            let lo = IDT[vector * 2];
            let hi = IDT[vector * 2 + 1];
            // Keep selector, IST and attribute bytes; replace the offset.
            IDT[vector * 2] = (lo & 0x0000_ffff_ffff_0000)
                | ((handler >> 16) & 0xffff) << 48
                | (handler & 0xffff);
            IDT[vector * 2 + 1] = (hi & !0xffff_ffff) | ((handler >> 32) & 0xffff_ffff);
        }
        let idtr = Idtr {
            limit: (core::mem::size_of_val(&IDT) - 1) as u16,
            base: IDT.as_ptr() as u64,
        };
        core::arch::asm!("lidt [rdi]", in("rdi") &idtr as *const Idtr, options(nostack));
        crate::host::patch_firmware_null_link();
        crate::thunks::slog(b"FAULT-IDT base=0x");
        crate::thunks::slog_u64(IDT.as_ptr() as u64);
        for vector in [6usize, 13, 14] {
            let lo = IDT[vector * 2];
            let hi = IDT[vector * 2 + 1];
            let target = (lo & 0xffff) | ((lo >> 48) & 0xffff) << 16 | (hi & 0xffff_ffff) << 32;
            crate::thunks::slog(b" gate");
            crate::thunks::slog_u64(vector as u64);
            crate::thunks::slog(b"=0x");
            crate::thunks::slog_u64(target);
        }
        crate::thunks::slog(b"\nFAULT-IDT installed\n");
    }
}

pub unsafe fn restore_idt() {
    unsafe {
        core::arch::asm!("lidt [rdi]", in("rdi") &OLD_IDT as *const Idtr, options(nostack));
    }
}

extern "C" {
    fn phx_ud_handler();
    fn phx_gp_handler();
    fn phx_translation_helper();
    fn phx_pf_handler();
    fn phx_db_handler();
}

// ---- diag feature: minimal, self-contained IDT around Machine::run --------
// The old install_fault_idt above is dead code with hardcoded CS and a hlt
// handler that never reports. This path is opt-in via `--features diag` and
// leaves the default build byte-for-byte unchanged.

#[cfg(feature = "diag")]
#[repr(C)]
struct DiagRecord {
    vec: u64,
    rip: u64,
    cr2: u64,
    err: u64,
    saved_rsp: u64,
    active: u64,
}

#[cfg(feature = "diag")]
static mut DIAG_REC: DiagRecord = DiagRecord {
    vec: 0, rip: 0, cr2: 0, err: 0, saved_rsp: 0, active: 0,
};
#[cfg(feature = "diag")]
static mut DIAG_STACK: [u8; 4096] = [0; 4096];
#[cfg(feature = "diag")]
static mut DIAG_IDT: [u64; 512] = [0; 512];
#[cfg(feature = "diag")]
static mut DIAG_OLD_IDT: Idtr = Idtr { limit: 0, base: 0 };

#[cfg(feature = "diag")]
unsafe fn diag_set_gate(index: usize, handler: u64, cs: u64) {
    let lo = handler & 0xffff;
    let mid = (handler >> 16) & 0xffff;
    let hi = handler >> 32;
    DIAG_IDT[index * 2] = lo | (cs << 16) | (0x8eu64 << 40) | (mid << 48);
    DIAG_IDT[index * 2 + 1] = hi;
}

/// Install gates for #UD(6), #GP(13), #PF(14) and #SS(12). CS comes from the
/// running firmware, never a hardcoded selector. Interrupts stay masked.
#[cfg(feature = "diag")]
pub unsafe fn install_diag_idt() {
    let cs: u64;
    core::arch::asm!("mov {}, cs", out(reg) cs, options(nomem, nostack));
    core::arch::asm!(
        "cli",
        "sidt [rdi]",
        in("rdi") core::ptr::addr_of_mut!(DIAG_OLD_IDT),
        options(nostack),
    );
    core::ptr::write_bytes(core::ptr::addr_of_mut!(DIAG_IDT), 0, core::mem::size_of_val(&DIAG_IDT));
    diag_set_gate(6, phx_diag_ud as *const () as u64, cs);
    diag_set_gate(12, phx_diag_ss as *const () as u64, cs);
    diag_set_gate(13, phx_diag_gp as *const () as u64, cs);
    diag_set_gate(14, phx_diag_pf as *const () as u64, cs);
    let idtr = Idtr {
        limit: (core::mem::size_of_val(&DIAG_IDT) - 1) as u16,
        base: core::ptr::addr_of!(DIAG_IDT) as u64,
    };
    core::arch::asm!(
        "lidt [rsi]",
        in("rsi") &idtr as *const Idtr,
        options(nostack),
    );
}

#[cfg(feature = "diag")]
pub unsafe fn restore_diag_idt() {
    core::arch::asm!(
        "cli",
        "lidt [rdi]",
        "sti",
        in("rdi") &DIAG_OLD_IDT as *const Idtr,
        options(nostack),
    );
}

/// Print the capture once. The handler prints first when it halts the PE;
/// this is the fallback when Machine::run actually stops.
#[cfg(feature = "diag")]
pub fn diag_finish(con: &Con) {
    unsafe {
        if (*core::ptr::addr_of!(DIAG_REC)).active != 0 {
            return;
        }
    }
    con.puts(b"DIAG vec=0 rip=0x");
    con.hex(0, 16);
    con.puts(b" cr2=0x");
    con.hex(0, 16);
    con.puts(b" err=0x");
    con.hex(0, 16);
    con.puts(b"\r\n");
}

/// Called from the assembly handler on its own stack. No interrupts, no
/// frame access; only the captured record and the global ConOut are used.
#[cfg(feature = "diag")]
#[no_mangle]
pub extern "C" fn diag_emit_from_handler() {
    unsafe {
        let rec = core::ptr::addr_of_mut!(DIAG_REC);
        if (*rec).active == 0 {
            return;
        }
        (*rec).active = 2; // reentry guard; a fault in ConOut is ignored
        let vector = (*rec).vec;
        let rip = (*rec).rip;
        let cr2 = (*rec).cr2;
        let err = (*rec).err;
        let con = con();
        con.puts(b"DIAG vec=");
        con.hex(vector, 2);
        con.puts(b" rip=0x");
        con.hex(rip, 16);
        con.puts(b" cr2=0x");
        con.hex(cr2, 16);
        con.puts(b" err=0x");
        con.hex(err, 16);
        con.puts(b"\r\n");
    }
}

#[cfg(feature = "diag")]
core::arch::global_asm!(
    r#"
.global phx_diag_halt
phx_diag_halt:
    cli
    hlt
    jmp phx_diag_halt

.global phx_diag_ud
phx_diag_ud:
    push 6
    jmp phx_diag_noerr

.global phx_diag_ss
phx_diag_ss:
    push 12
    jmp phx_diag_err

.global phx_diag_gp
phx_diag_gp:
    push 13
    jmp phx_diag_err

.global phx_diag_pf
phx_diag_pf:
    push 14
    jmp phx_diag_err

phx_diag_noerr:
    push rax
    push rcx
    push rdx
    push rbx
    push rbp
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    push r12
    push r13
    push r14
    push r15
    pushfq
    lea rcx, [rip + {rec}]
    mov rdx, [rsp + 128]
    mov [rcx + 0], rdx
    xor rdx, rdx
    mov [rcx + 24], rdx
    mov rdx, [rsp + 136]
    mov [rcx + 8], rdx
    mov rdx, cr2
    mov [rcx + 16], rdx
    mov [rcx + 32], rsp
    mov qword ptr [rcx + 40], 1
    lea rsp, [rip + {stack}]
    add rsp, {stack_top}
    and rsp, -16
    call {emit}
    lea rcx, [rip + {rec}]
    mov rsp, [rcx + 32]
    lea rax, [rip + phx_diag_halt]
    mov [rsp + 136], rax
    popfq
    pop r15
    pop r14
    pop r13
    pop r12
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rbp
    pop rbx
    pop rdx
    pop rcx
    pop rax
    add rsp, 8
    iretq

phx_diag_err:
    push rax
    push rcx
    push rdx
    push rbx
    push rbp
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    push r12
    push r13
    push r14
    push r15
    pushfq
    lea rcx, [rip + {rec}]
    mov rdx, [rsp + 128]
    mov [rcx + 0], rdx
    mov rdx, [rsp + 136]
    mov [rcx + 24], rdx
    mov rdx, [rsp + 144]
    mov [rcx + 8], rdx
    mov rdx, cr2
    mov [rcx + 16], rdx
    mov [rcx + 32], rsp
    mov qword ptr [rcx + 40], 1
    lea rsp, [rip + {stack}]
    add rsp, {stack_top}
    and rsp, -16
    call {emit}
    lea rcx, [rip + {rec}]
    mov rsp, [rcx + 32]
    lea rax, [rip + phx_diag_halt]
    mov [rsp + 144], rax
    popfq
    pop r15
    pop r14
    pop r13
    pop r12
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rbp
    pop rbx
    pop rdx
    pop rcx
    pop rax
    add rsp, 8
    add rsp, 8
    iretq
"#,
    rec = sym DIAG_REC,
    stack = sym DIAG_STACK,
    stack_top = const core::mem::size_of::<[u8; 4096]>() - 8,
    emit = sym diag_emit_from_handler,
);

#[cfg(feature = "diag")]
extern "C" {
    fn phx_diag_ud();
    fn phx_diag_ss();
    fn phx_diag_gp();
    fn phx_diag_pf();
}

#[cfg(all(test, feature = "linux-boot"))]
mod shadow_tests {
    use super::*;

    struct Tables {
        pml4: Box<[u64; 512]>,
        pdpt: Box<[u64; 512]>,
        pd: Box<[u64; 512]>,
        pts: Box<[[u64; 512]; 3]>,
    }

    impl Tables {
        fn new() -> (Self, ShadowMmu) {
            let tables = Self {
                pml4: Box::new([0; 512]),
                pdpt: Box::new([0; 512]),
                pd: Box::new([0; 512]),
                pts: Box::new([[0; 512]; 3]),
            };
            let pt_ptrs = [
                tables.pts[0].as_ptr() as u64,
                tables.pts[1].as_ptr() as u64,
                tables.pts[2].as_ptr() as u64,
            ];
            let mmu = ShadowMmu::new(
                tables.pml4.as_ptr() as u64,
                tables.pdpt.as_ptr() as u64,
                tables.pd.as_ptr() as u64,
                &pt_ptrs,
                FIX_WINDOW_BASE,
                FIX_WINDOW_SIZE,
                ShadowGranule::FourKiB,
            );
            (tables, mmu)
        }
    }

    #[test]
    fn host_pte_encoding_drops_arm_attribute_and_reserved_bits() {
        // Bits 2..11 and 58..63 are attributes/reserved on ARM64 and either
        // attributes or reserved on x86. None may survive into the host PTE.
        let dirty = 0xc000_0000_1234_50ffu64;
        let four_k = host_pte_word(dirty, u64::MAX);
        assert_eq!(four_k, 0x0000_0000_1234_5007);
        assert_eq!(four_k & !0xfff, 0x1234_5000);

        let two_m = host_huge_pte_word(dirty, u64::MAX);
        assert_eq!(two_m, 0x0000_0000_1234_5087);
        assert_eq!(two_m & SHADOW_FLAG_PS, SHADOW_FLAG_PS);
        assert_eq!(two_m & 0xfff, 0x087);
    }

    #[test]
    fn sync_from_guest_pte_uses_only_the_arm_frame() {
        let (tables, mut mmu) = Tables::new();
        let va = FIX_WINDOW_BASE + 0x11 * 4096;
        let arm = 0xc000_0000_1234_50ffu64;
        assert!(mmu.sync_from_guest_pte(va, arm));

        let pt_index = ((va >> 12) & 0x1ff) as usize;
        assert_eq!(tables.pts[0][pt_index], 0x1234_5007);
        assert_eq!(tables.pd[FIX_PD_FIRST], tables.pts[0].as_ptr() as u64 | 0x7);
        assert_eq!(mmu.pending_count(), 1);
        assert!(mmu.needs_flush());
        assert_eq!(mmu.flush(), 1);
        assert!(!mmu.needs_flush());
        assert_eq!(mmu.flush_count(), 1);
    }

    #[test]
    fn non_present_guest_pte_clears_the_host_mapping() {
        let (tables, mut mmu) = Tables::new();
        let va = FIX_WINDOW_BASE + 0x22 * 4096;
        assert!(mmu.map_page(va, 0x1234_5000, 0));
        let pt_index = ((va >> 12) & 0x1ff) as usize;
        assert_eq!(tables.pts[0][pt_index], 0x1234_5007);

        assert!(mmu.sync_from_guest_pte(va, 0));
        assert_eq!(tables.pts[0][pt_index], 0);
        assert_eq!(mmu.pending_count(), 2);
    }

    #[test]
    fn pending_ring_collapses_to_full_flush_on_overflow() {
        let (_tables, mut mmu) = Tables::new();
        for i in 0..SHADOW_PENDING_LEN + 1 {
            assert!(mmu.map_page(
                FIX_WINDOW_BASE + i as u64 * 4096,
                0x2000_0000 + i as u64 * 4096,
                0,
            ));
        }
        assert_eq!(mmu.pending_count(), SHADOW_PENDING_LEN);
        assert!(mmu.flush_all);
        assert!(mmu.needs_flush());
        assert_eq!(mmu.flush(), 1);
        assert_eq!(mmu.pending_count(), 0);
        assert!(!mmu.flush_all);
    }

    #[test]
    fn two_mib_window_installs_leaves_without_arm_attrs() {
        let pml4 = Box::new([0u64; 512]);
        let pdpt = Box::new([0u64; 512]);
        let pd = Box::new([0u64; 512]);
        let base = 0xffff_8000_0000_0000u64;
        let mut mmu = ShadowMmu::new(
            pml4.as_ptr() as u64,
            pdpt.as_ptr() as u64,
            pd.as_ptr() as u64,
            &[],
            base,
            4 * TWO_MIB,
            ShadowGranule::TwoMiB,
        );

        let va = base + TWO_MIB;
        let arm_block = 0xc000_0000_1000_00e3u64;
        assert!(mmu.sync_from_guest_pte(va, arm_block));
        let pd_index = ((va >> 21) & 0x1ff) as usize;
        assert_eq!(pd[pd_index], 0x1000_0087);
        assert!(mmu.needs_flush());
        assert!(!mmu.contains(base.wrapping_sub(TWO_MIB)));
        assert!(!mmu.unmap_page(base.wrapping_sub(TWO_MIB)));
    }
}
