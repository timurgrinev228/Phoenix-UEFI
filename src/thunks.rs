//! Synthetic guest UEFI tables. Every function pointer visible to the ARM64
//! guest is an ARM64 `svc #slot; ret` thunk; the dispatcher maps the slot to a
//! real x86_64 BootServices / protocol / RuntimeServices pointer.
//!
//! Layout:
//!   1..=44     BootServices
//!   45..=53    ConOut protocol methods
//!   54..=67    RuntimeServices methods
//!   68..=127   dynamically wrapped protocols (SimpleFileSystem, File, GOP, ...)

use crate::efi::{self, BootServices, Guid, RuntimeServices, Status, SystemTable, TextIn, TextOut};
use alloc::alloc::{alloc, dealloc, Layout};
use core::sync::atomic::{AtomicUsize, Ordering};

#[path = "acpi.rs"]
pub(crate) mod acpi;

pub const RET: [u8; 4] = [0xc0, 0x03, 0x5f, 0xd6];
pub const MAX_SLOTS: usize = 256;
pub const BOOT_SLOTS: usize = 44;
pub const CON_OUT_BASE: usize = 45;
pub const CON_OUT_METHODS: usize = 9;
pub const RUNTIME_BASE: usize = 54;
pub const RUNTIME_METHODS: usize = 14;
pub const DYNAMIC_BASE: usize = 68;
pub const CON_IN_BASE: usize = 240;
pub const DUMMY_FILE_BASE: usize = 244;
pub const DUMMY_FILE_METHODS: usize = 11;
pub const CON_IN_METHODS: usize = 2;
pub const ARENA_BYTES: usize = 65536;
/// One shared SVC slot set for every EFI_FILE_PROTOCOL instance; the guest
/// This is mapped to the host This at dispatch instead of allocating new
/// slots per opened file (refresh opens far more files than the slot pool).
pub const FILE_BASE: usize = DYNAMIC_BASE;
pub const FILE_MAP_LEN: usize = 512;

#[derive(Clone, Copy)]
struct FileMap {
    guest: u64,
    host: usize,
}

const EFI_UNSUPPORTED: u64 = 0x8000_0000_0000_0003;
const EFI_NOT_FOUND: u64 = 0x8000_0000_0000_000E;
const EFI_INVALID_PARAMETER: u64 = 0x8000_0000_0000_0002;

/// Refuse a firmware call whose function pointer or interface is missing.
/// Firmware dereferences `This` before validating it; passing zero makes it
/// fault inside boot services with a null `RSI`.
unsafe fn native_guard(slot: usize, reason: &[u8]) -> u64 {
    slog(b"NATIVE-GUARD slot=");
    slog_u64(slot as u64);
    slog(b" reason=");
    slog(reason);
    slog(b"
");
    EFI_INVALID_PARAMETER
}
const EFI_BUFFER_TOO_SMALL: u64 = 0x8000_0000_0000_0005;
const EFI_NOT_READY: u64 = 0x8000_0000_0000_0006;
/// BootServices slot for WaitForEvent. Slot 10 is SetTimer and must never be
/// hijacked or have its third argument (FireTriggerTime) dereferenced.
const WAIT_FOR_EVENT_SLOT: usize = 11;
const GET_MEMORY_MAP_SLOT: usize = 5;
const ALLOCATE_PAGES_SLOT: usize = 3;
const FREE_PAGES_SLOT: usize = 4;
const EXIT_BOOT_SERVICES_SLOT: usize = 27;
const LOAD_FILE2_GUID: Guid = Guid {
    data1: 0x4006_c0c1,
    data2: 0xfcb3,
    data3: 0x403e,
    data4: [0x99, 0x6d, 0x4a, 0x6c, 0x87, 0x24, 0xe0, 0x6d],
};
const INITRD_MEDIA_GUID: Guid = Guid {
    data1: 0x5568_e427,
    data2: 0x68fc,
    data3: 0x4f3d,
    data4: [0xac, 0x74, 0xca, 0x55, 0x52, 0x31, 0xcc, 0x68],
};
const LF2_HANDLE: u64 = 0x3000;
/// Exact native-reference load options (UEFI UTF-16LE), with efi=noruntime
/// added for the translation layer. rEFInd's own options carry a dtb= path
/// that makes the stub try to load a DTB from the filesystem.
#[cfg(feature = "linux-boot")]
const STUB_OPTIONS_ASCII: &[u8] = b"console=ttyAMA0,115200 earlycon=pl011,0x9000000 initrd=\\EFI\\arm64\\initramfs.cpio.gz efi=noruntime\0";
#[cfg(feature = "linux-boot")]
const fn stub_options_utf16() -> [u16; 98] {
    let mut out = [0u16; 98];
    let mut i = 0;
    while i < 98 { out[i] = STUB_OPTIONS_ASCII[i] as u16; i += 1; }
    out
}
#[cfg(feature = "linux-boot")]
static STUB_OPTIONS: [u16; 98] = stub_options_utf16();

/// Staged Linux boot files. The outer loader reads them from ESP before
/// handing control to rEFInd; the kernel stub's LoadFile2 calls and the
/// ExitBootServices hook use these guest-visible copies.
#[cfg(feature = "linux-boot")]
static STAGED_INITRD_PTR: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
static STAGED_INITRD_LEN: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
static STAGED_DTB_PTR: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
static STAGED_DTB_LEN: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
static STAGED_KERNEL_PTR: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
static STAGED_KERNEL_LEN: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
static STAGED_IMAGE_PTR: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
static STAGED_IMAGE_LEN: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
static STAGED_KERNEL_HANDLE: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "linux-boot")]
static STAGED_REFIND_PTR: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
static STAGED_REFIND_LEN: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
static LOAD_FILE2_SLOT: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
static LF2_IFACE: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
static CHAIN_ACTIVE: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
static SVC_COUNT: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
static AUTO_KEY_COUNT: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
static AUTO_KEY_USED: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
static SVC_LOG_COUNT: AtomicUsize = AtomicUsize::new(0);

#[cfg(feature = "linux-boot")]
pub fn svc_count() -> usize {
    SVC_COUNT.load(Ordering::Relaxed)
}
#[cfg(feature = "linux-boot")]
static LAST_LOADED_IFACE: AtomicUsize = AtomicUsize::new(0);

#[cfg(feature = "linux-boot")]
pub fn stage_linux_files(dtb: &[u8], initrd: &[u8]) {
    STAGED_DTB_PTR.store(dtb.as_ptr() as usize, Ordering::Relaxed);
    STAGED_DTB_LEN.store(dtb.len(), Ordering::Relaxed);
    STAGED_INITRD_PTR.store(initrd.as_ptr() as usize, Ordering::Relaxed);
    STAGED_INITRD_LEN.store(initrd.len(), Ordering::Relaxed);
}

#[cfg(feature = "linux-boot")]
pub fn stage_linux_kernel(bytes: &[u8]) {
    STAGED_KERNEL_PTR.store(bytes.as_ptr() as usize, Ordering::Relaxed);
    STAGED_KERNEL_LEN.store(bytes.len(), Ordering::Relaxed);
}

#[cfg(feature = "linux-boot")]
pub fn stage_linux_image(bytes: &[u8]) {
    STAGED_IMAGE_PTR.store(bytes.as_ptr() as usize, Ordering::Relaxed);
    STAGED_IMAGE_LEN.store(bytes.len(), Ordering::Relaxed);
}

#[cfg(feature = "linux-boot")]
pub fn staged_linux_image() -> Option<&'static [u8]> {
    let ptr = STAGED_IMAGE_PTR.load(Ordering::Relaxed);
    let len = STAGED_IMAGE_LEN.load(Ordering::Relaxed);
    if ptr == 0 || len == 0 {
        return None;
    }
    Some(unsafe { core::slice::from_raw_parts(ptr as *const u8, len) })
}

#[cfg(feature = "linux-boot")]
pub fn mark_staged_kernel_handle(handle: u64) {
    STAGED_KERNEL_HANDLE.store(handle, Ordering::Relaxed);
}

#[cfg(feature = "linux-boot")]
pub fn is_staged_kernel_handle(handle: u64) -> bool {
    let expected = STAGED_KERNEL_HANDLE.load(Ordering::Relaxed);
    expected != 0 && expected == handle
}

#[cfg(feature = "linux-boot")]
pub fn staged_kernel_handle() -> u64 {
    STAGED_KERNEL_HANDLE.load(Ordering::Relaxed)
}

/// Set while the original vmlinuz-virt EFI stub runs at top level. Its
/// ExitBootServices must return to the stub instead of redirecting to the
/// raw-Image handoff used by the legacy chain.
#[cfg(feature = "linux-boot")]
static STUB_ACTIVE: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
pub fn set_stub_active() { STUB_ACTIVE.store(1, Ordering::Relaxed); }
#[cfg(feature = "linux-boot")]
pub fn clear_stub_active() { STUB_ACTIVE.store(0, Ordering::Relaxed); }
#[cfg(feature = "linux-boot")]
pub fn stub_active() -> bool { STUB_ACTIVE.load(Ordering::Relaxed) != 0 }

/// Bump cursor for stub AllocatePages calls, inside guest RAM and below the
/// synthetic UEFI table. Initialised before the stub starts.
#[cfg(feature = "linux-boot")]
static STUB_ALLOC_NEXT: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0x6000_0000);
#[cfg(feature = "linux-boot")]
pub fn reset_stub_allocator() { STUB_ALLOC_NEXT.store(0x6000_0000, Ordering::Relaxed); }

#[cfg(feature = "linux-boot")]
pub fn restore_stub_load_options() {
    let p = LAST_LOADED_IFACE.load(Ordering::Relaxed);
    if p != 0 {
        unsafe {
            let q = p as *mut u64;
            *q.add(5) = (STUB_OPTIONS.len() * 2) as u64;
            *q.add(6) = STUB_OPTIONS.as_ptr() as u64;
        }
    }
}

/// Reserve and map guest RAM before our handoff. This must use the native
/// firmware allocator; after the handoff no BootServices call may reach it.
#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
pub unsafe fn reserve_stub_guest_ram(tables: &mut GuestTables) -> bool {
    type AP = extern "efiapi" fn(usize, usize, usize, *mut u64) -> usize;
    let f: AP = core::mem::transmute(tables.native[ALLOCATE_PAGES_SLOT - 1]);
    if (f as usize) == 0 { return false; }
    let mut addr = 0x4000_0000u64;
    let st = f(2, 2, 0x30000, &mut addr); // AllocateAddress, LoaderData, 768 MiB
    slog(b"STUB-RAM reserve=0x40000000 ret=0x"); slog_u64(st as u64);
    slog(b" addr=0x"); slog_u64(addr); slog(b"\n");
    st == 0 && addr == 0x4000_0000
}

#[cfg(feature = "linux-boot")]
pub fn stage_refind_image(bytes: &[u8]) {
    STAGED_REFIND_PTR.store(bytes.as_ptr() as usize, Ordering::Relaxed);
    STAGED_REFIND_LEN.store(bytes.len(), Ordering::Relaxed);
}

#[cfg(feature = "linux-boot")]
pub fn staged_refind_image() -> Option<&'static [u8]> {
    let ptr = STAGED_REFIND_PTR.load(Ordering::Relaxed);
    let len = STAGED_REFIND_LEN.load(Ordering::Relaxed);
    if ptr == 0 || len == 0 {
        return None;
    }
    Some(unsafe { core::slice::from_raw_parts(ptr as *const u8, len) })
}

#[cfg(feature = "linux-boot")]
pub fn staged_linux_kernel() -> Option<&'static [u8]> {
    let ptr = STAGED_KERNEL_PTR.load(Ordering::Relaxed);
    let len = STAGED_KERNEL_LEN.load(Ordering::Relaxed);
    if ptr == 0 || len == 0 {
        return None;
    }
    Some(unsafe { core::slice::from_raw_parts(ptr as *const u8, len) })
}

#[cfg(feature = "linux-boot")]
pub fn staged_linux_files() -> Option<(&'static [u8], &'static [u8])> {
    let dtb_ptr = STAGED_DTB_PTR.load(Ordering::Relaxed);
    let dtb_len = STAGED_DTB_LEN.load(Ordering::Relaxed);
    let initrd_ptr = STAGED_INITRD_PTR.load(Ordering::Relaxed);
    let initrd_len = STAGED_INITRD_LEN.load(Ordering::Relaxed);
    if dtb_ptr == 0 || dtb_len == 0 || initrd_ptr == 0 || initrd_len == 0 {
        return None;
    }
    let dtb = unsafe { core::slice::from_raw_parts(dtb_ptr as *const u8, dtb_len) };
    let initrd = unsafe { core::slice::from_raw_parts(initrd_ptr as *const u8, initrd_len) };
    Some((dtb, initrd))
}

#[derive(Clone, Copy)]
pub struct Loaded {
    pub handle: u64,
    pub base: u64,
    pub size: usize,
    pub entry: u32,
}

impl Loaded {
    pub const fn new() -> Self { Self { handle: 0, base: 0, size: 0, entry: 0 } }
}

static mut LOADED: [Loaded; 16] = [Loaded::new(); 16];
static LOADED_COUNT: AtomicUsize = AtomicUsize::new(0);
static CON: AtomicUsize = AtomicUsize::new(0);
/// Ninth and tenth AAPCS64 arguments live on the guest stack (X0-X7 are the
/// only argument registers). Blt passes Height and Delta there.
static ARG8: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
static ARG9: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
static START_CB: AtomicUsize = AtomicUsize::new(0);
/// The real x64 image handle passed to efi_main; its LoadedImage protocol has
/// the firmware DeviceHandle and FilePath we can reuse for the ARM64 path.
static NATIVE_IMAGE: AtomicUsize = AtomicUsize::new(0);
static START_DEPTH: AtomicUsize = AtomicUsize::new(0);

pub type StartImageFn = fn(&mut GuestTables, Loaded) -> u64;

#[cfg(feature = "linux-boot")]
pub type LinuxBootFn = fn(&mut GuestTables) -> u64;
#[cfg(feature = "linux-boot")]
static LINUX_BOOT_CB: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "linux-boot")]
pub static DEFERRED_LINUX_BOOT: AtomicUsize = AtomicUsize::new(0);

#[cfg(feature = "linux-boot")]
pub fn deferred_linux_boot() -> bool {
    DEFERRED_LINUX_BOOT.load(Ordering::Relaxed) != 0
}

#[cfg(feature = "linux-boot")]
pub fn clear_deferred_linux_boot() {
    DEFERRED_LINUX_BOOT.store(0, Ordering::Relaxed);
}

#[cfg(feature = "linux-boot")]
pub fn set_linux_boot_callback(f: LinuxBootFn) {
    LINUX_BOOT_CB.store(f as usize, Ordering::Relaxed);
}

pub fn set_start_callback(f: StartImageFn) {
    START_CB.store(f as usize, Ordering::Relaxed);
}

pub fn set_con(con: *mut TextOut) { CON.store(con as usize, Ordering::Relaxed); }
pub fn set_arg8(v: u64) { ARG8.store(v, Ordering::Relaxed); }
pub fn set_native_image(h: usize) { NATIVE_IMAGE.store(h, Ordering::Relaxed); }
pub fn set_stack_args(a9: u64, a10: u64) {
    ARG8.store(a9, Ordering::Relaxed);
    ARG9.store(a10, Ordering::Relaxed);
}

#[cfg(feature = "linux-boot")]
pub fn slog(msg: &[u8]) {
    if cfg!(feature = "trace") {
        for &byte in msg {
            console_putc(byte);
        }
    } else {
        let _ = msg;
    }
}

/// Write one byte to the host COM1 port. Used for the guest's console
/// output, which shares the serial line with the firmware.
pub fn console_putc(byte: u8) {
    unsafe {
        core::arch::asm!(
            "out dx, al",
            in("dx") 0x3f8u16,
            in("al") byte,
            options(nostack),
        );
    }
}

#[cfg(feature = "linux-boot")]
pub fn slog_u64(mut value: u64) {
    let mut bytes = [0u8; 16];
    for slot in bytes.iter_mut() {
        let digit = (value >> 60) as u8;
        *slot = if digit < 10 { b'0' + digit } else { b'A' + digit - 10 };
        value <<= 4;
    }
    slog(&bytes);
}

/// The LoadFile2 SVC slot and guest interface addresses live in globals. They
/// point into the guest arena, so they must be rebuilt with it and must not
/// survive a nested StartImage that reuses the same arena.
#[cfg(feature = "linux-boot")]
fn load_file2_state() -> (usize, usize, usize) {
    (
        LOAD_FILE2_SLOT.load(Ordering::Relaxed),
        LF2_IFACE.load(Ordering::Relaxed),
        LAST_LOADED_IFACE.load(Ordering::Relaxed),
    )
}

#[cfg(feature = "linux-boot")]
fn reset_load_file2_state() {
    LOAD_FILE2_SLOT.store(0, Ordering::Relaxed);
    LF2_IFACE.store(0, Ordering::Relaxed);
    LAST_LOADED_IFACE.store(0, Ordering::Relaxed);
}

#[cfg(feature = "linux-boot")]
pub fn reset_lf2_for_stub() { reset_load_file2_state(); }

#[cfg(feature = "linux-boot")]
fn restore_load_file2_state(state: (usize, usize, usize)) {
    LOAD_FILE2_SLOT.store(state.0, Ordering::Relaxed);
    LF2_IFACE.store(state.1, Ordering::Relaxed);
    LAST_LOADED_IFACE.store(state.2, Ordering::Relaxed);
}

fn log(msg: &[u8]) {
    #[cfg(target_os = "uefi")]
    if crate::host::linux_mmu_ready() {
        return;
    }
    let p = CON.load(Ordering::Relaxed);
    if p == 0 { return; }
    let t = p as *mut TextOut;
    let mut buf = [0u16; 96];
    let n = msg.len().min(buf.len() - 1);
    for (i, b) in msg[..n].iter().enumerate() { buf[i] = *b as u16; }
    buf[n] = 0;
    unsafe { ((*t).output_string)(t, buf.as_ptr()) };
}

pub unsafe fn register_initial(base: u64, size: usize, entry: u32) {
    let rec = Loaded { handle: 0, base, size, entry };
    unsafe {
        let arr = core::ptr::addr_of_mut!(LOADED);
        *(*arr).get_mut(0).unwrap() = rec;
    }
    LOADED_COUNT.store(1, Ordering::Relaxed);
}

pub fn loaded_by_handle(handle: u64) -> Option<Loaded> {
    unsafe {
        let arr = core::ptr::addr_of!(LOADED);
        for i in 0..LOADED_COUNT.load(Ordering::Relaxed) {
            if (*arr).get(i)?.handle == handle { return (*arr).get(i).copied(); }
        }
    }
    None
}

fn log_u64(mut v: u64) {
    let mut b = [0u8; 17];
    for i in 0..16 { let d = (v >> 60) as u8; b[i] = if d < 10 { b'0' + d } else { b'A' + d - 10 }; v <<= 4; }
    b[16] = 0;
    log(&b);
}

fn log_path(p: u64) {
    let mut h = [0u8; 10];
    let v = p;
    for i in 0..8 { let d = ((v >> ((7 - i) * 4)) & 0xf) as u8; h[i] = if d < 10 { b'0' + d } else { b'A' + d - 10 }; }
    h[8] = b' '; h[9] = b' ';
    log(&h);
    if p == 0 { return; }
    let w = p as *const u16;
    let mut out = [0u8; 64];
    for i in 0..out.len() {
        let c = unsafe { *w.add(i) };
        if c == 0 { break; }
        out[i] = if c < 128 { c as u8 } else { b'?' };
    }
    let n = out.iter().position(|&b| b == 0).unwrap_or(out.len());
    log(&out[..n]);
    log(b"\r\n");
}

fn guid_eq(a: &Guid, b: &Guid) -> bool {
    a.data1 == b.data1 && a.data2 == b.data2 && a.data3 == b.data3 && a.data4 == b.data4
}

/// True when a successful protocol lookup will be replaced by a guest-side
/// interface instead of leaking a raw host x86 pointer into rEFInd.
fn protocol_wrapped(g: &Guid) -> bool {
    guid_eq(g, &efi::SIMPLE_FILE_SYSTEM)
        || guid_eq(g, &efi::SIMPLE_TEXT_INPUT)
        || guid_eq(g, &efi::DISK_IO)
        || guid_eq(g, &efi::DEVICE_PATH_UTILITIES)
        || guid_eq(g, &efi::UNICODE_COLLATION2)
        || guid_eq(g, &efi::BLOCK_IO)
        || guid_eq(g, &efi::GRAPHICS_OUTPUT)
        || guid_eq(g, &efi::LOADED_IMAGE)
        || guid_eq(g, &efi::DEVICE_PATH)
        || cfg!(feature = "linux-boot") && guid_eq(g, &LOAD_FILE2_GUID)
}

/// Method count and optional (method index, child method count) for protocols
/// whose returned interface must be wrapped before the ARM64 guest sees it.
fn protocol_info(g: &Guid) -> Option<(usize, Option<(usize, usize)>, usize)> {
    if guid_eq(g, &efi::SIMPLE_FILE_SYSTEM) {
        Some((2, Some((1, 11)), 0))
    } else if guid_eq(g, &efi::SIMPLE_TEXT_INPUT) {
        Some((2, None, 0))
    } else if guid_eq(g, &efi::DISK_IO) {
        Some((3, None, 0))
    } else if guid_eq(g, &efi::DEVICE_PATH_UTILITIES) {
        Some((12, None, 0))
    } else if guid_eq(g, &efi::UNICODE_COLLATION2) {
        Some((7, None, 0))
    } else {
        None
    }
}


pub const fn svc_imm(slot: usize) -> u32 {
    0xD400_0001 | ((slot as u32 & 0xffff) << 5)
}

pub fn thunk_bytes(slot: usize) -> [u8; 8] {
    let mut out = [0u8; 8];
    out[..4].copy_from_slice(&svc_imm(slot).to_le_bytes());
    out[4..].copy_from_slice(&RET);
    out
}

pub fn slot_from_svc(imm: u16) -> Option<usize> {
    let slot = imm as usize;
    (slot > 0 && slot <= MAX_SLOTS).then_some(slot)
}

pub const SYSTEM_TABLE_SIGNATURE: u64 = 0x5453_5953_2049_4249;
pub const BOOT_SERVICES_SIGNATURE: u64 = 0x5652_4553_544f_4f42;
pub const RUNTIME_SERVICES_SIGNATURE: u64 = 0x5652_4553_544e_5552;

pub struct GuestTables {
    pub system: SystemTable,
    pub boot: BootServices,
    pub con_out: TextOut,
    pub runtime: RuntimeServices,
    /// Native function pointer per SVC slot.
    pub native: [usize; MAX_SLOTS],
    /// Real `This` for protocol slots; 0 for plain BootServices/RuntimeServices.
    pub native_this: [usize; MAX_SLOTS],
    /// Argument index holding `CHILD_PROTOCOL**` to re-wrap after the call.
    pub wrap_arg: [i8; MAX_SLOTS],
    /// Method count for that returned child protocol.
    pub wrap_count: [u16; MAX_SLOTS],
    /// Slots that are EFI_FILE_PROTOCOL.Open, for filename validation.
    pub open_slots: [bool; MAX_SLOTS],
    /// Slots that are EFI_FILE_PROTOCOL.Close; host files are shared by the
    /// spoofed root handle, so Close must be idempotent.
    pub close_slots: [bool; MAX_SLOTS],
    pub file_map: [FileMap; FILE_MAP_LEN],
    pub file_count: usize,
    arena: *mut u8,
    alloc_off: usize,
    next_slot: usize,
    pub code_base: usize,
    pub code_bytes: usize,
    pub tsc_hz: u64,
    pub sp: u64,
    pub fs_handle: usize,
    pub file_open_slot: usize,
    pub conin_event: usize,
    pub root_guest: u64,
    pub root_host: usize,
    pub image_dp: u64,
    pub native_dev: usize,
}

fn snap(n: u8) {
    let v = crate::uefi_alloc::ALLOC_FN.load(core::sync::atomic::Ordering::Relaxed);
    match n {
        0 => crate::uefi_alloc::SNAP0.store(v, core::sync::atomic::Ordering::Relaxed),
        1 => crate::uefi_alloc::SNAP1.store(v, core::sync::atomic::Ordering::Relaxed),
        2 => crate::uefi_alloc::SNAP2.store(v, core::sync::atomic::Ordering::Relaxed),
        3 => crate::uefi_alloc::SNAP3.store(v, core::sync::atomic::Ordering::Relaxed),
        _ => crate::uefi_alloc::SNAP4.store(v, core::sync::atomic::Ordering::Relaxed),
    }
}

/// Build guest-visible tables into `arena` (`ARENA_BYTES`, 8-byte aligned).
/// The arena must outlive every guest call.
pub unsafe fn build(native: &SystemTable, arena: *mut u8, conin_event: usize) -> GuestTables {
    snap(0);
    crate::uefi_alloc::BUILD_MARK.store(1, core::sync::atomic::Ordering::Relaxed);
    core::ptr::write_bytes(arena, 0, ARENA_BYTES);
    snap(1);
    #[cfg(feature = "linux-boot")]
    {
        reset_load_file2_state();
        AUTO_KEY_USED.store(0, Ordering::Relaxed);
    }

    for i in 0..MAX_SLOTS {
        core::ptr::copy_nonoverlapping(thunk_bytes(i + 1).as_ptr(), arena.add(i * 8), 8);
    }
    snap(2);
    let thunk = |slot: usize| arena as u64 + ((slot - 1) * 8) as u64;

    let mut native_fns = [0usize; MAX_SLOTS];
    let mut native_this = [0usize; MAX_SLOTS];
    let mut wrap_arg = [-1i8; MAX_SLOTS];
    let mut wrap_count = [0u16; MAX_SLOTS];

    for i in 0..DUMMY_FILE_METHODS {
        native_this[DUMMY_FILE_BASE + i - 1] = usize::MAX;
    }

    let native_bs = &*native.boot_services;
    for i in 0..BOOT_SLOTS {
        native_fns[i] = native_bs.slot(i + 1);
    }

    let native_rt = &*native.runtime_services;
    for i in 0..RUNTIME_METHODS {
        native_fns[RUNTIME_BASE + i - 1] = native_rt.slots[i];
    }

    if !native.con_in.is_null() {
        let ci = native.con_in.cast::<usize>();
        for i in 0..CON_IN_METHODS {
            let slot = CON_IN_BASE + i;
            native_fns[slot - 1] = *ci.add(i);
            native_this[slot - 1] = native.con_in as usize;
        }
    }

    let con_native = native.con_out.cast::<usize>();
    for i in 0..CON_OUT_METHODS {
        let slot = CON_OUT_BASE + i;
        native_fns[slot - 1] = *con_native.add(i);
        native_this[slot - 1] = native.con_out as usize;
    }

    let boot = BootServices {
        hdr: efi::TableHeader {
            signature: BOOT_SERVICES_SIGNATURE,
            revision: native.hdr.revision,
            header_size: core::mem::size_of::<BootServices>() as u32,
            crc32: 0,
            reserved: 0,
        },
        slots: core::array::from_fn(|i| thunk(i + 1) as usize),
    };

    let text = arena.add(MAX_SLOTS * 8) as *mut TextOut;
    core::ptr::write_bytes(text, 0, core::mem::size_of::<TextOut>());
    (*text).reset = thunk(CON_OUT_BASE) as usize;
    (*text).output_string = core::mem::transmute::<
        u64,
        extern "efiapi" fn(*mut TextOut, *const u16) -> Status,
    >(thunk(CON_OUT_BASE + 1));
    (*text).test_string = thunk(CON_OUT_BASE + 2) as usize;
    (*text).query_mode = thunk(CON_OUT_BASE + 3) as usize;
    (*text).set_mode = thunk(CON_OUT_BASE + 4) as usize;
    (*text).set_attribute = thunk(CON_OUT_BASE + 5) as usize;
    (*text).clear_screen = thunk(CON_OUT_BASE + 6) as usize;
    (*text).set_cursor_position = thunk(CON_OUT_BASE + 7) as usize;
    (*text).enable_cursor = thunk(CON_OUT_BASE + 8) as usize;

    snap(3);
    let rt_off = MAX_SLOTS * 8 + core::mem::size_of::<TextOut>();
    let runtime_ptr = arena.add(rt_off).cast::<RuntimeServices>();
    core::ptr::write_bytes(runtime_ptr, 0, core::mem::size_of::<RuntimeServices>());
    (*runtime_ptr).hdr = efi::TableHeader {
        signature: RUNTIME_SERVICES_SIGNATURE,
        revision: native.hdr.revision,
        header_size: core::mem::size_of::<RuntimeServices>() as u32,
        crc32: 0,
        reserved: 0,
    };
    for (i, slot) in (*runtime_ptr).slots.iter_mut().enumerate() {
        *slot = thunk(RUNTIME_BASE + i) as usize;
    }

    let ti_off = rt_off + core::mem::size_of::<RuntimeServices>();
    let ti_ptr = arena.add(ti_off).cast::<TextIn>();
    core::ptr::write_bytes(ti_ptr, 0, core::mem::size_of::<TextIn>());
    (*ti_ptr).reset = thunk(CON_IN_BASE) as usize;
    (*ti_ptr).read_key_stroke = thunk(CON_IN_BASE + 1) as usize;
    (*ti_ptr).wait_for_key = if native.con_in.is_null() {
        conin_event as *mut core::ffi::c_void
    } else {
        (*native.con_in).wait_for_key
    };

    let mut alloc_off = ti_off + core::mem::size_of::<TextIn>();
    let (config_table, config_entries) = acpi::install(arena, &mut alloc_off);

    let system = SystemTable {
        hdr: efi::TableHeader {
            signature: SYSTEM_TABLE_SIGNATURE,
            revision: native.hdr.revision,
            header_size: core::mem::size_of::<SystemTable>() as u32,
            crc32: 0,
            reserved: 0,
        },
        firmware_vendor: native.firmware_vendor,
        firmware_revision: native.firmware_revision,
        _pad0: 0,
        console_in_handle: native.console_in_handle,
        con_in: ti_ptr,
        console_out_handle: native.console_out_handle,
        con_out: text,
        standard_error_handle: native.standard_error_handle,
        std_err: text,
        runtime_services: runtime_ptr.cast(),
        boot_services: core::ptr::null_mut(), // caller patches this
        number_of_table_entries: config_entries,
        configuration_table: config_table as *mut core::ffi::c_void,
    };

    snap(4);
    crate::uefi_alloc::BUILD_MARK.store(2, core::sync::atomic::Ordering::Relaxed);
    GuestTables {
        system,
        boot,
        con_out: *text,
        runtime: *runtime_ptr,
        native: native_fns,
        native_this,
        wrap_arg,
        wrap_count,
        open_slots: [false; MAX_SLOTS],
        close_slots: [false; MAX_SLOTS],
        file_map: [FileMap { guest: 0, host: 0 }; FILE_MAP_LEN],
        file_count: 0,
        arena,
        alloc_off,
        next_slot: FILE_BASE + DUMMY_FILE_METHODS,
        code_base: 0,
        code_bytes: 0,
        tsc_hz: 0,
        sp: 0,
        fs_handle: 0,
        file_open_slot: 0,
        conin_event: 0,
        root_guest: 0,
        root_host: 0,
        image_dp: 0,
        native_dev: 0,
    }
}

impl GuestTables {
    /// Allocate a block of SVC slots for a host protocol interface and return
    /// a synthetic guest interface whose method pointers are ARM64 thunks.
    ///
    /// `wrap_on_method`: if protocol method `m` returns a child protocol in
    /// argument 1 (`CHILD**`), re-wrap that child with `count` methods.
    /// Reuse one fixed slot set for all File handles. Each guest interface is
    /// a small arena table pointing at the shared thunks; dispatch translates
    /// guest This -> host This through `file_map`.
    unsafe fn wrap_file(&mut self, host_iface: *mut core::ffi::c_void) -> Option<u64> {
        for e in self.file_map.iter() {
            if e.guest != 0 && e.host == host_iface as usize {
                return Some(e.guest);
            }
        }
        if self.alloc_off + DUMMY_FILE_METHODS * 8 > ARENA_BYTES {
            return None;
        }
        let guest_iface = self.arena.add(self.alloc_off).cast::<u64>();
        let host_methods = host_iface.cast::<usize>();
        *guest_iface = *host_methods as u64; // Revision is data
        for i in 1..DUMMY_FILE_METHODS {
            let slot = FILE_BASE + i;
            core::ptr::copy_nonoverlapping(
                thunk_bytes(slot).as_ptr(), self.arena.add((slot - 1) * 8), 8,
            );
            self.native[slot - 1] = *host_methods.add(i);
            self.native_this[slot - 1] = host_iface as usize;
            *guest_iface.add(i) = self.arena as u64 + ((slot - 1) * 8) as u64;
        }
        let open_slot = FILE_BASE + 1;
        self.wrap_arg[open_slot - 1] = 1;
        self.wrap_count[open_slot - 1] = DUMMY_FILE_METHODS as u16;
        self.open_slots[open_slot - 1] = true;
        self.close_slots[FILE_BASE + 2 - 1] = true;
        self.file_open_slot = open_slot;
        self.alloc_off += DUMMY_FILE_METHODS * 8;

        let idx = if self.file_count < FILE_MAP_LEN {
            let i = self.file_count;
            self.file_count += 1;
            i
        } else {
            let i = self.file_count % FILE_MAP_LEN;
            self.file_count += 1;
            i
        };
        self.file_map[idx] = FileMap { guest: guest_iface as u64, host: host_iface as usize };
        Some(guest_iface as u64)
    }

    pub unsafe fn wrap_protocol(
        &mut self,
        host_iface: *mut core::ffi::c_void,
        method_count: usize,
        wrap_on_method: Option<(usize, usize)>,
        data_words: usize,
    ) -> Option<u64> {
        if method_count == 0 || host_iface.is_null() {
            return None;
        }
        if method_count == DUMMY_FILE_METHODS
            && wrap_on_method == Some((1usize, DUMMY_FILE_METHODS))
        {
            return self.wrap_file(host_iface);
        }
        if self.next_slot + method_count > CON_IN_BASE {
            return None;
        }
        let bytes = method_count * 8;
        if self.alloc_off + bytes + data_words * 8 > ARENA_BYTES {
            return None;
        }

        let guest_iface = self.arena.add(self.alloc_off) as *mut u64;
        let host_methods = host_iface.cast::<usize>();
        for i in 0..data_words {
            *guest_iface.add(method_count + i) = *host_methods.add(method_count + i) as u64;
        }
        let base_slot = self.next_slot;
        for i in 0..method_count {
            let slot = base_slot + i;
            core::ptr::copy_nonoverlapping(
                thunk_bytes(slot).as_ptr(),
                self.arena.add((slot - 1) * 8),
                8,
            );
            self.native[slot - 1] = *host_methods.add(i);
            self.native_this[slot - 1] = host_iface as usize;
            if method_count == DUMMY_FILE_METHODS && i == 1 {
                self.open_slots[slot - 1] = true;
            }
            if method_count == DUMMY_FILE_METHODS && i == 4 {
            }
            if method_count == DUMMY_FILE_METHODS && i == 8 {
            }
            if method_count == DUMMY_FILE_METHODS && i == 2 {
                self.close_slots[slot - 1] = true;
            }
            if i == 0 {
                *guest_iface = *host_methods as u64; // Revision is data, not a method
                self.native_this[slot - 1] = usize::MAX;
            } else {
                *guest_iface.add(i) = self.arena as u64 + ((slot - 1) * 8) as u64;
            }
        }
        if let Some((method, child_count)) = wrap_on_method {
            if method < method_count {
                let slot = base_slot + method;
                self.wrap_arg[slot - 1] = 1;
                self.wrap_count[slot - 1] = child_count as u16;
            }
        }
        self.next_slot = base_slot + method_count;
        self.alloc_off += bytes + data_words * 8;
        Some(guest_iface as u64)
    }

    /// EFI_BLOCK_IO_PROTOCOL has no Revision field: +0 Reset, +8 Media (data),
    /// +0x10 ReadBlocks, +0x18 WriteBlocks, +0x20 FlushBlocks. The native Media
    /// pointer must be copied into guest memory: rEFInd dereferences it.
    unsafe fn wrap_block_io(&mut self, host_iface: *mut core::ffi::c_void) -> Option<u64> {
        const SLOTS: usize = 4;
        const IFACE_BYTES: usize = 5 * 8;   // four methods plus Media pointer
        const MEDIA_BYTES: usize = 64;      // superset of EFI_BLOCK_IO_MEDIA
        if host_iface.is_null() || self.next_slot + SLOTS > CON_IN_BASE { return None; }
        if self.alloc_off + IFACE_BYTES + MEDIA_BYTES > ARENA_BYTES { return None; }
        let host = host_iface.cast::<usize>();
        let host_media = *host.add(1) as *const u8;
        if host_media.is_null() { return None; }
        let guest_iface = self.arena.add(self.alloc_off).cast::<u64>();
        let media = self.arena.add(self.alloc_off + IFACE_BYTES);
        core::ptr::write_bytes(media, 0, MEDIA_BYTES);
        core::ptr::copy_nonoverlapping(host_media, media, MEDIA_BYTES);

        let base = self.next_slot;
        // (SVC slot offset, guest interface index, host interface index)
        // Slot offset, guest interface word, host method index. Word +1 is
        // the Media data pointer, so the methods start at host index 2.
        let mapping: [(usize, usize, usize); SLOTS] = [(0, 0, 0), (1, 2, 2), (2, 3, 3), (3, 4, 4)];
        for &(so, gi, hi) in mapping.iter() {
            let slot = base + so;
            core::ptr::copy_nonoverlapping(
                thunk_bytes(slot).as_ptr(), self.arena.add((slot - 1) * 8), 8,
            );
            self.native[slot - 1] = *host.add(hi);
            self.native_this[slot - 1] = host_iface as usize;
            *guest_iface.add(gi) = self.arena as u64 + ((slot - 1) * 8) as u64;
        }
        *guest_iface.add(1) = media as u64;
        self.next_slot = base + SLOTS;
        self.alloc_off += IFACE_BYTES + MEDIA_BYTES;
        Some(guest_iface as u64)
    }

    /// EFI_GRAPHICS_OUTPUT_PROTOCOL has no Revision field: +0 QueryMode,
    /// +8 SetMode, +0x10 Blt, +0x18 Mode (data pointer). Mode and Mode->Info
    /// are copied into the arena with nested guest pointers.
    unsafe fn wrap_gop(&mut self, host_iface: *mut core::ffi::c_void) -> Option<u64> {
        const SLOTS: usize = 3;
        const IFACE_BYTES: usize = 4 * 8;
        const MODE_BYTES: usize = 0x28;
        const INFO_BYTES: usize = 0x30;
        if host_iface.is_null() || self.next_slot + SLOTS > CON_IN_BASE { return None; }
        if self.alloc_off + IFACE_BYTES + MODE_BYTES + INFO_BYTES > ARENA_BYTES { return None; }
        let host = host_iface.cast::<usize>();
        let native_mode = *host.add(3) as *const u8;
        if native_mode.is_null() { return None; }
        let guest_iface = self.arena.add(self.alloc_off).cast::<u64>();
        let guest_mode = self.arena.add(self.alloc_off + IFACE_BYTES);
        let guest_info = self.arena.add(self.alloc_off + IFACE_BYTES + MODE_BYTES);
        core::ptr::write_bytes(guest_mode, 0, MODE_BYTES);
        core::ptr::write_bytes(guest_info, 0, INFO_BYTES);
        core::ptr::copy_nonoverlapping(native_mode, guest_mode, MODE_BYTES);
        let native_info = *(native_mode as *const usize).add(1) as *const u8;
        if !native_info.is_null() {
            core::ptr::copy_nonoverlapping(native_info, guest_info, INFO_BYTES);
        }
        *(guest_mode.cast::<usize>().add(1)) = guest_info as usize; // Mode->Info

        let base = self.next_slot;
        for i in 0..SLOTS {
            let slot = base + i;
            core::ptr::copy_nonoverlapping(
                thunk_bytes(slot).as_ptr(), self.arena.add((slot - 1) * 8), 8,
            );
            self.native[slot - 1] = *host.add(i);
            self.native_this[slot - 1] = host_iface as usize;
            *guest_iface.add(i) = self.arena as u64 + ((slot - 1) * 8) as u64;
        }
        *guest_iface.add(3) = guest_mode as u64;
        self.next_slot = base + SLOTS;
        self.alloc_off += IFACE_BYTES + MODE_BYTES + INFO_BYTES;
        Some(guest_iface as u64)
    }

    #[cfg(feature = "linux-boot")]
    /// Create a guest-visible LoadFile2 interface with no host backing. The
    /// SVC slot is intercepted by `load_file2` and served from staged files.
    unsafe fn install_synthetic_load_file2(&mut self) -> Option<u64> {
        let existing = LF2_IFACE.load(Ordering::Relaxed);
        if existing != 0 && LOAD_FILE2_SLOT.load(Ordering::Relaxed) != 0 {
            return Some(existing as u64);
        }
        if self.next_slot >= CON_IN_BASE || self.alloc_off + 8 > ARENA_BYTES {
            return None;
        }
        let slot = self.next_slot;
        let iface = self.arena.add(self.alloc_off) as *mut u64;
        core::ptr::copy_nonoverlapping(
            thunk_bytes(slot).as_ptr(),
            self.arena.add((slot - 1) * 8),
            8,
        );
        self.native[slot - 1] = 0;
        self.native_this[slot - 1] = 0;
        *iface = self.arena as u64 + ((slot - 1) * 8) as u64;
        self.next_slot = slot + 1;
        self.alloc_off += 8;
        LOAD_FILE2_SLOT.store(slot, Ordering::Relaxed);
        LF2_IFACE.store(iface as usize, Ordering::Relaxed);
        Some(iface as u64)
    }

    #[cfg(not(feature = "linux-boot"))]
    unsafe fn wrap_load_file2(&mut self, _host: *mut core::ffi::c_void) -> Option<u64> { None }

    #[cfg(feature = "linux-boot")]
    /// EFI_LOAD_FILE2_PROTOCOL has one method at +0 and no Revision field.
    /// Its LoadFile call is answered from the staged initrd/dtb buffers.
    unsafe fn wrap_load_file2(&mut self, host_iface: *mut core::ffi::c_void) -> Option<u64> {
        if host_iface.is_null() || self.next_slot >= CON_IN_BASE {
            return None;
        }
        if self.alloc_off + 8 > ARENA_BYTES {
            return None;
        }
        let slot = self.next_slot;
        let guest_iface = self.arena.add(self.alloc_off) as *mut u64;
        core::ptr::copy_nonoverlapping(
            thunk_bytes(slot).as_ptr(),
            self.arena.add((slot - 1) * 8),
            8,
        );
        self.native[slot - 1] = *host_iface.cast::<usize>();
        self.native_this[slot - 1] = host_iface as usize;
        *guest_iface = self.arena as u64 + ((slot - 1) * 8) as u64;
        self.next_slot = slot + 1;
        self.alloc_off += 8;
        LOAD_FILE2_SLOT.store(slot, Ordering::Relaxed);
        Some(guest_iface as u64)
    }

    /// LocateProtocol/HandleProtocol/OpenProtocol return a host interface.
    /// Replace it with a synthetic ARM64-visible one when we know the GUID.
    /// `None` means no wrap was attempted; `Some(0)` means the output now holds
    /// a guest wrapper; `Some(err)` means the output was cleared on failure.
    unsafe fn wrap_protocol_result(
        &mut self,
        slot: usize,
        args: &[u64; 8],
        status: u64,
    ) -> Option<u64> {
        let (guid_idx, out_idx) = match slot {
            17 | 33 => (1usize, 2usize), // HandleProtocol / OpenProtocol
            38 => (0usize, 2usize),      // LocateProtocol
            _ => return None,
        };
        if status != 0 {
            // Failed call: never re-wrap a stale guest output buffer.
            return None;
        }
        let gp = args[guid_idx] as *const Guid;
        if gp.is_null() { return None; }
        let g = &*gp;
        let out = args[out_idx] as *mut u64;
        if out.is_null() { return None; }
        let host = *out as *mut core::ffi::c_void;
        if host.is_null() { return None; }
        let wrapped = if cfg!(feature = "linux-boot") && guid_eq(g, &LOAD_FILE2_GUID) {
            self.wrap_load_file2(host)
        } else if guid_eq(g, &efi::BLOCK_IO) {
            self.wrap_block_io(host)
        } else if guid_eq(g, &efi::GRAPHICS_OUTPUT) {
            self.wrap_gop(host)
        } else if let Some((count, child, data_words)) = protocol_info(g) {
            self.wrap_protocol(host, count, child, data_words)
        } else {
            return None;
        };
        match wrapped {
            Some(guest) => { *out = guest; Some(0) }
            None => { *out = 0; Some(EFI_UNSUPPORTED) }
        }
    }

    /// Minimal EDK2-format device path in guest memory:
    /// HD(Media 0x01/0x01) + FilePath(Media 0x04/0x04) + End(0x7F/0xFF).
    /// The path text is the actual ARM64 image location on the ESP so rEFInd
    /// resolves its own directory (icons, refind.conf) instead of the volume root.
    unsafe fn build_image_device_path(&mut self) -> Option<u64> {
        const NAME: &[u8] = b"\\EFI\\arm64\\refind_aa64.efi";
        let fp_len = 4 + (NAME.len() + 1) * 2;

        // Reuse the firmware's own prefix nodes (Pci/Sata/HD with the real
        // partition signature) so rEFInd can reopen the installation volume.
        type HandleProtocolFn =
            extern "efiapi" fn(usize, *const Guid, *mut *mut core::ffi::c_void) -> usize;
        let f: HandleProtocolFn =
            core::mem::transmute::<usize, HandleProtocolFn>(self.native[16]);
        let mut native_dp: *mut core::ffi::c_void = core::ptr::null_mut();
        let mut dev_handle = 0usize;
        let mut li: *mut core::ffi::c_void = core::ptr::null_mut();
        let image = NATIVE_IMAGE.load(Ordering::Relaxed);
        let st = f(image, &efi::LOADED_IMAGE, &mut li);
        if st == efi::SUCCESS && !li.is_null() {
            let words = li.cast::<usize>();
            dev_handle = *words.add(3);   // +0x18 DeviceHandle
            self.native_dev = dev_handle;
            native_dp = *words.add(4) as *mut core::ffi::c_void; // +0x20 FilePath
        }
        if native_dp.is_null() && dev_handle != 0 {
            let _ = f(dev_handle, &efi::DEVICE_PATH, &mut native_dp);
        }
        if native_dp.is_null() {
            let _ = f(self.fs_handle, &efi::DEVICE_PATH, &mut native_dp);
        }
        let mut prefix = 0usize;
        if st == efi::SUCCESS
            && !native_dp.is_null()
        {
            let p = native_dp.cast::<u8>();
            loop {
                let node = p.add(prefix);
                if *node == 0x7f && *node.add(1) == 0xff { break; }
                if *node == 0x04 && *node.add(1) == 0x04 { break; }
                let l = u16::from_le_bytes([*node.add(2), *node.add(3)]) as usize;
                if l < 4 || prefix + l > 4096 { prefix = 0; break; }
                prefix += l;
            }
        }

        // Probe: copy the firmware path verbatim (including End node).
        let total = if !native_dp.is_null() {
            let p = native_dp.cast::<u8>();
            let mut t = 0usize;
            loop {
                let l = u16::from_le_bytes([*p.add(t + 2), *p.add(t + 3)]) as usize;
                if l < 4 || t + l > 4096 { t = 0; break; }
                t += l;
                if *p.add(t - l) == 0x7f && *p.add(t - l + 1) == 0xff { break; }
            }
            t
        } else { prefix + fp_len + 4 };
        if !native_dp.is_null() {
            let p = native_dp.cast::<u8>();
        }
        if prefix >= 4 {
            let p = native_dp.cast::<u8>();
        }
        if self.alloc_off + total > ARENA_BYTES { return None; }
        let dp = self.arena.add(self.alloc_off);
        core::ptr::write_bytes(dp, 0, total);
        let verbatim = !native_dp.is_null() && total != prefix + fp_len + 4;
        if verbatim {
            core::ptr::copy_nonoverlapping(native_dp.cast::<u8>(), dp, total);
            self.alloc_off += total;
            self.image_dp = dp as u64;
            return Some(dp as u64);
        }
        if prefix != 0 {
            core::ptr::copy_nonoverlapping(native_dp.cast::<u8>(), dp, prefix);
        }

        let fp = dp.add(prefix);
        fp.write(0x04); fp.add(1).write(0x04);
        let b = (fp_len as u16).to_le_bytes();
        fp.add(2).write(b[0]); fp.add(3).write(b[1]);
        for (i, c) in NAME.iter().enumerate() {
            fp.add(4 + i * 2).write(*c);
            fp.add(5 + i * 2).write(0);
        }
        let end = dp.add(prefix + fp_len);
        end.write(0x7f); end.add(1).write(0xff);
        end.add(2).write(4); end.add(3).write(0);

        self.alloc_off += total;
        self.image_dp = dp as u64;
        Some(dp as u64)
    }

    /// Fake LoadedImage interface for images installed by our LoadImage hook.
    unsafe fn loaded_image_iface(&mut self, rec: Loaded, spec_layout: bool) -> Option<u64> {
        if self.alloc_off + 96 > ARENA_BYTES { return None; }
        let p = self.arena.add(self.alloc_off) as *mut u64;
        core::ptr::write_bytes(p, 0, 96);
        *p = 0x1000;                                  // Revision
        *p.add(2) = &self.system as *const _ as u64;   // SystemTable
        // Non-NULL FilePath is not survivable here: verbatim firmware path gives
        // #PF at 0x7FB88944 (CR2=FFFFFFFFFFFFFFF0), synthetic path gives
        // "Load Error while (re)opening our installation volume". Keep NULL.
        if spec_layout {
            // EFI_LOADED_IMAGE_PROTOCOL: DeviceHandle(+8), SystemTable(+16),
            // FilePath(+24), Reserved(+32), LoadOptionsSize(+40),
            // LoadOptions(+48), ImageBase(+56), ImageSize(+64), CodeType(+72).
            *p.add(1) = self.fs_handle as u64;
            *p.add(5) = (STUB_OPTIONS.len() * 2) as u64;
            *p.add(6) = STUB_OPTIONS.as_ptr() as u64;
            *p.add(7) = rec.base.wrapping_sub(rec.entry as u64);
            *p.add(8) = rec.size as u64;
            *p.add(9) = 1 | (2u64 << 32);
        } else {
            // Preserve the legacy layout rEFInd has already booted with.
            *p.add(3) = self.fs_handle as u64;
            *p.add(8) = rec.base.wrapping_sub(rec.entry as u64);
            *p.add(9) = rec.size as u64;
            *p.add(10) = 1 | (2u64 << 32);
        }
        #[cfg(feature = "linux-boot")]
        {
            // rEFInd writes LoadOptions into one HandleProtocol result; a later
            // HandleProtocol by the kernel stub gets a fresh interface. Copy
            // them using the spec offsets rEFInd writes to.
            let previous = LAST_LOADED_IFACE.load(Ordering::Relaxed);
            if previous != 0 {
                let q = previous as *const u64;
                let size = *q.add(5);
                let options = *q.add(6);
                if size != 0 && options != 0 {
                    *p.add(5) = size;
                    *p.add(6) = options;
                }
            }
            LAST_LOADED_IFACE.store(p as usize, Ordering::Relaxed);
        }
        self.alloc_off += 96;
        Some(p as u64)
    }

    pub unsafe fn wrap_returned_child(&mut self, slot: usize, args: &[u64; 8], status: u64) -> u64 {
        let arg = self.wrap_arg[slot - 1];
        let count = self.wrap_count[slot - 1] as usize;
        if arg < 0 || count == 0 { return 0; }
        let out = args[arg as usize] as *mut u64;
        if out.is_null() { return 0; }
        if status != 0 || *out == 0 {
            // Failed Open must still give the guest a callable object.
            if self.alloc_off + DUMMY_FILE_METHODS * 8 > ARENA_BYTES {
                *out = 0;
                return EFI_UNSUPPORTED;
            }
            let p = self.arena.add(self.alloc_off) as *mut u64;
            *p = 0x0002_0000; // EFI_FILE_PROTOCOL_REVISION2
            for i in 1..DUMMY_FILE_METHODS {
                *p.add(i) = self.arena as u64 + ((DUMMY_FILE_BASE + i - 1) * 8) as u64;
            }
            self.alloc_off += DUMMY_FILE_METHODS * 8;
            *out = p as u64;
            return 0;
        }
        let host = *out as *mut core::ffi::c_void;
        if host.is_null() { return 0; }
        let child = if count == 11 { Some((1usize, 11usize)) } else { None };
        match self.wrap_protocol(host, count, child, 0) {
            Some(guest) => {
                if self.root_host == 0 {
                    // First wrapped File is the volume root returned by
                    // SimpleFileSystem->OpenVolume (slot moved with next_slot).
                    self.root_guest = guest;
                    self.root_host = host as usize;
                }
                *out = guest;
                0
            }
            None => { *out = 0; EFI_UNSUPPORTED }
        }
    }
}

#[cfg(feature = "linux-boot")]
/// Walk every node of an EFI device path and concatenate the FILE_PATH nodes.
/// Firmware splits long names across several nodes, so inspecting only the
/// first node loses filenames such as `\EFI\arm64\vmlinuz-virt`.
unsafe fn device_path_filename(dp: *const u8, out: &mut [u8]) -> usize {
    if dp.is_null() {
        return 0;
    }
    let mut p = dp;
    let mut budget = 4096usize;
    let mut count = 0usize;
    loop {
        if budget < 4 {
            break;
        }
        let ty = *p;
        let sub = *p.add(1);
        let len = u16::from_le_bytes([*p.add(2), *p.add(3)]) as usize;
        if len < 4 || len > budget {
            break;
        }
        if ty == 0x04 && sub == 0x04 {
            for i in 0..(len - 4) / 2 {
                if count >= out.len() {
                    return count;
                }
                let c = u16::from_le_bytes([*p.add(4 + i * 2), *p.add(5 + i * 2)]);
                if c == 0 {
                    break;
                }
                out[count] = match c {
                    0x5c | 0x2f => b'\\',
                    0x20..=0x7e => c as u8,
                    _ => b'?',
                };
                count += 1;
            }
        }
        if ty == 0x7f && sub == 0xff {
            break;
        }
        p = p.add(len);
        budget -= len;
    }
    count
}

#[cfg(feature = "linux-boot")]
unsafe fn utf16_text(src: *const u16, out: &mut [u8]) -> usize {
    if src.is_null() {
        return 0;
    }
    let mut n = 0usize;
    while n < out.len() {
        let c = *src.add(n);
        if c == 0 {
            break;
        }
        out[n] = if c < 128 { c as u8 } else { b'?' };
        n += 1;
    }
    n
}

#[cfg(feature = "linux-boot")]
/// True for the raw ARM64 Linux Image, whatever directory it was loaded from.
fn is_raw_image_path(name: &[u8]) -> bool {
    let component = name.rsplit(|&b| b == b'\\').next().unwrap_or(name);
    component.eq_ignore_ascii_case(b"image")
}

/// BootServices.LoadImage hook. The native x86 firmware refuses ARM64 PE
/// images, so install our own handle and keep the relocated image in memory.
unsafe fn load_image(args: &[u64; 8]) -> u64 {
    #[cfg(feature = "linux-boot")]
    {
        log(b"LoadImage args:");
        for i in 0..8 {
            log_u64(args[i]);
            log(b" ");
        }
        log(b"\r\n");
        for index in 2usize..8 {
            let probe = args[index] as *const u8;
            if !probe.is_null() && args[index] < 0x0000_8000_0000_0000 {
                let tag = unsafe { core::slice::from_raw_parts(probe, 2) };
                log(b"LI TAG ");
                log_u64(index as u64);
                log(b" = ");
                log_u64(u16::from_le_bytes([tag[0], tag[1]]) as u64);
                log(b"\r\n");
            }
        }
    }
    #[cfg(not(feature = "linux-boot"))]
    let (src, len, out) = (
        args[3] as *const u8,
        args[4] as usize,
        args[5] as *mut u64,
    );
    #[cfg(feature = "linux-boot")]
    let (src, len, out) = {
        let mut name = [0u8; 128];
        let name_len = unsafe { device_path_filename(args[2] as *const u8, &mut name) };
        log(b"LI name len=");
        log_u64(name_len as u64);
        log(b" [");
        log(&name[..name_len]);
        log(b"]\r\n");
        let staged_kernel = if name[..name_len].ends_with(b"vmlinuz-virt") {
            staged_linux_kernel()
        } else {
            None
        };
        let staged_refind = if name[..name_len].ends_with(b"refind_aa64.efi") {
            staged_refind_image()
        } else {
            None
        };
        if is_raw_image_path(&name[..name_len]) {
            log(b"LoadImage: skip raw Image\r\n");
            return EFI_NOT_FOUND;
        }
        let staged = staged_kernel.or(staged_refind);
        if let Some(bytes) = staged {
            log(b"LoadImage: using staged image\r\n");
            if staged_kernel.is_some() {
                CHAIN_ACTIVE.store(1, Ordering::Relaxed);
                SVC_LOG_COUNT.store(0, Ordering::Relaxed);
                mark_staged_kernel_handle(0x1000 + LOADED_COUNT.load(Ordering::Relaxed) as u64);
            }
            (bytes.as_ptr(), bytes.len(), args[5] as *mut u64)
        } else {
            // Fall back to the legacy layouts for other ARM64 images.
            let mut src = args[2] as *const u8;
            let mut len = args[3] as usize;
            let mut out = args[4] as *mut u64;
            let pe = |p: *const u8, n: usize| {
                !p.is_null() && n >= 0x40 && unsafe { *p == b'M' && *p.add(1) == b'Z' }
            };
            if !pe(src, len) {
                src = args[3] as *const u8;
                len = args[4] as usize;
                out = args[5] as *mut u64;
            }
            (src, len, out)
        }
    };
    #[cfg(feature = "linux-boot")]
    if src.is_null() || len < 0x40 {
        log(b"LoadImage: no ARM64 PE in source buffer\r\n");
        return EFI_UNSUPPORTED;
    }
    let bytes = core::slice::from_raw_parts(src, len);
    #[cfg(feature = "linux-boot")]
    slog(b"CHAIN LoadImage bytes=");
    #[cfg(feature = "linux-boot")]
    slog_u64(len as u64);
    #[cfg(feature = "linux-boot")]
    slog(b"\n");
    let Some(info) = crate::pe::parse(bytes) else {
        #[cfg(feature = "linux-boot")]
        log(b"LoadImage FAIL: not PE\r\n");
        return EFI_UNSUPPORTED;
    };
    if info.machine != 0xaa64 {
        #[cfg(feature = "linux-boot")]
        log(b"LoadImage FAIL: not ARM64\r\n");
        return EFI_UNSUPPORTED;
    }
    // ADRP/ADR in ARM64 PE code resolve relative to the image base rounded
    // down to 4 KiB; an 8-byte-aligned load shifts every such address.
    let layout = match Layout::from_size_align(info.size_of_image as usize, 4096) {
        Ok(l) => l,
        Err(_) => return EFI_UNSUPPORTED,
    };
    let base = alloc(layout);
    if base.is_null() { return EFI_UNSUPPORTED; }
    core::ptr::write_bytes(base, 0, info.size_of_image as usize);
    let dest = core::slice::from_raw_parts_mut(base, info.size_of_image as usize);
    let Some(entry) = crate::pe::load(bytes, dest, info.image_base, base as u64) else {
        return EFI_UNSUPPORTED;
    };
    let idx = LOADED_COUNT.fetch_add(1, Ordering::Relaxed);
    if idx >= 16 { return EFI_UNSUPPORTED; }
    let handle = 0x1000 + idx as u64;
    let rec = Loaded { handle, base: base as u64 + entry as u64, size: info.size_of_image as usize, entry };
    unsafe {
        let arr = core::ptr::addr_of_mut!(LOADED);
        *(*arr).get_mut(idx).unwrap() = rec;
    }
    if !out.is_null() { *out = handle; }
    0
}

/// BootServices.StartImage hook. The real menu works now; booting the chosen
/// ARM64 kernel recursively is the next layer.
unsafe fn start_image(tables: &mut GuestTables, args: &[u64; 8]) -> u64 {
    let handle = args[0];
    #[cfg(feature = "linux-boot")]
    {
        slog(b"CHAIN StartImage handle=");
        slog_u64(handle);
        slog(b"\n");
    }
    let Some(rec) = loaded_by_handle(handle) else { return EFI_UNSUPPORTED };
    #[cfg(feature = "linux-boot")]
    if is_staged_kernel_handle(handle) {
        // Do not enter Linux from inside rEFInd's Machine/SVC. Ask the outer
        // loop to unwind first, then boot at top level in efi_main.
        slog(b"CHAIN deferred Linux handoff\n");
        DEFERRED_LINUX_BOOT.store(1, Ordering::Relaxed);
        return 0;
    }
    let cb = START_CB.load(Ordering::Relaxed);
    if cb == 0 { return EFI_UNSUPPORTED; }
    if START_DEPTH.fetch_add(1, Ordering::Relaxed) >= 3 {
        START_DEPTH.fetch_sub(1, Ordering::Relaxed);
        return EFI_UNSUPPORTED;
    }
    let f: StartImageFn = core::mem::transmute::<usize, StartImageFn>(cb);
    #[cfg(feature = "linux-boot")]
    let lf2_state = load_file2_state();

    // A child image re-enters run_image with the same GuestTables and arena.
    // Snapshot both so the parent resumes with its own thunk slots intact.
    let gt_bytes = core::mem::size_of::<GuestTables>();
    let total = gt_bytes + ARENA_BYTES + core::mem::size_of::<[Loaded; 16]>() + 8;
    let layout = match Layout::from_size_align(total, 8) {
        Ok(l) => l,
        Err(_) => { START_DEPTH.fetch_sub(1, Ordering::Relaxed); return EFI_UNSUPPORTED; }
    };
    let buf = alloc(layout);
    if buf.is_null() { START_DEPTH.fetch_sub(1, Ordering::Relaxed); return EFI_UNSUPPORTED; }
    unsafe {
        let saved_tables = core::ptr::read(tables as *const GuestTables);
        core::ptr::copy_nonoverlapping(
            tables as *const GuestTables as *const u8, buf, gt_bytes,
        );
        core::ptr::copy_nonoverlapping(tables.arena, buf.add(gt_bytes), ARENA_BYTES);
        let loaded_off = gt_bytes + ARENA_BYTES;
        core::ptr::copy_nonoverlapping(
            core::ptr::addr_of!(LOADED) as *const u8,
            buf.add(loaded_off),
            core::mem::size_of::<[Loaded; 16]>(),
        );
        *(buf.add(loaded_off + core::mem::size_of::<[Loaded; 16]>()) as *mut usize) =
            LOADED_COUNT.load(Ordering::Relaxed);

        // Child must not reuse the parent's stack or translated-code window.
        // Both allocations are intentionally leaked; saved_tables restores the
        // parent fields on return.
        let alloc_pages: AllocatePagesFn =
            core::mem::transmute::<usize, AllocatePagesFn>(tables.native[2]);
        let mut child_stack = 0u64;
        if alloc_pages(efi::ALLOCATE_ANY_PAGES, efi::EFI_LOADER_DATA, 64, &mut child_stack)
            == efi::SUCCESS && child_stack != 0
        {
            tables.sp = child_stack.wrapping_add(64 * 4096).wrapping_sub(16);
        }
        let mut child_code = 0u64;
        if alloc_pages(efi::ALLOCATE_ANY_PAGES, 1, 256, &mut child_code)
            == efi::SUCCESS && child_code != 0
        {
            tables.code_base = child_code as usize;
            tables.code_bytes = 256 * 4096;
        }

        #[cfg(feature = "linux-boot")]
        reset_load_file2_state();
        let ret = f(tables, rec);

        core::ptr::copy_nonoverlapping(buf.add(gt_bytes), tables.arena, ARENA_BYTES);
        core::ptr::copy_nonoverlapping(
            buf.add(loaded_off),
            core::ptr::addr_of_mut!(LOADED) as *mut u8,
            core::mem::size_of::<[Loaded; 16]>(),
        );
        LOADED_COUNT.store(
            *(buf.add(loaded_off + core::mem::size_of::<[Loaded; 16]>()) as *const usize),
            Ordering::Relaxed,
        );
        core::ptr::write(tables as *mut GuestTables, saved_tables);
        #[cfg(feature = "linux-boot")]
        restore_load_file2_state(lf2_state);
        dealloc(buf, layout);
        START_DEPTH.fetch_sub(1, Ordering::Relaxed);
        ret
    }
}

unsafe fn fake_handle_protocol(tables: &mut GuestTables, slot: usize, args: &[u64; 8]) -> Option<u64> {
    let guid_idx = match slot { 17 | 33 => 1, 38 => 0, _ => return None };
    let g = &*(args[guid_idx] as *const Guid);
    let handle = match slot { 17 | 33 => args[0], _ => return None };
    // The stub opens SimpleFileSystem with a null handle on its second lookup.
    // Resolve it to the real handle before forwarding so the DTB path can be
    // reached; wrap the returned protocol before the guest sees a host pointer.
    if (slot == 17 || slot == 33) && handle == 0 && guid_eq(g, &efi::SIMPLE_FILE_SYSTEM) {
        let real = tables.fs_handle as u64;
        if real != 0 {
            let mut a = *args;
            a[0] = real;
            let status = call_native_uefi(tables.native[slot - 1], &a);
            return tables.wrap_protocol_result(slot, &a, status);
        }
    }
    #[cfg(feature = "linux-boot")]
    if handle == LF2_HANDLE && guid_eq(g, &LOAD_FILE2_GUID) {
        let iface = tables.install_synthetic_load_file2()?;
        let out = args[2] as *mut u64;
        if out.is_null() { return None; }
        *out = iface;
        return Some(0);
    }
    if guid_eq(g, &efi::DEVICE_PATH) {
        if handle != tables.fs_handle as u64 && handle != tables.native_dev as u64 { return None; }
        if tables.image_dp == 0 { tables.build_image_device_path()?; }
        let out = args[2] as *mut u64;
        if out.is_null() { return None; }
        *out = tables.image_dp;
        return Some(0);
    }
    if !guid_eq(g, &efi::LOADED_IMAGE) { return None; }
    let rec = loaded_by_handle(handle)?;
    let spec_layout = is_staged_kernel_handle(handle);
    let iface = tables.loaded_image_iface(rec, spec_layout)?;
    let out = args[2] as *mut u64;
    if out.is_null() { return None; }
    *out = iface;
    Some(0)
}

#[cfg(feature = "linux-boot")]
unsafe fn utf16_contains(path: *const u16, needle: &[u8]) -> bool {
    if path.is_null() {
        return false;
    }
    let mut start = 0usize;
    loop {
        let mut matched = true;
        for i in 0..needle.len() {
            if *path.add(start + i) != needle[i] as u16 {
                matched = false;
                break;
            }
        }
        if matched {
            return true;
        }
        if *path.add(start) == 0 {
            return false;
        }
        start += 1;
    }
}

#[cfg(feature = "linux-boot")]
unsafe fn utf16_eq(path: *const u16, needle: &[u8]) -> bool {
    if path.is_null() {
        return false;
    }
    let mut i = 0usize;
    loop {
        let c = *path.add(i);
        if i == needle.len() {
            return c == 0;
        }
        if c != needle[i] as u16 {
            return false;
        }
        i += 1;
    }
}

/// Open a known ESP path on the host root, wrapping the result for the guest.
/// rEFInd looks for `refind.conf` in its own directory; our synthetic volume
/// handle is the outer loader's root, so translate that one name explicitly.
#[cfg(feature = "linux-boot")]
unsafe fn spoof_esp_open(tables: &mut GuestTables, args: &[u64; 8]) -> Option<u64> {
    let fname = args[2] as *const u16;
    let host_root = tables.root_host as *mut crate::efi::File;
    if host_root.is_null() {
        return None;
    }
    const PATHS: &[&[u8]] = &[
        b"\\EFI\\arm64\\refind.conf",
        b"\\EFI\\arm64\\vmlinuz-virt",
        b"\\EFI\\arm64\\initramfs.cpio.gz",
        b"\\EFI\\arm64\\phoenix.dtb",
    ];
    let mut matched = None;
    for path in PATHS {
        let tail = path.rsplit(|&b| b == b'\\').next().unwrap_or(path);
        if utf16_eq(fname, tail) {
            matched = Some(*path);
            break;
        }
    }
    let path = matched?;
    let p = crate::efi::path16(path);
    let mut host_file: *mut crate::efi::File = core::ptr::null_mut();
    let status = ((*host_root).open)(
        host_root,
        &mut host_file,
        p.as_ptr(),
        crate::efi::FILE_MODE_READ,
        0,
    );
    if status != efi::SUCCESS || host_file.is_null() {
        return None;
    }
    tables.wrap_file(host_file.cast())
}

#[cfg(feature = "linux-boot")]
/// Minimal EFI_LOAD_FILE2_PROTOCOL.LoadFile. The media-device-path form has
/// no parseable filename and is answered with the staged initrd; a FILE path
/// naming a .dtb gets the staged DTB.
unsafe fn load_file2(args: &[u64; 8]) -> u64 {
    let path = args[1] as *const u8;
    let size_ptr = args[3] as *mut usize;
    let buffer = args[4] as *mut u8;
    if size_ptr.is_null() {
        return EFI_UNSUPPORTED;
    }
    let (dtb, initrd) = match staged_linux_files() {
        Some(files) => files,
        None => {
            log(b"LoadFile2: no staged files\r\n");
            return EFI_NOT_FOUND;
        }
    };
    let wants_dtb = if path.is_null() {
        false
    } else {
        // LoadFile2 receives an EFI_DEVICE_PATH, not a bare UTF-16 string.
        // FILE_PATH nodes may be split and preceded by media nodes.
        let mut text = [0u8; 256];
        let mut n = device_path_filename(path, &mut text);
        if n == 0 {
            // Tolerate callers that pass the name directly.
            n = utf16_text(path.cast::<u16>(), &mut text);
        }
        let needle = b".dtb";
        text[..n].windows(needle.len()).any(|w| w == needle)
    };
    let data = if wants_dtb { dtb } else { initrd };
    log(b"LoadFile2 ");
    log(if wants_dtb { b"dtb" } else { b"initrd" });
    log(b" len=");
    log_u64(data.len() as u64);
    log(b"\r\n");
    slog(b"CHAIN LoadFile2 ");
    slog(if wants_dtb { b"dtb\n" } else { b"initrd\n" });
    if buffer.is_null() {
        *size_ptr = data.len();
        return EFI_BUFFER_TOO_SMALL;
    }
    if *size_ptr < data.len() {
        *size_ptr = data.len();
        return EFI_BUFFER_TOO_SMALL;
    }
    *size_ptr = data.len();
    core::ptr::copy_nonoverlapping(data.as_ptr(), buffer, data.len());
    0
}

#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
/// GetMemoryMap for the original ARM64 EFI stub. The native x86 map describes
/// firmware memory the ARM kernel cannot use; return the synthetic descriptor
/// in guest RAM.
#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
unsafe fn get_memory_map_for_stub(args: &[u64; 8]) -> u64 {
    const DESC_SIZE: usize = 48;
    const MAP_PHYS: usize = 0x6f00_0800;
    slog(b"STUB GetMemoryMap\n");
    let size_ptr = args[0] as *mut usize;
    let buffer = args[1] as *mut u8;
    if size_ptr.is_null() { return EFI_INVALID_PARAMETER; }
    if args[2] != 0 { *(args[2] as *mut usize) = 1; }
    if args[3] != 0 { *(args[3] as *mut usize) = DESC_SIZE; }
    if args[4] != 0 { *(args[4] as *mut u32) = 1; }
    if buffer.is_null() || *size_ptr < DESC_SIZE {
        *size_ptr = DESC_SIZE;
        return EFI_BUFFER_TOO_SMALL;
    }
    core::ptr::copy_nonoverlapping(MAP_PHYS as *const u8, buffer, DESC_SIZE);
    *size_ptr = DESC_SIZE;
    0
}

/// AllocatePages for the original ARM64 EFI stub. The x86 firmware allocator
/// cannot serve the guest RAM window; serve it from a bounded guest-RAM arena
/// while honouring the stub's fixed-address kernel reservation.
#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
unsafe fn allocate_pages_for_stub(args: &[u64; 8]) -> u64 {
    const START: u64 = 0x6000_0000;
    const END: u64 = 0x6e00_0000;
    const OUT_OF_RESOURCES: u64 = 0x8000_0000_0000_0009;
    let ty = args[0];
    let pages = args[2];
    let out = args[3] as *mut u64;
    let result = if out.is_null() {
        EFI_INVALID_PARAMETER
    } else if pages == 0 {
        // The zboot stub probes its preferred load address with a zero-page
        // AllocateAddress before decompressing; EDK II accepts the probe.
        let addr = *out;
        if ty == 2 && addr >= 0x4000_0000 && addr < 0x6f00_0000 { 0 } else { EFI_INVALID_PARAMETER }
    } else {
        let bytes = pages.wrapping_mul(4096);
        let mut base = STUB_ALLOC_NEXT.load(Ordering::Relaxed);
        let status = match ty {
            1 => {
                let max = *out;
                if max < START || base.wrapping_add(bytes) > max.wrapping_add(1) {
                    OUT_OF_RESOURCES
                } else { 0 }
            }
            2 => {
                base = *out;
                if base < 0x4000_0000 || base.wrapping_add(bytes) > END {
                    OUT_OF_RESOURCES
                } else { 0 }
            }
            _ => if base.wrapping_add(bytes) > END { OUT_OF_RESOURCES } else { 0 },
        };
        if status == 0 {
            core::ptr::write_bytes(base as *mut u8, 0, bytes as usize);
            if base >= START { STUB_ALLOC_NEXT.store(base.wrapping_add(bytes), Ordering::Relaxed); }
            *out = base;
        }
        status
    };
    static N: AtomicUsize = AtomicUsize::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    if n < 32 || result != 0 {
        slog(b"GPAGES type="); slog_u64(ty);
        slog(b" pages="); slog_u64(pages);
        slog(b" ret=0x"); slog_u64(result);
        if result == 0 { slog(b" base=0x"); slog_u64(*out); }
        if result != 0 { slog(b" EXHAUSTED count="); slog_u64(n as u64); }
        slog(b"\n");
    }
    result
}

#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
/// ExitBootServices hook. For the original vmlinuz-virt EFI stub, return to
/// the stub so it can jump to the decompressed kernel. Only the legacy raw
/// Image handoff redirects to boot_from_loaded_kernel.
unsafe fn exit_boot_services(tables: &mut GuestTables, args: &[u64; 8]) -> u64 {
    CHAIN_ACTIVE.store(0, Ordering::Relaxed);
    if stub_active() {
        clear_stub_active();
        slog(b"STUB ExitBootServices: forwarding to firmware\n");
        let f = tables.native[EXIT_BOOT_SERVICES_SLOT - 1];
        if f == 0 { return EFI_UNSUPPORTED; }
        return call_native_uefi(f, args);
    }
    log(b"LINUX chain: ExitBootServices hook\r\n");
    slog(b"CHAIN ExitBootServices hook\n");
    let (dtb, initrd) = match staged_linux_files() {
        Some(files) => files,
        None => {
            log(b"LINUX chain: no staged dtb/initrd\r\n");
            return EFI_UNSUPPORTED;
        }
    };
    crate::linux::boot_from_loaded_kernel(
        dtb,
        initrd,
        tables.code_base,
        tables.code_bytes,
        tables.tsc_hz,
    )
}

/// AAPCS64 guest registers are handed here by the SVC dispatcher. Slot `imm`
/// selects the native UEFI function; up to 8 arguments are forwarded using
/// the Microsoft x64 ABI (RCX/RDX/R8/R9 + 4 stack args + 32-byte shadow).
///
/// # Safety
/// `f` must be a live native UEFI function pointer and `args` must match.
pub unsafe fn call_native_uefi(f: usize, args: &[u64; 8]) -> u64 {
    if f == 0 {
        slog(b"NATIVE-GUARD null-fn\n");
        return EFI_UNSUPPORTED;
    }
    #[cfg(target_os = "uefi")]
    if crate::host::linux_mmu_ready() {
        // The Linux handoff never returns to firmware. Any native UEFI call
        // after our CR3 is loaded would use unmapped firmware pointers.
        crate::thunks::slog(b"UEFI-CALL-AFTER-MMU f=");
        crate::thunks::slog_u64(f as u64);
        crate::thunks::slog(b"\n");
        return 0x8000_0000_0000_0003; // EFI_UNSUPPORTED
    }
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    if cfg!(feature = "trace") && CALLS.fetch_add(1, Ordering::Relaxed) < 2000 {
        slog(b"CALLN 0x");
        slog_u64(f as u64);
        slog(b" a0=0x");
        slog_u64(args[0]);
        slog(b" a1=0x");
        slog_u64(args[1]);
        slog(b"\n");
    }
    let (a0, a1, a2, a3) = (args[0], args[1], args[2], args[3]);
    let stack_args = [
        args[4], args[5], args[6], args[7],
        ARG8.load(Ordering::Relaxed), ARG9.load(Ordering::Relaxed),
    ];
    let sp = stack_args.as_ptr();
    let out: u64;
    core::arch::asm!(
        "sub rsp, 264",
        "mov [rsp+240], rsi",
        "mov [rsp+248], rdi",
        "movdqu [rsp+80], xmm6",
        "movdqu [rsp+96], xmm7",
        "movdqu [rsp+112], xmm8",
        "movdqu [rsp+128], xmm9",
        "movdqu [rsp+144], xmm10",
        "movdqu [rsp+160], xmm11",
        "movdqu [rsp+176], xmm12",
        "movdqu [rsp+192], xmm13",
        "movdqu [rsp+208], xmm14",
        "movdqu [rsp+224], xmm15",
        "mov r10, [r11]",
        "mov [rsp+32], r10",
        "mov r10, [r11+8]",
        "mov [rsp+40], r10",
        "mov r10, [r11+16]",
        "mov [rsp+48], r10",
        "mov r10, [r11+24]",
        "mov [rsp+56], r10",
        "mov r10, [r11+32]",
        "mov [rsp+64], r10",
        "mov r10, [r11+40]",
        "mov [rsp+72], r10",
        "call rax",
        "movdqu xmm6, [rsp+80]",
        "movdqu xmm7, [rsp+96]",
        "movdqu xmm8, [rsp+112]",
        "movdqu xmm9, [rsp+128]",
        "movdqu xmm10, [rsp+144]",
        "movdqu xmm11, [rsp+160]",
        "movdqu xmm12, [rsp+176]",
        "movdqu xmm13, [rsp+192]",
        "movdqu xmm14, [rsp+208]",
        "movdqu xmm15, [rsp+224]",
        "mov rsi, [rsp+240]",
        "mov rdi, [rsp+248]",
        "add rsp, 264",
        in("r11") sp,
        lateout("r10") _,
        inlateout("rax") f => out,
        inlateout("rcx") a0 => _,
        inlateout("rdx") a1 => _,
        inlateout("r8") a2 => _,
        inlateout("r9") a3 => _,
        lateout("xmm0") _,
        lateout("xmm1") _,
        lateout("xmm2") _,
        lateout("xmm3") _,
        lateout("xmm4") _,
        lateout("xmm5") _,
    );
    out
}

/// JIT SVC handler entry. `imm` is the slot encoded in the thunk.
/// Simple text output mode layout from the UEFI spec.
#[repr(C)]
struct TextMode {
    max_mode: i32,
    mode: i32,
    attribute: i32,
    cursor_column: i32,
    cursor_row: i32,
    cursor_visible: u8,
}

/// Handle a `EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL` method on the host side. The
/// firmware console is driven by a graphics driver on newer EDK II builds,
/// which faults under `-display none`; text goes to COM1 instead, where the
/// guest console and the QEMU serial line already meet.
unsafe fn con_out_method(slot: usize, args: &[u64; 8]) -> u64 {
    const SUCCESS: u64 = 0;
    const UNSUPPORTED: u64 = 0x8000_0000_0000_0003;
    match slot - CON_OUT_BASE {
        // Reset
        0 => SUCCESS,
        // OutputString
        1 => {
            let mut text = args[1] as *const u16;
            if text.is_null() {
                return 0x8000_0000_0000_0002; // EFI_INVALID_PARAMETER
            }
            while let Some(unit) = text.as_ref().copied() {
                if unit == 0 {
                    break;
                }
                text = text.add(1);
                let ch = if (0xd800..0xdc00).contains(&unit)
                    && text.as_ref().is_some_and(|hi| (0xdc00..0xe000).contains(hi))
                {
                    let hi = *text;
                    text = text.add(1);
                    0x1_0000 + (((unit - 0xd800) as u32) << 10) + (hi - 0xdc00) as u32
                } else {
                    unit as u32
                };
                let mut buf = [0u8; 4];
                let bytes = match ch {
                    0..=0x7f => {
                        buf[0] = ch as u8;
                        1
                    }
                    0x80..=0x7ff => {
                        buf[0] = 0xc0 | (ch >> 6) as u8;
                        buf[1] = 0x80 | (ch & 0x3f) as u8;
                        2
                    }
                    0x800..=0xffff => {
                        buf[0] = 0xe0 | (ch >> 12) as u8;
                        buf[1] = 0x80 | ((ch >> 6) & 0x3f) as u8;
                        buf[2] = 0x80 | (ch & 0x3f) as u8;
                        3
                    }
                    _ => {
                        buf[0] = 0xf0 | (ch >> 18) as u8;
                        buf[1] = 0x80 | ((ch >> 12) & 0x3f) as u8;
                        buf[2] = 0x80 | ((ch >> 6) & 0x3f) as u8;
                        buf[3] = 0x80 | (ch & 0x3f) as u8;
                        4
                    }
                };
                for &byte in &buf[..bytes] {
                    console_putc(byte);
                }
            }
            SUCCESS
        }
        // TestString
        2 => SUCCESS,
        // QueryMode
        3 => {
            let mode = args[1] as i64;
            let out = args[2] as *mut TextMode;
            if mode != 0 || out.is_null() {
                return UNSUPPORTED;
            }
            *out = TextMode {
                max_mode: 1,
                mode: 0,
                attribute: 0x0f,
                cursor_column: 0,
                cursor_row: 0,
                cursor_visible: 1,
            };
            SUCCESS
        }
        // SetMode
        4 => {
            let mode = args[1] as i64;
            if mode == 0 { SUCCESS } else { UNSUPPORTED }
        }
        // SetAttribute
        5 => SUCCESS,
        // ClearScreen
        6 => {
            for &byte in b"\x1b[2J\x1b[H" {
                console_putc(byte);
            }
            SUCCESS
        }
        // SetCursorPosition and EnableCursor
        7 | 8 => SUCCESS,
        _ => UNSUPPORTED,
    }
}

pub unsafe fn svc_dispatch(tables: &mut GuestTables, imm: u16, args: &[u64; 8]) -> u64 {
    let Some(slot) = slot_from_svc(imm) else { return usize::MAX as u64 };
    #[cfg(feature = "linux-boot")]
    {
        SVC_COUNT.fetch_add(1, Ordering::Relaxed);
        let log_n = SVC_LOG_COUNT.fetch_add(1, Ordering::Relaxed);
        if log_n < 4000 {
            slog(b"SVC ");
            slog_u64(slot as u64);
            slog(b" of=");
            slog_u64(tables.file_open_slot as u64);
            slog(b" a0=0x");
            slog_u64(args[0]);
            slog(b" a1=0x");
            slog_u64(args[1]);
            slog(b"\n");
        }
        if slot == 21 {
            let gp = args[0] as *const Guid;
            if gp.is_null() { return EFI_UNSUPPORTED; }
            let g = &*gp;
            if guid_eq(g, &LOAD_FILE2_GUID) || guid_eq(g, &INITRD_MEDIA_GUID) {
                log(b"LocateDevicePath LoadFile2\r\n");
                slog(b"CHAIN LocateDevicePath LoadFile2\n");
                let out = args[2] as *mut u64;
                if !out.is_null() {
                    *out = LF2_HANDLE;
                }
                return 0;
            }
        }
        let lf2 = LOAD_FILE2_SLOT.load(Ordering::Relaxed);
        if lf2 != 0 && slot == lf2 {
            return load_file2(args);
        }
    }
    // Never hand our post-handoff page tables to firmware's memory-map
    // walker, and never forward event bookkeeping that can dereference a
    // synthetic handle as a host pointer.
    #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
    if stub_active() {
        if slot == GET_MEMORY_MAP_SLOT { return get_memory_map_for_stub(args); }
        if slot == ALLOCATE_PAGES_SLOT { return allocate_pages_for_stub(args); }
        if slot == FREE_PAGES_SLOT { return 0; }
    }
    if slot == 5 || slot == 9 || slot == 12 {
        slog(b"NATIVE-GUARD synthetic slot=");
        slog_u64(slot as u64);
        slog(b"\n");
        return if slot == 9 || slot == 12 { 0 } else { EFI_UNSUPPORTED };
    }
    // A successful lookup of a protocol we cannot wrap would hand rEFInd a
    // raw host x86 pointer. Report those protocols as absent instead.
    if slot == 17 || slot == 33 || slot == 38 {
        let gi = if slot == 38 { 0 } else { 1 };
        let gp = args[gi] as *const Guid;
        if gp.is_null() { return EFI_UNSUPPORTED; }
        let g = &*gp;
        if !protocol_wrapped(g) {
            let out = args[2] as *mut u64;
            if !out.is_null() { *out = 0; }
            return EFI_NOT_FOUND;
        }
    }
    if slot == 38 {
        let gptr = args[0] as *const Guid;
        if gptr.is_null() || tables.native[37] == 0 {
            return native_guard(slot, b"locate-guid-or-fn");
        }
        let guid = *gptr;
        // LocateProtocol: copy the GUID and the returned interface through
        // host-local storage so no guest buffer is handed to the firmware.
        let f: LocateProtocolFn = core::mem::transmute::<usize, LocateProtocolFn>(tables.native[37]);
        let mut iface: *mut core::ffi::c_void = core::ptr::null_mut();
        let ret = f(&guid, core::ptr::null_mut(), &mut iface);
        let out = args[2] as *mut u64;
        if out.is_null() { return EFI_UNSUPPORTED; }
        if ret != efi::SUCCESS || iface.is_null() {
            *out = 0;
            return ret as u64;
        }
        *out = iface as u64;
        let forwarded = [args[0], args[1], out as u64, 0, 0, 0, 0, 0];
        match tables.wrap_protocol_result(slot, &forwarded, ret as u64) {
            Some(err) => {
                if err != 0 { return err; }
                // The wrapper must replace the native pointer, never expose it.
                if *out == iface as u64 {
                    *out = 0;
                    return EFI_NOT_FOUND;
                }
                let wc = tables.wrap_returned_child(slot, &forwarded, ret as u64);
                if wc != 0 { return wc; }
                return ret as u64;
            }
            None => {
                // GUID was marked as wrapped but no guest wrapper exists.
                // Handing back the raw host x86 pointer would leak it.
                *out = 0;
                return EFI_NOT_FOUND;
            }
        }
    }
    // Slot 10 is SetTimer; its third argument is FireTriggerTime, not an
    // event index. WaitForEvent is slot 11 and owns the index output.
    #[cfg(feature = "linux-boot")]
    if slot == WAIT_FOR_EVENT_SLOT {
        // Auto-select the first (Alpine) entry without waiting for a human.
        let index = args[2] as *mut usize;
        if !index.is_null() {
            unsafe { *index = 0 };
        }
        return 0;
    }
    #[cfg(feature = "linux-boot")]
    if slot == CON_IN_BASE + 1 {
        let count = AUTO_KEY_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        if count % 16 == 0 {
            slog(b"RSK count=");
            slog_u64(count as u64);
            slog(b"\n");
        }
        // A single synthetic Enter starts the menu; later reads report no key.
        if AUTO_KEY_USED.load(Ordering::Relaxed) == 0 {
            AUTO_KEY_USED.store(1, Ordering::Relaxed);
            slog(b"AUTOKEY ENTER\n");
            let key = args[1] as *mut u16;
            if !key.is_null() {
                unsafe {
                    *key = 0;
                    *key.add(1) = 0x000d;
                }
            }
            return 0;
        }
        return EFI_NOT_READY;
    }
    if tables.file_open_slot != 0 && slot == tables.file_open_slot {
        let fname = args[2] as *const u16;
        if !fname.is_null() {
            for i in 0..60 {
                let c = unsafe { *fname.add(i) };
                if c == 0 { break; }
            }
        }
        #[cfg(feature = "linux-boot")]
        if let Some(guest) = unsafe { spoof_esp_open(tables, args) } {
            let out = args[1] as *mut u64;
            if !out.is_null() {
                *out = guest;
            }
            return 0;
        }
        if !fname.is_null() {
            for i in 0..30 {
                let c = unsafe { *fname.add(i) };
                if c == 0 { break; }
            }
        }
        // rEFInd scans EFI/arm64/drivers_aa64; re-entering StartImage for a
        // filesystem driver is out of scope, so report the directory absent.
        if !fname.is_null() {
            const DRIVERS: &[u8] = b"drivers_aa64";
            let mut i = 0;
            while i < DRIVERS.len() {
                let c = unsafe { *fname.add(i) };
                if (c as u8).to_ascii_lowercase() != DRIVERS[i] { break; }
                i += 1;
            }
            if i == DRIVERS.len() {
                return EFI_NOT_FOUND;
            }
        }
        if tables.root_host != 0 && (fname.is_null() || unsafe { *fname } == 0) {
            // Fresh interface: aliasing root_guest would make Close on this
            // handle close the real root and corrupt rEFInd's directory walk.
            if let Some(fresh) = tables.wrap_protocol(
                tables.root_host as *mut core::ffi::c_void,
                DUMMY_FILE_METHODS,
                Some((1usize, DUMMY_FILE_METHODS)),
                0,
            ) {
                let out = args[1] as *mut u64;
                if !out.is_null() { *out = fresh; }
                return 0;
            }
        }
    }
    if (CON_OUT_BASE..CON_OUT_BASE + CON_OUT_METHODS).contains(&slot) {
        return con_out_method(slot, args);
    }
    if slot == 23 { return load_image(args); }
    if slot == 24 { return start_image(tables, args); }
    #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
    if slot == EXIT_BOOT_SERVICES_SLOT && CHAIN_ACTIVE.load(Ordering::Relaxed) != 0 {
        // Only a staged Linux chain may redirect ExitBootServices; otherwise
        // let the firmware exit normally.
        return exit_boot_services(tables, args);
    }
    if let Some(ret) = fake_handle_protocol(tables, slot, args) { return ret; }
    if tables.close_slots[slot - 1] { return 0; } // EFI_SUCCESS, no native Close
    let f = tables.native[slot - 1];
    if f == 0 { return native_guard(slot, b"null-fn"); }
    if tables.native_this[slot - 1] == usize::MAX { return EFI_NOT_FOUND; }
    let mut forwarded = *args;
    let mut this = tables.native_this[slot - 1];
    // Protocol/runtime methods always need a real `This`. Boot services do
    // not, so only enforce this above the 44 BootServices slots.
    let runtime_slot = (RUNTIME_BASE..RUNTIME_BASE + RUNTIME_METHODS).contains(&slot);
    if slot > BOOT_SLOTS && !runtime_slot && this == 0 {
        return native_guard(slot, b"null-this");
    }
    // A synthetic guest protocol handle must never reach firmware. resolve
    // it through the file map (done below) or reject the call.
    if slot > FILE_BASE && this == 0 {
        return native_guard(slot, b"null-file-this");
    }
    if slot > FILE_BASE && slot <= FILE_BASE + DUMMY_FILE_METHODS {
        for e in tables.file_map.iter() {
            if e.guest == args[0] && e.host != 0 {
                this = e.host;
                break;
            }
        }
    }
    if this != 0 {
        forwarded[0] = this as u64;
    }
    if tables.open_slots[slot - 1] {
        let fname = forwarded[2] as usize;
        if fname < 0x1000 {
            let out = args[1] as *mut u64;
            if !out.is_null() { *out = 0; }
            return EFI_NOT_FOUND;
        }
    }
    if slot >= FILE_BASE && slot <= FILE_BASE + DUMMY_FILE_METHODS {
    }
    static NFWD: AtomicUsize = AtomicUsize::new(0);
    if cfg!(feature = "trace") && NFWD.fetch_add(1, Ordering::Relaxed) < 400 {
        slog(b"NATIVE fwd slot=");
        slog_u64(slot as u64);
        slog(b" f=0x");
        slog_u64(f as u64);
        slog(b"\n");
    }
    let ret = call_native_uefi(f, &forwarded);
    if slot >= FILE_BASE && slot <= FILE_BASE + DUMMY_FILE_METHODS {
    }
    if let Some(wr) = tables.wrap_protocol_result(slot, &forwarded, ret) {
        if wr != 0 { return wr; }
    }
    let wc = tables.wrap_returned_child(slot, &forwarded, ret);
    if wc != 0 { return wc; }
    ret
}

#[cfg(all(test, feature = "linux-boot"))]
mod tests {
    use super::*;

    #[test]
    fn status_and_event_slots() {
        assert_eq!(EFI_UNSUPPORTED, 0x8000_0000_0000_0003);
        assert_eq!(EFI_NOT_READY, 0x8000_0000_0000_0006);
        assert_eq!(WAIT_FOR_EVENT_SLOT, 11);
        assert_eq!(EXIT_BOOT_SERVICES_SLOT, 27);
    }

    #[test]
    fn raw_image_is_detected_by_final_component() {
        assert!(is_raw_image_path(b"\\Image"));
        assert!(is_raw_image_path(b"\\EFI\\arm64\\Image"));
        assert!(is_raw_image_path(b"\\efi\\arm64\\image"));
        assert!(!is_raw_image_path(b"\\EFI\\arm64\\vmlinuz-virt"));
        assert!(!is_raw_image_path(b"\\EFI\\arm64\\refind_aa64.efi"));
    }

    #[test]
    fn device_path_filename_walks_media_and_file_nodes() {
        let mut dp = [0u8; 64];
        // HD(0x01/0x01) media node, eight bytes.
        dp[0] = 0x01;
        dp[1] = 0x01;
        dp[2] = 0x08;
        // FILE_PATH node carrying `\Image`.
        let name = b"\\Image";
        let len = 4 + (name.len() + 1) * 2;
        dp[8] = 0x04;
        dp[9] = 0x04;
        dp[10] = len as u8;
        dp[11] = (len >> 8) as u8;
        for (i, &c) in name.iter().enumerate() {
            dp[12 + i * 2] = c;
        }
        let end = 8 + len;
        dp[end] = 0x7f;
        dp[end + 1] = 0xff;
        dp[end + 2] = 0x04;

        let mut out = [0u8; 32];
        let n = unsafe { device_path_filename(dp.as_ptr(), &mut out) };
        assert_eq!(&out[..n], b"\\Image");
    }
}

pub type LocateProtocolFn =
    extern "efiapi" fn(*const Guid, *mut core::ffi::c_void, *mut *mut core::ffi::c_void) -> Status;
pub type AllocatePoolFn =
    extern "efiapi" fn(usize, usize, *mut *mut core::ffi::c_void) -> Status;
pub type AllocatePagesFn =
    extern "efiapi" fn(usize, usize, usize, *mut u64) -> Status;
