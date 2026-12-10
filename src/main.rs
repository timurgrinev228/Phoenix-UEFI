//! Draft `BOOTX64.EFI`: run before ExitBootServices, locate an ARM64 PE image
//! on ESP, relocate it into flat memory, build synthetic guest UEFI tables and
//! hand off to the JIT/AOT engine. No Stela dependency yet — engine entry is a
//! labelled placeholder so the UEFI path can be debugged in QEMU/OVMF first.

#![cfg_attr(not(test), no_std)]
#![cfg_attr(not(test), no_main)]
#![allow(dead_code, unused_imports, static_mut_refs)]
extern crate alloc;

mod uefi_alloc;
mod clock;
mod efi;
#[cfg(feature = "hw-real")]
mod hw;
#[cfg(target_os = "uefi")]
mod host;
#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
mod linux;
mod interp;
mod pe;
mod thunks;

#[allow(unused_imports)]
use crate::thunks::{AllocatePagesFn, AllocatePoolFn, LocateProtocolFn};
#[allow(unused_imports)]
use efi::{
    BootServices, Con, File, Handle, SimpleFs, Status, SystemTable, SUCCESS,
    ALLOCATE_ANY_PAGES, ALLOCATE_MAX_ADDRESS, EFI_LOADER_DATA, FILE_MODE_READ, SIMPLE_FILE_SYSTEM, FILE_INFO,
};

#[cfg(not(test))]
struct Com1;

#[cfg(not(test))]
impl core::fmt::Write for Com1 {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        for &byte in s.as_bytes() {
            unsafe {
                core::arch::asm!(
                    "out dx, al",
                    in("dx") 0x3f8u16,
                    in("al") byte,
                    options(nostack),
                );
            }
        }
        Ok(())
    }
}

#[cfg(not(test))]
#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    use core::fmt::Write as _;
    let location = info.location();
    let file = location.map_or("<unknown>", |location| location.file());
    let line = location.map_or(0, |location| location.line());
    let _ = core::write!(
        Com1,
        "\nPANIC {} at {}:{} panic=0x{:x}\n",
        info.message(),
        file,
        line,
        panic as *const () as usize,
    );
    loop {}
}

static mut GUEST_ARENA: [u64; 8192] = [0; 8192];

/// UEFI allocation types used by the translated-code window. `AllocateAddress`
/// keeps native blocks above the guest's 1:1 RAM, where Linux page-table
/// writes cannot corrupt cached x86 code.
const EFI_LOADER_CODE: usize = 1;
const ALLOCATE_ADDRESS: usize = 2;
const CODE_WINDOW_PAGES: usize = 4096;
const CODE_WINDOW_BASES: &[u64] = &[0x7000_0000, 0x8000_0000, 0x9000_0000];
const HANDOFF_FAIL: u64 = 0x8000_0000_0000_0002;
const DIAG_MAX_STALLS: u64 = 64;

/// Half-open range intersection; ranges that wrap or overflow are treated as
/// overlapping so a handoff never accepts a window it cannot bound.
fn ranges_overlap(a_base: u64, a_len: u64, b_base: u64, b_len: u64) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let (Some(a_end), Some(b_end)) =
        (a_base.checked_add(a_len), b_base.checked_add(b_len))
    else {
        return true;
    };
    a_base < b_end && b_base < a_end
}

/// Return true when `addr..addr + len` sits completely inside `base..end`.
fn range_contains(base: u64, end: u64, addr: u64, len: u64) -> bool {
    if len == 0 || end <= base {
        return false;
    }
    let Some(last) = addr.checked_add(len) else {
        return false;
    };
    addr >= base && last <= end
}

/// Allocate the native code window. Pinned high bases are preferred: Linux
/// writes its page tables into guest RAM at 1:1, so a window placed there
/// would be silently overwritten. `guest_ram` is the exact Linux range when
/// known; the rEFInd path keeps a pinned high window without that knowledge.
fn allocate_code_window(
    bs: &BootServices,
    pages: usize,
    guest_ram: Option<(u64, usize)>,
) -> Option<(u64, usize)> {
    let bytes = pages.checked_mul(4096)?;
    let allocate: AllocatePagesFn =
        unsafe { core::mem::transmute::<usize, AllocatePagesFn>(bs.slot(3)) };
    let outside_guest = |base: u64| -> bool {
        guest_ram.map_or(true, |(ram_base, ram_size)| {
            !ranges_overlap(base, bytes as u64, ram_base, ram_size as u64)
        })
    };
    for &base in CODE_WINDOW_BASES {
        if !outside_guest(base) {
            continue;
        }
        let mut dest = base;
        if allocate(ALLOCATE_ADDRESS, EFI_LOADER_CODE, pages, &mut dest) == SUCCESS
            && dest != 0
            && outside_guest(dest)
        {
            return Some((dest, bytes));
        }
    }
    let mut dest = 0u64;
    if allocate(ALLOCATE_ANY_PAGES, EFI_LOADER_CODE, pages, &mut dest) == SUCCESS
        && dest != 0
        && outside_guest(dest)
    {
        return Some((dest, bytes));
    }
    None
}

/// The Linux boot protocol's entry registers. `run_linux_image` owns the CPU
/// object, so the handoff caller can only validate and report the state it
/// will install; these fields mirror that contract exactly.
#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LinuxEntryState {
    x0: u64,
    x1: u64,
    x2: u64,
    x3: u64,
    x30: u64,
    daif: u8,
    tpidr: u64,
}

#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
fn linux_entry_state(boot: &linux::LinuxBoot) -> LinuxEntryState {
    LinuxEntryState {
        x0: boot.dtb,
        x1: 0,
        x2: 0,
        x3: 0,
        x30: 0,
        daif: 0,
        tpidr: 0,
    }
}

/// Reject a handoff whose DTB or entry point is outside guest RAM, whose DTB
/// is misaligned, or whose translated-code window overlaps guest RAM. A bad
/// x0 would make Linux read its DTB from host memory; an overlapping window
/// would let kernel page-table writes clobber native blocks.
#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
fn linux_handoff_valid(boot: &linux::LinuxBoot, code_base: u64, code_bytes: usize) -> bool {
    let ram_end = match boot.ram_base.checked_add(boot.ram_size as u64) {
        Some(end) => end,
        None => return false,
    };
    if boot.ram_size < 4096 || boot.entry == 0 || boot.dtb == 0 || ram_end & 15 != 0 {
        return false;
    }
    if !range_contains(boot.ram_base, ram_end, boot.entry, 4)
        || !range_contains(boot.ram_base, ram_end, boot.dtb, 8)
    {
        return false;
    }
    if boot.dtb & 7 != 0 {
        return false;
    }
    if ranges_overlap(code_base, code_bytes as u64, boot.ram_base, boot.ram_size as u64) {
        return false;
    }
    let state = linux_entry_state(boot);
    state.x1 == 0
        && state.x2 == 0
        && state.x3 == 0
        && state.x30 == 0
        && state.tpidr == 0
        && state.daif == 0
}

#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
fn log_linux_handoff(con: &Con, boot: &linux::LinuxBoot, code_base: u64, code_bytes: usize) {
    let state = linux_entry_state(boot);
    con.puts(b"LINUX handoff x0=0x");
    con.hex(state.x0, 16);
    con.puts(b" x1=0x");
    con.hex(state.x1, 16);
    con.puts(b" x2=0x");
    con.hex(state.x2, 16);
    con.puts(b" x3=0x");
    con.hex(state.x3, 16);
    con.puts(b" x30=0x");
    con.hex(state.x30, 16);
    con.puts(b" DAIF=");
    con.hex(state.daif as u64, 2);
    con.puts(b" TPIDR=0x");
    con.hex(state.tpidr, 16);
    con.puts(b" code=0x");
    con.hex(code_base, 16);
    con.puts(b"+");
    con.hex(code_bytes as u64, 16);
    con.puts(b"\r\n");
}

/// Force UP boot and synchronous early printk in the staged DTB. The patch
/// must stay inside the existing NUL-terminated string: overwriting past it
/// would corrupt following DTB tokens. Malformed strings are left untouched.
#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
const CHAIN_BOOTARGS: &[u8] =
    b"console=ttyAMA0,115200 earlycon=pl011,0x9000000 efi=noruntime";
#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
const CHAIN_BOOTARGS_MAX: usize = 256;

#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
fn patch_chain_bootargs(dtb: &[u8]) -> Option<alloc::vec::Vec<u8>> {
    let start = dtb.windows(8).position(|word| word == b"console=")?;
    let nul = dtb[start..].iter().position(|&byte| byte == 0)?;
    if nul == 0 || nul > CHAIN_BOOTARGS_MAX || CHAIN_BOOTARGS.len() > nul {
        return None;
    }
    let end = start + nul; // index of the terminating NUL
    let mut patched = dtb.to_vec();
    patched[start..end].fill(0);
    patched[start..start + CHAIN_BOOTARGS.len()].copy_from_slice(CHAIN_BOOTARGS);
    Some(patched)
}

#[cfg(feature = "hw-real")]
static mut FINAL_MAP_BUF: [u8; 128 * 1024] = [0; 128 * 1024];

#[cfg(feature = "hw-real")]
#[repr(C)]
struct ConfigEntry {
    guid: efi::Guid,
    table: *mut core::ffi::c_void,
}

/// Minimal real-hardware entry. Replaces the rEFInd boot flow when `hw-real`
/// is enabled; no ESP payload, no allocator and no logging on this path.
#[cfg(feature = "hw-real")]
fn hw_main(image: Handle, system_table: *mut SystemTable) -> Status {
    if system_table.is_null() {
        return 1;
    }
    let st = unsafe { &*system_table };
    let bs = st.boot_services;
    if bs.is_null() {
        return 1;
    }
    let rsdp = unsafe { find_rsdp(st) };
    if rsdp.is_null() {
        return 1;
    }
    unsafe {
        hw::set_boot_services(bs);
        hw::capture_pre_ebs(rsdp);
        hw::take_over(rsdp, image as usize, &mut FINAL_MAP_BUF);
    }
}

/// Locate the ACPI 2.0 RSDP in the UEFI configuration table, falling back to
/// a 16-byte-strided scan of the firmware's low 1 MiB.
#[cfg(feature = "hw-real")]
unsafe fn find_rsdp(st: &SystemTable) -> *const u8 {
    const ACPI_2_0_RSDP: efi::Guid = efi::Guid {
        data1: 0x5e8a_361b,
        data2: 0x2e31,
        data3: 0x4f0f,
        data4: [0xbf, 0x33, 0xcc, 0xb5, 0x60, 0x48, 0x8a, 0x87],
    };
    if !st.configuration_table.is_null() {
        let entries = st.configuration_table.cast::<ConfigEntry>();
        for i in 0..st.number_of_table_entries {
            let entry = &*entries.add(i);
            let g = entry.guid;
            if g.data1 == ACPI_2_0_RSDP.data1
                && g.data2 == ACPI_2_0_RSDP.data2
                && g.data3 == ACPI_2_0_RSDP.data3
                && g.data4 == ACPI_2_0_RSDP.data4
                && !entry.table.is_null()
            {
                return entry.table.cast::<u8>();
            }
        }
    }
    let mut address = 0xf0000usize;
    while address < 0x10_0000 {
        let p = address as *const u8;
        if core::ptr::read_unaligned(p) == b'R'
            && core::ptr::read_unaligned(p.add(1)) == b'S'
            && core::ptr::read_unaligned(p.add(2)) == b'D'
            && core::ptr::read_unaligned(p.add(3)) == b' '
            && core::ptr::read_unaligned(p.add(4)) == b'P'
            && core::ptr::read_unaligned(p.add(5)) == b'T'
            && core::ptr::read_unaligned(p.add(6)) == b'R'
            && core::ptr::read_unaligned(p.add(7)) == b' '
        {
            return p;
        }
        address += 16;
    }
    core::ptr::null()
}

#[cfg(not(test))]
#[repr(C)]
struct BootStackCtx {
    image: Handle,
    system_table: *mut SystemTable,
}

/// Entry point of the private-stack call; keeps the ABI simple for the asm
/// trampoline in `efi_main`.
#[cfg(not(test))]
extern "efiapi" fn run_on_boot_stack(ctx: *mut BootStackCtx) -> Status {
    let ctx = unsafe { &*ctx };
    efi_main_inner(ctx.image, ctx.system_table)
}

/// UEFI's DxeCore stack is small (128 KiB in current EDK II builds). The
/// translator recurses deeply enough to run past its base and silently zero
/// firmware pool pages below it, which later surfaces as unrelated firmware
/// faults. Run the whole loader on a private stack instead.
#[cfg(not(test))]
#[unsafe(no_mangle)]
extern "efiapi" fn efi_main(image: Handle, system_table: *mut SystemTable) -> Status {
    #[cfg(feature = "hw-real")]
    return hw_main(image, system_table);

    let st = unsafe { &*system_table };
    let bs = unsafe { &*st.boot_services };
    let allocate: AllocatePagesFn = unsafe { core::mem::transmute(bs.slot(3)) };
    const BOOT_STACK_PAGES: usize = 512; // 2 MiB
    let mut base = 0u64;
    let status = unsafe { allocate(ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, BOOT_STACK_PAGES, &mut base) };
    if status != SUCCESS || base == 0 {
        return efi_main_inner(image, system_table);
    }
    {
        let con = Con(st.con_out);
        con.puts(b"BOOTSTACK base=0x");
        con.hex(base, 16);
        con.puts(b" top=0x");
        con.hex(((base + (BOOT_STACK_PAGES as u64) * 4096) & !0xfu64), 16);
        con.puts(b"\r\n");
    }
    let top = (base + (BOOT_STACK_PAGES as u64) * 4096) & !0xfu64;
    let mut ctx = BootStackCtx { image, system_table };
    let mut ctx_ptr = &mut ctx as *mut BootStackCtx;
    let ret: Status;
    unsafe {
        core::arch::asm!(
            "mov {saved}, rsp",
            "mov rsp, {top}",
            "call {target}",
            "mov rsp, {saved}",
            saved = out(reg) _,
            top = in(reg) top as usize,
            target = in(reg) run_on_boot_stack as usize,
            inout("rcx") ctx_ptr,
            lateout("rax") ret,
            out("rdx") _, out("r8") _, out("r9") _,
            out("r10") _, out("r11") _,
            out("xmm0") _, out("xmm1") _, out("xmm2") _,
            out("xmm3") _, out("xmm4") _, out("xmm5") _,
        );
    }
    ret
}

#[cfg(not(test))]
extern "efiapi" fn efi_main_inner(image: Handle, system_table: *mut SystemTable) -> Status {
    let st = unsafe { &*system_table };
    let con = Con(st.con_out);
    con.puts(b"\x0b");
    // The firmware protocol-list walker has a latent NULL dereference that a
    // translated guest's first event can reach. Patch it before any service
    // walks the list.
    #[cfg(target_os = "uefi")]
    unsafe {
        host::patch_firmware_null_link();
    }
    con.puts(b"PHOENIX UEFI -> AARCH64 LOADER (draft)\r\n");
    con.puts(b"IMAGE efi_main=0x");
    con.hex(efi_main_inner as usize as u64, 16);
    con.puts(b" panic=0x");
    con.hex(panic as *const () as usize as u64, 16);
    con.puts(b"\r\n");

    thunks::set_native_image(image as usize);
    let bs_ptr = st.boot_services;
    if bs_ptr.is_null() {
        con.puts(b"FATAL: no BootServices\r\n");
        return 1;
    }
    let bs = unsafe { &*bs_ptr };
    #[cfg(feature = "diag")]
    {
        type HandleProtocolFn = extern "efiapi" fn(
            usize,
            *const efi::Guid,
            *mut *mut core::ffi::c_void,
        ) -> usize;
        let f: HandleProtocolFn =
            unsafe { core::mem::transmute::<usize, HandleProtocolFn>(bs.slot(17)) };
        let mut iface: *mut core::ffi::c_void = core::ptr::null_mut();
        if f(image as usize, &efi::LOADED_IMAGE, &mut iface) == 0 && !iface.is_null() {
            let base = unsafe { *((iface as *const u8).add(0x40) as *const u64) };
            con.puts(b"DIAG SELFBASE=0x");
            con.hex(base, 16);
            con.puts(b"\r\n");
        }
    }
    unsafe { uefi_alloc::init(bs) };
    let _tsc = unsafe { clock::calibrate(&con, bs) };

    #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
    if try_linux_boot(&con, st, bs, _tsc.freq_hz) == 0 {
        return 0;
    }

    #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
    {
        linux::set_boot_services(bs_ptr);
        const STAGE_DTB: &[u8] = b"\\EFI\\arm64\\phoenix.dtb";
        const STAGE_INITRD: &[u8] = b"\\EFI\\arm64\\initramfs.cpio.gz";
        if let Some(fs) = unsafe { locate_simple_fs(&con, bs) } {
        if let Some(root) = unsafe { open_volume(fs) } {
            if let (Some(dtb), Some(initrd)) = (
                unsafe { read_file(&con, root, bs, STAGE_DTB) },
                unsafe { read_file(&con, root, bs, STAGE_INITRD) },
            ) {
                thunks::stage_linux_files(dtb, initrd);
                con.puts(b"LINUX chain staged dtb+initrd\r\n");
            } else {
                con.puts(b"LINUX chain: staging files missing\r\n");
            }
            // Install the high-half alias here only for rEFInd's own PE
            // handling; the Linux high window is installed by
            // run_linux_image with the real guest RAM size.
        }
        }
    }

    // 1. Locate SimpleFileSystem and read the ARM64 PE from ESP.
    let Some(fs) = (unsafe { locate_simple_fs(&con, bs) }) else {
        con.puts(b"no SimpleFileSystem protocol; skipping payload\r\n");
        return built_placeholder(&con, st);
    };
    let Some(root) = (unsafe { open_volume(fs) }) else {
        con.puts(b"OpenVolume failed\r\n");
        return built_placeholder(&con, st);
    };

    const PATH: &[u8] = b"\\EFI\\arm64\\Shell.efi";
    let Some(bytes) = (unsafe { read_file(&con, root, bs, PATH) }) else {
        con.puts(b"read failed: ");
        con.puts(PATH);
        con.puts(b"\r\n");
        return built_placeholder(&con, st);
    };
    con.puts(b"loaded ");
    con.u64dec(bytes.len() as u64);
    con.puts(b" bytes from ");
    con.puts(PATH);
    con.puts(b"\r\n");
    #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
    thunks::stage_refind_image(bytes);

    let Some(info) = pe::parse(bytes) else {
        con.puts(b"FATAL: not PE32+\r\n");
        return 1;
    };
    con.puts(b"PE machine ");
    con.hex(info.machine as u64, 4);
    con.puts(b" entry ");
    con.hex(info.entry_rva as u64, 8);
    con.puts(b" base ");
    con.hex(info.image_base, 16);
    con.puts(b" sections ");
    con.u64dec(info.section_count as u64);
    con.puts(b"\r\n");
    if info.machine != 0xaa64 {
        con.puts(b"FATAL: not ARM64 (machine != AA64)\r\n");
        return 1;
    }

    // 2. Allocate flat memory and relocate the image.
    let pages = (info.size_of_image as usize + 4095) / 4096;
    let alloc_pages: AllocatePagesFn =
        unsafe { core::mem::transmute::<usize, AllocatePagesFn>(bs.slot(3)) };
    let mut dest = 0u64;
    let status = alloc_pages(
        ALLOCATE_ANY_PAGES,
        EFI_LOADER_DATA,
        pages,
        &mut dest as *mut u64,
    );
    if status != SUCCESS || dest == 0 {
        con.puts(b"FATAL: AllocatePages failed\r\n");
        return 1;
    }
    let dest_slice =
        unsafe { core::slice::from_raw_parts_mut(dest as *mut u8, info.size_of_image as usize) };
    let Some(entry) = pe::load(bytes, dest_slice, info.image_base, dest) else {
        con.puts(b"FATAL: PE load/relocate failed\r\n");
        return 1;
    };
    con.puts(b"image at ");
    con.hex(dest, 16);
    con.puts(b" entry ");
    con.hex(dest.wrapping_add(entry as u64), 16);
    con.puts(b"\r\n");
    // 3. Build guest-visible EFI tables with ARM64 thunks.
    let conin_event: *mut core::ffi::c_void = core::ptr::null_mut();
    let arena = unsafe { core::ptr::addr_of_mut!(GUEST_ARENA).cast::<u8>() };
    let mut guest = unsafe { thunks::build(st, arena, conin_event as usize) };
    thunks::set_native_image(image as usize); // build() zeroes adjacent statics
    thunks::set_con(st.con_out);
    guest.system.boot_services = &mut guest.boot as *mut BootServices;
    con.puts(b"guest BS slots=");
    con.u64dec(guest.boot.slots.len() as u64);
    con.puts(b" thunk0=");
    con.hex(guest.boot.slots[0] as u64, 16);
    con.puts(b" native[1]=");
    con.hex(guest.native[0] as u64, 16);
    con.puts(b" conout_out=");
    con.hex(guest.native[45] as u64, 16);
    con.puts(b" getvar=");
    con.hex(guest.native[59] as u64, 16);
    con.puts(b" sys_conout=");
    con.hex(guest.system.con_out as u64, 16);
    con.puts(b"\r\n");

    // 5. Executable code window for translated native blocks. The helper
    // pins it above guest RAM (the Linux RAM size is not known yet here).
    let code_pages = CODE_WINDOW_PAGES;
    let Some((code_base, code_bytes)) = allocate_code_window(bs, code_pages, None) else {
        con.puts(b"FATAL: code page allocation failed\r\n");
        return 1;
    };
    // 6. Re-arm the allocator (table construction zeroes adjacent statics).
    unsafe { uefi_alloc::init(bs) };
    let stack_pages = 64usize;
    let mut stack_base = 0u64;
    let st = alloc_pages(ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, stack_pages, &mut stack_base);
    if st != SUCCESS || stack_base == 0 {
        con.puts(b"FATAL: stack allocation failed\r\n");
        return 1;
    }
    unsafe { thunks::register_initial(dest.wrapping_add(entry as u64), info.size_of_image as usize, entry) };

    // Find a real handle that exposes SimpleFileSystem for LoadedImage.DeviceHandle.
    {
        type LocateHandleBufferFn = extern "efiapi" fn(
            usize, *const efi::Guid, *mut core::ffi::c_void, *mut usize, *mut *mut efi::Handle,
        ) -> usize;
        let f: LocateHandleBufferFn =
            unsafe { core::mem::transmute::<usize, LocateHandleBufferFn>(bs.slot(37)) };
        let mut count = 0usize;
        let mut handles: *mut efi::Handle = core::ptr::null_mut();
        let st = f(2, &efi::SIMPLE_FILE_SYSTEM, core::ptr::null_mut(), &mut count, &mut handles);
        if st == SUCCESS && count != 0 && !handles.is_null() {
            guest.fs_handle = unsafe { *handles } as usize;
        }
        if !handles.is_null() {
            type FreePoolFn = extern "efiapi" fn(*mut core::ffi::c_void) -> usize;
            let free: FreePoolFn = unsafe { core::mem::transmute::<usize, FreePoolFn>(bs.slot(7)) };
            free(handles.cast());
        }
    }

    guest.sp = stack_base.wrapping_add((stack_pages * 4096) as u64).wrapping_sub(16);

    guest.code_base = code_base as usize;
    guest.code_bytes = code_bytes;
    guest.tsc_hz = _tsc.freq_hz;
    thunks::set_start_callback(start_image_cb);
    #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
    thunks::set_linux_boot_callback(linux_boot_cb);

    // 7. Run the ARM64 image through stela-engine Machine.
    let machine_status = run_machine(
        &con,
        &mut guest,
        dest.wrapping_add(entry as u64),
        code_base as usize,
        code_bytes,
        _tsc.freq_hz,
    );

    #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
    if thunks::deferred_linux_boot() {
        thunks::clear_deferred_linux_boot();
        con.puts(b"LINUX top-level handoff\r\n");
        let status = linux_boot_cb(&mut guest);
        con.puts(b"LINUX top-level boot returned ");
        con.hex(status, 16);
        con.puts(b"\r\n");
        return status as Status;
    }
    if machine_status != 0 {
        con.puts(b"MACHINE returned ");
        con.hex(machine_status, 16);
        con.puts(b"\r\n");
        return machine_status as Status;
    }
    0
}

fn built_placeholder(con: &Con, st: &SystemTable) -> Status {
    con.puts(b"no payload; building tables only\r\n");
    let conin_event: *mut core::ffi::c_void = core::ptr::null_mut();
    let arena = unsafe { core::ptr::addr_of_mut!(GUEST_ARENA).cast::<u8>() };
    let mut guest = unsafe { thunks::build(st, arena, conin_event as usize) };
    thunks::set_con(st.con_out);
    guest.system.boot_services = &mut guest.boot as *mut BootServices;
    con.puts(b"guest BS slots=");
    con.u64dec(guest.boot.slots.len() as u64);
    con.puts(b"\r\n");
    0
}

/// Direct ARM64 Linux boot. The raw Image is entered without rEFInd or the
/// EFI stub; rEFInd is only a fallback when the direct payload is missing.
#[cfg(all(target_os = "uefi", feature = "linux-boot"))]
fn try_linux_boot(con: &Con, system_table: &SystemTable, bs: &BootServices, tsc_hz: u64) -> Status {
    linux::set_boot_services(system_table.boot_services);

    // The raw Image handoff never goes through ExitBootServices, so firmware's
    // watchdog would reset the machine after its default timeout. Disable it
    // before userspace starts. Slot 30 is SetWatchdogTimer in EFI 2.x.
    let watchdog = bs.slot(30);
    if watchdog != 0 {
        type SetWatchdogFn =
            extern "efiapi" fn(usize, u64, usize, *mut core::ffi::c_void) -> usize;
        let set_watchdog: SetWatchdogFn = unsafe { core::mem::transmute(watchdog) };
        if set_watchdog(0, 0, 0, core::ptr::null_mut()) == 0 {
            con.puts(b"LINUX-BOOT: watchdog disabled\r\n");
        }
    }

    const IMAGE_PATHS: &[&[u8]] = &[b"\\EFI\\arm64\\Image", b"\\Image"];
    const DTB_PATHS: &[&[u8]] = &[b"\\EFI\\arm64\\phoenix.dtb", b"\\EFI\\arm64\\linux.dtb", b"\\linux.dtb"];
    const INITRD_PATHS: &[&[u8]] = &[
        b"\\EFI\\arm64\\initramfs.cpio.gz",
        b"\\initramfs.cpio.gz",
    ];

    fn read_first(
        con: &Con,
        root: *mut File,
        bs: &BootServices,
        paths: &[&[u8]],
    ) -> Option<&'static mut [u8]> {
        for path in paths {
            con.puts(b"linux read ");
            con.puts(path);
            con.puts(b"\r\n");
            if let Some(bytes) = unsafe { read_file(con, root, bs, path) } {
                return Some(bytes);
            }
        }
        None
    }

    con.puts(b"LINUX-BOOT probe\r\n");
    let Some(fs) = (unsafe { locate_simple_fs(con, bs) }) else {
        return 1;
    };
    let Some(root) = (unsafe { open_volume(fs) }) else {
        return 1;
    };

    let Some(image) = read_first(con, root, bs, IMAGE_PATHS) else {
        con.puts(b"LINUX-BOOT: no Image; using rEFInd\r\n");
        return 1;
    };
    let Some(dtb) = read_first(con, root, bs, DTB_PATHS) else {
        con.puts(b"LINUX-BOOT: no DTB; using rEFInd\r\n");
        return 1;
    };
    let initramfs = read_first(con, root, bs, INITRD_PATHS);

    let dtb_patched = match patch_chain_bootargs(dtb) {
        Some(patched) => {
            con.puts(b"LINUX-BOOT bootargs: ");
            con.puts(CHAIN_BOOTARGS);
            con.puts(b"\r\n");
            patched
        }
        None => dtb.to_vec(),
    };
    let dtb = &dtb_patched[..];
    let initramfs = initramfs.map(|bytes| &*bytes as &[u8]);
    let boot = match linux::load_linux_image_detailed(image, dtb, initramfs) {
        Ok(b) => b,
        Err(e) => {
            con.puts(b"LINUX-BOOT: ");
            con.puts(e.as_str().as_bytes());
            con.puts(b"; using rEFInd\r\n");
            return 1;
        }
    };
    con.puts(b"LINUX entry=");
    con.hex(boot.entry, 16);
    con.puts(b" dtb=");
    con.hex(boot.dtb, 16);
    con.puts(b" ram=");
    con.hex(boot.ram_base, 16);
    con.puts(b"+");
    con.hex(boot.ram_size as u64, 16);
    con.puts(b"\r\n");

    let Some((code_base, code_bytes)) =
        allocate_code_window(bs, CODE_WINDOW_PAGES, Some((boot.ram_base, boot.ram_size)))
    else {
        con.puts(b"LINUX-BOOT: code allocation outside guest RAM failed\r\n");
        return 1;
    };
    if !linux_handoff_valid(&boot, code_base, code_bytes) {
        con.puts(b"LINUX-BOOT: invalid handoff state\r\n");
        return HANDOFF_FAIL as Status;
    }
    log_linux_handoff(con, &boot, code_base, code_bytes);
    unsafe { uefi_alloc::init(bs) };
    let status = linux::run_linux_image(con, &boot, code_base as usize, code_bytes, tsc_hz);
    linux_no_return(status)
}

/// The Linux handoff must never return to firmware: our PML4 is loaded and
/// firmware's ConOut/UEFI pointers are no longer valid. Halt if that happens.
#[cfg(all(target_os = "uefi", feature = "linux-boot"))]
fn linux_no_return(status: u64) -> ! {
    crate::thunks::slog(b"LINUX handoff returned status=0x");
    crate::thunks::slog_u64(status);
    crate::thunks::slog(b" halting\n");
    loop {
        unsafe { core::arch::asm!("cli", "hlt", options(nostack)); }
    }
}

const MIDR_CORTEX_A57: u64 = 0x411F_D070;
const SENTINEL_PC: u64 = 0x0000_7FFF_FFFF_0000;

#[cfg(target_os = "uefi")]
fn run_machine(
    con: &Con,
    tables: &mut thunks::GuestTables,
    entry: u64,
    _code_base: usize,
    _code_bytes: usize,
    _tsc_hz: u64,
) -> u64 {
    let rec = thunks::Loaded { handle: 0, base: entry, size: 0, entry: 0 };
    unsafe { run_image(con, tables, rec) }
}

#[cfg(target_os = "uefi")]
fn start_image_cb(tables: &mut thunks::GuestTables, rec: thunks::Loaded) -> u64 {
    let con = host::con();
    #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
    {
        con.puts(b"CHAIN child entry=");
        con.hex(rec.base, 16);
        con.puts(b" sp=");
        con.hex(tables.sp, 16);
        con.puts(b" code=");
        con.hex(tables.code_base as u64, 16);
        con.puts(b"\r\n");
    }
    unsafe { run_image(&con, tables, rec) }
}

/// Direct Linux handoff from rEFInd's StartImage on the staged vmlinuz handle.
/// The EFI stub is never executed; the proven raw-Image path boots instead.
#[cfg(all(target_os = "uefi", feature = "linux-boot"))]
fn linux_boot_cb(tables: &mut thunks::GuestTables) -> u64 {
    let con = host::con();
    // Original vmlinuz-virt EFI-stub path. Disabled by default: the proven
    // path is the raw Image handoff below, now with synthetic UEFI tables.
    #[cfg(feature = "efi-stub-boot")]
    let kh = thunks::staged_kernel_handle();
    #[cfg(feature = "efi-stub-boot")]
    if kh != 0 {
        if let Some(rec) = thunks::loaded_by_handle(kh) {
            con.puts(b"LINUX chain: executing original EFI stub\r\n");
            if !unsafe { thunks::reserve_stub_guest_ram(tables) } {
                con.puts(b"LINUX chain: guest RAM reservation failed\r\n");
                return HANDOFF_FAIL;
            }
            linux::install_efi_tables_for_stub();
            thunks::reset_lf2_for_stub();
            thunks::reset_stub_allocator();
            thunks::restore_stub_load_options();
            thunks::set_stub_active();
            let status = start_image_cb(tables, rec);
            thunks::clear_stub_active();
            return status;
        }
    }
    let image = match thunks::staged_linux_image() {
        Some(bytes) => bytes,
        None => {
            con.puts(b"LINUX chain: no staged Image\r\n");
            return 0x8000_0000_0000_0002;
        }
    };
    let (dtb, initrd) = match thunks::staged_linux_files() {
        Some(files) => files,
        None => {
            con.puts(b"LINUX chain: no staged dtb/initrd\r\n");
            return 0x8000_0000_0000_0002;
        }
    };
    // A single emulated PE plus no PSCI CPU_ON makes secondary CPU startup
    // deadlock on a spinlock. Force UP boot and make printk synchronous on
    // the emulated PL011, without touching the ESP file. An unterminated or
    // too-short bootargs string is left alone so DTB tokens stay intact.
    let dtb_patched = match patch_chain_bootargs(dtb) {
        Some(patched) => {
            con.puts(b"LINUX chain bootargs: ");
            con.puts(CHAIN_BOOTARGS);
            con.puts(b"\r\n");
            patched
        }
        None => dtb.to_vec(),
    };
    let dtb = &dtb_patched[..];
    let boot = match linux::load_linux_image_detailed(image, dtb, Some(initrd)) {
        Ok(boot) => boot,
        Err(error) => {
            con.puts(b"LINUX chain image reject: ");
            con.puts(error.as_str().as_bytes());
            con.puts(b"\r\n");
            return HANDOFF_FAIL;
        }
    };
    if !linux_handoff_valid(&boot, tables.code_base as u64, tables.code_bytes) {
        con.puts(b"LINUX chain: invalid handoff state\r\n");
        return HANDOFF_FAIL;
    }
    log_linux_handoff(&con, &boot, tables.code_base as u64, tables.code_bytes);
    con.puts(b"LINUX chain direct handoff\r\n");
    // Firmware pools must not be touched after the handoff loads our CR3.
    unsafe { crate::uefi_alloc::activate_post_ebs() };
    let st = crate::uefi_alloc::post_ebs_state();
    crate::thunks::slog(b"POST-EBS-STATE active=0x");
    crate::thunks::slog_u64(st.0);
    crate::thunks::slog(b" base=0x");
    crate::thunks::slog_u64(st.1);
    crate::thunks::slog(b" end=0x");
    crate::thunks::slog_u64(st.3);
    crate::thunks::slog(b"\n");
    let status = linux::run_linux_image(
        &con,
        &boot,
        tables.code_base,
        tables.code_bytes,
        tables.tsc_hz,
    );
    linux_no_return(status)
}

/// Bounded, verbose run loop used only by `--features diag`. The default
/// path keeps its unlimited `Machine::run(0)` loop below.
#[cfg(all(target_os = "uefi", feature = "diag", not(feature = "linux-boot")))]
unsafe fn diag_machine_loop<H, D>(
    con: &Con,
    machine: &mut stela_engine::machine::Machine<H, D>,
    tables: &mut thunks::GuestTables,
) -> u64
where
    H: stela_engine::machine::Host,
    D: stela_engine::machine::Devices,
{
    use stela_engine::machine::Stop;

    con.puts(b"DIAG-START pc=0x");
    con.hex(machine.cpu.pc, 16);
    con.puts(b" x0=0x");
    con.hex(machine.cpu.state.x[0], 16);
    con.puts(b"\r\n");

    let mut iter = 0u64;
    let mut stalls = 0u64;
    loop {
        let stop = machine.run(100_000);
        iter += 1;
        let show = iter <= 20 || iter % 10 == 0;
        if show {
            con.puts(b"DIAG-HB iter=");
            con.u64dec(iter);
            con.puts(b" pc=0x");
            con.hex(machine.cpu.pc, 16);
            con.puts(b" x0=0x");
            con.hex(machine.cpu.state.x[0], 16);
            con.puts(b" sp=0x");
            con.hex(machine.cpu.state.sp, 16);
            con.puts(b" flags=");
            con.hex(machine.cpu.pstate.daif as u64, 2);
            con.puts(b"\r\n");
        }
        match stop {
            Stop::Budget => {
                stalls = 0;
                continue;
            }
            Stop::Idle | Stop::Waiting => {
                let label: &[u8] = if matches!(stop, Stop::Idle) { b"Idle" } else { b"Waiting" };
                stalls += 1;
                // An idle guest that never becomes runnable is a hang, not a
                // reason to spin forever inside the diagnostic loop.
                if stalls >= DIAG_MAX_STALLS {
                    con.puts(b"DIAG-STALL ");
                    con.puts(label);
                    con.puts(b" pc=0x");
                    con.hex(machine.cpu.pc, 16);
                    con.puts(b"\r\n");
                    return diag_loop_finish(con, HANDOFF_FAIL);
                }
                if stalls == 1 {
                    con.puts(b"DIAG-HALT ");
                    con.puts(label);
                    con.puts(b" pc=0x");
                    con.hex(machine.cpu.pc, 16);
                    con.puts(b"\r\n");
                }
                continue;
            }
            Stop::Breakpoint(pc) if pc == SENTINEL_PC => {
                con.puts(b"MACHINE DONE\r\n");
                return diag_loop_finish(con, 0);
            }
            Stop::Breakpoint(pc) => {
                stalls = 0;
                let word = *(pc as *const u32);
                let imm = ((word >> 5) & 0xffff) as u16;
                let sp = machine.cpu.state.sp as *const u64;
                thunks::set_stack_args(unsafe { *sp }, unsafe { *sp.add(1) });
                let args = [
                    machine.cpu.state.x[0], machine.cpu.state.x[1],
                    machine.cpu.state.x[2], machine.cpu.state.x[3],
                    machine.cpu.state.x[4], machine.cpu.state.x[5],
                    machine.cpu.state.x[6], machine.cpu.state.x[7],
                ];
                let ret = thunks::svc_dispatch(tables, imm, &args);
                machine.cpu.state.x[0] = ret;
                machine.cpu.pc = pc + 4;
            }
            other => {
                let label: &[u8] = match other {
                    Stop::Idle => b"Idle",
                    Stop::Waiting => b"Waiting",
                    Stop::Reset(_) => b"Reset",
                    Stop::Unsupported(_) => b"Unsupported",
                    Stop::NativeFailure(_) => b"NativeFailure",
                    Stop::DeviceRead(_) => b"DeviceRead",
                    Stop::DeviceWrite(_) => b"DeviceWrite",
                    Stop::Breakpoint(_) => b"Breakpoint",
                    Stop::Budget => b"Budget",
                };
                con.puts(b"MACHINE STOP ");
                con.puts(label);
                con.puts(b" pc=0x");
                con.hex(machine.cpu.pc, 16);
                con.puts(b"\r\nDUMP pc=0x");
                con.hex(machine.cpu.pc, 16);
                con.puts(b" x0=0x");
                con.hex(machine.cpu.state.x[0], 16);
                con.puts(b" sp=0x");
                con.hex(machine.cpu.state.sp, 16);
                con.puts(b"\r\n");
                return diag_loop_finish(con, HANDOFF_FAIL);
            }
        }
    }
}

#[cfg(all(target_os = "uefi", feature = "diag", not(feature = "linux-boot")))]
fn diag_loop_finish(con: &Con, status: u64) -> u64 {
    host::diag_finish(con);
    unsafe { host::restore_diag_idt() };
    status
}

#[cfg(target_os = "uefi")]
unsafe fn run_image(
    con: &Con,
    tables: &mut thunks::GuestTables,
    rec: thunks::Loaded,
) -> u64 {
    use stela_compiler::TargetCpu;
    use stela_contracts::Chip;
    use stela_engine::machine::exception::Pstate;
    use stela_engine::machine::identification::{self, Speculation};
    use stela_engine::machine::registers::encodings::{Encoding, ID_AA64MMFR0_EL1, MIDR_EL1};
    use stela_engine::machine::{Cpu, CpuProfile, Machine, NoDevices, Stop};

    let entry = rec.base;
    con.puts(b"MACHINE start entry=");
    con.hex(entry, 16);
    con.puts(b"\r\n");

    let chip = Chip::DEFAULT;
    let target = TargetCpu::Baseline;
    let mut fixed = identification::derive(chip, target, true, Speculation::NONE);
    // identification::derive is authoritative for feature registers; only the
    // nameplate MIDR is overridden here.
    let mut midr = false;
    for row in fixed.iter_mut() {
        if row.0 == MIDR_EL1 { row.1 = MIDR_CORTEX_A57; midr = true; }
        if row.0 == ID_AA64MMFR0_EL1 { row.1 &= !(0xfu64 << 20); } // TGRan16 -> 4 KiB
    }
    if !midr { fixed.push((MIDR_EL1, MIDR_CORTEX_A57)); }
    let profile = CpuProfile {
        name: "uefi-smoke",
        chip,
        counter_frequency: 24_000_000,
        fixed,
        processors: alloc::vec::Vec::new(),
    };

    let mut cpu = Cpu::of(chip, entry, Pstate::reset(2));
    cpu.state.x[0] = rec.handle;
    cpu.state.x[1] = &tables.system as *const _ as u64;
    cpu.state.x[30] = SENTINEL_PC;
    cpu.state.sp = tables.sp;

    host::set_con(con);
    let host = host::UefiHost::new(tables.code_base, tables.code_bytes, tables.tsc_hz);
    con.puts(b"MACHINE new\r\n");
    let mut machine = Machine::new(cpu, host, NoDevices, profile, target);
    let cpu_ptr: *const Cpu = &machine.cpu;
    machine.host.cpu = cpu_ptr;

    let arena = core::ptr::addr_of!(GUEST_ARENA) as u64;
    let mut pending: alloc::vec::Vec<u64> = (0..thunks::MAX_SLOTS)
        .map(|i| arena + i as u64 * 8)
        .collect();
    pending.push(SENTINEL_PC);
    machine.set_breakpoints(&pending);

    #[cfg(all(feature = "diag", not(feature = "linux-boot")))]
    unsafe { host::install_diag_idt() };
    #[cfg(all(feature = "diag", not(feature = "linux-boot")))]
    return diag_machine_loop(con, &mut machine, tables);

    #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
    let mut chain_iter = 0u64;
    #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
    let mut last_svc = thunks::svc_count();

    loop {
        #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
        let stop = machine.run(0);
        #[cfg(not(feature = "linux-boot"))]
        let stop = machine.run(0);
        #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
        {
            chain_iter += 1;
            let now = thunks::svc_count();
            if chain_iter % 100 == 0 && now == last_svc {
                thunks::slog(b"CHAIN PC ");
                thunks::slog_u64(machine.cpu.pc);
                thunks::slog(b"\n");
            }
            last_svc = now;
        }
        match stop {
            Stop::Budget => continue,
            Stop::Breakpoint(pc) if pc == SENTINEL_PC => {
                con.puts(b"MACHINE DONE\r\n");
                #[cfg(feature = "diag")]
                {
                    host::diag_finish(con);
                    unsafe { host::restore_diag_idt() };
                }
                return 0;
            }
            Stop::Breakpoint(pc) => {
                let word = *(pc as *const u32);
                let imm = ((word >> 5) & 0xffff) as u16;
                let sp = machine.cpu.state.sp as *const u64;
                thunks::set_stack_args(unsafe { *sp }, unsafe { *sp.add(1) });
                let args = [
                    machine.cpu.state.x[0], machine.cpu.state.x[1],
                    machine.cpu.state.x[2], machine.cpu.state.x[3],
                    machine.cpu.state.x[4], machine.cpu.state.x[5],
                    machine.cpu.state.x[6], machine.cpu.state.x[7],
                ];
                let ret = thunks::svc_dispatch(tables, imm, &args);
                #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
                if thunks::deferred_linux_boot() {
                    thunks::slog(b"CHAIN unwind rEFInd Machine\n");
                    return 0;
                }
                machine.cpu.state.x[0] = ret;
                machine.cpu.pc = pc + 4; // the RET in the thunk
            }
            other => {
                let label: &[u8] = match other {
                    Stop::Budget => b"Budget",
                    Stop::Idle => b"Idle",
                    Stop::Waiting => b"Waiting",
                    Stop::Reset(_) => b"Reset",
                    Stop::Unsupported(_) => b"Unsupported",
                    Stop::NativeFailure(_) => b"NativeFailure",
                    Stop::DeviceRead(_) => b"DeviceRead",
                    Stop::DeviceWrite(_) => b"DeviceWrite",
                    Stop::Breakpoint(_) => b"Breakpoint",
                };
                con.puts(b"MACHINE STOP ");
                con.puts(label);
                con.puts(b" pc=");
                con.hex(machine.cpu.pc, 16);
                con.puts(b"\r\n");
                #[cfg(feature = "diag")]
                {
                    con.puts(b"DUMP pc=");
                    con.hex(machine.cpu.pc, 16);
                    con.puts(b" x0=");
                    con.hex(machine.cpu.state.x[0], 16);
                    con.puts(b" sp=");
                    con.hex(machine.cpu.state.sp, 16);
                    con.puts(b"\r\n");
                    host::diag_finish(con);
                    unsafe { host::restore_diag_idt() };
                }
                return 0x8000_0000_0000_0002;
            }
        }
    }
    con.puts(b"MACHINE budget exhausted\r\n");
    #[cfg(feature = "diag")]
    {
        host::diag_finish(con);
        unsafe { host::restore_diag_idt() };
    }
    0x8000_0000_0000_0002
}

unsafe fn locate_simple_fs(con: &Con, bs: &BootServices) -> Option<*mut SimpleFs> {
    con.puts(b"LocateProtocol ptr ");
    con.hex(bs.slot(38) as u64, 16);
    con.puts(b"\r\n");
    let f: LocateProtocolFn = core::mem::transmute::<usize, LocateProtocolFn>(bs.slot(38));
    let mut iface: *mut core::ffi::c_void = core::ptr::null_mut();
    let status = f(&SIMPLE_FILE_SYSTEM, core::ptr::null_mut(), &mut iface);
    con.puts(b"LocateProtocol status ");
    con.hex(status as u64, 16);
    con.puts(b" iface ");
    con.hex(iface as u64, 16);
    con.puts(b"\r\n");
    if status == SUCCESS && !iface.is_null() {
        Some(iface.cast::<SimpleFs>())
    } else {
        None
    }
}

unsafe fn open_volume(fs: *mut SimpleFs) -> Option<*mut File> {
    let mut root: *mut File = core::ptr::null_mut();
    let status = ((*fs).open_volume)(fs, &mut root);
    if status == SUCCESS && !root.is_null() {
        Some(root)
    } else {
        None
    }
}

unsafe fn read_file(con: &Con, root: *mut File, bs: &BootServices, path: &[u8]) -> Option<&'static mut [u8]> {
    let mut file: *mut File = core::ptr::null_mut();
    let path = efi::path16(path);
    let st = ((*root).open)(root, &mut file, path.as_ptr(), FILE_MODE_READ, 0);
    con.puts(b"File->Open status ");
    con.hex(st as u64, 16);
    con.puts(b" handle ");
    con.hex(file as u64, 16);
    con.puts(b"\r\n");
    if st != SUCCESS || file.is_null() {
        return None;
    }
    let mut info = [0u8; 256];
    let mut info_len = info.len();
    let st = ((*file).get_info)(file, &FILE_INFO, &mut info_len, info.as_mut_ptr().cast());
    con.puts(b"File->GetInfo status ");
    con.hex(st as u64, 16);
    con.puts(b" len ");
    con.u64dec(info_len as u64);
    con.puts(b"\r\n");
    if st != SUCCESS || info_len < 16 {
        ((*file).close)(file);
        return None;
    }
    let size = u64::from_le_bytes(info[8..16].try_into().ok()?) as usize;
    con.puts(b"file size ");
    con.u64dec(size as u64);
    con.puts(b"\r\n");
    if size == 0 {
        ((*file).close)(file);
        return None;
    }
    let alloc: AllocatePoolFn =
        core::mem::transmute::<usize, AllocatePoolFn>(bs.slot(6));
    let mut buf: *mut core::ffi::c_void = core::ptr::null_mut();
    let st = alloc(EFI_LOADER_DATA, size, &mut buf);
    con.puts(b"AllocatePool status ");
    con.hex(st as u64, 16);
    con.puts(b" buf ");
    con.hex(buf as u64, 16);
    con.puts(b"\r\n");
    if st != SUCCESS || buf.is_null() {
        ((*file).close)(file);
        return None;
    }
    let mut done = size;
    let status = ((*file).read)(file, &mut done, buf.cast::<u8>());
    con.puts(b"File->Read status ");
    con.hex(status as u64, 16);
    con.puts(b" done ");
    con.u64dec(done as u64);
    con.puts(b"\r\n");
    ((*file).close)(file);
    if status != SUCCESS || done == 0 {
        return None;
    }
    Some(core::slice::from_raw_parts_mut(buf.cast::<u8>(), done))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thunk_encodes_slot_in_svc_immediate() {
        assert_eq!(thunks::thunk_bytes(1)[..4], [0x21, 0x00, 0x00, 0xd4]);
        assert_eq!(thunks::slot_from_svc(1), Some(1));
        assert_eq!(thunks::slot_from_svc(44), Some(44));
        assert_eq!(thunks::slot_from_svc(0), None);
    }

    #[test]
    fn half_open_ranges_reject_wrap_and_touching_edges() {
        assert!(ranges_overlap(0x1000, 0x100, 0x10f0, 0x10));
        assert!(!ranges_overlap(0x1000, 0x100, 0x1100, 0x10));
        assert!(!ranges_overlap(0x1000, 0x100, 0x1100, 0));
        assert!(!ranges_overlap(0x1000, 0x100, 0x1100, 1));
        assert!(ranges_overlap(u64::MAX - 0x10, 0x40, 0, 0x20));
        assert!(range_contains(0x1000, 0x2000, 0x1800, 0x800));
        assert!(!range_contains(0x1000, 0x2000, 0x1800, 0x801));
        assert!(!range_contains(0x1000, 0x2000, 0x1000, 0));
    }

    #[test]
    fn pinned_code_bases_are_checked_against_guest_ram() {
        let code_bytes = (CODE_WINDOW_PAGES * 4096) as u64;
        let guest = (0x4000_0000u64, 0x4000_0000usize);
        assert!(ranges_overlap(0x7000_0000, code_bytes, guest.0, guest.1 as u64));
        assert!(!ranges_overlap(0x8000_0000, code_bytes, guest.0, guest.1 as u64));
        assert!(!ranges_overlap(CODE_WINDOW_BASES[0], code_bytes, 0x4000_0000, 0x1000_0000));
    }

    #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
    fn sample_boot() -> linux::LinuxBoot {
        linux::LinuxBoot {
            entry: 0x4000_0000,
            dtb: 0x4100_0000,
            initramfs: None,
            ram_base: 0x4000_0000,
            ram_size: 0x1000_0000,
        }
    }

    #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
    #[test]
    fn linux_entry_state_matches_boot_protocol() {
        let boot = sample_boot();
        let state = linux_entry_state(&boot);
        assert_eq!(state.x0, boot.dtb);
        assert_eq!((state.x1, state.x2, state.x3, state.x30), (0, 0, 0, 0));
        assert_eq!(state.daif, 0);
        assert_eq!(state.tpidr, 0);
        assert!(linux_handoff_valid(&boot, 0x7000_0000, CODE_WINDOW_PAGES * 4096));
    }

    #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
    #[test]
    fn handoff_rejects_bad_dtb_entry_and_code_window() {
        let mut boot = sample_boot();
        boot.dtb = 0x3000_0000;
        assert!(!linux_handoff_valid(&boot, 0x7000_0000, CODE_WINDOW_PAGES * 4096));

        let mut boot = sample_boot();
        boot.entry = 0x5000_0000;
        assert!(!linux_handoff_valid(&boot, 0x7000_0000, CODE_WINDOW_PAGES * 4096));

        let mut boot = sample_boot();
        boot.dtb = 0x4100_0004;
        assert!(!linux_handoff_valid(&boot, 0x7000_0000, CODE_WINDOW_PAGES * 4096));

        let boot = sample_boot();
        assert!(!linux_handoff_valid(&boot, 0x4100_0000, 4096));
        assert!(!linux_handoff_valid(&boot, 0x7000_0000, usize::MAX));
    }

    #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
    #[test]
    fn bootargs_patch_stays_inside_the_original_string() {
        let mut dtb =
            b"console=ttyS0,115200 loglevel=8 nosmp initcall_debug extra=1234\0".to_vec();
        let tail = [0xde, 0xad, 0xbe, 0xef];
        dtb.extend_from_slice(&tail);
        let patched = patch_chain_bootargs(&dtb).unwrap();
        assert_eq!(&patched[..CHAIN_BOOTARGS.len()], CHAIN_BOOTARGS);
        assert_eq!(patched[CHAIN_BOOTARGS.len()], 0);
        assert_eq!(&patched[dtb.len() - tail.len()..], &tail);
    }

    #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
    #[test]
    fn bootargs_patch_rejects_unterminated_or_oversized_strings() {
        let unterminated = b"console=ttyS0 earlyprintk".to_vec();
        assert!(patch_chain_bootargs(&unterminated).is_none());

        let mut short = b"x=\0".to_vec();
        short.splice(0..2, b"console=".iter().copied());
        assert!(patch_chain_bootargs(&short).is_none());

        let long = [b'c'; CHAIN_BOOTARGS_MAX + 16];
        let mut dtb = b"console=".to_vec();
        dtb.extend_from_slice(&long);
        dtb.push(0);
        assert!(patch_chain_bootargs(&dtb).is_none());

        assert!(patch_chain_bootargs(b"nonsense\0").is_none());
    }
}
