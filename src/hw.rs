//! Real-hardware support skeleton, compiled only with `hw-real`.
//!
//! First slice: take the PC away from UEFI in the order Stela's own host boot
//! uses. Nothing here is reached by the default boot path. There is no
//! allocator and no UEFI call after `ExitBootServices`.
//!
//! Reality check (do not reintroduce the old plan):
//! - Stela has no GICD/GICR/ITS model. `vgic.rs` is only the virtual CPU
//!   interface, so there is no virtual ITS to route MSI to. No code here
//!   pretends one exists.
//! - Stela has no xHCI passthrough to guest Linux. The only xHCI work is the
//!   firmware legacy handoff on the host side (`usb_legacy::take`).
//! - The guest interrupt controller is Apple AIC; the host x86 interrupt
//!   controllers here are LAPIC/IOAPIC only.

use crate::efi::{BootServices, Handle, Status, SUCCESS};
use core::arch::{asm, x86_64::__cpuid};
use core::ffi::c_void;

const DEVICE_CAPACITY: usize = 64;
const RSDP_SIGNATURE: &[u8; 8] = b"RSD PTR ";

const PCI_COMMAND: usize = 0x04;
const PCI_HEADER_TYPE: usize = 0x0e;
const PCI_CLASS_CODE: usize = 0x08;
const PCI_BAR0: usize = 0x10;
const COMMAND_MEMORY_SPACE: u16 = 0x0004;
const COMMAND_BUS_MASTER: u16 = 0x0010;
const BAR_TYPE_MASK: u32 = 0x0000_0006;
const BAR_TYPE_64BIT: u32 = 0x0000_0004;

// UEFI Boot Services slots (1-based, see efi.rs).
const GET_MEMORY_MAP_SLOT: usize = 5;
const EXIT_BOOT_SERVICES_SLOT: usize = 27;
const EBS_ATTEMPTS: usize = 4;
const EFI_BUFFER_TOO_SMALL: Status = 0x8000_0000_0000_0005;

// Control-register bits.
const CR0_MP: u64 = 1 << 1;
const CR0_EM: u64 = 1 << 2;
const CR0_TS: u64 = 1 << 3;
const CR0_NE: u64 = 1 << 5;
const CR0_WP: u64 = 1 << 16;
const CR4_PAE: u64 = 1 << 5;
const CR4_MCE: u64 = 1 << 6;
const CR4_PGE: u64 = 1 << 7;
const CR4_OSFXSR: u64 = 1 << 9;
const CR4_OSXMMEXCPT: u64 = 1 << 10;
const CR4_LA57: u64 = 1 << 12;
const CR4_PCID: u64 = 1 << 17;
const EFER_NX: u64 = 1 << 11;
const MSR_EFER: u32 = 0xc000_0080;
const MSR_PAT: u32 = 0x277;
const MSR_APIC_BASE: u32 = 0x1b;
const APIC_X2APIC: u64 = 1 << 10;
const APIC_ENABLED: u64 = 1 << 11;
const CPUID_X2APIC: u32 = 1 << 21;

// Page-table bits.
const PT_PRESENT: u64 = 1;
const PT_WRITABLE: u64 = 1 << 1;
const PT_LARGE: u64 = 1 << 7;
const PT_NX: u64 = 1 << 63;

// xHCI USB Legacy Support capability (xHCI 7.1).
const XHCI_HCCPARAMS1: usize = 0x10;
const XHCI_LEGACY_CAP: u32 = 1;
const BIOS_OWNED: u32 = 1 << 16;
const OS_OWNED: u32 = 1 << 24;
const LEGACY_DISABLE_SMI: u32 = (0x7 << 1) + (0xff << 5) + (0x7 << 17);
const LEGACY_SMI_EVENTS: u32 = 0x7 << 29;
const CAPABILITY_LIMIT: usize = 256;
const HANDOFF_POLLS: u32 = 1_000_000;

const CLASS_XHCI: u32 = 0x0c0330;
const CLASS_IOMMU: u32 = 0x080600;
const MADT_CAPACITY: usize = 512;
const BUS_LIMIT_CAP: u8 = 32;

type GetMemoryMapFn = extern "efiapi" fn(
    *mut usize,
    *mut c_void,
    *mut usize,
    *mut usize,
    *mut u32,
) -> Status;
type ExitBootServicesFn = extern "efiapi" fn(Handle, usize) -> Status;

/// Raw Boot Services pointer handed in by the `hw-real` entry in `main.rs`.
/// Stored here so no UEFI call is routed through the global allocator.
static mut BOOT_SERVICES: *mut BootServices = core::ptr::null_mut();

/// Pre-EBS snapshots. Firmware memory may be reclaimed after the exit, so
/// every table the host needs later is copied into image-owned statics.
static mut RSDP_SNAPSHOT: [u8; 36] = [0; 36];
static mut MADT_SNAPSHOT: [u8; MADT_CAPACITY] = [0; MADT_CAPACITY];
static mut MADT_LEN: usize = 0;
static mut ECAM_BASE: u64 = 0;
static mut ECAM_BUS_LIMIT: u8 = 0;
static mut XHCI_MMIO: u64 = 0;
static mut XHCI_LEGACY_OFFSET: usize = 0;
static mut ALLOWED_BDFS: [u32; DEVICE_CAPACITY] = [0; DEVICE_CAPACITY];
static mut ALLOWED_COUNT: usize = 0;
static mut APIC_X2: bool = false;

/// One enumerated PCI function. Fields mirror the config-space header.
#[derive(Clone, Copy, Debug, Default)]
pub struct PciDevice {
    bdf: u32,
    vendor: u16,
    device: u16,
    class: u32,
    bars: [u64; 6],
}

impl PciDevice {
    pub const fn new(bdf: u32, vendor: u16, device: u16, class: u32, bars: [u64; 6]) -> Self {
        Self { bdf, vendor, device, class, bars }
    }

    pub const fn bdf(&self) -> u32 {
        self.bdf
    }

    pub const fn vendor(&self) -> u16 {
        self.vendor
    }

    pub const fn device(&self) -> u16 {
        self.device
    }

    /// Class code, subclass and programming interface from config offset 8.
    pub const fn class(&self) -> u32 {
        self.class
    }

    pub const fn bars(&self) -> &[u64; 6] {
        &self.bars
    }
}

/// Fixed-capacity, allocation-free replacement for `heapless::Vec`.
#[derive(Clone, Debug)]
pub struct DeviceArray {
    items: [PciDevice; DEVICE_CAPACITY],
    len: usize,
}

impl DeviceArray {
    pub const fn new() -> Self {
        Self {
            items: [PciDevice::new(0, 0, 0, 0, [0; 6]); DEVICE_CAPACITY],
            len: 0,
        }
    }

    pub const fn capacity() -> usize {
        DEVICE_CAPACITY
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[PciDevice] {
        &self.items[..self.len]
    }

    pub fn iter(&self) -> core::slice::Iter<'_, PciDevice> {
        self.as_slice().iter()
    }

    fn push(&mut self, value: PciDevice) -> bool {
        if self.len == DEVICE_CAPACITY {
            return false;
        }
        self.items[self.len] = value;
        self.len += 1;
        true
    }
}

impl Default for DeviceArray {
    fn default() -> Self {
        Self::new()
    }
}

impl core::ops::Deref for DeviceArray {
    type Target = [PciDevice];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

/// Bus/device/function encoding used by `PciDevice::bdf`.
pub const fn make_bdf(bus: u8, device: u8, function: u8) -> u32 {
    ((bus as u32) << 8) | ((device as u32) << 3) | (function as u32)
}

/// ECAM config-space offset for one PCI function.
pub const fn ecam_offset(bus: u8, device: u8, function: u8) -> u64 {
    ((bus as u64) << 20) | ((device as u64) << 15) | ((function as u64) << 12)
}

#[inline]
unsafe fn load_u8(base: *const u8, offset: usize) -> u8 {
    core::ptr::read_unaligned(base.add(offset))
}

#[inline]
unsafe fn load_u16(base: *const u8, offset: usize) -> u16 {
    u16::from_le(core::ptr::read_unaligned(base.add(offset).cast::<u16>()))
}

#[inline]
unsafe fn load_u32(base: *const u8, offset: usize) -> u32 {
    u32::from_le(core::ptr::read_unaligned(base.add(offset).cast::<u32>()))
}

#[inline]
unsafe fn load_u64(base: *const u8, offset: usize) -> u64 {
    u64::from_le(core::ptr::read_unaligned(base.add(offset).cast::<u64>()))
}

#[inline]
unsafe fn load_signature<const N: usize>(base: *const u8) -> [u8; N] {
    core::ptr::read_unaligned(base.cast::<[u8; N]>())
}

/// ACPI checksum: all `len` bytes, including the checksum byte, sum to zero.
unsafe fn checksum_ok(base: *const u8, len: usize) -> bool {
    let mut sum = 0u8;
    for i in 0..len {
        sum = sum.wrapping_add(load_u8(base, i));
    }
    sum == 0
}

/// The RSDT/XSDT a valid RSDP points at, plus the entry width.
unsafe fn root_from_rsdp(rsdp: *const u8) -> Option<(*const u8, usize)> {
    if rsdp.is_null() || load_signature::<8>(rsdp) != *RSDP_SIGNATURE {
        return None;
    }
    let revision = load_u8(rsdp, 15);
    let legacy_len = 20usize;
    let rsdp_len = if revision >= 2 { 36usize } else { legacy_len };
    if !checksum_ok(rsdp, legacy_len) || !checksum_ok(rsdp, rsdp_len) {
        return None;
    }
    let (root, width) = if revision >= 2 {
        let xsdt = load_u64(rsdp, 24) as *const u8;
        if !xsdt.is_null() {
            (xsdt, 8usize)
        } else {
            (load_u32(rsdp, 16) as *const u8, 4usize)
        }
    } else {
        (load_u32(rsdp, 16) as *const u8, 4usize)
    };
    if root.is_null() {
        return None;
    }
    let len = load_u32(root, 4) as usize;
    if len < 36 + width || len > 4096 || !checksum_ok(root, len) {
        return None;
    }
    Some((root, width))
}

/// Find a signed, checksummed table in the root table.
unsafe fn find_table(root: *const u8, width: usize, signature: &[u8; 4]) -> Option<(*const u8, usize)> {
    let len = load_u32(root, 4) as usize;
    let entries = (len - 36) / width;
    for i in 0..entries {
        let address = if width == 8 {
            load_u64(root, 36 + i * 8)
        } else {
            load_u32(root, 36 + i * 4) as u64
        };
        if address == 0 {
            continue;
        }
        let table = address as *const u8;
        if load_signature::<4>(table) != *signature {
            continue;
        }
        let table_len = load_u32(table, 4) as usize;
        if table_len >= 36 && table_len <= 4096 && checksum_ok(table, table_len) {
            return Some((table, table_len));
        }
    }
    None
}

/// Walk RSDP -> RSDT/XSDT -> MCFG and return the ECAM base address.
///
/// The pointer must reference a valid RSDP in firmware-provided memory.
pub unsafe fn parse_mcfg(rsdp: *const u8) -> Option<u64> {
    let (root, width) = root_from_rsdp(rsdp)?;
    let (mcfg, len) = find_table(root, width, b"MCFG")?;
    if len < 56 {
        return None;
    }
    let base = load_u64(mcfg, 44);
    (base != 0).then_some(base)
}

/// Raw config-space accessor over ECAM, also used by the unit tests with a
/// fake backing buffer.
#[derive(Clone, Copy)]
struct ConfigSpace {
    base: *mut u8,
}

impl ConfigSpace {
    unsafe fn for_bdf(ecam_base: u64, bdf: u32) -> Self {
        let offset = ecam_offset(
            (bdf >> 8) as u8,
            ((bdf >> 3) & 0x1f) as u8,
            (bdf & 0x07) as u8,
        );
        Self { base: (ecam_base.wrapping_add(offset)) as *mut u8 }
    }

    unsafe fn read_u8(&self, offset: usize) -> u8 {
        load_u8(self.base.cast_const(), offset)
    }

    unsafe fn read_u16(&self, offset: usize) -> u16 {
        load_u16(self.base.cast_const(), offset)
    }

    unsafe fn read_u32(&self, offset: usize) -> u32 {
        load_u32(self.base.cast_const(), offset)
    }

    unsafe fn write_u8(&self, offset: usize, value: u8) {
        core::ptr::write_unaligned(self.base.add(offset), value);
    }

    unsafe fn write_u16(&self, offset: usize, value: u16) {
        core::ptr::write_unaligned(self.base.add(offset).cast::<u16>(), value.to_le());
    }

    unsafe fn write_u32(&self, offset: usize, value: u32) {
        core::ptr::write_unaligned(self.base.add(offset).cast::<u32>(), value.to_le());
    }
}

/// Enumerate buses 0..=`max_bus` through ECAM. Stops at 64 devices.
///
/// Publishes `ecam_base` for `whitelist_and_enable`; call this first.
pub unsafe fn enumerate_ecam(ecam_base: u64, max_bus: u8) -> DeviceArray {
    ECAM_BASE = ecam_base;
    let mut found = DeviceArray::new();
    if ecam_base == 0 {
        return found;
    }

    for bus in 0..=max_bus {
        for device in 0u8..32 {
            for function in 0u8..8 {
                let bdf = make_bdf(bus, device, function);
                let cfg = ConfigSpace::for_bdf(ecam_base, bdf);
                let vendor = cfg.read_u16(0);
                if vendor == 0 || vendor == 0xffff {
                    continue;
                }
                let header = cfg.read_u8(PCI_HEADER_TYPE);
                if function != 0 && header & 0x80 == 0 {
                    continue;
                }

                let device_id = cfg.read_u16(2);
                let class = cfg.read_u32(PCI_CLASS_CODE) & 0x00ff_ffff;
                let mut bars = [0u64; 6];
                let mut slot = 0usize;
                while slot < 6 {
                    let low = cfg.read_u32(PCI_BAR0 + slot * 4);
                    bars[slot] = low as u64;
                    if low & BAR_TYPE_MASK == BAR_TYPE_64BIT && slot + 1 < 6 {
                        let high = cfg.read_u32(PCI_BAR0 + (slot + 1) * 4);
                        bars[slot] |= (high as u64) << 32;
                        bars[slot + 1] = 0;
                        slot += 2;
                    } else {
                        slot += 1;
                    }
                }

                if !found.push(PciDevice::new(bdf, vendor, device_id, class, bars)) {
                    return found;
                }
            }
        }
    }
    found
}

fn is_whitelisted(device: &PciDevice) -> bool {
    let class = device.class & 0x00ff_ffff;
    match device.vendor {
        // Display controllers / 3D controllers from the two dGPU vendors.
        0x1002 | 0x10de => class >> 16 == 0x03,
        // Class-code based: NVMe (01:08:02) and xHCI (0c:03:30).
        _ => class == 0x010802 || class == CLASS_XHCI,
    }
}

/// Record allowed BDFs and set memory-space + bus-master on their command
/// registers. Replaces the previously recorded list. Requires a preceding
/// successful `enumerate_ecam` so the ECAM base is known.
pub unsafe fn whitelist_and_enable(devices: &[PciDevice]) {
    ALLOWED_COUNT = 0;
    let ecam_base = ECAM_BASE;
    for device in devices {
        if !is_whitelisted(device) {
            continue;
        }
        if ALLOWED_COUNT < DEVICE_CAPACITY {
            ALLOWED_BDFS[ALLOWED_COUNT] = device.bdf;
            ALLOWED_COUNT += 1;
        }
        if ecam_base != 0 {
            let cfg = ConfigSpace::for_bdf(ecam_base, device.bdf);
            let command = cfg.read_u16(PCI_COMMAND);
            cfg.write_u16(
                PCI_COMMAND,
                command | COMMAND_MEMORY_SPACE | COMMAND_BUS_MASTER,
            );
        }
    }
}

/// BDFs accepted by the last `whitelist_and_enable` call.
///
/// Caller must ensure no concurrent `whitelist_and_enable` is running.
pub unsafe fn allowed_bdfs() -> &'static [u32] {
    core::slice::from_raw_parts(core::ptr::addr_of!(ALLOWED_BDFS).cast::<u32>(), ALLOWED_COUNT)
}

// ---------------------------------------------------------------------------
// Low-level I/O helpers. All are ring-0 only; none allocates or calls UEFI.
// ---------------------------------------------------------------------------

#[inline]
unsafe fn halt() -> ! {
    loop {
        asm!("cli", "hlt", options(nomem, nostack, preserves_flags));
    }
}

#[inline]
unsafe fn rdmsr(msr: u32) -> u64 {
    let lo: u32;
    let hi: u32;
    asm!("rdmsr", in("ecx") msr, out("eax") lo, out("edx") hi, options(nomem, nostack));
    ((hi as u64) << 32) | lo as u64
}

#[inline]
unsafe fn wrmsr(msr: u32, value: u64) {
    asm!(
        "wrmsr",
        in("ecx") msr,
        in("eax") value as u32,
        in("edx") (value >> 32) as u32,
        options(nomem, nostack),
    );
}

#[inline]
unsafe fn inb(port: u16) -> u8 {
    let value: u8;
    asm!("in al, dx", in("dx") port, out("al") value, options(nomem, nostack));
    value
}

#[inline]
unsafe fn outb(port: u16, value: u8) {
    asm!("out dx, al", in("dx") port, in("al") value, options(nomem, nostack));
}

#[inline]
unsafe fn mmio_read32(base: u64, offset: usize) -> u32 {
    core::ptr::read_volatile((base.wrapping_add(offset as u64)) as *const u32)
}

#[inline]
unsafe fn mmio_write32(base: u64, offset: usize, value: u32) {
    core::ptr::write_volatile((base.wrapping_add(offset as u64)) as *mut u32, value);
}

// ---------------------------------------------------------------------------
// P0: capture firmware state before ExitBootServices.
// ---------------------------------------------------------------------------

/// Hand the raw Boot Services pointer to the hardware module. Called by the
/// `hw-real` entry before any capture or exit; the pointer is used only by
/// `efi_exit_boot_services`, never through the global allocator.
pub unsafe fn set_boot_services(bs: *mut BootServices) {
    BOOT_SERVICES = bs;
}

/// Snapshot RSDP, MCFG bus range, MADT and the xHCI legacy capability into
/// image-owned statics. Safe to call only while UEFI is still running.
///
/// Returns the ECAM base published by MCFG (zero when absent).
pub unsafe fn capture_pre_ebs(rsdp: *const u8) -> u64 {
    ECAM_BASE = 0;
    ECAM_BUS_LIMIT = 0;
    XHCI_MMIO = 0;
    XHCI_LEGACY_OFFSET = 0;
    MADT_LEN = 0;

    let (root, width) = match root_from_rsdp(rsdp) {
        Some(values) => values,
        None => return 0,
    };
    let rsdp_len = if load_u8(rsdp, 15) >= 2 { 36 } else { 20 };
    core::ptr::copy_nonoverlapping(rsdp, RSDP_SNAPSHOT.as_mut_ptr(), rsdp_len);

    if let Some((mcfg, len)) = find_table(root, width, b"MCFG") {
        if len >= 56 {
            let base = load_u64(mcfg, 44);
            if base != 0 {
                ECAM_BASE = base;
                // MCFG allocation entry: base +0, segment +8, start bus +10,
                // end bus +11 (MCFG table offsets 44, 52, 54, 55).
                ECAM_BUS_LIMIT = load_u8(mcfg, 55).min(BUS_LIMIT_CAP);
            }
        }
    }
    if let Some((madt, len)) = find_table(root, width, b"APIC") {
        let copy = len.min(MADT_CAPACITY);
        core::ptr::copy_nonoverlapping(madt, MADT_SNAPSHOT.as_mut_ptr(), copy);
        MADT_LEN = copy;
    }

    capture_xhci_legacy(ECAM_BASE, ECAM_BUS_LIMIT);
    ECAM_BASE
}

/// Find the first xHCI function through ECAM and remember its MMIO base and
/// USB Legacy Support capability offset for the post-EBS handoff.
unsafe fn capture_xhci_legacy(ecam: u64, max_bus: u8) {
    if ecam == 0 {
        return;
    }
    let devices = enumerate_ecam(ecam, max_bus.min(BUS_LIMIT_CAP));
    for device in devices.iter() {
        if device.class() != CLASS_XHCI {
            continue;
        }
        let bar = device.bars()[0];
        if bar & 1 != 0 {
            continue; // I/O BAR, not an MMIO register window.
        }
        let mmio = bar & !0xfffu64;
        if let Some(offset) = find_legacy_capability(mmio) {
            XHCI_MMIO = mmio;
            XHCI_LEGACY_OFFSET = offset;
            return;
        }
    }
}

/// Walk the xHCI extended capability list for the Legacy Support capability.
unsafe fn find_legacy_capability(mmio: u64) -> Option<usize> {
    let hccparams1 = mmio_read32(mmio, XHCI_HCCPARAMS1);
    if hccparams1 == u32::MAX {
        return None;
    }
    let mut offset = ((hccparams1 >> 16) as usize) * 4;
    for _ in 0..CAPABILITY_LIMIT {
        if offset == 0 || offset.checked_add(8)? > 0x10000 {
            return None;
        }
        let header = mmio_read32(mmio, offset);
        if header == u32::MAX {
            return None;
        }
        if header & 0xff == XHCI_LEGACY_CAP {
            return Some(offset);
        }
        let next = ((header >> 8) & 0xff) as usize;
        if next == 0 {
            return None;
        }
        offset = offset.checked_add(next * 4)?;
    }
    None
}

// ---------------------------------------------------------------------------
// EBS gate: real raw Boot Services calls with final-map retry.
// ---------------------------------------------------------------------------

/// End boot services through the raw Boot Services pointer. Each try reads a
/// fresh final memory map into the same fixed buffer, as Linux's EFI stub does.
/// Returns `false` only when the firmware refused every try; `take_over` then
/// stops rather than returning to a firmware table that may already be gone.
pub unsafe fn efi_exit_boot_services(
    bs: *mut BootServices,
    image_handle: usize,
    final_map_buf: &mut [u8],
) -> bool {
    if bs.is_null() {
        return false;
    }
    let table = &*bs;
    let get_map = table.slot(GET_MEMORY_MAP_SLOT);
    let exit = table.slot(EXIT_BOOT_SERVICES_SLOT);
    if get_map == 0 || exit == 0 {
        return false;
    }
    let get_map: GetMemoryMapFn = core::mem::transmute::<usize, GetMemoryMapFn>(get_map);
    let exit: ExitBootServicesFn = core::mem::transmute::<usize, ExitBootServicesFn>(exit);

    for _ in 0..EBS_ATTEMPTS {
        let mut map_size = final_map_buf.len();
        let mut map_key = 0usize;
        let mut descriptor_size = 0usize;
        let mut descriptor_version = 0u32;
        let status = get_map(
            &mut map_size,
            final_map_buf.as_mut_ptr().cast::<c_void>(),
            &mut map_key,
            &mut descriptor_size,
            &mut descriptor_version,
        );
        if status != SUCCESS {
            if status == EFI_BUFFER_TOO_SMALL {
                continue; // fixed buffer cannot grow; retry as the spec allows
            }
            return false;
        }
        if map_size > final_map_buf.len()
            || descriptor_size < 16
            || map_size % descriptor_size != 0
        {
            return false;
        }
        if exit(image_handle as Handle, map_key) == SUCCESS {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Interrupt tables and the fatal handlers used between EBS and the full GDT.
// ---------------------------------------------------------------------------

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Gate {
    low: u16,
    selector: u16,
    ist: u8,
    attributes: u8,
    middle: u16,
    high: u32,
    zero: u32,
}

impl Gate {
    const MISSING: Self = Self::new(0, 0, 0);

    const fn new(handler: usize, selector: u16, ist: u8) -> Self {
        Self {
            low: handler as u16,
            selector,
            ist,
            attributes: if handler == 0 { 0 } else { 0x8e },
            middle: (handler >> 16) as u16,
            high: (handler >> 32) as u32,
            zero: 0,
        }
    }
}

#[repr(C, packed)]
struct Descriptor {
    limit: u16,
    base: u64,
}

#[repr(C)]
struct Tss {
    reserved0: u32,
    rsp0: u64,
    rsp1: u64,
    rsp2: u64,
    ist: [u64; 7],
    reserved1: u64,
    reserved2: u16,
    iomap_base: u16,
}

#[repr(align(16))]
struct IstStack([u8; 16 * 1024]);

static mut EARLY_IDT: [Gate; 32] = [Gate::MISSING; 32];
static mut FATAL_IDT: [Gate; 256] = [Gate::MISSING; 256];
static mut GDT: [u64; 8] = [0; 8];
static mut TSS: Tss = Tss {
    reserved0: 0,
    rsp0: 0,
    rsp1: 0,
    rsp2: 0,
    ist: [0; 7],
    reserved1: 0,
    reserved2: 0,
    iomap_base: 0,
};
static mut IST_STACK: IstStack = IstStack([0; 16 * 1024]);

/// Terminal handler. No Rust state, no allocation and no return: the CPU is
/// left stopped so a fault cannot re-enter firmware after EBS.
extern "C" fn fatal_trap() -> ! {
    unsafe { halt() }
}

#[inline]
unsafe fn cs_selector() -> u16 {
    let selector: u16;
    asm!("mov {0:x}, cs", out(reg) selector, options(nomem, nostack, preserves_flags));
    selector
}

/// Install early gates for vectors 0..31 immediately after `cli`, while the
/// firmware IDT is no longer trustworthy and before any MMIO is touched.
pub unsafe fn early_idt() {
    let selector = cs_selector();
    let idt = core::ptr::addr_of_mut!(EARLY_IDT);
    let handler = fatal_trap as *const () as usize;
    for gate in (*idt).iter_mut() {
        *gate = Gate::new(handler, selector, 0);
    }
    let descriptor = Descriptor {
        limit: (core::mem::size_of::<[Gate; 32]>() - 1) as u16,
        base: idt as u64,
    };
    asm!("lidt [{}]", in(reg) &descriptor, options(readonly, nostack, preserves_flags));
}

/// Install the full 64-bit GDT, TSS with an IST stack, and a fatal IDT.
/// Called after the host page tables are active; interrupts stay disabled.
pub unsafe fn install_gdt_tss_idt() {
    let stack_top = (core::ptr::addr_of_mut!(IST_STACK) as u64)
        + core::mem::size_of::<IstStack>() as u64;
    let tss = core::ptr::addr_of_mut!(TSS);
    (*tss).rsp0 = stack_top;
    (*tss).ist[0] = stack_top; // #DF, #NMI and #MC use IST1.
    (*tss).iomap_base = core::mem::size_of::<Tss>() as u16;

    let gdt = core::ptr::addr_of_mut!(GDT);
    (*gdt)[0] = 0; // null
    (*gdt)[1] = 0;
    (*gdt)[2] = 0x00af_9a00_0000_ffff; // 64-bit code, DPL 0 (selector 0x08)
    (*gdt)[3] = 0;
    (*gdt)[4] = 0x00cf_9200_0000_ffff; // 64-bit data, DPL 0 (selector 0x10)
    (*gdt)[5] = 0;

    let base = tss as u64;
    let limit = (core::mem::size_of::<Tss>() - 1) as u64;
    (*gdt)[6] = (limit & 0xffff)
        | ((base & 0xffff) << 16)
        | (((base >> 16) & 0xff) << 40)
        | (0x89 << 40) // present, 64-bit TSS available
        | (((limit >> 16) & 0xf) << 48)
        | (((base >> 24) & 0xff) << 56);
    (*gdt)[7] = base >> 32;

    let gdtr = Descriptor {
        limit: (core::mem::size_of::<[u64; 8]>() - 1) as u16,
        base: gdt as u64,
    };
    asm!("lgdt [{}]", in(reg) &gdtr, options(readonly, nostack, preserves_flags));

    let idt = core::ptr::addr_of_mut!(FATAL_IDT);
    let handler = fatal_trap as *const () as usize;
    for gate in (*idt).iter_mut() {
        *gate = Gate::new(handler, 0x08, 0);
    }
    (*idt)[2] = Gate::new(handler, 0x08, 1); // #NMI
    (*idt)[8] = Gate::new(handler, 0x08, 1); // #DF
    (*idt)[18] = Gate::new(handler, 0x08, 1); // #MC
    let idtr = Descriptor {
        limit: (core::mem::size_of::<[Gate; 256]>() - 1) as u16,
        base: idt as u64,
    };
    asm!("lidt [{}]", in(reg) &idtr, options(readonly, nostack, preserves_flags));
    asm!("ltr {0:x}", in(reg) 0x18u16, options(nostack, preserves_flags));
}

/// Verify both PICs are masked at 0x21/0xa1. Writes 0xff when firmware left a
/// line unmasked, then re-reads; a PIC that still reports anything else stops
/// the boot instead of letting a stale firmware vector in.
pub unsafe fn verify_pic_masked() -> bool {
    if inb(0x21) != 0xff || inb(0xa1) != 0xff {
        outb(0x21, 0xff);
        outb(0xa1, 0xff);
    }
    inb(0x21) == 0xff && inb(0xa1) == 0xff
}

// ---------------------------------------------------------------------------
// Host CPU ownership, following paging::take_over from Stela.
// ---------------------------------------------------------------------------

static mut PML4: [u64; 512] = [0; 512];
static mut PDPT: [u64; 512] = [0; 512];

/// Build static four-level identity tables. One shared PDPT of 1 GiB pages
/// covers the low 512 GiB, which includes legacy MMIO and typical ECAM windows.
/// All leaves are supervisor RW+NX; per-BAR UC/WC attributes come later.
unsafe fn build_identity_tables() -> u64 {
    let pml4 = core::ptr::addr_of_mut!(PML4);
    let pdpt = core::ptr::addr_of_mut!(PDPT);
    core::ptr::write_bytes(pml4, 0, 1);
    core::ptr::write_bytes(pdpt, 0, 1);
    for i in 0..512 {
        (*pdpt)[i] = ((i as u64) << 30) | PT_PRESENT | PT_WRITABLE | PT_LARGE | PT_NX;
        (*pml4)[i] = (pdpt as u64) | PT_PRESENT | PT_WRITABLE;
    }
    pml4 as u64
}

/// Take CR0/CR4/EFER/PAT, install the fatal IDT and switch to the identity
/// page tables. Interrupts must already be disabled.
pub unsafe fn cpu_controls() {
    let root = build_identity_tables();

    let selector = cs_selector();
    let idt = core::ptr::addr_of_mut!(FATAL_IDT);
    let handler = fatal_trap as *const () as usize;
    for gate in (*idt).iter_mut() {
        *gate = Gate::new(handler, selector, 0);
    }
    let descriptor = Descriptor {
        limit: (core::mem::size_of::<[Gate; 256]>() - 1) as u16,
        base: idt as u64,
    };
    asm!("lidt [{}]", in(reg) &descriptor, options(readonly, nostack, preserves_flags));

    let mut cr0: u64;
    let mut cr4: u64;
    asm!("mov {}, cr0", out(reg) cr0, options(nomem, nostack, preserves_flags));
    asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack, preserves_flags));
    let efer = rdmsr(MSR_EFER);

    if cr4 & CR4_LA57 != 0 {
        halt(); // five-level firmware tables are unsupported in this slice
    }
    cr0 = (cr0 | CR0_MP | CR0_NE | CR0_WP) & !(CR0_EM | CR0_TS);
    cr4 = (cr4 | CR4_PAE | CR4_OSFXSR | CR4_OSXMMEXCPT | CR4_MCE)
        & !(CR4_PGE | CR4_PCID | CR4_LA57);
    let efer = efer | EFER_NX;

    wrmsr(MSR_EFER, efer); // NX before any table that uses it is loaded
    asm!("mov cr4, {}", in(reg) cr4, options(nostack, preserves_flags));
    asm!("mov cr0, {}", in(reg) cr0, options(nostack, preserves_flags));

    // PAT entry 1 = write-combining for the framebuffer, with the cache
    // written back on both sides as the SDM orders PAT programming.
    let pat = (rdmsr(MSR_PAT) & !(0xffu64 << 8)) | (0x01u64 << 8);
    asm!("wbinvd", options(nostack, preserves_flags));
    wrmsr(MSR_PAT, pat);
    asm!("wbinvd", options(nostack, preserves_flags));

    asm!("mov cr3, {}", in(reg) root, options(nostack, preserves_flags));
}

// ---------------------------------------------------------------------------
// xHCI legacy handoff, IOMMU release and interrupt-controller ownership.
// ---------------------------------------------------------------------------

/// Claim the xHCI controller through its USB Legacy Support capability.
/// Must run before Bus Master is cleared, while the firmware CR3 still maps
/// the controller's MMIO registers.
pub unsafe fn claim_usb_legacy(_rsdp: *const u8) {
    let mmio = XHCI_MMIO;
    let at = XHCI_LEGACY_OFFSET;
    if mmio == 0 || at == 0 {
        return;
    }
    let word = mmio as *mut u32;
    let header_at = word.add(at / 4);
    let header = header_at.read_volatile();
    if header == u32::MAX || header & 0xff != XHCI_LEGACY_CAP {
        return;
    }
    if header & BIOS_OWNED != 0 {
        header_at.write_volatile(header | OS_OWNED);
        let mut released = false;
        for _ in 0..HANDOFF_POLLS {
            if header_at.read_volatile() & BIOS_OWNED == 0 {
                released = true;
                break;
            }
            core::hint::spin_loop();
        }
        if !released {
            let header = header_at.read_volatile();
            header_at.write_volatile(header & !BIOS_OWNED | OS_OWNED);
        }
    }
    let control = word.add(at / 4 + 1).read_volatile();
    word.add(at / 4 + 1)
        .write_volatile(control & LEGACY_DISABLE_SMI | LEGACY_SMI_EVENTS);
}

/// Release firmware-owned IOMMU units before starting host interrupt routing.
/// TODO(hw-real): tear down IVRS/DMAR translation domains for the requester IDs
/// that will be handed to the guest; this slice only stops their DMA.
pub unsafe fn release_firmware_iommu(ecam: u64) {
    if ecam == 0 {
        return;
    }
    let devices = enumerate_ecam(ecam, ECAM_BUS_LIMIT.min(BUS_LIMIT_CAP));
    for device in devices.iter() {
        if device.class() == CLASS_IOMMU {
            ConfigSpace::for_bdf(ecam, device.bdf()).write_u16(PCI_COMMAND, 0);
        }
    }
}

/// Choose the local APIC mode from CPUID and IA32_APIC_BASE.
unsafe fn select_apic_mode() -> bool {
    let offers = __cpuid(1).ecx & CPUID_X2APIC != 0;
    let base = rdmsr(MSR_APIC_BASE);
    let x2 = offers && base & APIC_X2APIC != 0;
    if offers && base & APIC_X2APIC == 0 {
        wrmsr(MSR_APIC_BASE, base | APIC_X2APIC | APIC_ENABLED);
        APIC_X2 = true;
        return true;
    }
    APIC_X2 = x2;
    x2
}

/// TODO(hw-real): quiesce APs from the MADT snapshot — park them with a
/// bounded INIT-SIPI-SIPI and an APIC-ID map built from `MADT_SNAPSHOT`
/// before the BSP takes over CR0/CR4/EFER. Must stay ordered before
/// `cpu_controls`; no AP may run firmware code after this point.
pub unsafe fn quiesce_aps() {}

/// TODO(hw-real): enable the LAPIC in the mode chosen by `select_apic_mode` —
/// set the spurious vector, TPR and LVT mask bits, then unmask the timer only
/// after the full IDT and page tables are live. PIC stays masked throughout.
pub unsafe fn start_local_apic(_x2: bool) {}

/// TODO(hw-real): program IOAPIC redirection entries from the MADT snapshot,
/// masked at first, legacy IRQs routed to the BSP, with PIC kept at 0xff/0xff.
pub unsafe fn start_ioapic() {}

/// Disable memory space and bus master on every function that is not on the
/// whitelist. Runs before the whitelist is applied so no device slips through.
pub unsafe fn contain_pci(ecam: u64) {
    if ecam == 0 {
        return;
    }
    let devices = enumerate_ecam(ecam, ECAM_BUS_LIMIT.min(BUS_LIMIT_CAP));
    for device in devices.iter() {
        // Bridges and root ports must keep forwarding so downstream
        // whitelisted functions stay reachable; only endpoints are contained.
        let header = ConfigSpace::for_bdf(ecam, device.bdf()).read_u8(PCI_HEADER_TYPE) & 0x7f;
        if header == 0 && !is_whitelisted(device) {
            ConfigSpace::for_bdf(ecam, device.bdf()).write_u16(PCI_COMMAND, 0);
        }
    }
}

/// Whitelist the allowed BDFs and enable Memory+BusMaster with firmware-
/// assigned BARs. BAR cache attributes (UC for MMIO, WC for VRAM) are set by
/// the page-table owner; `map_bar_wc` reserves the WC slot for that step.
pub unsafe fn apply_pci_whitelist(ecam: u64) {
    ECAM_BASE = ecam;
    if ecam == 0 {
        return;
    }
    let devices = enumerate_ecam(ecam, ECAM_BUS_LIMIT.min(BUS_LIMIT_CAP));
    whitelist_and_enable(devices.as_slice());
}

/// TODO(hw-real): set the PAT bit on the page-table entry covering a GPU's
/// prefetchable 64-bit BAR. The WC PAT slot is already installed by
/// `cpu_controls`; this function must validate the BAR range and mark only
/// that range WC, never CR0/CR4.
pub unsafe fn map_bar_wc(bar: u64, size: u64) {
    let _ = (bar, size);
}

// ---------------------------------------------------------------------------
// The ordered P0/P1 handoff.
// ---------------------------------------------------------------------------

/// Take the PC over from UEFI. This never returns.
///
/// Order: capture tables while UEFI runs -> ExitBootServices with the final
/// map -> `cli` -> early IDT -> xHCI legacy handoff while firmware CR3 still
/// maps MMIO -> release firmware IOMMUs -> choose APIC mode and quiesce APs ->
/// take CPU controls and identity page tables -> GDT/TSS/IDT with IST ->
/// start APIC/IOAPIC -> contain PCI -> whitelist BDFs and enable them -> stop.
///
/// # Safety
/// Only callable from the `hw-real` entry with a valid RSDP, the image handle,
/// a sufficiently sized final-map buffer and a Boot Services pointer set via
/// `set_boot_services`. No UEFI calls may follow.
pub unsafe fn take_over(rsdp: *const u8, image_handle: usize, final_map_buf: &mut [u8]) -> ! {
    // P0: every firmware table the host needs later is owned before EBS.
    let ecam = capture_pre_ebs(rsdp);

    if !efi_exit_boot_services(BOOT_SERVICES, image_handle, final_map_buf) {
        halt();
    }
    asm!("cli", options(nomem, nostack, preserves_flags));

    early_idt();
    if !verify_pic_masked() {
        halt();
    }

    // Firmware CR3 still maps MMIO here, and Bus Master has not been cleared.
    claim_usb_legacy(rsdp);
    release_firmware_iommu(ecam);

    let apic_x2 = select_apic_mode();
    quiesce_aps();

    cpu_controls();
    install_gdt_tss_idt();

    if !verify_pic_masked() {
        halt();
    }
    start_local_apic(apic_x2);
    start_ioapic();

    contain_pci(ecam);
    apply_pci_whitelist(ecam);

    // First slice: the host-side kernel is not loaded yet; stay stopped.
    halt();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_u16(buf: &mut [u8], offset: usize, value: u16) {
        buf[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }

    fn put_u32(buf: &mut [u8], offset: usize, value: u32) {
        buf[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn put_u64(buf: &mut [u8], offset: usize, value: u64) {
        buf[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }

    fn seal(buf: &mut [u8], offset: usize, len: usize, checksum_at: usize) {
        buf[offset + checksum_at] = 0;
        let sum = buf[offset..offset + len]
            .iter()
            .fold(0u8, |acc, &byte| acc.wrapping_add(byte));
        buf[offset + checksum_at] = 0u8.wrapping_sub(sum);
    }

    #[test]
    fn parse_mcfg_walks_fake_rsdp_xsdt_mcfg() {
        let mut buf = vec![0u8; 512];
        let base = buf.as_ptr() as u64;

        // MCFG with one ECAM entry at offset 44.
        buf[0..4].copy_from_slice(b"MCFG");
        put_u32(&mut buf, 4, 60);
        put_u64(&mut buf, 44, 0xf000_0000);
        put_u16(&mut buf, 52, 0);
        buf[54] = 0;
        buf[55] = 0xff;
        seal(&mut buf, 0, 60, 9);

        // XSDT pointing at MCFG.
        buf[64..68].copy_from_slice(b"XSDT");
        put_u32(&mut buf, 68, 44);
        put_u64(&mut buf, 100, base + 0);
        seal(&mut buf, 64, 44, 9);

        // ACPI 2.0 RSDP pointing at XSDT.
        buf[128..136].copy_from_slice(b"RSD PTR ");
        buf[143] = 2;
        put_u32(&mut buf, 144, 0);
        put_u32(&mut buf, 148, 36);
        put_u64(&mut buf, 152, base + 64);
        seal(&mut buf, 128, 20, 8);
        seal(&mut buf, 128, 36, 32);

        let rsdp = unsafe { buf.as_ptr().add(128) };
        assert_eq!(unsafe { parse_mcfg(rsdp) }, Some(0xf000_0000));

        buf[128] = b'X';
        assert_eq!(unsafe { parse_mcfg(rsdp) }, None);
    }

    #[test]
    fn config_space_helpers_read_and_write_fake_ecam() {
        assert_eq!(ecam_offset(0, 1, 0), 0x0000_8000);
        assert_eq!(ecam_offset(1, 2, 3), 0x0011_3000);
        assert_eq!(make_bdf(1, 2, 3), 0x0113);

        let mut buf = [0u8; 0x1000];
        let cfg = ConfigSpace { base: buf.as_mut_ptr() };
        unsafe {
            cfg.write_u16(PCI_COMMAND, 0x0007);
            cfg.write_u8(PCI_HEADER_TYPE, 0x80);
            cfg.write_u32(PCI_BAR0, 0x1234_0000);
            assert_eq!(cfg.read_u16(PCI_COMMAND), 0x0007);
            assert_eq!(cfg.read_u8(PCI_HEADER_TYPE), 0x80);
            assert_eq!(cfg.read_u32(PCI_BAR0), 0x1234_0000);
        }
    }

    #[test]
    fn enumerate_and_whitelist_fake_ecam_devices() {
        // Mutates the module-level ECAM/allow-list state; no other test does.
        // bus 0 spans 32 devices * 8 functions * 4 KiB = 1 MiB of ECAM.
        let mut buf = vec![0u8; 0x10_0000];
        let base = buf.as_ptr() as u64;

        // bus 0 / dev 1 / fn 0: NVIDIA dGPU, 64-bit BAR0 + 32-bit BAR2.
        let gpu = ConfigSpace {
            base: unsafe { buf.as_mut_ptr().add(ecam_offset(0, 1, 0) as usize) },
        };
        unsafe {
            gpu.write_u16(0, 0x10de);
            gpu.write_u16(2, 0x1b06);
            gpu.write_u8(PCI_HEADER_TYPE, 0);
            gpu.write_u16(PCI_COMMAND, 0x0001);
            gpu.write_u32(PCI_CLASS_CODE, 0x030000);
            gpu.write_u32(0x10, 0x0000_000c);
            gpu.write_u32(0x14, 0x0000_0010);
            gpu.write_u32(0x18, 0x0000_f001);
        }

        // bus 0 / dev 2 / fn 0: xHCI controller.
        let xhci = ConfigSpace {
            base: unsafe { buf.as_mut_ptr().add(ecam_offset(0, 2, 0) as usize) },
        };
        unsafe {
            xhci.write_u16(0, 0x8086);
            xhci.write_u16(2, 0xa2af);
            xhci.write_u8(PCI_HEADER_TYPE, 0);
            xhci.write_u32(PCI_CLASS_CODE, 0x0c0330);
        }

        // bus 0 / dev 3 / fn 0: audio device, must stay off the allow-list.
        let audio = ConfigSpace {
            base: unsafe { buf.as_mut_ptr().add(ecam_offset(0, 3, 0) as usize) },
        };
        unsafe {
            audio.write_u16(0, 0x8086);
            audio.write_u16(2, 0xa2f0);
            audio.write_u8(PCI_HEADER_TYPE, 0);
            audio.write_u16(PCI_COMMAND, 0x0001);
            audio.write_u32(PCI_CLASS_CODE, 0x040300);
        }

        let devices = unsafe { enumerate_ecam(base, 0) };
        assert_eq!(devices.len(), 3);
        let gpu_device = &devices[0];
        assert_eq!(gpu_device.bdf(), make_bdf(0, 1, 0));
        assert_eq!(gpu_device.vendor(), 0x10de);
        assert_eq!(gpu_device.device(), 0x1b06);
        assert_eq!(gpu_device.class(), 0x030000);
        assert_eq!(gpu_device.bars()[0], 0x10_0000_000c);
        assert_eq!(gpu_device.bars()[1], 0);
        assert_eq!(gpu_device.bars()[2], 0x0000_f001);

        unsafe { whitelist_and_enable(devices.as_slice()) };
        assert_eq!(unsafe { gpu.read_u16(PCI_COMMAND) }, 0x0015);
        assert_eq!(unsafe { xhci.read_u16(PCI_COMMAND) }, 0x0014);
        assert_eq!(unsafe { audio.read_u16(PCI_COMMAND) }, 0x0001);
        assert_eq!(
            unsafe { allowed_bdfs() },
            &[make_bdf(0, 1, 0), make_bdf(0, 2, 0)]
        );
    }
}
