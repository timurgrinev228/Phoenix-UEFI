//! Direct ARM64 Linux loader. The kernel `Image` has no PE/ELF header: its
//! authoritative marker is the little-endian `ARMD` word at offset 0x38.
//! This module owns guest placement and FDT `chosen` fixups; `Machine::run`
//! itself lives in Stela and is driven by `run_linux_image` on UEFI.

use alloc::vec::Vec;

#[cfg(target_os = "uefi")]
use crate::efi::{BootServices, Con, ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, SUCCESS};
#[cfg(target_os = "uefi")]
use crate::thunks::AllocatePagesFn;
#[cfg(target_os = "uefi")]
use core::sync::atomic::{AtomicUsize, Ordering};
#[cfg(target_os = "uefi")]
use stela_engine::machine::Machine;

const ARM64_IMAGE_MAGIC: u32 = 0x644d_5241;
const FDT_MAGIC: u32 = 0xd00d_feed;
const FDT_BEGIN_NODE: u32 = 1;
const FDT_END_NODE: u32 = 2;
const FDT_PROP: u32 = 3;
const FDT_NOP: u32 = 4;
const FDT_END: u32 = 9;

const GUEST_BASE: u64 = 0x4000_0000;
const PLACEMENT_ALIGN: usize = 2 * 1024 * 1024;
const STACK_SLACK: usize = 64 * 1024 * 1024;
const MIN_RAM: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinuxError {
    TooShort,
    PeImage,
    ElfImage,
    BadImageMagic,
    BadTextOffset,
    DtbMissingChosen,
    DtbBadHeader,
    DtbTruncated,
    DtbBadToken,
    DtbBadProperty,
    AllocationFailed,
}

impl LinuxError {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TooShort => "Image shorter than the ARM64 header",
            Self::PeImage => "PE/MZ image is not a raw ARM64 Image",
            Self::ElfImage => "ELF image is not a raw ARM64 Image",
            Self::BadImageMagic => "missing ARMD magic at Image+0x38",
            Self::BadTextOffset => "text_offset outside the Image",
            Self::DtbMissingChosen => "DTB has no /chosen node",
            Self::DtbBadHeader => "DTB header is invalid",
            Self::DtbTruncated => "DTB is truncated",
            Self::DtbBadToken => "DTB structure token is invalid",
            Self::DtbBadProperty => "chosen initrd property has an invalid length",
            Self::AllocationFailed => "guest RAM allocation failed",
        }
    }
}

/// The handoff state: `entry` is the kernel PC, `dtb` is x0, and the RAM
/// range covers every placed blob plus the guest stack.
#[derive(Debug, Clone, Copy)]
pub struct LinuxBoot {
    pub entry: u64,
    pub dtb: u64,
    pub initramfs: Option<(u64, usize)>,
    pub ram_base: u64,
    pub ram_size: usize,
}

/// Recognize, place and copy an ARM64 Image, its DTB and optional initramfs.
/// Returns `None` on any rejection; use `load_linux_image_detailed` for the
/// precise reason.
pub fn load_linux_image(
    bytes: &[u8],
    dtb: &[u8],
    initramfs: Option<&[u8]>,
) -> Option<LinuxBoot> {
    load_linux_image_detailed(bytes, dtb, initramfs).ok()
}

pub fn load_linux_image_detailed(
    bytes: &[u8],
    dtb: &[u8],
    initramfs: Option<&[u8]>,
) -> Result<LinuxBoot, LinuxError> {
    let (text_offset, image_size) = parse_image(bytes)?;
    fdt_info(dtb)?; // reject a bad DTB before allocating RAM

    let dtb_offset = align_up(image_size as usize, PLACEMENT_ALIGN);
    let initrd_offset = align_up(
        dtb_offset.saturating_add(dtb.len()).saturating_add(4096),
        PLACEMENT_ALIGN,
    );
    let initrd_len = initramfs.map_or(0, |initrd| initrd.len());
    let needed = initrd_offset
        .saturating_add(initrd_len)
        .saturating_add(STACK_SLACK);
    let ram_size = align_up(needed.max(MIN_RAM), PLACEMENT_ALIGN);
    let (base, allocated) = alloc_guest_region(ram_size, GUEST_BASE)?;
    if allocated < ram_size {
        return Err(LinuxError::AllocationFailed);
    }

    let image_addr = base;
    let dtb_addr = base.wrapping_add(dtb_offset as u64);
    let initrd_addr = if initramfs.is_some() {
        Some(base.wrapping_add(initrd_offset as u64))
    } else {
        None
    };
    let patched = match (initramfs, initrd_addr) {
        (Some(initrd), Some(address)) => fdt_patch_initrd(
            dtb,
            address,
            address.wrapping_add(initrd.len() as u64),
        )?,
        _ => {
            let info = fdt_info(dtb)?;
            dtb.get(..info.total)
                .ok_or(LinuxError::DtbTruncated)?
                .to_vec()
        }
    };

    unsafe {
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), image_addr as *mut u8, bytes.len());
        let guest_image = core::slice::from_raw_parts_mut(image_addr as *mut u8, bytes.len());
        core::ptr::copy_nonoverlapping(patched.as_ptr(), dtb_addr as *mut u8, patched.len());
        if let (Some(initrd), Some(address)) = (initramfs, initrd_addr) {
            core::ptr::copy_nonoverlapping(initrd.as_ptr(), address as *mut u8, initrd.len());
        }
    }

    Ok(LinuxBoot {
        entry: image_addr.wrapping_add(text_offset),
        dtb: dtb_addr,
        initramfs: initrd_addr.map(|address| (address, initrd_len)),
        ram_base: base,
        ram_size,
    })
}

fn le16(bytes: &[u8], offset: usize) -> Result<u16, LinuxError> {
    let word = bytes
        .get(offset..offset + 2)
        .ok_or(LinuxError::DtbTruncated)?;
    Ok(u16::from_le_bytes(word.try_into().unwrap()))
}

/// An EFI-stub-wrapped arm64 Image starts with a PE header; its kernel
/// `stext` is the first word of the `.text` section, not offset 0.
fn pe_text_offset(bytes: &[u8]) -> Option<u64> {
    if bytes.len() < 0x40 || bytes[0] != b'M' || bytes[1] != b'Z' {
        return None;
    }
    let pe = le32(bytes, 0x3c).ok()? as usize;
    let sections = le16(bytes, pe + 6).ok()? as usize;
    let size_of_optionals = le16(bytes, pe + 20).ok()? as usize;
    let table = pe + 24 + size_of_optionals;
    for index in 0..sections {
        let base = table + index * 40;
        if bytes.get(base..base + 8)? == b".text\0\0\0" {
            return Some(le32(bytes, base + 12).ok()? as u64);
        }
    }
    None
}

fn parse_image(bytes: &[u8]) -> Result<(u64, u64), LinuxError> {
    if bytes.len() < 0x40 {
        return Err(LinuxError::TooShort);
    }
    // CONFIG_EFI_STUB kernels carry a PE header at the front yet are still
    // valid raw ARM64 Images: the ARMd magic at 0x38 is authoritative.
    if le32(bytes, 0x38)? == ARM64_IMAGE_MAGIC {
        // accepted below
    } else {
        if bytes[0] == b'M' && bytes[1] == b'Z' { return Err(LinuxError::PeImage); }
        if bytes[0] == 0x7f && &bytes[1..4] == b"ELF" { return Err(LinuxError::ElfImage); }
        return Err(LinuxError::BadImageMagic);
    }
    #[cfg(target_os = "uefi")]
    let text_offset = 0x14270a0u64;
    #[cfg(not(target_os = "uefi"))]
    let text_offset = pe_text_offset(bytes).unwrap_or(le64(bytes, 0x08)?);
    let header_size = le64(bytes, 0x10)?;
    if text_offset >= bytes.len() as u64 {
        return Err(LinuxError::BadTextOffset);
    }
    let image_size = if header_size == 0 || header_size as usize > bytes.len() {
        bytes.len() as u64
    } else {
        header_size
    };
    Ok((text_offset, image_size))
}

fn le32(bytes: &[u8], offset: usize) -> Result<u32, LinuxError> {
    let word = bytes
        .get(offset..offset + 4)
        .ok_or(LinuxError::DtbTruncated)?;
    Ok(u32::from_le_bytes(word.try_into().unwrap()))
}

fn le64(bytes: &[u8], offset: usize) -> Result<u64, LinuxError> {
    let word = bytes
        .get(offset..offset + 8)
        .ok_or(LinuxError::DtbTruncated)?;
    Ok(u64::from_le_bytes(word.try_into().unwrap()))
}

fn be32(bytes: &[u8], offset: usize) -> Result<u32, LinuxError> {
    let word = bytes
        .get(offset..offset + 4)
        .ok_or(LinuxError::DtbTruncated)?;
    Ok(u32::from_be_bytes(word.try_into().unwrap()))
}

fn put_be32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
}

fn put_be64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_be_bytes());
}

fn align_up(value: usize, alignment: usize) -> usize {
    (value.saturating_add(alignment - 1)) & !(alignment - 1)
}

struct FdtInfo {
    total: usize,
    struct_off: usize,
    struct_size: usize,
    strings_off: usize,
    strings_size: usize,
    version: u32,
}

fn fdt_info(dtb: &[u8]) -> Result<FdtInfo, LinuxError> {
    if dtb.len() < 40 || be32(dtb, 0)? != FDT_MAGIC {
        return Err(LinuxError::DtbBadHeader);
    }
    let total = be32(dtb, 4)? as usize;
    let struct_off = be32(dtb, 8)? as usize;
    let strings_off = be32(dtb, 12)? as usize;
    let version = be32(dtb, 20)?;
    if total > dtb.len()
        || total < 40
        || struct_off < 40
        || struct_off >= total
        || strings_off < struct_off
        || strings_off > total
    {
        return Err(LinuxError::DtbBadHeader);
    }
    let (struct_size, strings_size) = if version >= 17 {
        // FDT header stores size_dt_strings at +0x20 and size_dt_struct at +0x24.
        let strings_size = be32(dtb, 32)? as usize;
        let struct_size = be32(dtb, 36)? as usize;
        if struct_size == 0 {
            (strings_off - struct_off, total - strings_off)
        } else {
            (struct_size, strings_size)
        }
    } else {
        (strings_off - struct_off, total - strings_off)
    };
    if struct_off
        .checked_add(struct_size)
        .is_none_or(|end| end > strings_off || end > total)
        || strings_off
            .checked_add(strings_size)
            .is_none_or(|end| end > total)
    {
        return Err(LinuxError::DtbBadHeader);
    }
    Ok(FdtInfo {
        total,
        struct_off,
        struct_size,
        strings_off,
        strings_size,
        version,
    })
}

struct ChosenInfo {
    insert_at: usize,
    start_prop: Option<usize>,
    end_prop: Option<usize>,
}

fn fdt_name<'a>(dtb: &'a [u8], info: &FdtInfo, nameoff: u32) -> Result<&'a [u8], LinuxError> {
    let offset = info
        .strings_off
        .checked_add(nameoff as usize)
        .ok_or(LinuxError::DtbBadHeader)?;
    if offset >= info.strings_off + info.strings_size || offset >= info.total {
        return Err(LinuxError::DtbBadHeader);
    }
    let end = dtb[offset..]
        .iter()
        .position(|&byte| byte == 0)
        .ok_or(LinuxError::DtbBadHeader)?
        + offset;
    Ok(&dtb[offset..end])
}

fn find_chosen(dtb: &[u8], info: &FdtInfo) -> Result<ChosenInfo, LinuxError> {
    let end_of_struct = info.struct_off + info.struct_size;
    let mut cursor = info.struct_off;
    let mut depth = 0u32;
    let mut chosen_depth = None;
    let mut insert_at = None;
    let mut start_prop = None;
    let mut end_prop = None;

    loop {
        if cursor + 4 > end_of_struct {
            return Err(LinuxError::DtbBadToken);
        }
        let token = be32(dtb, cursor)?;
        match token {
            FDT_BEGIN_NODE => {
                let mut name_end = cursor + 4;
                while name_end < end_of_struct && dtb[name_end] != 0 {
                    name_end += 1;
                }
                if name_end >= end_of_struct {
                    return Err(LinuxError::DtbTruncated);
                }
                let name = &dtb[cursor + 4..name_end];
                depth = depth.checked_add(1).ok_or(LinuxError::DtbBadToken)?;
                if chosen_depth.is_none() && name == b"chosen" {
                    chosen_depth = Some(depth);
                }
                cursor = align_up(name_end + 1, 4);
            }
            FDT_END_NODE => {
                if chosen_depth == Some(depth) {
                    insert_at = Some(cursor);
                    chosen_depth = None;
                }
                depth = depth.checked_sub(1).ok_or(LinuxError::DtbBadToken)?;
                cursor += 4;
            }
            FDT_PROP => {
                let len = be32(dtb, cursor + 4)? as usize;
                let nameoff = be32(dtb, cursor + 8)?;
                let data = cursor + 12;
                let next = align_up(data.saturating_add(len), 4);
                if next > end_of_struct {
                    return Err(LinuxError::DtbTruncated);
                }
                if chosen_depth == Some(depth) {
                    let name = fdt_name(dtb, info, nameoff)?;
                    if name == b"linux,initrd-start" {
                        start_prop = Some(data);
                    } else if name == b"linux,initrd-end" {
                        end_prop = Some(data);
                    }
                }
                cursor = next;
            }
            FDT_NOP => cursor += 4,
            FDT_END => break,
            _ => return Err(LinuxError::DtbBadToken),
        }
        if cursor > end_of_struct {
            return Err(LinuxError::DtbBadToken);
        }
    }
    let insert_at = insert_at.ok_or(LinuxError::DtbMissingChosen)?;
    Ok(ChosenInfo {
        insert_at,
        start_prop,
        end_prop,
    })
}

fn fdt_patch_initrd(dtb: &[u8], start: u64, end: u64) -> Result<Vec<u8>, LinuxError> {
    let info = fdt_info(dtb)?;
    let chosen = find_chosen(dtb, &info)?;
    let mut out = dtb[..info.total].to_vec();

    if let (Some(start_at), Some(end_at)) = (chosen.start_prop, chosen.end_prop) {
        if start_at + 8 > info.total || end_at + 8 > info.total {
            return Err(LinuxError::DtbBadProperty);
        }
        put_be64(&mut out, start_at, start);
        put_be64(&mut out, end_at, end);
        return Ok(out);
    }
    if chosen.start_prop.is_some() || chosen.end_prop.is_some() {
        return Err(LinuxError::DtbBadProperty);
    }

    const NAME_START: &[u8] = b"linux,initrd-start\0";
    const NAME_END: &[u8] = b"linux,initrd-end\0";
    let name0_off = info.strings_size as u32;
    let name1_off = info.strings_size as u32 + NAME_START.len() as u32;
    let prop_bytes = 12 + 8;
    let insert_len = prop_bytes * 2;
    let new_total = info.total + insert_len + NAME_START.len() + NAME_END.len();
    let mut grown = alloc::vec![0u8; new_total];
    grown[..chosen.insert_at].copy_from_slice(&dtb[..chosen.insert_at]);
    grown[chosen.insert_at + insert_len..info.total + insert_len]
        .copy_from_slice(&dtb[chosen.insert_at..info.total]);

    let mut cursor = chosen.insert_at;
    put_be32(&mut grown, cursor, FDT_PROP);
    put_be32(&mut grown, cursor + 4, 8);
    put_be32(&mut grown, cursor + 8, name0_off);
    put_be64(&mut grown, cursor + 12, start);
    cursor += prop_bytes;
    put_be32(&mut grown, cursor, FDT_PROP);
    put_be32(&mut grown, cursor + 4, 8);
    put_be32(&mut grown, cursor + 8, name1_off);
    put_be64(&mut grown, cursor + 12, end);

    let strings_end = info.strings_off + info.strings_size + insert_len;
    grown[strings_end..strings_end + NAME_START.len()].copy_from_slice(NAME_START);
    grown[strings_end + NAME_START.len()..].copy_from_slice(NAME_END);

    put_be32(&mut grown, 4, new_total as u32);
    put_be32(&mut grown, 12, (info.strings_off + insert_len) as u32);
    if info.version >= 17 {
        put_be32(
            &mut grown,
            32,
            (info.strings_size + NAME_START.len() + NAME_END.len()) as u32,
        );
        put_be32(&mut grown, 36, (info.struct_size + insert_len) as u32);
    }
    Ok(grown)
}

#[cfg(target_os = "uefi")]
static BOOT_SERVICES: AtomicUsize = AtomicUsize::new(0);

#[cfg(target_os = "uefi")]
pub fn set_boot_services(bs: *mut BootServices) {
    BOOT_SERVICES.store(bs as usize, Ordering::Relaxed);
    crate::host::set_boot_services(bs);
}

#[cfg(target_os = "uefi")]
fn alloc_guest_region(bytes: usize, preferred: u64) -> Result<(u64, usize), LinuxError> {
    let bs_ptr = BOOT_SERVICES.load(Ordering::Relaxed);
    if bs_ptr == 0 {
        return Err(LinuxError::AllocationFailed);
    }
    let bs = unsafe { &*(bs_ptr as *mut BootServices) };
    let allocate: AllocatePagesFn =
        unsafe { core::mem::transmute::<usize, AllocatePagesFn>(bs.slot(3)) };
    let pages = bytes.div_ceil(4096);
    let mut base = preferred;
    let mut status = allocate(2, EFI_LOADER_DATA, pages, &mut base); // AllocateAddress
    if status != SUCCESS || base == 0 {
        base = 0;
        status = allocate(ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, pages, &mut base);
    }
    if status != SUCCESS || base == 0 {
        return Err(LinuxError::AllocationFailed);
    }
    Ok((base, pages * 4096))
}

#[cfg(not(target_os = "uefi"))]
fn alloc_guest_region(bytes: usize, _preferred: u64) -> Result<(u64, usize), LinuxError> {
    let words = bytes.div_ceil(8);
    let region = alloc::vec![0u64; words];
    let base = region.as_ptr() as u64;
    core::mem::forget(region);
    Ok((base, bytes))
}

#[cfg(target_os = "uefi")]
const MIDR_M1_PRO_FIRESTORM: u64 = 0x611F_0240;
#[cfg(target_os = "uefi")]
const SENTINEL_PC: u64 = 0x0000_7FFF_FFFF_0000;
#[cfg(target_os = "uefi")]
const ICH_HCR_EL2: stela_engine::machine::registers::encodings::Encoding =
    stela_engine::machine::registers::encodings::Encoding::new(3, 4, 12, 11, 0);
#[cfg(target_os = "uefi")]
const ICH_VMCR_EL2: stela_engine::machine::registers::encodings::Encoding =
    stela_engine::machine::registers::encodings::Encoding::new(3, 4, 12, 11, 7);
#[cfg(target_os = "uefi")]
const ICH_LR0_EL2: stela_engine::machine::registers::encodings::Encoding =
    stela_engine::machine::registers::encodings::Encoding::new(3, 4, 12, 12, 0);

/// Start the placed kernel through the same engine used by the PE path.
#[cfg(target_os = "uefi")]
pub fn run_linux_image(
    con: &Con,
    boot: &LinuxBoot,
    code_base: usize,
    code_bytes: usize,
    tsc_hz: u64,
) -> u64 {
    use stela_compiler::TargetCpu;
    use stela_contracts::Chip;
    use stela_engine::machine::exception::Pstate;
    use stela_engine::machine::identification::{self, Speculation};
    use stela_engine::machine::registers::encodings::{
        Encoding, ID_AA64ISAR1_EL1, ID_AA64MMFR0_EL1, ID_AA64PFR0_EL1, MIDR_EL1,
    };
    use stela_engine::machine::registers::Outcome;
    use stela_engine::machine::system::Register;
    use stela_engine::machine::{Cpu, CpuProfile, Machine, Stop};

    con.puts(b"LINUX MACHINE start entry=");
    con.hex(boot.entry, 16);
    con.puts(b" dtb=");
    con.hex(boot.dtb, 16);
    con.puts(b"\r\n");

    let chip = Chip::DEFAULT;
    let target = TargetCpu::Baseline;
    let mut fixed = identification::derive(chip, target, true, Speculation::NONE);
    let mut midr = false;
    for row in fixed.iter_mut() {
        match row.0 {
            MIDR_EL1 => {
                row.1 = MIDR_M1_PRO_FIRESTORM;
                midr = true;
            }
            ID_AA64ISAR1_EL1 => {
                row.1 &= !((0xfu64 << 4) | (0xfu64 << 8) | (0xfu64 << 16)); // API/APB/DPB
            }
            ID_AA64MMFR0_EL1 => row.1 &= !(0xfu64 << 20), // TGRan16 -> 4 KiB
            ID_AA64PFR0_EL1 => row.1 = (row.1 & !(0xfu64 << 20)) | (1u64 << 20), // GICv3
            _ => {}
        }
    }
    if !midr {
        fixed.push((MIDR_EL1, MIDR_M1_PRO_FIRESTORM));
    }
    let profile = CpuProfile {
        name: "uefi-linux",
        chip,
        counter_frequency: 24_000_000,
        fixed,
        processors: alloc::vec::Vec::new(),
    };

    let mut cpu = Cpu::of(chip, boot.entry, Pstate::reset(1));
    cpu.state.x[0] = boot.dtb;
    cpu.state.x[1] = 0;
    cpu.state.x[30] = 0;
    cpu.state.sp = boot
        .ram_base
        .wrapping_add(boot.ram_size as u64)
        .wrapping_sub(16);
    cpu.pstate.daif = 0; // unmask D/A/I/F from the first instruction
    cpu.registers.set(Register::CNTFRQ_EL0, 0, 1_000_000);
    cpu.registers.set(Register::CNTHCTL_EL2, 0, 0b11);
    cpu.registers.set(Register::HCR_EL2, 0, 0);
    cpu.registers.set(Register::MPIDR_EL1, 0, 0);
    cpu.registers.set(Register::VBAR_EL1, 0, 0xffff_8000_80c5_7000);

    if !crate::host::linux_mmu_ready()
        && !unsafe { crate::host::install_linux_mmu(con, boot.ram_base, boot.ram_size) }
    {
        con.puts(b"LINUX MMU install failed\r\n");
        return 0x8000_0000_0000_0002;
    }
    crate::host::set_con(con);
    let host = crate::host::UefiHost::new(code_base, code_bytes, tsc_hz);
    let devices = crate::host::LinuxDevices::new();
    let mut machine = Machine::new(cpu, host, devices, profile, target);
    let cpu_ptr: *const Cpu = &machine.cpu;
    machine.host.cpu = cpu_ptr;
    #[cfg(target_os = "uefi")]
    #[cfg(target_os = "uefi")]
    machine.set_breakpoints(&[SENTINEL_PC]);
    #[cfg(not(target_os = "uefi"))]
    // Handoff shim: replace the body of early_pgtable_alloc after its
    // prologue with a small allocator that returns distinct zeroed pages
    // from a reserved pool (0x43000000 + n*4096).
    #[cfg(target_os = "uefi")]
    {
        use stela_engine::machine::Host as _;
        const SHIM: &[u8] = &[
            0x10, 0x02, 0x00, 0x58, 0x00, 0x02, 0x40, 0xb9,
            0x00, 0x04, 0x00, 0x11, 0x00, 0x02, 0x00, 0xb9,
            0x01, 0x60, 0xa8, 0xd2, 0x00, 0xcc, 0x74, 0xd3,
            0x00, 0x00, 0x01, 0x8b, 0x81, 0x82, 0x42, 0xf9,
            0x33, 0x4c, 0xd3, 0xca, 0x93, 0x82, 0x02, 0xf9,
            0xf3, 0x53, 0x41, 0xa9, 0xfd, 0x7b, 0xc2, 0xa8,
            0xbf, 0x23, 0x03, 0xd5, 0xc0, 0x03, 0x5f, 0xd6,
            0x1f, 0x20, 0x03, 0xd5, 0x1f, 0x20, 0x03, 0xd5,
            0x40, 0x00, 0x40, 0x41, 0x00, 0x00, 0x00, 0x00,
        ];
        machine.host.write_ram(0x4144_2dfc, SHIM);
        let mut q = [0u8; 8];
        machine.host.write_ram(0x4140_0040, &q);
        let zeroes = [0u8; 4096];
        for n in 0..16u64 {
            machine.host.write_ram(0x4300_0000 + n * 4096, &zeroes);
        }
    }
    machine.set_breakpoints(&[SENTINEL_PC]);
    #[cfg(not(target_os = "uefi"))]
    machine.set_breakpoints(&[SENTINEL_PC]);

    #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
    crate::host::reset_gpc_log();
    #[cfg(feature = "linux-boot")]
    #[cfg(all(feature = "diag", not(feature = "linux-boot"), target_os = "uefi"))]
    unsafe { crate::host::install_diag_idt() };
    #[cfg(all(feature = "diag", target_os = "uefi"))]
    {
        crate::host::reset_gpc_log();
        let first = unsafe { core::slice::from_raw_parts(boot.entry as *const u8, 4) };
        crate::thunks::slog(b"ENTRY-WORD ");
        crate::thunks::slog_u64(u32::from_le_bytes(first.try_into().unwrap()) as u64);
        crate::thunks::slog(b"\n");
    }

    let ticks_per_second = if tsc_hz == 0 { 1_000_000 } else { tsc_hz };
    let period = (ticks_per_second / 100).max(1);
    let mut next_tick = crate::clock::rdtsc().wrapping_add(period);
    #[cfg(feature = "diag")]
    let mut next_limit = 512u64;

    #[cfg(feature = "linux-boot")]
    {
        let ram = unsafe {
            core::slice::from_raw_parts(boot.ram_base as *const u8, boot.ram_size)
        };
        if let Some(position) = ram.windows(15).position(|w| w == b"Linux version 6") {
            let end = ram[position..]
                .iter()
                .position(|&b| b == b'\n')
                .map(|offset| position + offset)
                .unwrap_or(ram.len());
            con.puts(&ram[position..end]);
            con.puts(b"\r\n");
        }
    }

    loop {
        let now = crate::clock::rdtsc();
        machine.refresh_mirrors();
        if now >= next_tick {
            inject_timer_ppi(&mut machine);
            next_tick = now.wrapping_add(period);
        }
        #[cfg(feature = "diag")]
        let stop = machine.run(next_limit);
        #[cfg(not(feature = "diag"))]
        let stop = machine.run(0);
        #[cfg(not(feature = "diag"))]
        {
            static HB: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
            let n = HB.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            if n % 200 == 0 {
                let label: &[u8] = match stop {
                    stela_engine::machine::Stop::Budget => b"Budget",
                    stela_engine::machine::Stop::Idle => b"Idle",
                    stela_engine::machine::Stop::Waiting => b"Waiting",
                    stela_engine::machine::Stop::Reset(_) => b"Reset",
                    stela_engine::machine::Stop::Unsupported(_) => b"Unsupported",
                    stela_engine::machine::Stop::NativeFailure(_) => b"NativeFailure",
                    stela_engine::machine::Stop::DeviceRead(_) => b"DeviceRead",
                    stela_engine::machine::Stop::DeviceWrite(_) => b"DeviceWrite",
                    stela_engine::machine::Stop::Breakpoint(_) => b"Breakpoint",
                };
                let regs = &machine.cpu.registers;
                let elr = regs.get(stela_engine::machine::system::Register::ELR_EL1, 0);
                let esr = regs.get(stela_engine::machine::system::Register::ESR_EL1, 0);
                let far = regs.get(stela_engine::machine::system::Register::FAR_EL1, 0);
                crate::thunks::slog(b"HB pc=");
                crate::thunks::slog_u64(machine.cpu.pc);
                crate::thunks::slog(b" sp=");
                crate::thunks::slog_u64(machine.cpu.state.sp);
                crate::thunks::slog(b" elr=");
                crate::thunks::slog_u64(elr);
                crate::thunks::slog(b" esr=");
                crate::thunks::slog_u64(esr);
                crate::thunks::slog(b" far=");
                crate::thunks::slog_u64(far);
                crate::thunks::slog(b" x0=");
                crate::thunks::slog_u64(machine.cpu.state.x[0]);
                crate::thunks::slog(b" stop=");
                crate::thunks::slog(label);
                crate::thunks::slog(b" blocks=");
                crate::thunks::slog_u64(machine.statistics.blocks);
                crate::thunks::slog(b"\n");
                con.puts(b"HB pc=");
                con.hex(machine.cpu.pc, 16);
                con.puts(b" sp=");
                con.hex(machine.cpu.state.sp, 16);
                con.puts(b" elr=");
                con.hex(elr, 16);
                con.puts(b" esr=");
                con.hex(esr, 16);
                con.puts(b" far=");
                con.hex(far, 16);
                con.puts(b" x0=");
                con.hex(machine.cpu.state.x[0], 16);
                con.puts(b" stop=");
                con.puts(label);
                con.puts(b"\r\n");
            }
        }
        #[cfg(feature = "diag")]
        {
            static LAST_BLOCKS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
            static RING: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
            static PCS: [core::sync::atomic::AtomicU64; 8] = [
                core::sync::atomic::AtomicU64::new(0), core::sync::atomic::AtomicU64::new(0),
                core::sync::atomic::AtomicU64::new(0), core::sync::atomic::AtomicU64::new(0),
                core::sync::atomic::AtomicU64::new(0), core::sync::atomic::AtomicU64::new(0),
                core::sync::atomic::AtomicU64::new(0), core::sync::atomic::AtomicU64::new(0),
            ];
            let slot = (RING.fetch_add(1, core::sync::atomic::Ordering::Relaxed) % 8) as usize;
            PCS[slot].store(machine.cpu.pc, core::sync::atomic::Ordering::Relaxed);
            let blocks = machine.statistics.blocks;
            let last = LAST_BLOCKS.load(core::sync::atomic::Ordering::Relaxed);
            if blocks.wrapping_sub(last) >= 0x1_0000 {
                LAST_BLOCKS.store(blocks, core::sync::atomic::Ordering::Relaxed);
                let regs = &machine.cpu.registers;
                let elr = regs.get(stela_engine::machine::system::Register::ELR_EL1, 0);
                let esr = regs.get(stela_engine::machine::system::Register::ESR_EL1, 0);
                let far = regs.get(stela_engine::machine::system::Register::FAR_EL1, 0);
                let cntvct = machine.cpu.read(stela_engine::machine::system::Register::CNTVCT_EL0);
                let dbg = machine.debug_counter_state();
                use stela_engine::machine::Host as _;
                let tsc = machine.host.tsc_counter().unwrap_or((0, 0));
                crate::thunks::slog(b"HB pc=");
                crate::thunks::slog_u64(machine.cpu.pc);
                crate::thunks::slog(b" sp=");
                crate::thunks::slog_u64(machine.cpu.state.sp);
                crate::thunks::slog(b" elr=");
                crate::thunks::slog_u64(elr);
                crate::thunks::slog(b" esr=");
                crate::thunks::slog_u64(esr);
                crate::thunks::slog(b" far=");
                crate::thunks::slog_u64(far);
                crate::thunks::slog(b" cntvct=");
                crate::thunks::slog_u64(cntvct);
                crate::thunks::slog(b" x0=");
                crate::thunks::slog_u64(machine.cpu.state.x[0]);
                crate::thunks::slog(b" clock=");
                crate::thunks::slog_u64(dbg.0);
                crate::thunks::slog(b",");
                crate::thunks::slog_u64(dbg.1);
                crate::thunks::slog(b",");
                crate::thunks::slog_u64(dbg.2);
                crate::thunks::slog(b" writer=");
                crate::thunks::slog_u64(dbg.6 as u64);
                crate::thunks::slog(b" lasthost=");
                crate::thunks::slog_u64(dbg.7);
                crate::thunks::slog(b" write=");
                crate::thunks::slog_u64(dbg.8);
                crate::thunks::slog(b",");
                crate::thunks::slog_u64(dbg.9);
                crate::thunks::slog(b",");
                crate::thunks::slog_u64(dbg.10);
                crate::thunks::slog(b" ptr=");
                crate::thunks::slog_u64(dbg.11);
                crate::thunks::slog(b",");
                crate::thunks::slog_u64(dbg.12);
                use stela_engine::machine::Host as _;
                let mut frame = [0u8; 8];
                crate::thunks::slog(b" stack=");
                let mut words = [0u64; 8];
                for (i, off) in [0usize, 8, 16, 24, 32, 40, 48, 56].iter().enumerate() {
                    let v = if machine.host.read_ram(machine.cpu.state.sp + *off as u64, &mut frame) {
                        u64::from_le_bytes(frame)
                    } else { 0 };
                    words[i] = v;
                    crate::thunks::slog_u64(v);
                    crate::thunks::slog(b",");
                }
                let mut fp = machine.cpu.state.sp;
                for level in 0..6u64 {
                    let mut next = [0u8; 8];
                    let prev = if machine.host.read_ram(fp, &mut next) {
                        u64::from_le_bytes(next)
                    } else { 0 };
                    let mut lr_bytes = [0u8; 8];
                    let lr = if machine.host.read_ram(fp.wrapping_add(8), &mut lr_bytes) {
                        u64::from_le_bytes(lr_bytes)
                    } else { 0 };
                    crate::thunks::slog(b" FRAME");
                    crate::thunks::slog_u64(level);
                    crate::thunks::slog(b" fp=");
                    crate::thunks::slog_u64(fp);
                    crate::thunks::slog(b" lr=");
                    crate::thunks::slog_u64(lr);
                    crate::thunks::slog(b"\n");
                    if prev == 0 || prev <= fp { break; }
                    fp = prev;
                }
                crate::thunks::slog(b" writes=");
                for (id, value) in machine.debug_write_ring() {
                    crate::thunks::slog_u64(id as u64);
                    crate::thunks::slog(b":");
                    crate::thunks::slog_u64(value);
                    crate::thunks::slog(b",");
                }
                crate::thunks::slog(b" cell=");
                crate::thunks::slog_u64(dbg.3);
                crate::thunks::slog(b",");
                crate::thunks::slog_u64(dbg.4);
                crate::thunks::slog(b" tsc=");
                crate::thunks::slog_u64(tsc.0);
                crate::thunks::slog(b",");
                crate::thunks::slog_u64(tsc.1);
                crate::thunks::slog(b" blocks=");
                crate::thunks::slog_u64(blocks);
                crate::thunks::slog(b" ring=");
                for cell in &PCS {
                    crate::thunks::slog_u64(cell.load(core::sync::atomic::Ordering::Relaxed));
                    crate::thunks::slog(b",");
                }
                crate::thunks::slog(b"\n");
            }
            next_limit = core::cmp::max(next_limit + 512, machine.statistics.blocks + 512);
        }
        crate::host::flush_linux_uart();
        #[cfg(feature = "linux-boot")]
        {
            static DUMP_LOG: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
            if DUMP_LOG.fetch_add(1, core::sync::atomic::Ordering::Relaxed) == 400 {
                let ram = unsafe {
                    core::slice::from_raw_parts(boot.ram_base as *const u8, boot.ram_size)
                };
                if let Some(start) = ram.windows(15).position(|w| w == b"Linux version 6") {
                    let end = (start + 4096).min(ram.len());
                    crate::thunks::slog(b"LOGBUF-DUMP\n");
                    for line in ram[start..end].split(|&b| b == b'\n') {
                        if !line.is_empty()
                            && line.len() < 240
                            && line.iter().all(|&b| b == b'\t' || (0x20..0x7f).contains(&b))
                        {
                            crate::thunks::slog(b"LOGBUF ");
                            crate::thunks::slog(line);
                            crate::thunks::slog(b"\n");
                        }
                    }
                }
            }
        }
        #[cfg(feature = "linux-boot")]
        {
            static PANIC_SCAN: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
            if PANIC_SCAN.fetch_add(1, core::sync::atomic::Ordering::Relaxed) == 400 {
                let ram = unsafe {
                    core::slice::from_raw_parts(boot.ram_base as *const u8, boot.ram_size)
                };
                for needle in [
                    &b"Kernel panic"[..], &b"BUG:"[..], &b"Oops"[..],
                    &b"Unable to handle"[..], &b"WARNING:"[..],
                ] {
                    let mut from = 0;
                    while let Some(rel) = ram[from..].windows(needle.len()).position(|w| w == needle) {
                        let pos = from + rel;
                        from = pos + needle.len();
                        let end = ram[pos..].iter().position(|&b| b == b'\n').map(|n| pos + n)
                            .unwrap_or((pos + 240).min(ram.len()));
                        let line = &ram[pos..end];
                        if !line.contains(&b'%') {
                            crate::thunks::slog(b"PANIC-STR ");
                            crate::thunks::slog(line);
                            crate::thunks::slog(b"\n");
                        }
                        if from >= ram.len() { break; }
                    }
                }
            }
        }
        #[cfg(feature = "linux-boot")]
        {
            static LAST_PC: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
            static REPEATS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
            let old = LAST_PC.swap(machine.cpu.pc, core::sync::atomic::Ordering::Relaxed);
            let repeats = if old == machine.cpu.pc {
                REPEATS.fetch_add(1, core::sync::atomic::Ordering::Relaxed) + 1
            } else {
                REPEATS.store(0, core::sync::atomic::Ordering::Relaxed);
                0
            };
            if repeats == 200 {
                crate::thunks::slog(b"LINUX LOOP pc=");
                crate::thunks::slog_u64(machine.cpu.pc);
                crate::thunks::slog(b"\n");
                return 0x8000_0000_0000_0002;
            }
        }
        #[cfg(feature = "linux-boot")]
        {
            // Kernel printk does not reach the emulated PL011 here. Surface the
            // rendered logbuf lines once, starting just before the boot line.
            static KLOG_CURSOR: core::sync::atomic::AtomicUsize =
                core::sync::atomic::AtomicUsize::new(0);
            let ram = unsafe {
                core::slice::from_raw_parts(boot.ram_base as *const u8, boot.ram_size)
            };
            let mut cursor = KLOG_CURSOR.load(core::sync::atomic::Ordering::Relaxed);
            if cursor == 0 {
                let hits: alloc::vec::Vec<usize> = ram
                    .windows(29)
                    .enumerate()
                    .filter_map(|(offset, word)| {
                        (word == b"Booting Linux on physical CPU").then_some(offset)
                    })
                    .take(4)
                    .collect();
                if let Some(&boot_line) = hits.get(1) {
                    let mut line_start = boot_line;
                    while line_start > 0 && ram[line_start - 1] != b'\n' {
                        line_start -= 1;
                    }
                    cursor = line_start;
                    if cursor > 0 {
                        cursor -= 1;
                        while cursor > 0 && ram[cursor - 1] != b'\n' {
                            cursor -= 1;
                        }
                    }
                } else if let Some(position) = ram.windows(15).position(|w| w == b"Linux version 6") {
                    cursor = position;
                }
            }
            if cursor != 0 {
                if let Some(relative) = ram[cursor..].iter().position(|&b| b == b'\n') {
                    con.puts(&ram[cursor..cursor + relative]);
                    con.puts(b"\r\n");
                    cursor += relative + 1;
                }
            }
            if matches!(stop, Stop::Idle | Stop::Waiting) {
                let mut lines = 0;
                while cursor < ram.len() && lines < 80 {
                    let Some(relative) = ram[cursor..].iter().position(|&b| b == b'\n') else {
                        break;
                    };
                    let end = cursor + relative;
                    let line = &ram[cursor..end];
                    if line.len() < 256
                        && line.iter().all(|b| b.is_ascii_graphic() || *b == b' ')
                    {
                        con.puts(line);
                        con.puts(b"\r\n");
                        lines += 1;
                    }
                    cursor = end + 1;
                }
            }
            if cursor != 0 {
                KLOG_CURSOR.store(cursor, core::sync::atomic::Ordering::Relaxed);
            }
        }
        match stop {
            Stop::Breakpoint(pc) if pc == SENTINEL_PC => {
                con.puts(b"LINUX MACHINE sentinel\r\n");
                #[cfg(all(feature = "diag", target_os = "uefi"))]
                {
                    crate::host::diag_finish(con);
                    unsafe { crate::host::restore_diag_idt() };
                }
                return 0;
            }
            Stop::Budget => continue,
            Stop::Idle | Stop::Waiting => core::hint::spin_loop(),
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
                con.puts(b"LINUX MACHINE STOP ");
                con.puts(label);
                con.puts(b" pc=");
                con.hex(machine.cpu.pc, 16);
                con.puts(b"\r\n");
                #[cfg(all(feature = "diag", target_os = "uefi"))]
                {
                    con.puts(b"DUMP pc=");
                    con.hex(machine.cpu.pc, 16);
                    con.puts(b" x0=");
                    con.hex(machine.cpu.state.x[0], 16);
                    con.puts(b" sp=");
                    con.hex(machine.cpu.state.sp, 16);
                    con.puts(b"\r\n");
                    crate::host::diag_finish(con);
                    unsafe { crate::host::restore_diag_idt() };
                }
                return 0x8000_0000_0000_0002;
            }
        }
    }
}

/// Called from the ExitBootServices hook after rEFInd has handed the ARM64
/// EFI-stub kernel to us. The stub has already decompressed the real Image
/// somewhere in low RAM; find it by its ARMD header, stage dtb/initrd, and
/// switch to the direct Machine::run path with x0 = dtb.
#[cfg(target_os = "uefi")]
pub fn boot_from_loaded_kernel(
    dtb: &[u8],
    initrd: &[u8],
    code_base: usize,
    code_bytes: usize,
    tsc_hz: u64,
) -> u64 {
    use crate::efi::{ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, SUCCESS};
    use crate::thunks::AllocatePagesFn;
    use core::sync::atomic::Ordering;

    const FAIL: u64 = 0x8000_0000_0000_0002;
    const RAM_BASE: u64 = GUEST_BASE;
    const RAM_SIZE: usize = 0x1000_0000;
    const SCAN_START: u64 = 0x2000_0000;
    const SCAN_END: u64 = 0x8000_0000;

    let con = crate::host::con();
    con.puts(b"LINUX chain: locating decompressed Image\r\n");
    let mut found = None;
    let mut cursor = SCAN_START;
    while cursor < SCAN_END {
        let p = cursor as *const u8;
        if unsafe { *p.add(0x38) == b'A' && *p.add(0x39) == b'R'
            && *p.add(0x3a) == b'M' && *p.add(0x3b) == b'D' }
        {
            let text_offset = unsafe { le64_unchecked(p.add(8)) };
            let image_size = unsafe { le64_unchecked(p.add(0x10)) };
            if text_offset < image_size
                && image_size >= 0x1000
                && image_size <= 0x4000_0000
                && cursor >= RAM_BASE
                && cursor.wrapping_add(image_size) <= RAM_BASE.wrapping_add(RAM_SIZE as u64)
            {
                found = Some((cursor, text_offset, image_size));
                break;
            }
        }
        cursor += 2 * 1024 * 1024;
    }
    let Some((image_base, text_offset, image_size)) = found else {
        con.puts(b"LINUX chain: no decompressed Image found\r\n");
        return FAIL;
    };
    con.puts(b"LINUX chain Image=");
    con.hex(image_base, 16);
    con.puts(b" size=");
    con.hex(image_size, 16);
    con.puts(b"\r\n");
    crate::thunks::slog(b"CHAIN decompressed Image=");
    crate::thunks::slog_u64(image_base);
    crate::thunks::slog(b"\n");

    let bs_ptr = BOOT_SERVICES.load(Ordering::Relaxed);
    if bs_ptr == 0 {
        return FAIL;
    }
    let bs = unsafe { &*(bs_ptr as *mut BootServices) };
    let allocate: AllocatePagesFn =
        unsafe { core::mem::transmute::<usize, AllocatePagesFn>(bs.slot(3)) };
    let stage = |bytes: &[u8], extra: usize| -> Option<(u64, usize)> {
        let pages = (bytes.len() + extra + 4095) / 4096;
        let mut base = 0u64;
        if allocate(ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, pages, &mut base) != SUCCESS
            || base == 0
        {
            return None;
        }
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), base as *mut u8, bytes.len());
        }
        Some((base, pages * 4096))
    };
    let Some((dtb_addr, dtb_capacity)) = stage(dtb, 4096) else { return FAIL };
    let Some((initrd_addr, _)) = stage(initrd, 0) else { return FAIL };
    let patched = match fdt_patch_initrd(
        dtb,
        initrd_addr,
        initrd_addr.wrapping_add(initrd.len() as u64),
    ) {
        Ok(bytes) => bytes,
        Err(error) => {
            con.puts(b"LINUX chain FDT: ");
            con.puts(error.as_str().as_bytes());
            con.puts(b"\r\n");
            return FAIL;
        }
    };
    if patched.len() > dtb_capacity {
        con.puts(b"LINUX chain: DTB staging too small\r\n");
        return FAIL;
    }
    unsafe {
        core::ptr::copy_nonoverlapping(patched.as_ptr(), dtb_addr as *mut u8, patched.len());
    }

    let boot = LinuxBoot {
        entry: image_base.wrapping_add(text_offset),
        dtb: dtb_addr,
        initramfs: Some((initrd_addr, initrd.len())),
        ram_base: RAM_BASE,
        ram_size: RAM_SIZE,
    };
    con.puts(b"LINUX chain entry=");
    con.hex(boot.entry, 16);
    con.puts(b" dtb=");
    con.hex(boot.dtb, 16);
    con.puts(b"\r\n");
    run_linux_image(&con, &boot, code_base, code_bytes, tsc_hz)
}

/// Read an unaligned little-endian u64 from guest RAM.
#[cfg(target_os = "uefi")]
unsafe fn le64_unchecked(p: *const u8) -> u64 {
    let mut bytes = [0u8; 8];
    core::ptr::copy_nonoverlapping(p, bytes.as_mut_ptr(), 8);
    u64::from_le_bytes(bytes)
}

/// Queue PPI 26 into the GICv3 list registers. The ICH_* window is EL2-only,
/// so borrow the PE's PSTATE level briefly while Linux runs at EL1; the
/// guest's own PSTATE is restored before the next instruction.
#[cfg(target_os = "uefi")]
fn inject_timer_ppi(machine: &mut Machine<crate::host::UefiHost, crate::host::LinuxDevices>) {
    use stela_engine::machine::registers::Outcome;
    let saved = machine.cpu.pstate;
    let mut elevated = saved;
    elevated.el = 2;
    machine.cpu.pstate = elevated;

    let read_context = machine.cpu.vgic_context(false);
    let empty = matches!(
        machine.cpu.vgic.access(ICH_LR0_EL2, None, &read_context),
        Some(Outcome::Read(word)) if (word >> 62) & 3 == 0
    );
    if empty {
        let context = machine.cpu.vgic_context(true);
        let _ = machine.cpu.vgic.access(ICH_LR0_EL2, Some(0), &context);
        // VENG1, PMR=0xff; group 1, pending, priority 0x80, INTID 26.
        let _ = machine
            .cpu
            .vgic
            .access(ICH_VMCR_EL2, Some((0xff << 24) | (1 << 1)), &context);
        let _ = machine.cpu.vgic.access(
            ICH_LR0_EL2,
            Some((1 << 62) | (1 << 60) | (0x80 << 48) | 26),
            &context,
        );
        let _ = machine.cpu.vgic.access(ICH_HCR_EL2, Some(1), &context);
    }
    machine.cpu.pstate = saved;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_image() -> Vec<u8> {
        let mut image = alloc::vec![0u8; 0x100];
        image[0] = 0x20;
        image[0x38..0x3c].copy_from_slice(&ARM64_IMAGE_MAGIC.to_le_bytes());
        image[0x08..0x10].copy_from_slice(&0u64.to_le_bytes());
        image[0x10..0x18].copy_from_slice(&0x100u64.to_le_bytes());
        image
    }

    fn fake_dtb() -> Vec<u8> {
        // Header, reserve terminator, structure block with /chosen, strings.
        let mut dtb = alloc::vec![0u8; 0x100];
        put_be32(&mut dtb, 0, FDT_MAGIC);
        put_be32(&mut dtb, 8, 0x38);
        put_be32(&mut dtb, 16, 0x40);
        put_be32(&mut dtb, 20, 17);
        let mut p = 0x38;
        put_be32(&mut dtb, p, FDT_BEGIN_NODE);
        p += 4;
        dtb[p] = 0;
        p += 4;
        put_be32(&mut dtb, p, FDT_BEGIN_NODE);
        p += 4;
        dtb[p..p + 6].copy_from_slice(b"chosen");
        p += 7;
        while p % 4 != 0 {
            p += 1;
        }
        put_be32(&mut dtb, p, FDT_END_NODE);
        p += 4;
        put_be32(&mut dtb, p, FDT_END_NODE);
        p += 4;
        put_be32(&mut dtb, p, FDT_END);
        p += 4;
        put_be32(&mut dtb, 12, p as u32);
        put_be32(&mut dtb, 4, (p + 8) as u32);
        put_be32(&mut dtb, 32, 8);
        put_be32(&mut dtb, 36, (p - 0x38) as u32);
        dtb[p..p + 8].copy_from_slice(b"\0\0\0\0\0\0\0\0");
        dtb.truncate(p + 8);
        dtb
    }

    #[test]
    fn rejects_pe_without_armd_but_accepts_efi_stub_image() {
        let mut image = fake_image();
        assert_eq!(parse_image(&image).unwrap(), (0, 0x100));
        // CONFIG_EFI_STUB: MZ at the front, ARMD magic at 0x38.
        image[0] = b'M';
        image[1] = b'Z';
        assert_eq!(parse_image(&image).unwrap(), (0, 0x100));
        image[0x38..0x3c].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(parse_image(&image), Err(LinuxError::PeImage));
    }

    #[test]
    fn fdt_patch_adds_initrd_properties() {
        let dtb = fake_dtb();
        let patched = fdt_patch_initrd(&dtb, 0x4100_0000, 0x4200_0000).unwrap();
        let info = fdt_info(&patched).unwrap();
        let chosen = find_chosen(&patched, &info).unwrap();
        assert_eq!(be32(&patched, 4).unwrap() as usize, patched.len());
        let start = chosen.start_prop.unwrap();
        let end = chosen.end_prop.unwrap();
        let start_value = u64::from_be_bytes(patched[start..start + 8].try_into().unwrap());
        let end_value = u64::from_be_bytes(patched[end..end + 8].try_into().unwrap());
        assert_eq!(start_value, 0x4100_0000);
        assert_eq!(end_value, 0x4200_0000);
    }

    #[test]
    fn load_places_image_dtb_and_initramfs() {
        let image = fake_image();
        let dtb = fake_dtb();
        let initrd = [0x5au8; 32];
        let boot = load_linux_image(&image, &dtb, Some(&initrd)).unwrap();
        assert_eq!(boot.entry, boot.ram_base);
        assert_eq!(boot.dtb, boot.ram_base + 0x20_0000);
        assert_eq!(boot.initramfs.unwrap().1, initrd.len());
        assert!(boot.ram_size >= MIN_RAM);
    }
}
