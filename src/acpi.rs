//! Minimal ACPI/SMBIOS nameplate tables for the ARM64 guest.
//!
//! No Apple-specific devices are described: the FADT is a reduced-hardware
//! ARM64 table, the DSDT only declares a generic processor object, and the
//! SMBIOS payload carries identification strings. Every table is written into
//! the shared guest arena, so all addresses handed to the EFI configuration
//! table array are flat guest addresses. Construction happens once, during
//! `GuestTables::build`; there is no per-call work.

use crate::efi::Guid;

/// EFI ACPI 2.0 RSDP configuration-table GUID.
/// Standard ACPI 2.0 RSDP GUID (linux/include/linux/efi.h:364).
pub const ACPI_2_0_RSDP: Guid = Guid {
    data1: 0x8868_e871,
    data2: 0xe4f1,
    data3: 0x11d3,
    data4: [0xbc, 0x22, 0x00, 0x80, 0xc7, 0x3c, 0x88, 0x81],
};

/// Legacy ACPI 1.0 configuration-table GUID (points at the same RSDP).
pub const ACPI_1_0: Guid = Guid {
    data1: 0xeb9d_2d30,
    data2: 0x2d88,
    data3: 0x11d3,
    data4: [0x9a, 0x16, 0x00, 0x90, 0x27, 0x3f, 0xc1, 0x4d],
};

/// SMBIOS 3.x configuration-table GUID.
pub const SMBIOS3: Guid = Guid {
    data1: 0xf2fd_1544,
    data2: 0x9794,
    data3: 0x4a2c,
    data4: [0x99, 0x2e, 0xe5, 0xbb, 0xcf, 0x20, 0xe3, 0x94],
};

const RSDP_LEN: usize = 36;
const RSDT_LEN: usize = 36 + 2 * 4;
const XSDT_LEN: usize = 36 + 2 * 8;
const FADT_LEN: usize = 276;
const SMBIOS3_EP_LEN: usize = 31;

/// AML after the DSDT header:
///   Scope (\_SB_) { Device (CPU0) { Name (_HID, "ACPI0007")
///                                   Name (_CID, "ACPI0007")
///                                   Name (_UID, 0) Name (_STA, 0x0F) } }
/// Scope PkgLength 0x38 = 1 + 5 + 50; Device PkgLength 0x30 = 1 + 4 + 43.
const AML: [u8; 57] = [
    0x10, 0x38, 0x5c, 0x5f, 0x53, 0x42, 0x5f, // Scope (\_SB_)
    0x5b, 0x83, 0x30, 0x43, 0x50, 0x55, 0x30, // Device (CPU0)
    0x08, 0x5f, 0x48, 0x49, 0x44, 0x0d, // Name (_HID, "ACPI0007")
    b'A', b'C', b'P', b'I', b'0', b'0', b'0', b'7', 0x00,
    0x08, 0x5f, 0x43, 0x49, 0x44, 0x0d, // Name (_CID, "ACPI0007")
    b'A', b'C', b'P', b'I', b'0', b'0', b'0', b'7', 0x00,
    0x08, 0x5f, 0x55, 0x49, 0x44, 0x00, // Name (_UID, 0)
    0x08, 0x5f, 0x53, 0x54, 0x41, 0x0a, 0x0f, // Name (_STA, 0x0F)
];

const DSDT_LEN: usize = 36 + AML.len();

/// SMBIOS Type 1 (27-byte formatted area + strings) and Type 4 (48-byte
/// formatted area + strings) laid out back to back.
const SMBIOS_T1_LEN: usize = 27;
const SMBIOS_T4_LEN: usize = 48;
const SMBIOS_T1_STRINGS: &[u8] = b"Apple Inc.\0MacBookPro18,4\0\0";
const SMBIOS_T4_STRINGS: &[u8] = b"Apple Inc.\0Apple M1 Pro\0\0";
const SMBIOS_LEN: usize = SMBIOS_T1_LEN + SMBIOS_T1_STRINGS.len()
    + SMBIOS_T4_LEN + SMBIOS_T4_STRINGS.len();

const CONFIG_LEN: usize = 3 * 24;

#[repr(C)]
struct ConfigEntry {
    guid: Guid,
    table: u64,
}

/// Bump-allocate a zeroed, 8-byte-aligned block from the guest arena.
unsafe fn alloc(arena: *mut u8, off: &mut usize, bytes: usize) -> *mut u8 {
    let aligned = (*off + 7) & !7;
    if aligned + bytes > super::ARENA_BYTES {
        return core::ptr::null_mut();
    }
    *off = aligned + bytes;
    let p = arena.add(aligned);
    core::ptr::write_bytes(p, 0, bytes);
    p
}

unsafe fn put(p: *mut u8, off: usize, bytes: &[u8]) {
    core::ptr::copy_nonoverlapping(bytes.as_ptr(), p.add(off), bytes.len());
}

unsafe fn put_u16(p: *mut u8, off: usize, value: u16) {
    put(p, off, &value.to_le_bytes());
}

unsafe fn put_u32(p: *mut u8, off: usize, value: u32) {
    put(p, off, &value.to_le_bytes());
}

unsafe fn put_u64(p: *mut u8, off: usize, value: u64) {
    put(p, off, &value.to_le_bytes());
}

/// ACPI table checksum: the byte at `at` is zero before summing.
unsafe fn seal(p: *mut u8, len: usize, at: usize) {
    p.add(at).write(0);
    let mut sum = 0u8;
    for i in 0..len {
        sum = sum.wrapping_add(p.add(i).read());
    }
    p.add(at).write(0u8.wrapping_sub(sum));
}

/// Common ACPI description-table header (OEM ID is "APPLE " throughout).
unsafe fn header(
    p: *mut u8,
    signature: &[u8; 4],
    len: usize,
    revision: u8,
    table_id: &[u8; 8],
) {
    put(p, 0, signature);
    put_u32(p, 4, len as u32);
    p.add(8).write(revision);
    put(p, 10, b"APPLE ");
    put(p, 16, table_id);
    put_u32(p, 24, 1); // OEM revision
    put(p, 28, b"PHNX"); // Creator ID: PHOENIX
    put_u32(p, 32, 1); // Creator revision
}

unsafe fn build_dsdt(p: *mut u8) {
    header(p, b"DSDT", DSDT_LEN, 2, b"t6000\0\0\0");
    put(p, 36, &AML);
    seal(p, DSDT_LEN, 9);
}

unsafe fn build_fadt(p: *mut u8, dsdt: u64) {
    header(p, b"FACP", FADT_LEN, 6, b"t6000\0\0\0");
    put_u32(p, 40, dsdt as u32); // DSDT
    p.add(114).write(0x10); // Flags bit 20: reduced hardware
    put_u64(p, 140, dsdt); // XDsdt
    seal(p, FADT_LEN, 9);
}

unsafe fn build_root(p: *mut u8, signature: &[u8; 4], len: usize, entries: &[u64], width: usize) {
    header(p, signature, len, 1, b"t6000\0\0\0");
    for (i, &address) in entries.iter().enumerate() {
        let off = 36 + i * width;
        if width == 8 {
            put_u64(p, off, address);
        } else {
            put_u32(p, off, address as u32);
        }
    }
    seal(p, len, 9);
}

unsafe fn build_rsdp(p: *mut u8, rsdt: u64, xsdt: u64) {
    put(p, 0, b"RSD PTR ");
    put(p, 9, b"APPLE ");
    p.add(15).write(2); // revision 2
    put_u32(p, 16, rsdt as u32);
    put_u32(p, 20, RSDP_LEN as u32);
    put_u64(p, 24, xsdt);
    seal(p, 20, 8); // legacy checksum
    seal(p, RSDP_LEN, 32); // extended checksum
}

unsafe fn build_smbios_ep(p: *mut u8, table: u64) {
    put(p, 0, b"_SM3_");
    p.add(6).write(SMBIOS3_EP_LEN as u8);
    p.add(7).write(3); // major
    p.add(8).write(4); // minor
    p.add(9).write(0); // docrev
    p.add(10).write(1); // entry-point revision
    put_u32(p, 12, SMBIOS_LEN as u32);
    put_u64(p, 16, table);
    seal(p, SMBIOS3_EP_LEN, 5);
}

unsafe fn build_smbios(p: *mut u8) {
    // Type 1 — System Information.
    p.add(0).write(1);
    p.add(1).write(SMBIOS_T1_LEN as u8);
    put_u32(p, 2, 0x0100); // handle
    p.add(4).write(1); // Manufacturer = string 1
    p.add(5).write(2); // Product Name = string 2
    let strings = p.add(SMBIOS_T1_LEN);
    put(strings, 0, SMBIOS_T1_STRINGS);

    // Type 4 — Processor Information.
    let cpu = p.add(SMBIOS_T1_LEN + SMBIOS_T1_STRINGS.len());
    cpu.add(0).write(4);
    cpu.add(1).write(SMBIOS_T4_LEN as u8);
    put_u32(cpu, 2, 0x0200); // handle
    cpu.add(5).write(3); // Central Processor
    cpu.add(6).write(2); // Processor Family: Unknown
    cpu.add(7).write(1); // Manufacturer = string 1
    cpu.add(16).write(2); // Version = string 2
    cpu.add(24).write(0x41); // Status: enabled, socket populated
    cpu.add(35).write(8); // Core Count
    cpu.add(36).write(8); // Enabled Core Count
    cpu.add(37).write(8); // Thread Count
    put_u16(cpu, 38, 0x0006); // Characteristics: 64-bit, multi-core
    put_u16(cpu, 40, 0); // Processor Family 2
    put_u16(cpu, 42, 8); // Core Count 2
    put_u16(cpu, 44, 8); // Enabled Core Count 2
    put_u16(cpu, 46, 8); // Thread Count 2
    let cpu_strings = cpu.add(SMBIOS_T4_LEN);
    put(cpu_strings, 0, SMBIOS_T4_STRINGS);
}

/// Build every table into the arena and install the EFI configuration table
/// array. Returns `(guest address, entry count)`; `(0, 0)` on exhaustion.
pub unsafe fn install(arena: *mut u8, alloc_off: &mut usize) -> (u64, usize) {
    let facp = alloc(arena, alloc_off, FADT_LEN);
    let dsdt = alloc(arena, alloc_off, DSDT_LEN);
    let rsdt = alloc(arena, alloc_off, RSDT_LEN);
    let xsdt = alloc(arena, alloc_off, XSDT_LEN);
    let rsdp = alloc(arena, alloc_off, RSDP_LEN);
    let ep = alloc(arena, alloc_off, SMBIOS3_EP_LEN);
    let smbios = alloc(arena, alloc_off, SMBIOS_LEN);
    let config = alloc(arena, alloc_off, CONFIG_LEN);
    if facp.is_null()
        || dsdt.is_null()
        || rsdt.is_null()
        || xsdt.is_null()
        || rsdp.is_null()
        || ep.is_null()
        || smbios.is_null()
        || config.is_null()
    {
        return (0, 0);
    }

    build_dsdt(dsdt);
    build_fadt(facp, dsdt as u64);
    build_root(
        rsdt,
        b"RSDT",
        RSDT_LEN,
        &[facp as u64, dsdt as u64],
        4,
    );
    build_root(
        xsdt,
        b"XSDT",
        XSDT_LEN,
        &[facp as u64, dsdt as u64],
        8,
    );
    build_rsdp(rsdp, rsdt as u64, xsdt as u64);
    build_smbios(smbios);
    build_smbios_ep(ep, smbios as u64);

    let entries = config.cast::<ConfigEntry>();
    let g = [
        ACPI_2_0_RSDP,
        ACPI_1_0,
        SMBIOS3,
    ];
    let tables = [rsdp as u64, rsdp as u64, ep as u64];
    for i in 0..g.len() {
        let e = entries.add(i);
        e.write(ConfigEntry { guid: g[i], table: tables[i] });
        #[cfg(target_os = "uefi")]
        {
            crate::thunks::slog(b"CFG-GUID-FIX idx=");
            crate::thunks::slog_u64(i as u64);
            crate::thunks::slog(b" guid=0x");
            crate::thunks::slog_u64(g[i].data1 as u64);
            crate::thunks::slog(b"\n");
        }
    }
    (config as u64, g.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sum(bytes: &[u8]) -> u8 {
        bytes.iter().fold(0u8, |a, b| a.wrapping_add(*b))
    }

    #[test]
    fn tables_are_checksummed_and_connected() {
        let mut arena = vec![0u8; super::super::ARENA_BYTES];
        let mut off = 2288usize;
        let (config, entries) = unsafe { install(arena.as_mut_ptr(), &mut off) };
        assert_ne!(config, 0);
        assert_eq!(entries, 3);

        let at = |address: u64| -> &[u8] {
            let base = arena.as_ptr() as usize;
            let start = (address as usize).checked_sub(base).unwrap_or_else(|| {
                panic!("address {address:#x} below arena {base:#x}");
            });
            &arena[start..]
        };
        let find = |want: Guid| -> u64 {
            for i in 0..entries {
                let entry = unsafe { &*((config as usize + i * 24) as *const ConfigEntry) };
                if entry.guid.data1 == want.data1
                    && entry.guid.data2 == want.data2
                    && entry.guid.data3 == want.data3
                    && entry.guid.data4 == want.data4
                {
                    return entry.table;
                }
            }
            panic!("missing config table");
        };
        assert_eq!(config as usize + 3 * 24, arena.as_ptr() as usize + off);

        let rsdp = at(find(ACPI_2_0_RSDP));
        assert_eq!(&rsdp[..8], b"RSD PTR ");
        assert_eq!(&rsdp[9..15], b"APPLE ");
        assert_eq!(rsdp[15], 2);
        assert_eq!(sum(&rsdp[..20]), 0);
        assert_eq!(sum(&rsdp[..RSDP_LEN]), 0);
        assert_eq!(find(ACPI_1_0), find(ACPI_2_0_RSDP));

        let xsdt_addr = u64::from_le_bytes(rsdp[24..32].try_into().unwrap());
        // The guest arena sits below 4 GiB; a host test arena does not, so
        // reconstruct the 64-bit RSDT pointer from the high XSDT bits.
        let rsdt_addr = (xsdt_addr & !0xffff_ffffu64)
            | u32::from_le_bytes(rsdp[16..20].try_into().unwrap()) as u64;
        for &(address, width) in &[(rsdt_addr, 4usize), (xsdt_addr, 8usize)] {
            let root = at(address);
            let len = u32::from_le_bytes(root[4..8].try_into().unwrap()) as usize;
            assert_eq!(sum(&root[..len]), 0);
            assert_eq!(&root[10..16], b"APPLE ");
            let mut facp = 0;
            let mut dsdt = 0;
            for i in 0..(len - 36) / width {
                let off = 36 + i * width;
                let value = if width == 8 {
                    u64::from_le_bytes(root[off..off + 8].try_into().unwrap())
                } else {
                    (xsdt_addr & !0xffff_ffffu64)
                        | u32::from_le_bytes(root[off..off + 4].try_into().unwrap()) as u64
                };
                match &at(value)[..4] {
                    b"FACP" => facp = value,
                    b"DSDT" => dsdt = value,
                    _ => panic!("unexpected root entry"),
                }
            }
            assert_ne!(facp, 0);
            assert_ne!(dsdt, 0);
            let facp_bytes = at(facp);
            assert_eq!(sum(&facp_bytes[..FADT_LEN]), 0);
            assert_eq!(&facp_bytes[10..16], b"APPLE ");
            assert_eq!(&facp_bytes[16..24], b"t6000\0\0\0");
            assert_eq!(&facp_bytes[28..32], b"PHNX");
            assert_eq!(facp_bytes[114], 0x10);
            let dsdt_bytes = at(dsdt);
            assert_eq!(sum(&dsdt_bytes[..DSDT_LEN]), 0);
            assert_eq!(&dsdt_bytes[36..36 + AML.len()], &AML);
        }

        let ep = at(find(SMBIOS3));
        assert_eq!(&ep[..5], b"_SM3_");
        assert_eq!(ep[6], SMBIOS3_EP_LEN as u8);
        assert_eq!(sum(ep[..SMBIOS3_EP_LEN].as_ref()), 0);
        let table_addr = u64::from_le_bytes(ep[16..24].try_into().unwrap());
        let table_len = u32::from_le_bytes(ep[12..16].try_into().unwrap()) as usize;
        assert_eq!(table_len, SMBIOS_LEN);
        let smbios = at(table_addr);
        assert_eq!(smbios[0], 1);
        assert_eq!(smbios[1], 27);
        assert_eq!(&smbios[27..27 + SMBIOS_T1_STRINGS.len()], SMBIOS_T1_STRINGS);
        let cpu = 27 + SMBIOS_T1_STRINGS.len();
        assert_eq!(smbios[cpu], 4);
        assert_eq!(smbios[cpu + 1], 48);
        assert_eq!(smbios[cpu + 35], 8);
        assert_eq!(
            &smbios[cpu + 48..cpu + 48 + SMBIOS_T4_STRINGS.len()],
            SMBIOS_T4_STRINGS
        );
    }
}
