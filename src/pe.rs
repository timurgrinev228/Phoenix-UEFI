//! Tiny PE32+ reader: sections and IMAGE_REL_BASED_DIR64 base relocations.
//! Enough to place `refind_aa64.efi` / `Shell.efi` in flat UEFI memory.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeInfo {
    pub machine: u16,
    pub entry_rva: u32,
    pub image_base: u64,
    pub size_of_image: u32,
    pub size_of_headers: u32,
    pub section_count: u16,
    pub reloc_rva: u32,
    pub reloc_size: u32,
}

fn u16at(b: &[u8], off: usize) -> Option<u16> {
    let s = b.get(off..off + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}
fn u32at(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
fn u64at(b: &[u8], off: usize) -> Option<u64> {
    let s = b.get(off..off + 8)?;
    Some(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

pub fn parse(b: &[u8]) -> Option<PeInfo> {
    if b.get(0..2) != Some(&[b'M', b'Z'][..]) {
        return None;
    }
    let pe = u32at(b, 0x3c)? as usize;
    if b.get(pe..pe + 4) != Some(&[b'P', b'E', 0, 0][..]) {
        return None;
    }
    let coff = pe + 4;
    let machine = u16at(b, coff)?;
    let section_count = u16at(b, coff + 2)?;
    let optional_size = u16at(b, coff + 16)? as usize;
    let opt = coff + 20;
    if u16at(b, opt)? != 0x20b || optional_size < 112 {
        return None; // PE32+, not PE32
    }
    let entry_rva = u32at(b, opt + 16)?;
    let image_base = u64at(b, opt + 24)?;
    let size_of_image = u32at(b, opt + 56)?;
    let size_of_headers = u32at(b, opt + 60)?;
    let ndirs = u32at(b, opt + 108)? as usize;
    let reloc_rva = if ndirs > 5 { u32at(b, opt + 112 + 5 * 8)? } else { 0 };
    let reloc_size = if ndirs > 5 { u32at(b, opt + 112 + 5 * 8 + 4)? } else { 0 };
    Some(PeInfo {
        machine,
        entry_rva,
        image_base,
        size_of_image,
        size_of_headers,
        section_count,
        reloc_rva,
        reloc_size,
    })
}

/// Copy headers + sections into `dest`, then apply DIR64 relocations for
/// `delta = dest_base - image_base`. Returns the entry RVA.
pub fn load(b: &[u8], dest: &mut [u8], image_base: u64, dest_base: u64) -> Option<u32> {
    let info = parse(b)?;
    let size = info.size_of_image as usize;
    if dest.len() < size || size == 0 {
        return None;
    }
    let pe = u32at(b, 0x3c)? as usize;
    let opt = pe + 4 + 20;
    let headers = info.size_of_headers as usize;
    if headers > size {
        return None;
    }
    dest[..headers].copy_from_slice(b.get(..headers)?);

    let mut sec = opt + optional_size(b, pe)?;
    for _ in 0..info.section_count {
        let raw_size = u32at(b, sec + 16)? as usize;
        let raw_ptr = u32at(b, sec + 20)? as usize;
        let virt_size = u32at(b, sec + 8)? as usize;
        let virt_addr = u32at(b, sec + 12)? as usize;
        if virt_size != 0 && virt_addr.checked_add(virt_size)? <= size {
            if raw_size != 0 {
                let src = b.get(raw_ptr..raw_ptr + raw_size)?;
                let n = core::cmp::min(raw_size, virt_size);
                dest[virt_addr..virt_addr + n].copy_from_slice(&src[..n]);
            }
            // BSS tail is already zero if dest came from a zeroed allocation.
        }
        sec += 40;
    }

    let delta = dest_base.wrapping_sub(image_base) as i64;
    if delta != 0 && info.reloc_rva != 0 && info.reloc_size != 0 {
        let mut off = info.reloc_rva as usize;
        let end = off + info.reloc_size as usize;
        while off + 8 <= end && off + 8 <= size {
            let page = u32at(dest, off)? as usize;
            let block = u32at(dest, off + 4)? as usize;
            if block < 8 || block > size || off + block > end {
                return None;
            }
            let mut e = off + 8;
            while e + 2 <= off + block {
                let word = u16at(dest, e)?;
                let kind = word >> 12;
                let low = (word & 0xfff) as usize;
                if kind == 10 {
                    // IMAGE_REL_BASED_DIR64
                    let at = page.checked_add(low)?;
                    let cur = u64at(dest, at)?;
                    let next = cur.wrapping_add(delta as u64);
                    dest[at..at + 8].copy_from_slice(&next.to_le_bytes());
                } else if kind != 0 {
                    return None; // unsupported relocation type
                }
                e += 2;
            }
            off += block;
        }
    }
    Some(info.entry_rva)
}

fn optional_size(b: &[u8], pe: usize) -> Option<usize> {
    let v = u16at(b, pe + 4 + 16)?;
    Some(v as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_pe(base: u64) -> Vec<u8> {
        let mut b = vec![0u8; 512];
        b[0] = b'M';
        b[1] = b'Z';
        b[0x3c..0x40].copy_from_slice(&64u32.to_le_bytes());
        b[64..68].copy_from_slice(&[b'P', b'E', 0, 0]);
        // COFF: machine AA64, 0 sections, optional size 240
        b[68..70].copy_from_slice(&0xaa64u16.to_le_bytes());
        b[70..72].copy_from_slice(&0u16.to_le_bytes());
        b[84..86].copy_from_slice(&240u16.to_le_bytes());
        let opt = 88;
        b[opt..opt + 2].copy_from_slice(&0x20bu16.to_le_bytes());
        b[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes());
        b[opt + 24..opt + 32].copy_from_slice(&base.to_le_bytes());
        b[opt + 56..opt + 60].copy_from_slice(&0x3000u32.to_le_bytes());
        b[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes());
        b[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
        b
    }

    #[test]
    fn parses_aa64_pe32plus() {
        let p = parse(&minimal_pe(0x140000000)).unwrap();
        assert_eq!(p.machine, 0xaa64);
        assert_eq!(p.entry_rva, 0x1000);
        assert_eq!(p.image_base, 0x140000000);
        assert_eq!(p.size_of_image, 0x3000);
    }

    #[test]
    fn applies_dir64_relocation() {
        let b = minimal_pe(0x140000000);
        let mut dest = vec![0u8; 0x3000];
        // one relocation block at RVA 0x1000: page 0x2000, size 8, one DIR64
        let opt = 88;
        let reloc = opt + 112 + 5 * 8;
        let block = 0x1000usize;
        dest[block..block + 4].copy_from_slice(&0x2000u32.to_le_bytes());
        dest[block + 4..block + 8].copy_from_slice(&12u32.to_le_bytes());
        dest[block + 8..block + 10].copy_from_slice(&(10u16 << 12).to_le_bytes());
        dest[0x2000..0x2008].copy_from_slice(&0x140001234u64.to_le_bytes());
        // patch PE header in `b` to advertise the relocation directory
        let mut b = b;
        b[reloc..reloc + 4].copy_from_slice(&0x1000u32.to_le_bytes());
        b[reloc + 4..reloc + 8].copy_from_slice(&12u32.to_le_bytes());
        let entry = load(&b, &mut dest, 0x140000000, 0x100000000).unwrap();
        assert_eq!(entry, 0x1000);
        assert_eq!(u64::from_le_bytes(dest[0x2000..0x2008].try_into().unwrap()), 0x100001234);
    }
}
