#!/usr/bin/env python3
"""ARM64 PE probe: calls BootServices->LocateProtocol(SimpleFileSystem)."""
from pathlib import Path
import struct

ENTRY = 0x1000
DATA = 0x1080

def adr(rd, pc, target):
    off = target - pc
    assert 0 <= off < (1 << 20), hex(off)
    return 0x10000000 | ((off & 3) << 29) | (((off >> 2) & 0x7ffff) << 5) | rd

def ldr(rt, rn, byte_off):
    assert byte_off % 8 == 0
    return 0xF9400000 | ((byte_off // 8) << 10) | (rn << 5) | rt

def orr(rd, rn, rm):
    return 0xAA000000 | (rm << 16) | (rn << 5) | rd

words = []
def add(w): words.append(w); return ENTRY + 4 * (len(words) - 1)

pc_mov = add(orr(5, 31, 1))            # x5 = SystemTable
pc_guid = add(adr(0, ENTRY + 4, DATA))  # x0 = &GUID  (fixed below)
pc_zero = add(0x52800021)              # mov x1, #0 (Registration)
pc_out = add(adr(2, ENTRY + 12, DATA + 16))
pc_bs = add(ldr(4, 5, 96))             # x4 = BootServices
pc_fn = add(ldr(3, 4, 320))             # x3 = LocateProtocol (slot 38)
pc_blr = add(0xD63F0060)                # blr x3
add(0xD2800000)                         # mov x0, #0
add(0xD65F03C0)                         # ret

# Fix the ADR for the GUID now that its PC is known.
words[1] = adr(0, pc_guid, DATA)

text = b"".join(struct.pack("<I", w) for w in words)
guid = bytes.fromhex("225b4e965964d2118e3900a0c969723b")
code = bytearray(0x90)
code[:len(text)] = text
code[0x80:0x90] = guid
code[0x90:0x98] = b"\0" * 8

FILE_ALIGN, SECTION_ALIGN = 0x200, 0x1000
raw = bytearray(0x200 + ((len(code) + FILE_ALIGN - 1) // FILE_ALIGN) * FILE_ALIGN)
raw[0:2] = b"MZ"
struct.pack_into("<I", raw, 0x3c, 0x80)
pe = 0x80
raw[pe:pe+4] = b"PE\0\0"
struct.pack_into("<HHIIIHH", raw, pe+4, 0xAA64, 1, 0, 0, 0, 0xF0, 0x0022)
opt = pe + 24
struct.pack_into("<HBB", raw, opt, 0x20B, 0, 0)
struct.pack_into("<I", raw, opt+16, ENTRY)
struct.pack_into("<I", raw, opt+20, ENTRY)
struct.pack_into("<Q", raw, opt+24, 0x140000000)
struct.pack_into("<II", raw, opt+32, SECTION_ALIGN, FILE_ALIGN)
struct.pack_into("<II", raw, opt+56, 0x3000, 0x200)
struct.pack_into("<HH", raw, opt+68, 10, 0)
struct.pack_into("<QQQQ", raw, opt+72, 0x100000, 0x1000, 0x100000, 0x1000)
struct.pack_into("<II", raw, opt+108, 16, 0)
sec = opt + 0xF0
raw[sec:sec+5] = b".text\0"
struct.pack_into("<IIII", raw, sec+8, len(code), ENTRY, len(code), 0x200)
struct.pack_into("<I", raw, sec+36, 0x60000020)
raw[0x200:0x200+len(code)] = code
Path(__file__).with_name("probe.efi").write_bytes(raw)
print(f"wrote probe.efi, blr at {pc_blr:#x}")
