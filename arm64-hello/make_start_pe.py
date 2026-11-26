#!/usr/bin/env python3
"""ARM64 PE probe: LoadImage(embedded hello PE) then StartImage(handle)."""
from pathlib import Path
import struct

ENTRY = 0x1000
SRC = 0x2000
OUT = 0x1000 + 0x80  # after code, before embedded image

hello = Path(__file__).with_name("Shell.efi").read_bytes()
assert len(hello) == 1025

def adr(rd, pc, target):
    off = target - pc
    assert 0 <= off < (1 << 20), hex(off)
    return 0x10000000 | ((off & 3) << 29) | (((off >> 2) & 0x7ffff) << 5) | rd

def ldr(rt, rn, byte_off):
    assert byte_off % 8 == 0
    return 0xF9400000 | ((byte_off // 8) << 10) | (rn << 5) | rt

def orr(rd, rn, rm):
    return 0xAA000000 | (rm << 16) | (rn << 5) | rd

def movz(rd, imm):
    assert imm < 0x10000
    return 0xD2800000 | (imm << 5) | rd

words = []
def add(w): words.append(w); return ENTRY + 4 * (len(words) - 1)

p_mov6   = add(orr(6, 31, 1))          # x6 = SystemTable
add(movz(0, 0))                        # BootPolicy
add(movz(1, 0))                        # ParentHandle
add(movz(2, 0))                        # DevicePath
p_src    = add(adr(3, ENTRY + 16, SRC))  # fixed later
add(movz(4, len(hello)))               # SourceSize
p_out    = add(adr(5, ENTRY + 24, OUT))  # fixed later
add(ldr(7, 6, 96))                     # BootServices
add(ldr(6, 7, 200))                    # LoadImage slot 23
p_blr1   = add(0xD63F00C0)              # blr x6
add(ldr(0, 5, 0))                      # handle = *OUT
add(movz(1, 0))                        # ExitDataSize
add(movz(2, 0))                        # ExitData
add(ldr(6, 7, 208))                    # StartImage slot 24
p_blr2   = add(0xD63F00C0)              # blr x6
add(movz(0, 0))
add(0xD65F03C0)

words[4] = adr(3, p_src, SRC)
words[6] = adr(5, p_out, OUT)

text = b"".join(struct.pack("<I", w) for w in words)
code = bytearray(SRC - ENTRY)
code[:len(text)] = text
code[0x80:0x88] = b"\0" * 8
code[0x1000:0x1000 + len(hello)] = hello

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
struct.pack_into("<II", raw, opt+56, 0x4000, 0x200)
struct.pack_into("<HH", raw, opt+68, 10, 0)
struct.pack_into("<QQQQ", raw, opt+72, 0x100000, 0x1000, 0x100000, 0x1000)
struct.pack_into("<II", raw, opt+108, 16, 0)
sec = opt + 0xF0
raw[sec:sec+5] = b".text\0"
struct.pack_into("<IIII", raw, sec+8, len(code), ENTRY, len(code), 0x200)
struct.pack_into("<I", raw, sec+36, 0x60000020)
raw[0x200:0x200+len(code)] = code
Path(__file__).with_name("start.efi").write_bytes(raw)
print(f"wrote start.efi, blrs at {p_blr1:#x} {p_blr2:#x}")
