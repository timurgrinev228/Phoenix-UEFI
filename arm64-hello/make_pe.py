#!/usr/bin/env python3
"""Hand-built ARM64 PE32+ that prints one line through ConOut->OutputString.

Instructions (no compiler prologue, so the tiny interpreter can run them):
    ldr x2, [x1,#72]      ; SystemTable->ConOut
    ldr x3, [x2,#8]       ; ConOut->OutputString
    mov x0, x2            ; This
    adr x4, msg
    mov x1, x4            ; String
    blr x3                ; -> svc #46; ret thunk
    mov x0, #0
    ret
"""
from pathlib import Path
import struct

WORDS = [
    0xF9402022,  # ldr x2, [x1,#64]
    0xF9400443,  # ldr x3, [x2,#8]
    0xAA0203E0,  # mov x0, x2
    0x100000A4,  # adr x4, msg  (pc 0x100c -> 0x1020, +20)
    0xAA0403E1,  # mov x1, x4
    0xD63F0060,  # blr x3
    0xD2800000,  # mov x0, #0
    0xD65F03C0,  # ret
]

text = b"".join(struct.pack("<I", w) for w in WORDS)
msg = "HELLO FROM ARM64 THUNK\r\n\0".encode("utf-16-le")
code = text + msg
while len(code) % 8:
    code += b"\0"

FILE_ALIGN = 0x200
SECTION_ALIGN = 0x1000
raw = bytearray(0x200 + ((len(code) + FILE_ALIGN - 1) // FILE_ALIGN) * FILE_ALIGN)

# DOS stub
raw[0:2] = b"MZ"
struct.pack_into("<I", raw, 0x3c, 0x80)

# PE signature + COFF
pe = 0x80
raw[pe:pe + 4] = b"PE\0\0"
struct.pack_into("<HHIIIHH", raw, pe + 4,
                 0xAA64,  # Machine: ARM64
                 1,       # NumberOfSections
                 0, 0, 0,
                 0xF0,    # SizeOfOptionalHeader
                 0x0022)  # Characteristics: EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

# Optional header (PE32+)
opt = pe + 24
struct.pack_into("<HBB", raw, opt, 0x20B, 0, 0)
struct.pack_into("<I", raw, opt + 16, 0x1000)        # AddressOfEntryPoint
struct.pack_into("<I", raw, opt + 20, 0x1000)        # BaseOfCode
struct.pack_into("<Q", raw, opt + 24, 0x140000000)   # ImageBase
struct.pack_into("<II", raw, opt + 32, SECTION_ALIGN, FILE_ALIGN)
struct.pack_into("<HHHHHH", raw, opt + 40, 6, 0, 0, 0, 6, 0)
struct.pack_into("<II", raw, opt + 56, 0x3000, 0x200)  # SizeOfImage, SizeOfHeaders
struct.pack_into("<HH", raw, opt + 68, 10, 0)          # Subsystem: EFI application
struct.pack_into("<QQQQ", raw, opt + 72, 0x100000, 0x1000, 0x100000, 0x1000)
struct.pack_into("<II", raw, opt + 108, 16, 0)         # NumberOfRvaAndSizes

# .text section header
sec = opt + 0xF0
raw[sec:sec + 5] = b".text\0"
struct.pack_into("<IIII", raw, sec + 8,
                 len(code), 0x1000, len(code), 0x200)  # VS, VA, RawSize, RawPtr
struct.pack_into("<I", raw, sec + 36, 0x60000020)      # CODE|EXECUTE|READ

raw[0x200:0x200 + len(code)] = code
Path(__file__).with_name("Shell.efi").write_bytes(raw)
print(f"wrote {len(raw)} bytes, entry=0x1000, msg at 0x1020")
