# rEFInd ARM64 on real x86_64 hardware

This is the deployable FAT32 payload for a real Intel/AMD PC. The firmware
loads `EFI/BOOT/BOOTX64.EFI` as a normal x86_64 UEFI application; inside it,
the Stela translator runs the ARM64 `refind_aa64.efi`, and rEFInd draws its
menu through the translated GOP thunks. No QEMU is involved.

## Contents

```
EFI/
  BOOT/
    BOOTX64.EFI          default: x86_64 UEFI loader + AArch64->x86_64 JIT + rEFInd
    BOOTX64-LINUX.EFI    build with --features linux-boot (direct Linux path)
    BOOTX64-HW.EFI       build with --features hw-real (experimental real-HW takeover)
    BOOTX64-DIAG.EFI     build with --features diag (fault-capture diagnostic)
  arm64/
    refind_aa64.efi      real ARM64 rEFInd 0.14.2
    icons/               rEFInd icon set
    vmlinuz-virt         Alpine ARM64 zboot kernel (EFI-stub)
    initramfs.cpio.gz    Alpine initramfs + minirootfs
    phoenix.dtb          minimal GICv3 / PL011 / timer / PSCI DTB
    refind.conf          timeout 0, icons_dir, Alpine menuentry
startup.nsh              optional fallback launcher
```

## Deploy

1. Format a USB stick as FAT32 (GPT or MBR both work for removable media).
2. Copy the contents of this directory to the USB root, so the stick has
   `/EFI/BOOT/BOOTX64.EFI`.
3. In firmware: disable Secure Boot, disable CSM, enable UEFI boot from USB.
4. Boot the machine and select `UEFI: <USB>` in the boot menu.

Optional fallback from the UEFI Shell:

```
fs0:
cd \EFI\BOOT
BOOTX64.EFI
```

### Diagnostic build (`BOOTX64-DIAG.EFI`)

Use this when `BOOTX64.EFI` prints `MACHINE start entry=...` and then the
screen goes black. It is the same loader with `--features diag`: a minimal
x86_64 IDT is installed around `Machine::run` for #UD (6), #GP (13), #PF (14)
and #SS (12). The current CS is discovered at runtime.

Boot into the UEFI Shell from the same USB stick and run:

```
fs0:
cd \EFI\BOOT
BOOTX64-DIAG.EFI
```

Do not select it as the default boot option; leave `BOOTX64.EFI` untouched.

What appears on screen:

- the normal `PHOENIX ...` / `MACHINE start ...` lines;
- on a host fault, one line printed from the handler before the CPU halts:

```
DIAG vec=14 rip=0x... cr2=0x... err=0x...
```

- if the machine stops normally instead, the same `DIAG` line is printed
  after the stop, followed by `DUMP pc=... x0=... sp=...` for non-breakpoint
  stops;
- `FAULT class=...` lines from `Host::report` are unchanged.

`vec` is the x86 exception number; `rip` is the faulting host instruction;
`cr2` is the faulting linear address for #PF; `err` is the page-fault error
code (0 for the other vectors). Send those four values back with the log.

## Current scope

- rEFInd menu itself works on real hardware through the translation layer.
- Booting Linux from the rEFInd menu needs the `LoadFile2`/ExitBootServices
  chain; that work is still in progress in `uefi-boot`.
- The `hw-real` feature (PCIe/APIC/USB takeover after ExitBootServices) is
  experimental and is NOT part of this default payload.

## Verification on the machine

The loader prints to the firmware console:

```
PHOENIX UEFI -> AARCH64 LOADER
rEFInd - Initializing...
rEFInd - Main Menu
```
