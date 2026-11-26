# Phoenix-UEFI

`BOOTX64.EFI` that boots on ordinary x86-64 UEFI firmware, then **translates
ARM64 code at runtime** to run an ARM64 rEFInd boot manager and hand it off to
an ARM64 Linux kernel.

```
x86-64 UEFI firmware
  -> BOOTX64.EFI (this project)
     -> ARM64 rEFInd 0.14.2, translated by Stela
        -> ARM64 Linux 6.12 Alpine (Image + initramfs + DTB)
```

This is a research/compatibility layer, not a production bootloader. It is
being developed on QEMU/OVMF first; the real-hardware slice is experimental.

## Translator: Stela — authorship and licence

The ARM64 -> x86-64 JIT/AOT translator is **Stela** by **Tyler Smith**
(`tylertms`), <https://github.com/tylertms/Stela>, licensed
`GPL-2.0-or-later` plus upstream component licences. Stela is a translation
based Apple Silicon layer for x86-64 PCs: it decodes AArch64/AArch64e
instructions, maps guest registers to host registers, caches translated native
blocks and models Apple silicon hardware.

This repository vendors only the crates needed for the UEFI execution path:

| Crate | Role |
|---|---|
| `crates/stela-engine` | runtime: `Machine`, `Cpu`, `CpuProfile`, `run(...)`, `Stop::*`, MMU and system registers |
| `crates/stela-compiler` | decoder / translator: `TargetCpu::Baseline`, ARM64 decode, x86-64 codegen |
| `crates/stela-contracts` | shared types and `Chip` contracts between compiler and engine |
| `crates/stela-crypto`, `stela-formats`, `stela-fingerprint` | transitive dependencies |

All Stela code remains under its original licence and authorship. Phoenix-UEFI
adds the UEFI host layer (`src/`) and the board model; it does not claim the
translator as its own work. See `THIRD_PARTY.md` and the licence headers in the
vendored crates.

## What works

- **PE32+ loader**: reads `\EFI\arm64\Shell.efi`, checks `machine == AA64`,
  relocates and copies to allocated memory, resolves the entry point.
- **Synthetic UEFI environment**: BootServices thunks, ConOut/ConIn,
  SimpleFileSystem, File, BlockIo, GOP, LoadedImage, LoadFile2, device paths.
  Each thunk encodes its slot in an `svc` immediate and bridges AAPCS64 to
  Win64 (Microsoft x64) ABI.
- **rEFInd 0.14.2 ARM64 boots graphically** in QEMU/OVMF with real icons,
  full tool row, and working Esc refresh. Screenshot: `docs/refind-main.png`,
  `docs/refind-about.png`; video: `docs/demo.mp4`.

<video src="docs/demo.mp4" controls width="800"></video>
- **Linux handoff**: rEFInd selects the Alpine entry, the loader defers the
  boot out of the nested machine, and the raw ARM64 Image is placed at
  `0x40000000` with DTB/initramfs. Serial output shows:

  ```
  Linux version 6.12.115-0-virt (buildozer@build-3-22-aarch64) ...
  ```

- **No Apple AIC/ISP/SMC/DCP/AGX emulation**: only ACPI/SMBIOS nameplate
  spoofing (`Apple Inc.`, `MacBookPro18,4`, `Apple M1 Pro`), 4 KiB pages.
- Builds and tests: `cargo test` (4 passed), `cargo test --features linux-boot`
  (7 passed), release builds for `default`, `linux-boot`, `diag`, `hw-real`.

## What does **not** work yet

- Linux stops in early boot after the banner: the `brk #0x800` /
  `__create_pgd_mapping_locked` fault is bypassed, but the virtual counter
  (`mrs cntvct_el0`) stalls `__delay_cycles`, so the kernel has not reached
  `Freeing unused kernel memory`, `/init` or a getty. Boot is slow and fragile.
- No guest GIC distributor/redistributor/ITS model and no xHCI passthrough:
  `stela-engine` only models the CPU-side ICC virtual interface. The Linux
  device model here is a minimal PL011/GIC/timer shim (`src/host.rs`).
- `hw-real` PCIe/APIC/EBS slice is implemented but not validated on real
  hardware. Known blockers: GDT/TSS selector layout, fixed memory-map buffer
  on `ExitBootServices`, PCI whitelist too narrow for Intel iGPU/SATA/LPC,
  PCI config space on WB-mapped MMIO, incomplete VT-d teardown, APs not parked.
- No audio/Wi-Fi/GPU acceleration; no macOS guest support.

## Repository layout

- `src/` — UEFI entry, thunks, host/device model, Linux loader, ACPI/SMBIOS,
  real-hardware slice.
- `crates/` — vendored Stela runtime and compiler.
- `dts/` — device tree source for the virtual board.
- `esp/` — local QEMU test ESP (rEFInd, ARM64 Linux, icons).
- `refind-real-hw/` — standalone payload folder for the 128 GB USB stick.
- `docs/` — screenshots and demo.

## Build

```bash
cargo test
cargo build --release --target x86_64-unknown-uefi
cargo build --release --target x86_64-unknown-uefi --features linux-boot
```

Named binaries are used because Cargo overwrites the same output for all
feature sets: `BOOTX64.EFI`, `BOOTX64-LINUX.EFI`, `BOOTX64-HW.EFI`.

## QEMU run (Linux chain)

```bash
cd uefi-boot
cp target/x86_64-unknown-uefi/release/phoenix-uefi-boot.efi \
   ./chain-esp-now/EFI/BOOT/BOOTX64.EFI
qemu-system-x86_64 -enable-kvm -machine q35 -cpu host -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=OVMF_CODE.4m.fd \
  -drive if=pflash,format=raw,file=./chain-gtk-vars.fd \
  -drive format=raw,file=fat:rw:./chain-esp-now \
  -display gtk -k en-us -serial file:./linux-window.log \
  -monitor unix:./linux-mon.sock,server,nowait
```

## Licence

Phoenix-UEFI glue code: GPL-3.0 (see `LICENSE`). Vendored Stela crates retain
their original GPL-2.0-or-later / component licences. rEFInd and Linux are
distributed under their own licences; their binaries are not included in the
source tree.
