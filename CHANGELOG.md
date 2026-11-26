# Changelog

## v0.1.0 — 2026-11-26

First published snapshot of the Phoenix-UEFI experiments.

- x86-64 UEFI `BOOTX64.EFI` host and synthetic ARM64 UEFI thunks.
- Vendored Stela translator crates (`stela-engine`, `stela-compiler`,
  `stela-contracts` and dependencies) for AArch64 -> x86-64 JIT/AOT.
- ARM64 rEFInd 0.14.2 graphical menu in QEMU/OVMF, including icons and
  refresh.
- Deferred rEFInd -> Linux handoff; raw ARM64 Alpine kernel reaches
  `Linux version 6.12.115-0-virt`.
- ACPI/SMBIOS nameplate, 4 KiB pages, minimal PL011/GIC/timer board.
- Experimental `linux-boot`, `diag` and `hw-real` feature slices.

Known limitation: Linux currently stops in early boot after the banner
(counter/delay path); no `/init` or getty yet. Real-hardware PCIe/APIC path is
not validated.
