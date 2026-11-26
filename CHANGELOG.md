# Changelog

## Unreleased — 2026-11-26

Work on the `linux-boot` path after the first published snapshot. None of
this has been validated on real hardware; verification is QEMU/OVMF plus
`cargo test` (4 passed) and `cargo test --features linux-boot` (7 passed).

- **Counter**: `mrs cntvct_el0` now completes inline from a host TSC-backed
  count (`Operation::CounterRead`, `emit_count`). The native reader uses a
  per-PE zeroed `Count` detached from the shared serialized clock; stale
  clamps are cleared and the mirror opens from the alias offset
  unconditionally. `__delay_cycles` no longer stalls on a frozen count.
  Added COM1 counter/write-ring diagnostics (`HB ... clock= ...`).
- **BRK shim**: intercept the `brk #0x800` from `early_pgtable_alloc` and
  resume through a hand-written zeroed-page allocator at `0x4144_2dfc`,
  backed by a reserved pool at `0x43000000` (`BRK-PATCH #`).
- **Fixmap alias**: `install_linux_mmu()` aliases the ARM high-half linear
  window onto guest RAM, bounces GIC/PL011 MMIO, and points the fixmap slot
  to 8 MiB of zeroed scratch outside guest RAM (`LINUX MMU alias=`).
- **CR3 / ConOut**: load the new PML4 into CR3 and stop calling ConOut once
  it is live (firmware high half is unmapped); route diagnostics to COM1 and
  drain kernel PL011 output from the bounce DR.
- **rEFInd chain**: stage rEFInd and the raw ARM64 Image/DTB/initramfs via
  the synthetic firmware, defer the boot out of the nested machine, and
  patch `console=ttyAMA0,115200 loglevel=4 nosmp` into the DTB.

Still open: Linux reaches the `Linux version 6.12.115-0-virt` banner but an
early fixmap/pgtable fault remains; no `/init` or getty yet.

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

Known limitation at this snapshot: Linux stops in early boot after the banner
(counter/delay path); no `/init` or getty yet. Real-hardware PCIe/APIC path is
not validated. Superseded by Unreleased above.
