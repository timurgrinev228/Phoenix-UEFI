# Boot status snapshot

Date: 2026-11-26. Scope: the `linux-boot` feature on QEMU/OVMF. This is a
snapshot of the current tree, not a claim of real-hardware validation.

## Summary

rEFInd runs, Linux reaches its boot banner, and the counter stall plus the
`brk #0x800` fault are bypassed. An early fixmap/pgtable fault is still
unresolved, so the kernel never reaches `/init` or a getty.

## Working

| Item | Evidence / implementation |
|---|---|
| ARM64 rEFInd 0.14.2 | graphical menu, icons, `refind.conf`; see `docs/refind-main.png`, `docs/refind-about.png`, `docs/demo.mp4` |
| PE32+ load and thunks | `src/pe.rs`, `src/thunks.rs`; `svc` slot immediates bridge AAPCS64 to Win64 |
| rEFInd -> Linux chain | staged Image/DTB/initramfs, deferred handoff out of the nested machine; `LINUX chain ...` logs |
| Linux banner | `Linux version 6.12.115-0-virt (buildozer@build-3-22-aarch64) ...` over serial |
| Guest virtual counter | `mrs cntvct_el0` completed inline from host TSC; no `__delay_cycles` stall |
| BRK shim | `brk #0x800` from `early_pgtable_alloc` resumed via a zeroed-page allocator; `BRK-PATCH #` |
| Fixmap / high-half alias | ARM linear window mapped onto guest RAM; fixmap slot 511 -> zeroed scratch; `LINUX MMU alias=` |
| CR3 / ConOut | new PML4 loaded; ConOut disabled once live, diagnostics on COM1, PL011 drained from bounce DR |
| Builds and tests | `cargo test` 4 passed; `cargo test --features linux-boot` 7 passed |

## Fix inventory

- **Counter** (`crates/stela-compiler`, `crates/stela-engine`): new
  `Operation::CounterRead` and `emit_count` complete `MRS CNTVCT_EL0` from
  the TSC-backed count. `Clock::advance`, `detach_shared_for_native` and
  `clear_native_clamp` keep the native reader off the stale shared/serialized
  clock; the CNTVCT mirror opens from the alias offset unconditionally.
  `debug_counter_state` / `debug_write_ring` feed `HB ...` COM1 diagnostics.
- **BRK shim** (`src/host.rs`, `src/linux.rs`): the exception hook matches
  `class == 0x3c`, `iss == 0x800` at the `early_pgtable_alloc` BRK, rewrites a
  stack slot to `0xffff_8000_8144_2dbc`, sets `x0`/`x5`, and resumes at
  `0xffff_8000_8003_b418`. The 64-byte shim written at `0x4144_2dfc` hands
  out distinct zeroed pages from `0x43000000 + n * 4096`.
- **Fixmap alias** (`src/host.rs::install_linux_mmu`): copies the firmware
  PML4, maps the ARM high-half window over guest RAM, bounces GICD/GICR and
  PL011 MMIO into a serviced RAM area, allocates 8 MiB of zeroed scratch and
  points pdpt slot 511 at it so fixmap stores cannot touch kernel data.
- **CR3 / ConOut** (`src/host.rs`): loads the new PML4 into CR3 and sets
  `LINUX_MMU_READY`; `con()` then returns a null ConOut, `slog` writes go to
  COM1, and `flush_linux_uart()` drains the aliased PL011 DR.
- **rEFInd chain** (`src/main.rs`, `src/thunks.rs`, `src/linux.rs`): rEFInd
  and the raw ARM64 Image are staged through the synthetic firmware; boot
  args patched into the DTB are `console=ttyAMA0,115200 loglevel=4 nosmp`.

## Not working / open

- Linux still faults in early boot after the banner on the fixmap/pgtable
  path; no `Freeing unused kernel memory`, `/init` or getty. Boot is slow and
  fragile.
- No guest GIC distributor/redistributor/ITS model and no xHCI passthrough;
  the board is a minimal PL011/GIC/timer shim with CPU-side ICC only.
- `hw-real` PCIe/APIC/EBS is implemented but unvalidated (GDT/TSS selectors,
  memory-map buffer on `ExitBootServices`, narrow PCI whitelist, WB-mapped
  MMIO config space, incomplete VT-d teardown, APs not parked).
- No audio/Wi-Fi/GPU acceleration and no macOS guest support.

## Verification

```bash
cargo test
cargo test --features linux-boot
cargo build --release --target x86_64-unknown-uefi
cargo build --release --target x86_64-unknown-uefi --features linux-boot
```

No QEMU run was performed for this documentation update. Boot behaviour
above comes from the existing COM1 logs and the current source.

Translator authorship and licences stay with Stela (Tyler Smith); see
`README.md` and `THIRD_PARTY.md`.
