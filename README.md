# Phoenix-UEFI

`BOOTX64.EFI` that boots on ordinary x86-64 UEFI firmware, then **translates
ARM64 code at runtime** to run an ARM64 rEFInd boot manager and hand it off to
an ARM64 Linux kernel.

```
x86-64 UEFI firmware
  -> BOOTX64.EFI (this project)
     -> ARM64 rEFInd 0.14.2, translated by Stambha
        -> ARM64 Linux 6.12 Alpine (Image + initramfs + DTB)
```

This is a research/compatibility layer, not a production bootloader. It is
being developed on QEMU/OVMF first; the real-hardware slice is experimental.

Current state: the rEFInd chain works and the ARM64 Alpine kernel boots
through memory/NUMA, SLUB, RCU, GICv3 and timer init, reaches `rest_init`,
switches context, starts `kthreadd` and enters `init_mm_internals()`. It still
dies before `Run /init` because host-supplied pages inside guest RAM are being
reused by the buddy allocator, which corrupts `struct page` metadata. See
`docs/STATUS.md` for the full snapshot and the active fix.

## Translator: Stambha — authorship and licence

The ARM64 -> x86-64 JIT/AOT translator is **Stambha** by **Garvit Surana**
(`garvitsurana271`), <https://github.com/garvitsurana271/stambha>, version
0.6.2, licensed `GPL-2.0-or-later` plus upstream component licences. Stambha
continues **Stela** by **Tyler Smith** (`tylertms`),
<https://github.com/tylertms/Stela>; the vendored crates keep their original
`stela-*` package names and licence headers. Like Stela, Stambha decodes
AArch64/AArch64e instructions, maps guest registers to host registers, caches
translated native blocks and models Apple silicon hardware. Its own
measurements put it about 1.5x ahead of Stela 0.5.0 on the same workload.

This repository vendors only the crates needed for the UEFI execution path:

| Crate | Role |
|---|---|
| `crates/stela-engine` | runtime: `Machine`, `Cpu`, `CpuProfile`, `run(...)`, `Stop::*`, MMU and system registers |
| `crates/stela-compiler` | decoder / translator: `TargetCpu::Baseline`, ARM64 decode, x86-64 codegen |
| `crates/stela-contracts` | shared types and `Chip` contracts between compiler and engine |
| `crates/stela-crypto`, `stela-formats`, `stela-fingerprint` | transitive dependencies |

All Stambha and Stela code remains under its original licence and authorship.
Phoenix-UEFI adds the UEFI host layer (`src/`) and the board model; it does not
claim the translator as its own work. See `THIRD_PARTY.md` and the licence
headers in the vendored crates.

## What works

- **PE32+ loader**: reads `\EFI\arm64\Shell.efi`, checks `machine == AA64`,
  relocates and copies to allocated memory, resolves the entry point.
- **Synthetic UEFI environment**: BootServices thunks, ConOut/ConIn,
  SimpleFileSystem, File, BlockIo, GOP, LoadedImage, LoadFile2, device paths.
  Each thunk encodes its slot in an `svc` immediate and bridges AAPCS64 to
  Win64 (Microsoft x64) ABI.
- **rEFInd chain**: the staged ARM64 rEFInd 0.14.2 image is loaded through the
  synthetic firmware (icons and `refind.conf` resolve from its own directory).
  Selecting the Alpine entry defers the boot out of the nested machine; the
  raw ARM64 Image is staged with DTB/initramfs and placed at `0x40000000`.
  Boot arguments are patched into the DTB as
  `console=ttyAMA0,115200 loglevel=4 nosmp` (uniprocessor boot, synchronous
  printk on the emulated PL011).
- **Linux boot milestones** (all observed in `__log_buf` on the current
  `linux-boot` build):
  - `Linux version 6.12.115-0-virt ...`, `efi: EFI v2.7 by EDK II`
  - ACPI 2.0 / SMBIOS 3.0, NUMA node 0, `psci: PSCIv1.1`, percpu, embedded
    alternatives, dentry/inode caches, `Built 1 zonelists`, SWIOTLB
  - `SLUB: HWalign=64, Order=0-3, MinObjects=0, CPUs=1, Nodes=1`, RCU
    tasks/trace, `NR_IRQS: 64`, GICv3 (256 SPIs), `arch_timer` at 62.5 MHz
  - `rest_init`, first context switch, `kthreadd`, `init_mm_internals()`
- **Early-boot fixes** (all on the `linux-boot` path):
  - **Guest counter**: `mrs cntvct_el0` is decoded as `CounterRead` and
    completed inline from a host TSC-backed count.
  - **PSCI / timer / GIC**: `hvc #0` is emulated without taking an EL2
    exception; core PPI 26 is acknowledged with EOI-clear to stop the timer
    interrupt storm.
  - **Fixmap / high-half alias**: `install_linux_mmu()` maps the ARM linear
    window over guest RAM, bounces GIC/PL011 MMIO to serviced RAM, and points
    fixmap slot 511 at zeroed scratch outside guest RAM.
  - **CR3 / ConOut**: the new PML4 is loaded into CR3; once live, `con()`
    returns a null ConOut and diagnostics go to COM1 via `slog`.
  - **Slab / ptrauth / NUMA**: `VTPAGE-FIX` reconstructs `struct page *`
    without truncation; ptrauth keys installation is a safe no-op; NUMA
    cpumask allocation returns a real zeroed mask instead of NULL.
- **No Apple AIC/ISP/SMC/DCP/AGX emulation**: only ACPI/SMBIOS nameplate
  spoofing (`Apple Inc.`, `MacBookPro18,4`, `Apple M1 Pro`), 4 KiB pages.
- Builds and tests: `cargo test` (22 passed),
  `cargo test -p stela-formats` (65 passed), release builds for the default
  Linux chain, `diag` and `hw-real`.

## Screenshots and demo

ARM64 rEFInd 0.14.2 running inside the translated synthetic firmware:

![rEFInd ARM64 main menu](docs/refind-main.png)

![rEFInd ARM64 about dialog](docs/refind-about.png)

[Download / watch the QEMU demo video (MP4)](docs/demo.mp4)

## What does **not** work yet

- Linux still stops before `Memory:`, `Run /init` and getty. The current
  failure is allocator metadata corruption: `__rmqueue_pcplist` reports a
  broken `struct page` list (a saved `finish_task_switch` return address shows
  up where `lru.prev` belongs), then `deactivate_slab` dereferences a NULL
  `kmem_cache_node`. Page tables, sparse usemaps, cpumasks and node data are
  supplied from host pools inside guest RAM; the DTB now reserves those ranges
  so memblock cannot hand them out again. This fix is under test.
- A guest `brk #0x800` inside the list-debug warning can make the x86 host
  take a #UD while unwinding; the BRK exit path needs to be hardened.
- Boot is slow and fragile: roughly 8 million translated guest blocks in
  9 minutes on QEMU/KVM, versus a native ARM64 QEMU getty in 2-3 seconds. The
  cost is the ~250 host breakpoints used for pointer translation plus
  shadow-MMU exits. `HB`, `LOGBUF` and `PANIC-STR` diagnostics go to COM1.
- No guest GIC distributor/redistributor/ITS model and no xHCI passthrough:
  `stela-engine` only models the CPU-side ICC virtual interface. The Linux
  device model here is a minimal PL011/GIC/timer shim (`src/host.rs`).
- `hw-real` PCIe/APIC/EBS slice is implemented but not validated on real
  hardware. Known blockers: GDT/TSS selector layout, fixed memory-map buffer
  on `ExitBootServices`, PCI whitelist too narrow for Intel iGPU/SATA/LPC,
  PCI config space on WB-mapped MMIO, incomplete VT-d teardown, APs not parked.
- No audio/Wi-Fi/GPU acceleration; no macOS guest support.

## Development notes

Most of the work is a fixed loop: run, catch the first bad guest PC, compare it
with a native ARM64 run, apply one exact-PC fix, rebuild and repeat.

- **Host hooks** live in `src/linux.rs` as `const *_PC` values tied to the
  matching `System.map` for the Alpine kernel. Each hook either rewrites one
  register or instruction at a known call site. Global register normalization and
  chain-wide recompilation are deliberately avoided; they hide the first
  divergent field instead of fixing it.
- **Guest log**: COM1 stops being a reliable cursor after SWIOTLB. The real
  kernel log is read from `__log_buf` at the stable guest VA
  `0xffff80008187a000` with GDB, then checked for milestones and Oops text.
- **Native ground truth**: the same Alpine Image/DTB/initramfs is booted under
  `qemu-system-aarch64 -machine virt -cpu cortex-a57` and paused in GDB at the
  failing guest PC. Registers and memory are compared before choosing a fix.
- **Kernel image**: a decompressed kernel ELF at VMA `0xffff800080000000`
  (keep it outside the repository, for example `build/origdecomp.elf`) is used
  with `aarch64-linux-gnu-objdump` to read the exact instruction around each
  hook.
- **Bisect by first divergence**: a fix is kept only if the boot reaches a new
  milestone without earlier warnings. The current bug list is ordered by the
  first corrupted structure, not by the eventual panic.

## Repository layout

- `src/` — UEFI entry, thunks, host/device model, Linux loader, ACPI/SMBIOS,
  real-hardware slice.
- `crates/` — vendored Stambha runtime and compiler (original `stela-*` names).
- `dts/` — device tree source for the virtual board.
- `esp/` — local QEMU test ESP (rEFInd, ARM64 Linux, icons); created by the
  developer and ignored by git.
- `docs/` — screenshots, demo, and `STATUS.md` (boot-status snapshot with the
  current blocker and fix inventory).

## Build

UEFI firmware only loads PE32+ images with the UEFI ABI, so the target is
`x86_64-unknown-uefi`; a plain `x86_64`/Linux triple produces an ELF the
firmware cannot boot. The aliases in `.cargo/config.toml` keep it short:

```bash
cargo uefi        # release, Linux chain (default feature)
cargo uefi-diag   # diagnostics slice
cargo uefi-hw     # real-hardware slice
cargo test
```

`linux-boot` is a default feature, so `cargo uefi` is the Linux chain.
`diag` adds diagnostics, and `hw-real` is the real-hardware slice.

Named binaries are used because Cargo overwrites the same output for all
feature sets: `BOOTX64.EFI`, `BOOTX64-LINUX.EFI`, `BOOTX64-HW.EFI`.

## QEMU run (Linux chain)

Run everything from the repository root. The ESP (`esp/`) must already contain
the ARM64 rEFInd payload, the Alpine `Image`, DTB and initramfs; the command
below only installs this project as the x86 boot entry.

```bash
mkdir -p esp/EFI/BOOT
cp target/x86_64-unknown-uefi/release/phoenix-uefi-boot.efi \
   esp/EFI/BOOT/BOOTX64.EFI
cp /usr/share/edk2/x64/OVMF_VARS.4m.fd OVMF_VARS.fd

qemu-system-x86_64 -enable-kvm -machine q35 -cpu host -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/edk2/x64/OVMF_CODE.4m.fd \
  -drive if=pflash,format=raw,file=OVMF_VARS.fd \
  -drive format=raw,file=fat:rw:esp \
  -display gtk -k en-us \
  -serial file:serial.log \
  -monitor unix:monitor.sock,server,nowait
```

On distributions that keep OVMF elsewhere, substitute the matching
`OVMF_CODE*.fd` path (for example `/usr/share/OVMF/` or
`/usr/share/edk2/ovmf/`). `OVMF_VARS.fd`, `esp/`, `serial.log` and the monitor
socket are all repository-local and covered by `.gitignore`.

The kernel log is not read from `serial.log` once SWIOTLB is active; use the
`__log_buf` dump procedure described in `docs/STATUS.md`.

## Licence

Phoenix-UEFI glue code: GPL-3.0 (see `LICENSE`). Vendored Stambha/Stela crates
retain their original GPL-2.0-or-later / component licences. rEFInd and Linux are
distributed under their own licences; their binaries are not included in the
source tree.
