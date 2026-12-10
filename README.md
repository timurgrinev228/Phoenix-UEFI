# Phoenix-UEFI

`BOOTX64.EFI` that boots on ordinary x86-64 UEFI firmware, then **translates
ARM64 code at runtime** to enter an ARM64 Linux kernel directly. The kernel
payload is the raw `Image`; rEFInd stays on the ESP only as a fallback when
the direct files are missing.

```
x86-64 UEFI firmware
  -> BOOTX64.EFI (this project)
     -> ARM64 Linux 6.12 Alpine raw Image (translated by Stambha)
        -> /sbin/init -> interactive shell on ttyAMA0
```

This is a research/compatibility layer, not a production bootloader. It is
developed on QEMU/OVMF; the real-hardware slice is implemented but not
validated.

Current state: the direct chain works on QEMU. `BOOTX64.EFI` reads
`\EFI\arm64\Image`, `phoenix.dtb` and the initramfs, enters the kernel and
reaches an interactive `~ #` shell on the emulated PL011. `echo`, `uname -a`,
`ls /`, `fastfetch` and repeated prompts have been verified over a plain
serial pty; a pasted command may need ordinary typing pace because the
receive path is one byte per interrupt. The ARM64 kernel itself is unmodified;
the host applies a small set of exact-PC hooks listed in `docs/STATUS.md`.

On this QEMU/OVMF host a cold boot reaches the prompt in roughly 10 s and
`fastfetch` prints in about 2 s. That is 4-5x faster than the same chain
managed before the code-arena, slice and tracing fixes described in
`docs/STATUS.md`.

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

- **PE32+ loader (fallback)**: reads `\EFI\arm64\Shell.efi`, checks
  `machine == AA64`, relocates and copies to allocated memory, resolves the
  entry point.
- **Synthetic UEFI environment**: BootServices thunks, ConOut/ConIn,
  SimpleFileSystem, File, BlockIo, GOP, LoadedImage, LoadFile2, device paths.
  Each thunk encodes its slot in an `svc` immediate and bridges AAPCS64 to
  Win64 (Microsoft x64) ABI.
- **Direct Linux boot**: reads `\EFI\arm64\Image`, `phoenix.dtb` and
  `initramfs.cpio.gz`, patches the DTB bootargs, copies the raw Image to
  `0x40000000` and enters it. Firmware's watchdog is disabled first because
  the raw handoff never calls `ExitBootServices`.
- **rEFInd fallback**: if the direct payload is missing, the staged ARM64
  rEFInd 0.14.2 image still runs through the synthetic firmware (icons and
  `refind.conf` resolve from its own directory), selects the Alpine entry and
  hands the chain back to the raw Image path. `efi-stub-boot` remains off.
- **Linux userspace**: initramfs `/init` mounts the pseudo-filesystems and
  execs `/sbin/init`; `inittab` starts a shell on `ttyAMA0`. The console
  reaches `~ # `, accepts typed commands, executes them and prompts again.
- **Early-boot fixes**: guest virtual counter from host TSC; PSCI `hvc #0`
  emulated without an EL2 exception; timer PPI 26 EOI-clear; GICv3 and PL011
  MMIO bounced to serviced RAM; fixmap slot 511 pointed at scratch outside
  guest RAM; CR3 switched to the generated PML4; slab/ptrauth/NUMA fixes.
- **Console plumbing**: PL011 transmit is forwarded at the six kernel store
  sites so bursts are not overwritten in the one-byte mailbox. Receive is
  delivered at the `pl011_read(DR)` instruction inside `pl011_fifo_to_tty`,
  with a per-byte interrupt. The line editor's `ESC[6n` cursor query is
  answered in one interrupt (`ESC[1;1R`) inside its 50 ms parser window.
- **Private boot stack**: the loader runs on a 2 MiB UEFI-allocated stack.
  This is required by current EDK II builds whose 128 KiB DxeCore stack is
  overrun by the translated guest; without it the system OVMF crashes
  in unrelated firmware code.
- **No Apple AIC/ISP/SMC/DCP/AGX emulation**: only ACPI/SMBIOS nameplate
  spoofing (`Apple Inc.`, `MacBookPro18,4`, `Apple M1 Pro`), 4 KiB pages,
  CnP disabled, and no AES/SHA/LSE requirement imposed on the guest.
- Builds: `cargo uefi`, `cargo uefi-hw`, `cargo test`.

## Screenshots and demo

The optional rEFInd fallback still runs inside the translated synthetic
firmware when the direct payload is absent:

![rEFInd ARM64 main menu](docs/refind-main.png)

![rEFInd ARM64 about dialog](docs/refind-about.png)

[Download / watch the QEMU demo video (MP4)](docs/demo.mp4)

The Linux serial session, from boot to executed commands, is captured as
text in `docs/shell-session.txt`.

## What does **not** work yet

- The console and receive hooks are exact PCs for this one Alpine
  `6.12.115-0-virt` build. A different kernel needs its call sites rediscovered
  with `aarch64-linux-gnu-objdump`; there is no symbol-based fallback.
- Uniprocessor only (`nosmp`); SMP, CPU hotplug and secondary-core bring-up
  are not modelled.
- The test rootfs starts a shell directly from `inittab`. A stock Alpine
  rootfs that runs getty/login has not been exercised, though the tty and
  console paths are the same.
- Boot is slow: roughly a minute of QEMU/KVM time to the shell, because every
  translated block and every pointer-translation hook costs host exits.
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
  register or instruction at a known call site. Global register normalization
  and chain-wide recompilation are deliberately avoided; they hide the first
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
  milestone without earlier warnings.
- **Diagnostics**: `trace` (with `diag`) prints host-side tracing over COM1.
  Both are off by default because the port carries the guest console stream.
  `cargo uefi --features diag,trace` is the diagnostic build.

## Repository layout

- `src/` — UEFI entry, thunks, host/device model, Linux loader, ACPI/SMBIOS,
  real-hardware slice.
- `crates/` — vendored Stambha runtime and compiler (original `stela-*` names).
- `dts/` — device tree source for the virtual board.
- `esp/` — local QEMU test ESP (rEFInd, ARM64 Linux, icons); created by the
  developer and ignored by git.
- `docs/` — screenshots, demo, serial transcript, and `STATUS.md`.

## Build

UEFI firmware only loads PE32+ images with the UEFI ABI, so the target is
`x86_64-unknown-uefi`; a plain `x86_64`/Linux triple produces an ELF the
firmware cannot boot. The aliases in `.cargo/config.toml` keep it short:

```bash
cargo uefi        # release, Linux chain (default feature)
cargo uefi-hw     # real-hardware slice
cargo uefi-diag   # diagnostics slice (add `--features diag,trace` for logs)
cargo test
```

`linux-boot` is a default feature, so `cargo uefi` is the Linux chain.
`hw-real` is the real-hardware slice. Cargo overwrites the same output file
for every feature set, so copy the result to the name you need:

```bash
cargo uefi
cp target/x86_64-unknown-uefi/release/phoenix-uefi-boot.efi BOOTX64.EFI
cp target/x86_64-unknown-uefi/release/phoenix-uefi-boot.efi BOOTX64-LINUX.EFI
cargo uefi-hw
cp target/x86_64-unknown-uefi/release/phoenix-uefi-boot.efi BOOTX64-HW.EFI
```

The three named artifacts are produced in `dist/` (`dist/BOOTX64.EFI`,
`dist/BOOTX64-LINUX.EFI`, `dist/BOOTX64-HW.EFI`); the directory is ignored by
git because the binaries are build products, not source.

## QEMU run (Linux chain)

Run everything from the repository root. The ESP (`esp/`) must contain the
Alpine `Image`, `phoenix.dtb` and `initramfs.cpio.gz`; rEFInd is optional and
only used when those files are missing. The command below only installs this
project as the x86 boot entry.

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
  -serial stdio \
  -monitor unix:monitor.sock,server,nowait | tee serial.log
```

The guest console is the serial port: type at the terminal that launched QEMU.
`-serial stdio` keeps it interactive and `tee` records the same bytes in
`serial.log`; replace it with `-serial pty` and attach a terminal emulator if
you prefer a separate console window.

On distributions that keep OVMF elsewhere, substitute the matching
`OVMF_CODE*.fd` path (for example `/usr/share/OVMF/` or
`/usr/share/edk2/ovmf/`). `OVMF_VARS.fd`, `esp/`, `serial.log` and the monitor
socket are all repository-local and covered by `.gitignore`.

The private boot stack is mandatory for current EDK II firmware. A build that
skips it reaches `efi_main_inner` on the 128 KiB DxeCore stack and crashes
with a page fault inside firmware while the translated guest runs.

The kernel log is not read from `serial.log` once SWIOTLB is active; use the
`__log_buf` dump procedure described in `docs/STATUS.md`.

## Licence

Phoenix-UEFI glue code: GPL-3.0 (see `LICENSE`). Vendored Stambha/Stela crates
retain their original GPL-2.0-or-later / component licences. rEFInd and Linux are
distributed under their own licences; their binaries are not included in the
source tree.
