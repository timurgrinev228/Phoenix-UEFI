# Boot status snapshot

Date: 2026-12-10. Scope: the `linux-boot` feature on QEMU/OVMF. This is a
snapshot of the current tree, not a claim of real-hardware validation.

## Summary

The chain runs end-to-end:

```
x86-64 UEFI -> BOOTX64.EFI -> raw ARM64 Image (translated by Stambha)
  -> ARM64 Alpine Linux 6.12.115-0-virt -> /sbin/init
  -> /bin/sh on ttyAMA0
```

The Alpine kernel is unmodified. It boots through memory/NUMA, SLUB, RCU,
GICv3, timer and scheduler init, reaches userspace and starts a shell. The
shell prompt, command echo, execution, repeated prompts and `fastfetch` were
verified over a plain serial pty on two firmwares:

- an older known-good 4 MiB OVMF build kept outside the repository
- `/usr/share/edk2/x64/OVMF_CODE.4m.fd` (current EDK II, needs the private
  boot stack)

Verified session (`echo`, `uname -a`, `ls /`):

```
~ # echo HELLO
HELLO
~ # uname -a
Linux phoenix 6.12.115-0-virt #1-Alpine SMP PREEMPT_DYNAMIC ... aarch64 Linux
~ # ls /
bin  dev  etc  home  init  lib  media  mnt  newroot  opt  proc  root ...
~ #
```

## Working

| Item | Evidence / implementation |
|---|---|
| Direct Linux entry | `Image` + `phoenix.dtb` + initramfs read from ESP, DTB bootargs patched, raw Image entered at `0x40000000`; `LINUX-BOOT ...` logs |
| Firmware watchdog | `SetWatchdogTimer(0,...)` before handoff; the raw path never calls `ExitBootServices` |
| PE32+ load and thunks | `src/pe.rs`, `src/thunks.rs`; `svc` slot immediates bridge AAPCS64 to Win64 |
| rEFInd fallback | used only when the direct Image/DTB is missing; still boots through the translated guest machine |
| Linux userspace | `/init` mounts proc/sys/devtmpfs/devpts/shm and execs `/sbin/init`; inittab starts `/bin/sh` on `ttyAMA0` |
| Interactive console | `~ # ` prompt, typed input echoed and executed, `ESC[6n` answered, repeated prompts |
| Guest virtual counter | `mrs cntvct_el0` completed inline from host TSC |
| Firmware tables | synthetic EDK II system table, ACPI 2.0 and SMBIOS 3.0 present; `efi: EFI v2.7 by EDK II` |
| Early memory | NUMA node 0 faked, PSCIv1.1 probed, percpu embedded, `alternatives` applied, dentry/inode caches, `Built 1 zonelists`, SWIOTLB |
| Allocator and RCU | `SLUB: HWalign=64, Order=0-3, MinObjects=0, CPUs=1, Nodes=1`, RCU tasks/trace init |
| Interrupts and timer | `NR_IRQS: 64`, GICv3 with 256 SPIs, `arch_timer` at 62.5 MHz, PPI 26 EOI-clear |
| Scheduler | `rest_init`, context switches, `kthreadd`, `init_mm_internals()` |
| Both firmwares | old OVMF and `/usr/share/edk2/x64/OVMF_CODE.4m.fd` reach the shell |

## Fix inventory

- **Private boot stack** (`src/main.rs`): the loader runs on a 2 MiB
  `AllocatePages` stack. Current EDK II's DxeCore stack is 128 KiB and the
  translated guest overruns it; without this the system OVMF faults in
  firmware code with a page fault near `CR2 = -0x10`.
- **Synthetic firmware** (`src/thunks.rs`, `src/linux.rs`): guest-visible
  EDK II system table; all function pointers are SVC thunks that bridge to the
  host. `efi=noruntime` avoids the missing runtime services.
- **Linux handoff** (`src/linux.rs`): `\EFI\arm64\Image` is loaded directly
  from the ESP, copied raw to `0x40000000` and entered with the patched
  `phoenix.dtb` and initramfs; boot args are `console=ttyAMA0,115200
  earlycon=pl011,0x9000000 efi=noruntime` plus the runtime patches listed
  below. No rEFInd or EFI stub runs on the default path. The firmware
  watchdog is disabled first because raw entry skips `ExitBootServices`.
- **PSCI / timer / GIC**: `hvc #0` is emulated in place so the guest never
  takes an EL2 exception; core PPI 26 is acknowledged with EOI-clear to stop
  the timer interrupt storm. `inject_uart_spi` restores the saved PSTATE
  after temporarily raising EL for the VGIC access; failing to restore it
  dropped the guest to EL2 with `VBAR_EL2=0`.
- **Console transmit** (`src/linux.rs`): six PL011 store sites are
  breakpointed and the character is forwarded from the store register instead
  of letting a burst overwrite the one-byte bounce DR. The sites cover the
  console `putchar`, tty `tx_chars` and alternative `putc` paths at
  `0xffff80008084ad10/ad38`, `...d104/d124`, `...d1a8/d1b4`.
- **Console receive** (`src/host.rs`, `src/linux.rs`): input is staged into
  the bounce PL011 RX slot and delivered at the `bl pl011_read(DR)` inside
  `pl011_fifo_to_tty` (`0xffff80008084bf7c`). The receive path arms on the
  first EL0 execution and on a blocking `read(2)`, not only on a console
  write.
- **Cursor query** (`src/host.rs`, `src/linux.rs`): the TX stream is scanned
  for `ESC[6n`; the reply `ESC[1;1R` is staged as the first byte and the
  remaining five are fed from the host queue inside one receive interrupt.
  BusyBox's `read_key` parses the reply with a 50 ms poll window, so the bytes
  must not be spaced one interrupt apart.
- **Receive loop** (`src/linux.rs`): the `bfdc` loop breakpoint previously
  called `uart_rx_drained()` after every byte. If the host staged the next
  byte before that instruction, it was cleared unseen, which dropped every
  other character. The hook now leaves a fresh pending byte staged and
  re-enters the FIFO loop; it also keeps the FIFO marked non-empty while the
  cursor reply is being delivered.
- **VTPAGE-FIX**: `slab_update_freelist` reconstructs `struct page *` from the
  vmalloc alias using the native PFN instead of truncating it to the host
  linear alias.
- **Ptr auth**: `ptrauth_keys_install_user` capability check is bypassed with
  a `ret` so early boot does not BUG at `cpufeature.h:483`.
- **NUMA cpumask**: `alloc_bootmem_cpumask_var` is hooked and writes a real
  zeroed cpumask page into `node_to_cpumask_map[node]`.
- **Pointer translation**: `MEMCMP-FIX`, `LINVA-FIX` and `USMAP-FIX` hooks
  rewrite the few early pointers that are handed out as `0xffff0000_...`
  aliases the host does not map. Cross-page pairs are checked per element so
  an unmapped second page faults at the guest's own address (`x86_64::simd`).
- **Host pools**: page tables, sparse usemaps, cpumasks and node data are
  supplied from guest-RAM pools. The DTB reserves those ranges so memblock and
  the buddy allocator cannot reuse them.
- **Kernel patches** (`src/linux.rs`): `cpu_do_idle` WFI -> NOP, MTE helper
  `BTI_C` -> `RET`, an RX-read patch, and a boot RNG seed with
  `random.trust_bootloader=on`; `initcall_blacklist=load_system_certificate_list`.

## Not working / open

- Console and receive hooks are exact PCs for this one Alpine
  `6.12.115-0-virt` build. No symbol-based lookup or fallback exists; another
  kernel needs its call sites rediscovered.
- Uniprocessor only (`nosmp`); SMP, CPU hotplug and secondary-core bring-up
  are not modelled.
- The test rootfs starts `/bin/sh` directly from `inittab`. A stock rootfs
  that runs getty/login has not been exercised.
- Boot is slower than native TCG (14-16 s to the shell vs ~5 s for
  `qemu-system-aarch64`): translated chains still cost host exits and the
  console hooks stop the run loop per byte.
- Plain `fastfetch` (logo on, default modules) stalls after its `Kernel`
  line in this shim; the explicit module list
  (`fastfetch -s os:host:kernel:memory:shell:terminal --logo none`) completes.
  The logo's cursor-position traffic is the suspected trigger, not a kernel
  fault: the shell stays wedged in translated kernel code.
- No guest GIC distributor/redistributor/ITS model and no xHCI passthrough;
  the board is a minimal PL011/GIC/timer shim with CPU-side ICC only.
- `hw-real` PCIe/APIC/EBS is implemented but unvalidated (GDT/TSS selectors,
  memory-map buffer on `ExitBootServices`, narrow PCI whitelist, WB-mapped
  MMIO config space, incomplete VT-d teardown, APs not parked).
- No audio/Wi-Fi/GPU acceleration and no macOS guest support.

## Performance

Five host-side changes took the direct chain from ~45 s to the prompt and
~17-20 s for `fastfetch` down to ~9.5-10.5 s and ~2 s (QEMU/OVMF, KVM,
`-m 2048`):

- The translated-code arena was 256 pages (1 MiB), i.e. 64 parts of 16 KiB.
  The kernel's working set does not fit, so blocks retired and recompiled
  continuously: ~812k compiles and ~32k part evictions per boot, over 90% of
  the fetch phase and more than half of total run time. `CODE_WINDOW_PAGES`
  is now 4096 (16 MiB); the same boot compiles ~73k blocks with a handful of
  evictions. This is the single largest win.
- The translator's `TargetCpu` was `Baseline`. The shim now derives it from
  the host's own CPUID (`TargetCpu::from_cpuid(&HostCpuid::read())`) and
  still adds the `atomic_load16`/`cx16` requirements the guest kernel needs.
- Once console output starts, run slices were capped at one block so
  `poll_console` can sample the one-byte bounce DR between bytes. Eight-block
  slices keep output intact (verified with repeated long `echo` strings and
  `fastfetch`) while removing most of the per-slice host cost from user-space
  compute.
- `set_traces` was called on every boot with a list that included dense
  ranges across `finish_fault` and the page-fault paths. A trace point forces
  a one-instruction block (`FetchPath::Single`), so ~325k fetches ran as
  single instructions with no chaining, and compiling their single variants
  cost extra. Tracing is a diagnostic; it now runs only in `diag` builds,
  which brought the prompt from ~14 s to ~10 s and `fastfetch` from ~3 s to
  ~2 s.
- Firmware's timer interrupt stayed enabled while native code ran, so OVMF's
  handler preempted the translated code and charged the boot for work the
  guest does not use: guest time comes from the engine
  (`inject_timer_ppi`). The shim now masks host interrupts (`cli`) before
  the run loop. Three interleaved boot pairs measured the machine phase at
  ~9.0 s before and ~8.5 s after (`fastfetch` unchanged).

At ~10 s to the shell, ~1.2-2.2 s is OVMF and the payload load, ~2.5-2.8 s
is block compilation and install, and the rest is translated execution plus
fetch, exit and schedule handling. `qemu-system-aarch64` TCG boots the same
image to a shell in ~2.5 s; the gap is mostly translation cost and about
36 host cycles per retired instruction (~397M instructions for the shell),
not firmware.

## Verification

```bash
cargo test
cargo test -p stela-compiler
cargo test -p stela-formats
cargo uefi
cargo uefi-hw
```

Boot test (repo root, system OVMF):

```bash
mkdir -p esp/EFI/BOOT
cp target/x86_64-unknown-uefi/release/phoenix-uefi-boot.efi \
   esp/EFI/BOOT/BOOTX64.EFI
cp /usr/share/edk2/x64/OVMF_VARS.4m.fd OVMF_VARS.fd
qemu-system-x86_64 -enable-kvm -machine q35 -cpu host -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/edk2/x64/OVMF_CODE.4m.fd \
  -drive if=pflash,format=raw,file=OVMF_VARS.fd \
  -drive format=raw,file=fat:rw:esp \
  -display none -serial stdio
```

For host-side tracing build with `cargo uefi --features diag,trace`; both
features are off by default because COM1 carries the guest console stream.

The kernel log is not fully reliable on COM1 once SWIOTLB is active. The real
log can be read from `__log_buf` at guest VA `0xffff80008187a000`; the console
breakpoints make the userspace shell output exact after EL0 starts.

Translator authorship and licences stay with Stambha (Garvit Surana) and
Stela (Tyler Smith); see `README.md` and `THIRD_PARTY.md`.
