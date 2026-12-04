# Boot status snapshot

Date: 2026-12-01. Scope: the `linux-boot` feature on QEMU/OVMF. This is a
snapshot of the current tree, not a claim of real-hardware validation.

## Summary

rEFInd runs and the ARM64 Alpine kernel boots through memory, NUMA, SLUB, RCU
and GIC/timer init, reaches `rest_init`, context-switches, starts `kthreadd`
and enters `init_mm_internals()`. The kernel still dies before `Run /init`
because the buddy allocator's `struct page` metadata is corrupted; a
`list_del corruption` warning in `__rmqueue_pcplist` is followed by a NULL
`kmem_cache_node` dereference in `deactivate_slab`.

## Working

| Item | Evidence / implementation |
|---|---|
| ARM64 rEFInd 0.14.2 | graphical menu, icons, `refind.conf`; see `docs/refind-main.png`, `docs/refind-about.png`, `docs/demo.mp4` |
| PE32+ load and thunks | `src/pe.rs`, `src/thunks.rs`; `svc` slot immediates bridge AAPCS64 to Win64 |
| rEFInd -> Linux chain | staged Image/DTB/initramfs, deferred handoff out of the nested machine; `LINUX chain ...` logs |
| Linux banner | `Linux version 6.12.115-0-virt (buildozer@build-3-22-aarch64) ...` over serial |
| Guest virtual counter | `mrs cntvct_el0` completed inline from host TSC |
| Firmware tables | synthetic EDK II system table, ACPI 2.0 and SMBIOS 3.0 present; `efi: EFI v2.7 by EDK II` |
| Early memory | NUMA node 0 faked, PSCIv1.1 probed, percpu embedded, `alternatives` applied, dentry/inode caches, `Built 1 zonelists`, SWIOTLB |
| Allocator and RCU | `SLUB: HWalign=64, Order=0-3, MinObjects=0, CPUs=1, Nodes=1`, RCU tasks/trace init |
| Interrupts and timer | `NR_IRQS: 64`, GICv3 with 256 SPIs, `arch_timer` at 62.5 MHz, PPI 26 EOI-clear |
| Scheduler | `rest_init`, first context switch, `kthreadd`, `init_mm_internals()` |
| Builds and tests | `cargo test` 22/22; `cargo test -p stela-formats` 65/65 |

## Fix inventory

- **Synthetic firmware** (`src/thunks.rs`, `src/linux.rs`): guest-visible
  EDK II system table; all function pointers are SVC thunks that bridge to the
  host. `efi=noruntime` avoids the missing runtime services.
- **Linux handoff** (`src/linux.rs`): original Alpine `vmlinuz-virt` Image is
  copied raw to `0x40000000` and entered with a patched DTB and initramfs;
  boot args are `console=ttyAMA0,115200 earlycon=pl011,0x9000000 efi=noruntime
  loglevel=4 nosmp kpti=off mitigations=off`.
- **PSCI / timer / GIC**: `hvc #0` is emulated in place so the guest never
  takes an EL2 exception; core PPI 26 is acknowledged with EOI-clear to stop
  the timer interrupt storm.
- **VTPAGE-FIX**: `slab_update_freelist` reconstructs `struct page *` from the
  vmalloc alias using the native PFN instead of truncating it to the host
  linear alias (`8db37a5`).
- **Ptr auth**: `ptrauth_keys_install_user` capability check is bypassed with a
  `ret` so early boot does not BUG at `cpufeature.h:483`.
- **NUMA cpumask**: `alloc_bootmem_cpumask_var` is hooked and writes a real
  zeroed cpumask page into `node_to_cpumask_map[node]`; the previous
  branch-skip patch caused allocator corruption and was removed.
- **Pointer translation**: `MEMCMP-FIX`, `LINVA-FIX` and `USMAP-FIX` hooks
  rewrite the few early pointers that are handed out as `0xffff0000_...`
  aliases the host does not map.
- **Host pools**: page tables, sparse usemaps, cpumasks and node data are
  supplied from guest-RAM pools (`0x43100000`, `0x43800000`). The DTB now
  reserves those ranges so memblock and the buddy allocator cannot reuse them.

## Active bug

The first `struct page` corruption is visible as:

```
psi: inconsistent task state! task=1:swapper/0 cpu=0 psi_flags=10 clear=14 set=0
list_del corruption. next->prev should be fffffdffc00d42c8,
  but was ffff8000800fdce4. (next=fffffdffc00d4308)
WARNING ... __list_del_entry_valid_or_report+0x140/0x150
Call trace:
 __list_del_entry_valid_or_report
 __rmqueue_pcplist
 alloc_pages_bulk_noprof
 alloc_pages_bulk_array_mempolicy_noprof
 __vmalloc_node_range_noprof
 copy_process
```

`ffff8000800fdce4` is `finish_task_switch.isra.0`, i.e. a saved return address
appearing where a `struct page` list pointer belongs. The working hypothesis is
that host-supplied pages were inside memblock-managed RAM and were later
reused by the kernel; the memreserve fix above is the current experiment.
After that, `deactivate_slab` reads a NULL `kmem_cache_node` and the kernel
panics with `Attempted to kill init!`.

## Not working / open

- No `Memory:` summary, `Run /init`, `Welcome to Alpine Linux` or getty yet.
- The x86 host itself takes a #UD after a guest `brk #0x800` inside
  `__list_del_entry_valid_or_report`; that BRK path needs a safe host exit.
- No guest GIC distributor/redistributor/ITS model and no xHCI passthrough;
  the board is a minimal PL011/GIC/timer shim with CPU-side ICC only.
- `hw-real` PCIe/APIC/EBS is implemented but unvalidated (GDT/TSS selectors,
  memory-map buffer on `ExitBootServices`, narrow PCI whitelist, WB-mapped
  MMIO config space, incomplete VT-d teardown, APs not parked).
- No audio/Wi-Fi/GPU acceleration and no macOS guest support.
- Speed: roughly 8 million translated guest blocks per 9 minutes on QEMU/KVM,
  far below native ARM64 QEMU (getty in ~2-3 s). The cost is the ~250 host
  breakpoints needed for pointer translation plus shadow-MMU exits.

## Verification

```bash
cargo test
cargo test -p stela-formats
cargo build --release --target x86_64-unknown-uefi
cargo build --release --target x86_64-unknown-uefi --features diag
cargo build --release --target x86_64-unknown-uefi --features hw-real
```

Boot behaviour is read from `__log_buf` dumps taken over GDB, not from COM1:
the kernel log cursor goes stale once SWIOTLB is active. The stable guest VA
used for those dumps is `0xffff80008187a000`.

Translator authorship and licences stay with Stela (Tyler Smith); see
`README.md` and `THIRD_PARTY.md`.
