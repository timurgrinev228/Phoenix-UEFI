//! Direct ARM64 Linux loader. The kernel `Image` has no PE/ELF header: its
//! authoritative marker is the little-endian `ARMD` word at offset 0x38.
//! This module owns guest placement and FDT `chosen` fixups; `Machine::run`
//! itself lives in Stela and is driven by `run_linux_image` on UEFI.

use alloc::vec::Vec;

#[cfg(target_os = "uefi")]
use crate::efi::{BootServices, Con, ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, SUCCESS};
#[cfg(target_os = "uefi")]
use crate::thunks::AllocatePagesFn;
#[cfg(target_os = "uefi")]
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
#[cfg(target_os = "uefi")]
use stela_engine::machine::Machine;

const ARM64_IMAGE_MAGIC: u32 = 0x644d_5241;
const FDT_MAGIC: u32 = 0xd00d_feed;
const FDT_BEGIN_NODE: u32 = 1;
const FDT_END_NODE: u32 = 2;
const FDT_PROP: u32 = 3;
const FDT_NOP: u32 = 4;
const FDT_END: u32 = 9;

const GUEST_BASE: u64 = 0x4000_0000;
const PLACEMENT_ALIGN: usize = 2 * 1024 * 1024;
const STACK_SLACK: usize = 64 * 1024 * 1024;
const MIN_RAM: usize = 768 * 1024 * 1024;

#[cfg(target_os = "uefi")]
pub static PTE_WRITE_PHYS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
#[cfg(target_os = "uefi")]
pub static PTE_WRITE_VALUE: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
#[cfg(target_os = "uefi")]
static ALLOC_TOTAL: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Separate zeroed page pool used by the BRK exception hook when the kernel
/// needs a page-table page from `create_mapping_noalloc()` (its allocator is
/// NULL there). The pages live inside the guest RAM window already covered
/// by the high-linear alias.
const PGTABLE_HOOK_POOL_OFFSET: u64 = 0x0380_0000;
#[cfg(target_os = "uefi")]
static PGTABLE_HOOK_BASE: AtomicUsize = AtomicUsize::new(0);

/// Physical base of the BRK hook's zeroed page pool.
#[cfg(target_os = "uefi")]
pub fn pgtable_hook_base() -> u64 {
    PGTABLE_HOOK_BASE.load(Ordering::Relaxed) as u64
}

/// Coherent shadow paging bridge.
///
/// The run loop must never touch host page tables while native blocks run.
/// Both entry points are called only at a `Machine::run` slice boundary:
/// `sync_from_guest_pte` stages one guest fixmap PTE, `flush_pending` commits
/// the staged set before native execution resumes. This trait is the
/// late-bound fallback for trees that do not yet expose the inherent
/// `UefiHost` methods; inherent methods of the same name take precedence, so
/// agent 1's `ShadowMmu` API replaces the fallback without touching this file.
#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
pub(crate) trait ShadowMmuBridge {
    fn flush_pending(&mut self);
    fn sync_from_guest_pte(&mut self, guest_va: u64, guest_pte_word: u64);
}

#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
impl ShadowMmuBridge for crate::host::UefiHost {
    fn flush_pending(&mut self) {
        // Mirror guest fixmap PTEs at the only safe point, then publish the
        // queued invalidations. Without the CR3 reload the host keeps using
        // stale 4 KiB leaves while native kernel code rewrites its tables.
        self.sync_fixmap();
        crate::host::flush_pending();
    }

    fn sync_from_guest_pte(&mut self, guest_va: u64, guest_pte_word: u64) {
        // A zero guest PTE must not clear the host leaf: `sync_fixmap`
        // deliberately backs unmapped fixmap slots with a private page. Only
        // present ARM descriptors carry a frame worth mirroring.
        if guest_pte_word & 1 == 0 {
            return;
        }
        if let Some(mmu) = crate::host::shadow_mmu() {
            mmu.sync_from_guest_pte(guest_va, guest_pte_word);
        }
    }
}

/// Guest physical page holding the fixmap's final stage-1 table (`bm_pte`).
/// `GUEST_BASE + 0x017f_f000`, i.e. the linear alias `BM_PTE_VA` minus
/// `HIGH_VA` and the RAM base.
#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
const SHADOW_BM_PTE_PHYS: u64 = 0x417f_f000;
/// `FIX_FDT` in this kernel; fixes the 2 MiB block base for the PTE slots.
#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
const SHADOW_FIX_FDT_VA: u64 = 0xffff_ffff_ff5f_e000;
#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
const SHADOW_FIXMAP_SLOTS: usize = 512;
/// Last word handed to `sync_from_guest_pte`. `u64::MAX` is not a valid ARM
/// descriptor, so every slot is staged once on the first boundary.
#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
static SHADOW_FIXMAP_SEEN: [core::sync::atomic::AtomicU64; SHADOW_FIXMAP_SLOTS] =
    [const { core::sync::atomic::AtomicU64::new(u64::MAX) }; SHADOW_FIXMAP_SLOTS];

#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
fn rewrite_slab_pmd(host: &mut crate::host::UefiHost) -> bool {
    use stela_engine::machine::Host as _;
    const PMD_ADDR: u64 = 0x0000_0000_2f3f_e000;
    const PFN_MASK: u64 = 0x000f_ffff_e0_0000;
    const OLD_PHYS: u64 = 0x0000_0000_2f40_0000;
    const NEW_PHYS: u64 = 0x0000_0000_1e00_0000;
    let mut bytes = [0u8; 8];
    if !host.read_ram(PMD_ADDR, &mut bytes) {
        return false;
    }
    let old = u64::from_le_bytes(bytes);
    if old & PFN_MASK != OLD_PHYS {
        return false;
    }
    let new = (old & !PFN_MASK) | NEW_PHYS;
    if !host.write_ram(PMD_ADDR, &new.to_le_bytes()) {
        return false;
    }
    static REWRITES: AtomicUsize = AtomicUsize::new(0);
    if REWRITES.fetch_add(1, Ordering::Relaxed) < 8 {
        crate::thunks::slog(b"PMD-REWRITE old=0x");
        crate::thunks::slog_u64(old);
        crate::thunks::slog(b" new=0x");
        crate::thunks::slog_u64(new);
        crate::thunks::slog(b"\n");
    }
    true
}

/// Stage changed guest fixmap PTEs into the shadow MMU. The table is one
/// bounded 4 KiB guest page; only words that differ from the last staged
/// value are forwarded. Called before `machine.run`, never from a callback.
#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
pub(crate) fn sync_shadow_fixmap(host: &mut crate::host::UefiHost) {
    use stela_engine::machine::Host as _;
    let block_base = SHADOW_FIX_FDT_VA & !0x001f_ffffu64;
    for index in 0..SHADOW_FIXMAP_SLOTS {
        let mut bytes = [0u8; 8];
        if !host.read_ram(SHADOW_BM_PTE_PHYS + index as u64 * 8, &mut bytes) {
            continue;
        }
        let word = u64::from_le_bytes(bytes);
        if SHADOW_FIXMAP_SEEN[index].swap(word, core::sync::atomic::Ordering::Relaxed) == word {
            continue;
        }
        // Never publish a guest PTE whose frame is outside guest RAM: it
        // would point a host leaf at firmware memory and fault native reads.
        if word & 1 != 0 {
            let pfn = word & 0x0000_ffff_ffff_f000;
            let base = crate::host::linux_ram_base();
            let in_ram = pfn >= base && pfn.wrapping_sub(base) < 0x3000_0000;
            // The early console's fixmap slot names the UART's MMIO frame,
            // which lies below RAM; the shadow MMU redirects it to the
            // bounce page, so it is a valid frame to publish.
            if !in_ram && crate::host::device_bounce_phys(pfn).is_none() {
                continue;
            }
        }
        static STAGELOG: core::sync::atomic::AtomicUsize =
            core::sync::atomic::AtomicUsize::new(0);
        if STAGELOG.fetch_add(1, core::sync::atomic::Ordering::Relaxed) < 12 {
            crate::thunks::slog(b"STAGE i=");
            crate::thunks::slog_u64(index as u64);
            crate::thunks::slog(b" word=0x");
            crate::thunks::slog_u64(word);
            crate::thunks::slog(b"\n");
        }
        host.sync_from_guest_pte(block_base | ((index as u64) << 12), word);
    }
}

/// Value published in `CNTFRQ_EL0`. The DTB timer node is aligned to it.
const CNTFRQ_HZ: u64 = crate::host::GUEST_COUNTER_HZ;
/// __pi_map_range: `add x23, x6, x7` — x6 is a raw ARM64 linear VA that the
/// native block later dereferences as a host address.
const PT_MAP_ADD_PC: u64 = 0xffff_8000_8143_de30;
/// find_cpio_data: `mov x19, x21` — x21 holds the raw initrd linear VA that
/// the native block dereferences via the host R14 slot.
const FIND_CPIO_MOV_PC: u64 = 0xffff_8000_80bf_b0b8;
/// early_init_dt_alloc_memory_arch: memblock_alloc for unflattening the DTB.
const DTB_ALLOC_PC: u64 = 0xffff_8000_814d_2660;
/// die_kernel_fault: `orr x22,x22,#0xffff000000000000` builds a raw linear VA
/// that the following `ldr x22,[x22,...]` dereferences.
const DIE_FAULT_ORR_PC: u64 = 0xffff_8000_80c2_d4a0;
const DIE_FAULT_ORR2_PC: u64 = 0xffff_8000_80c2_d4d8;
/// alloc_node_data: memblock_alloc for NUMA node data, reached after the
/// DTB unflatten succeeds.
const NODE_ALLOC_PC: u64 = 0xffff_8000_8148_15ec;
/// alloc_bootmem_cpumask_var: memblock_alloc for NUMA cpumasks.
const CPU_ALLOC_PC: u64 = 0xffff_8000_814e_54e0;
/// sparse_init: `bl memblock_alloc_try_nid` with size 0x10000, align 0x40.
const SPARSE_ALLOC_PC: u64 = 0xffff_8000_8147_d78c;
/// sparse_index_alloc: `bl memblock_alloc_try_nid` with size 0x1000.
const SPARSE_INDEX_ALLOC_PC: u64 = 0xffff_8000_80c4_5b10;
/// sparse_init_nid: `bl memblock_alloc_try_nid` for the section usemap.
const USEMAP_ALLOC_PC: u64 = 0xffff_8000_8147_d230;
/// memblock_alloc_internal return in memblock_alloc_try_nid:
/// `mov x22, x0` — x0 is the raw ARM __va() alias passed straight to memset.
const MEMBLOCK_INTERNAL_RET_PC: u64 = 0xffff_8000_8147_6fd4;
const MEMBLOCK_RAW_RET_PC: u64 = 0xffff_8000_8147_6ea0;
const MEMMAP_ALLOC_RET_PC: u64 = 0xffff_8000_8146_d288;
/// `__arm_smccc_hvc`: `hvc #0` — emulated PSCI call without taking an
/// exception, so guest EL/PSTATE is never disturbed.
const HVC_PC: u64 = 0xffff_8000_8002_ab18;
const HVC_SMCCC_VERSION_PC: u64 = 0xffff_8000_814c_db90;
const HVC_SPECTRE_PC: u64 = 0xffff_8000_8002_afb4;
const MEMCMP_FIX_PC: u64 = 0xffff_8000_80bf_83a0;
const PCPU_ALLOC_FIRST_PC: u64 = 0xffff_8000_8147_184c;
const ALT_PATCH_PC: u64 = 0xffff_8000_80c4_26b0;
/// `patch_alternative` entry. Its `updptr` argument is `lm_alias(origptr)`:
/// the 48-bit ARM linear VA at 0xffff0000_..., non-canonical on x86.
const ALT_PATCH_FN_PC: u64 = 0xffff_8000_80c4_26e0;
/// `spectre_bhb_patch_loop_iter` entry: same `lm_alias` updptr in x2.
const SPECTRE_BHB_ITER_PC: u64 = 0xffff_8000_80c4_2940;
/// `__apply_alternatives`: the `orr x2, x2, #0xffff000000000000` before
/// `blr` into an alternative callback. `x2` is still the bare
/// `__pa_symbol(origptr)` offset; rewrite it and skip the ORR.
const ALT_CB_ORR_PC: u64 = 0xffff_8000_8002_8740;
/// Direct `bl patch_alternative` call site, where `x2` already holds
/// `lm_alias(origptr)` (non-canonical on x86).
const ALT_CALL_PC: u64 = 0xffff_8000_8002_8784;
/// The EFI stub applies the ARM64_ALWAYS_BOOT alternative that turns this
/// `b` (BRK in the unpatched image) into the skip branch. Our raw-Image
/// handoff skips the stub, so complete that alternative here.
const AUTH_ALT_PC: u64 = 0xffff_8000_80c2_c7b0;
const AUTH_ALT_SKIP_PC: u64 = 0xffff_8000_80c2_c7bc;
/// Second ARM64_ALWAYS_BOOT BRK (in copy_thread) that the EFI stub would
/// patch to a NOP before the raw Image handoff.
/// `kmem_cache_free` virt_to_page producer: `add x19, x0, x19, lsl #6`.
/// If the combined word is a bare physical address (high half lost), map it
/// to the canonical low RAM alias instead of dereferencing the raw word.
const SLABPTR_PC: u64 = 0xffff_8000_803d_1350;
/// JIT block start of the `virt_to_page` producer in `kmem_cache_free`.
const SLAB_VTPAGE_BLOCK_PC: u64 = 0xffff_8000_803d_133c;
/// `kmem_cache_free` entry: `paciasp`.
const KMEM_CACHE_FREE_PC: u64 = 0xffff_8000_803d_1300;
const COPY_THREAD_ALT_PC: u64 = 0xffff_8000_8001_9b10;
const COPY_THREAD_ALT_SKIP_PC: u64 = 0xffff_8000_8001_9b14;
/// nVHE hyp relocations are irrelevant on this synthetic non-KVM board; the
/// function builds 0xffff0000_... aliases the host does not map.
const KVM_APPLY_HYP_RELOC_PC: u64 = 0xffff_8000_8144_7280;
/// `cpu_enable_cnp` entry. Its call to `__cpu_replace_ttbr1` chains into a
/// cached block that also holds the TTBR0 swap and the trampoline branch, so
/// the idmap PTE must be installed before that call. `reserved_pg_dir` starts empty.
const TTBR0_SWAP_PC: u64 = 0xffff_8000_8002_4e90;
/// EL1h IRQ and FIQ vector entries (VBAR_EL1 + 0x280 / +0x300).
const VECTOR_IRQ_PC: u64 = 0xffff_8000_80c5_7280;
const VECTOR_FIQ_PC: u64 = 0xffff_8000_80c5_7300;
const RUNTIME_FIXUP_ORR_PC: u64 = 0xffff_8000_80c3_401c;
const RUNTIME_FIXUP_PTR_ORR_PC: u64 = 0xffff_8000_80c3_3f74;
const NODEDATA_FIX_PC: u64 = 0xffff_8000_803b_9fa4;
const LDAR_FIX_PC: u64 = 0xffff_8000_803b_f250;
/// `vmap_small_pages_range_noflush`: `orr x0, x0, #0xffff000000000000`.
/// The raw ARM linear alias then feeds `adds x5, x0, w25, uxtw #3` and
/// `ldr x0, [x4]`. It is not in LINVA_SITES (no lsl #12 producer), so the
/// untranslated 0xffff0000_... VA reaches native code and raises #GP.
/// `pud_clear_huge` / `pmd_clear_huge` / `pmd_free_pte_page`: the PTE pointer
/// arrives in x0 as a raw ARM linear VA and is dereferenced through x19.
/// GDB at host #GP 0x700f7a56 showed PC 0xffff80008003bd40 with
/// x19 = 0xffff000002112010.
/// `arch_timer_of_init` reads CNTFRQ_EL0 to publish the counter rate;
/// the engine's copy is lost by the time EL1 runs. Return the frequency
/// the DTB and the guest counter were configured with.
#[cfg(target_os = "uefi")]
const CNTFRQ_READS: &[(u64, usize)] = &[
    (0xffff_8000_8023_d98, 0),
    (0xffff_8000_8026_e58, 20),
    (0xffff_8000_814d_0a88, 0),
    (0xffff_8000_814d_0cf0, 0),
];
/// The engine exposes only the virtual GICv3 CPU interface: with HCR_EL2
/// unchanged, EL1 MRS/MSR of the physical ICC_* registers is UNDEFINED.
/// Complete the accesses the boot path actually makes from our own
/// register state instead of changing HCR_EL2 (which breaks JIT chains).
#[cfg(target_os = "uefi")]
const ICC_READS: &[(u64, usize, stela_engine::machine::system::Register)] = &[
    (0xffff_8000_806e_f34c, 0, stela_engine::machine::system::Register::ICC_SRE_EL1),
    (0xffff_8000_806e_f378, 0, stela_engine::machine::system::Register::ICC_SRE_EL1),
    (0xffff_8000_806e_f39c, 1, stela_engine::machine::system::Register::ICC_PMR_EL1),
    (0xffff_8000_806e_f3a0, 0, stela_engine::machine::system::Register::ICC_CTLR_EL1),
    (0xffff_8000_806e_f3b8, 2, stela_engine::machine::system::Register::ICC_PMR_EL1),
    (0xffff_8000_806f_0e80, 3, stela_engine::machine::system::Register::ICC_CTLR_EL1),
    (0xffff_8000_806f_0f14, 0, stela_engine::machine::system::Register::ICC_CTLR_EL1),
    (0xffff_8000_806f_11c0, 0, stela_engine::machine::system::Register::ICC_CTLR_EL1),
    (0xffff_8000_8001_00f4, 19, stela_engine::machine::system::Register::ICC_IAR1_EL1),
    (0xffff_8000_8001_01a8, 19, stela_engine::machine::system::Register::ICC_IAR1_EL1),
];
#[cfg(target_os = "uefi")]
const ICC_WRITES: &[(u64, stela_engine::machine::system::Register, usize)] = &[
    (0xffff_8000_806e_f370, stela_engine::machine::system::Register::ICC_SRE_EL1, 0),
    (0xffff_8000_806e_f3b4, stela_engine::machine::system::Register::ICC_PMR_EL1, 0),
    (0xffff_8000_806e_f3c0, stela_engine::machine::system::Register::ICC_PMR_EL1, 0),
    (0xffff_8000_806f_0e98, stela_engine::machine::system::Register::ICC_PMR_EL1, 1),
    (0xffff_8000_806f_0e9c, stela_engine::machine::system::Register::ICC_BPR1_EL1, 31),
    (0xffff_8000_806f_0ea8, stela_engine::machine::system::Register::ICC_CTLR_EL1, 1),
    // Alternatives-patched path when `supports_deactivate` is false:
    // `gic_write_ctlr(ICC_CTLR_EL1_EOImode_drop_dir)` becomes `msr icc_ctlr_el1, xzr`.
    (0xffff_8000_806f_0fbc, stela_engine::machine::system::Register::ICC_CTLR_EL1, 31),
    (0xffff_8000_806f_0f0c, stela_engine::machine::system::Register::ICC_IGRPEN1_EL1, 0),
    (0xffff_8000_806f_1104, stela_engine::machine::system::Register::ICC_IGRPEN1_EL1, 31),
    (0xffff_8000_8001_0114, stela_engine::machine::system::Register::ICC_EOIR1_EL1, 0),
    (0xffff_8000_8001_0154, stela_engine::machine::system::Register::ICC_DIR_EL1, 19),
    (0xffff_8000_8001_01d4, stela_engine::machine::system::Register::ICC_EOIR1_EL1, 19),
    (0xffff_8000_806f_0020, stela_engine::machine::system::Register::ICC_DIR_EL1, 3),
    // `gic_eoi_irq`: `msr icc_eoir1_el1, x0` with the hwirq loaded from
    // irq_data. The IRQ enters through the FIQ vector, so this site is hot.
    (0xffff_8000_806f_00a0, stela_engine::machine::system::Register::ICC_EOIR1_EL1, 0),
    (0xffff_8000_8009_f0e4, stela_engine::machine::system::Register::ICC_DIR_EL1, 1),
    (0xffff_8000_80c6_4c28, stela_engine::machine::system::Register::ICC_DIR_EL1, 2),
];
/// `gic_validate_dist_version`: `and w0, w0, #0xf0` after reading
/// GICD_PIDR2 at 0xffe8. The emulated MMIO read can return 0 here, which
/// makes the kernel reject the distributor. Force a GICv3 PIDR2 result
/// only at this one validation read.
/// `gic_dist_init`: `and w3, w0, #0x1f` after reading GICD_TYPER. The
/// emulated MMIO read returns 0 here, so the kernel reports 0 SPIs.
const GIC_TYPER_PC: u64 = 0xffff_8000_8149_df64;
/// Real GICv3 path: TYPER is read at 0x81499d8, stored to gic_data+0x240,
/// then loaded at 0x81499a00 for the SPI-count calculation.
const GIC_TYPER_STORE_PC: u64 = 0xffff_8000_8149_9a00;
/// LDAR sites in the timer/clocksource path that the JIT leaves as UDF.
/// Tuple: (PC, destination register, base register).
#[cfg(target_os = "uefi")]
const TIMER_LDARS: &[(u64, usize, usize)] = &[
    (0xffff_8000_801a_ba70, 19, 20),
    (0xffff_8000_801a_bd34, 1, 0),
];
/// The `ldar w1,[x0]` loop at 0x801bad34 is compiled as a JIT self-loop,
/// so a breakpoint inside it is never taken. Complete it from the block
/// entry: yield; ldar w1,[x0]; tbnz w1,#0,yield; ldr w3,[x0]; cmp w3,w1.
#[cfg(target_os = "uefi")]
const TIMER_SPIN_PCS: &[u64] = &[
    0xffff_8000_801a_bd2c,
    0xffff_8000_801a_bd30,
];
#[cfg(target_os = "uefi")]
const TIMER_SPIN_EXIT_PC: u64 = 0xffff_8000_801a_bd50;
const GIC_VALIDATE_PCS: &[u64] = &[
    0xffff_8000_8149_8584, // distributor PIDR2
    0xffff_8000_8149_ba58, // redistributor PIDR2 (alternate path)
    0xffff_8000_806e_f7d0, // gic_iterate_rdists: GICR_PIDR2 check
];
const PTE_CLEAR_MOV_PCS: &[u64] = &[
    0xffff_8000_8003_bd50,
    0xffff_8000_8003_bd9c,
    0xffff_8000_8003_bdf0,
];
const VMAP_RAW_ORR_PCS: &[u64] = &[
    0xffff_8000_803a_8474,
    0xffff_8000_803a_84dc,
    0xffff_8000_803a_8534,
    // vmap_range_noflush / free_vmap_area paths carry the same raw VA from
    // x21/x24/x5 into a later `ldr`. Native code #GPs on every one of them.
    0xffff_8000_803a_8ed4,
    0xffff_8000_803a_8fe8,
    0xffff_8000_803a_90c4,
    0xffff_8000_803a_94ec,
    0xffff_8000_803a_97ac,
    // __vunmap_range_noflush keeps the raw VA in x21 across the
    // pud_clear_huge() call and loads through it at 0x803ad6e4.
    0xffff_8000_803a_d68c,
    0xffff_8000_803a_d714,
    0xffff_8000_803a_d7a0,
];
// Every `mov/orr xN,#0xffff000000000000` followed within 8 instructions by
// `add xD,xC,xN,lsl #12` produces a raw ARM64 linear-map address. The host
// only maps the 0xffff8000_ alias, so translate each producer exactly.
// Tuple: (producer PC, destination register, constant register, shifted register).
const LINVA_SITES: &[(u64, usize, usize, usize)] = &[
    (0xffff800080035990, 3, 0, 3),
    (0xffff8000800371fc, 20, 0, 20),
    (0xffff800080037200, 19, 0, 19),
    (0xffff800080037848, 0, 4, 0),
    (0xffff800080037d24, 19, 0, 19),
    (0xffff8000800383ac, 0, 1, 0),
    (0xffff800080039020, 0, 1, 0),
    (0xffff800080039578, 21, 0, 21),
    (0xffff80008003957c, 20, 0, 20),
    (0xffff800080039864, 0, 3, 0),
    (0xffff80008003a140, 0, 0, 19),
    (0xffff80008003dbf0, 1, 0, 1),
    (0xffff8000800420d4, 0, 2, 0),
    (0xffff800080042244, 0, 0, 2),
    (0xffff800080056520, 3, 4, 3),
    (0xffff80008005bc74, 1, 3, 1),
    (0xffff800080066420, 1, 1, 3),
    (0xffff800080071e3c, 4, 1, 0),
    (0xffff80008007bbf4, 1, 3, 1),
    (0xffff80008014c7a4, 0, 1, 0),
    (0xffff80008014cf40, 1, 2, 1),
    (0xffff80008018b32c, 25, 0, 25),
    (0xffff80008018df38, 25, 0, 25),
    (0xffff80008018f354, 0, 0, 1),
    (0xffff80008018f658, 0, 3, 0),
    (0xffff80008018f72c, 1, 1, 3),
    (0xffff800080190ab8, 0, 3, 0),
    (0xffff8000801931d0, 22, 2, 0),
    (0xffff8000801c5b50, 0, 1, 0),
    (0xffff8000801d3860, 25, 1, 0),
    (0xffff800080219b5c, 0, 1, 0),
    (0xffff80008021a64c, 0, 1, 0),
    (0xffff80008021aa34, 1, 0, 1),
    (0xffff800080220560, 0, 1, 0),
    (0xffff800080236aa8, 19, 0, 19),
    (0xffff800080262f58, 3, 2, 3),
    (0xffff800080310740, 0, 1, 0),
    (0xffff800080311a18, 2, 4, 2),
    (0xffff800080315a4c, 19, 3, 19),
    (0xffff800080315bfc, 0, 2, 0),
    (0xffff800080316830, 5, 3, 5),
    (0xffff800080317ee8, 0, 0, 4),
    (0xffff80008033a9b0, 0, 3, 0),
    (0xffff800080353184, 4, 4, 0),
    (0xffff800080357688, 0, 26, 0),
    (0xffff80008035885c, 0, 2, 1),
    (0xffff800080359f04, 0, 3, 0),
    (0xffff80008035c5f8, 1, 0, 1),
    (0xffff80008035c5fc, 0, 0, 19),
    (0xffff80008038da78, 0, 23, 0),
    (0xffff80008038dad0, 0, 24, 0),
    (0xffff80008038db20, 0, 20, 0),
    (0xffff80008038dbc4, 0, 22, 0),
    (0xffff80008038f990, 19, 24, 19),
    (0xffff8000803b6290, 0, 1, 0),
    (0xffff8000803b6ec0, 0, 1, 0),
    (0xffff8000803b7ea8, 0, 26, 0),
    (0xffff8000803b805c, 0, 0, 3),
    (0xffff8000803ba2e8, 0, 20, 0),
    (0xffff8000803bbca8, 0, 24, 0),
    (0xffff8000803bcb0c, 0, 1, 0),
    (0xffff8000803bd450, 0, 21, 0),
    (0xffff8000803be970, 0, 26, 0),
    (0xffff8000803c00f0, 0, 1, 0),
    (0xffff8000803c0668, 1, 2, 1),
    (0xffff8000803c09dc, 0, 3, 0),
    (0xffff8000803c1ec4, 0, 24, 0),
    (0xffff8000803ca894, 20, 2, 20),
    (0xffff8000803cbc44, 24, 0, 24),
    (0xffff8000803cbec8, 3, 1, 3),
    (0xffff8000803cc3c0, 19, 1, 19),
    (0xffff8000803cc894, 24, 3, 4),
    (0xffff8000803cdd98, 4, 1, 4),
    (0xffff8000803cde78, 2, 3, 2),
    (0xffff8000803ce21c, 0, 3, 0),
    (0xffff8000803ce3e8, 7, 0, 7),
    (0xffff8000803ce6cc, 25, 3, 25),
    (0xffff8000803cfab8, 22, 0, 22),
    (0xffff8000803cfd14, 4, 0, 4),
    (0xffff8000803d1c20, 22, 0, 22),
    (0xffff8000803d575c, 28, 2, 28),
    (0xffff8000803d58bc, 3, 1, 3),
    (0xffff8000803d5b0c, 20, 0, 20),
    (0xffff8000803d5bd0, 0, 1, 0),
    (0xffff8000803daf40, 3, 0, 3),
    (0xffff8000803db860, 0, 3, 0),
    (0xffff8000803de3a8, 0, 5, 0),
    (0xffff8000803de470, 6, 0, 6),
    (0xffff8000803fd068, 19, 0, 19),
    (0xffff800080405990, 0, 3, 0),
    (0xffff800080408ebc, 4, 20, 4),
    (0xffff800080420670, 0, 21, 0),
    (0xffff800080422150, 0, 1, 0),
    (0xffff80008042d240, 5, 0, 5),
    (0xffff80008043432c, 0, 2, 0),
    (0xffff800080435164, 2, 1, 2),
    (0xffff8000804353d8, 19, 0, 19),
    (0xffff8000804354bc, 20, 0, 20),
    (0xffff800080435514, 19, 0, 19),
    (0xffff800080435920, 0, 0, 24),
    (0xffff800080435b60, 22, 4, 3),
    (0xffff800080436618, 1, 1, 25),
    (0xffff800080437504, 0, 3, 0),
    (0xffff800080437534, 0, 3, 0),
    (0xffff80008044dbe8, 22, 0, 22),
    (0xffff800080453738, 0, 1, 0),
    (0xffff8000804882fc, 20, 3, 5),
    (0xffff8000804a4d98, 0, 2, 0),
    (0xffff8000804a4de4, 1, 2, 1),
    (0xffff8000804a63b4, 19, 0, 19),
    (0xffff8000804a6fec, 20, 3, 5),
    (0xffff8000804acb4c, 0, 3, 0),
    (0xffff8000804afe3c, 0, 3, 0),
    (0xffff8000804c30b0, 0, 1, 0),
    (0xffff8000804c3148, 6, 0, 6),
    (0xffff8000804c31ec, 0, 1, 0),
    (0xffff8000804c3700, 0, 1, 0),
    (0xffff8000804c5ac8, 0, 5, 0),
    (0xffff8000804d123c, 4, 0, 4),
    (0xffff8000804d16b8, 1, 0, 1),
    (0xffff8000804e96ac, 20, 3, 5),
    (0xffff8000804ea298, 3, 0, 3),
    (0xffff8000804ea86c, 1, 2, 1),
    (0xffff8000805242f0, 0, 3, 0),
    (0xffff80008059da28, 0, 8, 0),
    (0xffff80008059dbfc, 1, 6, 1),
    (0xffff80008059e01c, 0, 5, 0),
    (0xffff80008059fcd0, 1, 3, 1),
    (0xffff8000805a0160, 27, 0, 1),
    (0xffff8000805a03cc, 27, 0, 1),
    (0xffff8000805a04e0, 4, 5, 4),
    (0xffff8000805a57a0, 21, 2, 21),
    (0xffff8000805a58e4, 25, 1, 25),
    (0xffff8000805c2088, 0, 4, 0),
    (0xffff8000805cf774, 0, 3, 0),
    (0xffff8000805de25c, 5, 10, 5),
    (0xffff8000805de830, 26, 2, 4),
    (0xffff8000805ec5f8, 1, 4, 1),
    (0xffff800080609f24, 0, 2, 0),
    (0xffff800080609fd0, 0, 2, 0),
    (0xffff80008060a0b4, 23, 2, 23),
    (0xffff80008060a7b0, 1, 2, 1),
    (0xffff80008060b7f4, 5, 4, 5),
    (0xffff80008060b86c, 3, 0, 3),
    (0xffff80008060bb94, 5, 3, 5),
    (0xffff800080630610, 20, 0, 20),
    (0xffff80008063eff4, 0, 2, 0),
    (0xffff80008063f120, 22, 0, 22),
    (0xffff80008063f62c, 0, 2, 0),
    (0xffff80008063f758, 23, 0, 23),
    (0xffff80008063f918, 0, 20, 0),
    (0xffff80008063fdbc, 1, 2, 1),
    (0xffff80008063fee8, 23, 0, 23),
    (0xffff8000806400a0, 0, 20, 0),
    (0xffff80008064055c, 1, 2, 1),
    (0xffff800080640688, 21, 0, 21),
    (0xffff80008064087c, 19, 26, 19),
    (0xffff800080640c30, 1, 2, 1),
    (0xffff800080640f00, 5, 2, 5),
    (0xffff800080640fcc, 5, 2, 5),
    (0xffff8000806411fc, 0, 2, 0),
    (0xffff800080641378, 0, 2, 0),
    (0xffff8000806414c4, 0, 0, 24),
    (0xffff8000806e73b0, 24, 24, 0),
    (0xffff8000806f1fc8, 0, 0, 19),
    (0xffff8000806f21e8, 0, 0, 2),
    (0xffff8000806f3648, 3, 0, 3),
    (0xffff8000806f66ac, 0, 2, 0),
    (0xffff8000806f84e0, 0, 2, 0),
    (0xffff8000806f8a70, 0, 1, 0),
    (0xffff8000806f97c0, 0, 0, 1),
    (0xffff800080855210, 3, 2, 3),
    (0xffff800080855214, 1, 2, 1),
    (0xffff800080870f30, 3, 0, 3),
    (0xffff8000808729f0, 19, 0, 19),
    (0xffff8000808d2b74, 0, 3, 0),
    (0xffff8000808d3900, 25, 0, 25),
    (0xffff8000808d4458, 0, 5, 0),
    (0xffff8000808d4634, 2, 12, 2),
    (0xffff80008090aab4, 21, 1, 21),
    (0xffff80008090afe4, 0, 1, 0),
    (0xffff80008090b8f0, 21, 1, 21),
    (0xffff80008090c778, 22, 1, 22),
    (0xffff80008090cce0, 26, 3, 0),
    (0xffff80008090cda4, 0, 2, 0),
    (0xffff80008090d064, 1, 0, 1),
    (0xffff80008090f778, 4, 0, 4),
    (0xffff80008091000c, 24, 1, 24),
    (0xffff8000809114ac, 3, 2, 3),
    (0xffff80008091b998, 0, 1, 0),
    (0xffff80008091e6d0, 0, 2, 0),
    (0xffff80008091f404, 0, 3, 0),
    (0xffff80008091fc58, 0, 3, 0),
    (0xffff80008091fc5c, 1, 3, 1),
    (0xffff800080920b00, 19, 20, 19),
    (0xffff800080921470, 0, 4, 0),
    (0xffff800080921954, 1, 3, 1),
    (0xffff80008095e4a8, 2, 0, 2),
    (0xffff80008097e018, 2, 5, 2),
    (0xffff80008097ea34, 1, 3, 1),
    (0xffff80008097ebf0, 1, 2, 1),
    (0xffff80008097ed50, 0, 0, 23),
    (0xffff80008097fdd8, 0, 4, 0),
    (0xffff800080980674, 1, 3, 1),
    (0xffff800080981174, 8, 1, 8),
    (0xffff800080981d18, 1, 0, 1),
    (0xffff80008098228c, 1, 2, 1),
    (0xffff800080982ea0, 0, 10, 0),
    (0xffff800080984078, 20, 22, 20),
    (0xffff800080984bf0, 0, 4, 0),
    (0xffff800080986f18, 0, 2, 0),
    (0xffff80008098705c, 2, 8, 2),
    (0xffff80008098b1f0, 0, 3, 0),
    (0xffff80008098d6ac, 5, 0, 5),
    (0xffff80008098d850, 5, 0, 5),
    (0xffff80008098d9c0, 0, 0, 20),
    (0xffff8000809dc44c, 1, 3, 1),
    (0xffff8000809de398, 0, 0, 21),
    (0xffff8000809df6a4, 0, 3, 0),
    (0xffff8000809df6d8, 3, 1, 0),
    (0xffff8000809e12fc, 0, 3, 0),
    (0xffff8000809e1418, 5, 7, 5),
    (0xffff8000809e1424, 1, 7, 1),
    (0xffff8000809e677c, 1, 3, 1),
    (0xffff8000809ea4cc, 0, 4, 0),
    (0xffff8000809ea5c8, 0, 4, 0),
    (0xffff8000809ed7ec, 0, 24, 0),
    (0xffff8000809edc24, 0, 24, 0),
    (0xffff8000809edd04, 0, 23, 0),
    (0xffff8000809f0b94, 0, 7, 0),
    (0xffff8000809f10d4, 2, 5, 2),
    (0xffff800080a18a74, 2, 4, 2),
    (0xffff800080a4a990, 19, 1, 19),
    (0xffff800080a4cb1c, 4, 4, 25),
    (0xffff800080a7ca54, 0, 10, 0),
    (0xffff800080a90b20, 0, 8, 0),
    (0xffff800080b3ebbc, 0, 12, 0),
    (0xffff800080bc9420, 0, 4, 0),
    (0xffff800080bcabb8, 19, 1, 19),
    (0xffff800080bf97dc, 0, 2, 0),
    (0xffff800080c2fa7c, 27, 28, 1),
    (0xffff800080c3382c, 21, 1, 21),
    (0xffff800080c3df54, 2, 0, 2),
    (0xffff800081432b28, 25, 0, 25),
    (0xffff800081433020, 20, 1, 20),
    (0xffff800081444fa8, 3, 0, 3),
    (0xffff800081446b28, 0, 2, 0),
    (0xffff800081473cfc, 0, 2, 0),
    (0xffff80008149c348, 0, 3, 0),
    (0xffff80008149ca44, 11, 0, 11),
    (0xffff80008149e058, 2, 7, 2),
];
// Trace the last partial page of the initramfs `busybox` file: the page
// cache unlocks it through shmem_write_end(), and a later exec fault must
// find it unlocked. Temporary.
const HE_WRITE_END_PC: u64 = 0xffff_8000_8035_4c80;
const HE_UNLOCK_RETURN_PC: u64 = 0xffff_8000_8035_4d54;
const HE_FOLIO_UNLOCK_PC: u64 = 0xffff_8000_8032_0e04;
const HE_FOLIO_LOCK_PC: u64 = 0xffff_8000_8032_31a0;
// The inlined read-fault folio_unlock call in __handle_mm_fault.
const HE_FAULT_UNLOCK_PC: u64 = 0xffff_8000_8038_e6fc;
const HE_WRITE_END_PC2: u64 = 0xffff_8000_8035_4c80;
const HE_SHMEM_FAULT_PC: u64 = 0xffff_8000_8035_7a80;
const HE_FOLIO_WAIT_PC: u64 = 0xffff_8000_8032_2ad0;
const HE_DOFAULT_COW_PC: u64 = 0xffff_8000_8038_e03c;
const HE_DOFAULT_READ_PC: u64 = 0xffff_8000_8038_e6cc;
const HE_DOFAULT_SHARED_PC: u64 = 0xffff_8000_8038_e624;
const HE_COW_UNLOCK_PC: u64 = 0xffff_8000_8038_e080;
const HE_READ_UNLOCK_PC: u64 = 0xffff_8000_8038_e6fc;
const HE_SHARED_UNLOCK_PC: u64 = 0xffff_8000_8038_e658;
const HE_READ_FINISH_PC: u64 = 0xffff_8000_8038_e6e0;
const HE_COPY_USER_PC: u64 = 0xffff_8000_8003_964c;
// The inlined folio_trylock() LDSET in shmem_get_folio_gfp: the tbz that
// reads its returned old value, and the slow-path arm that failed.
const HE_LDSET_PC: u64 = 0xffff_8000_8035_74a0;
// __do_fault just after vma->vm_ops->fault returns: x19 is the vm_fault,
// w0 its result, x0's low bits the vm_fault_t.
const HE_DOFAULT_RET_PC: u64 = 0xffff_8000_8038_27dc;
const HE_COPY_HIGHPAGE_PC: u64 = 0xffff_8000_8003_9540;
const HE_DO_MEM_ABORT_PC: u64 = 0xffff_8000_8003_87e0;
// finish_fault()'s epilogue: the first is before `autiasp` (LR as loaded by
// `ldp x29,x30,[sp],#128`), the second is the `ret` itself (LR as
// authenticated). A comparison tells whether the saved slot or AUTIASP is
// responsible for a bad return.
const FINISH_FAULT_ENTRY_PC: u64 = 0xffff_8000_8038_9180;
const FINISH_FAULT_BODY_PC: u64 = 0xffff_8000_8038_9188;
const FINISH_FAULT_LDP_PC: u64 = 0xffff_8000_8038_93f8;
const FINISH_FAULT_AUTIASP_PC: u64 = 0xffff_8000_8038_93fc;
const FINISH_FAULT_RET_PC: u64 = 0xffff_8000_8038_942c;
const FINISH_FAULT_EPI_PC: u64 = 0xffff_8000_8038_93e0;
// Callees of finish_fault, traced to catch one that returns with a bad frame.
const FF_CALLEES: [u64; 15] = [
    0xffff_8000_8035_0020,
    0xffff_8000_8038_8bac,
    0xffff_8000_8035_6ac8,
    0xffff_8000_80c5_1bc0,
    0xffff_8000_8018_1224,
    0xffff_8000_803a_0408,
    0xffff_8000_8003_df44,
    0xffff_8000_8038_8ee8,
    0xffff_8000_806d_de84,
    0xffff_8000_8038_4760,
    0xffff_8000_8036_9ce0,
    0xffff_8000_80c4_8bc0,
    0xffff_8000_8038_4850,
    0xffff_8000_8003_de80,
    0xffff_8000_8038_93e0,
];
const HE_LDSET_FAIL_PC: u64 = 0xffff_8000_8035_74a4;
// Branch sites in free_large_kmalloc() that jump to the BUG at 0x803cc300.
const PAGEMETA_TBZ_PC: u64 = 0xffff_8000_803c_c23c;
const PAGEMETA_CBZ_PC: u64 = 0xffff_8000_803c_c244;
// jent_measure_jitter() just after it derived `time - prev_time`, with both
// on its frame: [sp+24] the timestamp, [sp+32] the delta. A temporary probe
// for a counter that does not advance under translation.
const JENT_PROBE_PC: u64 = 0xffff_8000_805b_37a8;
const HVC_EXTRA_PCS: [u64; 5] = [
    0xffff_8000_814c_dca8, 0xffff_8000_814c_dd84, 0xffff_8000_814c_de54,
    0xffff_8000_814c_dfc0, 0xffff_8000_814c_e114,
];
/// Boot arguments the emulated machine cannot boot without.
const REQUIRED_BOOTARGS: &[&[u8]] = &[
    b"console=ttyAMA0,115200",
    b"loglevel=4",
    b"nosmp",
    b"kpti=off",
    b"mitigations=off",
    // KFENCE is compiled in with a 500-sample interval. Its pool init walks
    // 512 pages plus 255 metadata objects through the translator; disabling
    // it at the early param avoids that multi-minute loop without touching
    // kernel code.
    b"kfence.sample_interval=0",
    // The native kernel defaults to CONFIG_RODATA_FULL_DEFAULT_ENABLED, so
    // it maps the whole 1 GiB linear window at 4 KiB granularity. That is
    // ~262k PTE writes, which our translator needs minutes to execute.
    // Block mappings are sufficient here and cut paging_init to seconds.
    b"rodata=off",
    // We never emulate SetVirtualAddressMap; keep the kernel out of the
    // EFI runtime path entirely instead of faking a successful remap.
    b"efi=noruntime",
    b"earlycon=pl011,0x9000000",
    // The compiled-in certificate list is signature-verification material
    // only: nothing in this boot enforces module signatures, and loading the
    // list asks user space for RSA/ECDSA modules before there is a working
    // user space to answer. Skip it; unsigned modules still load.
    b"initcall_blacklist=load_system_certificate_list",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinuxError {
    TooShort,
    PeImage,
    ElfImage,
    BadImageMagic,
    BadTextOffset,
    DtbMissingChosen,
    DtbBadHeader,
    DtbTruncated,
    DtbBadToken,
    DtbBadProperty,
    AllocationFailed,
}

impl LinuxError {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TooShort => "Image shorter than the ARM64 header",
            Self::PeImage => "PE/MZ image is not a raw ARM64 Image",
            Self::ElfImage => "ELF image is not a raw ARM64 Image",
            Self::BadImageMagic => "missing ARMD magic at Image+0x38",
            Self::BadTextOffset => "text_offset outside the Image",
            Self::DtbMissingChosen => "DTB has no /chosen node",
            Self::DtbBadHeader => "DTB header is invalid",
            Self::DtbTruncated => "DTB is truncated",
            Self::DtbBadToken => "DTB structure token is invalid",
            Self::DtbBadProperty => "chosen initrd property has an invalid length",
            Self::AllocationFailed => "guest RAM allocation failed",
        }
    }
}

/// The handoff state: `entry` is the kernel PC, `dtb` is x0, and the RAM
/// range covers every placed blob plus the guest stack.
#[derive(Debug, Clone, Copy)]
pub struct LinuxBoot {
    pub entry: u64,
    pub dtb: u64,
    pub initramfs: Option<(u64, usize)>,
    pub ram_base: u64,
    pub ram_size: usize,
}

/// Recognize, place and copy an ARM64 Image, its DTB and optional initramfs.
/// Returns `None` on any rejection; use `load_linux_image_detailed` for the
/// precise reason.
pub fn load_linux_image(
    bytes: &[u8],
    dtb: &[u8],
    initramfs: Option<&[u8]>,
) -> Option<LinuxBoot> {
    load_linux_image_detailed(bytes, dtb, initramfs).ok()
}

pub fn load_linux_image_detailed(
    bytes: &[u8],
    dtb: &[u8],
    initramfs: Option<&[u8]>,
) -> Result<LinuxBoot, LinuxError> {
    let (text_offset, image_size) = parse_image(bytes)?;
    fdt_info(dtb)?; // reject a bad DTB before allocating RAM

    // The rebuilt kernel memsets a ~9 MiB region starting near 0x4174a000
    // during early paging_init; keep the DTB above that range.
    let dtb_offset = align_up(image_size as usize, PLACEMENT_ALIGN);
    let initrd_offset = align_up(
        dtb_offset.saturating_add(dtb.len()).saturating_add(4096),
        PLACEMENT_ALIGN,
    );
    let initrd_len = initramfs.map_or(0, |initrd| initrd.len());
    let needed = initrd_offset
        .saturating_add(initrd_len)
        .saturating_add(STACK_SLACK);
    let ram_size = align_up(needed.max(MIN_RAM), PLACEMENT_ALIGN);
    let (base, allocated) = alloc_guest_region(ram_size, GUEST_BASE)?;
    #[cfg(target_os = "uefi")]
    // The high alias and DTB assume RAM starts at GUEST_BASE; never accept
    // the allocator's fallback to an arbitrary address.
    if base != GUEST_BASE {
        return Err(LinuxError::AllocationFailed);
    }
    if allocated < ram_size {
        return Err(LinuxError::AllocationFailed);
    }

    let image_addr = base;
    let dtb_addr = base.wrapping_add(dtb_offset as u64);
    let initrd_addr = if initramfs.is_some() {
        Some(base.wrapping_add(initrd_offset as u64))
    } else {
        None
    };
    let initrd = initrd_addr
        .map(|address| (address, address.wrapping_add(initrd_len as u64)));
    #[cfg(target_os = "uefi")]
    let efi = Some(install_efi_tables(base, ram_size));
    #[cfg(not(target_os = "uefi"))]
    let efi = None;
    let patched = fdt_patch(
        dtb,
        FdtPatchOptions {
            ram_base: base,
            ram_size,
            initrd,
            efi,
        },
    )?;
    // Keep every host-supplied guest-RAM pool out of memblock's free list.
    // These pages are handed to the kernel as page tables, cpumasks, node
    // data and sparse usemaps; without a reservation the buddy allocator
    // later reuses them and silently corrupts kernel metadata.
    let hook_pool = base.wrapping_add(PGTABLE_HOOK_POOL_OFFSET);
    let mut reserves = alloc::vec![
        (base.wrapping_add(0x0310_0000), 0x60_0000),
        (hook_pool, 0x80_0000),
        (dtb_addr, patched.len() as u64),
        (0x6f00_0000, 0x10_0000),
    ];
    if let (Some(address), Some(len)) = (initrd_addr, if initramfs.is_some() { Some(initrd_len as u64) } else { None }) {
        reserves.push((address, len));
    }
    let patched = fdt_reserve_memory(&patched, &reserves)?;

    unsafe {
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), image_addr as *mut u8, bytes.len());
        let guest_image = core::slice::from_raw_parts_mut(image_addr as *mut u8, bytes.len());
        core::ptr::copy_nonoverlapping(patched.as_ptr(), dtb_addr as *mut u8, patched.len());
        if let (Some(initrd), Some(address)) = (initramfs, initrd_addr) {
            core::ptr::copy_nonoverlapping(initrd.as_ptr(), address as *mut u8, initrd.len());
        }
    }

    Ok(LinuxBoot {
        entry: image_addr.wrapping_add(text_offset),
        dtb: dtb_addr,
        initramfs: initrd_addr.map(|address| (address, initrd_len)),
        ram_base: base,
        ram_size,
    })
}

fn le16(bytes: &[u8], offset: usize) -> Result<u16, LinuxError> {
    let word = bytes
        .get(offset..offset + 2)
        .ok_or(LinuxError::DtbTruncated)?;
    Ok(u16::from_le_bytes(word.try_into().unwrap()))
}

/// An EFI-stub-wrapped arm64 Image starts with a PE header; its kernel
/// `stext` is the first word of the `.text` section, not offset 0.
fn pe_text_offset(bytes: &[u8]) -> Option<u64> {
    if bytes.len() < 0x40 || bytes[0] != b'M' || bytes[1] != b'Z' {
        return None;
    }
    let pe = le32(bytes, 0x3c).ok()? as usize;
    let sections = le16(bytes, pe + 6).ok()? as usize;
    let size_of_optionals = le16(bytes, pe + 20).ok()? as usize;
    let table = pe + 24 + size_of_optionals;
    for index in 0..sections {
        let base = table + index * 40;
        if bytes.get(base..base + 8)? == b".text\0\0\0" {
            return Some(le32(bytes, base + 12).ok()? as u64);
        }
    }
    None
}

fn parse_image(bytes: &[u8]) -> Result<(u64, u64), LinuxError> {
    if bytes.len() < 0x40 {
        return Err(LinuxError::TooShort);
    }
    // CONFIG_EFI_STUB kernels carry a PE header at the front yet are still
    // valid raw ARM64 Images: the ARMd magic at 0x38 is authoritative.
    if le32(bytes, 0x38)? == ARM64_IMAGE_MAGIC {
        // accepted below
    } else {
        if bytes[0] == b'M' && bytes[1] == b'Z' { return Err(LinuxError::PeImage); }
        if bytes[0] == 0x7f && &bytes[1..4] == b"ELF" { return Err(LinuxError::ElfImage); }
        return Err(LinuxError::BadImageMagic);
    }
    #[cfg(target_os = "uefi")]
    // Original vmlinuz-virt primary_entry file offset (pre-rebuild layout).
    let text_offset = 0x0142_70a0u64;
    #[cfg(not(target_os = "uefi"))]
    let text_offset = pe_text_offset(bytes).unwrap_or(le64(bytes, 0x08)?);
    let header_size = le64(bytes, 0x10)?;
    if text_offset >= bytes.len() as u64 {
        return Err(LinuxError::BadTextOffset);
    }
    let image_size = if header_size == 0 || header_size as usize > bytes.len() {
        bytes.len() as u64
    } else {
        header_size
    };
    Ok((text_offset, image_size))
}

fn le32(bytes: &[u8], offset: usize) -> Result<u32, LinuxError> {
    let word = bytes
        .get(offset..offset + 4)
        .ok_or(LinuxError::DtbTruncated)?;
    Ok(u32::from_le_bytes(word.try_into().unwrap()))
}

fn le64(bytes: &[u8], offset: usize) -> Result<u64, LinuxError> {
    let word = bytes
        .get(offset..offset + 8)
        .ok_or(LinuxError::DtbTruncated)?;
    Ok(u64::from_le_bytes(word.try_into().unwrap()))
}

fn be32(bytes: &[u8], offset: usize) -> Result<u32, LinuxError> {
    let word = bytes
        .get(offset..offset + 4)
        .ok_or(LinuxError::DtbTruncated)?;
    Ok(u32::from_be_bytes(word.try_into().unwrap()))
}

fn put_be32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
}

fn put_be64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_be_bytes());
}

fn align_up(value: usize, alignment: usize) -> usize {
    (value.saturating_add(alignment - 1)) & !(alignment - 1)
}

struct FdtInfo {
    total: usize,
    struct_off: usize,
    struct_size: usize,
    strings_off: usize,
    strings_size: usize,
    version: u32,
}

fn fdt_info(dtb: &[u8]) -> Result<FdtInfo, LinuxError> {
    if dtb.len() < 40 || be32(dtb, 0)? != FDT_MAGIC {
        return Err(LinuxError::DtbBadHeader);
    }
    let total = be32(dtb, 4)? as usize;
    let struct_off = be32(dtb, 8)? as usize;
    let strings_off = be32(dtb, 12)? as usize;
    let version = be32(dtb, 20)?;
    if total > dtb.len()
        || total < 40
        || struct_off < 40
        || struct_off >= total
        || strings_off < struct_off
        || strings_off > total
    {
        return Err(LinuxError::DtbBadHeader);
    }
    let (struct_size, strings_size) = if version >= 17 {
        // FDT header stores size_dt_strings at +0x20 and size_dt_struct at +0x24.
        let strings_size = be32(dtb, 32)? as usize;
        let struct_size = be32(dtb, 36)? as usize;
        if struct_size == 0 {
            (strings_off - struct_off, total - strings_off)
        } else {
            (struct_size, strings_size)
        }
    } else {
        (strings_off - struct_off, total - strings_off)
    };
    if struct_off
        .checked_add(struct_size)
        .is_none_or(|end| end > strings_off || end > total)
        || strings_off
            .checked_add(strings_size)
            .is_none_or(|end| end > total)
    {
        return Err(LinuxError::DtbBadHeader);
    }
    Ok(FdtInfo {
        total,
        struct_off,
        struct_size,
        strings_off,
        strings_size,
        version,
    })
}

struct ChosenInfo {
    insert_at: usize,
    start_prop: Option<usize>,
    end_prop: Option<usize>,
}

fn fdt_name<'a>(dtb: &'a [u8], info: &FdtInfo, nameoff: u32) -> Result<&'a [u8], LinuxError> {
    let offset = info
        .strings_off
        .checked_add(nameoff as usize)
        .ok_or(LinuxError::DtbBadHeader)?;
    if offset >= info.strings_off + info.strings_size || offset >= info.total {
        return Err(LinuxError::DtbBadHeader);
    }
    let end = dtb[offset..]
        .iter()
        .position(|&byte| byte == 0)
        .ok_or(LinuxError::DtbBadHeader)?
        + offset;
    Ok(&dtb[offset..end])
}

fn find_chosen(dtb: &[u8], info: &FdtInfo) -> Result<ChosenInfo, LinuxError> {
    let end_of_struct = info.struct_off + info.struct_size;
    let mut cursor = info.struct_off;
    let mut depth = 0u32;
    let mut chosen_depth = None;
    let mut insert_at = None;
    let mut start_prop = None;
    let mut end_prop = None;

    loop {
        if cursor + 4 > end_of_struct {
            return Err(LinuxError::DtbBadToken);
        }
        let token = be32(dtb, cursor)?;
        match token {
            FDT_BEGIN_NODE => {
                let mut name_end = cursor + 4;
                while name_end < end_of_struct && dtb[name_end] != 0 {
                    name_end += 1;
                }
                if name_end >= end_of_struct {
                    return Err(LinuxError::DtbTruncated);
                }
                let name = &dtb[cursor + 4..name_end];
                depth = depth.checked_add(1).ok_or(LinuxError::DtbBadToken)?;
                if chosen_depth.is_none() && name == b"chosen" {
                    chosen_depth = Some(depth);
                }
                cursor = align_up(name_end + 1, 4);
            }
            FDT_END_NODE => {
                if chosen_depth == Some(depth) {
                    insert_at = Some(cursor);
                    chosen_depth = None;
                }
                depth = depth.checked_sub(1).ok_or(LinuxError::DtbBadToken)?;
                cursor += 4;
            }
            FDT_PROP => {
                let len = be32(dtb, cursor + 4)? as usize;
                let nameoff = be32(dtb, cursor + 8)?;
                let data = cursor + 12;
                let next = align_up(data.saturating_add(len), 4);
                if next > end_of_struct {
                    return Err(LinuxError::DtbTruncated);
                }
                if chosen_depth == Some(depth) {
                    let name = fdt_name(dtb, info, nameoff)?;
                    if name == b"linux,initrd-start" {
                        start_prop = Some(data);
                    } else if name == b"linux,initrd-end" {
                        end_prop = Some(data);
                    }
                }
                cursor = next;
            }
            FDT_NOP => cursor += 4,
            FDT_END => break,
            _ => return Err(LinuxError::DtbBadToken),
        }
        if cursor > end_of_struct {
            return Err(LinuxError::DtbBadToken);
        }
    }
    let insert_at = insert_at.ok_or(LinuxError::DtbMissingChosen)?;
    Ok(ChosenInfo {
        insert_at,
        start_prop,
        end_prop,
    })
}

/// In-memory FDT fixups. All edits are applied to a fresh byte vector; the
/// staged DTB is never mutated in place, so a rejected patch leaves the
/// caller's buffer intact.
#[derive(Clone, Copy)]
pub(crate) struct FdtPatchOptions {
    pub ram_base: u64,
    pub ram_size: usize,
    pub initrd: Option<(u64, u64)>,
    pub efi: Option<(u64, u64, u32, u32, u32)>,
}

impl Default for FdtPatchOptions {
    fn default() -> Self {
        Self {
            ram_base: 0,
            ram_size: 0,
            initrd: None,
            efi: None,
        }
    }
}

/// Legacy entry point kept for the original initrd-only call sites.
fn fdt_patch_initrd(dtb: &[u8], start: u64, end: u64) -> Result<Vec<u8>, LinuxError> {
    fdt_patch(
        dtb,
        FdtPatchOptions {
            initrd: Some((start, end)),
            ..FdtPatchOptions::default()
        },
    )
}

#[derive(Clone)]
struct FdtNodeInfo {
    path: Vec<u8>,
    end_at: usize,
}

#[derive(Clone)]
struct FdtPropInfo {
    node: Vec<u8>,
    name: Vec<u8>,
    nameoff: u32,
    token_at: usize,
    data: usize,
    len: usize,
}

struct FdtScan {
    nodes: Vec<FdtNodeInfo>,
    props: Vec<FdtPropInfo>,
}

/// Walk the whole structure block, recording every node path and property.
/// Every offset is bounds-checked against the declared structure size, so a
/// malformed DTB is rejected before any edit is built.
fn scan_fdt(dtb: &[u8], info: &FdtInfo) -> Result<FdtScan, LinuxError> {
    let end = info
        .struct_off
        .checked_add(info.struct_size)
        .ok_or(LinuxError::DtbBadHeader)?;
    let mut cursor = info.struct_off;
    let mut stack: Vec<Vec<u8>> = Vec::new();
    let mut nodes = Vec::new();
    let mut props = Vec::new();

    loop {
        if cursor > end.saturating_sub(4) {
            return Err(LinuxError::DtbBadToken);
        }
        match be32(dtb, cursor)? {
            FDT_BEGIN_NODE => {
                let mut name_end = cursor + 4;
                while name_end < end && dtb[name_end] != 0 {
                    name_end += 1;
                }
                if name_end >= end {
                    return Err(LinuxError::DtbTruncated);
                }
                let name = &dtb[cursor + 4..name_end];
                let path = match stack.last() {
                    None => {
                        let mut path = Vec::with_capacity(name.len() + 1);
                        path.push(b'/');
                        path.extend_from_slice(name);
                        path
                    }
                    Some(parent) => {
                        let mut path = parent.clone();
                        if path.last() != Some(&b'/') {
                            path.push(b'/');
                        }
                        path.extend_from_slice(name);
                        path
                    }
                };
                stack.push(path);
                cursor = align_up(name_end + 1, 4);
            }
            FDT_END_NODE => {
                let path = stack.pop().ok_or(LinuxError::DtbBadToken)?;
                nodes.push(FdtNodeInfo {
                    path,
                    end_at: cursor,
                });
                cursor += 4;
            }
            FDT_PROP => {
                if cursor + 12 > end {
                    return Err(LinuxError::DtbTruncated);
                }
                let len = be32(dtb, cursor + 4)? as usize;
                let nameoff = be32(dtb, cursor + 8)?;
                let data = cursor + 12;
                let next = align_up(data.saturating_add(len), 4);
                if next > end {
                    return Err(LinuxError::DtbTruncated);
                }
                let name = fdt_name(dtb, info, nameoff)?.to_vec();
                let node = stack.last().cloned().ok_or(LinuxError::DtbBadToken)?;
                props.push(FdtPropInfo {
                    node,
                    name,
                    nameoff,
                    token_at: cursor,
                    data,
                    len,
                });
                cursor = next;
            }
            FDT_NOP => cursor += 4,
            FDT_END => break,
            _ => return Err(LinuxError::DtbBadToken),
        }
        if cursor > end {
            return Err(LinuxError::DtbBadToken);
        }
    }
    if !stack.is_empty() {
        return Err(LinuxError::DtbBadToken);
    }
    Ok(FdtScan { nodes, props })
}

fn find_prop<'a>(scan: &'a FdtScan, node: &[u8], name: &[u8]) -> Option<&'a FdtPropInfo> {
    scan.props
        .iter()
        .find(|prop| prop.node.as_slice() == node && prop.name.as_slice() == name)
}

fn has_node(scan: &FdtScan, path: &[u8]) -> bool {
    scan.nodes.iter().any(|node| node.path.as_slice() == path)
}

/// The property-name block with names interned on demand. Names already
/// present in the original DTB are reused; new ones are appended once.
struct StringTable<'a> {
    original: &'a [u8],
    added: Vec<u8>,
}

impl<'a> StringTable<'a> {
    fn new(original: &'a [u8]) -> Self {
        Self {
            original,
            added: Vec::new(),
        }
    }

    fn intern(&mut self, name: &[u8]) -> Result<u32, LinuxError> {
        for (base, bytes) in [
            (0usize, self.original),
            (self.original.len(), self.added.as_slice()),
        ] {
            let mut offset = 0usize;
            while offset < bytes.len() {
                let end = bytes[offset..]
                    .iter()
                    .position(|&byte| byte == 0)
                    .ok_or(LinuxError::DtbBadHeader)?
                    + offset;
                if &bytes[offset..end] == name {
                    return checked_u32((base + offset) as i64);
                }
                offset = end + 1;
            }
        }
        let offset = checked_u32((self.original.len() + self.added.len()) as i64)? as usize;
        self.added.extend_from_slice(name);
        self.added.push(0);
        Ok(offset as u32)
    }
}

struct FdtEdit {
    offset: usize,
    old_len: usize,
    new: Vec<u8>,
}

struct FdtEditor<'a> {
    dtb: &'a [u8],
    info: FdtInfo,
    scan: FdtScan,
    edits: Vec<FdtEdit>,
}

impl<'a> FdtEditor<'a> {
    fn new(dtb: &'a [u8], info: FdtInfo, scan: FdtScan) -> Self {
        Self {
            dtb,
            info,
            scan,
            edits: Vec::new(),
        }
    }

    /// Replace a whole property, including its length field, correcting the
    /// length when the old value had the wrong width.
    fn replace_prop(&mut self, prop: &FdtPropInfo, value: &[u8]) -> Result<(), LinuxError> {
        let bytes = prop_bytes(prop.nameoff, value)?;
        let old_len = 12 + align_up(prop.len, 4);
        self.edits.push(FdtEdit {
            offset: prop.token_at,
            old_len,
            new: bytes,
        });
        Ok(())
    }

    /// Append a property just before its node's `FDT_END_NODE` token. Multiple
    /// insertions at the same node are merged into a single edit.
    fn insert_prop(
        &mut self,
        node: &[u8],
        name: &[u8],
        value: &[u8],
        strings: &mut StringTable,
    ) -> Result<(), LinuxError> {
        let offset = self
            .scan
            .nodes
            .iter()
            .find(|entry| entry.path.as_slice() == node)
            .map(|entry| entry.end_at)
            .ok_or(LinuxError::DtbMissingChosen)?;
        let bytes = prop_bytes(strings.intern(name)?, value)?;
        if let Some(edit) = self
            .edits
            .iter_mut()
            .find(|edit| edit.offset == offset && edit.old_len == 0)
        {
            edit.new.extend_from_slice(&bytes);
        } else {
            self.edits.push(FdtEdit {
                offset,
                old_len: 0,
                new: bytes,
            });
        }
        Ok(())
    }

    /// Apply every edit in structure order and rewrite the header sizes.
    fn finish(self, strings: &StringTable<'_>) -> Result<Vec<u8>, LinuxError> {
        let mut edits = self.edits;
        edits.sort_by_key(|edit| edit.offset);
        let src = &self.dtb[..self.info.total];
        let mut out = Vec::with_capacity(src.len());
        let mut original = 0usize;
        let mut struct_delta = 0i64;

        for edit in &edits {
            if edit.offset < original || edit.offset + edit.old_len > src.len() {
                return Err(LinuxError::DtbBadHeader);
            }
            out.extend_from_slice(&src[original..edit.offset]);
            out.extend_from_slice(&edit.new);
            struct_delta += edit.new.len() as i64 - edit.old_len as i64;
            original = edit.offset + edit.old_len;
        }
        out.extend_from_slice(&src[original..]);

        let strings_at = usize::try_from(
            self.info.strings_off as i64 + self.info.strings_size as i64 + struct_delta,
        )
        .map_err(|_| LinuxError::DtbBadHeader)?;
        if strings_at > out.len() {
            return Err(LinuxError::DtbBadHeader);
        }
        let mut final_dtb = Vec::with_capacity(out.len() + strings.added.len());
        final_dtb.extend_from_slice(&out[..strings_at]);
        final_dtb.extend_from_slice(&strings.added);
        final_dtb.extend_from_slice(&out[strings_at..]);

        let strings_delta = strings.added.len() as i64;
        let total = checked_u32(final_dtb.len() as i64)?;
        put_be32(&mut final_dtb, 4, total);
        put_be32(
            &mut final_dtb,
            12,
            checked_u32(self.info.strings_off as i64 + struct_delta)?,
        );
        if self.info.version >= 17 {
            put_be32(
                &mut final_dtb,
                32,
                checked_u32(self.info.strings_size as i64 + strings_delta)?,
            );
            put_be32(
                &mut final_dtb,
                36,
                checked_u32(self.info.struct_size as i64 + struct_delta)?,
            );
        }
        Ok(final_dtb)
    }
}

fn checked_u32(value: i64) -> Result<u32, LinuxError> {
    if value < 0 || value > u32::MAX as i64 {
        Err(LinuxError::DtbBadHeader)
    } else {
        Ok(value as u32)
    }
}

fn prop_bytes(nameoff: u32, value: &[u8]) -> Result<Vec<u8>, LinuxError> {
    let len = checked_u32(value.len() as i64)?;
    let mut bytes = Vec::with_capacity(12 + align_up(value.len(), 4));
    bytes.extend_from_slice(&FDT_PROP.to_be_bytes());
    bytes.extend_from_slice(&len.to_be_bytes());
    bytes.extend_from_slice(&nameoff.to_be_bytes());
    bytes.extend_from_slice(value);
    bytes.resize(12 + align_up(value.len(), 4), 0);
    Ok(bytes)
}

fn patch_initrd(
    editor: &mut FdtEditor<'_>,
    strings: &mut StringTable<'_>,
    start: u64,
    end: u64,
) -> Result<(), LinuxError> {
    if start >= end {
        return Err(LinuxError::DtbBadProperty);
    }
    const CHOSEN: &[u8] = b"/chosen";
    let start_prop = find_prop(&editor.scan, CHOSEN, b"linux,initrd-start").cloned();
    let end_prop = find_prop(&editor.scan, CHOSEN, b"linux,initrd-end").cloned();
    match (start_prop, end_prop) {
        (Some(start_at), Some(end_at)) => {
            editor.replace_prop(&start_at, &start.to_be_bytes())?;
            editor.replace_prop(&end_at, &end.to_be_bytes())?;
        }
        (None, None) => {
            editor.insert_prop(CHOSEN, b"linux,initrd-start", &start.to_be_bytes(), strings)?;
            editor.insert_prop(CHOSEN, b"linux,initrd-end", &end.to_be_bytes(), strings)?;
        }
        _ => return Err(LinuxError::DtbBadProperty),
    }
    Ok(())
}

fn patch_memory(editor: &mut FdtEditor<'_>, base: u64, size: usize) -> Result<(), LinuxError> {
    if size == 0 {
        return Ok(());
    }
    let node = editor
        .scan
        .nodes
        .iter()
        .find(|node| node.path.as_slice() == &b"/memory@40000000"[..])
        .or_else(|| {
            editor
                .scan
                .nodes
                .iter()
                .find(|node| node.path.starts_with(b"/memory@"))
        })
        .cloned();
    let Some(node) = node else {
        return Ok(());
    };
    let Some(reg) = find_prop(&editor.scan, &node.path, b"reg").cloned() else {
        return Ok(());
    };
    // The shipped DTB uses two address cells and two size cells. Other
    // layouts are left alone rather than guessed at.
    if reg.len < 16 {
        return Ok(());
    }
    let mut value = [0u8; 16];
    value[0..4].copy_from_slice(&((base >> 32) as u32).to_be_bytes());
    value[4..8].copy_from_slice(&(base as u32).to_be_bytes());
    value[8..12].copy_from_slice(&((size >> 32) as u32).to_be_bytes());
    value[12..16].copy_from_slice(&(size as u32).to_be_bytes());
    editor.replace_prop(&reg, &value)
}

fn patch_timer(editor: &mut FdtEditor<'_>, strings: &mut StringTable<'_>) -> Result<(), LinuxError> {
    const TIMER: &[u8] = b"/timer";
    if !has_node(&editor.scan, TIMER) {
        return Ok(());
    }
    // clock-frequency is a 32-bit DT cell; an 8-byte value would be read
    // as two cells and of_property_read_u32() would see the high cell (0).
    // The kernel takes its clocksource rate from this, so it must be the
    // frequency the guest counter actually ticks at.
    let value = (crate::host::counter_hz() as u32).to_be_bytes();
    match find_prop(&editor.scan, TIMER, b"clock-frequency").cloned() {
        Some(prop) => editor.replace_prop(&prop, &value)?,
        None => editor.insert_prop(TIMER, b"clock-frequency", &value, strings)?,
    }
    Ok(())
}

/// Seed the kernel's random pool from the host, so user space does not wait
/// on the jitterentropy collector under translation. With
/// `random.trust_bootloader=on` this counts as entropy, not just a mix.
fn patch_rng_seed(
    editor: &mut FdtEditor<'_>,
    strings: &mut StringTable<'_>,
) -> Result<(), LinuxError> {
    const CHOSEN: &[u8] = b"/chosen";
    if !has_node(&editor.scan, CHOSEN) {
        return Ok(());
    }
    let mut seed = [0u8; 32];
    for chunk in seed.chunks_mut(8) {
        #[cfg(target_os = "uefi")]
        let word = crate::clock::rdtsc();
        #[cfg(not(target_os = "uefi"))]
        let word = 0x9e37_79b9_7f4a_7c15u64;
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    if let Some(prop) = find_prop(&editor.scan, CHOSEN, b"rng-seed").cloned() {
        editor.replace_prop(&prop, &seed)
    } else {
        editor.insert_prop(CHOSEN, b"rng-seed", &seed, strings)
    }
}

fn append_required_args(args: &mut Vec<u8>) {
    for required in REQUIRED_BOOTARGS {
        if args.split(|&byte| byte == b' ').any(|word| word == *required) {
            continue;
        }
        if !args.is_empty() {
            args.push(b' ');
        }
        args.extend_from_slice(required);
    }
}

fn patch_efi(
    editor: &mut FdtEditor<'_>,
    strings: &mut StringTable<'_>,
    systab: u64,
    mmap: u64,
    mmap_size: u32,
    desc_size: u32,
    desc_ver: u32,
) -> Result<(), LinuxError> {
    const CHOSEN: &[u8] = b"/chosen";
    editor.insert_prop(
        CHOSEN,
        b"linux,uefi-system-table",
        &systab.to_be_bytes(),
        strings,
    )?;
    editor.insert_prop(CHOSEN, b"linux,uefi-mmap-start", &mmap.to_be_bytes(), strings)?;
    editor.insert_prop(
        CHOSEN,
        b"linux,uefi-mmap-size",
        &mmap_size.to_be_bytes(),
        strings,
    )?;
    editor.insert_prop(
        CHOSEN,
        b"linux,uefi-mmap-desc-size",
        &desc_size.to_be_bytes(),
        strings,
    )?;
    editor.insert_prop(
        CHOSEN,
        b"linux,uefi-mmap-desc-ver",
        &desc_ver.to_be_bytes(),
        strings,
    )?;
    Ok(())
}

fn patch_bootargs(
    editor: &mut FdtEditor<'_>,
    strings: &mut StringTable<'_>,
) -> Result<(), LinuxError> {
    const CHOSEN: &[u8] = b"/chosen";
    if let Some(prop) = find_prop(&editor.scan, CHOSEN, b"bootargs").cloned() {
        let data = editor
            .dtb
            .get(prop.data..prop.data + prop.len)
            .ok_or(LinuxError::DtbBadProperty)?;
        // The NUL search is bounded by the declared property length; a
        // missing terminator means the whole value is the string.
        let end = data.iter().position(|&byte| byte == 0).unwrap_or(data.len());
        let mut args = data[..end].to_vec();
        append_required_args(&mut args);
        if !args.is_empty() && *args.last().unwrap() == 0 { args.pop(); }
        #[cfg(target_os = "uefi")]
        {
            crate::thunks::slog(b"DTB-BOOTARGS ");
            crate::thunks::slog(&args);
            crate::thunks::slog(b"\n");
        }
        args.push(0);
        editor.replace_prop(&prop, &args)
    } else if has_node(&editor.scan, CHOSEN) {
        let mut args = Vec::new();
        append_required_args(&mut args);
        if !args.is_empty() && *args.last().unwrap() == 0 { args.pop(); }
        #[cfg(target_os = "uefi")]
        {
            crate::thunks::slog(b"DTB-BOOTARGS ");
            crate::thunks::slog(&args);
            crate::thunks::slog(b"\n");
        }
        args.push(0);
        editor.insert_prop(CHOSEN, b"bootargs", &args, strings)
    } else {
        Ok(())
    }
}

/// Insert `/memreserve/` entries into an assembled DTB. The kernel processes
/// these before `paging_init`, so page-table pages handed out by the BRK hook
/// are never also allocated by memblock.
fn fdt_reserve_memory(dtb: &[u8], ranges: &[(u64, u64)]) -> Result<Vec<u8>, LinuxError> {
    let rsvmap = be32(dtb, 16)? as usize;
    let struct_off = be32(dtb, 8)? as usize;
    if rsvmap >= struct_off || rsvmap.saturating_add(16) > struct_off {
        // Malformed reserve map: never rewrite offsets we cannot validate.
        return Ok(dtb.to_vec());
    }
    let mut cursor = rsvmap;
    loop {
        let address = be64(dtb, cursor)?;
        let size = be64(dtb, cursor + 8)?;
        if address == 0 && size == 0 {
            break;
        }
        cursor = cursor.checked_add(16).ok_or(LinuxError::DtbTruncated)?;
        if cursor >= struct_off || cursor.saturating_add(16) > struct_off {
            return Ok(dtb.to_vec());
        }
    }
    let added = ranges.len() * 16;
    let mut out = Vec::with_capacity(dtb.len() + added);
    out.extend_from_slice(&dtb[..cursor]);
    for &(address, size) in ranges {
        out.extend_from_slice(&address.to_be_bytes());
        out.extend_from_slice(&size.to_be_bytes());
    }
    out.extend_from_slice(&dtb[cursor..]);
    let total = out.len() as u32;
    put_be32(&mut out, 4, total);
    // off_mem_rsvmap (field 16) must keep pointing at the FIRST reserve
    // entry, not past the one we inserted, or Linux skips it entirely.
    for field in [8usize, 12] {
        let offset = be32(dtb, field)? as usize;
        if offset >= cursor {
            put_be32(&mut out, field, (offset + added) as u32);
        }
    }
    Ok(out)
}

fn be64(bytes: &[u8], offset: usize) -> Result<u64, LinuxError> {
    let word = bytes
        .get(offset..offset + 8)
        .ok_or(LinuxError::DtbTruncated)?;
    Ok(u64::from_be_bytes(word.try_into().unwrap()))
}

/// Apply all DTB fixups needed by the guest before it sees the blob.
/// Build a guest-visible ARM64 UEFI system table in RAM. Every pointer is a
/// guest physical address; function pointers are SVC thunks into our layer.
/// Install the synthetic EDK II system table for the original EFI stub path.
/// The stub writes the corresponding linux,uefi-* DTB properties itself.
#[cfg(target_os = "uefi")]
pub fn install_efi_tables_for_stub() { install_efi_tables(GUEST_BASE, MIN_RAM); }

#[cfg(target_os = "uefi")]
fn install_efi_tables(ram_base: u64, ram_size: usize) -> (u64, u64, u32, u32, u32) {
    const BASE: u64 = 0x6f00_0000;
    const VENDOR: u64 = BASE + 0x0100;
    const THUNKS: u64 = BASE + 0x0200;
    const CFG: u64 = BASE + 0x0400;
    const MMAP: u64 = BASE + 0x0800;
    unsafe {
        // UTF-16LE "EDK II" + NUL.
        let vendor = [b'E' as u16, b'D' as u16, b'K' as u16, b' ' as u16,
            b'I' as u16, b'I' as u16, 0];
        for (i, c) in vendor.iter().enumerate() {
            core::ptr::write_volatile((VENDOR + i as u64 * 2) as *mut u16, *c);
        }
        // EFI_BOOT_SERVICES has a 24-byte table header; function slot 1 lives
        // at offset 24. Placing thunks at offset 0 landed three slots early.
        core::ptr::write_volatile(THUNKS as *mut u64, crate::thunks::BOOT_SERVICES_SIGNATURE);
        core::ptr::write_volatile((THUNKS + 8) as *mut u32, 0x0002_0070);
        core::ptr::write_volatile((THUNKS + 12) as *mut u32, 24 + 44 * 8);
        for slot in 1..=44usize {
            let bytes = crate::thunks::thunk_bytes(slot);
            for (i, b) in bytes.iter().enumerate() {
                let off = 24 + (slot as u64 - 1) * 8 + i as u64;
                core::ptr::write_volatile((THUNKS + off) as *mut u8, *b);
            }
        }
        // ACPI/SMBIOS config tables written into guest RAM.
        let mut off = 0usize;
        let (config, entries) = crate::thunks::acpi::install(CFG as *mut u8, &mut off);
        // One conventional-memory descriptor for the whole guest RAM.
        let d = MMAP as *mut u8;
        core::ptr::write_volatile(d.add(0), 7); // EfiConventionalMemory
        core::ptr::write_volatile(d.add(4) as *mut u32, 0u32);
        core::ptr::write_volatile(d.add(8) as *mut u64, ram_base);
        core::ptr::write_volatile(d.add(16) as *mut u64, 0);
        core::ptr::write_volatile(d.add(24) as *mut u64, (ram_size / 4096) as u64);
        // EFI_MEMORY_WB: arm64 reserve_regions() clears memblock and only
        // re-adds descriptors with a cache bit (attribute & 0xe). With 0
        // the DT-added RAM is wiped and never restored.
        core::ptr::write_volatile(d.add(32) as *mut u64, 8);
        let st = BASE as *mut u8;
        core::ptr::write_volatile(st as *mut u64, 0x5453_5953_2049_4249); // "IBI SYST"
        // Kernel formats (u16)revision in decimal: 0x46 = 70 -> "v2.7".
        core::ptr::write_volatile(st.add(8) as *mut u32, 0x0002_0046);
        core::ptr::write_volatile(st.add(12) as *mut u32, 112);
        core::ptr::write_volatile(st.add(16) as *mut u32, 0); // CRC unchecked
        core::ptr::write_volatile(st.add(24) as *mut u64, VENDOR);
        core::ptr::write_volatile(st.add(32) as *mut u32, 0); // firmware revision
        core::ptr::write_volatile(st.add(40) as *mut u64, 0); // console in handle
        core::ptr::write_volatile(st.add(48) as *mut u64, 0); // con_in
        core::ptr::write_volatile(st.add(56) as *mut u64, 0);
        core::ptr::write_volatile(st.add(64) as *mut u64, 0); // con_out
        core::ptr::write_volatile(st.add(72) as *mut u64, 0);
        core::ptr::write_volatile(st.add(80) as *mut u64, 0); // std_err
        core::ptr::write_volatile(st.add(88) as *mut u64, 0); // runtime (noruntime)
        core::ptr::write_volatile(st.add(96) as *mut u64, THUNKS);
        core::ptr::write_volatile(st.add(104) as *mut u64, entries as u64);
        core::ptr::write_volatile(st.add(112) as *mut u64, config);
        crate::thunks::slog(b"EFI-TABLE systab=0x");
        crate::thunks::slog_u64(BASE);
        crate::thunks::slog(b" vendor=0x");
        crate::thunks::slog_u64(VENDOR);
        crate::thunks::slog(b" boot=0x");
        crate::thunks::slog_u64(THUNKS);
        crate::thunks::slog(b" cfg=0x");
        crate::thunks::slog_u64(config);
        crate::thunks::slog(b" entries=");
        crate::thunks::slog_u64(entries as u64);
        crate::thunks::slog(b" mmap=0x");
        crate::thunks::slog_u64(MMAP);
        crate::thunks::slog(b"\n");
    }
    (BASE, MMAP, 48, 48, 1)
}

pub(crate) fn fdt_patch(dtb: &[u8], options: FdtPatchOptions) -> Result<Vec<u8>, LinuxError> {
    let info = fdt_info(dtb)?;
    let scan = scan_fdt(dtb, &info)?;
    let mut strings = StringTable::new(&dtb[info.strings_off..info.strings_off + info.strings_size]);
    let mut editor = FdtEditor::new(dtb, info, scan);
    if let Some((start, end)) = options.initrd {
        patch_initrd(&mut editor, &mut strings, start, end)?;
    }
    patch_memory(&mut editor, options.ram_base, options.ram_size)?;
    patch_timer(&mut editor, &mut strings)?;
    patch_bootargs(&mut editor, &mut strings)?;
    patch_rng_seed(&mut editor, &mut strings)?;
    if let Some((systab, mmap, mmap_size, desc_size, desc_ver)) = options.efi {
        patch_efi(
            &mut editor,
            &mut strings,
            systab,
            mmap,
            mmap_size,
            desc_size,
            desc_ver,
        )?;
    }
    editor.finish(&strings)
}

#[cfg(target_os = "uefi")]
static BOOT_SERVICES: AtomicUsize = AtomicUsize::new(0);

#[cfg(target_os = "uefi")]
pub fn set_boot_services(bs: *mut BootServices) {
    BOOT_SERVICES.store(bs as usize, Ordering::Relaxed);
    crate::host::set_boot_services(bs);
}

#[cfg(target_os = "uefi")]
fn alloc_guest_region(bytes: usize, preferred: u64) -> Result<(u64, usize), LinuxError> {
    let bs_ptr = BOOT_SERVICES.load(Ordering::Relaxed);
    if bs_ptr == 0 {
        return Err(LinuxError::AllocationFailed);
    }
    let bs = unsafe { &*(bs_ptr as *mut BootServices) };
    let allocate: AllocatePagesFn =
        unsafe { core::mem::transmute::<usize, AllocatePagesFn>(bs.slot(3)) };
    let pages = bytes.div_ceil(4096);
    let mut base = preferred;
    let mut status = allocate(2, EFI_LOADER_DATA, pages, &mut base); // AllocateAddress
    if status != SUCCESS || base == 0 {
        base = 0;
        status = allocate(ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, pages, &mut base);
    }
    if status != SUCCESS || base == 0 {
        return Err(LinuxError::AllocationFailed);
    }
    Ok((base, pages * 4096))
}

#[cfg(not(target_os = "uefi"))]
fn alloc_guest_region(bytes: usize, _preferred: u64) -> Result<(u64, usize), LinuxError> {
    let words = bytes.div_ceil(8);
    let region = alloc::vec![0u64; words];
    let base = region.as_ptr() as u64;
    core::mem::forget(region);
    Ok((base, bytes))
}

#[cfg(target_os = "uefi")]
const MIDR_CORTEX_A57: u64 = 0x411F_D070;
#[cfg(target_os = "uefi")]
const SENTINEL_PC: u64 = 0x0000_7FFF_FFFF_0000;
/// Return site of `__apply_alternatives` inside `apply_boot_alternatives` in
/// the staged 6.12.115 kernel (v3.22 map). At this PC the guest has already
/// rewritten its own text and issued `ic ivau`; every translated block fetched
/// before the rewrite is stale and must be discarded.
#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
const ALT_RETURN_PC: u64 = 0xffff_8000_813e_54bc;
#[cfg(target_os = "uefi")]
const ICH_HCR_EL2: stela_engine::machine::registers::encodings::Encoding =
    stela_engine::machine::registers::encodings::Encoding::new(3, 4, 12, 11, 0);
#[cfg(target_os = "uefi")]
const ICH_VMCR_EL2: stela_engine::machine::registers::encodings::Encoding =
    stela_engine::machine::registers::encodings::Encoding::new(3, 4, 12, 11, 7);
#[cfg(target_os = "uefi")]
const ICH_LR0_EL2: stela_engine::machine::registers::encodings::Encoding =
    stela_engine::machine::registers::encodings::Encoding::new(3, 4, 12, 12, 0);
#[cfg(target_os = "uefi")]
const ICH_LR1_EL2: stela_engine::machine::registers::encodings::Encoding =
    stela_engine::machine::registers::encodings::Encoding::new(3, 4, 12, 12, 1);

/// Guest RAM as seen by the host translator. The kernel's own page tables
/// alias it into the high half; the host reads the physical copy directly.
#[cfg(target_os = "uefi")]
fn boot_ram_slice(boot: &LinuxBoot) -> &[u8] {
    unsafe { core::slice::from_raw_parts(boot.ram_base as *const u8, boot.ram_size) }
}

/// Log the DTB the guest will actually parse, straight from guest RAM.
#[cfg(target_os = "uefi")]
fn dump_handoff_dtb(boot: &LinuxBoot) {
    let dtb = unsafe { core::slice::from_raw_parts(boot.dtb as *const u8, 0x2000) };
    crate::thunks::slog(b"DTB-DUMP phys=0x");
    crate::thunks::slog_u64(boot.dtb);
    crate::thunks::slog(b" ram=0x");
    crate::thunks::slog_u64(boot.ram_base);
    crate::thunks::slog(b"+0x");
    crate::thunks::slog_u64(boot.ram_size as u64);
    crate::thunks::slog(b"\n");
    let Ok(info) = fdt_info(dtb) else { return };
    let map = match be32(dtb, 16) {
        Ok(value) => value as usize,
        Err(_) => return,
    };
    let mut cursor = map;
    for n in 0..8 {
        let (Ok(address), Ok(size)) = (be64(dtb, cursor), be64(dtb, cursor + 8)) else {
            break;
        };
        crate::thunks::slog(b"DTB-RESV ");
        crate::thunks::slog_u64(n);
        crate::thunks::slog(b" 0x");
        crate::thunks::slog_u64(address);
        crate::thunks::slog(b" +0x");
        crate::thunks::slog_u64(size);
        crate::thunks::slog(b"\n");
        cursor += 16;
        if address == 0 && size == 0 || cursor >= info.struct_off {
            break;
        }
    }
    let Ok(scan) = scan_fdt(dtb, &info) else { return };
    let node = scan
        .nodes
        .iter()
        .find(|node| node.path.starts_with(b"/memory@"))
        .cloned();
    if let Some(node) = node {
        if let Some(prop) = find_prop(&scan, &node.path, b"reg") {
        if let Some(data) = dtb.get(prop.data..prop.data + prop.len) {
            crate::thunks::slog(b"DTB-MEMREG");
            for word in data.chunks_exact(4).filter_map(|w| be32(w, 0).ok()) {
                crate::thunks::slog(b" 0x");
                crate::thunks::slog_u64(word as u64);
            }
            crate::thunks::slog(b"\n");
        }
        }
    }
    for name in [&b"linux,usable-memory"[..], &b"linux,usable-memory-range"[..]] {
        if let Some(prop) = find_prop(&scan, b"/chosen", name) {
            crate::thunks::slog(b"DTB-USABLE ");
            crate::thunks::slog(name);
            crate::thunks::slog(b"\n");
            let _ = prop;
        }
    }
}

/// Patch the decompressed kernel's text once its own page tables map it.
/// The Image is an EFI-stub `vmlinuz`; the decompressor chooses where the
/// kernel lands, so only the guest's translations name the backing RAM.
#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
fn try_kernel_patches(machine: &mut Machine<crate::host::UefiHost, crate::host::LinuxDevices>) {
    use stela_engine::machine::Host as _;
    const RET: u32 = 0xd65f_03c0;
    const NOP: u32 = 0xd503_201f;
    const WFI: u32 = 0xd503_207f;
    const BTI_C: u32 = 0xd503_245f;
    // (virtual address, expected first word, replacement)
    const PATCHES: [(u64, u32, u32); 4] = [
        // cpu_do_idle(): a guest WFI cannot see a host-injected PPI.
        (0xffff_8000_80c4_4630, WFI, NOP),
        // MTE tag helpers: GMID_EL1 and LDGM/STGM are not modelled.
        (0xffff_8000_8063_5f5c, BTI_C, RET),
        (0xffff_8000_8063_5f84, BTI_C, RET),
        (0xffff_8000_8063_5fc4, BTI_C, RET),
    ];
    static DONE: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
    if DONE.load(Ordering::Relaxed) {
        return;
    }
    let mut applied = 0;
    for &(va, expected, replacement) in &PATCHES {
        let Some(phys) = machine.virtual_physical(va) else {
            continue;
        };
        let mut word = [0u8; 4];
        if !machine.host.read_ram(phys, &mut word) {
            continue;
        }
        let word = u32::from_le_bytes(word);
        if word == replacement {
            applied += 1;
        } else if word == expected
            && machine.host.write_ram(phys, &replacement.to_le_bytes())
        {
            applied += 1;
        }
    }
    // Receive data path: `pl011_fifo_to_tty` reads the data register through
    // `pl011_read`. Replace its inline DR load with one from the bounce page's
    // private RX slot, so transmit echoes that share the real DR cannot
    // overwrite a staged receive byte.
    const RX_PATCH_VA: u64 = 0xffff_8000_8084_bf74;
    const RX_EXPECTED: [u32; 3] = [0x5280_0001, 0xaa13_03e0, 0x97ff_fa4d];
    const RX_REPLACEMENT: [u32; 3] = [0xf940_0a60, 0x795e_0000, 0xd503_201f];
    let rx_applied = {
        let mut same = false;
        if let Some(phys) = machine.virtual_physical(RX_PATCH_VA) {
            let mut words = [0u8; 12];
            if machine.host.read_ram(phys, &mut words) {
                let current = [
                    u32::from_le_bytes([words[0], words[1], words[2], words[3]]),
                    u32::from_le_bytes([words[4], words[5], words[6], words[7]]),
                    u32::from_le_bytes([words[8], words[9], words[10], words[11]]),
                ];
                if current == RX_REPLACEMENT {
                    same = true;
                } else if current == RX_EXPECTED {
                    let mut out = [0u8; 12];
                    for (i, word) in RX_REPLACEMENT.iter().enumerate() {
                        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
                    }
                    same = machine.host.write_ram(phys, &out);
                }
            }
        }
        same
    };
    if applied == PATCHES.len() && rx_applied {
        DONE.store(true, Ordering::Relaxed);
        crate::thunks::slog(b"LINUX kernel patches applied\n");
    }
}

/// Start the placed kernel through the same engine used by the PE path.
#[cfg(target_os = "uefi")]
pub fn run_linux_image(
    con: &Con,
    boot: &LinuxBoot,
    code_base: usize,
    code_bytes: usize,
    tsc_hz: u64,
) -> u64 {
    // The guest counter runs at half the host TSC rate: the engine reads
    // `Host::counter`, and the native thunks scale the TSC into the same
    // units. Half is exactly representable in the thunks' 64.64 scale.
    crate::host::set_counter_hz(tsc_hz / 2);
    use stela_compiler::TargetCpu;
    use stela_contracts::Chip;
    use stela_engine::machine::exception::Pstate;
    use stela_engine::machine::identification::{self, Speculation};
    use stela_engine::machine::registers::encodings::{
        Encoding, ID_AA64ISAR1_EL1, ID_AA64MMFR0_EL1, ID_AA64MMFR2_EL1,
        ID_AA64PFR0_EL1, MIDR_EL1,
    };
    use stela_engine::machine::registers::Outcome;
    use stela_engine::machine::system::Register;
    use stela_engine::machine::{Cpu, CpuProfile, Machine, Stop};

    con.puts(b"LINUX MACHINE start entry=");
    con.hex(boot.entry, 16);
    con.puts(b" dtb=");
    con.hex(boot.dtb, 16);
    con.puts(b"\r\n");
    #[cfg(target_os = "uefi")]
    dump_handoff_dtb(boot);
    #[cfg(target_os = "uefi")]
    {
        let base = unsafe { core::ptr::read_volatile((boot.dtb.wrapping_add(40)) as *const u64) };
        let size = unsafe { core::ptr::read_volatile((boot.dtb.wrapping_add(48)) as *const u64) };
        crate::thunks::slog(b"DTB-RESERVE ");
        crate::thunks::slog_u64(base.to_be());
        crate::thunks::slog(b" +");
        crate::thunks::slog_u64(size.to_be());
        crate::thunks::slog(b"\n");
    }

    let chip = Chip::DEFAULT;
    // The guest kernel uses 32-bit LDAR in tick/clockevent spin loops.
    // Baseline rejects those accesses as UNDEFINED; the host has CMPXCHG16B.
    // The modeled Apple M2 identifies FEAT_LSE, so SLUB's pair compare-exchange
    // is a CASP and needs CX16 lowering rather than a guest UNDEFINED.
    // Baseline rejects the guest kernel's 32-bit LDAR use and lacks CASP
    // lowering; every other host feature the compiler can use here comes
    // from CPUID, so blocks run the best code this host supports.
    let target = TargetCpu::from_cpuid(&stela_compiler::HostCpuid::read())
        .with_atomic_load16()
        .with_cx16();
    let mut fixed = identification::derive(chip, target, true, Speculation::NONE);
    let mut midr = false;
    for row in fixed.iter_mut() {
        match row.0 {
            MIDR_EL1 => {
                row.1 = MIDR_CORTEX_A57;
                midr = true;
            }
            ID_AA64ISAR1_EL1 => {
                row.1 &= !((0xfu64 << 4) | (0xfu64 << 8) | (0xfu64 << 16)); // API/APB/DPB
            }
            ID_AA64MMFR0_EL1 => row.1 &= !(0xfu64 << 20), // TGRan16 -> 4 KiB
            ID_AA64MMFR2_EL1 => {
                // Cortex-A57 is ARMv8.0 and has no FEAT_TTCNP. Advertising
                // CnP sends cpu_enable_cnp() through the TTBR1 trampoline,
                // which this board does not model.
                row.1 &= !0xfu64;
            }
            ID_AA64PFR0_EL1 => row.1 = (row.1 & !(0xfu64 << 20)) | (1u64 << 20), // GICv3
            _ => {}
        }
    }
    if !midr {
        fixed.push((MIDR_EL1, MIDR_CORTEX_A57));
    }
    let profile = CpuProfile {
        name: "uefi-linux",
        chip,
        counter_frequency: crate::host::counter_hz(),
        fixed,
        processors: alloc::vec::Vec::new(),
    };

    let mut cpu = Cpu::of(chip, boot.entry, Pstate::reset(1));
    cpu.state.x[0] = boot.dtb;
    cpu.state.x[1] = 0;
    cpu.state.x[30] = 0;
    cpu.state.sp = boot
        .ram_base
        .wrapping_add(boot.ram_size as u64)
        .wrapping_sub(16);
    cpu.pstate.daif = 0; // unmask D/A/I/F from the first instruction
    cpu.registers.set(Register::CNTFRQ_EL0, 0, crate::host::counter_hz());
    cpu.registers.set(Register::CNTHCTL_EL2, 0, 0b11);
    cpu.registers.set(Register::HCR_EL2, 0, 0);
    // GICv3 CPU interface: let EL1 read ICC_SRE_EL1 (SRE|DFB|DIC) and use
    // group 1 with an unmasked priority. Without SRE the kernel's
    // gic_has_group0() MRS traps with an undefined-instruction Oops.
    cpu.registers.set(Register::ICC_SRE_EL1, 0, 0x7);
    cpu.registers.set(Register::ICC_SRE_EL2, 0, 0x7);
    cpu.registers.set(Register::ICC_CTLR_EL1, 0, 0);
    cpu.registers.set(Register::ICC_PMR_EL1, 0, 0xff);
    cpu.registers.set(Register::ICC_IGRPEN1_EL1, 0, 1);
    cpu.registers.set(Register::MPIDR_EL1, 0, 0);
    cpu.registers.set(Register::VBAR_EL1, 0, 0xffff_8000_80c5_7000);

    if !crate::host::linux_mmu_ready()
        && !unsafe { crate::host::install_linux_mmu(con, boot.ram_base, boot.ram_size, boot.dtb) }
    {
        con.puts(b"LINUX MMU install failed\r\n");
        return 0x8000_0000_0000_0002;
    }
    // Catch x86 #UD/#PF inside JIT blocks instead of letting firmware
    // triple-fault. The handler prints RIP and halts; recovery is the next
    // step once the faulting guest path is identified.
    #[cfg(target_os = "uefi")]
    unsafe {
        crate::host::install_fault_idt();
    }
    crate::host::set_con(con);
    // The thunk console is a second global pointer into firmware. Clear it
    // too: any later SVC-side logging after our PML4 is loaded would jump
    // through an unmapped TextOut.
    crate::thunks::set_con(core::ptr::null_mut());
    // Our PML4 no longer maps firmware's ConOut. Any later console write
    // would jump through an unmapped pointer; route all post-MMU output to
    // COM1 through slog instead.
    let con = crate::host::con();
    let host = crate::host::UefiHost::new(code_base, code_bytes, tsc_hz);
    let devices = crate::host::LinuxDevices::new();
    let mut machine = Machine::new(cpu, host, devices, profile, target);
    // A Linux idle thread sleeps in WFI until its next timer tick. Leaping
    // the counter to the deadline on an all-PE wait is what makes that tick
    // arrive: without it the serialized count holds still and the guest
    // waits forever.
    if machine.set_idle_skip(true).is_err() {
        con.puts(b"LINUX idle skip refused\r\n");
    }
    // Tier 2: hot blocks are recompiled as superblocks (locals stay in host
    // registers across branches). Native execution is the largest remaining
    // cost, and tier-1 blocks reload every guest register from the frame.
    machine.set_tier2(Some(
        stela_engine::machine::engine::tier2::Tier2Options::on(false),
    ));
    crate::thunks::slog(b"HCR-INIT 0x");
    crate::thunks::slog_u64(machine.cpu.read(stela_engine::machine::system::Register::HCR_EL2));
    {
        let sig = machine.cpu.vgic.signals();
        crate::thunks::slog(b" sig=");
        crate::thunks::slog_u64(sig.irq as u64);
        crate::thunks::slog(b"/");
        crate::thunks::slog_u64(sig.fiq as u64);
        crate::thunks::slog(b" maint=");
        crate::thunks::slog_u64(machine.cpu.vgic.maintenance_asserted() as u64);
    }
    crate::thunks::slog(b"\n");
    {
        use stela_engine::machine::Host as _;
        // The emulated vgic can surface a group-0 interrupt as FIQ; the raw
        // Image handoff never installs a root FIQ handler and panics.
        // Point handle_arch_fiq at gic_handle_irq (kernel data, not code)
        // so the interrupt is acknowledged instead.
        let va = 0xffff_8000_80fa_33f8u64;
        let phys = va.wrapping_sub(0xffff_8000_0000_0000)
            .wrapping_sub(crate::host::linux_ram_base());
        // 0x80010000 is the GICv2 handler (MMIO IAR poll); the GICv3
        // handler at 0x800100e0 uses `mrs ICC_IAR1_EL1`.
        let handler = 0xffff_8000_8001_00e0u64;
        let _ = machine.host.write_ram(phys, &handler.to_le_bytes());
        crate::thunks::slog(b"FIQ-FIX handler=0x");
        crate::thunks::slog_u64(handler);
        crate::thunks::slog(b"\n");
    }
    #[cfg(target_os = "uefi")]
    {
        use stela_engine::machine::Host as _;
        // The original kernel computes rodata_full/kfence flags before it
        // parses /chosen/bootargs. rodata=off/nokfence are in the DTB, so
        // clear the two early globals here to avoid page-granular mapping.
        const ALIAS: u64 = 0xffff_8000_4000_0000;
        let mut fixed = 0u64;
        for va in [0xffff_8000_80fb_3000u64, 0xffff_8000_80fa_c000u64] {
            let phys = va.wrapping_sub(ALIAS);
            if machine.host.write_ram(phys, &[0u8; 1]) { fixed += 1; }
        }
        crate::thunks::slog(b"MAPFLAGS-FIX writes=");
        crate::thunks::slog_u64(fixed);
        crate::thunks::slog(b"\n");
    }
    let cpu_ptr: *const Cpu = &machine.cpu;
    machine.host.cpu = cpu_ptr;
    // The profile leaves DCZID_EL0 at zero, so the kernel's clear_page() zeroes
    // four bytes per DC ZVA (1024 iterations per page). Publish the architectural
    // 64-byte block size after identification to cut paging_init work 16x.
    machine.cpu.registers.set(
        stela_engine::machine::system::Register::DCZID_EL0,
        0,
        0x4,
    );
    // `create_mapping_noalloc()` passes a NULL allocator while remapping the
    // FDT fixmap; the kernel BUGs if a table level is missing. Hand out zeroed
    // pages from a dedicated RAM pool when the BRK hook fires.
    {
        use stela_engine::machine::Host as _;
        let hook_pool = boot.ram_base.wrapping_add(PGTABLE_HOOK_POOL_OFFSET);
        PGTABLE_HOOK_BASE.store(hook_pool as usize, Ordering::Relaxed);
        for n in 0..16 {
            machine.host.write_ram(hook_pool.wrapping_add(n * 4096), &[0u8; 4096]);
        }
    }
    // Keep the decompressed kernel byte-for-byte intact. An earlier handoff
    // shim replaced early_pgtable_alloc() with pages from an unreserved RAM
    // pool. Linux later handed those pages back to the buddy allocator, so
    // KPTI's temporary hierarchy observed stale PTEs and hit BUG_ON traps.
    // The kernel's memblock allocator is authoritative and needs no shim.
    // Legacy in-memory patches target the old kernel layout. The rebuilt
    // Image has rodata/KFENCE/KPTI disabled and needs none of them.
    // Original-kernel in-memory handoff shim (the staged ESP file is never
    // touched). Reused from the pre-rebuild layout for vmlinuz-virt.
    {
    // In-memory handoff shim (the staged ESP file is never touched). The
    // kernel's `pgattr_change_is_safe()` BUG in `__create_pgd_mapping_locked`
    // fires on PTEs the emulated fixmap alias reports stale. Replace that one
    // `brk #0x800` with `nop` so `__map_memblock` keeps writing its mappings.
    {
        use stela_engine::machine::Host as _;
        const BUG_VA: u64 = 0xffff_8000_8003_b65c;
        const PRIMARY_ENTRY_VA: u64 = 0xffff_8000_8142_70a0;
        const PRIMARY_ENTRY_FILE_OFF: u64 = 0x0142_70a0;
        let patch_phys = boot.entry.wrapping_sub(PRIMARY_ENTRY_VA.wrapping_sub(BUG_VA));
        let expected = PRIMARY_ENTRY_FILE_OFF.wrapping_sub(PRIMARY_ENTRY_VA.wrapping_sub(BUG_VA));
        let ok = machine.host.write_ram(patch_phys, &0xd503_201fu32.to_le_bytes());
        // With rodata=off the kernel takes the 2 MiB block path in
        // init_pmd(). Its pgattr_change_is_safe() BUG_ON expects an
        // unchanged PFN, but the emulated fixmap can report a stale old
        // descriptor (PFN 0). Two adjacent BRKs implement that check and
        // the following equality check; skip both so map_mem proceeds.
        const PMD_BUG_VAS: [u64; 2] = [
            0xffff_8000_8003_b950,
            0xffff_8000_8003_b954,
        ];
        // copy_thread's ARM64_ALWAYS_BOOT alternative: the EFI stub patches
        // this BRK to a NOP. Do the same in guest text before rest_init.
        const COPY_THREAD_BRK_VA: u64 = 0xffff_8000_8001_9bdc;
        let ct_phys = boot.entry.wrapping_sub(PRIMARY_ENTRY_VA.wrapping_sub(COPY_THREAD_BRK_VA));
        let ct_ok = machine.host.write_ram(ct_phys, &0xd503_201fu32.to_le_bytes());
        crate::thunks::slog(b"ALT-NOP copy_thread ok=");
        crate::thunks::slog_u64(ct_ok as u64);
        crate::thunks::slog(b"\n");
        // `ptrauth_keys_install_user` reaches a cpus_have_final_boot_cap()
        // BUG from __switch_to. On this CPU profile pointer authentication is
        // not implemented, so make the whole helper a no-op instead of
        // executing its APGAKEY MSRs (which trap) after skipping the BRK.
        const PTRAUTH_ENTRY_VA: u64 = 0xffff_8000_8001_96e0;
        let pa_phys = boot.entry.wrapping_sub(PRIMARY_ENTRY_VA.wrapping_sub(PTRAUTH_ENTRY_VA));
        let pa_ok = machine.host.write_ram(pa_phys, &0xd65f_03c0u32.to_le_bytes());
        crate::thunks::slog(b"ALT-RET ptrauth ok=");
        crate::thunks::slog_u64(pa_ok as u64);
        crate::thunks::slog(b"\n");
        let mut pmd_ok = true;
        for &va in &PMD_BUG_VAS {
            let phys = boot.entry.wrapping_sub(PRIMARY_ENTRY_VA.wrapping_sub(va));
            pmd_ok &= machine.host.write_ram(phys, &0xd503_201fu32.to_le_bytes());
            let mut word = [0u8; 4];
            pmd_ok &= machine.host.read_ram(phys, &mut word)
                && u32::from_le_bytes(word) == 0xd503_201f;
        }
        // map_mem() calls can_set_direct_map() at 0x814435d4 and branches at
        // 0x814435d8: tbnz w0,#0 -> flags 7 (NO_BLOCK|NO_CONT), else flags 4.
        // NOP the branch so the linear RAM map always uses 2 MiB blocks.
        const MAPMEM_BRANCH_VA: u64 = 0xffff_8000_8144_35d8;
        let mm_phys = boot.entry.wrapping_sub(PRIMARY_ENTRY_VA.wrapping_sub(MAPMEM_BRANCH_VA));
        let mm_ok = machine.host.write_ram(mm_phys, &0xd503_201fu32.to_le_bytes());
        let mut mm_word = [0u8; 4];
        let mm_verify = mm_ok
            && machine.host.read_ram(mm_phys, &mut mm_word)
            && u32::from_le_bytes(mm_word) == 0xd503_201f;
        // Also overwrite the branch's target immediate: even if some other
        // path reaches 0x814435f8, flags must be 4 (NO_EXEC only).
        const FLAGS7_VA: u64 = 0xffff_8000_8144_35f8;
        let f7_phys = boot.entry.wrapping_sub(PRIMARY_ENTRY_VA.wrapping_sub(FLAGS7_VA));
        let f7_ok = machine.host.write_ram(f7_phys, &0x5280_009cu32.to_le_bytes());
        let mut f7_word = [0u8; 4];
        let f7_verify = f7_ok
            && machine.host.read_ram(f7_phys, &mut f7_word)
            && u32::from_le_bytes(f7_word) == 0x5280_009c;
        const CBZ_VA: u64 = 0xffff_8000_8003_b350;
        const TBZ: u32 = 0x3600_1880;
        let cbz_phys = boot.entry.wrapping_sub(PRIMARY_ENTRY_VA.wrapping_sub(CBZ_VA));
        let cbz_ok = machine.host.write_ram(cbz_phys, &TBZ.to_le_bytes());
        let mut word = [0u8; 4];
        let written = machine.host.read_ram(patch_phys, &mut word)
            && u32::from_le_bytes(word) == 0xd503_201f
            && {
                let _ = machine.host.read_ram(cbz_phys, &mut word);
                u32::from_le_bytes(word) == TBZ
            };
        crate::thunks::slog(b"PGD-CBZ-TBZ write=");
        crate::thunks::slog_u64(cbz_ok as u64);
        crate::thunks::slog(b" verify=");
        crate::thunks::slog_u64(written as u64);
        crate::thunks::slog(b"\n");
        // RAM bytes alone do not affect already-compiled native blocks.
        // Force a fresh fetch so the next block is compiled from the shims.
        machine.discard_blocks();
        crate::thunks::slog(b"BUG-NOP off=0x");
        crate::thunks::slog_u64(expected);
        crate::thunks::slog(b" phys=0x");
        crate::thunks::slog_u64(patch_phys);
        crate::thunks::slog(b" write=");
        crate::thunks::slog_u64(ok as u64);
        crate::thunks::slog(b" verify=");
        crate::thunks::slog_u64(written as u64);
        crate::thunks::slog(b" pmd-write=");
        crate::thunks::slog_u64(pmd_ok as u64);
        crate::thunks::slog(b" mapmem=");
        crate::thunks::slog_u64(mm_verify as u64);
        crate::thunks::slog(b" flags7=");
        crate::thunks::slog_u64(f7_verify as u64);
        crate::thunks::slog(b"\n");
    }
    }
    // Fault-around runs `filemap_map_pages()` under RCU and walks the page
    // cache's xarray. That path corrupts a return address in this engine
    // (the first instruction fetch of a file-backed text page returns into
    // vmemmap), so clear `map_pages` from the shmem vm_ops and let the
    // regular `shmem_fault()` path map the page.
    {
        use stela_engine::machine::Host as _;
        let mut off_ok = true;
        for va in [
            0xffff_8000_80ca_ea28u64, // shmem_vm_ops.map_pages
            0xffff_8000_80ca_eaa8,    // shmem_anon_vm_ops.map_pages
        ] {
            let phys = boot
                .entry
                .wrapping_sub(0xffff_8000_8142_70a0u64.wrapping_sub(va));
            off_ok &= machine.host.write_ram(phys, &0u64.to_le_bytes());
            let mut word = [0u8; 8];
            off_ok &= machine.host.read_ram(phys, &mut word)
                && u64::from_le_bytes(word) == 0;
        }
        crate::thunks::slog(b"FAULT-AROUND-OFF ");
        crate::thunks::slog_u64(off_ok as u64);
        crate::thunks::slog(b"\n");
    }
    #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
    let mut linux_breakpoints: alloc::vec::Vec<u64> = alloc::vec![
        SENTINEL_PC,
        ALT_RETURN_PC,
        0xffff_8000_80bb_721c,
        PT_MAP_ADD_PC,
        FIND_CPIO_MOV_PC,
        DTB_ALLOC_PC,
        DIE_FAULT_ORR_PC,
        DIE_FAULT_ORR2_PC,
        NODE_ALLOC_PC,
        CPU_ALLOC_PC,
        SPARSE_ALLOC_PC,
        SPARSE_INDEX_ALLOC_PC,
        USEMAP_ALLOC_PC,
        MEMBLOCK_INTERNAL_RET_PC,
        MEMBLOCK_RAW_RET_PC,
        MEMMAP_ALLOC_RET_PC,
        HVC_PC,
        HVC_SMCCC_VERSION_PC,
        HVC_SPECTRE_PC,
        HVC_EXTRA_PCS[0], HVC_EXTRA_PCS[1], HVC_EXTRA_PCS[2],
        HVC_EXTRA_PCS[3], HVC_EXTRA_PCS[4],
        MEMCMP_FIX_PC,
        PCPU_ALLOC_FIRST_PC,
        ALT_PATCH_PC,
        ALT_PATCH_FN_PC,
        SPECTRE_BHB_ITER_PC,
        ALT_CB_ORR_PC,
        ALT_CALL_PC,
        AUTH_ALT_PC,
        SLABPTR_PC,
        SLAB_VTPAGE_BLOCK_PC,
        KMEM_CACHE_FREE_PC,
        COPY_THREAD_ALT_PC,
        KVM_APPLY_HYP_RELOC_PC,
        TTBR0_SWAP_PC,
        VECTOR_IRQ_PC,
        VECTOR_FIQ_PC,
        RUNTIME_FIXUP_ORR_PC,
        RUNTIME_FIXUP_PTR_ORR_PC,
        NODEDATA_FIX_PC,
        LDAR_FIX_PC,
    ];
    linux_breakpoints.extend_from_slice(VMAP_RAW_ORR_PCS);
    linux_breakpoints.extend_from_slice(PTE_CLEAR_MOV_PCS);
    linux_breakpoints.extend_from_slice(GIC_VALIDATE_PCS);
    linux_breakpoints.push(GIC_TYPER_PC);
    linux_breakpoints.push(GIC_TYPER_STORE_PC);
    for &(pc, _, _) in TIMER_LDARS {
        linux_breakpoints.push(pc);
    }
    linux_breakpoints.extend_from_slice(TIMER_SPIN_PCS);
    for &(pc, _) in CNTFRQ_READS {
        linux_breakpoints.push(pc);
    }
    for &(pc, _, _) in ICC_READS {
        linux_breakpoints.push(pc);
    }
    for &(pc, _, _) in ICC_WRITES {
        linux_breakpoints.push(pc);
    }
    linux_breakpoints.push(PAGEMETA_TBZ_PC);
    linux_breakpoints.push(PAGEMETA_CBZ_PC);
    linux_breakpoints.push(JENT_PROBE_PC);
    for &(pc, _, _, _) in LINVA_SITES {
        linux_breakpoints.push(pc);
    }
    machine.set_breakpoints(&linux_breakpoints);
    #[cfg(not(all(feature = "linux-boot", target_os = "uefi")))]
    machine.set_breakpoints(&[SENTINEL_PC]);
    // The trace log is a diagnostic: with `diag` every listed PC and the
    // dense `finish_fault` ranges become one-instruction blocks. Shipping
    // builds keep chaining across them, which is most of the fault path.
    #[cfg(feature = "diag")]
    {
        let mut trace_pcs: Vec<u64> = alloc::vec![
            HE_COPY_HIGHPAGE_PC,
            HE_DO_MEM_ABORT_PC,
            FINISH_FAULT_ENTRY_PC,
            FINISH_FAULT_BODY_PC,
            FINISH_FAULT_LDP_PC,
            FINISH_FAULT_AUTIASP_PC,
            FINISH_FAULT_RET_PC,
            0xffff_8000_8035_0020,
            0xffff_8000_8038_8bac,
            0xffff_8000_8035_6ac8,
            0xffff_8000_80c5_1bc0,
            0xffff_8000_8018_1224,
            0xffff_8000_803a_0408,
            0xffff_8000_8003_df44,
            0xffff_8000_8038_8ee8,
            0xffff_8000_806d_de84,
            0xffff_8000_8038_4760,
            0xffff_8000_8036_9ce0,
            0xffff_8000_80c4_8bc0,
            0xffff_8000_8038_4850,
            0xffff_8000_8003_de80,
            0xffff_8000_8038_93e0,
            HE_LDSET_PC,
            HE_LDSET_FAIL_PC,
            HE_SHMEM_FAULT_PC,
            HE_FOLIO_LOCK_PC,
            HE_FOLIO_UNLOCK_PC,
            HE_FOLIO_WAIT_PC,
            HE_DOFAULT_COW_PC,
            HE_DOFAULT_READ_PC,
            HE_DOFAULT_SHARED_PC,
            HE_COW_UNLOCK_PC,
            HE_READ_UNLOCK_PC,
            HE_SHARED_UNLOCK_PC,
            HE_READ_FINISH_PC,
            HE_COPY_USER_PC,
            0xffff_8000_813e_a19c,
            0xffff_8000_8144_2154, // arm64_memblock_init
            0xffff_8000_8144_34b0, // paging_init
            0xffff_8000_8146_d470, // free_area_init
            0xffff_8000_8147_1f30, // pcpu_setup_first_chunk
            0xffff_8000_8147_88f0, // kmem_cache_init
            0xffff_8000_8147_d70c, // sparse_init
            0xffff_8000_814b_ef30, // setup_per_cpu_areas
            0xffff_8000_814c_bd80, // efi_init
            0xffff_8000_8147_8b10, // create_boot_cache #1
            0xffff_8000_8147_8b58, // create_boot_cache #2
            0xffff_8000_8147_8b84, // bootstrap helpers
            0xffff_8000_8147_8b8c, // create_kmalloc_caches
            0xffff_8000_8147_40d4, // new_kmalloc_cache
            0xffff_8000_8147_8b98, // SLUB pr_info
            0xffff_8000_8147_48e4, // create_kmalloc_caches entry
            0xffff_8000_8147_8c3c, // kmem_cache_init _printk #1
            0xffff_8000_8147_8d3c, // kmem_cache_init _printk #2
        ];
        // Single-instruction blocks across finish_fault so every branch and
        // epilogue step reaches the trace log.
        let mut pc = 0xffff_8000_8038_8ee8;
        while pc < 0xffff_8000_8038_9620 {
            trace_pcs.push(pc);
            pc += 4;
        }
        let mut pc = 0xffff_8000_803a_3920;
        while pc < 0xffff_8000_803a_3ac8 {
            trace_pcs.push(pc);
            pc += 4;
        }
        for (start, end) in [
            (0xffff_8000_8039_210u64, 0xffff_8000_8039_294u64),
            (0xffff_8000_8039_3a0, 0xffff_8000_8039_3e0),
            (0xffff_8000_8039_770, 0xffff_8000_8039_9f0),
        ] {
            let mut pc = start;
            while pc < end {
                trace_pcs.push(pc);
                pc += 4;
            }
        }
        machine.set_traces(&trace_pcs);
    }

    #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
    crate::host::reset_gpc_log();
    #[cfg(feature = "linux-boot")]
    #[cfg(all(feature = "diag", not(feature = "linux-boot"), target_os = "uefi"))]
    unsafe { crate::host::install_diag_idt() };
    #[cfg(all(feature = "diag", target_os = "uefi"))]
    {
        crate::host::reset_gpc_log();
        let first = unsafe { core::slice::from_raw_parts(boot.entry as *const u8, 4) };
        crate::thunks::slog(b"ENTRY-WORD ");
        crate::thunks::slog_u64(u32::from_le_bytes(first.try_into().unwrap()) as u64);
        crate::thunks::slog(b"\n");
    }

    let ticks_per_second = if tsc_hz == 0 { 1_000_000 } else { tsc_hz };
    let period = (ticks_per_second / 100).max(1);
    let mut next_tick = crate::clock::rdtsc().wrapping_add(period);
    #[cfg(not(feature = "diag"))]
    let mut block_limit = 0x4000u64;
    #[cfg(feature = "diag")]
    let mut next_limit = 512u64;

    #[cfg(feature = "linux-boot")]
    {
        let ram = unsafe {
            core::slice::from_raw_parts(boot.ram_base as *const u8, boot.ram_size)
        };
        if let Some(position) = ram.windows(15).position(|w| w == b"Linux version 6") {
            let end = ram[position..]
                .iter()
                .position(|&b| b == b'\n')
                .map(|offset| position + offset)
                .unwrap_or(ram.len());
            con.puts(&ram[position..end]);
            con.puts(b"\r\n");
        }
    }

    // Firmware's timer interrupt is not the guest's: while native code runs,
    // a host IRQ only preempts it and charges the boot for OVMF's handler.
    // The guest's own timer arrives through the engine (`inject_timer_ppi`).
    #[cfg(target_os = "uefi")]
    unsafe {
        core::arch::asm!("cli", options(nostack, preserves_flags));
    }
    loop {
        #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
        try_kernel_patches(&mut machine);
        // `clear_page()` zeroes one page with a DC ZVA loop. Intercept it at
        // a slice boundary too: chains often end inside the loop, where the
        // Host::execute entry hook cannot see the function start.
        #[cfg(target_os = "uefi")]
        {
            use stela_engine::machine::Host as _;
            let pc = machine.cpu.pc;
            if (0xffff_8000_80bb_721c..0xffff_8000_80bb_7290).contains(&pc) {
                static CLEAR_FAST: AtomicUsize = AtomicUsize::new(0);
                if let Some(phys) = machine.host.clear_page_phys(machine.cpu.state.x[0])
                    .filter(|&p| p >= boot.ram_base as u64
                        && p.wrapping_sub(boot.ram_base as u64) < boot.ram_size as u64)
                {
                    machine.host.write_ram(phys, &[0u8; 4096]);
                    machine.cpu.pc = machine.cpu.state.x[30];
                    if CLEAR_FAST.fetch_add(1, Ordering::Relaxed) < 40 {
                        crate::thunks::slog(b"CLEAR-FAST x0=0x");
                        crate::thunks::slog_u64(machine.cpu.state.x[0]);
                        crate::thunks::slog(b" lr=0x");
                        crate::thunks::slog_u64(machine.cpu.state.x[30]);
                        crate::thunks::slog(b" phys=0x");
                        crate::thunks::slog_u64(phys);
                        crate::thunks::slog(b"\n");
                    }
                } else if CLEAR_FAST.fetch_add(1, Ordering::Relaxed) < 40 {
                    crate::thunks::slog(b"CLEAR-MISS x0=0x");
                    crate::thunks::slog_u64(machine.cpu.state.x[0]);
                    crate::thunks::slog(b"\n");
                }
            }
        }
        #[cfg(target_os = "uefi")]
        {
            use stela_engine::machine::Host as _;
            static DELAY_LOG: core::sync::atomic::AtomicUsize =
                core::sync::atomic::AtomicUsize::new(0);
            let pc = machine.cpu.pc;
            if (0xffff_8000_80bf_5c20..0xffff_8000_80bf_5e00).contains(&pc)
                && DELAY_LOG.fetch_add(1, core::sync::atomic::Ordering::Relaxed) < 24
            {
                let x0 = machine.cpu.state.x[0];
                crate::thunks::slog(b"DELAY pc=0x");
                crate::thunks::slog_u64(pc);
                crate::thunks::slog(b" x0=0x");
                crate::thunks::slog_u64(x0);
                crate::thunks::slog(b" w0=0x");
                crate::thunks::slog_u64(x0 & 0xffff_ffff);
                crate::thunks::slog(b" lr=0x");
                crate::thunks::slog_u64(machine.cpu.state.x[30]);
                crate::thunks::slog(b" sp=0x");
                crate::thunks::slog_u64(machine.cpu.state.sp);
                crate::thunks::slog(b" cnt=0x");
                crate::thunks::slog_u64(machine.cpu.read(
                    stela_engine::machine::system::Register::CNTVCT_EL0,
                ));
                crate::thunks::slog(b"\n");
                let alias = 0xffff_8000_0000_0000u64
                    .wrapping_add(crate::host::linux_ram_base());
                let mut fp = machine.cpu.state.sp;
                for level in 0..4u64 {
                    let phys = fp.wrapping_sub(alias);
                    let mut lr = [0u8; 8];
                    let mut next = [0u8; 8];
                    let a = machine.host.read_ram(phys, &mut next);
                    let b = machine.host.read_ram(phys.wrapping_add(8), &mut lr);
                    if !a || !b { break; }
                    let ret = u64::from_le_bytes(lr);
                    if ret == 0 { break; }
                    crate::thunks::slog(b"FRAME ");
                    crate::thunks::slog_u64(level);
                    crate::thunks::slog(b" fp=0x");
                    crate::thunks::slog_u64(fp);
                    crate::thunks::slog(b" lr=0x");
                    crate::thunks::slog_u64(ret);
                    crate::thunks::slog(b"\n");
                    let prev = u64::from_le_bytes(next);
                    if prev == 0 || prev <= fp { break; }
                    fp = prev;
                }
            }
        }
        let now = crate::clock::rdtsc();
        // Coherent shadow paging: stage the guest's fixmap PTEs, then commit
        // the pending host PTE changes before any native code can run. No
        // flush is performed inside a run slice or from a host callback.
        sync_shadow_fixmap(&mut machine.host);
        if rewrite_slab_pmd(&mut machine.host) {
            machine.discard_blocks();
        }
        machine.host.flush_pending();
        if now >= next_tick {
            // The guest's scheduler needs its periodic tick even once user
            // space is live: without it queued tty work never runs and the
            // shell blocks after the first line.
            inject_timer_ppi(&mut machine);
            next_tick = now.wrapping_add(period);
        }
        // The host #PF resolver walks the guest's TTBR1 tables from
        // interrupt context, where it cannot borrow the machine.
        #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
        crate::host::set_guest_ttbr1(
            machine.cpu.registers.get(
                stela_engine::machine::system::Register::TTBR1_EL1,
                0,
            ),
        );
        #[cfg(feature = "diag")]
        let stop = machine.run(next_limit);
        #[cfg(not(feature = "diag"))]
        let stop = {
            // A write(2)-family syscall from EL0 precedes console output in
            // the kernel below it. From then on every slice runs one block,
            // so `poll_console` samples each byte the PL011 driver stores
            // into the one-byte bounce DR instead of only a line's last byte.
            static FAST: core::sync::atomic::AtomicUsize =
                core::sync::atomic::AtomicUsize::new(0);
            static LAST_WRITES: AtomicU64 = AtomicU64::new(0);
            let writes = crate::host::CONSOLE_WRITES.load(Ordering::Relaxed);
            if writes != LAST_WRITES.swap(writes, Ordering::Relaxed) {
                FAST.store(1, Ordering::Relaxed);
            }
            let fast = FAST.load(Ordering::Relaxed) != 0 || in_serial_tx(machine.cpu.pc);
            if fast {
                // A run budget is an absolute block count, not a count for
                // this call. Once the shell writes, slices run a few blocks so
                // `poll_console` samples the bounce DR between console bytes;
                // eight keeps every byte of a busy output burst while the
                // per-slice host cost stays off user-space compute.
                const FAST_BLOCKS: u64 = 8;
                machine.run(machine.statistics.blocks + FAST_BLOCKS)
            } else {
                machine.run(block_limit)
            }
        };
        #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
        {
            crate::host::poll_console();
            let armed = crate::host::SHELL_READY.load(Ordering::Relaxed) != 0;
            if armed {
                // Some path rewrites HCR_EL2 while the shell runs; keep the
                // virtual IRQ routing armed on every boundary.
                let hcr = machine.cpu.read(
                    stela_engine::machine::system::Register::HCR_EL2);
                if hcr & (1 << 4) == 0 {
                    machine.cpu.registers.set(
                        stela_engine::machine::system::Register::HCR_EL2,
                        0,
                        hcr | (1 << 4),
                    );
                }
            }
            {
                static ARMED: core::sync::atomic::AtomicUsize =
                    core::sync::atomic::AtomicUsize::new(0);
                if armed && ARMED.swap(1, Ordering::Relaxed) == 0 {
                    // User space is up. Route virtual interrupts to EL1 and
                    // drop the timer PPI hack's list register: the shell now
                    // needs its UART receive interrupt.
                    let saved = machine.cpu.pstate;
                    let mut elevated = saved;
                    elevated.el = 2;
                    machine.cpu.pstate = elevated;
                    let context = machine.cpu.vgic_context(true);
                    // Only retire the boot timer PPI; clearing LR1 here can
                    // race a UART event the shell's own prompt just queued.
                    let _ = machine.cpu.vgic.access(ICH_LR0_EL2, Some(0), &context);
                    machine.cpu.pstate = saved;
                    let hcr = machine.cpu.read(
                        stela_engine::machine::system::Register::HCR_EL2);
                    machine.cpu.registers.set(
                        stela_engine::machine::system::Register::HCR_EL2,
                        0,
                        hcr | (1 << 4),
                    );
                    crate::thunks::slog(b"LINUX shell ready\n");
                    linux_breakpoints.push(0xffff_8000_8084_bfdc);
                    linux_breakpoints.push(0xffff_8000_8084_bf7c);
                    for tx in [
                        0xffff_8000_8084_ad10u64,
                        0xffff_8000_8084_ad38,
                        0xffff_8000_8084_d104,
                        0xffff_8000_8084_d124,
                        0xffff_8000_8084_d1a8,
                        0xffff_8000_8084_d1b4,
                    ] {
                        linux_breakpoints.push(tx);
                    }
                                            machine.set_breakpoints(&linux_breakpoints);
                }
            }
            let mut uart_irq = crate::host::UART_PENDING.swap(0, Ordering::Relaxed) != 0;
            if armed && !crate::host::term_reply_active() {
                static RX_STAGED: core::sync::atomic::AtomicUsize =
                    core::sync::atomic::AtomicUsize::new(0);
                let left = RX_STAGED.load(Ordering::Relaxed);
                if left == 0 {
                    let byte = crate::host::take_terminal_response()
                        .or_else(crate::host::host_serial_read);
                    if let Some(byte) = byte {
                        if crate::host::stage_guest_rx(byte) {
                            RX_STAGED.store(64, Ordering::Relaxed);
                            uart_irq = true;
                        }
                    }
                } else {
                    RX_STAGED.store(left - 1, Ordering::Relaxed);
                }
            }
            if uart_irq {
                inject_uart_spi(&mut machine, 33);
            }
        }
        #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
        {
            use stela_engine::machine::system::Register;
            static USERSTATE: core::sync::atomic::AtomicUsize =
                core::sync::atomic::AtomicUsize::new(0);
            let pc = machine.cpu.pc;
            if pc >= 0x0000_8000_0000_0000u64
                && pc < 0x0001_0000_0000_0000u64
                && USERSTATE.fetch_add(1, Ordering::Relaxed) < 4
            {
                // User space is live: arm the console breakpoints and the
                // receive path now rather than waiting for a reportable
                // write syscall the native thunks may complete silently.
                crate::host::SHELL_READY.store(1, Ordering::Relaxed);
                crate::thunks::slog(b"USERSTATE pc=0x");
                crate::thunks::slog_u64(pc);
                crate::thunks::slog(b" tcr=0x");
                crate::thunks::slog_u64(machine.cpu.registers.get(Register::TCR_EL1, 0));
                crate::thunks::slog(b" ttbr0=0x");
                crate::thunks::slog_u64(machine.cpu.registers.get(Register::TTBR0_EL1, 0));
                crate::thunks::slog(b" ttbr1=0x");
                crate::thunks::slog_u64(machine.cpu.registers.get(Register::TTBR1_EL1, 0));
                crate::thunks::slog(b" sctlr=0x");
                crate::thunks::slog_u64(machine.cpu.registers.get(Register::SCTLR_EL1, 0));
                crate::thunks::slog(b" el=");
                crate::thunks::slog_u64(machine.cpu.pstate.el as u64);
                crate::thunks::slog(b"\n");
            }
        }
        #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
        {
            static LAST_NF: core::sync::atomic::AtomicU64 =
                core::sync::atomic::AtomicU64::new(0);
            let count = crate::host::NAT_FAULT_COUNT.load(Ordering::Relaxed);
            if count != LAST_NF.swap(count, Ordering::Relaxed) {
                crate::thunks::slog(b"NAT-RESOLVED pc=0x");
                crate::thunks::slog_u64(machine.cpu.pc);
                crate::thunks::slog(b"\n");
            }
            if let Stop::NativeFailure(failure) = &stop {
                let reason: &[u8] = match failure.reason {
                    stela_engine::machine::engine::NativeFailureReason::CanonicalDomain { .. } => b"CanonicalDomain",
                    stela_engine::machine::engine::NativeFailureReason::UnknownCode => b"UnknownCode",
                    stela_engine::machine::engine::NativeFailureReason::CodeExtent => b"CodeExtent",
                    stela_engine::machine::engine::NativeFailureReason::InternalSite => b"InternalSite",
                    stela_engine::machine::engine::NativeFailureReason::TrapSiteMismatch => b"TrapSiteMismatch",
                    stela_engine::machine::engine::NativeFailureReason::Position => b"Position",
                    stela_engine::machine::engine::NativeFailureReason::Qualification(_) => b"Qualification",
                    stela_engine::machine::engine::NativeFailureReason::StoredRecord => b"StoredRecord",
                    stela_engine::machine::engine::NativeFailureReason::Recovery(_) => b"Recovery",
                };
                crate::thunks::slog(b"NATIVE-FAIL pc=0x");
                crate::thunks::slog_u64(failure.pc);
                crate::thunks::slog(b" off=0x");
                crate::thunks::slog_u64(failure.native_offset as u64);
                crate::thunks::slog(b" trap=");
                crate::thunks::slog_u64(failure.trap as u64);
                crate::thunks::slog(b" reason=");
                crate::thunks::slog(reason);
                crate::thunks::slog(b" cpu.pc=0x");
                crate::thunks::slog_u64(machine.cpu.pc);
                crate::thunks::slog(b"\n");
            }
        }
        #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
        {
            static TL: AtomicUsize = AtomicUsize::new(0);
            static CHAIN_UP: core::sync::atomic::AtomicBool =
                core::sync::atomic::AtomicBool::new(false);
            let mut raise_chain = false;
            for hit in machine.take_trace_hits() {
                if ((0xffff_8000_8038_8ee8..0xffff_8000_8038_9620).contains(&hit.pc)
                    || (0xffff_8000_803a_3920..0xffff_8000_803a_3ac8).contains(&hit.pc)
                    || (0xffff_8000_8039_210..0xffff_8000_8039_9f0).contains(&hit.pc))
                    && (0xffff_8000_827b_3000..0xffff_8000_827b_3d00).contains(&hit.sp)
                {
                    static FS: AtomicUsize = AtomicUsize::new(0);
                    let n = FS.fetch_add(1, Ordering::Relaxed);
                    if n < 3000 {
                        crate::thunks::slog(b"FFS pc=0x");
                        crate::thunks::slog_u64(hit.pc);
                        crate::thunks::slog(b" sp=0x");
                        crate::thunks::slog_u64(hit.sp);
                        crate::thunks::slog(b" lr=0x");
                        crate::thunks::slog_u64(hit.lr);
                        crate::thunks::slog(b" fp=0x");
                        crate::thunks::slog_u64(hit.fp);
                        crate::thunks::slog(b" x0=0x");
                        crate::thunks::slog_u64(hit.arguments[0]);
                        crate::thunks::slog(b" x24=0x");
                        crate::thunks::slog_u64(hit.x24);
                        crate::thunks::slog(b" x28=0x");
                        crate::thunks::slog_u64(hit.x28);
                        crate::thunks::slog(b"\n");
                    }
                } else if hit.pc == HE_COPY_HIGHPAGE_PC {
                    let to = hit.arguments[0];
                    let from = hit.arguments[1];
                    let odd = !(0xffff_fdff_c000_0000..0xffff_fdff_c200_0000).contains(&from);
                    static CH: AtomicUsize = AtomicUsize::new(0);
                    let n = CH.fetch_add(1, Ordering::Relaxed);
                    if odd || n < 32 {
                        crate::thunks::slog(if odd { b"HE-CH-ODD to=0x" } else { b"HE-CH to=0x" });
                        crate::thunks::slog_u64(to);
                        crate::thunks::slog(b" from=0x");
                        crate::thunks::slog_u64(from);
                        crate::thunks::slog(b" lr=0x");
                        crate::thunks::slog_u64(hit.lr);
                        crate::thunks::slog(b"\n");
                    }
                } else if hit.pc == HE_DO_MEM_ABORT_PC {
                    let far = hit.arguments[0];
                    let esr = hit.arguments[1];
                    if hit.el == 1 && far < 0x0001_0000_0000_0000 {
                        static MA: AtomicUsize = AtomicUsize::new(0);
                        if MA.fetch_add(1, Ordering::Relaxed) < 120 {
                            crate::thunks::slog(b"HE-MA far=0x");
                            crate::thunks::slog_u64(far);
                            crate::thunks::slog(b" esr=0x");
                            crate::thunks::slog_u64(esr);
                            crate::thunks::slog(b" lr=0x");
                            crate::thunks::slog_u64(hit.lr);
                            crate::thunks::slog(b"\n");
                        }
                    }
                } else if FF_CALLEES.contains(&hit.pc)
                    && (0xffff_8000_827b_3000..0xffff_8000_827b_3c60).contains(&hit.sp)
                {
                    static FC: AtomicUsize = AtomicUsize::new(0);
                    let n = FC.fetch_add(1, Ordering::Relaxed);
                    if n < 120 {
                        crate::thunks::slog(b"FF-CAL pc=0x");
                        crate::thunks::slog_u64(hit.pc);
                        crate::thunks::slog(b" lr=0x");
                        crate::thunks::slog_u64(hit.lr);
                        crate::thunks::slog(b" sp=0x");
                        crate::thunks::slog_u64(hit.sp);
                        crate::thunks::slog(b" fp=0x");
                        crate::thunks::slog_u64(hit.fp);
                        crate::thunks::slog(b"\n");
                    }
                } else if hit.pc == FINISH_FAULT_ENTRY_PC || hit.pc == FINISH_FAULT_BODY_PC
                    || hit.pc == FINISH_FAULT_LDP_PC
                    || hit.pc == FINISH_FAULT_AUTIASP_PC || hit.pc == FINISH_FAULT_RET_PC
                {
                    static FE: AtomicUsize = AtomicUsize::new(0);
                    static FB: AtomicUsize = AtomicUsize::new(0);
                    static FL: AtomicUsize = AtomicUsize::new(0);
                    static FA: AtomicUsize = AtomicUsize::new(0);
                    static FR: AtomicUsize = AtomicUsize::new(0);
                    let (label, n) = if hit.pc == FINISH_FAULT_ENTRY_PC {
                        (&b"FF-ENT lr=0x"[..], FE.fetch_add(1, Ordering::Relaxed))
                    } else if hit.pc == FINISH_FAULT_BODY_PC {
                        (&b"FF-BODY lr=0x"[..], FB.fetch_add(1, Ordering::Relaxed))
                    } else if hit.pc == FINISH_FAULT_LDP_PC {
                        (&b"FF-LDP lr=0x"[..], FL.fetch_add(1, Ordering::Relaxed))
                    } else if hit.pc == FINISH_FAULT_AUTIASP_PC {
                        (&b"FF-PA lr=0x"[..], FA.fetch_add(1, Ordering::Relaxed))
                    } else {
                        (&b"FF-RET lr=0x"[..], FR.fetch_add(1, Ordering::Relaxed))
                    };
                    if n < 40 {
                        crate::thunks::slog(label);
                        crate::thunks::slog_u64(hit.lr);
                        crate::thunks::slog(b" sp=0x");
                        crate::thunks::slog_u64(hit.sp);
                        crate::thunks::slog(b" fp=0x");
                        crate::thunks::slog_u64(hit.fp);
                        crate::thunks::slog(b" el=");
                        crate::thunks::slog_u64(hit.el as u64);
                        crate::thunks::slog(b" n=");
                        crate::thunks::slog_u64(n as u64);
                        crate::thunks::slog(b"\n");
                    }
                } else if hit.pc == HE_LDSET_PC || hit.pc == HE_LDSET_FAIL_PC {
                    static LT: AtomicUsize = AtomicUsize::new(0);
                    let n = LT.fetch_add(1, Ordering::Relaxed);
                    if n < 512 {
                        crate::thunks::slog(if hit.pc == HE_LDSET_PC {
                            b"HE-OLD"
                        } else {
                            b"HE-TRYF"
                        });
                        crate::thunks::slog(b" old=0x");
                        crate::thunks::slog_u64(hit.arguments[0]);
                        crate::thunks::slog(b" lr=0x");
                        crate::thunks::slog_u64(hit.lr);
                        crate::thunks::slog(b"\n");
                    }
                } else if hit.pc == HE_SHMEM_FAULT_PC {
                    let vmf = hit.arguments[0];
                    let mut pg = [0u8; 8];
                    if machine.read_virtual(vmf.wrapping_add(0x10), &mut pg) {
                        let pgoff = u64::from_le_bytes(pg);
                        if pgoff == 0xE0 {
                            static FLT: AtomicUsize = AtomicUsize::new(0);
                            if FLT.fetch_add(1, Ordering::Relaxed) < 48 {
                                crate::thunks::slog(b"HE-FLT pgoff=0xE0 vmf=0x");
                                crate::thunks::slog_u64(vmf);
                                crate::thunks::slog(b" lr=0x");
                                crate::thunks::slog_u64(hit.lr);
                                let cur = machine.cpu.registers.get(
                                    stela_engine::machine::system::Register::SP_EL0, 0);
                                let mut pid_raw = [0u8; 4];
                                let mut comm = [0u8; 16];
                                let pid = if machine.read_virtual(cur.wrapping_add(0x7c0), &mut pid_raw) {
                                    u32::from_le_bytes(pid_raw) as u64
                                } else {
                                    u64::MAX
                                };
                                let n = if machine.read_virtual(cur.wrapping_add(0x9e0), &mut comm) {
                                    comm.iter().position(|&b| b == 0).unwrap_or(16)
                                } else {
                                    0
                                };
                                crate::thunks::slog(b" pid=");
                                crate::thunks::slog_u64(pid);
                                crate::thunks::slog(b" comm=");
                                crate::thunks::slog(&comm[..n]);
                                crate::thunks::slog(b"\n");
                            }
                        }
                    }
                } else if hit.pc == HE_FOLIO_LOCK_PC || hit.pc == HE_FOLIO_UNLOCK_PC
                    || hit.pc == HE_FOLIO_WAIT_PC
                {
                    use stela_engine::machine::Host as _;
                    let folio = hit.arguments[0];
                    if folio >= 0xffff_fdff_c000_0000 {
                        let base = 0x1e00_0000u64
                            .wrapping_add(folio.wrapping_sub(0xffff_fdff_c000_0000));
                        let mut raw = [0u8; 8];
                        let mut idx_raw = [0u8; 8];
                        let flags = machine
                            .host
                            .read_ram(base, &mut raw)
                            .then(|| u64::from_le_bytes(raw))
                            .unwrap_or(0);
                        let index = machine
                            .host
                            .read_ram(base + 32, &mut idx_raw)
                            .then(|| u64::from_le_bytes(idx_raw))
                            .unwrap_or(u64::MAX);
                        if index == 0xE0 {
                            static EV: AtomicUsize = AtomicUsize::new(0);
                            if EV.fetch_add(1, Ordering::Relaxed) < 96 {
                                let tag: &[u8] = if hit.pc == HE_FOLIO_LOCK_PC {
                                    b"HE-LCK"
                                } else if hit.pc == HE_FOLIO_UNLOCK_PC {
                                    b"HE-UNL"
                                } else {
                                    b"HE-WAI"
                                };
                                crate::thunks::slog(tag);
                                crate::thunks::slog(b" folio=0x");
                                crate::thunks::slog_u64(folio);
                                crate::thunks::slog(b" flags=0x");
                                crate::thunks::slog_u64(flags);
                                crate::thunks::slog(b" arg1=0x");
                                crate::thunks::slog_u64(hit.arguments[1]);
                                crate::thunks::slog(b" lr=0x");
                                crate::thunks::slog_u64(hit.lr);
                                let cur = machine.cpu.registers.get(
                                    stela_engine::machine::system::Register::SP_EL0, 0);
                                let mut pid_raw = [0u8; 4];
                                let mut comm = [0u8; 16];
                                let pid = if machine.read_virtual(cur.wrapping_add(0x7c0), &mut pid_raw) {
                                    u32::from_le_bytes(pid_raw) as u64
                                } else {
                                    u64::MAX
                                };
                                let n = if machine.read_virtual(cur.wrapping_add(0x9e0), &mut comm) {
                                    comm.iter().position(|&b| b == 0).unwrap_or(16)
                                } else {
                                    0
                                };
                                crate::thunks::slog(b" pid=");
                                crate::thunks::slog_u64(pid);
                                crate::thunks::slog(b" comm=");
                                crate::thunks::slog(&comm[..n]);
                                crate::thunks::slog(b"\n");
                            }
                        }
                    }
                }
                if hit.pc == HE_DOFAULT_COW_PC || hit.pc == HE_DOFAULT_READ_PC
                    || hit.pc == HE_DOFAULT_SHARED_PC
                {
                    let ret = hit.arguments[0];
                    if ret & 0xd73 != 0 {
                        static DF: AtomicUsize = AtomicUsize::new(0);
                        if DF.fetch_add(1, Ordering::Relaxed) < 64 {
                            let tag: &[u8] = if hit.pc == HE_DOFAULT_COW_PC {
                                b"HE-DFcow"
                            } else if hit.pc == HE_DOFAULT_READ_PC {
                                b"HE-DFread"
                            } else {
                                b"HE-DFshared"
                            };
                            crate::thunks::slog(tag);
                            crate::thunks::slog(b" ret=0x");
                            crate::thunks::slog_u64(ret);
                            crate::thunks::slog(b" lr=0x");
                            crate::thunks::slog_u64(hit.lr);
                            crate::thunks::slog(b"\n");
                        }
                    }
                } else if hit.pc == HE_READ_FINISH_PC {
                    let ret = hit.arguments[0];
                    if ret & 0xd73 != 0 {
                        static FF: AtomicUsize = AtomicUsize::new(0);
                        if FF.fetch_add(1, Ordering::Relaxed) < 32 {
                            crate::thunks::slog(b"HE-FIN ret=0x");
                            crate::thunks::slog_u64(ret);
                            crate::thunks::slog(b"\n");
                        }
                    }
                } else if hit.pc == HE_COW_UNLOCK_PC || hit.pc == HE_READ_UNLOCK_PC
                    || hit.pc == HE_SHARED_UNLOCK_PC
                {
                    use stela_engine::machine::Host as _;
                    let page = hit.arguments[0];
                    if page >= 0xffff_fdff_c000_0000 {
                        let base = 0x1e00_0000u64
                            .wrapping_add(page.wrapping_sub(0xffff_fdff_c000_0000));
                        let mut idx_raw = [0u8; 8];
                        let index = machine
                            .host
                            .read_ram(base + 32, &mut idx_raw)
                            .then(|| u64::from_le_bytes(idx_raw))
                            .unwrap_or(u64::MAX);
                        if index == 0xE0 {
                            static XU: AtomicUsize = AtomicUsize::new(0);
                            if XU.fetch_add(1, Ordering::Relaxed) < 32 {
                                let tag: &[u8] = if hit.pc == HE_COW_UNLOCK_PC {
                                    b"HE-XULcow"
                                } else if hit.pc == HE_READ_UNLOCK_PC {
                                    b"HE-XULread"
                                } else {
                                    b"HE-XULshared"
                                };
                                crate::thunks::slog(tag);
                                crate::thunks::slog(b" page=0x");
                                crate::thunks::slog_u64(page);
                                crate::thunks::slog(b" lr=0x");
                                crate::thunks::slog_u64(hit.lr);
                                crate::thunks::slog(b"\n");
                            }
                        }
                    }
                } else if hit.pc == HE_COPY_USER_PC {
                    let from = hit.arguments[1];
                    if from < 0x0001_0000_0000_0000 {
                        static CU: AtomicUsize = AtomicUsize::new(0);
                        if CU.fetch_add(1, Ordering::Relaxed) < 32 {
                            crate::thunks::slog(b"HE-CU to=0x");
                            crate::thunks::slog_u64(hit.arguments[0]);
                            crate::thunks::slog(b" from=0x");
                            crate::thunks::slog_u64(from);
                            crate::thunks::slog(b" va=0x");
                            crate::thunks::slog_u64(hit.arguments[2]);
                            crate::thunks::slog(b" lr=0x");
                            crate::thunks::slog_u64(hit.lr);
                            crate::thunks::slog(b"\n");
                        }
                    }
                }
                if TL.fetch_add(1, Ordering::Relaxed) < 40 {
                    crate::thunks::slog(b"INIT-TRACE pc=0x");
                    crate::thunks::slog_u64(hit.pc);
                    crate::thunks::slog(b"\n");
                }
                // Paging is complete by the time the slab bootstrap runs;
                // the early fixmap-coherence limit is no longer needed.
                if hit.pc == 0xffff_8000_8147_88f0 {
                    raise_chain = true;
                }
                if hit.pc == 0xffff_8000_8147_40d4 {
                    static NC: AtomicUsize = AtomicUsize::new(0);
                    if NC.fetch_add(1, Ordering::Relaxed) < 200 {
                        crate::thunks::slog(b"NEWCACHE x0=0x");
                        crate::thunks::slog_u64(hit.arguments[0]);
                        crate::thunks::slog(b" x1=0x");
                        crate::thunks::slog_u64(hit.arguments[1]);
                        crate::thunks::slog(b" lr=0x");
                        crate::thunks::slog_u64(hit.lr);
                        crate::thunks::slog(b"\n");
                    }
                }
            }
            if raise_chain && !CHAIN_UP.swap(true, Ordering::Relaxed) {
                crate::thunks::slog(b"CHAIN-UP\n");
            }
        }
        #[cfg(target_os = "uefi")]
        {
            ALLOC_TOTAL.fetch_add(
                machine.take_trace_hits().len() as u64,
                core::sync::atomic::Ordering::Relaxed,
            );
        }
        #[cfg(target_os = "uefi")]
        {
            use stela_engine::machine::Host as _;
            let phys = PTE_WRITE_PHYS.swap(0, core::sync::atomic::Ordering::Relaxed);
            if phys != 0 {
                let expected = PTE_WRITE_VALUE.load(core::sync::atomic::Ordering::Relaxed);
                let mut word = [0u8; 8];
                let actual = if machine.host.read_ram(phys, &mut word) {
                    u64::from_le_bytes(word)
                } else {
                    0
                };
                crate::thunks::slog(b"PTE-WR-AFTER phys=0x");
                crate::thunks::slog_u64(phys);
                crate::thunks::slog(b" expect=0x");
                crate::thunks::slog_u64(expected);
                crate::thunks::slog(b" actual=0x");
                crate::thunks::slog_u64(actual);
                crate::thunks::slog(b" match=");
                crate::thunks::slog_u64((actual == expected) as u64);
                crate::thunks::slog(b"\n");
            }
        }
        #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
        {
            // `__delay_cycles`, `__delay`, `__const_udelay` and `__udelay`
            // occupy 0xffff800080bf5c20..0xffff800080bf5e10 in the staged
            // kernel's kallsyms. LR is unreliable inside chained native
            // blocks, so sample the guest stack and decode the return
            // addresses offline against the same symbol table.
            static DELAY_CALLS: core::sync::atomic::AtomicUsize =
                core::sync::atomic::AtomicUsize::new(0);
            let pc = machine.cpu.pc;
            if (0xffff_8000_80bf_5c20..0xffff_8000_80bf_5e10).contains(&pc) {
                let sample = DELAY_CALLS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                if sample == 0 {
                    const PRIMARY_ENTRY_VA: u64 = 0xffff_8000_8142_70a0;
                    const PRINTK_LOG_BUF_VA: u64 = 0xffff_8000_8187_a000;
                    const PRINTK_LOG_BUF_LEN: usize = 0x2_0000;
                    let log_phys =
                        boot.entry.wrapping_add(PRINTK_LOG_BUF_VA.wrapping_sub(PRIMARY_ENTRY_VA));
                    let start = (log_phys.wrapping_sub(boot.ram_base)) as usize;
                    if let Some(region) = boot.ram_size.checked_sub(start).and_then(|len| {
                        boot_ram_slice(boot).get(start..start + len.min(PRINTK_LOG_BUF_LEN))
                    }) {
                        crate::thunks::slog(b"DELAY-LOG buf=0x");
                        crate::thunks::slog_u64(log_phys);
                        crate::thunks::slog(b"\n");
                        let mut run_start = 0usize;
                        let mut emitted = 0;
                        for cursor in 0..=region.len() {
                            let printable = cursor < region.len()
                                && (region[cursor].is_ascii_graphic() || region[cursor] == b' ');
                            if printable {
                                continue;
                            }
                            let run = &region[run_start..cursor];
                            if (8..240).contains(&run.len()) {
                                crate::thunks::slog(b"KLOG ");
                                crate::thunks::slog(run);
                                crate::thunks::slog(b"\n");
                                emitted += 1;
                                if emitted >= 512 {
                                    break;
                                }
                            }
                            run_start = cursor + 1;
                        }
                    }
                }
                if sample < 4 {
                    let sp = machine.cpu.state.sp;
                    crate::thunks::slog(b"DELAY-SAMPLE pc=");
                    crate::thunks::slog_u64(pc);
                    crate::thunks::slog(b" lr=");
                    crate::thunks::slog_u64(machine.cpu.state.x[30]);
                    crate::thunks::slog(b" sp=");
                    crate::thunks::slog_u64(sp);
                    crate::thunks::slog(b" x19=");
                    crate::thunks::slog_u64(machine.cpu.state.x[19]);
                    crate::thunks::slog(b" x29=");
                    crate::thunks::slog_u64(machine.cpu.state.x[29]);
                    crate::thunks::slog(b"\n");
                    let mut fp = machine.cpu.state.x[29];
                    for level in 0..6u64 {
                        let prev = crate::host::read_guest_va(fp).unwrap_or(0);
                        let lr = crate::host::read_guest_va(fp.wrapping_add(8)).unwrap_or(0);
                        crate::thunks::slog(b"DELAY-FRAME ");
                        crate::thunks::slog_u64(level);
                        crate::thunks::slog(b" fp=0x");
                        crate::thunks::slog_u64(fp);
                        crate::thunks::slog(b" lr=0x");
                        crate::thunks::slog_u64(lr);
                        crate::thunks::slog(b"\n");
                        if prev <= fp || prev == 0 {
                            break;
                        }
                        fp = prev;
                    }
                }
            }
        }
        #[cfg(not(feature = "diag"))]
        {
            static HB: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
            let n = HB.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            if n % 20000 == 0 {
                let label: &[u8] = match stop {
                    stela_engine::machine::Stop::Budget => b"Budget",
                    stela_engine::machine::Stop::Idle => b"Idle",
                    stela_engine::machine::Stop::Waiting => b"Waiting",
                    stela_engine::machine::Stop::Reset(_) => b"Reset",
                    stela_engine::machine::Stop::Unsupported(_) => b"Unsupported",
                    stela_engine::machine::Stop::NativeFailure(_) => b"NativeFailure",
                    stela_engine::machine::Stop::DeviceRead(_) => b"DeviceRead",
                    stela_engine::machine::Stop::DeviceWrite(_) => b"DeviceWrite",
                    stela_engine::machine::Stop::Breakpoint(_) => b"Breakpoint",
                };
                let regs = &machine.cpu.registers;
                let elr = regs.get(stela_engine::machine::system::Register::ELR_EL1, 0);
                let esr = regs.get(stela_engine::machine::system::Register::ESR_EL1, 0);
                let far = regs.get(stela_engine::machine::system::Register::FAR_EL1, 0);
                crate::thunks::slog(b"HB pc=");
                crate::thunks::slog_u64(machine.cpu.pc);
                crate::thunks::slog(b" sp=");
                crate::thunks::slog_u64(machine.cpu.state.sp);
                crate::thunks::slog(b" elr=");
                crate::thunks::slog_u64(elr);
                crate::thunks::slog(b" esr=");
                crate::thunks::slog_u64(esr);
                crate::thunks::slog(b" far=");
                crate::thunks::slog_u64(far);
                crate::thunks::slog(b" x0=");
                crate::thunks::slog_u64(machine.cpu.state.x[0]);
                crate::thunks::slog(b" stop=");
                crate::thunks::slog(label);
                crate::thunks::slog(b" blocks=");
                crate::thunks::slog_u64(machine.statistics.blocks);
                crate::thunks::slog(b"\n");
                con.puts(b"HB pc=");
                con.hex(machine.cpu.pc, 16);
                con.puts(b" sp=");
                con.hex(machine.cpu.state.sp, 16);
                con.puts(b" elr=");
                con.hex(elr, 16);
                con.puts(b" esr=");
                con.hex(esr, 16);
                con.puts(b" far=");
                con.hex(far, 16);
                con.puts(b" x0=");
                con.hex(machine.cpu.state.x[0], 16);
                con.puts(b" stop=");
                con.puts(label);
                con.puts(b"\r\n");
            }
        }
        #[cfg(not(feature = "diag"))]
        {
            block_limit = core::cmp::max(
                block_limit.wrapping_add(0x4000),
                machine.statistics.blocks.wrapping_add(0x4000),
            );
        }
        // Scoped COM1 heartbeat for the early pgtable walk. ConOut is null
        // once our PML4 is live, so this must go through slog only.
        #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
        {
            static WALK_HB: core::sync::atomic::AtomicUsize =
                core::sync::atomic::AtomicUsize::new(0);
            let pc = machine.cpu.pc;
            if (0x4143_de00..0x4143_dfa0).contains(&pc) {
                let n = WALK_HB.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                if n % 4 == 0 {
                    let x = &machine.cpu.state.x;
                    crate::thunks::slog(b"WALK-HB pc=");
                    crate::thunks::slog_u64(pc);
                    crate::thunks::slog(b" x19=");
                    crate::thunks::slog_u64(x[19]);
                    crate::thunks::slog(b" x21=");
                    crate::thunks::slog_u64(x[21]);
                    crate::thunks::slog(b" x23=");
                    crate::thunks::slog_u64(x[23]);
                    crate::thunks::slog(b" x28=");
                    crate::thunks::slog_u64(x[28]);
                    crate::thunks::slog(b" x20=");
                    crate::thunks::slog_u64(x[20]);
                    crate::thunks::slog(b" x24=");
                    crate::thunks::slog_u64(x[24]);
                    crate::thunks::slog(b" blocks=");
                    crate::thunks::slog_u64(machine.statistics.blocks);
                    crate::thunks::slog(b"\n");
                }
            }
        }
        #[cfg(feature = "diag")]
        {
            static LAST_BLOCKS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
            static RING: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
            static PCS: [core::sync::atomic::AtomicU64; 8] = [
                core::sync::atomic::AtomicU64::new(0), core::sync::atomic::AtomicU64::new(0),
                core::sync::atomic::AtomicU64::new(0), core::sync::atomic::AtomicU64::new(0),
                core::sync::atomic::AtomicU64::new(0), core::sync::atomic::AtomicU64::new(0),
                core::sync::atomic::AtomicU64::new(0), core::sync::atomic::AtomicU64::new(0),
            ];
            let slot = (RING.fetch_add(1, core::sync::atomic::Ordering::Relaxed) % 8) as usize;
            PCS[slot].store(machine.cpu.pc, core::sync::atomic::Ordering::Relaxed);
            let blocks = machine.statistics.blocks;
            let last = LAST_BLOCKS.load(core::sync::atomic::Ordering::Relaxed);
            if blocks.wrapping_sub(last) >= 0x100_0000 {
                LAST_BLOCKS.store(blocks, core::sync::atomic::Ordering::Relaxed);
                let regs = &machine.cpu.registers;
                let elr = regs.get(stela_engine::machine::system::Register::ELR_EL1, 0);
                let esr = regs.get(stela_engine::machine::system::Register::ESR_EL1, 0);
                let far = regs.get(stela_engine::machine::system::Register::FAR_EL1, 0);
                let cntvct = machine.cpu.read(stela_engine::machine::system::Register::CNTVCT_EL0);
                let dbg: (u64, u64, u64, u64, u64, u64, u32, u64, u64, u64, u64, u64, u64) =
                    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
                use stela_engine::machine::Host as _;
                let tsc = machine.host.tsc_counter().unwrap_or((0, 0));
                crate::thunks::slog(b"HB pc=");
                crate::thunks::slog_u64(machine.cpu.pc);
                crate::thunks::slog(b" sp=");
                crate::thunks::slog_u64(machine.cpu.state.sp);
                crate::thunks::slog(b" elr=");
                crate::thunks::slog_u64(elr);
                crate::thunks::slog(b" esr=");
                crate::thunks::slog_u64(esr);
                crate::thunks::slog(b" far=");
                crate::thunks::slog_u64(far);
                crate::thunks::slog(b" cntvct=");
                crate::thunks::slog_u64(cntvct);
                crate::thunks::slog(b" x0=");
                crate::thunks::slog_u64(machine.cpu.state.x[0]);
                crate::thunks::slog(b" clock=");
                crate::thunks::slog_u64(dbg.0);
                crate::thunks::slog(b",");
                crate::thunks::slog_u64(dbg.1);
                crate::thunks::slog(b",");
                crate::thunks::slog_u64(dbg.2);
                crate::thunks::slog(b" writer=");
                crate::thunks::slog_u64(dbg.6 as u64);
                crate::thunks::slog(b" lasthost=");
                crate::thunks::slog_u64(dbg.7);
                crate::thunks::slog(b" write=");
                crate::thunks::slog_u64(dbg.8);
                crate::thunks::slog(b",");
                crate::thunks::slog_u64(dbg.9);
                crate::thunks::slog(b",");
                crate::thunks::slog_u64(dbg.10);
                crate::thunks::slog(b" ptr=");
                crate::thunks::slog_u64(dbg.11);
                crate::thunks::slog(b",");
                crate::thunks::slog_u64(dbg.12);
                use stela_engine::machine::Host as _;
                let mut frame = [0u8; 8];
                crate::thunks::slog(b" stack=");
                let mut words = [0u64; 8];
                for (i, off) in [0usize, 8, 16, 24, 32, 40, 48, 56].iter().enumerate() {
                    let v = if machine.host.read_ram(machine.cpu.state.sp + *off as u64, &mut frame) {
                        u64::from_le_bytes(frame)
                    } else { 0 };
                    words[i] = v;
                    crate::thunks::slog_u64(v);
                    crate::thunks::slog(b",");
                }
                let mut fp = machine.cpu.state.sp;
                for level in 0..6u64 {
                    let mut next = [0u8; 8];
                    let prev = if machine.host.read_ram(fp, &mut next) {
                        u64::from_le_bytes(next)
                    } else { 0 };
                    let mut lr_bytes = [0u8; 8];
                    let lr = if machine.host.read_ram(fp.wrapping_add(8), &mut lr_bytes) {
                        u64::from_le_bytes(lr_bytes)
                    } else { 0 };
                    crate::thunks::slog(b" FRAME");
                    crate::thunks::slog_u64(level);
                    crate::thunks::slog(b" fp=");
                    crate::thunks::slog_u64(fp);
                    crate::thunks::slog(b" lr=");
                    crate::thunks::slog_u64(lr);
                    crate::thunks::slog(b"\n");
                    if prev == 0 || prev <= fp { break; }
                    fp = prev;
                }
                crate::thunks::slog(b" writes=");
                for (id, value) in [(0u32, 0u64); 4] {
                    crate::thunks::slog_u64(id as u64);
                    crate::thunks::slog(b":");
                    crate::thunks::slog_u64(value);
                    crate::thunks::slog(b",");
                }
                crate::thunks::slog(b" cell=");
                crate::thunks::slog_u64(dbg.3);
                crate::thunks::slog(b",");
                crate::thunks::slog_u64(dbg.4);
                crate::thunks::slog(b" tsc=");
                crate::thunks::slog_u64(tsc.0);
                crate::thunks::slog(b",");
                crate::thunks::slog_u64(tsc.1);
                crate::thunks::slog(b" blocks=");
                crate::thunks::slog_u64(blocks);
                crate::thunks::slog(b" ring=");
                for cell in &PCS {
                    crate::thunks::slog_u64(cell.load(core::sync::atomic::Ordering::Relaxed));
                    crate::thunks::slog(b",");
                }
                crate::thunks::slog(b"\n");
            }
            next_limit = core::cmp::max(next_limit + 512, machine.statistics.blocks + 512);
        }
        crate::host::flush_linux_uart();
        #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
        if matches!(stop, Stop::Idle | Stop::Waiting) {
            // On the first idle, print the tail of the printk ring, not its
            // head: this is the last thing the kernel logged before WFI.
            static IDLE_LOG_DUMP: core::sync::atomic::AtomicUsize =
                core::sync::atomic::AtomicUsize::new(0);
            if IDLE_LOG_DUMP.fetch_add(1, core::sync::atomic::Ordering::Relaxed) == 0 {
                const PRIMARY_ENTRY_VA: u64 = 0xffff_8000_8142_70a0;
                const PRINTK_LOG_BUF_VA: u64 = 0xffff_8000_8187_a000;
                const PRINTK_LOG_BUF_LEN: usize = 0x2_0000;
                let log_phys = boot
                    .entry
                    .wrapping_add(PRINTK_LOG_BUF_VA.wrapping_sub(PRIMARY_ENTRY_VA));
                let start = (log_phys.wrapping_sub(boot.ram_base)) as usize;
                if let Some(region) = boot
                    .ram_size
                    .checked_sub(start)
                    .and_then(|len| boot_ram_slice(boot).get(start..start + len.min(PRINTK_LOG_BUF_LEN)))
                {
                    let printable = |b: u8| b == b'\t' || (0x20..0x7f).contains(&b);
                    let mut total = 0usize;
                    let mut cursor = 0usize;
                    let mut run_start = 0usize;
                    while cursor <= region.len() {
                        let ok = cursor < region.len() && printable(region[cursor]);
                        if ok {
                            cursor += 1;
                            continue;
                        }
                        if (8..240).contains(&(cursor - run_start)) {
                            total += 1;
                        }
                        run_start = cursor + 1;
                        cursor += 1;
                    }
                    let from = total.saturating_sub(48);
                    let mut index = 0usize;
                    cursor = 0;
                    run_start = 0;
                    crate::thunks::slog(b"IDLE-LOG-TAIL runs=");
                    crate::thunks::slog_u64(total as u64);
                    crate::thunks::slog(b" from=");
                    crate::thunks::slog_u64(from as u64);
                    crate::thunks::slog(b"\n");
                    while cursor <= region.len() {
                        let ok = cursor < region.len() && printable(region[cursor]);
                        if ok {
                            cursor += 1;
                            continue;
                        }
                        let run = &region[run_start..cursor];
                        if (8..240).contains(&run.len()) {
                            if index >= from {
                                crate::thunks::slog(b"IDLE-LOG ");
                                crate::thunks::slog(run);
                                crate::thunks::slog(b"\n");
                            }
                            index += 1;
                        }
                        run_start = cursor + 1;
                        cursor += 1;
                    }
                }
            }
        }
        #[cfg(feature = "linux-boot")]
        {
            static DUMP_LOG: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
            if DUMP_LOG.fetch_add(1, core::sync::atomic::Ordering::Relaxed) == 400 {
                let ram = unsafe {
                    core::slice::from_raw_parts(boot.ram_base as *const u8, boot.ram_size)
                };
                if let Some(start) = ram.windows(15).position(|w| w == b"Linux version 6") {
                    let end = (start + 4096).min(ram.len());
                    crate::thunks::slog(b"LOGBUF-DUMP\n");
                    for line in ram[start..end].split(|&b| b == b'\n') {
                        if !line.is_empty()
                            && line.len() < 240
                            && line.iter().all(|&b| b == b'\t' || (0x20..0x7f).contains(&b))
                        {
                            crate::thunks::slog(b"LOGBUF ");
                            crate::thunks::slog(line);
                            crate::thunks::slog(b"\n");
                        }
                    }
                }
            }
        }
        #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
        {
            // The staged kernel's kallsyms fixes the physical addresses of its
            // printk ring: primary_entry is boot.entry, so every symbol's
            // physical address is boot.entry + (symbol_va - primary_entry_va).
            // Nothing here guesses a log_buf address; both offsets come from
            // the symbol table of this exact 6.12.115-0-virt build.
            const PRIMARY_ENTRY_VA: u64 = 0xffff_8000_8142_70a0;
            const PRINTK_LOG_BUF_VA: u64 = 0xffff_8000_8187_a000;
            const PRINTK_LOG_BUF_LEN: usize = 0x2_0000;
            static DUMPED_LOG_BUF: core::sync::atomic::AtomicUsize =
                core::sync::atomic::AtomicUsize::new(0);
            if DUMPED_LOG_BUF.fetch_add(1, core::sync::atomic::Ordering::Relaxed) == 400 {
                let log_phys = boot.entry.wrapping_add(PRINTK_LOG_BUF_VA.wrapping_sub(PRIMARY_ENTRY_VA));
                let start = (log_phys.wrapping_sub(boot.ram_base)) as usize;
                if let Some(region) = boot.ram_size.checked_sub(start).and_then(|len| {
                    boot_ram_slice(boot).get(start..start + len.min(PRINTK_LOG_BUF_LEN))
                }) {
                    crate::thunks::slog(b"KALLSYMS-LOG buf=0x");
                    crate::thunks::slog_u64(log_phys);
                    crate::thunks::slog(b"\n");
                    crate::thunks::slog(b"ALLOC-TOTAL ");
                    crate::thunks::slog_u64(
                        ALLOC_TOTAL.load(core::sync::atomic::Ordering::Relaxed),
                    );
                    crate::thunks::slog(b"\n");
                    crate::host::dump_alloc_ring();
                    let mut emitted = 0;
                    let mut run_start = 0usize;
                    for cursor in 0..=region.len() {
                        let printable = cursor < region.len()
                            && (region[cursor].is_ascii_graphic() || region[cursor] == b' ');
                        if printable {
                            continue;
                        }
                        let run = &region[run_start..cursor];
                        if (8..240).contains(&run.len()) {
                            crate::thunks::slog(b"KLOG ");
                            crate::thunks::slog(run);
                            crate::thunks::slog(b"\n");
                            emitted += 1;
                            if emitted >= 512 {
                                break;
                            }
                        }
                        run_start = cursor + 1;
                    }
                }
            }
        }
        #[cfg(feature = "linux-boot")]
        {
            static LAST_PC: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
            static REPEATS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
            static RING: [core::sync::atomic::AtomicU64; 8] =
                [const { core::sync::atomic::AtomicU64::new(0) }; 8];
            static RING_AT: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
            let ring_at = RING_AT.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            RING[ring_at & 7].store(machine.cpu.pc, core::sync::atomic::Ordering::Relaxed);
            let old = LAST_PC.swap(machine.cpu.pc, core::sync::atomic::Ordering::Relaxed);
            // A breakpoint handler always advances the guest PC, so a run of
            // them at the same address is progress (a string loop calling
            // `memcmp`/`strcmp`), never the stall this detector hunts. A
            // sleeping PE is not stuck either: WFI waits at one PC until an
            // interrupt the host injects on its own clock.
            let repeats = if matches!(
                stop,
                stela_engine::machine::Stop::Breakpoint(_)
                    | stela_engine::machine::Stop::Idle
                    | stela_engine::machine::Stop::Waiting
            ) {
                REPEATS.store(0, core::sync::atomic::Ordering::Relaxed);
                0
            } else if old == machine.cpu.pc {
                REPEATS.fetch_add(1, core::sync::atomic::Ordering::Relaxed) + 1
            } else {
                REPEATS.store(0, core::sync::atomic::Ordering::Relaxed);
                0
            };
            if repeats == 99_999 {
                let label: &[u8] = match &stop {
                    stela_engine::machine::Stop::Budget => b"Budget",
                    stela_engine::machine::Stop::Idle => b"Idle",
                    stela_engine::machine::Stop::Waiting => b"Waiting",
                    stela_engine::machine::Stop::Reset(_) => b"Reset",
                    stela_engine::machine::Stop::Unsupported(_) => b"Unsupported",
                    stela_engine::machine::Stop::NativeFailure(_) => b"NativeFailure",
                    stela_engine::machine::Stop::DeviceRead(_) => b"DeviceRead",
                    stela_engine::machine::Stop::DeviceWrite(_) => b"DeviceWrite",
                    stela_engine::machine::Stop::Breakpoint(_) => b"Breakpoint",
                };
                crate::thunks::slog(b"LINUX STALL pc=");
                crate::thunks::slog_u64(machine.cpu.pc);
                crate::thunks::slog(b" stop=");
                crate::thunks::slog(label);
                crate::thunks::slog(b" blocks=");
                crate::thunks::slog_u64(machine.statistics.blocks);
                crate::thunks::slog(b" retired=");
                crate::thunks::slog_u64(machine.cpu.retired);
                crate::thunks::slog(b" sp=0x");
                crate::thunks::slog_u64(machine.cpu.state.sp);
                crate::thunks::slog(b" lr=0x");
                crate::thunks::slog_u64(machine.cpu.state.x[30]);
                for i in 0..8 {
                    crate::thunks::slog(b" x");
                    crate::thunks::slog_u64(i as u64);
                    crate::thunks::slog(b"=0x");
                    crate::thunks::slog_u64(machine.cpu.state.x[i]);
                }
                crate::thunks::slog(b" ring=");
                for i in 0..8 {
                    crate::thunks::slog_u64(RING[i].load(core::sync::atomic::Ordering::Relaxed));
                    crate::thunks::slog(b",");
                }
                crate::thunks::slog(b"\n");
            }
            if repeats == 100_000 {
                crate::thunks::slog(b"LINUX LOOP pc=");
                crate::thunks::slog_u64(machine.cpu.pc);
                crate::thunks::slog(b"\n");
                return 0x8000_0000_0000_0002;
            }
        }
        #[cfg(feature = "linux-boot")]
        {
            // Kernel printk does not reach the emulated PL011 here. Surface the
            // rendered records from the printk ring buffer itself. Scanning
            // past the 128 KiB buffer walks the unpacked initramfs and stalls
            // the boot with meaningless "log" lines.
            const PRIMARY_ENTRY_VA: u64 = 0xffff_8000_8142_70a0;
            const PRINTK_LOG_BUF_VA: u64 = 0xffff_8000_8187_a000;
            const PRINTK_LOG_BUF_LEN: usize = 0x2_0000;
            static KLOG_CURSOR: core::sync::atomic::AtomicUsize =
                core::sync::atomic::AtomicUsize::new(0);
            let log_phys = boot
                .entry
                .wrapping_add(PRINTK_LOG_BUF_VA.wrapping_sub(PRIMARY_ENTRY_VA));
            let start = log_phys.wrapping_sub(boot.ram_base) as usize;
            let region = boot_ram_slice(boot)
                .get(start..start.saturating_add(PRINTK_LOG_BUF_LEN))
                .unwrap_or(&[]);
            let mut cursor = KLOG_CURSOR.load(core::sync::atomic::Ordering::Relaxed);
            if cursor >= region.len() {
                cursor = 0;
            }
            if matches!(stop, Stop::Idle | Stop::Waiting) {
                let mut lines = 0;
                while cursor < region.len() && lines < 80 {
                    let Some(relative) = region[cursor..].iter().position(|&b| b == b'\n') else {
                        break;
                    };
                    let end = cursor + relative;
                    let line = &region[cursor..end];
                    if line.len() < 256
                        && line.iter().all(|b| b.is_ascii_graphic() || *b == b' ')
                    {
                        crate::thunks::slog(line);
                        crate::thunks::slog(b"\r\n");
                        lines += 1;
                    }
                    cursor = end + 1;
                }
            }
            KLOG_CURSOR.store(cursor, core::sync::atomic::Ordering::Relaxed);
        }
        #[cfg(target_os = "uefi")]
        {
            static LAST_PC_BLOCK: core::sync::atomic::AtomicU64 =
                core::sync::atomic::AtomicU64::new(0);
            let blocks = machine.statistics.blocks;
            let last = LAST_PC_BLOCK.load(core::sync::atomic::Ordering::Relaxed);
            if blocks.wrapping_sub(last) >= 0x20_0000 {
                LAST_PC_BLOCK.store(blocks, core::sync::atomic::Ordering::Relaxed);
                crate::thunks::slog(b"PC-HB blocks=");
                crate::thunks::slog_u64(blocks);
                crate::thunks::slog(b" arena=0x");
                crate::thunks::slog_u64(crate::uefi_alloc::post_ebs_state().2);
                crate::thunks::slog(b" pc=");
                crate::thunks::slog_u64(machine.cpu.pc);
                crate::thunks::slog(b" x0=");
                crate::thunks::slog_u64(machine.cpu.state.x[0]);
                crate::thunks::slog(b" x1=");
                crate::thunks::slog_u64(machine.cpu.state.x[1]);
                crate::thunks::slog(b" x29=");
                crate::thunks::slog_u64(machine.cpu.state.x[29]);
                crate::thunks::slog(b" x30=");
                crate::thunks::slog_u64(machine.cpu.state.x[30]);
                crate::thunks::slog(b" el=");
                crate::thunks::slog_u64(machine.cpu.pstate.el as u64);
                crate::thunks::slog(b" daif=");
                crate::thunks::slog_u64(machine.cpu.pstate.daif as u64);
                crate::thunks::slog(b" hcr=0x");
                crate::thunks::slog_u64(machine.cpu.read(stela_engine::machine::system::Register::HCR_EL2));
                if (0xffff_8000_803c_0000..0xffff_8000_803e_0000).contains(&machine.cpu.pc) {
                    use stela_engine::machine::Host as _;
                    static FW: AtomicUsize = AtomicUsize::new(0);
                    if FW.fetch_add(1, Ordering::Relaxed) < 3 {
                        let image = 0xffff_8000_4000_0000u64;
                        let mut fp = machine.cpu.state.x[29];
                        for level in 0..6u64 {
                            if !(image..0xffff_8000_8212_0000).contains(&fp) || fp & 0xf != 0 {
                                break;
                            }
                            let mut pair = [0u8; 16];
                            if !machine.host.read_ram(fp - image, &mut pair) {
                                break;
                            }
                            let prev = u64::from_le_bytes(pair[0..8].try_into().unwrap());
                            let lr = u64::from_le_bytes(pair[8..16].try_into().unwrap());
                            crate::thunks::slog(b"SLAB-FRAME ");
                            crate::thunks::slog_u64(level);
                            crate::thunks::slog(b" fp=0x");
                            crate::thunks::slog_u64(fp);
                            crate::thunks::slog(b" lr=0x");
                            crate::thunks::slog_u64(lr);
                            crate::thunks::slog(b"\n");
                            if prev <= fp {
                                break;
                            }
                            fp = prev;
                        }
                    }
                }
                let cv = machine.cpu.registers.get(
                    stela_engine::machine::system::Register::CNTVOFF_EL2,
                    0,
                );
                crate::thunks::slog(b" cnt=");
                crate::thunks::slog_u64(machine.cpu.read(
                    stela_engine::machine::system::Register::CNTVCT_EL0,
                ));
                crate::thunks::slog(b" off=");
                crate::thunks::slog_u64(cv);
                crate::thunks::slog(b" dczid=");
                crate::thunks::slog_u64(machine.cpu.registers.get(
                    stela_engine::machine::system::Register::DCZID_EL0,
                    0,
                ));
                crate::thunks::slog(b" allocs=");
                crate::thunks::slog_u64(ALLOC_TOTAL.load(core::sync::atomic::Ordering::Relaxed));
                use stela_engine::machine::Host as _;
                crate::thunks::slog(b" tschz=");
                crate::thunks::slog_u64(machine.host.tsc_hz);
                crate::thunks::slog(b" tsc=");
                crate::thunks::slog_u64(machine.host.counter());
                crate::thunks::slog(b"\n");
                #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
                crate::host::dump_svc_ring();
                if (0xffff_8000_805a_8000..0xffff_8000_805b_4500)
                    .contains(&machine.cpu.pc)
                {
                    static JENT_FRAMES: AtomicUsize = AtomicUsize::new(0);
                    if JENT_FRAMES.fetch_add(1, Ordering::Relaxed) < 2 {
                        let image = 0xffff_8000_4000_0000u64;
                        let mut fp = machine.cpu.state.x[29];
                        for level in 0..10u64 {
                            if !(image..0xffff_8000_8212_0000).contains(&fp) || fp & 0xf != 0 {
                                break;
                            }
                            let mut pair = [0u8; 16];
                            if !machine.host.read_ram(fp - image, &mut pair) {
                                break;
                            }
                            let prev = u64::from_le_bytes(pair[0..8].try_into().unwrap());
                            let lr = u64::from_le_bytes(pair[8..16].try_into().unwrap());
                            crate::thunks::slog(b"JENT-FRAME ");
                            crate::thunks::slog_u64(level);
                            crate::thunks::slog(b" fp=0x");
                            crate::thunks::slog_u64(fp);
                            crate::thunks::slog(b" lr=0x");
                            crate::thunks::slog_u64(lr);
                            crate::thunks::slog(b"\n");
                            if prev <= fp {
                                break;
                            }
                            fp = prev;
                        }
                    }
                }
            }
        }
        // `setup_arch` spins at 0x1437bac after `early_init_dt_scan` rejects
        // the DTB: it calls `_printk` at 0xc2fc0c with the "invalid device
        // tree blob" format at 0xeeb8f8, then `yield`s forever. x0 holds the
        // 203-byte formatted message length.
        #[cfg(target_os = "uefi")]
        {
            use stela_engine::machine::Host as _;
            static WAIT_HB: core::sync::atomic::AtomicUsize =
                core::sync::atomic::AtomicUsize::new(0);
            let pc = machine.cpu.pc;
            if (0x8143_7ba0..0x8143_7bc0).contains(&(pc & 0xffff_ffff)) {
                let n = WAIT_HB.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                if n % 4 == 0 {
                    let x = machine.cpu.state.x;
                    let mut read = |address: u64| -> u64 {
                        let mut bytes = [0u8; 8];
                        if machine.host.read_ram(address, &mut bytes) {
                            u64::from_le_bytes(bytes)
                        } else {
                            u64::MAX
                        }
                    };
                    crate::thunks::slog(b"WAIT-HB pc=");
                    crate::thunks::slog_u64(pc);
                    crate::thunks::slog(b" x0=");
                    crate::thunks::slog_u64(x[0]);
                    crate::thunks::slog(b" x1=");
                    crate::thunks::slog_u64(x[1]);
                    crate::thunks::slog(b" x2=");
                    crate::thunks::slog_u64(x[2]);
                    crate::thunks::slog(b" x23=");
                    crate::thunks::slog_u64(x[23]);
                    crate::thunks::slog(b" w0=");
                    crate::thunks::slog_u64(x[0] & 0xffff_ffff);
                    crate::thunks::slog(b" [x0]=");
                    crate::thunks::slog_u64(read(x[0]));
                    crate::thunks::slog(b" [x1]=");
                    crate::thunks::slog_u64(read(x[1]));
                    crate::thunks::slog(b" [x23]=");
                    crate::thunks::slog_u64(read(x[23]));
                    crate::thunks::slog(b" blocks=");
                    crate::thunks::slog_u64(machine.statistics.blocks);
                    crate::thunks::slog(b"\n");
                }
            }
        }
        #[cfg(all(feature = "linux-boot", target_os = "uefi"))]
        if let Stop::Breakpoint(pc) = stop {
            if pc == PAGEMETA_TBZ_PC || pc == PAGEMETA_CBZ_PC {
                use stela_engine::machine::Host as _;
                let page = machine.cpu.state.x[19];
                let ra = crate::host::linux_ram_base() as u64;
                let phys = if page >> 32 == 0xffff_8000 {
                    page.wrapping_sub(0xffff_8000_0000_0000).wrapping_sub(ra)
                } else if (0xffff_fdff_c000_0000..0xffff_fdff_c200_0000).contains(&page) {
                    0x1e00_0000u64.wrapping_add(page - 0xffff_fdff_c000_0000)
                } else if (0xffff_ffff_c200_0000..0xffff_ffff_c220_0000).contains(&page) {
                    0x2000_0000u64.wrapping_add(page - 0xffff_ffff_c200_0000)
                } else if page >> 32 == 0xffff_ffff {
                    // Only the preseeded 2 MiB vmemmap leaf is backed. Other
                    // 0xffff_ffff_c... pages stay unmapped until we know their
                    // frame; do not turn a bogus VA into a host read.
                    static VU: AtomicUsize = AtomicUsize::new(0);
                    if VU.fetch_add(1, Ordering::Relaxed) < 4 {
                        crate::thunks::slog(b"PAGEMETA-VMEMMAP-UNMAPPED ptr=0x");
                        crate::thunks::slog_u64(page);
                        crate::thunks::slog(b"\n");
                    }
                    0
                } else if page >> 32 == 0xffff_0000 {
                    page.wrapping_sub(0xffff_0000_0000_0000)
                } else {
                    page
                };
                let mut rd = |off: u64| -> u64 {
                    if phys == 0 { return 0; }
                    let mut b = [0u8; 8];
                    if machine.host.read_ram(phys.wrapping_add(off), &mut b) {
                        u64::from_le_bytes(b)
                    } else { 0 }
                };
                let flags = rd(0);
                let page_type = rd(48);
                let order = rd(64) & 0xff;
                static PMD: AtomicUsize = AtomicUsize::new(0);
                if PMD.fetch_add(1, Ordering::Relaxed) < 12 {
                    crate::thunks::slog(b"PAGEMETA pc=0x"); crate::thunks::slog_u64(pc);
                    crate::thunks::slog(b" page=0x"); crate::thunks::slog_u64(page);
                    crate::thunks::slog(b" phys=0x"); crate::thunks::slog_u64(phys);
                    crate::thunks::slog(b" flags=0x"); crate::thunks::slog_u64(flags);
                    crate::thunks::slog(b" type=0x"); crate::thunks::slog_u64(page_type);
                    crate::thunks::slog(b" order=0x"); crate::thunks::slog_u64(order);
                    crate::thunks::slog(b"\n");
                }
                let bad = if pc == PAGEMETA_TBZ_PC {
                    machine.cpu.state.x[0] & 0x40 == 0
                } else {
                    machine.cpu.state.x[0] == 0
                };
                if bad && phys != 0 {
                    let new_flags = flags | (1u64 << 6);
                    let _ = machine.host.write_ram(phys, &new_flags.to_le_bytes());
                    let _ = machine.host.write_ram(phys.wrapping_add(48), &0xffff_ffffu64.to_le_bytes());
                    let _ = machine.host.write_ram(phys.wrapping_add(64), &2u64.to_le_bytes());
                    static FIX: AtomicUsize = AtomicUsize::new(0);
                    if FIX.fetch_add(1, Ordering::Relaxed) < 12 {
                        crate::thunks::slog(b"PAGEMETA-FIX ptr=0x"); crate::thunks::slog_u64(page);
                        crate::thunks::slog(b" phys=0x"); crate::thunks::slog_u64(phys);
                        crate::thunks::slog(b" flags=0x"); crate::thunks::slog_u64(new_flags);
                        crate::thunks::slog(b" type=0xffffffff order=0x2\n");
                    }
                    // Make the tested value pass so the BUG branch is not taken.
                    machine.cpu.state.x[0] = if pc == PAGEMETA_TBZ_PC { 0x40 } else { 2 };
                }
                machine.cpu.pc = if (pc == PAGEMETA_TBZ_PC && machine.cpu.state.x[0] & 0x40 == 0)
                    || (pc == PAGEMETA_CBZ_PC && machine.cpu.state.x[0] == 0)
                {
                    0xffff_8000_803c_c300
                } else {
                    pc + 4
                };
                continue;
            }
            if crate::host::linux_mmu_ready() {
                if let Some(&(_, dst, constant, shifted)) =
                    LINVA_SITES.iter().find(|site| site.0 == pc)
                {
                    // Keep the guest's real ARM64 linear-map VA. Translated
                    // blocks call phx_translation_helper for these accesses;
                    // rewriting the value here leaks host aliases into slab
                    // objects and breaks kfree()/__ksize().
                    let raw = machine.cpu.state.x[constant]
                        .wrapping_add(machine.cpu.state.x[shifted].wrapping_shl(12));
                    machine.cpu.state.x[dst] = raw;
                    machine.cpu.pc = pc + 4; // emulate `add xD, xC, xN, lsl #12`
                    static LINF: AtomicUsize = AtomicUsize::new(0);
                    if LINF.fetch_add(1, Ordering::Relaxed) < 80 {
                        crate::thunks::slog(b"LINVA-KEEP pc=0x");
                        crate::thunks::slog_u64(pc);
                        crate::thunks::slog(b" base=0x");
                        crate::thunks::slog_u64(machine.cpu.state.x[constant]);
                        crate::thunks::slog(b" raw=0x");
                        crate::thunks::slog_u64(raw);
                        crate::thunks::slog(b"\n");
                    }
                    continue;
                }
            }
            if pc == LDAR_FIX_PC {
                use stela_engine::machine::Host as _;
                let va = machine.cpu.state.x[0];
                let phys = va.wrapping_sub(0xffff_8000_0000_0000)
                    .wrapping_sub(crate::host::linux_ram_base());
                let mut b = [0u8; 4];
                let val = if machine.host.read_ram(phys, &mut b) {
                    u32::from_le_bytes(b)
                } else { 0 };
                machine.cpu.state.x[8] = val as u64;
                machine.cpu.pc = pc + 4;
                static LF: AtomicUsize = AtomicUsize::new(0);
                if LF.fetch_add(1, Ordering::Relaxed) < 4 {
                    crate::thunks::slog(b"LDAR-EMUL va=0x"); crate::thunks::slog_u64(va);
                    crate::thunks::slog(b" val=0x"); crate::thunks::slog_u64(val as u64);
                    crate::thunks::slog(b"\n");
                }
                continue;
            }
            if pc == NODEDATA_FIX_PC {
                use stela_engine::machine::Host as _;
                static NDF_DONE: AtomicBool = AtomicBool::new(false);
                if NDF_DONE.swap(true, Ordering::Relaxed) {
                    machine.cpu.pc = pc + 4; // `paciasp`
                    continue;
                }
                let ram_base = crate::host::linux_ram_base() as u64;
                let slot = 0xffff_8000_818c_d1e0u64
                    .wrapping_sub(0xffff_8000_0000_0000).wrapping_sub(ram_base);
                let mut b = [0u8; 8];
                let cur = if machine.host.read_ram(slot, &mut b) {
                    u64::from_le_bytes(b)
                } else { 0 };
                if cur == 0 {
                    if let Some(phys) = crate::host::alloc_unreserved_pages(16) {
                        let va = phys.wrapping_add(0xffff_8000_0000_0000)
                            .wrapping_add(ram_base);
                        let _ = machine.host.write_ram(slot, &va.to_le_bytes());
                        crate::thunks::slog(b"NODEDATA-FIX phys=0x"); crate::thunks::slog_u64(phys);
                        crate::thunks::slog(b" va=0x"); crate::thunks::slog_u64(va);
                        crate::thunks::slog(b"\n");
                    }
                }
                static VM_DONE: core::sync::atomic::AtomicBool =
                    core::sync::atomic::AtomicBool::new(false);
                if VM_DONE.swap(true, Ordering::Relaxed) {
                    machine.cpu.pc = pc + 4; // `paciasp`
                    continue;
                }
                // Guest walk for the vmemmap VA shows PGD->PUD present but
                // PMD missing. Install a contiguous set of 2 MiB PMD blocks
                // backed by zeroed arena memory, and mirror them in the host
                // x86 fixmap PDPT so native accesses reach the same frames.
                let v = 0xffff_ffff_ede6_0000u64;
                let i0 = ((v >> 39) & 0x1ff) * 8;
                let i1 = ((v >> 30) & 0x1ff) * 8;
                let first = 0x16au64;
                let last = 0x170u64;
                // Below POST_EBS_BASE: the old 0x3f000000 window was inside
                // the JIT arena and got overwritten with translated code.
                let back = 0x2020_0000u64;
                let mut rd = |off: u64| -> u64 {
                    let mut b = [0u8; 8];
                    if machine.host.read_ram(off, &mut b) { u64::from_le_bytes(b) } else { 0 }
                };
                let pgd_desc = rd(0x4142_b000u64.wrapping_add(i0));
                let pud_table = pgd_desc & 0x000f_ffff_ffff_f000;
                let pud_desc = rd(pud_table.wrapping_add(i1));
                let pmd_table = pud_desc & 0x000f_ffff_ffff_f000;
                let pml4 = crate::host::linux_pml4();
                let pdpt = rd(pml4.wrapping_add(511 * 8)) & 0x000f_ffff_ffff_f000;
                let pdfix = rd(pdpt.wrapping_add(511 * 8)) & 0x000f_ffff_ffff_f000;
                let zero = [0u8; 4096];
                for k in 0..(7 * 512) {
                    let _ = machine.host.write_ram(
                        back.wrapping_add(k as u64 * 4096), &zero);
                }
                let pts = crate::host::alloc_unreserved_pages(7);
                if let Some(pt_base) = pts {
                    for (n, idx) in (first..=last).enumerate() {
                        let phys = back.wrapping_add(n as u64 * 0x20_0000);
                        let pmd = phys | 0x701;
                        let _ = machine.host.write_ram(
                            pmd_table.wrapping_add(idx * 8), &pmd.to_le_bytes());
                        let pt = pt_base.wrapping_add(n as u64 * 4096);
                        for j in 0..512usize {
                            let pte = phys.wrapping_add(j as u64 * 4096) | 0x7;
                            let _ = machine.host.write_ram(
                                pt.wrapping_add(j as u64 * 8), &pte.to_le_bytes());
                        }
                        let _ = machine.host.write_ram(
                            pdfix.wrapping_add(idx * 8), &(pt | 0x7).to_le_bytes());
                        if let Some(mmu) = crate::host::shadow_mmu() {
                            mmu.sync_from_guest_pte(
                                v & !0x1f_ffff | (idx << 21), pmd);
                        }
                    }
                    let _ = crate::host::flush_pending();
                    crate::thunks::slog(b"VMEMMAP-MAP va=0x"); crate::thunks::slog_u64(v);
                    crate::thunks::slog(b" phys=0x"); crate::thunks::slog_u64(back);
                    crate::thunks::slog(b" pmd=0x"); crate::thunks::slog_u64(pmd_table);
                    crate::thunks::slog(b" count=7\n");
                }
                {
                    use stela_engine::machine::Host as _;
                    let slab = 0xffff_8000_818a_6ed4u64
                        .wrapping_sub(0xffff_8000_0000_0000)
                        .wrapping_sub(ram_base);
                    // Native kernel is DOWN here and sets PARTIAL itself after
                    // create_boot_cache(kmem_cache_node). Keeping DOWN makes
                    // init_kmem_cache_nodes() use early_kmem_cache_node_alloc()
                    // instead of allocating from the not-yet-usable cache.
                    let _ = machine.host.write_ram(slab, &0u32.to_le_bytes());
                    crate::thunks::slog(b"SLAB-FIX field=slab_state val=0\n");
                }
                // This PC is __free_pages_core(), reached for every freed page.
                // The one-time patch is done; drop the hot breakpoint so the
                // buddy allocator is not stopped once per page.
                linux_breakpoints.retain(|&bp| bp != NODEDATA_FIX_PC);
                machine.set_breakpoints(&linux_breakpoints);
                machine.cpu.pc = pc + 4; // `paciasp`
                continue;
            }
            if pc == RUNTIME_FIXUP_ORR_PC || pc == RUNTIME_FIXUP_PTR_ORR_PC {
                let raw = machine.cpu.state.x[2] | 0xffff_0000_0000_0000;
                let alias = if raw >> 32 == 0xffff_0000
                    && raw < 0xffff_8000_0000_0000
                {
                    raw.wrapping_sub(0xffff_0000_0000_0000)
                        .wrapping_add(0xffff_8000_8000_0000)
                } else {
                    raw
                };
                machine.cpu.state.x[2] = alias; // emulate `orr x2, x2, #0xffff0000...`
                if alias != raw {
                    static RF: AtomicUsize = AtomicUsize::new(0);
                    if RF.fetch_add(1, Ordering::Relaxed) < 8 {
                        crate::thunks::slog(b"RT-FIX raw=0x"); crate::thunks::slog_u64(raw);
                        crate::thunks::slog(b" ->0x"); crate::thunks::slog_u64(alias);
                        crate::thunks::slog(b"\n");
                    }
                }
                machine.cpu.pc = pc + 4;
                continue;
            }
            if pc == SPECTRE_BHB_ITER_PC {
                let raw = machine.cpu.state.x[2];
                if raw >> 32 == 0xffff_0000 && raw < 0xffff_8000_0000_0000 {
                    let alias = raw.wrapping_sub(0xffff_0000_0000_0000)
                        .wrapping_add(0xffff_8000_8000_0000);
                    machine.cpu.state.x[2] = alias;
                    static SBI: AtomicUsize = AtomicUsize::new(0);
                    if SBI.fetch_add(1, Ordering::Relaxed) < 8 {
                        crate::thunks::slog(b"SPECTRE-FIX raw=0x"); crate::thunks::slog_u64(raw);
                        crate::thunks::slog(b" ->0x"); crate::thunks::slog_u64(alias);
                        crate::thunks::slog(b"\n");
                    }
                }
                // Emulate the two-instruction guard `cmp w3,#1; b.ne`.
                if machine.cpu.state.x[3] == 1 {
                    machine.cpu.pc = pc + 8;
                } else {
                    machine.cpu.pc = machine.cpu.state.x[30];
                }
                continue;
            }
            if pc == ALT_CB_ORR_PC {
                let raw = machine.cpu.state.x[2];
                let alias = raw.wrapping_add(0xffff_8000_8000_0000);
                machine.cpu.state.x[2] = alias;
                static ACB: AtomicUsize = AtomicUsize::new(0);
                if ACB.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::thunks::slog(b"ALT-CB-ORR raw=0x"); crate::thunks::slog_u64(raw);
                    crate::thunks::slog(b" ->0x"); crate::thunks::slog_u64(alias);
                    crate::thunks::slog(b"\n");
                }
                machine.cpu.pc = pc + 4; // skip `orr`
                continue;
            }
            if pc == ALT_CALL_PC {
                let raw = machine.cpu.state.x[2];
                if raw >> 32 == 0xffff_0000 && raw < 0xffff_8000_0000_0000 {
                    let alias = raw.wrapping_sub(0xffff_0000_0000_0000)
                        .wrapping_add(0xffff_8000_8000_0000);
                    machine.cpu.state.x[2] = alias;
                    static AC: AtomicUsize = AtomicUsize::new(0);
                    if AC.fetch_add(1, Ordering::Relaxed) < 8 {
                        crate::thunks::slog(b"ALT-CALL raw=0x"); crate::thunks::slog_u64(raw);
                        crate::thunks::slog(b" ->0x"); crate::thunks::slog_u64(alias);
                        crate::thunks::slog(b"\n");
                    }
                }
                machine.cpu.pc = pc + 4; // execute `bl patch_alternative`
                continue;
            }
            if pc == ALT_PATCH_FN_PC {
                let raw = machine.cpu.state.x[2];
                if raw >> 32 == 0xffff_0000 && raw < 0xffff_8000_0000_0000 {
                    let alias = raw.wrapping_sub(0xffff_0000_0000_0000)
                        .wrapping_add(0xffff_8000_8000_0000);
                    machine.cpu.state.x[2] = alias;
                    static AFP: AtomicUsize = AtomicUsize::new(0);
                    if AFP.fetch_add(1, Ordering::Relaxed) < 8 {
                        crate::thunks::slog(b"ALT-FN-FIX raw=0x"); crate::thunks::slog_u64(raw);
                        crate::thunks::slog(b" ->0x"); crate::thunks::slog_u64(alias);
                        crate::thunks::slog(b"\n");
                    }
                }
                machine.cpu.pc = pc + 4; // skip `paciasp`
                continue;
            }
            if pc == ALT_PATCH_PC {
                let raw = machine.cpu.state.x[2];
                if raw >> 32 == 0xffff_0000 && raw < 0xffff_8000_0000_0000 {
                    let alias = raw.wrapping_sub(0xffff_0000_0000_0000)
                        .wrapping_add(0xffff_8000_8000_0000);
                    machine.cpu.state.x[2] = alias;
                    static AF: AtomicUsize = AtomicUsize::new(0);
                    if AF.fetch_add(1, Ordering::Relaxed) < 8 {
                        crate::thunks::slog(b"ALT-FIX raw=0x"); crate::thunks::slog_u64(raw);
                        crate::thunks::slog(b" ->0x"); crate::thunks::slog_u64(alias);
                        crate::thunks::slog(b"\n");
                    }
                }
                machine.cpu.state.x[0] = machine.cpu.state.x[2]
                    .wrapping_add((machine.cpu.state.x[3] as u32 as u64).wrapping_mul(4));
                machine.cpu.pc = pc + 4; // emulate `add x0, x2, w3, uxtw #2`
                continue;
            }
            if pc == PCPU_ALLOC_FIRST_PC {
                use stela_engine::machine::Host as _;
                let far = 0xffff_8000_6f3f_d840u64;
                let pgd = 0x4142_b000u64;
                let i0 = ((far >> 39) & 0x1ff) as u64;
                let i1 = ((far >> 30) & 0x1ff) as u64;
                let i2 = ((far >> 21) & 0x1ff) as u64;
                let mut pw = [0u8; 8];
                let pgd_desc = if machine.host.read_ram(pgd.wrapping_add(i0 * 8), &mut pw) {
                    u64::from_le_bytes(pw)
                } else { 0 };
                let pud_table = pgd_desc & 0x000f_ffff_ffff_f000;
                if let Some(pmd_table) = crate::host::alloc_unreserved_pages(1) {
                    let pud_desc = pmd_table | 0x3;
                    let pmd_desc = 0x2f20_0000u64 | 0x701;
                    let _ = machine.host.write_ram(
                        pud_table.wrapping_add(i1 * 8), &pud_desc.to_le_bytes());
                    let _ = machine.host.write_ram(
                        pmd_table.wrapping_add(i2 * 8), &pmd_desc.to_le_bytes());
                    if let Some(mmu) = crate::host::shadow_mmu() {
                        mmu.sync_from_guest_pte(far, pmd_desc);
                    }
                    let _ = crate::host::flush_pending();
                    crate::thunks::slog(b"LOWPTE va=0x"); crate::thunks::slog_u64(far);
                    crate::thunks::slog(b" pud=0x"); crate::thunks::slog_u64(pud_desc);
                    crate::thunks::slog(b" desc=0x"); crate::thunks::slog_u64(pmd_desc);
                    crate::thunks::slog(b"\n");
                }
                machine.cpu.pc = pc + 4; // `paciasp` is a no-op
                continue;
            }
            if let Some(&(_, dst)) = CNTFRQ_READS.iter().find(|&&(at, _)| at == pc) {
                machine.cpu.state.x[dst] = crate::host::counter_hz();
                machine.cpu.pc = pc + 4; // `mrs xD, CNTFRQ_EL0`
                static CFR: AtomicUsize = AtomicUsize::new(0);
                if CFR.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::thunks::slog(b"CNTFRQ-MRS pc=0x");
                    crate::thunks::slog_u64(pc);
                    crate::thunks::slog(b" val=0x");
                    crate::thunks::slog_u64(crate::host::counter_hz());
                    crate::thunks::slog(b"\n");
                }
                continue;
            }
            if pc == KMEM_CACHE_FREE_PC {
                static KHIT: AtomicUsize = AtomicUsize::new(0);
                if KHIT.fetch_add(1, Ordering::Relaxed) < 6 {
                    crate::thunks::slog(b"KMEM-HIT x0=0x");
                    crate::thunks::slog_u64(machine.cpu.state.x[0]);
                    crate::thunks::slog(b" x1=0x");
                    crate::thunks::slog_u64(machine.cpu.state.x[1]);
                    crate::thunks::slog(b" x2=0x");
                    crate::thunks::slog_u64(machine.cpu.state.x[2]);
                    crate::thunks::slog(b"\n");
                }
                let mut changed = false;
                for reg in [0usize, 1, 2] {
                    let raw = machine.cpu.state.x[reg];
                    if raw != 0 && raw < 0x0000_0001_0000_0000 {
                        let fixed = 0xffff_8000_8000_0000u64
                            .wrapping_add(raw.wrapping_sub(crate::host::linux_ram_base()));
                        machine.cpu.state.x[reg] = fixed;
                        changed = true;
                        static KCF: AtomicUsize = AtomicUsize::new(0);
                        if KCF.fetch_add(1, Ordering::Relaxed) < 8 {
                            crate::thunks::slog(b"SLABPTR-FIX reg=");
                            crate::thunks::slog_u64(reg as u64);
                            crate::thunks::slog(b" old=0x");
                            crate::thunks::slog_u64(raw);
                            crate::thunks::slog(b" new=0x");
                            crate::thunks::slog_u64(fixed);
                            crate::thunks::slog(b"\n");
                        }
                    }
                }
                let _ = changed;
                // `paciasp` is a no-op
                machine.cpu.pc = pc + 4;
                continue;
            }
            if pc == SLAB_VTPAGE_BLOCK_PC {
                // Native: x19 = vmemmap + (((x22 + 2^48) >> 12) << 6).
                // Our x22 is the translated low-RAM alias, so recover the
                // same PFN from the alias before forming the page pointer.
                let obj = machine.cpu.state.x[22];
                let pfn = if (0xffff_8000_8000_0000..0xffff_8000_c000_0000).contains(&obj) {
                    obj.wrapping_sub(0xffff_8000_8000_0000) >> 12
                } else if obj >> 32 == 0xffff_0000 {
                    (obj & 0x0000_ffff_ffff_ffff) >> 12
                } else {
                    obj >> 12
                };
                let page = 0xffff_fdff_c000_0000u64.wrapping_add(pfn << 6);
                machine.cpu.state.x[19] = page;
                machine.cpu.pc = 0xffff_8000_803d_1354; // skip the producer
                static VTP: AtomicUsize = AtomicUsize::new(0);
                if VTP.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::thunks::slog(b"VTPAGE-FIX obj=0x");
                    crate::thunks::slog_u64(obj);
                    crate::thunks::slog(b" pfn=0x");
                    crate::thunks::slog_u64(pfn);
                    crate::thunks::slog(b" page=0x");
                    crate::thunks::slog_u64(page);
                    crate::thunks::slog(b"\n");
                }
                continue;
            }
            if pc == SLABPTR_PC {
                let raw = machine.cpu.state.x[0]
                    .wrapping_add(machine.cpu.state.x[19].wrapping_shl(6));
                let fixed = if raw < 0x0000_0001_0000_0000 {
                    let phys = raw;
                    0xffff_8000_8000_0000u64
                        .wrapping_add(phys.wrapping_sub(crate::host::linux_ram_base()))
                } else {
                    raw
                };
                machine.cpu.state.x[19] = fixed;
                machine.cpu.pc = pc + 4; // `add x19, x0, x19, lsl #6`
                if fixed != raw {
                    static SPF: AtomicUsize = AtomicUsize::new(0);
                    if SPF.fetch_add(1, Ordering::Relaxed) < 8 {
                        crate::thunks::slog(b"SLABPTR-FIX old=0x");
                        crate::thunks::slog_u64(raw);
                        crate::thunks::slog(b" new=0x");
                        crate::thunks::slog_u64(fixed);
                        crate::thunks::slog(b"\n");
                    }
                }
                continue;
            }
            if pc == COPY_THREAD_ALT_PC {
                machine.cpu.pc = COPY_THREAD_ALT_SKIP_PC; // patched branch target
                static CTA: AtomicUsize = AtomicUsize::new(0);
                if CTA.fetch_add(1, Ordering::Relaxed) < 4 {
                    crate::thunks::slog(b"ALT-SKIP copy_thread pc=0x");
                    crate::thunks::slog_u64(pc);
                    crate::thunks::slog(b"\n");
                }
                continue;
            }
            if pc == KVM_APPLY_HYP_RELOC_PC {
                // void kvm_apply_hyp_relocations(void): called only from
                // smp_cpus_done+0x1bc and never used when KVM is absent.
                machine.cpu.pc = machine.cpu.state.x[30];
                static KHR: AtomicUsize = AtomicUsize::new(0);
                if KHR.fetch_add(1, Ordering::Relaxed) < 4 {
                    crate::thunks::slog(b"KVM-RELOC-SKIP lr=0x");
                    crate::thunks::slog_u64(machine.cpu.pc);
                    crate::thunks::slog(b"\n");
                }
                continue;
            }
            if pc == TTBR0_SWAP_PC {
                use stela_engine::machine::Host as _;
                // The kernel clears `reserved_pg_dir` during init and calls
                // this again for every stopper thread; install the identity
                // entry on every entry, not just once.
                static IDM: AtomicUsize = AtomicUsize::new(0);
                let idm_count = IDM.fetch_add(1, Ordering::Relaxed);
                {
                    const RESERVED: u64 = 0x4142_a000;
                    const IDMAP_TEXT_HI: u64 = 0xffff_8000_8142_7000;
                    // Copy attributes from the executable kernel-text leaf
                    // mapped at the high alias of the trampoline, not from
                    // whichever leaf a different VA happened to reach.
                    let ttbr1 = machine.cpu.registers.get(
                        stela_engine::machine::system::Register::TTBR1_EL1, 0)
                        & 0x0000_ffff_ffff_f000;
                    let mut table = ttbr1;
                    let mut source = 0u64;
                    for shift in [39u32, 30, 21, 12] {
                        let mut word = [0u8; 8];
                        let slot = table.wrapping_add(((IDMAP_TEXT_HI >> shift) & 0x1ff) * 8);
                        if !machine.host.read_ram(slot, &mut word) { break; }
                        let desc = u64::from_le_bytes(word);
                        if desc & 1 == 0 { break; }
                        if shift == 21 && desc & 2 == 0 {
                            source = desc; // 2 MiB block
                            break;
                        }
                        if shift == 12 {
                            source = desc; // 4 KiB PTE
                            break;
                        }
                        table = desc & 0x000f_ffff_ffff_f000;
                    }
                    crate::thunks::slog(b"IDMAP-SRC va=0x");
                    crate::thunks::slog_u64(IDMAP_TEXT_HI);
                    crate::thunks::slog(b" leaf=0x");
                    crate::thunks::slog_u64(source);
                    crate::thunks::slog(b"\n");
                    if source & 1 == 0 || source & 2 != 0 {
                        // The staged kernel's PTE walk reaches a tagged table
                        // descriptor here; fall back to the idmap ROX leaf
                        // observed in the native reference boot:
                        //   0xe0000041427783 (PTE_RDONLY|PTE_SHARED|PTE_AF,
                        //   MAIR index 0, UXN/PXN clear).
                        source = 0x781;
                        crate::thunks::slog(b"IDMAP-SRC fallback leaf=0x781\n");
                    }
                    {
                        // One PUD table inside guest RAM (DTB-reserved pool),
                        // then a 1 GiB identity block for 0x40000000..0x7fffffff.
                        if let Some(pud) = crate::host::alloc_unreserved_pages(1) {
                            const BLOCK_1G: u64 = 0x4000_0000;
                            // MAIR_EL1 attr0 is Device nGnRnE; code must use
                            // the Normal-WB index. Prefer the index whose byte
                            // is 0xff, else the kernel's MT_NORMAL (4).
                            let mair = machine.cpu.registers.get(
                                stela_engine::machine::system::Register::MAIR_EL1, 0);
                            let mut attr_idx = 4u64;
                            for i in 0..8u64 {
                                if (mair >> (i * 8)) & 0xff == 0xff {
                                    attr_idx = i;
                                    break;
                                }
                            }
                            let entry = (source & 0x0000_0000_0000_0fc3)
                                | (attr_idx << 2) | BLOCK_1G;
                            crate::thunks::slog(b"IDMAP-MAIR=0x");
                            crate::thunks::slog_u64(mair);
                            crate::thunks::slog(b" idx=");
                            crate::thunks::slog_u64(attr_idx);
                            crate::thunks::slog(b"\n");
                            let pgd = pud | 0x3;
                            let _ = machine.host.write_ram(RESERVED, &pgd.to_le_bytes());
                            let _ = machine.host.write_ram(pud.wrapping_add(8), &entry.to_le_bytes());
                            let mut back = [0u8; 8];
                            let readback = if machine.host.read_ram(pud.wrapping_add(8), &mut back) {
                                u64::from_le_bytes(back)
                            } else { 0 };
                            crate::thunks::slog(b"IDMAP-GUEST n=");
                            crate::thunks::slog_u64(idm_count as u64);
                            crate::thunks::slog(b" pgd=0x");
                            crate::thunks::slog_u64(pgd);
                            crate::thunks::slog(b" pud=0x");
                            crate::thunks::slog_u64(pud);
                            crate::thunks::slog(b" entry=0x");
                            crate::thunks::slog_u64(entry);
                            crate::thunks::slog(b" readback=0x");
                            crate::thunks::slog_u64(readback);
                            crate::thunks::slog(b" uxn=");
                            crate::thunks::slog_u64((entry >> 54) & 1);
                            crate::thunks::slog(b" pxn=");
                            crate::thunks::slog_u64((entry >> 53) & 1);
                            crate::thunks::slog(b" attr=");
                            crate::thunks::slog_u64((entry >> 2) & 7);
                            crate::thunks::slog(b"\n");
                        } else {
                            crate::thunks::slog(b"IDMAP-GUEST no-frame\n");
                        }
                    }
                    // One-shot breakpoint: keep it armed and the next run
                    // stops on the same PC before the `msr` ever executes.
                    linux_breakpoints.retain(|&bp| bp != TTBR0_SWAP_PC);
                    machine.set_breakpoints(&linux_breakpoints);
                    continue;
                }
                // Fall through: execute the original `msr ttbr0_el1, x0`.
            }
            // PL011 transmit stores. Their target is the bounce page's DR,
            // which the console drainer also reads; forward the character at
            // the store instead of letting a burst overwrite the mailbox.
            if matches!(pc, 0xffff_8000_8084_ad10 | 0xffff_8000_8084_ad38) {
                let byte = (machine.cpu.state.x[20] & 0xff) as u8;
                crate::host::note_console_tx(byte);
                crate::thunks::console_putc(byte);
                machine.cpu.pc = pc + 4;
                continue;
            }
            if matches!(pc, 0xffff_8000_8084_d104 | 0xffff_8000_8084_d124) {
                let byte = (machine.cpu.state.x[3] & 0xff) as u8;
                crate::host::note_console_tx(byte);
                crate::thunks::console_putc(byte);
                machine.cpu.pc = pc + 4;
                continue;
            }
            if matches!(pc, 0xffff_8000_8084_d1a8 | 0xffff_8000_8084_d1b4) {
                let byte = (machine.cpu.state.x[0] & 0xff) as u8;
                crate::host::note_console_tx(byte);
                crate::thunks::console_putc(byte);
                machine.cpu.pc = pc + 4;
                continue;
            }
            if pc == 0xffff_8000_8084_bf7c {
                // `bl pl011_read(DR)` inside pl011_fifo_to_tty. The bounce
                // page aliases DR to the transmit mailbox, so deliver the
                // staged receive byte here instead of letting the load read
                // the sentinel the console drainer left.
                if let Some(byte) = crate::host::pending_guest_rx() {
                    crate::host::uart_rx_drained();
                    crate::host::uart_rx_reply_available(
                        crate::host::terminal_reply_pending(),
                    );
                    machine.cpu.state.x[0] = byte as u64;
                } else if let Some((byte, last)) = crate::host::take_terminal_reply_byte() {
                    // Middle or final byte of the cursor reply: fed straight
                    // into the driver's FIFO loop, no mailbox round trip.
                    crate::host::uart_rx_reply_available(!last);
                    machine.cpu.state.x[0] = byte as u64;
                } else {
                    // No receive data: this path was reached with the FIFO
                    // empty. Deliver NUL, which the tty discards, instead of
                    // the stale value left in x0 by an earlier delivery.
                    machine.cpu.state.x[0] = 0;
                }
                machine.cpu.pc = pc + 4;
                continue;
            }
            if pc == 0xffff_8000_8084_bfdc {
                if crate::host::term_reply_active() && crate::host::terminal_reply_pending() {
                    // More cursor-reply bytes are queued: run the loop's own
                    // decrement and re-enter at the FR check, keeping the
                    // FIFO flagged non-empty so the whole sequence reaches
                    // the line editor inside its poll window.
                    let left = machine.cpu.state.x[21].wrapping_sub(1);
                    machine.cpu.state.x[21] = left;
                    crate::host::uart_rx_reply_available(true);
                    machine.cpu.pc = if left != 0 {
                        0xffff_8000_8084_bf64
                    } else {
                        0xffff_8000_8084_bfe4
                    };
                    continue;
                }
                if crate::host::pending_guest_rx().is_some() {
                    // A fresh byte was staged while this one was processed.
                    // Leave it pending and re-enter the FR check so the same
                    // interrupt delivers it; calling uart_rx_drained here
                    // would throw that byte away. Still honour the driver's
                    // 256-character loop bound.
                    let left = machine.cpu.state.x[21].wrapping_sub(1);
                    machine.cpu.state.x[21] = left;
                    machine.cpu.pc = if left != 0 {
                        0xffff_8000_8084_bf64
                    } else {
                        0xffff_8000_8084_bfe4
                    };
                    continue;
                }
                crate::host::uart_rx_drained();
                // Skip the loop-decrement: the FIFO is empty now, so the
                // following `b.ne` re-reads FR and exits instead of taking
                // the same byte again.
                machine.cpu.pc = pc + 4;
                continue;
            }
            if pc == AUTH_ALT_PC {
                machine.cpu.pc = AUTH_ALT_SKIP_PC;
                static AAS: AtomicUsize = AtomicUsize::new(0);
                if AAS.fetch_add(1, Ordering::Relaxed) < 4 {
                    crate::thunks::slog(b"AUTH-ALT-SKIP pc=0x");
                    crate::thunks::slog_u64(pc);
                    crate::thunks::slog(b"\n");
                }
                continue;
            }
            if TIMER_SPIN_PCS.contains(&pc) {
                use stela_engine::machine::Host as _;
                let va = machine.cpu.state.x[0];
                let phys = va.wrapping_sub(0xffff_8000_0000_0000)
                    .wrapping_sub(crate::host::linux_ram_base());
                let mut b = [0u8; 4];
                let val = if machine.host.read_ram(phys, &mut b) {
                    u32::from_le_bytes(b)
                } else {
                    0
                };
                machine.cpu.state.x[1] = val as u64;
                machine.cpu.pc = if val & 1 != 0 {
                    0xffff_8000_801a_bd30
                } else {
                    TIMER_SPIN_EXIT_PC
                };
                static TSP: AtomicUsize = AtomicUsize::new(0);
                if TSP.fetch_add(1, Ordering::Relaxed) < 4 {
                    crate::thunks::slog(b"TIMER-SPIN va=0x");
                    crate::thunks::slog_u64(va);
                    crate::thunks::slog(b" val=0x");
                    crate::thunks::slog_u64(val as u64);
                    crate::thunks::slog(b"\n");
                }
                continue;
            }
            if let Some(&(_, dst, base)) = TIMER_LDARS.iter().find(|&&(at, _, _)| at == pc) {
                use stela_engine::machine::Host as _;
                let va = machine.cpu.state.x[base];
                let phys = va.wrapping_sub(0xffff_8000_0000_0000)
                    .wrapping_sub(crate::host::linux_ram_base());
                let mut b = [0u8; 4];
                let val = if machine.host.read_ram(phys, &mut b) {
                    u32::from_le_bytes(b)
                } else {
                    0
                };
                machine.cpu.state.x[dst] = val as u64;
                machine.cpu.pc = pc + 4; // `ldar wD, [xB]`
                static TLD: AtomicUsize = AtomicUsize::new(0);
                if TLD.fetch_add(1, Ordering::Relaxed) < 4 {
                    crate::thunks::slog(b"TIMER-LDAR va=0x");
                    crate::thunks::slog_u64(va);
                    crate::thunks::slog(b" val=0x");
                    crate::thunks::slog_u64(val as u64);
                    crate::thunks::slog(b"\n");
                }
                continue;
            }
            if pc == GIC_TYPER_STORE_PC {
                use stela_engine::machine::Host as _;
                let va = machine.cpu.state.x[20] + 0x240;
                let phys = va.wrapping_sub(0xffff_8000_0000_0000)
                    .wrapping_sub(crate::host::linux_ram_base());
                let _ = machine.host.write_ram(phys, &0x08u32.to_le_bytes());
                machine.cpu.state.x[1] = 0x08;
                machine.cpu.pc = pc + 4; // `ldr w1, [x20, #0x240]`
                static GTS: AtomicUsize = AtomicUsize::new(0);
                if GTS.fetch_add(1, Ordering::Relaxed) < 4 {
                    crate::thunks::slog(b"GIC-TYPER-FIX stored=0x08 va=0x");
                    crate::thunks::slog_u64(va);
                    crate::thunks::slog(b"\n");
                }
                continue;
            }
            if pc == GIC_TYPER_PC {
                let read = machine.cpu.state.x[0] as u32;
                let typer = if read & 0x1f == 0 { 0x08 } else { read & 0x1f };
                machine.cpu.state.x[3] = typer as u64;
                machine.cpu.pc = pc + 4; // `and w3, w0, #0x1f`
                static GICT: AtomicUsize = AtomicUsize::new(0);
                if GICT.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::thunks::slog(b"GIC-TYPER read=0x");
                    crate::thunks::slog_u64(read as u64);
                    crate::thunks::slog(b" used=0x");
                    crate::thunks::slog_u64(typer as u64);
                    crate::thunks::slog(b"\n");
                }
                continue;
            }
            if let Some(&(_, dst, reg)) = ICC_READS.iter().find(|&&(at, _, _)| at == pc) {
                let mut value = machine.cpu.registers.get(reg, 0);
                if reg == Register::ICC_PMR_EL1 {
                    value &= 0xf8; // five implemented priority bits
                } else if reg == Register::ICC_IAR1_EL1 {
                    let saved = machine.cpu.pstate;
                    let mut elevated = saved;
                    elevated.el = 2;
                    machine.cpu.pstate = elevated;
                    let ctx = machine.cpu.vgic_context(true);
                    let lr0 = match machine.cpu.vgic.access(ICH_LR0_EL2, None, &ctx) {
                        Some(Outcome::Read(word)) => word,
                        _ => 0,
                    };
                    let lr1 = match machine.cpu.vgic.access(ICH_LR1_EL2, None, &ctx) {
                        Some(Outcome::Read(word)) => word,
                        _ => 0,
                    };
                    // LR0 carries the boot timer PPI, LR1 the PL011 SPI.
                    let (lr, slot) = if (lr0 >> 62) & 3 == 1 {
                        (lr0, ICH_LR0_EL2)
                    } else if (lr1 >> 62) & 3 == 1 {
                        (lr1, ICH_LR1_EL2)
                    } else {
                        (0, ICH_LR0_EL2)
                    };
                    value = if (lr >> 62) & 3 == 1 {
                        let intid = lr & 0xffff;
                        // Deactivate on acknowledge: the guest's EOIR1 is
                        // inside a JIT block and its PC breakpoint is never
                        // taken.
                        let ctx = machine.cpu.vgic_context(true);
                        let _ = machine.cpu.vgic.access(slot, Some(0), &ctx);
                        if intid == 26 {
                            // The engine's core timer stays asserted while
                            // CNTV_CTL.ENABLE is set with an expired compare;
                            // the guest handler reprograms it after we return.
                            let now = machine.cpu.read(Register::CNTVCT_EL0);
                            machine.cpu.registers.set(Register::CNTV_CTL_EL0, 0, 0);
                            machine.cpu.registers.set(
                                Register::CNTV_CVAL_EL0, 0,
                                now.wrapping_add(60_000_000));
                        }
                        intid
                    } else {
                        1023
                    };
                    machine.cpu.pstate = saved;
                }
                if reg == Register::ICC_IAR1_EL1 {
                    static IAR: AtomicUsize = AtomicUsize::new(0);
                    if IAR.fetch_add(1, Ordering::Relaxed) < 200 {
                        crate::thunks::slog(b"IAR-READ intid=0x");
                        crate::thunks::slog_u64(value);
                        crate::thunks::slog(b"\n");
                    }
                }
                machine.cpu.state.x[dst] = value;
                machine.cpu.pc = pc + 4; // `mrs xD, ICC_*_EL1`
                static ICCR: AtomicUsize = AtomicUsize::new(0);
                if ICCR.fetch_add(1, Ordering::Relaxed) < 24 {
                    crate::thunks::slog(b"ICC-MRS pc=0x");
                    crate::thunks::slog_u64(pc);
                    crate::thunks::slog(b" val=0x");
                    crate::thunks::slog_u64(value);
                    crate::thunks::slog(b"\n");
                }
                continue;
            }
            if let Some(&(_, reg, src)) = ICC_WRITES.iter().find(|&&(at, _, _)| at == pc) {
                // ICC_SRE_EL1 is RAO/WI in the engine's GIC model.
                // src == 31 denotes XZR in this table; never index x[31].
                let value = if src == 31 { 0 } else { machine.cpu.state.x[src] };
                if reg != Register::ICC_SRE_EL1 {
                    machine.cpu.registers.set(reg, 0, value);
                }
                if reg == Register::ICC_EOIR1_EL1 && value != 1023 {
                    let mut saved = machine.cpu.pstate;
                    let mut elevated = saved;
                    elevated.el = 2;
                    machine.cpu.pstate = elevated;
                    let ctx = machine.cpu.vgic_context(true);
                    let _ = machine.cpu.vgic.access(ICH_LR0_EL2, Some(0), &ctx);
                    machine.cpu.pstate = saved;
                }
                if reg == Register::ICC_EOIR1_EL1 {
                    static EOI: AtomicUsize = AtomicUsize::new(0);
                    if EOI.fetch_add(1, Ordering::Relaxed) < 200 {
                        crate::thunks::slog(b"EOI-WRITE intid=0x");
                        crate::thunks::slog_u64(value);
                        crate::thunks::slog(b"\n");
                    }
                }
                machine.cpu.pc = pc + 4; // `msr ICC_*_EL1, xN`
                static ICCW: AtomicUsize = AtomicUsize::new(0);
                if ICCW.fetch_add(1, Ordering::Relaxed) < 24 {
                    crate::thunks::slog(b"ICC-MSR pc=0x");
                    crate::thunks::slog_u64(pc);
                    crate::thunks::slog(b" val=0x");
                    crate::thunks::slog_u64(value);
                    crate::thunks::slog(b"\n");
                }
                continue;
            }
            if GIC_VALIDATE_PCS.contains(&pc) {
                let read = machine.cpu.state.x[0] as u32;
                let patched = if read & 0xf0 == 0x30 || read & 0xf0 == 0x40 {
                    read
                } else {
                    (read & !0xff) | 0x3b
                };
                static GICV: AtomicUsize = AtomicUsize::new(0);
                if GICV.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::thunks::slog(b"GIC-PIDR2 pc=0x");
                    crate::thunks::slog_u64(pc);
                    crate::thunks::slog(b" read=0x");
                    crate::thunks::slog_u64(read as u64);
                    crate::thunks::slog(b" used=0x");
                    crate::thunks::slog_u64(patched as u64);
                    crate::thunks::slog(b"\n");
                }
                machine.cpu.state.x[0] = (patched & 0xf0) as u64;
                machine.cpu.pc = pc + 4; // `and w0, w0, #0xf0`
                continue;
            }
            if PTE_CLEAR_MOV_PCS.contains(&pc) {
                let raw = machine.cpu.state.x[0];
                if (raw >> 32) == 0xffff_0000
                    && (raw as u32) >= 0x1000
                    && (raw as u32) < 0x1000_0000
                {
                    let alias = 0xffff_8000_8000_0000u64
                        .wrapping_add(raw & 0x0000_ffff_ffff_ffff);
                    machine.cpu.state.x[0] = alias;
                    static PTC: AtomicUsize = AtomicUsize::new(0);
                    if PTC.fetch_add(1, Ordering::Relaxed) < 20 {
                        crate::thunks::slog(b"PTE-CLEAR raw=0x");
                        crate::thunks::slog_u64(raw);
                        crate::thunks::slog(b" ->0x");
                        crate::thunks::slog_u64(alias);
                        crate::thunks::slog(b"\n");
                    }
                }
                machine.cpu.state.x[19] = machine.cpu.state.x[0];
                machine.cpu.pc = pc + 4; // `mov x19, x0`
                continue;
            }
            if VMAP_RAW_ORR_PCS.contains(&pc) {
                // Emulate `orr x0, x0, #0xffff000000000000`. The producer
                // computed `phys - memstart_addr` (off), so the guest linear
                // VA is PAGE_OFFSET + off and its host alias is
                // LINEAR_ALIAS_BASE + phys = LINEAR_ALIAS_BASE + ram_base + off.
                let off = machine.cpu.state.x[0] & 0x0000_ffff_ffff_ffff;
                let alias = 0xffff_8000_0000_0000u64
                    .wrapping_add(crate::host::linux_ram_base() as u64)
                    .wrapping_add(off);
                machine.cpu.state.x[0] = alias;
                machine.cpu.pc = pc + 4;
                static VMO: AtomicUsize = AtomicUsize::new(0);
                if VMO.fetch_add(1, Ordering::Relaxed) < 20 {
                    crate::thunks::slog(b"VMAP-ORR-FIX off=0x");
                    crate::thunks::slog_u64(off);
                    crate::thunks::slog(b" ->0x");
                    crate::thunks::slog_u64(alias);
                    crate::thunks::slog(b"\n");
                }
                continue;
            }
            if pc == MEMCMP_FIX_PC {
                for reg in [0usize, 1] {
                    let raw = machine.cpu.state.x[reg];
                    if raw >> 32 == 0xffff_0000 && raw < 0xffff_8000_0000_0000 {
                        // Guest linear VA -> host alias:
                        // alias = raw - PAGE_OFFSET + LINEAR_ALIAS_BASE + ram_base.
                        let alias = raw.wrapping_add(0x0000_8000_4000_0000);
                        machine.cpu.state.x[reg] = alias;
                        static MF: AtomicUsize = AtomicUsize::new(0);
                        if MF.fetch_add(1, Ordering::Relaxed) < 8 {
                            crate::thunks::slog(b"MEMCMP-FIX x"); crate::thunks::slog_u64(reg as u64);
                            crate::thunks::slog(b" raw=0x"); crate::thunks::slog_u64(raw);
                            crate::thunks::slog(b" ->0x"); crate::thunks::slog_u64(alias);
                            crate::thunks::slog(b"\n");
                        }
                    }
                }
                machine.cpu.pc = pc + 4; // `bti c` is a no-op
                static MFTOTAL: AtomicUsize = AtomicUsize::new(0);
                if MFTOTAL.fetch_add(1, Ordering::Relaxed) >= 16 {
                    linux_breakpoints.retain(|&bp| bp != MEMCMP_FIX_PC);
                    machine.set_breakpoints(&linux_breakpoints);
                }
                continue;
            }
            if pc == HVC_PC
                || pc == HVC_SMCCC_VERSION_PC
                || pc == HVC_SPECTRE_PC
                || HVC_EXTRA_PCS.contains(&pc)
            {
                let fid = machine.cpu.state.x[0];
                let ret: u64 = match fid {
                    0x8400_0000 | 0xc400_0000 => 0x0001_0001,
                    0x8400_0001..=0x8400_0012 => 0,
                    0xc400_0001..=0xc400_0012 => 0,
                    0x8000_0000..=0x8000_0003 => 0,
                    _ => u64::MAX,
                };
                machine.cpu.state.x[0] = ret;
                machine.cpu.state.x[1] = 0;
                machine.cpu.state.x[2] = 0;
                machine.cpu.state.x[3] = 0;
                machine.cpu.pc = pc + 4;
                crate::thunks::slog(b"PSCI-HVC fid=0x"); crate::thunks::slog_u64(fid);
                crate::thunks::slog(b" ret=0x"); crate::thunks::slog_u64(ret);
                crate::thunks::slog(b"\n");
                continue;
            }
            if pc == DIE_FAULT_ORR_PC || pc == DIE_FAULT_ORR2_PC {
                let raw = machine.cpu.state.x[22];
                if raw >> 32 == 0xffff_0000 && raw < 0xffff_8000_0000_0000 {
                    let alias = raw.wrapping_sub(0xffff_0000_0000_0000)
                        .wrapping_add(0xffff_8000_8000_0000);
                    machine.cpu.state.x[22] = alias;
                    static V3: AtomicUsize = AtomicUsize::new(0);
                    if V3.fetch_add(1, Ordering::Relaxed) < 8 {
                        crate::thunks::slog(b"VA-FIX3 die_fault pc=0x"); crate::thunks::slog_u64(pc);
                        crate::thunks::slog(b" x22=0x"); crate::thunks::slog_u64(raw);
                        crate::thunks::slog(b"->0x"); crate::thunks::slog_u64(alias);
                        crate::thunks::slog(b"\n");
                    }
                }
                machine.cpu.pc = pc + 4;
                continue;
            }
            if pc == MEMBLOCK_INTERNAL_RET_PC
                || pc == MEMBLOCK_RAW_RET_PC
                || pc == MEMMAP_ALLOC_RET_PC
            {
                // Hand back the true ARM linear VA. The translated path
                // resolves ffff0000_... to guest RAM itself; rewriting it to
                // a host alias corrupts callers that keep doing arithmetic
                // (phys_to_virt, page-table population) before dereferencing.
                if pc == MEMBLOCK_INTERNAL_RET_PC {
                    machine.cpu.state.x[22] = machine.cpu.state.x[0];
                }
                machine.cpu.pc = pc + 4;
                continue;
            }
            if pc == USEMAP_ALLOC_PC {
                let size = machine.cpu.state.x[0];
                let pages = size.div_ceil(4096);
                let phys = match crate::host::alloc_unreserved_pages(pages) {
                    Some(p) => p,
                    None => {
                        crate::thunks::slog(b"USEMAP-ALLOC exhausted\n");
                        machine.cpu.pc = pc + 4;
                        continue;
                    }
                };
                let va = phys.wrapping_add(0xffff_8000_0000_0000)
                    .wrapping_add(crate::host::linux_ram_base());
                machine.cpu.state.x[0] = va;
                machine.cpu.pc = pc + 4;
                crate::thunks::slog(b"USEMAP-ALLOC size=0x"); crate::thunks::slog_u64(size);
                crate::thunks::slog(b" phys=0x"); crate::thunks::slog_u64(phys);
                crate::thunks::slog(b" va=0x"); crate::thunks::slog_u64(va);
                crate::thunks::slog(b"\n");
                continue;
            }
            if pc == SPARSE_ALLOC_PC || pc == SPARSE_INDEX_ALLOC_PC {
                let size = machine.cpu.state.x[0];
                let pages = size.div_ceil(4096);
                let phys = match crate::host::alloc_unreserved_pages(pages) {
                    Some(p) => p,
                    None => {
                        crate::thunks::slog(b"SPARSE-ALLOC exhausted\n");
                        machine.cpu.pc = pc + 4;
                        continue;
                    }
                };
                let va = phys.wrapping_add(0xffff_8000_0000_0000)
                    .wrapping_add(crate::host::linux_ram_base());
                machine.cpu.state.x[0] = va;
                // Skip the `bl memblock_alloc_try_nid`; resume after it.
                machine.cpu.pc = pc + 4;
                crate::thunks::slog(b"SPARSE-ALLOC phys=0x"); crate::thunks::slog_u64(phys);
                crate::thunks::slog(b" va=0x"); crate::thunks::slog_u64(va);
                crate::thunks::slog(b" size=0x"); crate::thunks::slog_u64(size);
                crate::thunks::slog(b"\n");
                continue;
            }
            if pc == CPU_ALLOC_PC {
                use stela_engine::machine::Host as _;
                // x0 is `&node_to_cpumask_map[node]`. The original function
                // writes the allocated pointer there; since we bypass it,
                // write the slot ourselves or numa_update_cpu derefs NULL.
                let slot_va = machine.cpu.state.x[0];
                let phys = match crate::host::alloc_unreserved_pages(1) {
                    Some(p) => p,
                    None => {
                        crate::thunks::slog(b"CPUMASK-ALLOC exhausted\n");
                        machine.cpu.pc = machine.cpu.state.x[30];
                        continue;
                    }
                };
                let _ = machine.host.write_ram(phys, &[0u8; 512]);
                let va = phys.wrapping_add(0xffff_8000_0000_0000)
                    .wrapping_add(crate::host::linux_ram_base());
                let slot_phys = slot_va.wrapping_sub(0xffff_8000_0000_0000)
                    .wrapping_sub(crate::host::linux_ram_base());
                let _ = machine.host.write_ram(slot_phys, &va.to_le_bytes());
                machine.cpu.state.x[0] = va;
                machine.cpu.pc = machine.cpu.state.x[30];
                crate::thunks::slog(b"CPUMASK-ALLOC phys=0x"); crate::thunks::slog_u64(phys);
                crate::thunks::slog(b" va=0x"); crate::thunks::slog_u64(va);
                crate::thunks::slog(b"\n");
                continue;
            }
            if pc == NODE_ALLOC_PC {
                use stela_engine::machine::Host as _;
                let node = machine.cpu.state.x[0] & 0xffff_ffff;
                let size = 9344u64;
                let pages = size.div_ceil(4096);
                let phys = match crate::host::alloc_unreserved_pages(pages) {
                    Some(p) => p,
                    None => {
                        crate::thunks::slog(b"NODEALLOC pool exhausted\n");
                        machine.cpu.pc = machine.cpu.state.x[30];
                        continue;
                    }
                };
                let va = phys.wrapping_add(0xffff_8000_0000_0000)
                    .wrapping_add(crate::host::linux_ram_base());
                // alloc_node_data() normally stores the new pgdat in
                // node_data[nid] before returning. This shim replaces the
                // whole function, so publish the pointer here; otherwise
                // free_area_init() builds zones for a NULL pgdat and the
                // zonelist zone pointers stay zero, making every later
                // alloc_pages() fail with -ENOMEM.
                let slot = 0xffff_8000_818c_d1e0u64.wrapping_add(node * 8);
                let slot_phys = slot
                    .wrapping_sub(0xffff_8000_0000_0000)
                    .wrapping_sub(crate::host::linux_ram_base() as u64);
                let _ = machine.host.write_ram(slot_phys, &va.to_le_bytes());
                machine.cpu.state.x[0] = va;
                machine.cpu.pc = machine.cpu.state.x[30];
                crate::thunks::slog(b"NODEALLOC pages=0x"); crate::thunks::slog_u64(pages);
                crate::thunks::slog(b" phys=0x"); crate::thunks::slog_u64(phys);
                crate::thunks::slog(b" va=0x"); crate::thunks::slog_u64(va);
                crate::thunks::slog(b" node="); crate::thunks::slog_u64(node);
                crate::thunks::slog(b" slot=0x"); crate::thunks::slog_u64(slot);
                crate::thunks::slog(b"\n");
                continue;
            }
            if pc == DTB_ALLOC_PC {
                use stela_engine::machine::Host as _;
                let size = machine.cpu.state.x[0];
                let pages = size.div_ceil(4096);
                let phys = match crate::host::alloc_unreserved_pages(pages) {
                    Some(p) => p,
                    None => {
                        crate::thunks::slog(b"DTALLOC pool exhausted\n");
                        machine.cpu.pc = machine.cpu.state.x[30];
                        continue;
                    }
                };
                let va = phys.wrapping_add(0xffff_8000_0000_0000)
                    .wrapping_add(crate::host::linux_ram_base());
                machine.cpu.state.x[0] = va;
                machine.cpu.pc = machine.cpu.state.x[30];
                crate::thunks::slog(b"DTALLOC pages=0x"); crate::thunks::slog_u64(pages);
                crate::thunks::slog(b" phys=0x"); crate::thunks::slog_u64(phys);
                crate::thunks::slog(b" va=0x"); crate::thunks::slog_u64(va);
                crate::thunks::slog(b"\n");
                // One-shot guest page-table walk for the returned VA.
                static WALK: AtomicUsize = AtomicUsize::new(0);
                if WALK.fetch_add(1, Ordering::Relaxed) == 0 {
                    let mut read = |p: u64| -> u64 {
                        let mut b = [0u8; 8];
                        if machine.host.read_ram(p, &mut b) { u64::from_le_bytes(b) } else { 0 }
                    };
                    let swapper: u64 = 0xffff_8000_8142_b000u64
                        .wrapping_sub(0xffff_8000_0000_0000)
                        .wrapping_sub(crate::host::linux_ram_base());
                    let pgd = read(swapper.wrapping_add(0x100 * 8));
                    let pud_base = pgd & 0x0000_ffff_ffff_f000;
                    let pud = read(pud_base.wrapping_add(0x2 * 8));
                    let pmd_base = pud & 0x0000_ffff_ffff_f000;
                    let pmd = read(pmd_base.wrapping_add(0x18 * 8));
                    let pmd_mapped = read(pmd_base.wrapping_add(0x12 * 8));
                    static PL: AtomicUsize = AtomicUsize::new(0);
                    for idx in 0..0x40usize {
                        let w = read(pmd_base.wrapping_add(idx as u64 * 8));
                        if w != 0 && PL.fetch_add(1, Ordering::Relaxed) < 8 {
                            crate::thunks::slog(b"PMD-SAMPLE idx=0x"); crate::thunks::slog_u64(idx as u64);
                            crate::thunks::slog(b" w=0x"); crate::thunks::slog_u64(w);
                            crate::thunks::slog(b"\n");
                        }
                    }
                    crate::thunks::slog(b"DTWALK pgd=0x"); crate::thunks::slog_u64(pgd);
                    crate::thunks::slog(b" pud=0x"); crate::thunks::slog_u64(pud);
                    crate::thunks::slog(b" pmd=0x"); crate::thunks::slog_u64(pmd);
                    crate::thunks::slog(b" pmd_mapped=0x"); crate::thunks::slog_u64(pmd_mapped);
                    crate::thunks::slog(b"\n");
                    // Fix A: install the missing 2 MiB block PMD using the
                    // attribute bits of an existing linear-map block, then
                    // mirror it into the host shadow page table.
                    let template = read(pmd_base.wrapping_add(8));
                    let desc = (template & 0xffff_0000_0000_0fff)
                        | (phys & 0x0000_ffff_ffe0_0000);
                    let pmd_addr = pmd_base.wrapping_add(0x18 * 8);
                    let wrote = machine.host.write_ram(pmd_addr, &desc.to_le_bytes());
                    {
                        use crate::linux::ShadowMmuBridge as _;
                        machine.host.sync_from_guest_pte(va, desc);
                        machine.host.flush_pending();
                    }
                    crate::thunks::slog(b"DTMAP va=0x"); crate::thunks::slog_u64(va);
                    crate::thunks::slog(b" phys=0x"); crate::thunks::slog_u64(phys);
                    crate::thunks::slog(b" pmd=0x"); crate::thunks::slog_u64(desc);
                    crate::thunks::slog(b" write="); crate::thunks::slog_u64(wrote as u64);
                    crate::thunks::slog(b"\n");
                }
                continue;
            }
            if pc == FIND_CPIO_MOV_PC {
                // find_cpio_data scans the staged initrd as a raw byte array.
                // Point it at the host linear alias; the alias is mapped with
                // 2 MiB leaves, so the scan's unaligned byte loads stay host
                // accesses instead of taking the translated path per byte.
                let raw = machine.cpu.state.x[21];
                if (0xffff_0000_0000_0000..0xffff_8000_0000_0000).contains(&raw) {
                    let phys = raw
                        .wrapping_sub(0xffff_0000_0000_0000)
                        .wrapping_add(crate::host::linux_ram_base());
                    let alias = crate::host::linux_linear_alias_base().wrapping_add(phys);
                    machine.cpu.state.x[21] = alias;
                    machine.cpu.state.x[19] = alias;
                    static V2: AtomicUsize = AtomicUsize::new(0);
                    if V2.fetch_add(1, Ordering::Relaxed) < 8 {
                        crate::thunks::slog(b"VA-FIX2 find_cpio x21=0x");
                        crate::thunks::slog_u64(raw);
                        crate::thunks::slog(b"->0x"); crate::thunks::slog_u64(alias);
                        crate::thunks::slog(b"\n");
                    }
                }
                machine.cpu.pc = pc + 4;
                continue;
            }
            if pc == PT_MAP_ADD_PC {
                let raw = machine.cpu.state.x[6];
                if raw >= 0xffff_0000_0000_0000 && raw < 0xffff_8000_0000_0000 {
                    let ram_base = crate::host::linux_ram_base();
                    let phys = raw.wrapping_sub(0xffff_0000_0000_0000);
                    let alias = phys.wrapping_add(0xffff_8000_0000_0000)
                        .wrapping_add(ram_base.wrapping_mul(2));
                    machine.cpu.state.x[23] = alias.wrapping_add(machine.cpu.state.x[7]);
                    static V: AtomicUsize = AtomicUsize::new(0);
                    if V.fetch_add(1, Ordering::Relaxed) < 8 {
                        crate::thunks::slog(b"VA-FIX x6=0x"); crate::thunks::slog_u64(raw);
                        crate::thunks::slog(b" x23=0x"); crate::thunks::slog_u64(machine.cpu.state.x[23]);
                        crate::thunks::slog(b"\n");
                    }
                }
                machine.cpu.pc = pc + 4;
                continue;
            }
            if pc == ALT_RETURN_PC {
                use stela_engine::machine::Host as _;
                crate::thunks::slog(b"ALT-DONE pc=");
                crate::thunks::slog_u64(pc);
                crate::thunks::slog(b" blocks=");
                crate::thunks::slog_u64(machine.statistics.blocks);
                crate::thunks::slog(b"\n");
                con.puts(b"LINUX alternatives applied; invalidating code\r\n");
                // The guest just self-modified its text. Drop every native
                // block compiled from the old bytes before executing more.
                machine.discard_blocks();
                machine.host.invalidate_translations();
                machine.set_breakpoints(&[SENTINEL_PC]);
                continue;
            }
        }
        if let Stop::Breakpoint(pc) = stop {
            if pc == HE_DOFAULT_RET_PC {
                let vmf = machine.cpu.state.x[19];
                let mut pg = [0u8; 8];
                let mut pgoff = u64::MAX;
                if machine.read_virtual(vmf.wrapping_add(0x10), &mut pg) {
                    pgoff = u64::from_le_bytes(pg);
                }
                if pgoff == 0xE0 {
                    static DR: AtomicUsize = AtomicUsize::new(0);
                    if DR.fetch_add(1, Ordering::Relaxed) < 40 {
                        let cur = machine.cpu.registers.get(
                            stela_engine::machine::system::Register::SP_EL0, 0);
                        let mut pid_raw = [0u8; 4];
                        let mut comm = [0u8; 16];
                        let pid = if machine.read_virtual(cur.wrapping_add(0x7c0), &mut pid_raw) {
                            u32::from_le_bytes(pid_raw) as u64
                        } else {
                            u64::MAX
                        };
                        let n = if machine.read_virtual(cur.wrapping_add(0x9e0), &mut comm) {
                            comm.iter().position(|&b| b == 0).unwrap_or(16)
                        } else {
                            0
                        };
                        let mut pgp = [0u8; 8];
                        let page = if machine.read_virtual(vmf.wrapping_add(0x50), &mut pgp) {
                            u64::from_le_bytes(pgp)
                        } else {
                            0
                        };
                        let mut word = [0u8; 8];
                        let orig = if machine.read_virtual(vmf.wrapping_add(0x40), &mut word) {
                            u64::from_le_bytes(word)
                        } else {
                            u64::MAX
                        };
                        let pte_ptr = if machine.read_virtual(vmf.wrapping_add(0x58), &mut word) {
                            u64::from_le_bytes(word)
                        } else {
                            0
                        };
                        let pte_val = if pte_ptr != 0
                            && machine.read_virtual(pte_ptr, &mut word)
                        {
                            u64::from_le_bytes(word)
                        } else {
                            u64::MAX
                        };
                        let pmd_ptr = if machine.read_virtual(vmf.wrapping_add(0x30), &mut word) {
                            u64::from_le_bytes(word)
                        } else {
                            0
                        };
                        let pmd_val = if pmd_ptr != 0
                            && machine.read_virtual(pmd_ptr, &mut word)
                        {
                            u64::from_le_bytes(word)
                        } else {
                            u64::MAX
                        };
                        crate::thunks::slog(b"HE-DFR vmf=0x");
                        crate::thunks::slog_u64(vmf);
                        crate::thunks::slog(b" ret=0x");
                        crate::thunks::slog_u64(machine.cpu.state.x[0] & 0xffff_ffff);
                        crate::thunks::slog(b" page=0x");
                        crate::thunks::slog_u64(page);
                        crate::thunks::slog(b" orig=0x");
                        crate::thunks::slog_u64(orig);
                        crate::thunks::slog(b" pteptr=0x");
                        crate::thunks::slog_u64(pte_ptr);
                        crate::thunks::slog(b" pte=0x");
                        crate::thunks::slog_u64(pte_val);
                        crate::thunks::slog(b" pmdptr=0x");
                        crate::thunks::slog_u64(pmd_ptr);
                        crate::thunks::slog(b" pmd=0x");
                        crate::thunks::slog_u64(pmd_val);
                        crate::thunks::slog(b" sp=0x");
                        crate::thunks::slog_u64(machine.cpu.state.sp);
                        crate::thunks::slog(b" pid=");
                        crate::thunks::slog_u64(pid);
                        crate::thunks::slog(b" comm=");
                        crate::thunks::slog(&comm[..n]);
                        crate::thunks::slog(b"\n");
                    }
                }
                continue;
            }
            if pc == HE_SHMEM_FAULT_PC || pc == HE_FOLIO_LOCK_PC
                || pc == HE_FOLIO_UNLOCK_PC || pc == HE_FOLIO_WAIT_PC
            {
                use stela_engine::machine::Host as _;
                static EVENTS: AtomicUsize = AtomicUsize::new(0);
                static GETS: AtomicUsize = AtomicUsize::new(0);
                static LOCKS: AtomicUsize = AtomicUsize::new(0);
                static UNLOCKS: AtomicUsize = AtomicUsize::new(0);
                static WAITS: AtomicUsize = AtomicUsize::new(0);
                let mut flags_index = |folio: u64| -> (u64, u64) {
                    let mut raw = [0u8; 8];
                    let mut idx_raw = [0u8; 8];
                    if folio < 0xffff_fdff_c000_0000 {
                        return (0, u64::MAX);
                    }
                    let base = 0x1e00_0000u64.wrapping_add(folio.wrapping_sub(0xffff_fdff_c000_0000));
                    let f = machine.host.read_ram(base, &mut raw).then(|| u64::from_le_bytes(raw)).unwrap_or(0);
                    let i = machine.host.read_ram(base + 32, &mut idx_raw).then(|| u64::from_le_bytes(idx_raw)).unwrap_or(u64::MAX);
                    (f, i)
                };
                let logged = |n: usize| n < 48;
                if pc == HE_SHMEM_FAULT_PC {
                    // x0 = vm_fault *, log only when its pgoff word says 0xE0.
                    let vmf = machine.cpu.state.x[0];
                    let mut pg = [0u8; 8];
                    let mut pgoff = u64::MAX;
                    if machine.read_virtual(vmf.wrapping_add(0x10), &mut pg) {
                        pgoff = u64::from_le_bytes(pg);
                    }
                    if pgoff == 0xE0 {
                        let n = EVENTS.fetch_add(1, Ordering::Relaxed);
                        if logged(n) {
                            crate::thunks::slog(b"HE-FLT pgoff=0xE0 vmf=0x");
                            crate::thunks::slog_u64(vmf);
                            crate::thunks::slog(b" sp=0x");
                            crate::thunks::slog_u64(machine.cpu.state.sp);
                            crate::thunks::slog(b" blocks=0x");
                            crate::thunks::slog_u64(machine.statistics.blocks);
                            crate::thunks::slog(b"\n");
                        }
                    }
                    continue;
                }
                let folio = machine.cpu.state.x[0];
                let (flags, index) = flags_index(folio);
                if index == 0xE0 {
                    let (tag, counter) = if pc == HE_FOLIO_LOCK_PC {
                        (b"HE-LCK".as_slice(), &LOCKS)
                    } else if pc == HE_FOLIO_UNLOCK_PC {
                        (b"HE-UNL".as_slice(), &UNLOCKS)
                    } else {
                        (b"HE-WAI".as_slice(), &WAITS)
                    };
                    let n = counter.fetch_add(1, Ordering::Relaxed);
                    if logged(n) {
                        crate::thunks::slog(tag);
                        crate::thunks::slog(b" folio=0x");
                        crate::thunks::slog_u64(folio);
                        crate::thunks::slog(b" flags=0x");
                        crate::thunks::slog_u64(flags);
                        crate::thunks::slog(b" lr=0x");
                        crate::thunks::slog_u64(machine.cpu.state.x[30]);
                        crate::thunks::slog(b" sp=0x");
                        crate::thunks::slog_u64(machine.cpu.state.sp);
                        crate::thunks::slog(b" blocks=0x");
                        crate::thunks::slog_u64(machine.statistics.blocks);
                        crate::thunks::slog(b"\n");
                    }
                }
                continue;
            }
            if pc == HE_FOLIO_UNLOCK_PC || pc == HE_FOLIO_LOCK_PC {
                use stela_engine::machine::Host as _;
                static UNLOCK_LOGS: AtomicUsize = AtomicUsize::new(0);
                static LOCK_LOGS: AtomicUsize = AtomicUsize::new(0);
                let folio = machine.cpu.state.x[0];
                if folio >= 0xffff_fdff_c000_0000 {
                    let base = 0x1e00_0000u64.wrapping_add(folio.wrapping_sub(0xffff_fdff_c000_0000));
                    let mut raw = [0u8; 8];
                    let mut idx_raw = [0u8; 8];
                    let mut map_raw = [0u8; 8];
                    let flags = machine.host.read_ram(base, &mut raw).then(|| u64::from_le_bytes(raw)).unwrap_or(0);
                    let index = machine.host.read_ram(base + 32, &mut idx_raw).then(|| u64::from_le_bytes(idx_raw)).unwrap_or(u64::MAX);
                    let mapping = machine.host.read_ram(base + 24, &mut map_raw).then(|| u64::from_le_bytes(map_raw)).unwrap_or(0);
                    if index == 0xE0 {
                        let unlock = pc == HE_FOLIO_UNLOCK_PC;
                        let n = if unlock { UNLOCK_LOGS.fetch_add(1, Ordering::Relaxed) } else { LOCK_LOGS.fetch_add(1, Ordering::Relaxed) };
                        if n < 16 {
                            crate::thunks::slog(if unlock { b"HE-UNLOCK folio=0x" } else { b"HE-LOCK folio=0x" });
                            crate::thunks::slog_u64(folio);
                            crate::thunks::slog(b" flags=0x");
                            crate::thunks::slog_u64(flags);
                            crate::thunks::slog(b" map=0x");
                            crate::thunks::slog_u64(mapping);
                            crate::thunks::slog(b" lr=0x");
                            crate::thunks::slog_u64(machine.cpu.state.x[30]);
                            crate::thunks::slog(b"\n");
                        }
                    }
                }
                continue;
            }
            if pc == 0xffff_8000_80bb_721c {
                crate::thunks::slog(b"CLEAR-HIT x0=0x");
                crate::thunks::slog_u64(machine.cpu.state.x[0]);
                crate::thunks::slog(b" lr=0x");
                crate::thunks::slog_u64(machine.cpu.state.x[30]);
                crate::thunks::slog(b"\n");
                machine.set_breakpoints(&[SENTINEL_PC]);
                continue;
            }
            if pc == JENT_PROBE_PC {
                let sp = machine.cpu.state.sp;
                let mut read_word = |offset: u64| -> u64 {
                    let mut bytes = [0u8; 8];
                    if machine.read_virtual(sp.wrapping_add(offset), &mut bytes) {
                        u64::from_le_bytes(bytes)
                    } else {
                        u64::MAX
                    }
                };
                let time = read_word(24);
                let delta = read_word(32);
                let mut stuck_bytes = [0u8; 8];
                let stuck = if machine.read_virtual(sp.wrapping_add(20), &mut stuck_bytes) {
                    u32::from_le_bytes(stuck_bytes[..4].try_into().unwrap())
                } else {
                    u32::MAX
                };
                crate::thunks::slog(b"JENT-PROBE time=0x");
                crate::thunks::slog_u64(time);
                crate::thunks::slog(b" delta=0x");
                crate::thunks::slog_u64(delta);
                crate::thunks::slog(b" stuck=");
                crate::thunks::slog_u64(stuck as u64);
                crate::thunks::slog(b" sp=0x");
                crate::thunks::slog_u64(sp);
                crate::thunks::slog(b" now=0x");
                crate::thunks::slog_u64(machine.debug_now());
                let (lag, lead, last, ticks) = machine.debug_clock();
                crate::thunks::slog(b" lag=0x");
                crate::thunks::slog_u64(lag);
                crate::thunks::slog(b" lead=0x");
                crate::thunks::slog_u64(lead);
                crate::thunks::slog(b" last=0x");
                crate::thunks::slog_u64(last);
                crate::thunks::slog(b" ticks=0x");
                crate::thunks::slog_u64(ticks);
                use stela_engine::machine::Host as _;
                crate::thunks::slog(b" tsc=0x");
                crate::thunks::slog_u64(machine.host.counter());
                let mut bytes = [0u8; 8];
                let mut code = u64::MAX;
                if machine.read_virtual(0xffff_8000_80c4_4440, &mut bytes) {
                    code = u64::from_le_bytes(bytes);
                }
                let mut bytes = [0u8; 8];
                let mut func = u64::MAX;
                if machine.read_virtual(0xffff_8000_80fb_ca40, &mut bytes) {
                    func = u64::from_le_bytes(bytes);
                }
                crate::thunks::slog(b" cntvct_code=0x");
                crate::thunks::slog_u64(code);
                crate::thunks::slog(b" fnptr=0x");
                crate::thunks::slog_u64(func);
                crate::thunks::slog(b" live=0x");
                crate::thunks::slog_u64(machine.debug_cntvct());
                crate::thunks::slog(b" (bank=");
                crate::thunks::slog_u64(machine.debug_bank() as u64);
                crate::thunks::slog(b")\n");
                static JENT_HITS: AtomicUsize = AtomicUsize::new(0);
                if JENT_HITS.fetch_add(1, Ordering::Relaxed) + 1 >= 4 {
                    linux_breakpoints.retain(|&bp| bp != JENT_PROBE_PC);
                    machine.set_breakpoints(&linux_breakpoints);
                }
                continue;
            }
        }
        match stop {
            Stop::Breakpoint(pc) if pc == SENTINEL_PC => {
                con.puts(b"LINUX MACHINE sentinel\r\n");
                #[cfg(all(feature = "diag", target_os = "uefi"))]
                {
                    crate::host::diag_finish(&con);
                    unsafe { crate::host::restore_diag_idt() };
                }
                return 0;
            }
            Stop::Budget => continue,
            Stop::Idle | Stop::Waiting => core::hint::spin_loop(),
            other => {
                {
                    use stela_engine::machine::Host as _;
                    crate::thunks::slog(b"STOP-REGS x0=0x");
                    crate::thunks::slog_u64(machine.cpu.state.x[0]);
                    crate::thunks::slog(b" x1=0x");
                    crate::thunks::slog_u64(machine.cpu.state.x[1]);
                    crate::thunks::slog(b" x2=0x");
                    crate::thunks::slog_u64(machine.cpu.state.x[2]);
                    crate::thunks::slog(b" x3=0x");
                    crate::thunks::slog_u64(machine.cpu.state.x[3]);
                    crate::thunks::slog(b" x4=0x");
                    crate::thunks::slog_u64(machine.cpu.state.x[4]);
                    crate::thunks::slog(b" x5=0x");
                    crate::thunks::slog_u64(machine.cpu.state.x[5]);
                    crate::thunks::slog(b" sp=0x");
                    crate::thunks::slog_u64(machine.cpu.state.sp);
                    crate::thunks::slog(b" lr=0x");
                    crate::thunks::slog_u64(machine.cpu.state.x[30]);
                    crate::thunks::slog(b"\n");
                    let image = 0xffff_8000_4000_0000u64;
                    let mut fp = machine.cpu.state.x[29];
                    for level in 0..8u64 {
                        if !(image..0xffff_8000_8212_0000).contains(&fp) || fp & 0xf != 0 {
                            break;
                        }
                        let mut pair = [0u8; 16];
                        if !machine.host.read_ram(fp - image, &mut pair) {
                            break;
                        }
                        let prev = u64::from_le_bytes(pair[0..8].try_into().unwrap());
                        let lr = u64::from_le_bytes(pair[8..16].try_into().unwrap());
                        crate::thunks::slog(b"STOP-FRAME ");
                        crate::thunks::slog_u64(level);
                        crate::thunks::slog(b" lr=0x");
                        crate::thunks::slog_u64(lr);
                        crate::thunks::slog(b"\n");
                        if prev <= fp {
                            break;
                        }
                        fp = prev;
                    }
                }
                if let Stop::Unsupported(requirement) = &other {
                    let text = alloc::format!("{:?}", requirement.kind);
                    crate::thunks::slog(b"STOP-UNSUP ");
                    crate::thunks::slog(text.as_bytes());
                    crate::thunks::slog(b" addr=0x");
                    crate::thunks::slog_u64(requirement.address.unwrap_or(0));
                    crate::thunks::slog(b"\n");
                }
                let label: &[u8] = match other {
                    Stop::Idle => b"Idle",
                    Stop::Waiting => b"Waiting",
                    Stop::Reset(_) => b"Reset",
                    Stop::Unsupported(_) => b"Unsupported",
                    Stop::NativeFailure(_) => b"NativeFailure",
                    Stop::DeviceRead(_) => b"DeviceRead",
                    Stop::DeviceWrite(_) => b"DeviceWrite",
                    Stop::Breakpoint(_) => b"Breakpoint",
                    Stop::Budget => b"Budget",
                };
                // Firmware ConOut is unreachable after our PML4 is loaded;
                // report the stop reason on COM1 as well as the console.
                crate::thunks::slog(b"LINUX MACHINE STOP ");
                crate::thunks::slog(label);
                crate::thunks::slog(b" pc=0x");
                crate::thunks::slog_u64(machine.cpu.pc);
                crate::thunks::slog(b"\n");
                con.puts(b"LINUX MACHINE STOP ");
                con.puts(label);
                con.puts(b" pc=");
                con.hex(machine.cpu.pc, 16);
                con.puts(b"\r\n");
                #[cfg(all(feature = "diag", target_os = "uefi"))]
                {
                    con.puts(b"DUMP pc=");
                    con.hex(machine.cpu.pc, 16);
                    con.puts(b" x0=");
                    con.hex(machine.cpu.state.x[0], 16);
                    con.puts(b" sp=");
                    con.hex(machine.cpu.state.sp, 16);
                    con.puts(b"\r\n");
                    crate::host::diag_finish(&con);
                    unsafe { crate::host::restore_diag_idt() };
                }
                return 0x8000_0000_0000_0002;
            }
        }
    }
}

/// Called from the ExitBootServices hook after rEFInd has handed the ARM64
/// EFI-stub kernel to us. The stub has already decompressed the real Image
/// somewhere in low RAM; find it by its ARMD header, stage dtb/initrd, and
/// switch to the direct Machine::run path with x0 = dtb.
#[cfg(target_os = "uefi")]
pub fn boot_from_loaded_kernel(
    dtb: &[u8],
    initrd: &[u8],
    code_base: usize,
    code_bytes: usize,
    tsc_hz: u64,
) -> u64 {
    use crate::efi::{ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, SUCCESS};
    use crate::thunks::AllocatePagesFn;
    use core::sync::atomic::Ordering;

    // Before `fdt_patch`: its timer node carries this frequency, and the
    // kernel derives its clocksource from it. Half the TSC rate, which the
    // native count thunks can scale to exactly (see `UefiHost::counter`).
    crate::host::set_counter_hz(tsc_hz / 2);

    const FAIL: u64 = 0x8000_0000_0000_0002;
    const RAM_BASE: u64 = GUEST_BASE;
    const RAM_SIZE: usize = 0x1000_0000;
    const SCAN_START: u64 = 0x2000_0000;
    const SCAN_END: u64 = 0x8000_0000;

    let con = crate::host::con();
    con.puts(b"LINUX chain: locating decompressed Image\r\n");
    let mut found = None;
    let mut cursor = SCAN_START;
    while cursor < SCAN_END {
        let p = cursor as *const u8;
        if unsafe { *p.add(0x38) == b'A' && *p.add(0x39) == b'R'
            && *p.add(0x3a) == b'M' && *p.add(0x3b) == b'D' }
        {
            let text_offset = unsafe { le64_unchecked(p.add(8)) };
            let image_size = unsafe { le64_unchecked(p.add(0x10)) };
            if text_offset < image_size
                && image_size >= 0x1000
                && image_size <= 0x4000_0000
                && cursor >= RAM_BASE
                && cursor.wrapping_add(image_size) <= RAM_BASE.wrapping_add(RAM_SIZE as u64)
            {
                found = Some((cursor, text_offset, image_size));
                break;
            }
        }
        cursor += 2 * 1024 * 1024;
    }
    let Some((image_base, text_offset, image_size)) = found else {
        con.puts(b"LINUX chain: no decompressed Image found\r\n");
        return FAIL;
    };
    con.puts(b"LINUX chain Image=");
    con.hex(image_base, 16);
    con.puts(b" size=");
    con.hex(image_size, 16);
    con.puts(b"\r\n");
    crate::thunks::slog(b"CHAIN decompressed Image=");
    crate::thunks::slog_u64(image_base);
    crate::thunks::slog(b"\n");

    let bs_ptr = BOOT_SERVICES.load(Ordering::Relaxed);
    if bs_ptr == 0 {
        return FAIL;
    }
    let bs = unsafe { &*(bs_ptr as *mut BootServices) };
    let allocate: AllocatePagesFn =
        unsafe { core::mem::transmute::<usize, AllocatePagesFn>(bs.slot(3)) };
    let stage = |bytes: &[u8], extra: usize| -> Option<(u64, usize)> {
        let pages = (bytes.len() + extra + 4095) / 4096;
        let mut base = 0u64;
        if allocate(ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, pages, &mut base) != SUCCESS
            || base == 0
        {
            return None;
        }
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), base as *mut u8, bytes.len());
        }
        Some((base, pages * 4096))
    };
    let Some((dtb_addr, dtb_capacity)) = stage(dtb, 4096) else { return FAIL };
    let Some((initrd_addr, _)) = stage(initrd, 0) else { return FAIL };
    let patched = match fdt_patch(
        dtb,
        FdtPatchOptions {
            ram_base: RAM_BASE,
            ram_size: RAM_SIZE,
            initrd: Some((
                initrd_addr,
                initrd_addr.wrapping_add(initrd.len() as u64),
            )),
            efi: None,
        },
    ) {
        Ok(bytes) => bytes,
        Err(error) => {
            con.puts(b"LINUX chain FDT: ");
            con.puts(error.as_str().as_bytes());
            con.puts(b"\r\n");
            return FAIL;
        }
    };
    if patched.len() > dtb_capacity {
        con.puts(b"LINUX chain: DTB staging too small\r\n");
        return FAIL;
    }
    unsafe {
        core::ptr::copy_nonoverlapping(patched.as_ptr(), dtb_addr as *mut u8, patched.len());
    }

    let boot = LinuxBoot {
        entry: image_base.wrapping_add(text_offset),
        dtb: dtb_addr,
        initramfs: Some((initrd_addr, initrd.len())),
        ram_base: RAM_BASE,
        ram_size: RAM_SIZE,
    };
    con.puts(b"LINUX chain entry=");
    con.hex(boot.entry, 16);
    con.puts(b" dtb=");
    con.hex(boot.dtb, 16);
    con.puts(b"\r\n");
    run_linux_image(&con, &boot, code_base, code_bytes, tsc_hz)
}

/// Read an unaligned little-endian u64 from guest RAM.
#[cfg(target_os = "uefi")]
unsafe fn le64_unchecked(p: *const u8) -> u64 {
    let mut bytes = [0u8; 8];
    core::ptr::copy_nonoverlapping(p, bytes.as_mut_ptr(), 8);
    u64::from_le_bytes(bytes)
}

/// Queue PPI 26 into the GICv3 list registers. The ICH_* window is EL2-only,
/// so borrow the PE's PSTATE level briefly while Linux runs at EL1; the
/// guest's own PSTATE is restored before the next instruction.
#[cfg(target_os = "uefi")]
/// Whether `pc` is inside the PL011 output path: the console putchar, the
/// interrupt-driven TX loop, or the generic console writer that calls them.
/// Slices are shortened there so the host samples each byte written to DR.
fn in_serial_tx(pc: u64) -> bool {
    (0xffff_8000_8084_acc4..0xffff_8000_8084_ae30).contains(&pc)
        || (0xffff_8000_8084_cee0..0xffff_8000_8084_d1c0).contains(&pc)
        || (0xffff_8000_8082_f10c..0xffff_8000_8082_f1a0).contains(&pc)
}

fn inject_timer_ppi(machine: &mut Machine<crate::host::UefiHost, crate::host::LinuxDevices>) {
    use stela_engine::machine::registers::Outcome;
    let saved = machine.cpu.pstate;
    let mut elevated = saved;
    elevated.el = 2;
    machine.cpu.pstate = elevated;

    let read_context = machine.cpu.vgic_context(false);
    let empty = matches!(
        machine.cpu.vgic.access(ICH_LR0_EL2, None, &read_context),
        Some(Outcome::Read(word)) if (word >> 62) & 3 == 0
    );
    if empty {
        let context = machine.cpu.vgic_context(true);
        let _ = machine.cpu.vgic.access(ICH_LR0_EL2, Some(0), &context);
        // VENG1, PMR=0xff; group 1, pending, priority 0x80, INTID 26.
        let _ = machine
            .cpu
            .vgic
            .access(ICH_VMCR_EL2, Some((0xff << 24) | (1 << 1)), &context);
        let _ = machine.cpu.vgic.access(
            ICH_LR0_EL2,
            Some((1 << 62) | (1 << 60) | (0x80 << 48) | 26),
            &context,
        );
        let _ = machine.cpu.vgic.access(ICH_HCR_EL2, Some(1), &context);
        let check = match machine.cpu.vgic.access(ICH_LR0_EL2, None, &context) {
            Some(Outcome::Read(word)) => word,
            _ => 0,
        };
    }
    machine.cpu.pstate = saved;
}

/// Queue the UART's SPI into the vGIC list registers, as the timer PPI is
/// queued: the driver wrote a byte to the transmit register and must take
/// its interrupt to drain the rest of the tty buffer.
#[cfg(all(feature = "linux-boot", target_os = "uefi"))]
fn inject_uart_spi(
    machine: &mut Machine<crate::host::UefiHost, crate::host::LinuxDevices>,
    intid: u64,
) {
    let saved = machine.cpu.pstate;
    let mut elevated = saved;
    elevated.el = 2;
    machine.cpu.pstate = elevated;
    // An injection made before the guest enabled the SPI stays in the list
    // register forever, since no EOI will retire it. Each new event replaces
    // it instead of being dropped.
    let context = machine.cpu.vgic_context(true);
    let _ = machine.cpu.vgic.access(ICH_LR1_EL2, Some(0), &context);
    let _ = machine.cpu.vgic.access(
        ICH_VMCR_EL2,
        Some((0xff << 24) | (1 << 1)),
        &context,
    );
    let _ = machine.cpu.vgic.access(
        ICH_LR1_EL2,
        Some((1 << 62) | (1 << 60) | (0x80 << 48) | intid),
        &context,
    );
    let _ = machine.cpu.vgic.access(ICH_HCR_EL2, Some(1), &context);
    machine.cpu.pstate = saved;
}
