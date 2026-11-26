//! RDTSC calibration through UEFI `BootServices.Stall`.
//! The calibrated frequency is fed to the ARM generic timer model in Host.

use crate::efi::{BootServices, Con, Status};

pub struct Tsc {
    pub freq_hz: u64,
}

#[inline(always)]
pub fn rdtsc() -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        core::arch::asm!(
            "rdtsc",
            lateout("eax") lo,
            lateout("edx") hi,
            options(nostack)
        );
    }
    ((hi as u64) << 32) | lo as u64
}

/// `Stall(10000)` = 10 ms. Frequency = ticks * 100.
pub unsafe fn calibrate(con: &Con, bs: &BootServices) -> Tsc {
    type StallFn = extern "efiapi" fn(usize) -> Status;
    let stall: StallFn = core::mem::transmute::<usize, StallFn>(bs.slot(29));
    let t0 = rdtsc();
    let _ = stall(10_000);
    let t1 = rdtsc();
    let freq = t1.saturating_sub(t0).saturating_mul(100);
    con.puts(b"RDTSC freq ");
    con.u64dec(freq);
    con.puts(b" Hz\r\n");
    Tsc { freq_hz: freq }
}
