//! Minimal AArch64 interpreter for the hand-written thunk smoke test.
//! Supports only: LDR (unsigned), MOV/ORR register, MOVZ, ADR, BLR, SVC, RET.
//! It exists solely to prove the UEFI thunk layer before wiring the real
//! Stela `Machine` interpreter.

use crate::efi::Con;
use crate::thunks::{self, GuestTables};

const fn mask_ok(word: u32, mask: u32, expected: u32) -> bool {
    word & mask == expected
}

fn sx(v: u64, bits: u32) -> u64 {
    let shift = 64 - bits;
    ((v << shift) as i64 >> shift) as u64
}

unsafe fn load_u32(addr: u64) -> u32 {
    (addr as *const u32).read_unaligned()
}

unsafe fn load_u64(addr: u64) -> u64 {
    (addr as *const u64).read_unaligned()
}

pub struct Interp<'a> {
    pub regs: [u64; 31],
    pub pc: u64,
    pub lr: u64,
    pub tables: &'a mut GuestTables,
    pub steps: u64,
}

impl<'a> Interp<'a> {
    pub fn new(entry: u64, system_table: u64, tables: &'a mut GuestTables) -> Self {
        let mut regs = [0u64; 31];
        regs[0] = 0;                 // ImageHandle
        regs[1] = system_table;      // EFI_SYSTEM_TABLE*
        Self { regs, pc: entry, lr: 0, tables, steps: 0 }
    }

    pub unsafe fn run(&mut self, con: &Con, max_steps: u64) {
        con.puts(b"INTERP start pc=");
        con.hex(self.pc, 16);
        con.puts(b"\r\n");
        while self.steps < max_steps {
            self.steps += 1;
            let pc = self.pc;
            let w = load_u32(pc);
            self.pc = pc + 4;
            if w & 0xFFE0_001F == 0xD400_0001 {
                let imm = ((w >> 5) & 0xffff) as u16;
                let args = [
                    self.regs[0], self.regs[1], self.regs[2], self.regs[3],
                    self.regs[4], self.regs[5], self.regs[6], self.regs[7],
                ];
                con.puts(b"SVC slot ");
                con.u64dec(imm as u64);
                con.puts(b"\r\n");
                let ret = thunks::svc_dispatch(self.tables, imm, &args);
                self.regs[0] = ret;
                continue;
            }

            // LDR Xt, [Xn, #imm] — unsigned scaled offset, 64-bit.
            if mask_ok(w, 0xFFC0_0000, 0xF940_0000) && (w >> 30 & 3) == 3 {
                let rt = (w & 31) as usize;
                let rn = ((w >> 5) & 31) as usize;
                let off = ((w >> 10) & 0xfff) as u64 * 8;
                self.regs[rt] = load_u64(self.regs[rn].wrapping_add(off));
                continue;
            }

            // MOV Xd, Xm  ==  ORR Xd, XZR, Xm
            if mask_ok(w, 0xFFE0_FC00, 0xAA00_0000) {
                let rd = (w & 31) as usize;
                let rn = ((w >> 5) & 31) as usize;
                let rm = ((w >> 16) & 31) as usize;
                let lhs = if rn == 31 { 0 } else { self.regs[rn] };
                let rhs = if rm == 31 { 0 } else { self.regs[rm] };
                self.regs[rd] = lhs | rhs;
                continue;
            }

            // MOVZ Xd, #imm16 (any hw)
            if mask_ok(w, 0x7F80_0000, 0x5280_0000) {
                let rd = (w & 31) as usize;
                let hw = ((w >> 21) & 3) * 16;
                let imm = ((w >> 5) & 0xffff) as u64;
                self.regs[rd] = imm << hw;
                continue;
            }

            // ADR Xd, label
            if w & 0x9F00_0000 == 0x1000_0000 {
                let rd = (w & 31) as usize;
                let immlo = ((w >> 29) & 3) as u64;
                let immhi = ((w >> 5) & 0x7ffff) as u64;
                let off = sx((immhi << 2) | immlo, 21);
                self.regs[rd] = pc.wrapping_add(off);
                continue;
            }

            // BLR Xn
            if mask_ok(w, 0xFFFF_FC1F, 0xD63F_0000) {
                let rn = ((w >> 5) & 31) as usize;
                self.lr = pc + 4;
                self.pc = self.regs[rn];
                continue;
            }

            // RET Xn (31 = X30)
            if mask_ok(w, 0xFFFF_FC1F, 0xD65F_0000) {
                let rn = ((w >> 5) & 31) as usize;
                self.pc = if rn == 31 { self.lr } else { self.regs[rn] };
                con.puts(b"INTERP ret to ");
                con.hex(self.pc, 16);
                con.puts(b"\r\n");
                break;
            }

            con.puts(b"INTERP unsupported ");
            con.hex(w as u64, 8);
            con.puts(b" at ");
            con.hex(pc, 16);
            con.puts(b"\r\n");
            break;
        }
        con.puts(b"INTERP done steps=");
        con.u64dec(self.steps);
        con.puts(b"\r\n");
    }
}
