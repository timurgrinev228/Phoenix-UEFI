# Third-party components

## Stambha (translator)

- Project: <https://github.com/garvitsurana271/stambha>
- Author: Garvit Surana (`garvitsurana271`)
- Version used: 0.6.2
- Licence: GPL-2.0-or-later; individual crates carry upstream licence headers
  (GPL-2.0-or-later AND BSD-3-Clause in `stela-engine`).
- Stambha continues Stela by Tyler Smith (`tylertms`),
  <https://github.com/tylertms/Stela>. The vendored crates keep the original
  `stela-*` package names.
- Used crates: `stela-engine`, `stela-compiler`, `stela-contracts`,
  `stela-crypto`, `stela-formats`, `stela-fingerprint`.
- These crates are vendored under `crates/` with local modifications for the
  UEFI host path: inline `MRS CNTVCT_EL0` completion (`CounterRead` /
  `emit_count`), per-PE native clock publication and boot diagnostics in
  `stela-engine`, and `CNTVCT_EL0` added to the inline mirrored reads. The
  translator design, decoder, code generator and machine model are the
  original work of the Stambha and Stela authors and remain under the licence
  above.

## rEFInd

- Project: <https://www.rodsbooks.com/refind/>
- Authors: Christoph Pfisterer, Roderick W. Smith; portions Intel Corporation
  and others. GPLv3.
- ARM64 rEFInd 0.14.2 binary is used as a test payload (not redistributed in
  the source tree).

## Linux / Alpine

- Linux kernel: <https://www.kernel.org/>, GPLv2.
- Alpine Linux: <https://alpinelinux.org/>, MIT/BSD components.
- The ARM64 `Image`, `initramfs.cpio.gz` and DTB are test payloads.
