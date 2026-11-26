# Third-party components

## Stela (translator)

- Project: <https://github.com/tylertms/Stela>
- Author: Tyler Smith (`tylertms`)
- Licence: GPL-2.0-or-later; individual crates carry upstream licence headers
  (GPL-2.0-or-later AND BSD-3-Clause in `stela-engine`).
- Used crates: `stela-engine`, `stela-compiler`, `stela-contracts`,
  `stela-crypto`, `stela-formats`, `stela-fingerprint`.
- These crates are vendored under `crates/` with local modifications for the
  UEFI host path. The translator design, decoder, code generator and machine
  model are the original work of the Stela author.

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
