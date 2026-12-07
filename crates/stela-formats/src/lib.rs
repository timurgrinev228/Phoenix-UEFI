//! Disk, firmware, signing, and boot-bundle formats shared by preparation and execution.
#![cfg_attr(not(feature = "std"), no_std)]
#[cfg_attr(all(test, not(feature = "std")), macro_use)]
extern crate alloc;

pub mod boot_bundle;
pub mod builds;
mod hash;
pub mod journal;
pub mod payload;

pub use hash::sha256;
