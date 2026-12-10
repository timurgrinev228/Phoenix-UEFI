//! Minimal raw UEFI types. No external crate, no `std`.
//! Offsets and field order follow UEFI 2.10 for x86_64 (MS x64 ABI).

pub type Handle = *mut core::ffi::c_void;
pub type Status = usize;
pub const SUCCESS: Status = 0;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TableHeader {
    pub signature: u64,
    pub revision: u32,
    pub header_size: u32,
    pub crc32: u32,
    pub reserved: u32,
}

/// `EFI_BOOT_SERVICES`: header followed by a flat array of 44 function
/// pointers. Access by 1-based slot index; nothing else in this draft needs
/// the individual signatures.
#[repr(C)]
pub struct BootServices {
    pub hdr: TableHeader,
    pub slots: [usize; 44],
}

impl BootServices {
    /// 1-based slot: 1 = RaiseTPL, ..., 27 = ExitBootServices,
    /// 38 = LocateProtocol, 6 = AllocatePool, 3 = AllocatePages.
    pub fn slot(&self, index: usize) -> usize {
        if index == 0 || index > 44 {
            return 0;
        }
        self.slots[index - 1]
    }
}

/// `EFI_RUNTIME_SERVICES`: header + 14 function pointers.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TextIn {
    pub reset: usize,
    pub read_key_stroke: usize,
    pub wait_for_key: *mut core::ffi::c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RuntimeServices {
    pub hdr: TableHeader,
    pub slots: [usize; 14],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TextOut {
    pub reset: usize,
    pub output_string: extern "efiapi" fn(*mut TextOut, *const u16) -> Status,
    pub test_string: usize,
    pub query_mode: usize,
    pub set_mode: usize,
    pub set_attribute: usize,
    pub clear_screen: usize,
    pub set_cursor_position: usize,
    pub enable_cursor: usize,
    pub mode: *mut core::ffi::c_void,
}

#[repr(C)]
pub struct SystemTable {
    pub hdr: TableHeader,
    pub firmware_vendor: *mut u16,
    pub firmware_revision: u32,
    pub _pad0: u32,
    pub console_in_handle: Handle,
    pub con_in: *mut TextIn,
    pub console_out_handle: Handle,
    pub con_out: *mut TextOut,
    pub standard_error_handle: Handle,
    pub std_err: *mut TextOut,
    pub runtime_services: *mut RuntimeServices,
    pub boot_services: *mut BootServices,
    pub number_of_table_entries: usize,
    pub configuration_table: *mut core::ffi::c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

pub const SIMPLE_FILE_SYSTEM: Guid = Guid {
    data1: 0x964e_5b22,
    data2: 0x6459,
    data3: 0x11d2,
    data4: [0x8e, 0x39, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b],
};

#[repr(C)]
pub struct SimpleFs {
    pub revision: u64,
    pub open_volume: extern "efiapi" fn(*mut SimpleFs, *mut *mut File) -> Status,
}

#[repr(C)]
pub struct File {
    pub revision: u64,
    pub open: extern "efiapi" fn(*mut File, *mut *mut File, *const u16, u64, u64) -> Status,
    pub close: extern "efiapi" fn(*mut File) -> Status,
    pub delete: usize,
    pub read: extern "efiapi" fn(*mut File, *mut usize, *mut u8) -> Status,
    pub write: usize,
    pub get_position: usize,
    pub set_position: usize,
    pub get_info: extern "efiapi" fn(
        *mut File,
        *const Guid,
        *mut usize,
        *mut core::ffi::c_void,
    ) -> Status,
    pub set_info: usize,
    pub flush: usize,
}

pub const GRAPHICS_OUTPUT: Guid = Guid {
    data1: 0x9042_a9de,
    data2: 0x23dc,
    data3: 0x4a38,
    data4: [0x96, 0xfb, 0x7a, 0xde, 0xd0, 0x80, 0x51, 0x6a],
};
pub const LOADED_IMAGE: Guid = Guid {
    data1: 0x5b1b_31a1,
    data2: 0x9562,
    data3: 0x11d2,
    data4: [0x8e, 0x3f, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b],
};
pub const DEVICE_PATH: Guid = Guid {
    data1: 0x0376_e748,
    data2: 0x08b1,
    data3: 0x11d2,
    data4: [0x8e, 0x39, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b],
};
pub const DEVICE_PATH_UTILITIES: Guid = Guid {
    data1: 0x0379_be4e,
    data2: 0xd706,
    data3: 0x437d,
    data4: [0xb0, 0x37, 0xed, 0xb8, 0x2f, 0xb7, 0x72, 0xa4],
};
pub const DEVICE_PATH_TO_TEXT: Guid = Guid {
    data1: 0x8b84_3e20,
    data2: 0x8132,
    data3: 0x4852,
    data4: [0x90, 0xcc, 0x55, 0x1a, 0x4e, 0x4a, 0x7f, 0x1c],
};
pub const UNICODE_COLLATION2: Guid = Guid {
    data1: 0xa4c7_51fc,
    data2: 0x23ae,
    data3: 0x4c3e,
    data4: [0x92, 0xe9, 0x49, 0x64, 0xcf, 0x63, 0xf3, 0x49],
};
pub const DEVICE_PATH_FROM_TEXT: Guid = Guid {
    data1: 0xc56b_1f70,
    data2: 0x0d0a,
    data3: 0x11d2,
    data4: [0x8e, 0x39, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b],
};

pub const SIMPLE_TEXT_INPUT: Guid = Guid {
    data1: 0x3871_7753,
    data2: 0x7825,
    data3: 0x40ad,
    data4: [0xa4, 0x86, 0x93, 0x6e, 0xe2, 0x45, 0x5e, 0xee],
};
pub const BLOCK_IO: Guid = Guid {
    data1: 0x964e_5b21,
    data2: 0x6459,
    data3: 0x11d2,
    data4: [0x8e, 0x39, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b],
};
pub const DISK_IO: Guid = Guid {
    data1: 0xce34_5171,
    data2: 0xba0b,
    data3: 0x11d2,
    data4: [0x8e, 0x4f, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b],
};

pub const FILE_INFO: Guid = Guid {
    data1: 0x0957_6e92,
    data2: 0x6d3f,
    data3: 0x11d2,
    data4: [0x8e, 0x39, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b],
};

pub const FILE_MODE_READ: u64 = 1;
pub const ALLOCATE_ANY_PAGES: usize = 0;
pub const ALLOCATE_MAX_ADDRESS: usize = 2;
pub const EFI_LOADER_DATA: usize = 2;

/// Tiny ConsoleOut wrapper: UTF-16 conversion and hex printing without alloc.
pub struct Con(pub *mut TextOut);

impl Con {
    pub fn puts(&self, text: &[u8]) {
        if self.0.is_null() {
            return;
        }
        #[cfg(target_os = "uefi")]
        if crate::host::linux_mmu_ready() {
            crate::thunks::slog(b"CON-AFTER-MMU\n");
            return;
        }
        let mut buf = [0u16; 512];
        let n = core::cmp::min(text.len(), buf.len() - 1);
        for (i, b) in text[..n].iter().enumerate() {
            buf[i] = *b as u16;
        }
        buf[n] = 0;
        unsafe { ((*self.0).output_string)(self.0, buf.as_ptr()) };
    }

    pub fn hex(&self, value: u64, digits: usize) {
        if self.0.is_null() {
            return;
        }
        #[cfg(target_os = "uefi")]
        if crate::host::linux_mmu_ready() {
            crate::thunks::slog(b"CON-AFTER-MMU\n");
            return;
        }
        const HEX: &[u8; 16] = b"0123456789ABCDEF";
        let digits = core::cmp::min(digits, 16);
        let mut buf = [0u16; 17];
        for i in 0..digits {
            let shift = (digits - 1 - i) * 4;
            buf[i] = HEX[((value >> shift) & 0xf) as usize] as u16;
        }
        buf[digits] = 0;
        unsafe { ((*self.0).output_string)(self.0, buf.as_ptr()) };
    }

    pub fn u64dec(&self, value: u64) {
        if self.0.is_null() {
            return;
        }
        #[cfg(target_os = "uefi")]
        if crate::host::linux_mmu_ready() {
            crate::thunks::slog(b"CON-AFTER-MMU\n");
            return;
        }
        let mut tmp = [0u8; 20];
        let mut n = 0;
        let mut v = value;
        if v == 0 {
            tmp[0] = b'0';
            n = 1;
        }
        while v != 0 {
            tmp[n] = b'0' + (v % 10) as u8;
            n += 1;
            v /= 10;
        }
        let mut buf = [0u16; 21];
        for i in 0..n {
            buf[i] = tmp[n - 1 - i] as u16;
        }
        buf[n] = 0;
        unsafe { ((*self.0).output_string)(self.0, buf.as_ptr()) };
    }
}

/// UTF-16 path helper: converts an ASCII path into a fixed stack buffer.
pub fn path16(path: &[u8]) -> [u16; 128] {
    let mut out = [0u16; 128];
    let n = core::cmp::min(path.len(), out.len() - 1);
    for (i, b) in path[..n].iter().enumerate() {
        out[i] = *b as u16;
    }
    out[n] = 0;
    out
}

#[cfg(test)]
mod tests {
    use super::Con;

    #[test]
    fn null_console_writes_are_noops() {
        let con = Con(core::ptr::null_mut());
        con.puts(b"early console output");
        con.hex(0x1234, 16);
        con.u64dec(42);
    }
}
