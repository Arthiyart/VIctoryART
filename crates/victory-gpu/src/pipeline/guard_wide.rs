//! `VICTORY_COMPILER_GUARD=wide` (off by default: the guard catches only an
//! access of the first pages, as before): a worker inside a compile is also
//! taken as crashed in the driver's compiler for an access violation or an
//! in-page error anywhere, an illegal or privileged instruction, or an
//! integer division by zero, when the faulting instruction lies inside
//! `amdxc64.dll`. Larp caught `amdxc64.dll+0x861b9f` that way on an
//! RX 9070 XT and built 9,677 pipelines after it.
//!
//! Never a C++ exception (0xE06D7363): a vectored handler sees it at first
//! chance, and the driver may catch its own. A fault the driver handles
//! itself at first chance would still park a worker for nothing, so every
//! catch is said with its code and where (`make::lost`).
//!
//! The module's range is found off the handler, at the start of a compile
//! (the handler takes no lock and asks the loader nothing).
//!
//! From iceboerg00/larp-amd fdfe2bd8 (Gabriel, PR 584; `LARP_COMPILER_GUARD`).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

pub(super) const ACCESS_VIOLATION: u32 = 0xc000_0005;
const IN_PAGE_ERROR: u32 = 0xc000_0006;
const ILLEGAL_INSTRUCTION: u32 = 0xc000_001d;
const PRIVILEGED_INSTRUCTION: u32 = 0xc000_0096;
const INTEGER_DIVIDE_BY_ZERO: u32 = 0xc000_0094;

/// Set once before the handler is installed.
static WIDE: AtomicBool = AtomicBool::new(false);

/// `amdxc64.dll`'s first byte and the byte past its image (0: not found yet).
static MODULE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Reads the switch (before the handler is installed); whether it is wide.
pub(super) fn init() -> bool {
    let wide = std::env::var("VICTORY_COMPILER_GUARD").is_ok_and(|v| v.trim().eq_ignore_ascii_case("wide"));
    WIDE.store(wide, Relaxed);
    wide
}

/// Notes `amdxc64.dll`'s range if it is loaded and not noted yet (at the
/// start of a compile, off the handler).
pub(super) fn find_module() {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::ProcessStatus::{GetModuleInformation, MODULEINFO};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if !WIDE.load(Relaxed) || MODULE[0].load(Relaxed) != 0 {
        return;
    }
    let name: Vec<u16> = "amdxc64.dll".encode_utf16().chain([0]).collect();
    // SAFETY: a null-terminated name; the handle is not freed (no count is
    // taken), and the module is not unloaded while the device lives.
    let module = unsafe { GetModuleHandleW(name.as_ptr()) };
    if module.is_null() {
        return;
    }
    let mut info = MODULEINFO { lpBaseOfDll: std::ptr::null_mut(), SizeOfImage: 0, EntryPoint: std::ptr::null_mut() };
    // SAFETY: the current process, a loaded module, a buffer of its size.
    let got = unsafe { GetModuleInformation(GetCurrentProcess(), module, &mut info, size_of::<MODULEINFO>() as u32) };
    if got == 0 || info.SizeOfImage == 0 {
        return;
    }
    let base = info.lpBaseOfDll as u64;
    MODULE[1].store(base + u64::from(info.SizeOfImage), Relaxed);
    MODULE[0].store(base, Relaxed);
    tracing::info!(
        size_kib = info.SizeOfImage >> 10,
        "the driver's compiler (amdxc64.dll) found: faults inside it during a compile are caught too (VICTORY_COMPILER_GUARD=wide)"
    );
}

/// Whether the handler takes exception `code` at instruction `rip` as the
/// compiler's crash, beyond the first-pages rule (lock-free).
pub(super) fn catches(code: u32, rip: u64) -> bool {
    WIDE.load(Relaxed) && caught(code, rip, [MODULE[0].load(Relaxed), MODULE[1].load(Relaxed)])
}

fn caught(code: u32, rip: u64, [start, end]: [u64; 2]) -> bool {
    matches!(code, ACCESS_VIOLATION | IN_PAGE_ERROR | ILLEGAL_INSTRUCTION | PRIVILEGED_INSTRUCTION | INTEGER_DIVIDE_BY_ZERO)
        && start != 0
        && (start..end).contains(&rip)
}

/// Where `rip` is: `amdxc64.dll+offset`, or the address.
pub(super) fn place(rip: u64) -> String {
    let [start, end] = [MODULE[0].load(Relaxed), MODULE[1].load(Relaxed)];
    if start != 0 && (start..end).contains(&rip) { format!("amdxc64.dll+{:#x}", rip - start) } else { format!("{rip:#x}") }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only the listed faults, only inside the module, never a C++
    /// exception, nothing before the module is found.
    #[test]
    fn only_faults_inside_the_compiler_are_caught() {
        let module = [0x7ff0_0000_0000, 0x7ff0_0100_0000];
        for code in [ACCESS_VIOLATION, IN_PAGE_ERROR, ILLEGAL_INSTRUCTION, PRIVILEGED_INSTRUCTION, INTEGER_DIVIDE_BY_ZERO] {
            assert!(caught(code, 0x7ff0_0086_1b9f, module), "{code:#x}");
            assert!(!caught(code, 0x7ff0_0100_0000, module), "{code:#x} past the end");
            assert!(!caught(code, 0x1234, module), "{code:#x} elsewhere");
            assert!(!caught(code, 0x7ff0_0086_1b9f, [0, 0]), "{code:#x} module not found");
        }
        assert!(!caught(0xe06d_7363, 0x7ff0_0086_1b9f, module), "C++ exception");
        assert!(!caught(0x8000_0003, 0x7ff0_0086_1b9f, module), "breakpoint");
    }
}
