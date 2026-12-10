//! The title's `CreateThread`, served here only with `VICTORY_DENORMALS=flush`
//! or `=check` (off by default: without it the import binds to the host's as
//! before and this module serves nothing). With it, each thread a title
//! image creates starts behind `victory_loader::denormals::title_start`,
//! which gives it the console's float mode (or puts it under the check)
//! before the title's start routine runs.
//!
//! From TrustNo1/Darner 5af6989 (trustno1-coder, `DARNER_DENORMALS`), from
//! GIMZZY's larp fork v3.0.0 as fitted by the DropItLikeItsHot project.
#![allow(non_snake_case)]
// Title code calls this through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;

use victory_loader::denormals::{Start, title_start, wraps_threads};
use windows_sys::Win32::System::Threading::LPTHREAD_START_ROUTINE;

/// The title's `CreateThread`: its start routine behind ours.
pub extern "system" fn CreateThread(
    attributes: *const c_void,
    stack: usize,
    start: LPTHREAD_START_ROUTINE,
    parameter: *const c_void,
    flags: u32,
    id: *mut u32,
) -> *mut c_void {
    use windows_sys::Win32::System::Threading::CreateThread as host_create;
    let Some(routine) = start else {
        // SAFETY: the title's arguments, as given.
        return unsafe { host_create(attributes.cast(), stack, start, parameter, flags, id) };
    };
    let wrapped = Box::into_raw(Box::new(Start { start: routine, parameter: parameter.cast_mut() }));
    // SAFETY: the title's arguments, its start routine behind ours, which
    // takes the box.
    let thread = unsafe { host_create(attributes.cast(), stack, Some(title_start), wrapped.cast(), flags, id) };
    if thread.is_null() {
        // SAFETY: no thread was made to take it.
        drop(unsafe { Box::from_raw(wrapped) });
    }
    thread
}

pub(crate) fn module() -> crate::HleModule {
    crate::HleModule {
        name: "threads",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-processthreads-*"],
        // Nothing served when off: `CreateThread` binds to the host's.
        exports: if wraps_threads() { vec![crate::hle_export!(CreateThread)] } else { Vec::new() },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Off (the tests run without the switch), the module serves nothing.
    #[test]
    fn off_serves_nothing() {
        assert!(module().exports.is_empty());
    }

    /// A thread made through ours runs the title's routine with its
    /// parameter and returns its code.
    #[test]
    fn the_routine_runs_behind_ours() {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::{GetExitCodeThread, INFINITE, WaitForSingleObject};
        unsafe extern "system" fn routine(parameter: *mut c_void) -> u32 {
            parameter as usize as u32 + 1
        }
        let thread = CreateThread(std::ptr::null(), 0, Some(routine), 41 as *const c_void, 0, std::ptr::null_mut());
        assert!(!thread.is_null());
        let mut code = 0;
        // SAFETY: our thread handle.
        unsafe {
            WaitForSingleObject(thread, INFINITE);
            GetExitCodeThread(thread, &mut code);
            CloseHandle(thread);
        }
        assert_eq!(code, 42);
    }
}
