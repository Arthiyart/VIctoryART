//! XNetworking as an offline console answers it: the network stack is up
//! (titles wait for that before anything else) but reaches nothing, the
//! connectivity hint never changes, and the title's security allow list,
//! which comes from the service, cannot be fetched.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::BTreeMap;
use std::ffi::{c_char, c_void};
use std::sync::{Condvar, Mutex, MutexGuard};

use super::xasync::{self, AsyncBlock};
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, Object, add_ref, missing, put, text, token,
};

pub const PROVIDER: Guid = Guid::new(
    0x37e5_6907,
    0x2f10,
    0x41e8,
    [0xb7, 0x2f, 0x36, 0xed, 0xb1, 0x85, 0x33, 0x1a],
);

/// As the title (2026) asks for it; the slots it calls (0x18-0x88)
/// take the same arguments as under the provider's own id (older titles).
pub const IID_2026: Guid = Guid::new(
    0xbf23_46b2,
    0x39af,
    0x4658,
    [0xb5, 0xea, 0x44, 0x71, 0x3c, 0x7e, 0x83, 0xb3],
);

pub static OBJECT: Object = Object::new("networking", &VTABLE);
pub const INTERFACES: &[Interface] =
    &[(PROVIDER, PROVIDER, &OBJECT), (PROVIDER, IID_2026, &OBJECT)];

/// `HRESULT_FROM_WIN32(ERROR_NETWORK_UNREACHABLE)`: what needs the service.
pub const UNREACHABLE: HRESULT = 0x8007_04CF_u32 as i32;

/// The documented default for the preferred local UDP multiplayer port.
const UDP_PORT: u16 = 3074;

/// The connectivity hint: level, cost, interface type, then four flags.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConnectivityHint {
    pub level: u32,
    pub cost: u32,
    pub interface_type: u32,
    pub initialized: bool,
    pub approaching_data_limit: bool,
    pub over_data_limit: bool,
    pub roaming: bool,
}

/// Initialized, no connectivity (level 1), cost unknown (0).
const OFFLINE: ConnectivityHint = ConnectivityHint {
    level: 1,
    cost: 0,
    interface_type: 0,
    initialized: true,
    approaching_data_limit: false,
    over_data_limit: false,
    roaming: false,
};

type This = *const Object;

extern "system" fn udp_port(_: This, out: *mut u16) -> HRESULT {
    put(out, UDP_PORT)
}

/// Tells our port queries apart from other calls on the same block.
static PORT: u8 = 0;

extern "system" fn udp_port_async(_: This, block: *mut AsyncBlock) -> HRESULT {
    xasync::finished_with(block, (&raw const PORT).cast(), Ok(xasync::bytes(UDP_PORT)))
}
extern "system" fn udp_port_result(_: This, block: *mut AsyncBlock, out: *mut u16) -> HRESULT {
    xasync::result(block, (&raw const PORT).cast(), out)
}

static SECURITY: u8 = 0;

fn wide(text: *const u16) -> Option<String> {
    // SAFETY: the title passes a NUL-terminated UTF-16 string or null.
    (!text.is_null()).then(|| unsafe {
        let len = (0..).take_while(|&i| *text.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(text, len))
    })
}

/// The allow list comes from the service: unreachable offline.
extern "system" fn security_info_async(
    _: This,
    url: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    tracing::debug!(
        url = text(url).unwrap_or_default(),
        "security information: offline"
    );
    xasync::finished(block, (&raw const SECURITY).cast(), UNREACHABLE)
}
extern "system" fn security_info_utf16_async(
    _: This,
    url: *const u16,
    block: *mut AsyncBlock,
) -> HRESULT {
    tracing::debug!(
        url = wide(url).unwrap_or_default(),
        "security information (utf16): offline"
    );
    xasync::finished(block, (&raw const SECURITY).cast(), UNREACHABLE)
}
extern "system" fn security_info_size(_: This, block: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    xasync::XAsyncGetResultSize(block, out)
}
extern "system" fn security_info_result(
    _: This,
    block: *mut AsyncBlock,
    size: usize,
    used: *mut usize,
    buffer: *mut u8,
    _info: *mut *const c_void,
) -> HRESULT {
    xasync::XAsyncGetResult(
        block,
        (&raw const SECURITY).cast(),
        size,
        buffer.cast(),
        used,
    )
}

/// No security information can exist offline, so no certificate passes.
extern "system" fn verify_certificate(
    _: This,
    _request: *mut c_void,
    _info: *const c_void,
) -> HRESULT {
    UNREACHABLE
}

extern "system" fn connectivity_hint(_: This, out: *mut ConnectivityHint) -> HRESULT {
    put(out, OFFLINE)
}

type PortChanged = extern "system" fn(*mut c_void, u16);
type HintChanged = extern "system" fn(*mut c_void, *const ConnectivityHint);

#[derive(Clone, Copy)]
enum Notify {
    Port(PortChanged),
    Hint(HintChanged),
}

#[derive(Default)]
struct Registration {
    running: bool,
    unregistered: bool,
}

static REGISTRATIONS: Mutex<BTreeMap<u64, Registration>> = Mutex::new(BTreeMap::new());
static SETTLED: Condvar = Condvar::new();

fn registrations() -> MutexGuard<'static, BTreeMap<u64, Registration>> {
    REGISTRATIONS.lock().unwrap_or_else(|e| e.into_inner())
}

struct Initial {
    token: u64,
    context: *mut c_void,
    notify: Notify,
}

extern "system" fn send_initial(initial: *mut c_void, canceled: bool) {
    // SAFETY: the box `register` leaked for this one callback.
    let initial = unsafe { Box::from_raw(initial.cast::<Initial>()) };
    {
        let mut all = registrations();
        match all.get_mut(&initial.token) {
            Some(registration) if !canceled => registration.running = true,
            _ => return,
        }
    }
    match initial.notify {
        Notify::Port(callback) => callback(initial.context, UDP_PORT),
        Notify::Hint(callback) => callback(initial.context, &OFFLINE),
    }
    let mut all = registrations();
    if let Some(registration) = all.get_mut(&initial.token) {
        if registration.unregistered {
            all.remove(&initial.token);
        } else {
            registration.running = false;
        }
    }
    drop(all);
    SETTLED.notify_all();
}

/// The initial notification is sent only with `VICTORY_XNET_INITIAL=1`
/// (off by default: the title has run without it so far).
fn initial_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("VICTORY_XNET_INITIAL").is_ok_and(|v| v.trim() == "1")
    });
    cfg!(test) || *ON
}

/// Microsoft documents one initial notification per registration; nothing
/// changes offline, so none follows it.
fn register(queue: *const c_void, context: *mut c_void, notify: Notify, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return xasync::E_INVALIDARG;
    }
    if !initial_on() {
        return put(out, token());
    }
    let id = token();
    registrations().insert(id, Registration::default());
    let initial = Box::into_raw(Box::new(Initial { token: id, context, notify }));
    let hr = xasync::XTaskQueueSubmitDelayedCallback(
        queue.cast(),
        xasync::COMPLETION,
        0,
        initial.cast(),
        Some(send_initial),
    );
    if hr < 0 {
        // SAFETY: the queue refused it, so the callback will never take it back.
        drop(unsafe { Box::from_raw(initial) });
        registrations().remove(&id);
        return hr;
    }
    put(out, id)
}

extern "system" fn register_port(
    _: This,
    queue: *const c_void,
    context: *mut c_void,
    callback: Option<PortChanged>,
    out: *mut u64,
) -> HRESULT {
    match callback {
        Some(callback) => register(queue, context, Notify::Port(callback), out),
        None => xasync::E_INVALIDARG,
    }
}

extern "system" fn register_hint(
    _: This,
    queue: *const c_void,
    context: *mut c_void,
    callback: Option<HintChanged>,
    out: *mut u64,
) -> HRESULT {
    match callback {
        Some(callback) => register(queue, context, Notify::Hint(callback), out),
        None => xasync::E_INVALIDARG,
    }
}

extern "system" fn unregister(_: This, token: u64, wait: bool) -> bool {
    let mut all = registrations();
    match all.get_mut(&token) {
        Some(registration) if registration.running => registration.unregistered = true,
        Some(_) => {
            all.remove(&token);
            return true;
        }
        None => return true,
    }
    if !wait {
        return false;
    }
    let _settled = SETTLED
        .wait_while(all, |all| all.contains_key(&token))
        .unwrap_or_else(|e| e.into_inner());
    true
}

static VTABLE: Methods<18> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    udp_port as *const (),                  // 0x18
    udp_port_async as *const (),            // 0x20
    udp_port_result as *const (),           // 0x28
    register_port as *const (),             // 0x30 port changed
    unregister as *const (),                // 0x38
    security_info_async as *const (),       // 0x40
    security_info_size as *const (),        // 0x48
    security_info_result as *const (),      // 0x50
    security_info_utf16_async as *const (), // 0x58
    security_info_size as *const (),        // 0x60
    security_info_result as *const (),      // 0x68
    verify_certificate as *const (),        // 0x70
    connectivity_hint as *const (),         // 0x78
    register_hint as *const (),             // 0x80 hint changed
    unregister as *const (),                // 0x88
]);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::xgameruntime::{S_OK, method};
    use std::sync::atomic::{AtomicU32, Ordering};

    fn block() -> AsyncBlock {
        AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        }
    }

    #[test]
    fn offline_but_initialized() {
        let this: This = &OBJECT;
        type Hint = extern "system" fn(This, *mut ConnectivityHint) -> HRESULT;
        let mut hint = OFFLINE;
        hint.initialized = false;
        assert_eq!(method::<Hint>(&OBJECT, 0x78)(this, &mut hint), S_OK);
        assert!(hint.initialized && hint.level == 1);
        assert_eq!(size_of::<ConnectivityHint>(), 16);

        type Begin = extern "system" fn(This, *mut AsyncBlock) -> HRESULT;
        type Port = extern "system" fn(This, *mut AsyncBlock, *mut u16) -> HRESULT;
        let mut b = block();
        assert_eq!(method::<Begin>(&OBJECT, 0x20)(this, &mut b), S_OK);
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
        let mut port = 0;
        assert_eq!(method::<Port>(&OBJECT, 0x28)(this, &mut b, &mut port), S_OK);
        assert_eq!(port, 3074);

        let mut token = 0;
        assert_eq!(
            method::<Register>(&OBJECT, 0x30)(
                this,
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null(),
                &mut token,
            ),
            xasync::E_INVALIDARG
        );
        assert_eq!(token, 0);

        type Url = extern "system" fn(This, *const c_char, *mut AsyncBlock) -> HRESULT;
        type Size = extern "system" fn(This, *mut AsyncBlock, *mut usize) -> HRESULT;
        let mut b = block();
        let url = c"https://example.invalid/";
        assert_eq!(
            method::<Url>(&OBJECT, 0x40)(this, url.as_ptr(), &mut b),
            S_OK
        );
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), UNREACHABLE);
        let mut size = 0;
        assert_eq!(
            method::<Size>(&OBJECT, 0x48)(this, &mut b, &mut size),
            UNREACHABLE
        );

        type UrlUtf16 = extern "system" fn(This, *const u16, *mut AsyncBlock) -> HRESULT;
        let mut b = block();
        let url_utf16: Vec<u16> = "https://example.invalid/\0".encode_utf16().collect();
        assert_eq!(
            method::<UrlUtf16>(&OBJECT, 0x58)(this, url_utf16.as_ptr(), &mut b),
            S_OK
        );
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), UNREACHABLE);
        let mut size = 0;
        assert_eq!(
            method::<Size>(&OBJECT, 0x60)(this, &mut b, &mut size),
            UNREACHABLE
        );

        assert_eq!(
            method::<Register>(&OBJECT, 0x80)(
                this,
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null(),
                &mut token,
            ),
            xasync::E_INVALIDARG
        );
        assert_eq!(token, 0);
    }

    type Register = extern "system" fn(This, *const c_void, *mut c_void, *const c_void, *mut u64) -> HRESULT;
    type Unregister = extern "system" fn(This, u64, bool) -> bool;

    #[derive(Default)]
    struct Seen {
        calls: AtomicU32,
        port: AtomicU32,
        level: AtomicU32,
    }

    extern "system" fn port_changed(context: *mut c_void, port: u16) {
        // SAFETY: the test's `Seen`, alive until its queue is closed.
        let seen = unsafe { &*context.cast::<Seen>() };
        seen.port.store(port.into(), Ordering::SeqCst);
        seen.calls.fetch_add(1, Ordering::SeqCst);
    }

    extern "system" fn hint_changed(context: *mut c_void, hint: *const ConnectivityHint) {
        // SAFETY: as above; the hint lives for the call.
        let (seen, hint) = unsafe { (&*context.cast::<Seen>(), *hint) };
        seen.level.store(hint.level, Ordering::SeqCst);
        seen.calls.fetch_add(1, Ordering::SeqCst);
    }

    fn manual_queue() -> *const xasync::Queue {
        let mut queue = std::ptr::null();
        assert_eq!(xasync::XTaskQueueCreate(0, 0, &mut queue), S_OK);
        queue
    }

    fn register_on(
        queue: *const xasync::Queue,
        slot: usize,
        seen: &Seen,
        callback: *const (),
    ) -> u64 {
        let mut token = 0;
        let hr = method::<Register>(&OBJECT, slot)(
            &OBJECT,
            queue.cast(),
            std::ptr::from_ref(seen).cast_mut().cast(),
            callback.cast(),
            &mut token,
        );
        assert_eq!(hr, S_OK);
        assert_ne!(token, 0);
        token
    }

    #[test]
    fn each_registration_sends_one_initial_notification_on_the_completion_port() {
        let queue = manual_queue();
        let (port, hint) = (Seen::default(), Seen::default());
        let port_token = register_on(queue, 0x30, &port, port_changed as *const ());
        let hint_token = register_on(queue, 0x80, &hint, hint_changed as *const ());
        assert_eq!(port.calls.load(Ordering::SeqCst) + hint.calls.load(Ordering::SeqCst), 0);
        assert!(!xasync::XTaskQueueDispatch(queue, 0, 0));
        assert!(xasync::XTaskQueueDispatch(queue, xasync::COMPLETION, 0));
        assert!(xasync::XTaskQueueDispatch(queue, xasync::COMPLETION, 0));
        assert!(!xasync::XTaskQueueDispatch(queue, xasync::COMPLETION, 0));
        assert_eq!(port.calls.load(Ordering::SeqCst), 1);
        assert_eq!(port.port.load(Ordering::SeqCst), u32::from(UDP_PORT));
        assert_eq!(hint.calls.load(Ordering::SeqCst), 1);
        assert_eq!(hint.level.load(Ordering::SeqCst), OFFLINE.level);
        assert!(method::<Unregister>(&OBJECT, 0x38)(&OBJECT, port_token, true));
        assert!(method::<Unregister>(&OBJECT, 0x88)(&OBJECT, hint_token, false));
        xasync::XTaskQueueCloseHandle(queue);
    }

    #[test]
    fn unregistering_first_drops_the_pending_notification() {
        let queue = manual_queue();
        let seen = Seen::default();
        let token = register_on(queue, 0x80, &seen, hint_changed as *const ());
        assert!(method::<Unregister>(&OBJECT, 0x88)(&OBJECT, token, false));
        assert!(xasync::XTaskQueueDispatch(queue, xasync::COMPLETION, 0));
        assert_eq!(seen.calls.load(Ordering::SeqCst), 0);
        xasync::XTaskQueueCloseHandle(queue);
    }
}
