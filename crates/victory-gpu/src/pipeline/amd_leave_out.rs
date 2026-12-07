//! `VICTORY_AMD_LEAVE_OUT`: mesh programs whose pipelines are left out on an
//! AMD card, because the driver loses the device at their dispatch.
//!
//! From iceboerg00/larp-amd a8ec6b5a46 (larp-amd-fix, `LARP_AMD_LEAVE_OUT`):
//! every GPU crash record with breadcrumbs that larp-amd's RX 9000 testers
//! sent stopped at the `DispatchMesh` of mesh program 06a8af4c912176a2
//! (larp-amd #65 on an RX 9060 XT, play logs 18 and 20, the gun shop) or of
//! 4cc64e0e379e2541 (#68 on an RX 9070 XT, play log 17). Both are variants of
//! `MSNC_VS_TransformSkin` (`victory translate` names them): skinned meshes,
//! characters among them; here 06a8af4c912176a2 is drawn with pixel program
//! d36148c34da53e8c. Leaving it out takes those skinned meshes away wherever
//! the title draws them, and none of our run logs shows a device loss, so
//! nothing is left out by default. `VICTORY_MESH_COUNTS=exact` changes both
//! programs (they request their counts) and is the one to try first.
//!
//! Values: unset, `off`, `0` or `none`: nothing. `rx9000` (or `default`):
//! 06a8af4c912176a2 on an RX 9000 card (RDNA 4, known by its PCI device id
//! 0x75xx, not by its driver), nothing on other cards (larp-amd's default).
//! `on` (or `1`): 06a8af4c912176a2 on any AMD card. 16-digit hashes add
//! programs, as `rx9000,4cc64e0e379e2541`. Never anything on another vendor's
//! card. The start log names what is left out and why.

use std::sync::OnceLock;

/// The mesh program every RX 9000 crash record of larp-amd's but one stopped at.
const RX9000_MESH: &str = "06a8af4c912176a2";

/// The mesh program the other record stopped at; only when named.
#[cfg(test)]
const ASKED_MESH: &str = "4cc64e0e379e2541";

/// Whether an AMD card's PCI device id is an RX 9000 card's (RDNA 4: Navi 48
/// 0x7550, Navi 44 0x7590).
fn rx9000(device_id: u32) -> bool {
    device_id & 0xff00 == 0x7500
}

/// The hashes a `VICTORY_AMD_LEAVE_OUT` value names on an AMD card (`rx9000`:
/// whether it is an RX 9000 card).
fn parse(value: Option<&str>, rx9000: bool) -> Vec<String> {
    let value = value.map(str::trim).unwrap_or("");
    if value.is_empty() || matches!(value.to_ascii_lowercase().as_str(), "off" | "0" | "none") {
        return Vec::new();
    }
    let mut list = Vec::new();
    for token in value.split(',').map(|t| t.trim().to_ascii_lowercase()) {
        let add = match token.as_str() {
            "rx9000" | "default" if rx9000 => RX9000_MESH.to_owned(),
            "rx9000" | "default" => continue,
            "on" | "1" => RX9000_MESH.to_owned(),
            h if h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()) => token,
            _ => continue,
        };
        if !list.contains(&add) {
            list.push(add);
        }
    }
    list
}

/// The host card's PCI vendor and device ids.
fn adapter_ids() -> Option<(u32, u32)> {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4};
    let device = &crate::host::host()?.device;
    // SAFETY: plain queries.
    unsafe {
        CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid()))
            .and_then(|a| a.GetDesc1())
            .ok()
            .map(|d| (d.VendorId, d.DeviceId))
    }
}

/// The hashes left out on this host (none unless the switch names some and
/// the card is AMD's). Says once what they are.
fn hashes() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        let value = std::env::var("VICTORY_AMD_LEAVE_OUT").ok();
        if value.as_deref().is_none_or(|v| v.trim().is_empty()) {
            return Vec::new();
        }
        let ids = adapter_ids();
        let list = match ids {
            Some((0x1002, device)) => parse(value.as_deref(), rx9000(device)),
            _ => Vec::new(),
        };
        tracing::info!(
            value = value.as_deref().unwrap_or(""),
            device = format_args!("{:#06x}", ids.map_or(0, |i| i.1)),
            hashes = ?list,
            "VICTORY_AMD_LEAVE_OUT: mesh pipelines left out on this AMD card (their draws are dropped; larp-amd a8ec6b5a46)"
        );
        list
    })
}

/// Why `shaders` are left out, if one of them is named.
pub(super) fn left_out(shaders: &[std::sync::Arc<super::Shader>]) -> Option<&'static str> {
    let hashes = hashes();
    if hashes.is_empty() {
        return None;
    }
    let s = shaders.iter().find(|s| hashes.iter().any(|h| s.hash.eq_ignore_ascii_case(h)))?;
    Some(if s.hash.eq_ignore_ascii_case(RX9000_MESH) {
        "AMD: the driver loses the device at this mesh program's dispatch, left out (VICTORY_AMD_LEAVE_OUT)"
    } else {
        "AMD: named in VICTORY_AMD_LEAVE_OUT, left out"
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rx9000_by_device_id() {
        assert!(rx9000(0x7550)); // RX 9070 XT, 9070 (Navi 48)
        assert!(rx9000(0x7590)); // RX 9060 XT (Navi 44)
        assert!(!rx9000(0x744c)); // RX 7900 XTX (Navi 31)
        assert!(!rx9000(0x747e)); // RX 7800 XT (Navi 32)
        assert!(!rx9000(0x73df)); // RX 6700 XT (Navi 22)
    }

    #[test]
    fn values() {
        let on9000 = |v: Option<&str>| parse(v, true);
        let other = |v: Option<&str>| parse(v, false);
        // Unset, empty or off: nothing, on any card.
        assert!(on9000(None).is_empty());
        assert!(on9000(Some(" ")).is_empty());
        assert!(on9000(Some("off")).is_empty());
        assert!(on9000(Some("None")).is_empty());
        // rx9000 / default: on an RX 9000 card only.
        assert_eq!(on9000(Some("rx9000")), vec![RX9000_MESH]);
        assert_eq!(on9000(Some("default")), vec![RX9000_MESH]);
        assert!(other(Some("rx9000")).is_empty());
        // on: any AMD card.
        assert_eq!(other(Some("on")), vec![RX9000_MESH]);
        assert_eq!(other(Some("1")), vec![RX9000_MESH]);
        // Hashes add, once; words not understood are passed over.
        assert_eq!(on9000(Some("rx9000,4CC64E0E379E2541")), vec![RX9000_MESH, ASKED_MESH]);
        assert_eq!(other(Some("rx9000,4cc64e0e379e2541")), vec![ASKED_MESH]);
        assert_eq!(on9000(Some("rx9000,on,06a8af4c912176a2,xyz,1234")), vec![RX9000_MESH]);
    }
}
