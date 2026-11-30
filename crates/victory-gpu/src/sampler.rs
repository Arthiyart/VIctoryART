//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;

/// Caps the console samplers' anisotropic filtering (`VICTORY_MAX_ANISO`,
/// 1..=16; unset: 16, no cap). Only the samplers made here (the sampler
/// heap's); static samplers and cached translations are untouched. Meant for
/// small cards (LITE runs 4 on a GTX 1650).
/// From vix0e0e/VIctory-LITE 9f9de3100 (crates/victory-gpu/src/sampler.rs).
fn max_aniso() -> u32 {
    static CAP: OnceLock<u32> = OnceLock::new();
    *CAP.get_or_init(|| {
        let cap = std::env::var("VICTORY_MAX_ANISO")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map(|v| v.clamp(1, 16))
            .unwrap_or(16);
        if cap < 16 {
            tracing::warn!(max_aniso = cap, "anisotropic filtering cap active (VICTORY_MAX_ANISO)");
        }
        cap
    })
}

fn clamp_aniso(anisotropy: u32, cap: u32) -> u32 {
    anisotropy.clamp(1, cap.clamp(1, 16))
}

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// Host address modes.
    address: [u32; 3],
    anisotropy: u32,
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
}

impl Fields {
    /// `aniso_point_mip`: the host filters anisotropically with point mips
    /// ([`aniso_point_mip`]).
    fn host(&self, aniso_point_mip: bool) -> D3D12_SAMPLER_DESC {
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        let aniso = self.mag >= 2 || self.min >= 2;
        // The console compares when the instruction says so, with the
        // sampler's function; the host needs a comparison sampler for that.
        // A sampler given a real test (less ... greater-or-equal) is one;
        // never, always and none are plain samplers.
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare);
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            // Anisotropic with point mips where the host has it, as for
            // static samplers (`victory_shader::emit::StaticSampler`);
            // else with linear mips, the nearest.
            // From 0xkn0wh3r3 (Vice-Tay) dbfb5a9.
            0x54 | u32::from(self.mip == 2 || !aniso_point_mip)
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        let min_lod = finite_lod(self.min_lod, 0.0);
        // Without a mip filter the console clamps sampling to `min_lod`.
        let max_lod = if self.mip == 0 {
            min_lod
        } else {
            finite_lod(self.max_lod, min_lod).max(min_lod)
        };
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
            AddressU: address_mode(self.address[0]),
            AddressV: address_mode(self.address[1]),
            AddressW: address_mode(self.address[2]),
            MipLODBias: if self.bias.is_nan() {
                0.0
            } else {
                self.bias
                    .clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX)
            },
            MaxAnisotropy: if aniso {
                clamp_aniso(self.anisotropy, max_aniso())
            } else {
                1
            },
            ComparisonFunc: if reduction == 1 {
                D3D12_COMPARISON_FUNC(self.compare as i32)
            } else {
                D3D12_COMPARISON_FUNC_NEVER
            },
            BorderColor: self.border,
            MinLOD: min_lod,
            MaxLOD: max_lod,
        }
    }
}

/// Whether heap samplers filter anisotropically with point mips: the host
/// GPU can (`D3D12_OPTIONS19`, optional; asked once, and older runtimes do
/// not know the query, which means no) and `VICTORY_ANISO_POINT_MIPS` is
/// not `0` (then linear mips, as before). From Vice-Tay dbfb5a9.
pub(crate) fn aniso_point_mip(device: &ID3D12Device) -> bool {
    static SUPPORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::toggled!("VICTORY_ANISO_POINT_MIPS")
        && *SUPPORTED.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
            // SAFETY: the feature query writes the structure of the given size.
            unsafe {
                device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS19,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            }
            .is_ok()
                && options.AnisoFilterWithPointMipSupported.as_bool()
        })
}

/// Maps a console address mode (`1..=5`) to host D3D12, falling back to `CLAMP`.
fn address_mode(mode: u32) -> D3D12_TEXTURE_ADDRESS_MODE {
    match mode {
        1..=5 => D3D12_TEXTURE_ADDRESS_MODE(mode as i32),
        _ => D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
    }
}

/// Sanitizes an LOD bound for D3D12, substituting `fallback` for `NaN` and clamping infinities.
fn finite_lod(value: f32, fallback: f32) -> f32 {
    if value.is_nan() {
        fallback
    } else {
        value.clamp(-D3D12_FLOAT32_MAX, D3D12_FLOAT32_MAX)
    }
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words.
/// `aniso_point_mip`: as [`aniso_point_mip`] says.
pub(crate) fn console(words: &[u32; 27], aniso_point_mip: bool) -> D3D12_SAMPLER_DESC {
    let f = |i: usize| f32::from_bits(words[i]);
    Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: f(11),
        anisotropy: words[13],
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
    .host(aniso_point_mip)
}

/// `VICTORY_ANISO=<2..16>` (unset: off): the least anisotropy of the
/// sampler heap's plain filtering samplers with a range of mips (trilinear
/// ones become anisotropic). Point, comparison, minimum/maximum and
/// single-mip samplers (look-up tables, post-processing) are untouched, as
/// are static samplers and immediate samplers in shader code.
/// `VICTORY_MAX_ANISO` still caps it.
/// From ITzNomadic/VIctory ce8f46eb6 (crates/victory-gpu/src/sampler.rs).
fn forced_aniso() -> Option<u32> {
    static SET: OnceLock<Option<u32>> = OnceLock::new();
    *SET.get_or_init(|| {
        let v = parse_aniso(std::env::var("VICTORY_ANISO").ok().as_deref());
        if let Some(aniso) = v {
            tracing::warn!(aniso, "material sampler anisotropy floor active (VICTORY_ANISO)");
        }
        v
    })
}

fn parse_aniso(spec: Option<&str>) -> Option<u32> {
    spec.and_then(|s| s.trim().parse::<u32>().ok()).filter(|&v| v >= 2).map(|v| v.clamp(2, 16))
}

/// `VICTORY_MIP_BIAS=<bias>` (unset: off; -3..3, e.g. `-0.45`): added to the
/// LOD bias of the same samplers [`forced_aniso`] picks (sharper mips when
/// negative). From ITzNomadic/VIctory ce8f46eb6.
fn extra_mip_bias() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let v = parse_mip_bias(std::env::var("VICTORY_MIP_BIAS").ok().as_deref());
        if v != 0.0 {
            tracing::warn!(bias = v, "material sampler mip LOD bias active (VICTORY_MIP_BIAS)");
        }
        v
    })
}

fn parse_mip_bias(spec: Option<&str>) -> f32 {
    spec.and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && v.abs() > 1e-4)
        .map_or(0.0, |v| v.clamp(-3.0, 3.0))
}

/// [`forced_aniso`] and [`extra_mip_bias`] applied to `desc`: only plain
/// trilinear (0x15) or anisotropic (0x54 point mips, 0x55 linear mips)
/// samplers with more than one mip. A trilinear one raised to anisotropic
/// keeps linear mips (0x55). `cap`: [`max_aniso`].
fn tune_fields(desc: &mut D3D12_SAMPLER_DESC, aniso: Option<u32>, bias: f32, cap: u32) {
    let f = desc.Filter.0 as u32;
    let plain = f == 0x15 || f == 0x54 || f == 0x55;
    let multi_mip = desc.MaxLOD > desc.MinLOD + 0.5;
    if !plain || !multi_mip {
        return;
    }
    if let Some(floor) = aniso {
        if f == 0x15 {
            desc.Filter = D3D12_FILTER(0x55);
        }
        desc.MaxAnisotropy = clamp_aniso(desc.MaxAnisotropy.max(floor), cap);
    }
    if bias != 0.0 {
        let base = if desc.MipLODBias.is_finite() { desc.MipLODBias } else { 0.0 };
        desc.MipLODBias = (base + bias).clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX);
    }
}

/// A heap sampler as the host makes it, with `VICTORY_ANISO` and
/// `VICTORY_MIP_BIAS` applied (both off by default: then `desc` as given).
/// From ITzNomadic/VIctory ce8f46eb6.
pub(crate) fn tune(desc: &mut D3D12_SAMPLER_DESC) {
    let (aniso, bias) = (forced_aniso(), extra_mip_bias());
    if aniso.is_none() && bias == 0.0 {
        return;
    }
    let before = (desc.Filter.0, desc.MaxAnisotropy, desc.MipLODBias.to_bits());
    tune_fields(desc, aniso, bias, max_aniso());
    if (desc.Filter.0, desc.MaxAnisotropy, desc.MipLODBias.to_bits()) != before {
        static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n == 1 || n == 16 || n == 256 {
            tracing::info!(
                upgraded = n,
                aniso = desc.MaxAnisotropy,
                bias = desc.MipLODBias,
                "tuned heap material samplers (VICTORY_ANISO / VICTORY_MIP_BIAS)"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn console_descriptions_decode() {
        let mut w = [0u32; 27];
        w[1] = 1; // bilinear magnification
        w[2] = 0; // point minification
        w[3] = 2; // linear mips
        w[6..9].copy_from_slice(&[3, 3, 3]);
        w[10] = 1000.0f32.to_bits();
        let d = console(&w, true);
        assert_eq!(d.Filter.0, 0x5, "min point, mag and mip linear");
        assert_eq!(d.AddressW, D3D12_TEXTURE_ADDRESS_MODE_CLAMP);
        assert_eq!(d.MaxLOD, 1000.0);
        // A less-or-equal test makes a comparison sampler; never does not.
        w[16] = 4;
        assert_eq!(console(&w, true).Filter.0, 0x85);
        assert_eq!(console(&w, true).ComparisonFunc, D3D12_COMPARISON_FUNC_LESS_EQUAL);
        w[16] = 1;
        assert_eq!(console(&w, true).Filter.0, 0x5);
    }

    /// Anisotropic samplers keep their mip filter: point mips where the
    /// host has anisotropic point-mip filtering (as static samplers do),
    /// linear mips where it has not; comparison and min/max reduction
    /// stay. From Vice-Tay dbfb5a9.
    #[test]
    fn anisotropic_samplers_keep_point_mips_where_the_host_can() {
        let mut w = [0u32; 27];
        w[1] = 3; // anisotropic bilinear magnification
        w[2] = 3; // and minification
        w[13] = 8;
        for (mip, supported, filter) in [
            (1, true, 0x54),
            (1, false, 0x55),
            (2, true, 0x55),
            (2, false, 0x55),
            (0, true, 0x54),
        ] {
            w[3] = mip;
            let d = console(&w, supported);
            assert_eq!(d.Filter.0, filter, "mip filter {mip}, point-mip support {supported}");
            assert_eq!(d.MaxAnisotropy, 8);
        }
        w[3] = 1;
        w[16] = 4; // less or equal: a comparison sampler
        assert_eq!(console(&w, true).Filter.0, 0xd4);
        assert_eq!(console(&w, false).Filter.0, 0xd5);
        w[16] = 0;
        w[5] = 2; // maximum reduction
        assert_eq!(console(&w, true).Filter.0, 0x1d4);
        assert_eq!(console(&w, false).Filter.0, 0x1d5);
        w[5] = 1; // minimum reduction
        assert_eq!(console(&w, true).Filter.0, 0x154);
        assert_eq!(console(&w, false).Filter.0, 0x155);
    }

    /// From vix0e0e/VIctory-LITE 9f9de3100.
    #[test]
    fn anisotropy_cap_stays_in_d3d12_bounds() {
        assert_eq!(clamp_aniso(16, 4), 4);
        assert_eq!(clamp_aniso(2, 4), 2);
        assert_eq!(clamp_aniso(0, 4), 1);
        assert_eq!(clamp_aniso(32, 16), 16);
        assert_eq!(clamp_aniso(8, 0), 1);
        assert_eq!(clamp_aniso(8, 99), 8);
    }

    /// The host takes the anisotropic samplers it says it can filter: a
    /// point-mip one where it has the feature, made in a sampler heap of
    /// ours, leaves the device as it was. From Vice-Tay dbfb5a9.
    #[test]
    fn the_host_takes_its_anisotropic_samplers() {
        let Some(host) = crate::host::host() else {
            eprintln!("skipped: no host GPU here");
            return;
        };
        let supported = aniso_point_mip(&host.device);
        let mut w = [0u32; 27];
        (w[1], w[2], w[3], w[13]) = (3, 3, 1, 16);
        let desc = console(&w, supported);
        assert_eq!(desc.Filter.0, if supported { 0x54 } else { 0x55 });
        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            NumDescriptors: 1,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY: plain creation; the slot is the heap's first.
        unsafe {
            let heap: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&heap_desc).unwrap();
            host.device.CreateSampler(&desc, heap.GetCPUDescriptorHandleForHeapStart());
            assert!(host.device.GetDeviceRemovedReason().is_ok(), "point-mip support {supported}");
        }
        eprintln!("made an anisotropic sampler, filter {:#x}", desc.Filter.0);
    }

    #[test]
    fn mip_none_clamps_to_min_lod_and_inverted_lod_range_clamps() {
        let mut w = [0u32; 27];
        w[3] = 0; // mip none
        w[9] = 3.0f32.to_bits();
        w[10] = 8.0f32.to_bits();
        let d = console(&w, true);
        assert_eq!((d.MinLOD, d.MaxLOD), (3.0, 3.0));

        w[9] = f32::NAN.to_bits();
        w[10] = 8.0f32.to_bits();
        let d = console(&w, true);
        assert_eq!((d.MinLOD, d.MaxLOD), (0.0, 0.0));

        w[9] = f32::INFINITY.to_bits();
        w[10] = 8.0f32.to_bits();
        let d = console(&w, true);
        assert_eq!((d.MinLOD, d.MaxLOD), (D3D12_FLOAT32_MAX, D3D12_FLOAT32_MAX));

        w[3] = 2; // linear mips
        w[9] = 4.0f32.to_bits();
        w[10] = 1.0f32.to_bits();
        let d = console(&w, true);
        assert_eq!((d.MinLOD, d.MaxLOD), (4.0, 4.0));

        w[9] = f32::NAN.to_bits();
        w[10] = f32::INFINITY.to_bits();
        let d = console(&w, true);
        assert_eq!((d.MinLOD, d.MaxLOD), (0.0, D3D12_FLOAT32_MAX));

        w[9] = 2.5f32.to_bits();
        w[10] = f32::NAN.to_bits();
        let d = console(&w, true);
        assert_eq!((d.MinLOD, d.MaxLOD), (2.5, 2.5));

        w[9] = f32::NEG_INFINITY.to_bits();
        w[10] = f32::NEG_INFINITY.to_bits();
        let d = console(&w, true);
        assert_eq!(
            (d.MinLOD, d.MaxLOD),
            (-D3D12_FLOAT32_MAX, -D3D12_FLOAT32_MAX)
        );
    }

    #[test]
    fn bias_address_and_comparison_stay_in_host_bounds() {
        let mut w = [0u32; 27];
        w[6..9].copy_from_slice(&[0, 6, 3]);
        w[11] = 24.0f32.to_bits();
        w[16] = 99;
        let d = console(&w, true);
        assert_eq!(d.MipLODBias, D3D12_MIP_LOD_BIAS_MAX);
        assert_eq!(
            [d.AddressU, d.AddressV, d.AddressW],
            [D3D12_TEXTURE_ADDRESS_MODE_CLAMP; 3]
        );
        assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);

        w[11] = (-24.0f32).to_bits();
        w[5] = 1; // minimum reduction
        w[16] = 4; // less-or-equal, ignored when reduction != 1
        let d = console(&w, true);
        assert_eq!(d.MipLODBias, D3D12_MIP_LOD_BIAS_MIN);
        assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);

        w[11] = f32::NAN.to_bits();
        w[5] = 0; // plain mode, reduction == 1 from compare == 4
        w[6..9].copy_from_slice(&[1, 4, 5]);
        w[16] = 4;
        let d = console(&w, true);
        assert_eq!(d.MipLODBias, 0.0);
        assert_eq!(
            [d.AddressU, d.AddressV, d.AddressW],
            [
                D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                D3D12_TEXTURE_ADDRESS_MODE_BORDER,
                D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE,
            ]
        );
        assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_LESS_EQUAL);
    }

    #[test]
    fn tuning_touches_only_plain_samplers_with_mips() {
        // From ITzNomadic/VIctory ce8f46eb6.
        let desc = |filter: i32, max_lod: f32| D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER(filter),
            MaxAnisotropy: 1,
            MinLOD: 0.0,
            MaxLOD: max_lod,
            ..Default::default()
        };
        // Trilinear with mips: anisotropic (linear mips) and biased.
        let mut d = desc(0x15, 12.0);
        tune_fields(&mut d, Some(16), -0.5, 16);
        assert_eq!((d.Filter.0, d.MaxAnisotropy, d.MipLODBias), (0x55, 16, -0.5));
        // Anisotropic with point mips keeps them; the cap holds.
        let mut d = desc(0x54, 12.0);
        d.MaxAnisotropy = 2;
        tune_fields(&mut d, Some(16), 0.0, 8);
        assert_eq!((d.Filter.0, d.MaxAnisotropy, d.MipLODBias), (0x54, 8, 0.0));
        // One mip, comparison, point, bilinear-with-linear-mips-on-mag only: untouched.
        for (filter, max_lod) in [(0x15, 0.0), (0x95, 10.0), (0x00, 10.0), (0x05, 10.0)] {
            let mut d = desc(filter, max_lod);
            tune_fields(&mut d, Some(16), -0.5, 16);
            assert_eq!((d.Filter.0, d.MaxAnisotropy, d.MipLODBias), (filter, 1, 0.0));
        }
        assert_eq!(parse_aniso(Some("16")), Some(16));
        assert_eq!(parse_aniso(Some("1")), None);
        assert_eq!(parse_aniso(Some("64")), Some(16));
        assert_eq!(parse_aniso(None), None);
        assert_eq!(parse_mip_bias(Some("-0.45")), -0.45);
        assert_eq!(parse_mip_bias(Some("-9")), -3.0);
        assert_eq!(parse_mip_bias(Some("x")), 0.0);
    }
}
