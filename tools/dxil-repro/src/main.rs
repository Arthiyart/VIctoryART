//! `dxil-repro`: makes one translated compute shader's host pipeline the
//! way the game does (`victory-gpu`'s `HostPipeline::new`, compute branch),
//! out of the game, so a driver compiler failure or crash can be
//! reproduced on its own.
//!
//! The root signature is not in the translated container: the game builds
//! it from the translation's bindings (user data, root views, static
//! samplers). So the console container the game saved next to it
//! (`<hash>.compute.cdxil`, `VICTORY_SHADER_SAVE`) is translated again here
//! for those bindings, and the saved `.dxil` itself is what the driver
//! gets.
//!
//! ```text
//! dxil-repro <hash>.compute.dxil [--cdxil <file>] [--fresh] [--debug] [--keep-cache]
//! dxil-repro --batch <dir> [--filter <file of hashes>] [--timeout <s>] [--fresh] [--debug] [--keep-cache]
//! ```
//!
//! `--fresh` gives the driver the translation made here (the translator as
//! built now, with the `VICTORY_*` switches of the environment) instead of
//! the saved `.dxil`; only the `.cdxil` is needed then.
//!
//! Exit codes of one file: 0 made, 1 refused (HRESULT), 2 setup failed,
//! 3 root signature refused; anything else is a crash (the batch mode runs
//! each file in a child process for that).

#[cfg(not(windows))]
fn main() {
    eprintln!("dxil-repro needs Windows (D3D12)");
    std::process::exit(2);
}

#[cfg(windows)]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = match run(&args) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            println!("RESULT SETUP {e}");
            2
        }
    };
    std::process::exit(code);
}

#[cfg(windows)]
struct Options {
    debug: bool,
    keep_cache: bool,
    timeout: u64,
    cdxil: Option<std::path::PathBuf>,
    filter: Option<std::path::PathBuf>,
    /// Compile the fresh translation of the `.cdxil` (the translator as
    /// built now) instead of the saved `.dxil`.
    fresh: bool,
}

#[cfg(windows)]
fn run(args: &[String]) -> Result<i32, String> {
    let mut o = Options {
        debug: false,
        keep_cache: false,
        timeout: 30,
        cdxil: None,
        filter: None,
        fresh: false,
    };
    let mut batch = None;
    let mut file = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or(format!("{name} needs a value"));
        match a.as_str() {
            "--batch" => batch = Some(std::path::PathBuf::from(value("--batch")?)),
            "--filter" => o.filter = Some(value("--filter")?.into()),
            "--cdxil" => o.cdxil = Some(value("--cdxil")?.into()),
            "--timeout" => o.timeout = value("--timeout")?.parse().map_err(|_| "--timeout: seconds")?,
            "--debug" => o.debug = true,
            "--keep-cache" => o.keep_cache = true,
            "--fresh" => o.fresh = true,
            "-h" | "--help" => {
                println!(
                    "dxil-repro <hash>.compute.dxil [--cdxil <file>] [--fresh] [--debug] [--keep-cache]\n\
                     dxil-repro --batch <dir> [--filter <file of hashes>] [--timeout <s>] [--fresh] [--debug] [--keep-cache]"
                );
                return Ok(0);
            }
            s if s.starts_with("--") => return Err(format!("unknown option {s}")),
            s => file = Some(std::path::PathBuf::from(s)),
        }
    }
    match (batch, file) {
        (Some(dir), _) => batch_run(&dir, &o),
        (None, Some(file)) => one(&file, &o),
        (None, None) => Err("give a .dxil file or --batch <dir> (--help)".into()),
    }
}

// --- One file ------------------------------------------------------------

#[cfg(windows)]
mod one_file {
    use victory_shader::emit::{self, HostShader};
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4};
    use windows::core::Interface;

    pub(crate) fn device(debug: bool, keep_cache: bool) -> Result<ID3D12Device, String> {
        // SAFETY: plain D3D12 object creation and queries.
        unsafe {
            if debug {
                let mut layer: Option<ID3D12Debug> = None;
                match D3D12GetDebugInterface(&mut layer) {
                    Ok(()) => layer.iter().for_each(|l| l.EnableDebugLayer()),
                    Err(e) => eprintln!("no D3D12 debug layer: {e}"),
                }
            }
            // The game's own pick (VICTORY_D3D12_ADAPTER, else the first
            // high-performance SM 6.6 adapter, else the default one).
            let device = emit::host::create_preferred_device().map_err(|e| format!("device: {e}"))?;
            let desc = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid()))
                .and_then(|a| a.GetDesc1())
                .ok();
            if let Some(d) = &desc {
                let name = String::from_utf16_lossy(&d.Description);
                println!("adapter: {} (vendor {:#06x})", name.trim_end_matches('\0'), d.VendorId);
            }
            if !keep_cache {
                // Needs developer mode; otherwise the driver's cache stays.
                let set = device.cast::<ID3D12Device9>().and_then(|d9| {
                    d9.ShaderCacheControl(
                        D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_DRIVER_MANAGED,
                        D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE,
                    )
                });
                match set {
                    Ok(()) => println!("driver shader cache: off"),
                    Err(e) => println!("driver shader cache: left on ({e})"),
                }
            }
            // The translator's host settings, as the game sets them
            // (`victory-gpu` host.rs `create`, descriptor/host.rs
            // `probe_view_limit`), so the translation here matches.
            let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
            if device
                .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32)
                .is_ok()
            {
                let amd = desc.as_ref().is_some_and(|d| d.VendorId == 0x1002);
                emit::set_host_max_wave(o1.WaveLaneCountMax);
                emit::set_host_rdna(amd && o1.WaveLaneCountMin == 32 && o1.WaveLaneCountMax == 64);
            }
            let fits = |count: u32| {
                device
                    .CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .is_ok()
            };
            const RAW_TWINS: u32 = 1 << 21;
            let twins = std::env::var_os("VICTORY_RAW_VIEWS").is_none_or(|v| v != "0") && fits(2 * RAW_TWINS);
            if twins {
                emit::set_raw_views(RAW_TWINS);
            }
            let views = if twins {
                RAW_TWINS
            } else if fits(1 << 21) {
                1 << 21
            } else {
                1_000_000
            };
            emit::set_view_heap_limit(views - 1);
            Ok(device)
        }
    }

    /// The game's root signature for one compute shader
    /// (`victory-gpu` pipeline/host.rs, `HostPipeline::new` and
    /// `root_signature`).
    pub(crate) fn root_signature(device: &ID3D12Device, t: &HostShader) -> Result<ID3D12RootSignature, String> {
        let visibility = D3D12_SHADER_VISIBILITY_ALL;
        // `VICTORY_ROOT_SRV_DIRECT=1` in the game: root descriptors.
        let bounded = std::env::var_os("VICTORY_ROOT_SRV_DIRECT").is_none();
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
        let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
        let mut summary = Vec::new();
        let dwords = t.user_data_dwords();
        if dwords > 0 {
            summary.push(format!("constants({dwords})"));
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: emit::USER_DATA_SPACE,
                        Num32BitValues: dwords,
                    },
                },
                ShaderVisibility: visibility,
            });
        }
        for (slots, kind) in [
            (&t.root_cbvs, D3D12_ROOT_PARAMETER_TYPE_CBV),
            (&t.root_srvs, D3D12_ROOT_PARAMETER_TYPE_SRV),
            (&t.root_uavs, D3D12_ROOT_PARAMETER_TYPE_UAV),
        ] {
            for &slot in slots {
                let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                let ours = if uav {
                    slot == emit::SLOT_FAULTS
                } else {
                    slot == emit::SLOT_STRIDES || slot == emit::SLOT_MEMORY
                };
                let letter = if uav { 'u' } else if kind == D3D12_ROOT_PARAMETER_TYPE_SRV { 't' } else { 'b' };
                if (uav || kind == D3D12_ROOT_PARAMETER_TYPE_SRV) && !ours && bounded {
                    ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                        RangeType: if uav { D3D12_DESCRIPTOR_RANGE_TYPE_UAV } else { D3D12_DESCRIPTOR_RANGE_TYPE_SRV },
                        NumDescriptors: 1,
                        BaseShaderRegister: u32::from(slot),
                        RegisterSpace: emit::ROOT_CBV_SPACE,
                        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                            | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                        OffsetInDescriptorsFromTableStart: 0,
                    }));
                    let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last().unwrap();
                    summary.push(format!("table({letter}{slot})"));
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                NumDescriptorRanges: 1,
                                pDescriptorRanges: range,
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                    continue;
                }
                summary.push(format!("root({letter}{slot})"));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: kind,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: u32::from(slot),
                            RegisterSpace: emit::ROOT_CBV_SPACE,
                            Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
        }
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
        // SAFETY: the feature query writes the structure of the given size.
        let aniso_point_mip = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS19,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        }
        .is_ok()
            && options.AnisoFilterWithPointMipSupported.as_bool();
        let samplers: Vec<D3D12_STATIC_SAMPLER_DESC> = t
            .static_samplers
            .iter()
            .enumerate()
            .map(|(n, s)| D3D12_STATIC_SAMPLER_DESC {
                Filter: D3D12_FILTER(s.filter_for_host(aniso_point_mip) as i32),
                AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                MipLODBias: s.mip_lod_bias,
                MaxAnisotropy: s.max_anisotropy,
                ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                MinLOD: s.min_lod,
                MaxLOD: s.max_lod,
                ShaderRegister: n as u32,
                RegisterSpace: emit::SAMPLER_SPACE,
                ShaderVisibility: visibility,
            })
            .collect();
        println!(
            "root signature: [{}] + {} static samplers, heaps directly indexed",
            summary.join(", "),
            samplers.len()
        );
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: params.len() as u32,
                    pParameters: params.as_ptr(),
                    NumStaticSamplers: samplers.len() as u32,
                    pStaticSamplers: samplers.as_ptr(),
                    Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE
                        | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                },
            },
        };
        // SAFETY: the description points at live arrays; the blobs are
        // read before they are released.
        unsafe {
            let mut blob: Option<ID3DBlob> = None;
            let mut error: Option<ID3DBlob> = None;
            if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
                let text = error.map(|b| {
                    String::from_utf8_lossy(std::slice::from_raw_parts(
                        b.GetBufferPointer().cast::<u8>(),
                        b.GetBufferSize(),
                    ))
                    .into_owned()
                });
                return Err(format!("serialize: {e} {}", text.unwrap_or_default()));
            }
            let blob = blob.ok_or("no root signature blob")?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            device.CreateRootSignature(0, bytes).map_err(|e| format!("CreateRootSignature: {e}"))
        }
    }

    pub(crate) fn pipeline(
        device: &ID3D12Device,
        root: &ID3D12RootSignature,
        dxil: &[u8],
    ) -> windows::core::Result<ID3D12PipelineState> {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(root) },
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() },
            ..Default::default()
        };
        // SAFETY: the description points at live data.
        unsafe { device.CreateComputePipelineState(&desc) }
    }

    /// The debug layer's messages, if it is on.
    pub(crate) fn messages(device: &ID3D12Device) {
        let Ok(q) = device.cast::<ID3D12InfoQueue>() else { return };
        // SAFETY: each message is read into a buffer of the size asked for.
        unsafe {
            for i in 0..q.GetNumStoredMessages() {
                let mut size = 0usize;
                if q.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buf = vec![0u64; size.div_ceil(8)];
                let m = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if q.GetMessage(i, Some(m), &mut size).is_ok() {
                    let m = &*m;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    println!("d3d12: {}", String::from_utf8_lossy(text).trim_end_matches('\0'));
                }
            }
        }
    }
}

#[cfg(windows)]
fn one(file: &std::path::Path, o: &Options) -> Result<i32, String> {
    use std::io::Write;
    let saved = std::fs::read(file);
    if !o.fresh && let Err(e) = &saved {
        return Err(format!("{}: {e}", file.display()));
    }
    let cdxil = o.cdxil.clone().unwrap_or_else(|| {
        let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let stem = name.strip_suffix(".dxil").unwrap_or(&name);
        file.with_file_name(format!("{stem}.cdxil"))
    });
    let console = std::fs::read(&cdxil)
        .map_err(|e| format!("{} (the console container, for the root signature): {e}", cdxil.display()))?;
    let device = one_file::device(o.debug, o.keep_cache)?;
    let t = victory_shader::emit::translate(&console).map_err(|e| format!("translate {}: {e}", cdxil.display()))?;
    let dxil = match saved {
        Ok(saved) if t.dxil == saved => {
            println!("translated again: identical to the saved .dxil");
            saved
        }
        Ok(saved) if !o.fresh => {
            println!(
                "translated again: differs from the saved .dxil ({} vs {} bytes); the saved one is used",
                t.dxil.len(),
                saved.len()
            );
            saved
        }
        _ => {
            println!("translated again ({} bytes); the fresh translation is used", t.dxil.len());
            t.dxil.clone()
        }
    };
    println!("shader: {} ({} bytes)", file.display(), dxil.len());
    let root = match one_file::root_signature(&device, &t) {
        Ok(r) => r,
        Err(e) => {
            println!("RESULT ROOTSIG {e}");
            one_file::messages(&device);
            return Ok(3);
        }
    };
    println!("CreateComputePipelineState ...");
    let _ = std::io::stdout().flush();
    let start = std::time::Instant::now();
    let made = one_file::pipeline(&device, &root, &dxil);
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    match made {
        Ok(_) => {
            println!("RESULT OK ({ms:.0} ms)");
            Ok(0)
        }
        Err(e) => {
            println!("RESULT ERROR {:#010x} {} ({ms:.0} ms)", e.code().0 as u32, e.message());
            one_file::messages(&device);
            Ok(1)
        }
    }
}

// --- Batch ---------------------------------------------------------------

#[cfg(windows)]
fn batch_run(dir: &std::path::Path, o: &Options) -> Result<i32, String> {
    use std::io::Read;
    use std::process::{Command, Stdio};
    let filter: Option<std::collections::HashSet<String>> = match &o.filter {
        Some(f) => Some(
            std::fs::read_to_string(f)
                .map_err(|e| format!("{}: {e}", f.display()))?
                .lines()
                .filter_map(|l| l.split_whitespace().next())
                .map(|h| h.split('.').next().unwrap_or(h).to_ascii_lowercase())
                .filter(|h| !h.is_empty() && !h.starts_with('#'))
                .collect(),
        ),
        None => None,
    };
    let mut files: Vec<(String, std::path::PathBuf)> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let hash = name.strip_suffix(".compute.dxil")?.to_ascii_lowercase();
            Some((hash, e.path()))
        })
        .filter(|(h, _)| filter.as_ref().is_none_or(|f| f.contains(h)))
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(format!("no matching *.compute.dxil in {}", dir.display()));
    }
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut counts = std::collections::BTreeMap::<&str, usize>::new();
    let total = files.len();
    for (n, (hash, path)) in files.iter().enumerate() {
        let mut cmd = Command::new(&exe);
        cmd.arg(path).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        if o.debug {
            cmd.arg("--debug");
        }
        if o.keep_cache {
            cmd.arg("--keep-cache");
        }
        if o.fresh {
            cmd.arg("--fresh");
        }
        let start = std::time::Instant::now();
        let mut child = cmd.spawn().map_err(|e| format!("spawn: {e}"))?;
        let reader = |mut r: Box<dyn Read + Send>| {
            std::thread::spawn(move || {
                let mut s = String::new();
                let _ = r.read_to_string(&mut s);
                s
            })
        };
        let out = reader(Box::new(child.stdout.take().unwrap()));
        let err = reader(Box::new(child.stderr.take().unwrap()));
        let status = loop {
            match child.try_wait() {
                Ok(Some(s)) => break Some(s),
                Ok(None) if start.elapsed().as_secs() >= o.timeout => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                Ok(None) => std::thread::sleep(std::time::Duration::from_millis(20)),
                Err(e) => return Err(format!("wait: {e}")),
            }
        };
        let secs = start.elapsed().as_secs_f64();
        let out = out.join().unwrap_or_default();
        let err = err.join().unwrap_or_default();
        let result = out.lines().find_map(|l| l.strip_prefix("RESULT ")).unwrap_or("").to_string();
        let (kind, detail) = match status.and_then(|s| s.code()) {
            None => ("TIMEOUT", format!("killed after {}s", o.timeout)),
            Some(0) => ("ok", String::new()),
            Some(1) => ("error", result.trim_start_matches("ERROR ").to_string()),
            Some(2) => ("setup", result.trim_start_matches("SETUP ").to_string()),
            Some(3) => ("rootsig", result.trim_start_matches("ROOTSIG ").to_string()),
            Some(101) => ("panic", err.lines().find(|l| l.contains("panicked")).unwrap_or("").to_string()),
            Some(c) => {
                let c = c as u32;
                let name = match c {
                    0xC000_0005 => " access violation",
                    0xC000_001D => " illegal instruction",
                    0xC000_00FD => " stack overflow",
                    0xC000_0409 => " stack buffer overrun / fail fast",
                    0xC000_0374 => " heap corruption",
                    0x8000_0003 => " breakpoint",
                    _ => "",
                };
                let reached = if out.contains("CreateComputePipelineState ...") {
                    " in CreateComputePipelineState"
                } else {
                    " before CreateComputePipelineState"
                };
                ("CRASH", format!("{c:#010x}{name}{reached}"))
            }
        };
        *counts.entry(kind).or_default() += 1;
        println!("[{}/{total}] {hash} {kind} {detail} ({secs:.1}s)", n + 1);
    }
    let summary: Vec<String> = counts.iter().map(|(k, v)| format!("{k} {v}")).collect();
    println!("summary: {total} shaders: {}", summary.join(", "));
    Ok(0)
}
