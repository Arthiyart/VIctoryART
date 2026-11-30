// Embeds the application manifest (common controls 6, per-monitor DPI
// awareness) with the MSVC linker: no resource compiler, no extra crate.
fn main() {
    println!("cargo:rerun-if-changed=VIctory-Launcher.manifest");
    let target = std::env::var("TARGET").unwrap_or_default();
    if target.contains("windows") && target.contains("msvc") {
        let dir = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
        let manifest = std::path::Path::new(&dir).join("VIctory-Launcher.manifest");
        println!("cargo:rustc-link-arg-bins=/MANIFEST:EMBED");
        println!(
            "cargo:rustc-link-arg-bins=/MANIFESTINPUT:{}",
            manifest.display()
        );
    }
}
