//! Host work that a host library records into a title's command list in
//! place of a console one (the host's FidelityFX upscaler, say): the host
//! device, a title texture's host copy in the state the library is told,
//! and the host list itself.

use windows::Win32::Graphics::Direct3D12::{
    ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource,
};

use crate::object::This;

/// The host D3D12 device, created on first use; `None` without a host GPU.
pub fn host_device() -> Option<ID3D12Device> {
    crate::host::host().map(|h| h.device.clone())
}

/// The active host list for one synchronous external recording call.
pub struct Recording<'a>(&'a crate::host::HostList);

impl Recording<'_> {
    /// Move a title texture to the state the provider will see. The list
    /// holds the backing resource through submission.
    pub fn texture(&self, resource: This, state: u32) -> Option<(ID3D12Resource, u32)> {
        let texture = crate::resource::host_resource(resource)?.clone();
        crate::list::ensure_state(self.0, resource, state);
        let state = crate::host::legal_state(&texture, state);
        Some((texture, state))
    }

    /// Prepare aliases, mip uploads and depth twins like a compute SRV.
    pub fn prepare_input(&self, resource: This) -> Option<()> {
        let texture = crate::resource::host_resource(resource)?;
        let aliased = crate::resource::alias_of(resource)
            .is_some_and(|source| crate::texture::alias(self.0, resource, source.get()));
        if !aliased && crate::texture::title_written(texture) {
            crate::texture::upload_from(self.0, resource, 0);
        }
        self.0.twin_use(resource, false, false);
        Some(())
    }

    /// After an upscaling the provider recorded: its depth and motion vectors
    /// (host textures in the states given, left in them) and camera, for FSR 3
    /// frame generation at the next present ([`crate::framegen`]); nothing
    /// unless it is on. From readmet3xt-lab/foxhound 7e587454e.
    pub fn note_framegen(
        &self,
        depth: (&ID3D12Resource, u32),
        motion: (&ID3D12Resource, u32),
        camera: crate::framegen::Camera,
    ) {
        crate::framegen::note(self.0, depth, motion, camera);
    }

    /// Access flushes any pending host barriers before the provider runs.
    pub fn commands(&self) -> &ID3D12GraphicsCommandList {
        &self.0.list
    }
}

/// The producer recorded its output on the host's command list.
pub fn output_written(resource: This) {
    crate::texture::host_written(resource);
}

/// Settle submitted title work before releasing a provider's private GPU resources.
pub fn finish_submitted() {
    crate::queue::before_sync();
    crate::host::settle_for_fence();
}

/// Runs `f` with the host list behind the title list `list` (open for
/// recording); `None` without one. What `f` binds (descriptor heaps, root
/// signatures, pipeline) is replaced before the list's next draw or
/// dispatch.
pub fn record<R>(list: This, f: impl FnOnce(&Recording<'_>) -> R) -> Option<R> {
    let list = crate::list::thin::for_external(list)?;
    let mut out = None;
    crate::list::with_state(list, |host, state| {
        host.prof_own(crate::host::gpuprof::Own::Upscaler);
        out = Some(f(&Recording(host)));
        state.external_compute();
    });
    out
}

/// As [`record`], at this place of the title list `list` but perhaps later:
/// with `VICTORY_THIN=1` when its calls are translated, by a thread of ours,
/// in their order, so that the title does not wait at the call for the
/// translation of what it recorded before; otherwise now. What `f` binds is
/// replaced before the list's next draw or dispatch. False if the list
/// records nowhere. From caiocpl/victory-low-end 094c272a08.
pub fn record_later(list: This, f: impl FnOnce(&Recording<'_>) + Send + 'static) -> bool {
    crate::list::external(
        list,
        Box::new(move |host| {
            host.prof_own(crate::host::gpuprof::Own::Upscaler);
            f(&Recording(host));
            true
        }),
    )
}

/// Whether a host library's work goes in with [`record_later`]
/// (`VICTORY_EXTERNAL_LATER=1`; off by default) rather than [`record`]: the
/// title's thread that records the upscaling waited at the call for every
/// call of its list before to be translated (upstream 42 ms a frame there).
/// Read once, never switched while the title runs: a call at [`record`] that
/// holds a lock while it waits for its list's translation would wait for
/// ever on work written down before that takes the same lock. From
/// caiocpl/victory-low-end 094c272a08 (on by default there).
pub fn later() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_EXTERNAL_LATER"))
}
