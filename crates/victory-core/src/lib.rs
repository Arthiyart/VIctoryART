//! Shared plumbing for every VIctory crate and tool.
//!
//! * [`config`]: where the user's files live (never inside the repository).
//! * [`policy`]: the runtime half of rule #1, refusing to write
//!   game-derived data into the source tree.
//! * [`logging`]: one tracing setup for all binaries.
//! * [`oom`]: the allocator that says so when memory runs out.
//! * [`bigalloc`]: big blocks outside the process heap's lock.

pub mod bigalloc;
pub mod config;
pub mod logging;
#[cfg(windows)]
pub mod oom;
pub mod policy;

pub use config::Config;
pub use policy::{PolicyError, ensure_outside_repo};
