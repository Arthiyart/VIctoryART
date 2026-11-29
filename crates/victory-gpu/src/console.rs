//! Which console the title runs on. Titles pick settings (resolution,
//! memory budgets) by it, so the user chooses; Series X unless told.

use std::sync::atomic::{AtomicBool, Ordering};

const GIB: usize = 1 << 30;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Console {
    #[default]
    SeriesX,
    SeriesS,
}

impl Console {
    /// Title memory in bytes: (GPU-optimal, standard). Series X in the
    /// advanced configuration; Series S has one range, counted as standard
    /// (7,776 MiB, the published console-mode figure).
    // shortcut: later system updates gave Series S titles more (amount not
    // published here); the title sizes nothing from this figure
    // (it goes by the device type), so update it if a title does.
    pub const fn title_memory(self) -> (usize, usize) {
        match self {
            Console::SeriesX => (10 * GIB, 7 * GIB / 2),
            Console::SeriesS => (0, 7_776 << 20),
        }
    }

    /// The GPU's pipe configuration, which the addresses of the XOR swizzle
    /// modes follow (textures the title's CPU reads or writes in one).
    pub const fn pipes(self) -> victory_formats::texture::Pipes {
        match self {
            Console::SeriesX => victory_formats::texture::Pipes::SERIES_X,
            Console::SeriesS => victory_formats::texture::Pipes::SERIES_S,
        }
    }

    /// A texture layout on this console: the XOR modes addressed with its
    /// pipes and base swizzle 0, or left without addressing (as before
    /// they had any) with `VICTORY_XOR_SWIZZLE=0`.
    // From cocainebunnylaboratories/cblvictoryvi 925633ccb (the switch is ours).
    pub fn texture(
        self,
        desc: &victory_formats::texture::TextureDesc,
    ) -> Result<victory_formats::texture::Texture, victory_formats::texture::Error> {
        let mut t = victory_formats::texture::Texture::for_gpu(desc, self.pipes(), 0)?;
        if !xor_swizzle() {
            t.refuse_xor();
        }
        Ok(t)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Console::SeriesX => "Xbox Series X",
            Console::SeriesS => "Xbox Series S",
        }
    }
}

/// `VICTORY_XOR_SWIZZLE` (on unless `0`): textures in the pipe and bank XOR
/// modes are detiled for upload and tiled for copy-back; off, they are
/// refused as before.
pub fn xor_swizzle() -> bool {
    #[cfg(windows)]
    {
        crate::toggled!("VICTORY_XOR_SWIZZLE")
    }
    #[cfg(not(windows))]
    {
        std::env::var_os("VICTORY_XOR_SWIZZLE").is_none_or(|v| v != "0")
    }
}

static SERIES_S: AtomicBool = AtomicBool::new(false);

/// Set before the title starts.
pub fn set(console: Console) {
    SERIES_S.store(console == Console::SeriesS, Ordering::Relaxed);
}

pub fn current() -> Console {
    if SERIES_S.load(Ordering::Relaxed) {
        Console::SeriesS
    } else {
        Console::SeriesX
    }
}
