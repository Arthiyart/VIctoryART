//! The bytes of a shader container, kept in memory or, with
//! `VICTORY_SHADER_SPILL=1` (off by default), in a file until a pipeline
//! needs them.
//!
//! The title passes a container with each pipeline it creates, and
//! [`super::shader`] keeps one copy per content for the whole run. A run
//! kept 19,126 of them (188 MB) and translated 2,704: the title creates some
//! 60,000 pipelines and draws with a few thousand, so most containers are
//! never read again. Any of them may still be: a pipeline is made when a
//! draw first wants it, which may be an hour into the run, and then its
//! containers are translated, read for their programs and written to the
//! pipeline book.
//!
//! So with the switch on, a container that is not a compute program's is
//! written at creation to a file of the process's own, and only its BLAKE3,
//! its length and where it lies in the file are kept. The first read brings
//! the bytes back for good (a container read once is one a pipeline uses: it
//! is read again for its twin under the sample mask, the programs, the GPU
//! profile) and checks them against the BLAKE3: bytes that differ are never
//! handed out. The pipeline book writes a spilled container from the file
//! without keeping it ([`Container::copy`]).
//!
//! The file lies in the cache folder (`containers` beside `shaders` and
//! `pipelines`, [`set_folder`]; else the system's temporary folder), is
//! opened by this process alone with `FILE_FLAG_DELETE_ON_CLOSE`, and is
//! deleted when its handle closes: at exit, however the process ends. Not
//! marked temporary: the system writes its pages out to the disk within
//! seconds and keeps them as standby memory it can take back at once,
//! rather than dirty pages held until memory runs short. What was private
//! memory of the process (counted in its commit) becomes the file system's
//! cache.
//!
//! Compute programs' containers stay in memory: every pipeline the title
//! creates with one has its bytes read at creation (program names, the ray
//! tracing passes, the structure builder), and reading them back each time
//! would cost more than they hold.
//!
//! With the switch off every container is kept in memory, as before.
//!
//! From zortos293/XSEmu 33b09a8c + 4bd418e6 (zortos293,
//! `VICTORY_CONTAINERS_LEAN`), GPL-3.0-or-later; adapted: off by default, the
//! file in the cache folder, opened delete-on-close without a new crate.

use std::borrow::Cow;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

/// Containers written to the file and their bytes, and how many of them
/// (and their bytes) were read back and kept.
static SPILLED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Containers in the file and their bytes, and those read back and kept.
pub(crate) fn spilled() -> [u64; 4] {
    SPILLED.each_ref().map(|c| c.load(Relaxed))
}

/// `VICTORY_SHADER_SPILL=1`: containers in a file until needed.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SHADER_SPILL").is_ok_and(|v| v.trim() == "1"))
}

/// Where the file goes: set once, from the cache's folders
/// (`super::use_pipeline_cache`).
static FOLDER: OnceLock<PathBuf> = OnceLock::new();

/// The folder the file is made in (before the first container comes).
pub(crate) fn set_folder(dir: PathBuf) {
    let _ = FOLDER.set(dir);
}

/// A shader container's bytes, shared by a shader and its twin under the
/// sample mask.
pub(crate) struct Container {
    /// Its BLAKE3: the shader table's key, and what bytes read back must have.
    full: [u8; 32],
    len: usize,
    /// The bytes, once in memory: from the start when they are not put in
    /// the file, else from the first read on.
    here: OnceLock<Box<[u8]>>,
    /// Where they lie in the file.
    at: Option<u64>,
}

/// Whether a container of `stage` leaves memory with the switch on: all but
/// compute programs, whose bytes every creation of their pipelines reads.
pub(crate) fn leaves_memory(stage: &str) -> bool {
    stage != "compute"
}

impl Container {
    /// A container of `stage` with `bytes`, whose BLAKE3 is `full`: in the
    /// file if the switch is on, the stage's may leave memory and the write
    /// succeeds; else in memory (counted in `super::KEPT[1]`).
    pub(crate) fn new(stage: &str, bytes: &[u8], full: [u8; 32]) -> Arc<Container> {
        let at = (on() && leaves_memory(stage) && !bytes.is_empty()).then(|| file().and_then(|f| put(f, bytes))).flatten();
        let here = OnceLock::new();
        match at {
            Some(_) => {
                SPILLED[0].fetch_add(1, Relaxed);
                SPILLED[1].fetch_add(bytes.len() as u64, Relaxed);
            }
            None => {
                let _ = here.set(bytes.into());
                super::KEPT[1].fetch_add(bytes.len() as u64, Relaxed);
            }
        }
        Arc::new(Container { full, len: bytes.len(), here, at })
    }

    /// A container said to be in the file where nothing can be read back: a test's.
    #[cfg(test)]
    pub(crate) fn unreadable(len: usize) -> Arc<Container> {
        Arc::new(Container { full: [0; 32], len, here: OnceLock::new(), at: Some(u64::MAX - 1) })
    }

    /// The bytes, read back from the file (and kept from then on) the first
    /// time they are asked for. Bytes that cannot be read back or do not have
    /// the container's BLAKE3 are said in the log and are empty: the container
    /// then does not parse, and its pipelines' draws are dropped as an
    /// untranslatable shader's are.
    pub(crate) fn bytes(&self) -> &[u8] {
        self.here.get_or_init(|| {
            let back = self.read_back().unwrap_or_default();
            SPILLED[2].fetch_add(1, Relaxed);
            SPILLED[3].fetch_add(back.len() as u64, Relaxed);
            super::KEPT[1].fetch_add(back.len() as u64, Relaxed);
            back.into_boxed_slice()
        })
    }

    /// The bytes for one use, not kept in memory when they are in the file
    /// (the pipeline book writes each container once). Empty if they cannot
    /// be read back.
    pub(crate) fn copy(&self) -> Cow<'_, [u8]> {
        match self.here.get() {
            Some(bytes) => Cow::Borrowed(bytes),
            None => Cow::Owned(self.read_back().unwrap_or_default()),
        }
    }

    fn read_back(&self) -> Option<Vec<u8>> {
        let at = self.at?;
        let back = file().and_then(|f| get(f, at, self.len, &self.full));
        if back.is_none() {
            tracing::warn!(
                hash = %blake3::Hash::from_bytes(self.full).to_hex(),
                at,
                len = self.len,
                "VICTORY_SHADER_SPILL: a shader container could not be read back from its file; its pipelines' draws are dropped"
            );
        }
        back
    }

    /// Its BLAKE3.
    pub(crate) fn full(&self) -> &[u8; 32] {
        &self.full
    }

    /// Its length in bytes, wherever the bytes are (never reads them back).
    pub(crate) fn len(&self) -> usize {
        self.len
    }
}

/// The file containers are put in, and where its end is.
pub(crate) struct Spill<F> {
    file: F,
    end: u64,
}

/// The file, made on first use; `None` (said once) when it cannot be made,
/// and then every container stays in memory.
fn file() -> Option<&'static Mutex<Spill<std::fs::File>>> {
    static FILE: OnceLock<Option<Mutex<Spill<std::fs::File>>>> = OnceLock::new();
    FILE.get_or_init(|| {
        let dir = FOLDER.get().cloned().unwrap_or_else(std::env::temp_dir);
        match open_in(&dir) {
            Ok((file, path)) => {
                tracing::info!(path = %path.display(), "VICTORY_SHADER_SPILL: shader containers other than compute programs are kept in this file (deleted at exit) until a pipeline needs them");
                Some(Mutex::new(Spill { file, end: 0 }))
            }
            Err(error) => {
                tracing::warn!(%error, dir = %dir.display(), "VICTORY_SHADER_SPILL: no file for shader containers: they stay in memory");
                None
            }
        }
    })
    .as_ref()
}

/// A new file in `dir` that this process alone opens and that is deleted
/// when its handle closes.
fn open_in(dir: &std::path::Path) -> std::io::Result<(std::fs::File, PathBuf)> {
    victory_core::ensure_outside_repo(dir).map_err(std::io::Error::other)?;
    std::fs::create_dir_all(dir)?;
    let mut options = std::fs::OpenOptions::new();
    options.read(true).write(true).create_new(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        /// `FILE_FLAG_DELETE_ON_CLOSE`.
        const DELETE_ON_CLOSE: u32 = 0x0400_0000;
        options.share_mode(0).custom_flags(DELETE_ON_CLOSE);
    }
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let path = dir.join(format!("containers-{}-{stamp:x}.bin", std::process::id()));
    let file = options.open(&path)?;
    #[cfg(not(windows))]
    let _ = std::fs::remove_file(&path);
    Ok((file, path))
}

/// Writes `bytes` at the end of the file; where, or `None` when the write
/// fails (said once; the end stays where it was, so a torn write is written
/// over by the next).
pub(crate) fn put<F: Write + Seek>(spill: &Mutex<Spill<F>>, bytes: &[u8]) -> Option<u64> {
    let mut s = spill.lock().unwrap_or_else(|e| e.into_inner());
    let at = s.end;
    let written = s.file.seek(SeekFrom::Start(at)).and_then(|_| s.file.write_all(bytes));
    match written {
        Ok(()) => {
            s.end = at + bytes.len() as u64;
            Some(at)
        }
        Err(error) => {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(%error, "VICTORY_SHADER_SPILL: a shader container could not be written to its file: kept in memory");
            }
            None
        }
    }
}

/// The `len` bytes at `at` in the file, if they can be read and their
/// BLAKE3 is `full`.
pub(crate) fn get<F: Read + Seek>(spill: &Mutex<Spill<F>>, at: u64, len: usize, full: &[u8; 32]) -> Option<Vec<u8>> {
    let mut bytes = vec![0; len];
    {
        let mut s = spill.lock().unwrap_or_else(|e| e.into_inner());
        if at.checked_add(len as u64)? > s.end {
            return None;
        }
        s.file.seek(SeekFrom::Start(at)).ok()?;
        s.file.read_exact(&mut bytes).ok()?;
    }
    (blake3::hash(&bytes).as_bytes() == full).then_some(bytes)
}

/// About once a minute (every 12th call of the 5 s lines), with the switch
/// set: containers in memory and in the file.
#[cfg(windows)]
pub(crate) fn line() {
    static CALLS: AtomicU64 = AtomicU64::new(0);
    if std::env::var_os("VICTORY_SHADER_SPILL").is_none() || !CALLS.fetch_add(1, Relaxed).is_multiple_of(12) {
        return;
    }
    let mb = |b: u64| b as f64 / (1u64 << 20) as f64;
    let kept = super::KEPT.each_ref().map(|n| n.load(Relaxed));
    let [n, bytes, back, back_bytes] = spilled();
    tracing::info!(
        "shader containers (VICTORY_SHADER_SPILL={}): {} kept, {:.0} MB of them in memory; {n} spilled to the file ({:.0} MB), \
         {back} of them read back and kept ({:.0} MB)",
        u8::from(on()),
        kept[0],
        mb(kept[1]),
        mb(bytes),
        mb(back_bytes),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn spill() -> Mutex<Spill<Cursor<Vec<u8>>>> {
        Mutex::new(Spill { file: Cursor::new(Vec::new()), end: 0 })
    }

    fn hash(bytes: &[u8]) -> [u8; 32] {
        *blake3::hash(bytes).as_bytes()
    }

    #[test]
    fn shader_spill_reads_back_what_was_put() {
        let s = spill();
        let a = b"DXBC first container".as_slice();
        let b = b"DXBC second, longer container".as_slice();
        let at_a = put(&s, a).unwrap();
        let at_b = put(&s, b).unwrap();
        assert_eq!((at_a, at_b), (0, a.len() as u64));
        assert_eq!(get(&s, at_b, b.len(), &hash(b)).as_deref(), Some(b));
        assert_eq!(get(&s, at_a, a.len(), &hash(a)).as_deref(), Some(a));
    }

    #[test]
    fn shader_spill_refuses_bytes_without_their_hash() {
        let s = spill();
        let a = b"DXBC container".as_slice();
        let at = put(&s, a).unwrap();
        s.lock().unwrap().file.get_mut()[3] ^= 1;
        assert_eq!(get(&s, at, a.len(), &hash(a)), None, "changed bytes are not handed out");
        assert_eq!(get(&s, at + 1, a.len(), &hash(a)), None, "nor bytes past the end");
    }

    #[test]
    fn shader_spill_a_failed_write_leaves_the_end() {
        struct Full(Cursor<Vec<u8>>, usize);
        impl Write for Full {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                if self.0.get_ref().len() + b.len() > self.1 {
                    return Err(std::io::Error::other("full"));
                }
                self.0.write(b)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        impl Seek for Full {
            fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
                self.0.seek(to)
            }
        }
        let s = Mutex::new(Spill { file: Full(Cursor::new(Vec::new()), 8), end: 0 });
        assert_eq!(put(&s, b"1234"), Some(0));
        assert_eq!(put(&s, b"too long"), None);
        assert_eq!(s.lock().unwrap().end, 4);
        assert_eq!(put(&s, b"5678"), Some(4));
    }

    /// A real file: written, read back by place, deleted when closed.
    #[test]
    fn shader_spill_file_is_gone_when_closed() {
        let dir = tempfile::tempdir().unwrap();
        let (file, path) = open_in(dir.path()).unwrap();
        let s = Mutex::new(Spill { file, end: 0 });
        let a = vec![7u8; 100_000];
        let b = b"DXBC pixel".to_vec();
        let at_a = put(&s, &a).unwrap();
        let at_b = put(&s, &b).unwrap();
        assert_eq!(get(&s, at_b, b.len(), &hash(&b)), Some(b));
        assert_eq!(get(&s, at_a, a.len(), &hash(&a)), Some(a));
        drop(s);
        assert!(!path.exists(), "the file goes with its handle");
    }

    #[test]
    fn shader_spill_keeps_compute_programs_in_memory() {
        assert!(!leaves_memory("compute"));
        for stage in ["vertex", "pixel", "domain", "hull", "geometry", "amplification", "mesh"] {
            assert!(leaves_memory(stage), "{stage}");
        }
    }

    /// Either way a container's bytes and its copy for the book are the
    /// title's; one that cannot be read back is empty, never other bytes.
    #[test]
    fn shader_spill_a_container_reads_back_whole_or_not_at_all() {
        let bytes = b"DXBC shader spill: a pixel container".to_vec();
        let c = Container::new("pixel", &bytes, hash(&bytes));
        assert_eq!(c.len(), bytes.len());
        assert_eq!(c.full(), &hash(&bytes));
        assert_eq!(c.copy().as_ref(), bytes.as_slice());
        assert_eq!(c.bytes(), bytes.as_slice());
        let lost = Container::unreadable(16);
        assert_eq!(lost.len(), 16);
        assert!(lost.copy().is_empty());
        assert!(lost.bytes().is_empty());
    }
}
