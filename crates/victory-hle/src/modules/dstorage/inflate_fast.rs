//! `VICTORY_INFLATE=libdeflate` (off: zlib-rs, as before): the requests'
//! zlib chunks decoded by libdeflate (through `libdeflater`), which takes a
//! whole stream into a whole buffer in one call and is usually two to three
//! times faster than a streaming inflate. A chunk it does not take whole
//! (bad data, too little room, an empty buffer) goes through zlib-rs as
//! before ([`super::inflate_zlib_rs`]), so a chunk's result can only come
//! from the faster decoder when both would give it.
//!
//! From Lucid/Darner d3b9676 and a2f351d (Lucid): there 2.19 -> 1.72 ms of
//! worker time a MB on a drive, 7,000 chunks per 5 s, none refused. Here it
//! stays off until measured on our machine.
//!
//! One difference that is not in the result: libdeflate's fast loop writes
//! whole words, up to 299 bytes past the end of what it has decoded (never
//! past the buffer). A stream that ends short of its buffer can so leave
//! other bytes in that tail than zlib-rs, which leaves it untouched; the
//! title's chunks fill their buffers exactly, and [`SHORT`] counts the ones
//! that do not.
//!
//! Either way, the time spent inflating and the bytes it gave are counted,
//! and once a minute a line gives the worker ms a MB, so the two decoders
//! can be compared run against run.

use std::cell::RefCell;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Chunks libdeflate decoded.
static DONE: AtomicU64 = AtomicU64::new(0);
/// Chunks libdeflate did not take, decoded by zlib-rs instead.
static FELL_BACK: AtomicU64 = AtomicU64::new(0);
/// Chunks libdeflate decoded whose stream ended short of the buffer.
static SHORT: AtomicU64 = AtomicU64::new(0);
/// Every chunk inflated (either decoder): nanoseconds and bytes written.
static NANOS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static CHUNKS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Codec {
    ZlibRs,
    Libdeflate,
}

/// `VICTORY_INFLATE`, read once: `libdeflate`, or `zlib-rs` (unset).
fn codec() -> Codec {
    static CODEC: OnceLock<Codec> = OnceLock::new();
    *CODEC.get_or_init(|| {
        let codec = match std::env::var("VICTORY_INFLATE").as_deref().map(str::trim) {
            Err(_) | Ok("" | "zlib-rs" | "0") => Codec::ZlibRs,
            Ok("libdeflate" | "1") => Codec::Libdeflate,
            Ok(other) => {
                tracing::warn!(
                    value = other,
                    "dstorage: VICTORY_INFLATE is libdeflate or zlib-rs; using zlib-rs"
                );
                Codec::ZlibRs
            }
        };
        let name = if codec == Codec::Libdeflate {
            "libdeflate, zlib-rs when it refuses a chunk"
        } else {
            "zlib-rs"
        };
        tracing::info!("dstorage: zlib chunks decoded by {name} (VICTORY_INFLATE)");
        codec
    })
}

/// Whether zlib chunks try libdeflate first.
pub(super) fn on() -> bool {
    codec() == Codec::Libdeflate
}

/// `source` inflated into `out` by libdeflate, counted: the bytes written,
/// or `None` for a chunk to decode through zlib-rs instead.
pub(super) fn inflate(source: &[u8], out: &mut [u8]) -> Option<usize> {
    let n = decode(source, out);
    match n {
        Some(n) => {
            DONE.fetch_add(1, Ordering::Relaxed);
            if n < out.len() {
                SHORT.fetch_add(1, Ordering::Relaxed);
            }
        }
        None => {
            FELL_BACK.fetch_add(1, Ordering::Relaxed);
        }
    }
    n
}

/// One call into libdeflate. Its form with the written count accepts a
/// stream shorter than `out` and says how much it wrote; an empty `out` is
/// left to zlib-rs, which tells a valid empty stream from a full buffer.
fn decode(source: &[u8], out: &mut [u8]) -> Option<usize> {
    thread_local! {
        static DECOMPRESSOR: RefCell<libdeflater::Decompressor> =
            RefCell::new(libdeflater::Decompressor::new());
    }
    if out.is_empty() {
        return None;
    }
    DECOMPRESSOR
        .with_borrow_mut(|d| d.zlib_decompress(source, out).ok())
        .filter(|&n| n <= out.len())
}

/// Counts one inflated chunk (either decoder), and once a minute writes the
/// line: chunks, MB, worker ms a MB, and libdeflate's own counts when on.
pub(super) fn count(started: std::time::Instant, written: usize) {
    NANOS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    BYTES.fetch_add(written as u64, Ordering::Relaxed);
    CHUNKS.fetch_add(1, Ordering::Relaxed);
    static LAST: Mutex<Option<(std::time::Instant, [u64; 6])>> = Mutex::new(None);
    let Ok(mut last) = LAST.try_lock() else {
        return;
    };
    let now = [
        CHUNKS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
        NANOS.load(Ordering::Relaxed),
        DONE.load(Ordering::Relaxed),
        FELL_BACK.load(Ordering::Relaxed),
        SHORT.load(Ordering::Relaxed),
    ];
    let (since, before) = *last.get_or_insert((started, [0; 6]));
    let seconds = since.elapsed().as_secs_f64();
    if seconds < 60.0 {
        return;
    }
    *last = Some((std::time::Instant::now(), now));
    let d: Vec<u64> = now.iter().zip(before.iter()).map(|(n, b)| n - b).collect();
    let mb = d[1] as f64 / 1e6;
    let ms_per_mb = if mb > 0.0 {
        d[2] as f64 / 1e6 / mb
    } else {
        0.0
    };
    tracing::info!(
        decoder = if on() { "libdeflate" } else { "zlib-rs" },
        chunks = d[0],
        mb = format_args!("{mb:.0}"),
        ms_per_mb = format_args!("{ms_per_mb:.2}"),
        libdeflate = d[3],
        fell_back = d[4],
        short_of_buffer = d[5],
        "dstorage: zlib inflate (VICTORY_INFLATE), last {seconds:.0} s"
    );
}

#[cfg(test)]
mod tests {
    use super::super::{InflateFailure, inflate_zlib_rs};
    use super::inflate;

    /// What `dstorage::inflate` does with `VICTORY_INFLATE=libdeflate`.
    fn through_libdeflate(source: &[u8], out: &mut [u8]) -> Result<usize, InflateFailure> {
        match inflate(source, out) {
            Some(n) => Ok(n),
            None => inflate_zlib_rs(source, out),
        }
    }

    fn compress(plain: &[u8], level: i32) -> Vec<u8> {
        let mut buf = vec![0u8; zlib_rs::compress_bound(plain.len())];
        let (packed, rc) =
            zlib_rs::compress_slice(&mut buf, plain, zlib_rs::DeflateConfig::new(level));
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        packed.to_vec()
    }

    /// A small xorshift: the tests need no random crate.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn text(len: usize, seed: u64) -> Vec<u8> {
        const WORDS: &[&str] = &[
            "the", "stream", "of", "a", "chunk", "texture", "vehicle", "street", "light", "shadow",
            "and", "to", "decoded", "buffer", "\n", "model", "{", "}", "position", "=", "0.25,",
            "1.0,", "name:", "walk",
        ];
        let mut rng = Rng(seed);
        let mut out = Vec::with_capacity(len + 16);
        while out.len() < len {
            out.extend_from_slice(WORDS[(rng.next() % WORDS.len() as u64) as usize].as_bytes());
            out.push(b' ');
        }
        out.truncate(len);
        out
    }

    /// Low-entropy binary: small steps of a few walking values, with runs.
    fn binary(len: usize, seed: u64) -> Vec<u8> {
        let mut rng = Rng(seed);
        let mut out = Vec::with_capacity(len);
        let mut walk = [0u16; 4];
        while out.len() < len {
            let r = rng.next();
            if r % 8 == 0 {
                out.extend(std::iter::repeat_n(0u8, (r >> 8) as usize % 64));
            }
            for (i, w) in walk.iter_mut().enumerate() {
                *w = w
                    .wrapping_add(((r >> (16 + 8 * i)) & 7) as u16)
                    .wrapping_sub(3);
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out.truncate(len);
        out
    }

    /// Random bytes with repeated stretches.
    fn mixed(len: usize, seed: u64) -> Vec<u8> {
        let mut rng = Rng(seed);
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let r = rng.next();
            let run = 16 + (r >> 32) as usize % 4096;
            if r % 3 == 0 && out.len() > run {
                let from = out.len() - run;
                out.extend_from_within(from..from + run);
            } else {
                out.extend((0..run).map(|_| rng.next() as u8));
            }
        }
        out.truncate(len);
        out
    }

    /// Both paths into buffers of `room` bytes: both pass or both fail, and
    /// a pass gives the same bytes.
    fn same(packed: &[u8], room: usize) -> Result<usize, ()> {
        let mut a = vec![0u8; room];
        let mut b = vec![0u8; room];
        let ra = inflate_zlib_rs(packed, &mut a).map_err(|_| ());
        let rb = through_libdeflate(packed, &mut b).map_err(|_| ());
        assert_eq!(ra, rb, "room {room}");
        if let Ok(n) = ra {
            assert!(a[..n] == b[..n], "room {room}: bytes differ");
        }
        ra
    }

    #[test]
    fn inflate_libdeflate_matches_zlib_rs() {
        let plains: Vec<Vec<u8>> = vec![
            Vec::new(),
            b"short".to_vec(),
            text(64 << 10, 1),
            mixed(1 << 20, 2),
            binary(300_000, 3),
        ];
        for plain in &plains {
            for level in [0, 1, 6, 9] {
                let packed = compress(plain, level);
                assert_eq!(same(&packed, plain.len()), Ok(plain.len()), "level {level}");
                // A stream that ends short of its buffer passes on both.
                assert_eq!(
                    same(&packed, plain.len() + 100),
                    Ok(plain.len()),
                    "level {level}"
                );
                if !plain.is_empty() {
                    // libdeflate itself took it, not the fallback.
                    let mut out = vec![0u8; plain.len()];
                    assert_eq!(inflate(&packed, &mut out), Some(plain.len()));
                    assert!(out == *plain);
                }
            }
        }
        // A stream made by libdeflate's own compressor, too.
        let plain = text(200_000, 4);
        let mut packer = libdeflater::Compressor::new(libdeflater::CompressionLvl::best());
        let mut packed = vec![0u8; packer.zlib_compress_bound(plain.len())];
        let n = packer.zlib_compress(&plain, &mut packed).unwrap();
        assert_eq!(same(&packed[..n], plain.len()), Ok(plain.len()));
    }

    #[test]
    fn inflate_libdeflate_refuses_what_zlib_rs_refuses() {
        let plain = mixed(100_000, 5);
        let packed = compress(&plain, 6);
        // Too little room.
        assert!(same(&packed, plain.len() - 1).is_err());
        // Truncated streams.
        for cut in [
            0,
            1,
            2,
            6,
            packed.len() / 2,
            packed.len() - 4,
            packed.len() - 1,
        ] {
            assert!(same(&packed[..cut], plain.len()).is_err(), "cut at {cut}");
        }
        // Corrupted streams: a byte of the header, the data and the checksum.
        for at in [0, 1, packed.len() / 3, packed.len() / 2, packed.len() - 1] {
            let mut bad = packed.clone();
            bad[at] ^= 0x5a;
            assert!(same(&bad, plain.len()).is_err(), "corrupted at {at}");
        }
        // An empty buffer: only a valid empty stream fits, decided by zlib-rs.
        let empty = compress(&[], 6);
        assert_eq!(same(&empty, 0), Ok(0));
        assert!(same(&packed, 0).is_err());
        assert_eq!(inflate(&empty, &mut []), None);
    }

    #[test]
    #[ignore = "benchmark"]
    fn inflate_speed_libdeflate_against_zlib_rs() {
        println!(
            "{:<8} {:>8} {:>8} {:>14} {:>14} {:>6}",
            "data", "chunk", "ratio", "zlib-rs MB/s", "libdeflate", "x"
        );
        for (kind, make) in [
            ("text", text as fn(usize, u64) -> Vec<u8>),
            ("binary", binary),
        ] {
            for chunk in [16 << 10, 256 << 10, 4 << 20] {
                let plain = make(chunk, 7);
                let packed = compress(&plain, 6);
                let mut out = vec![0u8; chunk];
                // A warm-up, then repeats for at least half a second.
                let speed = |f: fn(&[u8], &mut [u8]) -> Result<usize, InflateFailure>,
                             out: &mut [u8]| {
                    assert_eq!(f(&packed, out), Ok(chunk));
                    let (started, mut bytes) = (std::time::Instant::now(), 0usize);
                    while started.elapsed().as_secs_f64() < 0.5 {
                        for _ in 0..8 {
                            bytes += f(&packed, out).unwrap();
                        }
                    }
                    bytes as f64 / started.elapsed().as_secs_f64() / 1e6
                };
                let zlib = speed(inflate_zlib_rs, &mut out);
                let fast = speed(through_libdeflate, &mut out);
                assert!(out == plain);
                println!(
                    "{kind:<8} {:>7}K {:>8.2} {zlib:>14.0} {fast:>14.0} {:>6.2}",
                    chunk >> 10,
                    plain.len() as f64 / packed.len() as f64,
                    fast / zlib
                );
            }
        }
    }
}
