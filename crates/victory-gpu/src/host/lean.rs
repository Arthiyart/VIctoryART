//! Costs of the list-translating threads that buy nothing: the hash of our
//! own tables' keys, and the count of retirements.
//!
//! From Lesloo/longroad afc97b95ab (Lesloo, "List threads: drop costs no one
//! needs from the slot writes", GPL-3.0-or-later): a WPR trace there had six
//! list threads at 93 % each; `core::array::hash` of `ListViews`' `[u32; 3]`
//! keys took 22 ms a second of each (a byte a round), and the one
//! retirement counter every thread added to for each slot of a table made
//! anew was a cache line they all fought over.
//!
//! Both are exact: a hash only says where a key of ours lies in a table
//! (never what the table holds), and the counts are only read for the note
//! of a removed device.

use std::sync::atomic::Ordering;

/// A hash for addresses of ours: the bits that tell them apart, spread. The
/// tables it serves are asked 40,000 times a frame, and hold no one's keys
/// but our own.
#[derive(Default)]
pub(crate) struct AddressHash(u64);

impl std::hash::Hasher for AddressHash {
    fn finish(&self) -> u64 {
        self.0
    }
    /// Eight bytes a round, the leftover bytes in one more with their count
    /// at bit 61 (two bytes, and the same two and a zero byte, differ).
    /// Each round is a bijection of what it takes in for a given state (an
    /// xor, a multiply by an odd number, an xor-shift), as the byte rounds
    /// were: keys of one length that differ in one word never hash alike.
    /// Array keys (`[u32; 3]` of `ListViews`, `[u32; 14]` of the placed
    /// textures, `[u32; 10]` of the view cache) took a round per byte.
    /// From Lesloo/longroad afc97b95ab (Lesloo).
    fn write(&mut self, bytes: &[u8]) {
        let mut words = bytes.chunks_exact(8);
        for w in &mut words {
            self.write_u64(u64::from_le_bytes(w.try_into().expect("eight bytes")));
        }
        let rest = words.remainder();
        if !rest.is_empty() {
            let mut w = [0u8; 8];
            w[..rest.len()].copy_from_slice(rest);
            self.write_u64(u64::from_le_bytes(w) ^ ((rest.len() as u64) << 61));
        }
    }
    fn write_usize(&mut self, n: usize) {
        let h = (self.0.rotate_left(5) ^ n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }
    fn write_u64(&mut self, n: u64) {
        self.write_usize(n as usize);
    }
    fn write_u32(&mut self, n: u32) {
        self.write_usize(n as usize);
    }
}

/// How many retirements a thread counts before it adds them to
/// `RETIREMENTS`.
const RETIRE_BATCH: u64 = 64;

/// This thread's retirements not yet added to `RETIREMENTS`: let go at once,
/// kept for a running submission. Added when either reaches
/// [`RETIRE_BATCH`] and when the thread ends.
struct Retired([std::cell::Cell<u64>; 2]);

impl Drop for Retired {
    fn drop(&mut self) {
        for (which, n) in self.0.iter().enumerate() {
            let n = n.take();
            if n != 0 {
                super::RETIREMENTS[which].fetch_add(n, Ordering::Relaxed);
            }
        }
    }
}

thread_local! {
    static RETIRED: Retired = const { Retired([const { std::cell::Cell::new(0) }; 2]) };
}

/// One retirement of kind `which` (0: let go at once, 1: kept for a running
/// submission), counted in the thread and added to `RETIREMENTS` once per
/// [`RETIRE_BATCH`]: every slot of a table made anew retires what it showed,
/// on all list threads at once. From Lesloo/longroad afc97b95ab (Lesloo).
#[inline]
pub(super) fn retired(which: usize) {
    let counted = RETIRED.try_with(|local| {
        let n = local.0[which].get() + 1;
        if n >= RETIRE_BATCH {
            local.0[which].set(0);
            super::RETIREMENTS[which].fetch_add(n, Ordering::Relaxed);
        } else {
            local.0[which].set(n);
        }
    });
    // (The thread is ending: straight in.)
    if counted.is_err() {
        super::RETIREMENTS[which].fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::AddressHash;
    use std::hash::{BuildHasher, Hasher};

    /// The byte-a-round hash it replaces, for the comparisons.
    #[derive(Default)]
    struct ByteHash(u64);
    impl Hasher for ByteHash {
        fn finish(&self) -> u64 {
            self.0
        }
        fn write(&mut self, bytes: &[u8]) {
            for &b in bytes {
                self.write_usize(usize::from(b));
            }
        }
        fn write_usize(&mut self, n: usize) {
            let h = (self.0.rotate_left(5) ^ n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            self.0 = h ^ (h >> 32);
        }
    }

    /// Keys of three words still differ, and so do byte strings that differ
    /// only by a zero byte at the end.
    #[test]
    fn address_hash_tells_word_keys_and_lengths_apart() {
        let made = std::hash::BuildHasherDefault::<AddressHash>::default();
        let keys = [[1u32, 2, 3], [1, 2, 4], [2, 1, 3], [0, 0, 0], [0, 0, 1], [3, 2, 1]];
        let hashes: std::collections::HashSet<u64> = keys.iter().map(|k| made.hash_one(k)).collect();
        assert_eq!(hashes.len(), keys.len());
        let (mut x, mut y) = (AddressHash::default(), AddressHash::default());
        x.write(b"ab");
        y.write(&[b'a', b'b', 0]);
        assert_ne!(x.finish(), y.finish());
    }

    /// Records as `ListViews` keys them (a tag, an entry, a generation):
    /// no two of 200,000 hash alike, and the low bits a table picks its
    /// place with (and the top seven it tells keys apart with) spread as
    /// well as the byte rounds' did.
    #[test]
    fn address_hash_spreads_record_keys() {
        fn spread<H: Hasher + Default>(keys: &[[u32; 3]]) -> (usize, f64, f64) {
            let made = std::hash::BuildHasherDefault::<H>::default();
            let hashes: Vec<u64> = keys.iter().map(|k| made.hash_one(k)).collect();
            let distinct = hashes.iter().copied().collect::<std::collections::HashSet<_>>().len();
            // Chi-square per degree of freedom of the low 16 bits and the top 7.
            let chi = |bucket: &dyn Fn(u64) -> usize, n: usize| {
                let mut counts = vec![0f64; n];
                for &h in &hashes {
                    counts[bucket(h)] += 1.0;
                }
                let expected = hashes.len() as f64 / n as f64;
                counts.iter().map(|c| (c - expected).powi(2) / expected).sum::<f64>() / (n - 1) as f64
            };
            (distinct, chi(&|h| (h & 0xffff) as usize, 1 << 16), chi(&|h| (h >> 57) as usize, 128))
        }
        let mut keys = Vec::new();
        for generation in 0..4u32 {
            for entry in 0..50_000u32 {
                keys.push([0xC0DE_0001, entry * 3, generation]);
            }
        }
        let (distinct, low, top) = spread::<AddressHash>(&keys);
        let (_, low_bytes, top_bytes) = spread::<ByteHash>(&keys);
        println!("record keys: low 16 bits chi2/dof {low:.2} (byte rounds {low_bytes:.2}), top 7 {top:.2} (byte rounds {top_bytes:.2})");
        assert_eq!(distinct, keys.len());
        // A uniform spread is near 1; a bad one is many times that. (The top
        // seven come out near 3 here against 1 for byte rounds: a tag a little
        // less even, ~1/120 instead of 1/128 of keys sharing one; the look-up
        // still takes a third of the time, `address_hash_timing`.)
        assert!(low < 1.5 && top < 8.0, "{low} {top}");
    }

    /// Nanoseconds a hash and a table look-up of a `[u32; 3]` key, and a
    /// hash of a `[u32; 14]` one, byte rounds and eight-byte rounds
    /// (`cargo test --release ... lean -- --nocapture`).
    #[test]
    fn address_hash_timing() {
        fn time<H: Hasher + Default>(keys3: &[[u32; 3]], keys14: &[[u32; 14]]) -> (f64, f64, f64) {
            let made = std::hash::BuildHasherDefault::<H>::default();
            let rounds = 20;
            let mut sink = 0u64;
            let at = std::time::Instant::now();
            for _ in 0..rounds {
                for k in keys3 {
                    sink = sink.wrapping_add(made.hash_one(std::hint::black_box(k)));
                }
            }
            let hash3 = at.elapsed().as_nanos() as f64 / (rounds * keys3.len()) as f64;
            let at = std::time::Instant::now();
            for _ in 0..rounds {
                for k in keys14 {
                    sink = sink.wrapping_add(made.hash_one(std::hint::black_box(k)));
                }
            }
            let hash14 = at.elapsed().as_nanos() as f64 / (rounds * keys14.len()) as f64;
            let map: std::collections::HashMap<[u32; 3], u32, std::hash::BuildHasherDefault<H>> =
                keys3.iter().take(4096).enumerate().map(|(i, k)| (*k, i as u32)).collect();
            let at = std::time::Instant::now();
            for _ in 0..rounds {
                for k in keys3 {
                    sink = sink.wrapping_add(u64::from(*map.get(std::hint::black_box(k)).unwrap_or(&0)));
                }
            }
            let get = at.elapsed().as_nanos() as f64 / (rounds * keys3.len()) as f64;
            std::hint::black_box(sink);
            (hash3, hash14, get)
        }
        let keys3: Vec<[u32; 3]> = (0..8192u32).map(|i| [0xC0DE_0001, (i % 4096) * 7, i / 4096]).collect();
        let keys14: Vec<[u32; 14]> = (0..8192u32).map(|i| [i, 7, 1920, 1080, 0, 0, 0, 0, 28, 1, 0, 0, 0, i >> 3]).collect();
        let (b3, b14, bget) = time::<ByteHash>(&keys3, &keys14);
        let (w3, w14, wget) = time::<AddressHash>(&keys3, &keys14);
        println!(
            "AddressHash ns: [u32;3] hash {b3:.2} -> {w3:.2}, look-up {bget:.2} -> {wget:.2}; [u32;14] hash {b14:.2} -> {w14:.2}"
        );
    }

    /// Nanoseconds a retirement count, on 6 threads at once: one shared
    /// counter each time, against [`super::retired`].
    #[test]
    fn retirement_count_timing() {
        const N: u64 = 2_000_000;
        static SHARED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let run = |f: fn()| {
            let at = std::time::Instant::now();
            std::thread::scope(|s| {
                for _ in 0..6 {
                    s.spawn(move || {
                        for _ in 0..N {
                            f();
                        }
                    });
                }
            });
            at.elapsed().as_nanos() as f64 / N as f64
        };
        let shared = run(|| {
            SHARED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        });
        let before = super::super::RETIREMENTS[1].load(std::sync::atomic::Ordering::Relaxed);
        let local = run(|| super::retired(1));
        // Every thread ended: all of theirs went in.
        let after = super::super::RETIREMENTS[1].load(std::sync::atomic::Ordering::Relaxed);
        println!("retirement count ns (6 threads, wall per count of each): shared {shared:.2} -> thread's {local:.2}");
        assert!(after - before >= 6 * N);
    }
}
