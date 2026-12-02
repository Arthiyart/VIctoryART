use super::*;
use std::sync::Arc;

fn options(threads: &[&str], window_ms: u64) -> Options {
    Options {
        interval: Duration::from_micros(500),
        after: Duration::ZERO,
        window: Duration::from_millis(window_ms),
        threads: threads.iter().map(|s| s.to_string()).collect(),
        out: PathBuf::new(),
        buffer_words: 1 << 20,
    }
}

/// A function the sampled thread spends nearly all its time in.
#[inline(never)]
fn spin_known_function(stop: &AtomicBool) -> u64 {
    let mut x = 1u64;
    while !stop.load(Ordering::Relaxed) {
        for _ in 0..1000 {
            x = std::hint::black_box(x.wrapping_mul(6364136223846793005).wrapping_add(1));
        }
    }
    x
}

#[inline(never)]
fn spin_caller(stop: &AtomicBool) -> u64 {
    std::hint::black_box(spin_known_function(stop)) + 1
}

fn spinning(name: &str, mark: bool) -> (Arc<AtomicBool>, std::thread::JoinHandle<u64>) {
    let stop = Arc::new(AtomicBool::new(false));
    let s = stop.clone();
    let handle = std::thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            if mark {
                mark_here();
            }
            spin_caller(&s)
        })
        .unwrap();
    // Named and started before the sampler looks for it.
    std::thread::sleep(Duration::from_millis(50));
    (stop, handle)
}

#[test]
fn a_spinning_thread_is_found_in_its_function() {
    let (stop, handle) = spinning("victory-sample-test", false);
    let (profile, cost) = record(&options(&["victory-sample-test"], 400), || 0);
    stop.store(true, Ordering::Relaxed);
    handle.join().unwrap();
    assert_eq!(profile.threads.len(), 1, "{:?}", profile.threads);
    assert!(profile.threads[0].samples > 50, "{} samples", profile.threads[0].samples);
    assert_eq!(cost.samples, profile.threads[0].samples);
    // Written and read back whole.
    let mut text = Vec::new();
    profile.write(&mut text).unwrap();
    let mut back = Profile::parse(std::str::from_utf8(&text).unwrap()).unwrap();
    assert_eq!(back.stacks.len(), profile.stacks.len());
    assert_eq!(back.threads, profile.threads);
    back.modules.sort_by_key(|m| m.base);
    let mut symbols = report::Symbols::new(&back.modules);
    let text = report(&back, 10, &mut |a| symbols.name(a));
    eprintln!("{text}");
    let self_top = text.lines().skip_while(|l| !l.contains("self:")).nth(1).unwrap_or("");
    assert!(self_top.contains("spin_known_function"), "{text}");
    let inclusive: Vec<&str> = text.lines().skip_while(|l| !l.contains("inclusive:")).skip(1).collect();
    // The caller is in (nearly) every sample: unwound through.
    let caller = inclusive.iter().find(|l| l.contains("spin_caller")).unwrap_or_else(|| panic!("{text}"));
    let share: f64 = caller.split_whitespace().next().unwrap().parse().unwrap();
    assert!(share > 90.0, "{text}");
}

#[test]
fn submit_stands_for_the_marked_threads() {
    let (stop, handle) = spinning("not-a-prefix-of-anything", true);
    let (profile, _) = record(&options(&["submit"], 150), || 0);
    stop.store(true, Ordering::Relaxed);
    handle.join().unwrap();
    assert_eq!(profile.threads.len(), 1, "{:?}", profile.threads);
    assert_eq!(profile.threads[0].name, "not-a-prefix-of-anything");
    assert!(profile.threads[0].samples > 10);
}

#[test]
fn self_and_inclusive_are_counted_per_sample() {
    let profile = Profile {
        interval_us: 1000,
        window_ms: 1000.0,
        frames: 50,
        rounds: 1000,
        dropped: 0,
        modules: vec![],
        threads: vec![ProfileThread { id: 7, name: "t".into(), samples: 1000 }],
        stacks: vec![
            // a <- b <- a (recursion counts a once), 600 samples.
            ProfileStack { thread: 0, count: 600, frames: vec![0xa0, 0xb1, 0xa1] },
            ProfileStack { thread: 0, count: 400, frames: vec![0xc0, 0xb1] },
        ],
    };
    let mut name = |a: u64| match a >> 4 {
        0xa => "a".to_string(),
        0xb => "b".to_string(),
        _ => "c".to_string(),
    };
    let text = report(&profile, 40, &mut name);
    // 20 ms a frame: a has 60% self (12 ms), b 100% inclusive (20 ms).
    assert!(text.contains("20.00 ms per frame"), "{text}");
    let after = |head: &str| text.lines().skip_while(|l| !l.contains(head)).skip(1).take(3).collect::<Vec<_>>().join("\n");
    let own = after("self:");
    assert!(own.lines().next().unwrap().trim().starts_with("60.00  12.000  a"), "{text}");
    assert!(own.lines().nth(1).unwrap().trim().starts_with("40.00   8.000  c"), "{text}");
    let inclusive = after("inclusive:");
    assert!(inclusive.lines().next().unwrap().trim().starts_with("100.00  20.000  b"), "{text}");
    assert!(inclusive.lines().nth(1).unwrap().trim().starts_with("60.00  12.000  a"), "{text}");
}

#[test]
fn return_addresses_are_named_by_the_byte_before() {
    // A call as the last instruction of `a` returns to the first byte of `b`.
    let profile = Profile {
        interval_us: 1000,
        window_ms: 1000.0,
        frames: 0,
        rounds: 10,
        dropped: 0,
        modules: vec![],
        threads: vec![ProfileThread { id: 1, name: "t".into(), samples: 10 }],
        stacks: vec![ProfileStack { thread: 0, count: 10, frames: vec![0x200, 0x200] }],
    };
    let mut name = |a: u64| if a < 0x200 { "a".to_string() } else { "b".to_string() };
    let text = report(&profile, 40, &mut name);
    assert!(text.contains("ms/s"), "{text}");
    let inclusive: Vec<&str> = text.lines().skip_while(|l| !l.contains("inclusive:")).skip(1).collect();
    assert_eq!(inclusive.len(), 2, "{text}");
}

#[test]
fn files_that_are_not_samples_are_refused() {
    assert!(Profile::parse("hello").is_err());
    assert!(Profile::parse("victory-samples 1\nstack 0 1 ab").is_err());
    let p = Profile::parse("victory-samples 1\nthread 0 5 3 victory-land-0\nstack 0 3 10 20\nmodule 1000 200 D:\\a b\\x.dll\n").unwrap();
    assert_eq!(p.threads[0].name, "victory-land-0");
    assert_eq!(p.stacks[0].frames, vec![0x10, 0x20]);
    assert_eq!(p.modules[0].path, "D:\\a b\\x.dll");
}

#[test]
fn thread_lists_and_paths() {
    assert_eq!(parse_threads(None), vec!["submit", "victory-relay", "victory-land"]);
    assert_eq!(parse_threads(Some(" victory-send, ,submit")), vec!["victory-send", "submit"]);
    let dir = tempfile::tempdir().unwrap();
    let inside = output_path(Some(dir.path().to_path_buf()));
    assert_eq!(inside.parent(), Some(dir.path()));
    assert_eq!(output_path(Some(dir.path().join("x.txt"))), dir.path().join("x.txt"));
}
