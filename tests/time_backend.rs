// Basic sanity test for the time backend on native targets.
// We guard this so it doesn't attempt to run under wasm in CI.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn web_time_instant_elapsed_advances() {
    use web_time::Instant;

    let start = Instant::now();

    // Do a little bit of work to ensure some time passes.
    let mut acc: u64 = 0;
    for i in 0..100_000 {
        acc = acc.wrapping_add(i);
    }

    // Prevent the compiler from optimizing the loop away entirely.
    std::hint::black_box(acc);

    let elapsed = start.elapsed();
    // We can't assert a specific duration, but it should be non-zero on most systems.
    assert!(elapsed.as_nanos() > 0, "elapsed was zero: {:?}", elapsed);
}
