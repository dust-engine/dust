//! dust_js as other crates use it: through its dylib.

/// A function of dust_js's reaches V8 inside the dylib.
#[test]
fn reports_the_engine_version() {
    let version = dust_js::engine_version();
    assert!(version.starts_with(|c: char| c.is_ascii_digit()), "{version}");
}
