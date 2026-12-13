//! Has the dylib export V8's C interface, the functions the `v8` crate's Rust
//! calls, so that the crates using dust_v8 can call them from the `v8` crate's
//! generic and inline code, which is compiled where it's used. rustc's export
//! list names only Rust's symbols. BUILD.bazel does the same for Bazel.
//!
//! Only on macOS so far. On Linux, rustc's version script hides every symbol
//! it doesn't list; on Windows, the library's symbols aren't marked for export
//! at all, so they would have to be listed by name.

/// The prefixes of the C interface's functions in rusty_v8's `binding.cc` and
/// `crdtp_binding.cc`.
const PREFIXES: [&str; 7] = [
    "v8__",
    "v8_inspector__",
    "cppgc__",
    "std__",
    "icu_",
    "simdutf__",
    "crdtp__",
];

fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        for prefix in PREFIXES {
            println!("cargo::rustc-link-arg=-Wl,-exported_symbol,_{prefix}*");
        }
    }
}
