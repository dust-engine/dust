//! Crate root for `//:dust_entry`, the Rust dylib the macOS app bundle
//! (`//apple:Dust`) runs the game from. `macos_application` links the bundle's
//! executable itself, from C-compatible deps, so a C `main` (`//apple:main`)
//! calls [`dust_main`] here. Like the game's other binaries, the dylib links
//! dust_v8 and Rust's standard library dynamically; the bundle ships them in
//! `Contents/Frameworks`.
//!
//! A dylib exports the items of the crates linked into it, among them
//! dust_vdb's, whose types need `generic_const_exprs` to be checked here too.
#![feature(generic_const_exprs)]
#![allow(incomplete_features)]

/// Runs the game, for the bundle's C `main`.
#[unsafe(no_mangle)]
pub extern "C" fn dust_main() {
    dust::run();
}
