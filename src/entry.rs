//! Crate root for `//:dust_entry`, the dylib the macOS app bundle
//! (`//apple:Dust`) runs the game from. `macos_application` links the bundle's
//! executable itself, from C-compatible deps, so a C `main` (`//apple:main`)
//! calls [`dust_main`] here. The dylib is a `cdylib`, which has V8 and Rust's
//! standard library linked into it, and which rustc links with the frameworks
//! the game's crates ask for.

/// Runs the game, for the bundle's C `main`.
#[unsafe(no_mangle)]
pub extern "C" fn dust_main() {
    dust::run();
}
