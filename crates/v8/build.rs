//! Has the dylib export V8's C interface, the functions the `v8` crate's Rust
//! calls, so that the crates using dust_v8 can call them from the `v8` crate's
//! generic and inline code, which is compiled where it's used. rustc's export
//! list names only Rust's symbols.
//!
//! Bazel runs this too, as a tool, and passes rustc the link arguments it
//! prints (see BUILD.bazel).

use std::env;
use std::fmt::Display;
use std::fs;
use std::path::Path;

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
    println!("cargo::rerun-if-changed=build.rs");
    match env::var("CARGO_CFG_TARGET_OS").as_deref() {
        // Our fork of rusty_v8 compiles the interface with default visibility,
        // which these patterns need.
        Ok("macos") => {
            for prefix in PREFIXES {
                link_arg(format!("-Wl,-exported_symbol,_{prefix}*"));
            }
        }
        Ok("linux") => linux(),
        Ok("windows") => windows(),
        _ => {}
    }
}

fn link_arg(arg: impl Display) {
    println!("cargo::rustc-link-arg={arg}");
}

/// rustc links the dylib with a version script that hides each symbol it
/// doesn't list, so a second one exports the interface. lld merges the two;
/// GNU ld can't combine two anonymous version scripts. `-Bsymbolic-functions`
/// keeps the dylib's own calls to the interface direct, not through the PLT.
fn linux() {
    let script = Path::new(&env::var("OUT_DIR").unwrap()).join("exports.map");
    let globals: String = PREFIXES
        .iter()
        .map(|prefix| format!("    {prefix}*;\n"))
        .collect();
    fs::write(&script, format!("{{\n  global:\n{globals}}};\n")).unwrap();
    link_arg("-fuse-ld=lld");
    link_arg("-Wl,-Bsymbolic-functions");
    link_arg(format!("-Wl,--version-script={}", script.display()));
}

/// A DLL exports only the symbols it's given by name, so this reads the
/// interface's names from V8's archive.
fn windows() {
    println!("cargo::rerun-if-env-changed=RUSTY_V8_ARCHIVE");
    let archive = env::var("RUSTY_V8_ARCHIVE")
        .expect("RUSTY_V8_ARCHIVE names V8's archive (see .cargo/config.toml)");
    println!("cargo::rerun-if-changed={archive}");
    let bytes = fs::read(&archive).unwrap_or_else(|error| panic!("reading {archive}: {error}"));
    let mut names: Vec<&str> = symbols(&bytes)
        .unwrap_or_else(|| panic!("{archive} has no symbol table"))
        .into_iter()
        .filter(|name| PREFIXES.iter().any(|prefix| name.starts_with(prefix)))
        .collect();
    names.sort_unstable();
    names.dedup();
    assert!(
        !names.is_empty(),
        "{archive} defines none of V8's C interface"
    );
    for name in names {
        link_arg(format!("/EXPORT:{name}"));
    }
}

/// The names in an archive's symbol table, its first member, named `/`: a
/// big-endian count, as many offsets, then as many NUL-terminated names. Both
/// MSVC's and GNU's archives begin with one.
fn symbols(archive: &[u8]) -> Option<Vec<&str>> {
    let member = archive.strip_prefix(b"!<arch>\n")?;
    // A member's 60-byte header has its name in the first 16 bytes, and its
    // size, in decimal, at 48..58.
    if member.get(..16)?.trim_ascii_end() != b"/" {
        return None;
    }
    let size: usize = std::str::from_utf8(member.get(48..58)?)
        .ok()?
        .trim()
        .parse()
        .ok()?;
    let table = member.get(60..60 + size)?;
    let count = u32::from_be_bytes(table.get(..4)?.try_into().ok()?) as usize;
    let names = table.get(4 + 4 * count..)?;
    names
        .split(|&byte| byte == 0)
        .take(count)
        .map(|name| std::str::from_utf8(name).ok())
        .collect()
}
