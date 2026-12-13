"""The `rusty_v8` module extension: V8 as dust-engine/rusty_v8's releases prebuild it.

The fork rebuilds each of rusty_v8's releases, under the same tag, with V8's C interface
(the functions the v8 crate calls) given default visibility, so that crates/v8's dylib
can export it; upstream compiles it hidden. Its Rust is upstream's, so the v8 crate is
the one from crates.io.

For each platform, it downloads the release's static library and the Rust bindings
generated with it, which third_party/v8/BUILD.bazel links in place of the crate's build
script. Keep the version the one crates/v8/Cargo.toml pins. The release's assets list
their digests:

    gh api repos/dust-engine/rusty_v8/releases/tags/v<version> --jq '.assets[] | "\\(.name) \\(.digest)"'
"""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive", "http_file")

_RELEASE = "https://github.com/dust-engine/rusty_v8/releases/download/v158.1.0/"

# For each platform, by the name its repositories end in: the release's gzipped library
# and its sha256, the name the library unpacks to (the name in its gzip header), and the
# bindings and their sha256.
_PLATFORMS = {
    "macos_aarch64": struct(
        library = "librusty_v8_release_aarch64-apple-darwin.a.gz",
        library_sha256 = "f87e67eb0e11321758f6dd8961c60e98a257310596c90c5c053ae1d2926966b6",
        library_file = "librusty_v8.a",
        binding = "src_binding_release_aarch64-apple-darwin.rs",
        binding_sha256 = "9dc8fb82f9bc3b815396f4a0a59755aa3600192df0602167de801cad2c007506",
    ),
    "linux_x86_64": struct(
        library = "librusty_v8_release_x86_64-unknown-linux-gnu.a.gz",
        library_sha256 = "46da0973af2b7df31a01bb36ed3f804e42989377452ec26a22ad947422ec70cb",
        library_file = "librusty_v8.a",
        binding = "src_binding_release_x86_64-unknown-linux-gnu.rs",
        binding_sha256 = "b983a214c4ae807bb3cf733ac77f252c2c21f00ec32fd145036dc429db21021f",
    ),
    "windows_x86_64": struct(
        library = "rusty_v8_release_x86_64-pc-windows-msvc.lib.gz",
        library_sha256 = "89f2b615ff4bb6c93a2134928490cda930af65d064b06e09d32ca7c68fd821ac",
        library_file = "rusty_v8.lib",
        binding = "src_binding_release_x86_64-pc-windows-msvc.rs",
        binding_sha256 = "ec958ad68647b06165accd18020b589042d79deebd35a729d5f3410ef6b2d320",
    ),
}

def _rusty_v8_impl(module_ctx):
    for platform, assets in _PLATFORMS.items():
        # The library is a single gzipped file, which unpacks to the name in its header.
        http_archive(
            name = "rusty_v8_" + platform,
            build_file_content = 'exports_files(["%s"])' % assets.library_file,
            sha256 = assets.library_sha256,
            type = "gz",
            urls = [_RELEASE + assets.library],
        )
        http_file(
            name = "rusty_v8_binding_" + platform,
            downloaded_file_path = "src_binding.rs",
            sha256 = assets.binding_sha256,
            urls = [_RELEASE + assets.binding],
        )

    # Every download is pinned by its sha256, so the lockfile needn't record them.
    return module_ctx.extension_metadata(reproducible = True)

rusty_v8 = module_extension(
    implementation = _rusty_v8_impl,
    doc = "The prebuilt V8 static library and its Rust bindings, for each platform: " +
          "`@rusty_v8_<platform>` and `@rusty_v8_binding_<platform>`.",
)
