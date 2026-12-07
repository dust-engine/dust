"""The `rusty_v8` module extension: V8 as the v8 crate's release prebuilds it.

For each platform, it downloads the release's static library and the Rust bindings
generated with it, which third_party/v8/BUILD.bazel links in place of the crate's build
script. Keep the version the one crates/v8/Cargo.toml pins. The release's assets list
their digests:

    gh api repos/denoland/rusty_v8/releases/tags/v<version> --jq '.assets[] | "\\(.name) \\(.digest)"'
"""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive", "http_file")

_RELEASE = "https://github.com/denoland/rusty_v8/releases/download/v158.0.0/"

# For each platform, by the name its repositories end in: the release's gzipped library
# and its sha256, the name the library unpacks to (the name in its gzip header), and the
# bindings and their sha256.
_PLATFORMS = {
    "macos_aarch64": struct(
        library = "librusty_v8_release_aarch64-apple-darwin.a.gz",
        library_sha256 = "203e881127da14e928f4fff6de5433bfd6c93519828ee9c822786836f63bc358",
        library_file = "librusty_v8.a",
        binding = "src_binding_release_aarch64-apple-darwin.rs",
        binding_sha256 = "07e8fec5079dd66884d089ee6b93b6348080267b822ab52b9f7b19fedff32dd7",
    ),
    "linux_x86_64": struct(
        library = "librusty_v8_release_x86_64-unknown-linux-gnu.a.gz",
        library_sha256 = "b89ed93ae31c4ba66b3660b736df2a27f8e9382dceec70126f15b6b55f56bf07",
        library_file = "librusty_v8.a",
        binding = "src_binding_release_x86_64-unknown-linux-gnu.rs",
        binding_sha256 = "2fbe95aeae129a215b01f5934443be1091f12bd8fc7d3e5a599e8e1c52f41403",
    ),
    "windows_x86_64": struct(
        library = "rusty_v8_release_x86_64-pc-windows-msvc.lib.gz",
        library_sha256 = "1f40416716d248b3b14c2cb63124476b36c195838f75644d19eddbcacaa6694e",
        library_file = "rusty_v8.lib",
        binding = "src_binding_release_x86_64-pc-windows-msvc.rs",
        binding_sha256 = "eac11a5c2875306002432e66fb82b99259dbe001346f0c537032bb4b4dc297f2",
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
