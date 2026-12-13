## Project Overview

Dust is a Rust-based 3D voxel rendering engine using physically-based ray tracing. Built on Bevy (ECS framework), Vulkan (GPU compute via pumicite/ash), and Slang (shader language compiled to SPIR-V).

## Build System

Hybrid Bazel + Cargo build. Bazel is the primary build system.

- **Build all:** `bazel build -c opt  //...`
- **Run:** `bazel run -c opt //:dust`
- **Cargo build:** `cargo build` (alternative, but Bazel handles shader compilation and asset bundling)
  - Build rust dependencies with bazel first
    `bazel build //third_party/ffx:ffx_lpm_cpu //crates/pbr/shaders:pbr_module_layout_macro //:runtime_assets //third_party/v8:cargo`
    On macOS, add `//third_party:kosmickrisp` to the same command.
  - Every binary links Rust's standard library dynamically, as `dust_v8`, a Rust dylib, needs: cargo through `-C prefer-dynamic` (`.cargo/config.toml`), Bazel through rules_rust's `experimental_link_std_dylib` (`.bazelrc`; a target's own `link_std_dylib` would leave a second, static copy of `core` in the link). So no profile can set `panic = "abort"`. VS Code's launch configurations point the loader at the toolchain's standard library (keep `.vscode/launch.json`'s toolchain in step with `rust-toolchain.toml`).
- **Run tests:** `cargo test` (vdb crate has dev-dependency on rand for tests)

### pumicite

We own pumicite (`dust-engine/pumicite`, local checkout at `../pumicite`), so fix bugs there rather than working around them in dust. Committed `Cargo.toml` must pin `pumicite` to a pushed commit hash (`rev`). To develop against local pumicite changes, add a `[patch]` section:

```toml
[patch."https://github.com/dust-engine/pumicite.git"]
pumicite = { path = "../pumicite" }
bevy_pumicite = { path = "../pumicite/crates/bevy" }
pumicite_types = { path = "../pumicite/crates/types" }
```

Keep `pumicite_types` in the list; Bazel's crate_universe splice fails without it. While the `[patch]` is in, build and test with cargo only, not Bazel: a Bazel repin against the local path rewrites `MODULE.bazel.lock` and writes generated `BUILD.bazel` files into `../pumicite`. Before committing dust, push the pumicite commit, bump the three `rev`s, and remove the `[patch]`.

## Driving a running game

```bash
mkdir -p .claude
DUST_CONSOLE_SOCKET=.claude/dust.sock cargo run --release > .claude/dust.log 2>&1   # in the background
cargo run --package dustctl -- --socket .claude/dust.sock 'world.entityCount'
```

Or if building with Bazel:
```bash
mkdir -p .claude
DUST_CONSOLE_SOCKET=.claude/dust.sock bazel run -c opt //:dust > .claude/dust.log 2>&1   # in the background

bazel build -c opt //crates/dustctl
bazel-bin/crates/dustctl/dustctl --socket .claude/dust.sock 'world.entityCount'
```

A console line is JavaScript, which runs in the console's context with the world as `globalThis.world`, and responds with its value or what it threw; dustctl joins its arguments into one line with spaces, unquoted. Put the socket in your own checkout's `.claude/`, so each worktree's game has its own. The game logs everything to its standard error, here `.claude/dust.log`; dustctl also prints the messages logged while it's connected, on its own standard error.

The console can't take screenshots for now: a `screenshot()` waits for the next frame, so it's to return a promise, which the console doesn't wait for yet.

## Architecture

### Workspace Crates

- **`crates/vdb/`** (`dust_vdb`) — Hierarchical voxel spatial index. A generic tree structure with configurable depth using const generics. Handles node pooling, bit-packed storage, and tree traversal. Tree shape configurable via `hierarchy!` macro. Performance-critical: compiled with `opt-level = 3` even in dev profile.

- **`crates/pbr/`** (`dust_pbr`) — PBR ray-tracing renderer. Manages the Vulkan ray-tracing pipeline, Shader Binding Table (SBT), camera, and sky atmosphere rendering. Shaders in `crates/pbr/shaders/` are written in Slang. The path tracer (`path_tracer.rs`) lights the scene, on by default; its paths end in a radiance cache, NVIDIA's SHaRC (`sharc.rs`, `shaders/sharc.slang`), or, with the cache off, it's the unbiased reference. With it off, the shadow pass lights the scene with the sun alone.

- **`crates/vox/`** (`dust_vox`) — Voxel geometry, materials, and MagicaVoxel `.vox` file loading. Defines the voxel tree hierarchy as `hierarchy!(3, 3, 2, VoxLeafNode)`. Provides hit group shaders for voxel ray intersection and shadow rays. The path tracer's rays march the voxels of the leaves they enter within their pass's `PathTracerPass::exact_distance` (0.5 units for the cached paths, all of them for the reference and direct light), and see each 4x4x4 leaf beyond it as its box, with an average material the leaf stores (`VoxLeafNode`, computed when an edit leaves the leaf).

- **`crates/ui/`** (`dust_ui`) — `BevyView`, the GPUI view the game runs in, and the thread split. GPUI (`gpui-pre`) owns the main thread and draws the UI into its own compositor layer; `BevyView` creates the Bevy app on a spawned thread, has a closure build it, and sets a runner that adds the `Swapchain` resource. The app draws into a second layer beneath GPUI's layer. That layer is the platform module's `GameLayer`, which also provides the runner and the cursor lock; `view.rs` and `lib.rs` are platform-neutral. On macOS (`src/apple/`, all the macOS code) the layer is a `CAMetalLayer` in a view beneath GPUI's view. A `CAMetalDisplayLink` on it updates the Bevy app once per display frame, and the game renders straight into the link's drawables, imported into Vulkan (`VK_EXT_metal_objects`) as the frame's `SwapchainImage`; there is no Vulkan surface or swapchain. Each thread runs code on the other by queueing closures: `GPUIChannel` (a Bevy resource) runs them with GPUI's `App`, `BevyChannel` (a GPUI global) with Bevy's `World`; `BevyChannel::run_every_frame` runs a system every frame until its handle is dropped (see `bridge.rs`). macOS only for now: other platforms need a module with their own `GameLayer`.

- **`crates/input/`** (`dust_input`) — The game's keyboard and mouse, read on the Bevy thread from the platform (GameController on macOS, GameInput on Windows) and written as `bevy_input` messages, only while the `CursorMode` state is attached (for gameplay); while it is detached (for the UI) the backend writes nothing, and keys held at detach are released. GameInput reports each device's state rather than its changes, so the Windows backend keeps comparing readings while detached and drops the changes; it needs the GameInput redistributable (`winget install Microsoft.GameInput`). `BevyView` sets it: a click on the game attaches the cursor, Escape and window deactivation detach it.

- **`crates/devtools/`** (`dust_devtools`) — DevTools dock and overlays as GPUI views. A view shows the world with `watch` (a system run every Bevy frame while the view is drawn), `read` (once, when it is shown) or `fetch` (once, each time it's called, as when the user picks something), and edits it through `dust_ui`'s `BevyChannel` (see `devtools.rs`). The Console tab runs lines of JavaScript (`console/command.rs`, which has the Bevy thread run them in `dust_js::with_console`) from its prompt and, when the game is started with `DUST_CONSOLE_SOCKET`, from a socket (`console/remote.rs`, which also describes the plain-text protocol); see "Driving a running game".

- **`crates/dustctl/`** (`dustctl`) — Command-line client that runs lines of JavaScript in a running game's console.

- **`crates/v8/`** (`dust_v8`) — The game's JavaScript: V8 (rusty_v8, pinned exactly) behind a game-level API that takes and returns Rust types; JavaScriptCore is to implement the same API on macOS. Host objects, their classes' members (typed ones are V8 fast API calls), and how their Rust values live in V8's C++ heap are documented in `src/lib.rs` and `src/host/`. V8 runs its queued tasks, garbage collection's among them, only in `Runtime::run_tasks`, which the game calls every frame. It's a Rust dylib with V8 inside: rusty_v8's prebuilt static library, as our fork `dust-engine/rusty_v8` rebuilds each of its releases with V8's C interface visible, downloaded by `third_party/v8/extensions.bzl`. The dylib exports that interface (`build.rs`, and `BUILD.bazel` for Bazel), so code compiled in the crates that use it, such as rusty_v8's generic code, calls V8 through it. It does so only on macOS so far: elsewhere, such code fails to link. To move to another `v8` version, wait for the fork's release of it (its `sync-releases` workflow builds one, under upstream's tag, a few hours after each of upstream's), then change the pin in `crates/v8/Cargo.toml` and the version and `sha256`s in `third_party/v8/extensions.bzl` (the release's assets list their digests: `gh api repos/dust-engine/rusty_v8/releases/tags/v<version> --jq '.assets[] | "\(.name) \(.digest)"'`).

- **`crates/js/`** (`dust_js`) — The game's JavaScript in Bevy, on top of `dust_v8`, which doesn't know Bevy. `JsPlugin` puts its `Runtime`, a `dust_v8::Runtime` with the classes dust_js makes in it, in the world as a NonSend resource (V8 runs a runtime only on the thread that made it), and runs its tasks every frame. `with_console` gives the console's scripts the world, for that call only, through `globalThis.world`, a read-only global that scripts can't replace or hide (`world.rs`). Scripts' `console` is V8's own, as in Chrome: V8 keeps the last 1000 calls in the contexts the runtime's `dust_v8::Inspector` inspects (dust_js inspects every context it makes), and a DevTools-protocol session reports them only while a console is attached (`dust_js::Runtime::attach_console`: DevTools' Console tab while it's shown, and each dustctl connection), replaying the kept ones first (`crates/v8/src/console/`). dust_js logs the calls through `tracing` with the target `js`, and the replayed ones with `js::replay`, which stderr leaves out (`console.rs`). So with no console attached, scripts' `console.log` reaches neither stderr nor DevTools. Console lines need a console attached; they run through the same session (REPL mode), and the values they and `console` calls show stay alive, for the console to explore, until it's cleared or the last console detaches. Scripts see Rust's values through bevy_reflect (`reflect/`; each typed field type, its JavaScript form and its conversions are in `reflect/typed.rs`, and `typed_fields!` lists them for the code that handles each): booleans, numbers and strings as JavaScript's own (`i64` and `u64` always as BigInts, `isize` and `usize` always as numbers, which throw past 2^53 - 1), an `Entity` as a BigInt of its bits, a fieldless enum as its variant's name, an `Option` as `null` or its value, any other value as a copy in a host object of a class made at runtime for its type, whose fields are accessors (typed ones fast API calls; a tuple's named by index; an enum's for each field name of its variants, throwing while it has another variant). Fields take plain objects too, an enum's as `{ variant: 'Circle', radius: 2 }`. Resources (`world.resource(name)`) and components (`world.get(entity, world.component(name))`, the class being the constructor of their objects' class) are live values instead, which read and write the world on each access; the values nested in them are objects of JavaScript classes (`reflect/nested.js`), not host objects, as V8 makes those far faster, which hold their root and path and read through the root class's typed methods. `cargo bench -p dust_v8` and `cargo bench -p dust_js` (or `bazel run -c opt //crates/v8:members_bench -- --bench`, `//crates/js:world_bench -- --bench`, and `//crates/js:dust_js_test -- --bench` for reflected values' reads, whose benchmarks are in `reflect/benches.rs`) time scripts' reads with libtest's `#[bench]`, 100,000 reads an iteration; run them before and after a change to either crate, as reads aren't to get slower.

- **`src/main.rs`** — Application entry point.

### Vulkan Layers

- **`layers/metal_objects/`** (`VK_LAYER_DUST_metal_objects`) — Implements `VK_EXT_metal_objects`, which the Vulkan SDK's KosmicKrisp doesn't have, by reading (and, to import a texture, writing) the driver's own structs. The byte offsets into them are only valid for one build of the driver, so the layer looks them up by `driverUUID` and doesn't offer the extension on a build it doesn't know. After changing `VULKAN_SDK_VERSION`, run `bazel run //layers/metal_objects:find_offsets`, add its output to `kDrivers` in `metal_objects.cc`, and run `bazel test //layers/metal_objects:metal_objects_test`. The layer is a runtime asset. In `Dust.app` it sits in `Contents/Resources/vulkan/explicit_layer.d`, where the loader looks; under `bazel run` or cargo, `run()` in `src/lib.rs` points the loader to it. `build_app` enables it.

### Rendering Pipeline

1. PBR ray-tracing pass → HDR output + G-buffers (albedo, normal, depth)
2. Path tracer (SHaRC update and resolve, direct light, paths) → lighting; or, with path tracing off, the shadow pass → the sun's direct light
3. Tone-mapping compute pass → HDR to LDR
4. GPUI overlay, drawn and presented separately in its own layer

### Shader Compilation

Shaders are written in Slang (`.slang` files) and compiled to SPIR-V via custom Bazel rules (`slang_shader`, `slang_playout` in `//third_party:pumicite_cli.bzl`). Pipeline layouts are generated as Rust code. Shader binaries are bundled as Bazel runfiles.

### Key Dependencies

- **Bevy 0.17.0-dev** — Heavily patched from `dust-engine/bevy` fork (`release-0.17.3` branch). Multiple workspace patches in `Cargo.toml`.
- **pumicite / bevy_pumicite** — Custom Vulkan abstraction layer and Bevy integration.
- **ash** — Vulkan FFI (custom fork with patches).
- **shader-slang** — Slang compiler bindings.

### Third Party / Bazel

`third_party/` contains custom BUILD files for external C/C++ dependencies:
- `vma.BUILD.bazel` — VulkanMemoryAllocator
- `slang_rs.BUILD.bazel` — shader-slang Rust bindings
- `SHARC.BUILD.bazel` — NVIDIA SHaRC headers, included by shaders
- `pumicite_cli.bzl` — Bazel macros for shader compilation rules
- `v8/` — the prebuilt V8 static library and its Rust bindings, for each platform, that the `v8` crate links in place of its build script's download (downloaded by `extensions.bzl`), and (`:cargo`) their copies for cargo builds

## Known Issues

### Retaining a `Handle` doesn't retain the asset

`Assets::insert` and `Assets::remove` replace or drop an asset while handles to it exist, and code with `Assets::get_mut` replaces the buffers inside it (`VoxMaterial::reserve`, `VoxGeometryLeafStorage::resize`). A frame's SBT records point at those buffers by device address, so changing or dropping a `VoxGeometry`, `VoxMaterial` or `VoxPalette` while a frame that reads it is on the GPU frees memory the GPU is still reading. Holding a `Handle` until the frame finishes doesn't prevent it. Not fixed yet; the rainbow demo grows its material in place and drops its old assets on every pass. This is one reason to drop `bevy_asset`.

## Agent Best Practices

## Comments
- Your comments should not be there to reflect what you were thinking when you were writing the code.
  They should rather be optimized for a human reader, written in a way that makes it easy to understand for a human.
- Write down only what isn't obvious from the code: a non-obvious invariant, a safety condition, why a simpler-looking
  alternative is wrong, the motivation on why the code was written this way. Do not make random references or examples
  that are only relevant to what you're currently working on.
- A constraint of an API goes in that API's docs, where everyone who uses it will see it,
  not at one call site.
- No working notes: no why-I-checked-this, no what-I-ruled-out, no future what-ifs, no narrating which path the compiler
  takes. Those belong in your own context window.
- Human readers have limited bandwidth, they're not going to read three full paragraphs of your comments. Your comments
  are there to make your code easier to understand for a human. If you need to write three full paragraphs, a human will
  most likely TLDR it.

## CLAUDE.md
- This document is for you and other Claude agents. It will be loaded by every agent working on this repository. As such,
  you should only put information every Claude agent must know before working on this repository.
