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
  - Cargo links Rust's standard library dynamically (`-C prefer-dynamic` in `.cargo/config.toml`), as `dust_v8`, a Rust dylib, needs; so no profile can set `panic = "abort"`. Bazel does too, for every target (rules_rust's `experimental_link_std_dylib` in `.bazelrc`); a target's own `link_std_dylib` isn't enough, as it leaves the static standard library in the link too, and the binary with two copies of `core`. `cargo run` and `cargo test` find the toolchain's standard library; VS Code's launch configurations point the loader at it with `DYLD_FALLBACK_LIBRARY_PATH` (update the toolchain in `.vscode/launch.json` with `rust-toolchain.toml`).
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

- **`crates/devtools/`** (`dust_devtools`) — DevTools dock and overlays as GPUI views. A view shows the world with `watch` (a system run every Bevy frame while the view is drawn), `read` (once, when it is shown) or `fetch` (once, each time it's called, as when the user picks something), and edits it through `dust_ui`'s `BevyChannel` (see `devtools.rs`). The Console tab runs lines of JavaScript (`console/command.rs`, which has the Bevy thread run them with `dust_js::eval_console_command`) from its prompt and, when the game is started with `DUST_CONSOLE_SOCKET`, from a socket (`console/remote.rs`, which also describes the plain-text protocol); see "Driving a running game".

- **`crates/dustctl/`** (`dustctl`) — Command-line client that runs lines of JavaScript in a running game's console.

- **`crates/v8/`** (`dust_v8`) — The game's JavaScript: V8, behind an API at the level of the game, which takes and returns Rust types, not V8's. A `Runtime` (a V8 isolate: a heap, on one thread) makes `Context`s, global scopes such as the console's or a plugin's; `Runtime::enter` runs Rust in one with a `Scope`, whose `eval` runs a script as a console runs a line, and returns its value as V8 describes it for debugging (`to_detail_string`, which runs none of the script's code), or what it threw. Scripts call Rust through host objects (`HostObject`): JavaScript objects whose properties are implemented in Rust, through a `Scope` and `Value`s (wrappers of V8's handle scope and `Local`s, compiled in the dylib). Each type of them has its own template, a class named for the type (so the console shows `#<T>`), with the members the type declares (`HostObject::members`, `Members`): accessors, each object's own properties, and methods on the prototype, which V8 calls directly, and only with an object of the class as the receiver (each member's function has the class's `v8::Signature`); and, if the class adds them (`Members::named`, `Members::indexed`, which the default `members` calls), interceptors, which call the type's `get`, `set` and `keys` for the other properties. A member declared with `getter`, `setter` or `method` takes a `&T` and `bool`, `i32`, `u32`, `f32` or `f64` arguments and returns one or `()`, or either in a `Result` with an `Error` (a JavaScript error type and its message, which needs no `Scope`, as a fast callback has none): V8 calls it directly from optimized code (V8's fast API calls, `build_fast`, about 3 ns against 40 for an interceptor), through a fast callback generic over the closure, whose static type information is associated consts of a generic type, and through a slow callback, which converts arguments as JavaScript does (`ToNumber`, `ToInt32`, ...), from code V8 hasn't optimized; one declared with `js_getter`, `js_setter` or `js_method` takes a `Scope` and `Value`s, and V8 calls it only through its slow callback. A named property interceptor, but not an indexed one, keeps V8 from calling any of an object's members through their fast callbacks. A member's closure that needs no storage (captures nothing, nothing to drop) isn't stored: its callbacks make a `&F` from a dangling pointer, valid as `F` is zero-sized; one that captures lives in a wrappable wrapped by its function's data. `Scope::class` makes a class at runtime from members known only then, such as a reflected type's fields, whose objects `Scope::instance` makes. The interceptors and members' callbacks are generic functions, monomorphized for the type (`host.rs`): compiled in the crate that uses the type, they call V8 only through non-generic functions in the dylib, and an interceptor gets its holder through rusty_v8's own binding `v8__PropertyCallbackInfo__Holder`, which `host.rs` declares, as rusty_v8 offers the holder only to its own wrappers of callbacks. `Scope::function` makes a JavaScript function of a Rust closure the same way, with a callback generic over the closure's type, which rusty_v8's public API is enough for. Each object or function owns its Rust value, boxed in a wrappable (`Wrappable`), a garbage-collected object in V8's C++ heap (cppgc) that the object, its wrapper, wraps (`v8::Object::wrap`; for a function, an object made to be its data), which the garbage collector destroys after the wrapper, or the runtime with the rest: only major collections free wrappables, and they're swept as V8 allocates too, so a value's `Drop` can run during any call that allocates. Only objects of templates' classes can be wrappers (`is_api_wrapper`), and V8's `Object::Unwrap` reads any object as if it were one, so code that unwraps a value scripts gave it, as `Value::as_host::<T>` does (which reads a host object's type from its wrappable), checks that first. Rust reads the objects and arrays scripts pass it (`Value::as_object`, `Value::as_array`), each read in a `TryCatch`, as reading can run code that throws: an `Exception` is always the value thrown, which Rust can throw on or ignore. The `Scope` that `Runtime::enter` gives a closure also makes values in its context and puts them on its globals (`Scope::set_global`), as host objects' methods and functions' closures can too. V8 queues tasks for the runtime's thread, among them its collections' work, which run only in `Runtime::run_tasks`, so the game calls it every frame (`JsPlugin` does). It is V8 on every platform for now, through the `v8` crate (rusty_v8), pinned exactly; JavaScriptCore is to implement the same API on macOS, and may use JSC's private API. It's a Rust dylib (`crate-type = ["dylib"]`, `rust_dylib_library`) with V8 inside, so the game and each test link V8 dynamically; the `v8` crate's Rust code and C++ code call each other, so both are in it. Code compiled into the crates that use it can't call V8, whose functions are hidden in the dylib, so a `dust_v8` function that calls V8 can't be generic or `#[inline]` (a generic one can call those that do, but not rusty_v8's generic code that calls V8, such as `cppgc::make_garbage_collected`, which is why there is one wrappable type), no V8 type is in its API (a wrapper that only holds a `Local`, such as `Value`, can be), and a type holding V8 handles drops them in its own `Drop` (as `Runtime` does); one that breaks this fails to link where it's called, in a release build if not in a debug one. Optimized builds compile it as one codegen unit (`Cargo.toml`'s `[profile.release.package.dust_v8]`, `crates/v8/BUILD.bazel`'s `rustc_flags` under `-c opt`): rustc inlines across units only `#[inline]` functions, so with several, whether a hot path such as a call from a script inlined rusty_v8's generic code depended on which unit each landed in, which unrelated changes moved, by a few nanoseconds a call. A binary that uses it links Rust's standard library dynamically, as every binary does, under cargo and Bazel (see "Build System"). The macOS app bundle (`//apple:Dust`) can't run the game from a staticlib, which can't hold a Rust dylib: its executable is a C `main` (`apple/main.c`) that runs the game from a Rust dylib, `//:dust_entry` (which enables `generic_const_exprs`, as a dylib exports the types of the crates in it, dust_vdb's among them), and the bundle ships that dylib, dust_v8's and the standard library's in `Contents/Frameworks`, as `macos_application` does with the dylibs its deps link. It links the V8 the crate's release prebuilds rather than building V8, which the `rusty_v8` module extension (`third_party/v8/extensions.bzl`) downloads: under Bazel `third_party/v8` links it in place of the crate's build script, and under cargo `.cargo/config.toml` points the build script at the copy `//third_party/v8:cargo` puts in `bazel-bin`, so the build script doesn't download it. To move to another `v8` version, change the pin in `crates/v8/Cargo.toml` and the version and `sha256`s in `third_party/v8/extensions.bzl`, check that the binding `host.rs` declares has the same signature in the new `src/function.rs` (the release's assets list their digests: `gh api repos/denoland/rusty_v8/releases/tags/v<version> --jq '.assets[] | "\(.name) \(.digest)"'`).

- **`crates/js/`** (`dust_js`) — The game's JavaScript in Bevy, on top of `dust_v8`, which doesn't know Bevy; everything about Bevy goes here. `JsPlugin` puts a `dust_v8::Runtime` in the world as a NonSend resource: V8 runs a runtime only on the thread that made it, so systems access it with `NonSend<Runtime>` or `NonSendMut<Runtime>`, which Bevy runs on the app's thread, the one that builds the plugins. It runs the runtime's queued tasks (`Runtime::run_tasks`) every frame, in `Last`. It also makes the console's context: `eval_console_command` runs a script there with the world as `globalThis.world` (`world.rs`) for that call only, a host object that owns a `Scoped` (a `&mut T` scoped to one call: `Scoped::set` makes it available while a closure runs, and the code that runs meanwhile borrows it with `Scoped::with`, one borrow at a time) that the call sets to the world while the script runs (`Scope::eval`), taking the runtime and the console out of the world meanwhile. It links `dust_v8`, so its tests and the binaries that use it link Rust's standard library dynamically.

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
