// `dust_vdb`'s tree API carries `generic_const_exprs` bounds; the accessor calls in
// `paint_rainbow_wedge` need the feature here too.
#![feature(generic_const_exprs)]
#![feature(f16)]

mod emissive_room;

use std::time::Duration;

use avian3d::parry::query::{DefaultQueryDispatcher, QueryDispatcher as _};
use avian3d::prelude::*;
use bevy::prelude::*;
use bevy::scene::{CachedSceneAsset, CommandsSceneExt};
use bevy_pumicite::CreateDevice;
use dust_vox::{
    VoxGeometry, VoxInstance, VoxMaterial, VoxMaterialEditor, VoxModel, VoxModelBLASRebuild,
    VoxModelCollider, VoxPalette,
};
use pumicite::Allocator;

use dust_character::{Character, CharacterCamera, CharacterPlugin, View, ViewChanged};
use gpui::{AppContext as _, Focusable as _, ParentElement as _, Styled as _};
use tracing_subscriber::filter::filter_fn;
use tracing_subscriber::layer::SubscriberExt as _;
use tracing_subscriber::util::SubscriberInitExt as _;
use tracing_subscriber::{EnvFilter, Layer as _};

#[derive(Component)]
struct MovingTeapot {
    origin: Vec3,
    radius: f32,
    height: f32,
    angular_speed: f32,
    spin_speed: f32,
}

const RAINBOW_INNER_RADIUS: f32 = 60.0;
const RAINBOW_STRIPE_THICKNESS: f32 = 4.0;
const RAINBOW_NUM_STRIPES: u32 = 7;
const RAINBOW_DEPTH: u32 = 6;
const RAINBOW_WEDGES: u32 = 64;
const RAINBOW_HOLD_TICKS: u32 = 24;
const RAINBOW_TICK_SECONDS: f32 = 0.01;
const RAINBOW_WORLD_TRANSLATION: Vec3 = Vec3::new(26.0, 24.0, 24.0);

// Palette indices into VoxPalette::colorful() approximating ROYGBIV.
// VoxMaterial stores `value - 1` as the palette index, and value 0 is the
// "empty" sentinel — so each entry here is (palette_index + 1).
const RAINBOW_STRIPE_VALUES: [u8; RAINBOW_NUM_STRIPES as usize] = [1, 22, 43, 86, 142, 185, 206];

#[derive(Resource)]
struct RainbowDemo {
    model_entity: Entity,
    instance_entity: Entity,
    geometry: Handle<VoxGeometry>,
    material: Handle<VoxMaterial>,
    palette: Handle<VoxPalette>,
    progress: u32,
    hold_remaining: u32,
    timer: Timer,
}

/// Runs the game: the window, with the game's `BevyView` and the DevTools
/// overlay over it, and the console's socket if `DUST_CONSOLE_SOCKET` asks for
/// one. The Bevy app runs on a thread of its own, and the UI on this one, the
/// main thread.
pub fn run() {
    // macOS has no Vulkan loader or driver of its own, so the game uses the Vulkan SDK's
    // loader and KosmicKrisp. In the app bundle, we open the loader with dlopen, which finds
    // it in `Contents/Frameworks` by the executable's rpath. The loader then finds
    // KosmicKrisp and our Vulkan layer by their manifests in `Contents/Resources/vulkan`.
    // Under `bazel run` or cargo, all of them are in runfiles or bazel-bin, where neither
    // dlopen nor the loader looks. So we open the loader by its path, and point it to the
    // manifests.
    #[cfg(target_os = "macos")]
    let loader = match dust_app::BazelAssetReader::new() {
        // SAFETY: the library that dlopen finds by the Vulkan loader's name is taken to be
        // one, which is safe to load.
        dust_app::BazelAssetReader::Bundle { .. } => unsafe { pumicite::ash::Entry::load() },
        assets => {
            // VK_DRIVER_FILES makes the loader use only KosmicKrisp, and not a driver installed
            // on the system. If it's set already, or its old name VK_ICD_FILENAMES is, it names
            // the driver to use instead, so we leave it.
            if std::env::var_os("VK_DRIVER_FILES").is_none()
                && std::env::var_os("VK_ICD_FILENAMES").is_none()
            {
                let driver = assets
                    .resolve("dust/third_party/kosmickrisp/libkosmickrisp_icd.json".as_ref())
                    .unwrap();
                // SAFETY: no other thread has been started that could read the environment.
                unsafe { std::env::set_var("VK_DRIVER_FILES", driver) };
            }
            // `build_app` enables our layer, so we add its directory to VK_ADD_LAYER_PATH. But
            // if VK_LAYER_PATH is set, as it may be to use the validation layers, the loader
            // only searches that, so then we add it there.
            let layer = assets
                .resolve("dust/layers/metal_objects/VkLayer_dust_metal_objects.json".as_ref())
                .unwrap();
            let variable = match std::env::var_os("VK_LAYER_PATH") {
                Some(_) => "VK_LAYER_PATH",
                None => "VK_ADD_LAYER_PATH",
            };
            let others = std::env::var_os(variable).unwrap_or_default();
            let directories = std::iter::once(layer.parent().unwrap().to_owned())
                .chain(std::env::split_paths(&others));
            // SAFETY: no other thread has been started that could read the environment.
            unsafe { std::env::set_var(variable, std::env::join_paths(directories).unwrap()) };

            let loader = assets
                .resolve("dust/third_party/kosmickrisp/libvulkan.1.dylib".as_ref())
                .unwrap();
            // SAFETY: the file is the Vulkan SDK's loader, which is safe to load.
            unsafe { pumicite::ash::Entry::load_from(loader) }
        }
    }
    .unwrap();
    // SAFETY: the library that dlopen finds by the Vulkan loader's name is taken to be one,
    // which is safe to load.
    #[cfg(not(target_os = "macos"))]
    let loader = unsafe { pumicite::ash::Entry::load() }.unwrap();
    let console_log = init_logging();
    gpui_platform::application()
        .with_assets(gpui_kit_assets::Assets)
        .run(move |cx: &mut gpui::App| {
            gpui_component::init(cx);
            dust_devtools::serve_console_socket(&console_log, cx);
            let window_options = gpui::WindowOptions {
                window_bounds: Some(gpui::WindowBounds::Windowed(gpui::Bounds::centered(
                    None,
                    gpui::size(gpui::px(1280.), gpui::px(720.)),
                    cx,
                ))),
                titlebar: Some(gpui::TitlebarOptions {
                    title: Some("Dust".into()),
                    ..default()
                }),
                ..default()
            };
            cx.open_window(window_options, |window, cx| {
                let game = cx.new(|cx| {
                    dust_ui::BevyView::new(move |app| build_app(app, loader), window, cx)
                });
                // The app quits once the game has exited. Closing the window asks
                // it to, and leaves the window open until then.
                cx.subscribe(&game, |_, _: &dust_ui::BevyExited, cx| cx.quit())
                    .detach();
                window.on_window_should_close(cx, {
                    let game = game.downgrade();
                    move |_, cx| {
                        game.read_with(cx, |game, _| game.exit()).ok();
                        false
                    }
                });
                let overlay = dust_devtools::overlay(console_log, window, cx);
                window.focus(&game.focus_handle(cx), cx);
                // Transparent, so the game shows through.
                cx.new(|cx| {
                    gpui_component::Root::new(cx.new(|_| MainView { game, overlay }), window, cx)
                        .bg(gpui::transparent_black())
                })
            })
            .expect("failed to open the window");
            cx.activate(true);
        });
}

/// The window's root view: the game, with the DevTools overlay over it.
struct MainView {
    game: gpui::Entity<dust_ui::BevyView>,
    overlay: gpui::Entity<dust_devtools::DevTools>,
}

impl gpui::Render for MainView {
    fn render(
        &mut self,
        _: &mut gpui::Window,
        _: &mut gpui::Context<Self>,
    ) -> impl gpui::IntoElement {
        gpui::div()
            .size_full()
            .child(self.game.clone())
            .child(gpui::div().absolute().inset_0().child(self.overlay.clone()))
    }
}

/// Installs the global `tracing` subscriber, which prints log messages to
/// stderr and copies them into the DevTools console, and returns the console's
/// [`ConsoleLog`](dust_devtools::ConsoleLog). `log` records go through it too.
///
/// The filter lets through info and above; `RUST_LOG` adds directives to that,
/// so `RUST_LOG=dust_pbr=debug` keeps info from the other targets.
fn init_logging() -> dust_devtools::ConsoleLog {
    let (console_layer, console_log) = dust_devtools::console_layer();
    let directives = std::env::var(EnvFilter::DEFAULT_ENV).unwrap_or_default();
    tracing_subscriber::registry()
        .with(EnvFilter::new(format!("info,{directives}")))
        .with(
            tracing_subscriber::fmt::layer()
                .with_writer(std::io::stderr)
                // The scripts' calls to `console` that a console attaching
                // replays, which stderr showed, or wasn't to.
                .with_filter(filter_fn(|metadata| {
                    metadata.target() != dust_js::REPLAY_TARGET
                })),
        )
        .with(console_layer)
        .init();
    console_log
}

fn build_app(app: &mut bevy::app::App, loader: pumicite::ash::Entry) {
    app.insert_resource(pumicite::instance::InstanceBuilder::new(
        std::sync::Arc::new(loader),
    ));
    // The Vulkan SDK's KosmicKrisp doesn't have VK_EXT_metal_objects, so a layer implements
    // it.
    #[cfg(target_os = "macos")]
    bevy_pumicite::PumiciteApp::add_instance_layer(app, c"VK_LAYER_DUST_metal_objects").unwrap();

    app.add_plugins(dust_app::DustApp)
        // Without `LogPlugin`: `run` has installed the global subscriber.
        .add_plugins(bevy::DefaultPlugins)
        // After `DefaultPlugins`' `StatesPlugin`.
        .add_plugins(dust_input::InputPlugin)
        .add_plugins(bevy_pumicite::DebugUtilsPlugin::default())
        .add_plugins(bevy_pumicite::DeviceFaultPlugin)
        .add_plugins(dust_pbr::upscaler::UpscalerSetupPlugin)
        .add_plugins(bevy_pumicite::PumicitePlugin::default());

    // Dust plugins
    app.add_plugins(dust_pbr::PbrRenderPlugin)
        .add_plugins(dust_vox::VoxPlugin)
        .add_plugins(dust_devtools::GfxDebugPlugin)
        // The console's JavaScript.
        .add_plugins(dust_js::JsPlugin);

    // Physics: avian, with `VdbShape` collider pairs routed to `dust_physics`.
    // Loaded `.vox` instances come with colliders; see `dust_vox::physics`.
    app.add_plugins(PhysicsPlugins::default())
        .insert_resource(QueryDispatcher::new(Box::new(
            dust_physics::VdbDispatcher::new().chain(DefaultQueryDispatcher),
        )))
        .add_plugins(CharacterPlugin);

    app.world_mut().spawn((
        dust_pbr::camera::Camera::default(),
        GlobalTransform::default(),
        Transform::default(),
    ));

    // `DUST_SCENE` picks the scene: `castle` (the default) or `emissive_room`.
    match std::env::var("DUST_SCENE").as_deref() {
        Ok("emissive_room") => {
            app.add_plugins(emissive_room::EmissiveRoomPlugin);
        }
        scene => {
            if let Ok(scene) = scene
                && scene != "castle"
            {
                warn!("Unknown DUST_SCENE {scene:?}; loading the castle");
            }
            app.add_systems(
                Startup,
                (startup_system, setup_rainbow_demo).after(CreateDevice),
            )
            .add_systems(Update, (animate_teapot_system, update_rainbow_demo_system));
        }
    }
}

/// Marks the character's visible placeholder body, present only in third person.
#[derive(Component)]
struct CharacterBody;

/// teapot.vox is 126x80x61 voxels at 1/16 unit, so 3.8 units tall; this brings
/// it down to the capsule's 1.8.
const CHARACTER_BODY_SCALE: f32 = 0.47;

fn startup_system(mut commands: Commands, camera: Single<Entity, With<dust_pbr::camera::Camera>>) {
    // `queue_spawn_scene` rather than `spawn_scene`: the `.vox` files are scene
    // dependencies that have not loaded yet, and queueing waits for them.
    commands
        .queue_spawn_scene(CachedSceneAsset::from("bazel://dust/assets/castle.vox"))
        .insert(RigidBody::Static);

    let teapot_origin = Vec3::new(12.2, 26.0, 18.0);
    let mut teapot_transform = Transform::from_translation(teapot_origin);
    teapot_transform.scale = Vec3::splat(1.5);

    // The teapots are placed through a parent entity holding the transform and the
    // rigid body: a `.vox` scene's root carries its own `Transform`, which replaces
    // whatever the entity had once the queued scene applies. The scene root sits at
    // the parent's origin, and avian attaches the instances' colliders to the
    // nearest ancestor body.
    let moving_teapot = commands
        .spawn((
            MovingTeapot {
                origin: teapot_origin,
                radius: 56.0,
                height: 18.0,
                angular_speed: 0.6,
                spin_speed: 1.4,
            },
            // Animated by `animate_teapot_system`: physics follows its transform.
            RigidBody::Kinematic,
            teapot_transform,
        ))
        .id();
    commands
        .queue_spawn_scene(CachedSceneAsset::from("bazel://dust/assets/teapot.vox"))
        .insert(ChildOf(moving_teapot));

    // A second teapot, dropped onto the castle under gravity.
    let falling_teapot = commands
        .spawn((
            RigidBody::Dynamic,
            Transform::from_translation(Vec3::new(12.2, 110.0, 18.0)),
        ))
        .id();
    commands
        .queue_spawn_scene(CachedSceneAsset::from("bazel://dust/assets/teapot.vox"))
        .insert(ChildOf(falling_teapot));

    // The player: a capsule dropped onto the castle roof, driving the window's
    // render camera. Starts in first person, so no body is spawned until the
    // view toggles; `on_view_changed` handles that.
    let character = Character::default();
    let collider = character.collider();
    let character = commands
        .spawn((
            character,
            collider,
            Transform::from_translation(Vec3::new(14.0, 40.0, 18.0)),
        ))
        .observe(on_view_changed)
        .id();
    commands.entity(*camera).insert(CharacterCamera(character));
}

fn on_view_changed(
    event: On<ViewChanged>,
    bodies: Query<(Entity, &ChildOf), With<CharacterBody>>,
    mut commands: Commands,
    mut reset_history: MessageWriter<dust_pbr::upscaler::ResetHistory>,
) {
    reset_history.write(dust_pbr::upscaler::ResetHistory);
    match event.view {
        View::FirstPerson => {
            for (body, child_of) in &bodies {
                if child_of.parent() == event.entity {
                    commands.entity(body).despawn();
                }
            }
        }
        View::ThirdPerson => {
            // Placeholder body: the teapot, centred on the capsule. Its instance
            // colliders attach to the character's kinematic body; the controller
            // excludes them from its own casts.
            let body = commands
                .spawn((
                    CharacterBody,
                    Transform::from_scale(Vec3::splat(CHARACTER_BODY_SCALE)),
                    ChildOf(event.entity),
                ))
                .id();
            commands
                .queue_spawn_scene(CachedSceneAsset::from("bazel://dust/assets/teapot.vox"))
                .insert(ChildOf(body));
        }
    }
}

fn animate_teapot_system(time: Res<Time>, mut teapots: Query<(&MovingTeapot, &mut Transform)>) {
    let elapsed = time.elapsed_secs();

    for (teapot, mut transform) in teapots.iter_mut() {
        let angle = elapsed * teapot.angular_speed;
        transform.translation = teapot.origin
            + Vec3::new(
                angle.cos() * teapot.radius,
                (angle * 1.7).sin() * teapot.height,
                angle.sin() * teapot.radius,
            );
        transform.rotation = Quat::from_rotation_y(elapsed * teapot.spin_speed);
    }
}

fn rainbow_max_radius() -> f32 {
    RAINBOW_INNER_RADIUS + RAINBOW_STRIPE_THICKNESS * RAINBOW_NUM_STRIPES as f32
}

fn rainbow_origin_offset() -> f32 {
    rainbow_max_radius() + 1.0
}

/// Paint one wedge of the rainbow (all stripes) into `geometry`/`material` at
/// the given progress index; `palette` is the one the material's values index.
/// The caller is responsible for triggering the BLAS rebuild afterwards.
fn paint_rainbow_wedge(
    geometry: &mut VoxGeometry,
    material: &mut VoxMaterial,
    palette: &VoxPalette,
    progress: u32,
) {
    let theta_lo = (progress as f32) * std::f32::consts::PI / RAINBOW_WEDGES as f32;
    let theta_hi = (progress as f32 + 1.0) * std::f32::consts::PI / RAINBOW_WEDGES as f32;
    let origin_x = rainbow_origin_offset();

    let mut editor = VoxMaterialEditor { material, palette };
    let mut accessor = geometry.tree.accessor_mut(&mut editor);
    for stripe in 0..RAINBOW_NUM_STRIPES {
        let r_inner = RAINBOW_INNER_RADIUS + stripe as f32 * RAINBOW_STRIPE_THICKNESS;
        let r_outer = r_inner + RAINBOW_STRIPE_THICKNESS;
        let value = RAINBOW_STRIPE_VALUES[stripe as usize];

        // Step at <= 0.5 voxel along the outermost arc so the stripe fills solid.
        let arc_len = r_outer * (theta_hi - theta_lo);
        let n_angle = (arc_len * 2.0).ceil().max(1.0) as u32;

        for ai in 0..=n_angle {
            let t = ai as f32 / n_angle as f32;
            let theta = theta_lo + (theta_hi - theta_lo) * t;
            let (sin_t, cos_t) = theta.sin_cos();

            let r_steps = (r_outer - r_inner).ceil() as u32 + 1;
            for ri in 0..r_steps {
                let r = r_inner + ri as f32 * (r_outer - r_inner) / r_steps.max(1) as f32;
                let x = (origin_x + r * cos_t).round() as i32;
                let y = (r * sin_t).round() as i32;
                if x < 0 || y < 0 {
                    continue;
                }
                for z in 0..RAINBOW_DEPTH {
                    accessor.set(UVec3::new(x as u32, y as u32, z), value);
                }
            }
        }
    }
    drop(accessor);
}

fn setup_rainbow_demo(
    mut commands: Commands,
    allocator: Res<Allocator>,
    mut geometries: ResMut<Assets<VoxGeometry>>,
    mut materials: ResMut<Assets<VoxMaterial>>,
    mut palettes: ResMut<Assets<VoxPalette>>,
) {
    // Paint the first wedge before the model is spawned so the BLAS builder
    // never sees empty geometry.
    let palette = VoxPalette::colorful(allocator.clone()).expect("rainbow palette allocation");
    let mut geometry = VoxGeometry::new(allocator.clone(), 1.0);
    let mut material = VoxMaterial::new(allocator.clone());
    paint_rainbow_wedge(&mut geometry, &mut material, &palette, 0);
    let collider = geometry.collider();
    let geometry = geometries.add(geometry);
    let material = materials.add(material);
    let palette = palettes.add(palette);

    let model_entity = commands
        .spawn_scene(bsn! {
            VoxModel {
                geometry: {geometry.clone()},
                material: {material.clone()},
                palette: {palette.clone()},
                prefer_fast_build: true,
                enable_compaction: false,
            }
            ~{ VoxModelCollider(collider) }
        })
        .id();
    // The instance takes its collider from the model. `update_rainbow_demo_system`
    // keeps both current after every edit, like it requests the BLAS rebuild.
    let instance_entity = commands
        .spawn_scene(bsn! {
            Transform::from_translation(RAINBOW_WORLD_TRANSLATION)
            VoxInstance {
                model: model_entity
            }
        })
        .id();

    commands.insert_resource(RainbowDemo {
        model_entity,
        instance_entity,
        geometry,
        material,
        palette,
        // Wedge 0 was painted above before spawning.
        progress: 1,
        hold_remaining: 0,
        timer: Timer::new(
            Duration::from_secs_f32(RAINBOW_TICK_SECONDS),
            TimerMode::Repeating,
        ),
    });
}

fn update_rainbow_demo_system(
    mut commands: Commands,
    time: Res<Time>,
    allocator: Res<Allocator>,
    mut demo: ResMut<RainbowDemo>,
    mut geometries: ResMut<Assets<VoxGeometry>>,
    mut materials: ResMut<Assets<VoxMaterial>>,
    palettes: Res<Assets<VoxPalette>>,
    mut requesting_blas_rebuilds: Query<&mut VoxModelBLASRebuild>,
) {
    if !demo.timer.tick(time.delta()).just_finished() {
        return;
    }
    let Some(palette) = palettes.get(&demo.palette) else {
        return;
    };

    if demo.progress >= RAINBOW_WEDGES {
        if demo.hold_remaining > 0 {
            demo.hold_remaining -= 1;
            return;
        }
        // Start a new pass. Paint the first wedge before swapping the geometry
        // in so the rebuilt BLAS is never empty, then drive the rebuild through
        // `request_rebuild()` (below) like every other wedge does.
        let mut new_geometry = VoxGeometry::new(allocator.clone(), 1.0);
        let mut new_material = VoxMaterial::new(allocator.clone());
        paint_rainbow_wedge(&mut new_geometry, &mut new_material, palette, 0);
        let collider = new_geometry.collider();
        commands
            .entity(demo.model_entity)
            .insert(VoxModelCollider(collider.clone()));
        commands.entity(demo.instance_entity).insert(collider);
        let new_geometry = geometries.add(new_geometry);
        let new_material = materials.add(new_material);
        demo.geometry = new_geometry.clone();
        demo.material = new_material.clone();
        demo.progress = 1;
        commands.entity(demo.model_entity).insert(VoxModel {
            geometry: new_geometry,
            material: new_material,
            palette: demo.palette.clone(),
            sbt_index: u32::MAX,
            prefer_fast_build: true,
            enable_compaction: false,
        });
        requesting_blas_rebuilds
            .get_mut(demo.model_entity)
            .unwrap()
            .request_rebuild();
        return;
    }

    let Some(mut geometry) = geometries.get_mut(&demo.geometry) else {
        return;
    };
    let Some(mut material) = materials.get_mut(&demo.material) else {
        return;
    };

    paint_rainbow_wedge(&mut geometry, &mut material, palette, demo.progress);
    let collider = geometry.collider();
    commands
        .entity(demo.model_entity)
        .insert(VoxModelCollider(collider.clone()));
    commands.entity(demo.instance_entity).insert(collider);

    demo.progress += 1;
    if demo.progress >= RAINBOW_WEDGES {
        demo.hold_remaining = RAINBOW_HOLD_TICKS;
    }

    // Request a BLAS rebuild now that this wedge has been painted into the
    // geometry.
    requesting_blas_rebuilds
        .get_mut(demo.model_entity)
        .unwrap()
        .request_rebuild();
}
