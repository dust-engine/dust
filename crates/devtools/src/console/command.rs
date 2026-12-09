//! Running a console line, the same for the prompt and the socket. A line is
//! JavaScript, which dust_js runs in its console context on the Bevy thread,
//! with the world as `globalThis.world`, as a browser's console runs a line
//! (`dust_v8::Inspector::evaluate`), while the UI thread awaits the result.

use dust_js::Evaluation;
use dust_ui::BevyChannel;
use gpui::AsyncApp;

/// Runs `line`, and finishes with its value, or what it threw; or with why it
/// couldn't finish. It waits for as long as the game runs no frame; a client
/// that can't wait gives up on its own, as `dustctl` does after `--timeout`.
pub(super) async fn run(line: &str, cx: &AsyncApp) -> Result<Evaluation, String> {
    let bevy = cx.update(|cx| cx.global::<BevyChannel>().clone());
    let line = line.to_owned();
    bevy.run(move |world| {
        dust_js::with_console(world, |runtime, console| {
            runtime.inspector().evaluate(console.inspected(), &line)
        })
    })
    .await
    .unwrap_or_else(|| Err("error: the game has exited".to_owned()))
}
