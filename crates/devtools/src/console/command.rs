//! Running a console line, the same for the prompt and the socket. A line is
//! JavaScript, which dust_js runs in its console context on the Bevy thread,
//! with the world as `globalThis.world` (`dust_js::eval_console_command`),
//! while the UI thread awaits the answer.

use dust_ui::BevyChannel;
use gpui::AsyncApp;

/// Runs `line`, and finishes with its value, as V8 describes it, or with what
/// it threw. It waits for as long as the game runs no frame; a client that
/// can't wait gives up on its own, as `dustctl` does after `--timeout`.
pub(super) async fn run(line: &str, cx: &AsyncApp) -> Result<String, String> {
    let bevy = cx.update(|cx| cx.global::<BevyChannel>().clone());
    let line = line.to_owned();
    bevy.run(move |world| dust_js::eval_console_command(world, &line))
        .await
        .unwrap_or_else(|| Err("error: the game has exited".to_owned()))
}
