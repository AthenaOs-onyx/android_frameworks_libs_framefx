//! A game's own sound calls, recorded as it makes them: what played, on which object, when.

pub mod modules;
pub mod ring;

#[cfg(all(target_os = "android", target_arch = "aarch64"))]
mod hook;

/// Starts tapping the game's sound engine, once per process; later calls return at once. Code is
/// patched only with `allow_patch`, for an engine with no slot to swap.
#[unsafe(no_mangle)]
pub extern "C" fn framefx_sounds_start(allow_patch: bool) {
    #[cfg(all(target_os = "android", target_arch = "aarch64"))]
    hook::start(allow_patch);
    #[cfg(not(all(target_os = "android", target_arch = "aarch64")))]
    let _ = allow_patch;
}
