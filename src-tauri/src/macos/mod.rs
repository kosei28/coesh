pub mod autostart;
pub mod hotkey;
pub mod overlay;
pub mod paste;
pub mod permissions;
pub mod selection;

#[cfg(target_os = "macos")]
unsafe extern "C" {
    pub(crate) fn CFRelease(cf: *const std::ffi::c_void);
}
