//! Opt-in Tier 2 NVIDIA DLSS Super Resolution runtime bridge (`--features dlss-ngx`).
//!
//! **Strict MIT License Hygiene:**
//! - NEVER vendors `nvngx_dlss.dll`, `libnvidia-ngx-dlss.so`, or NVIDIA Streamline/NGX SDK headers.
//! - Dynamically loads a user- or system-supplied `nvngx_dlss` shared library at runtime via
//!   `libloading`, falling back cleanly to pure-WGSL `taau.mjs` whenever the library is absent.
//! - Respects verified `wgpu-hal 31.0.1` synchronization contracts:
//!   - **Vulkan:** `UpscalerSyncMode::Inline` (encodes into active `vk::CommandBuffer`).
//!   - **DX12:** `UpscalerSyncMode::SplitSubmit` (flushes `wgpu` queue and dispatches on
//!     `dx12::Queue::as_raw()` because `wgpu-hal 31.0.1` `dx12::CommandEncoder` lacks
//!     `raw_command_list()`).

use std::path::{Path, PathBuf};

use crate::upscaler::{NativeUpscalerKind, UpscaleFrameParams, UpscalerConfig, UpscalerSyncMode};

#[cfg(target_os = "windows")]
const DLSS_LIB_NAME: &str = "nvngx_dlss.dll";
#[cfg(target_os = "linux")]
const DLSS_LIB_NAME: &str = "libnvidia-ngx-dlss.so";
#[cfg(not(any(target_os = "windows", target_os = "linux")))]
const DLSS_LIB_NAME: &str = "";

/// Search standard user-configured paths for a user-supplied NVIDIA DLSS runtime library.
pub fn locate_dlss_library() -> Option<PathBuf> {
    if DLSS_LIB_NAME.is_empty() {
        return None;
    }
    if let Ok(dir) = std::env::var("GELATIN_DLSS_DIR") {
        let p = Path::new(&dir).join(DLSS_LIB_NAME);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let p = dir.join(DLSS_LIB_NAME);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// Runtime-loaded NVIDIA DLSS SR host wrapper (gracefully unavailable when DLL/SO is absent).
pub struct DlssNgxRuntime {
    pub backend: wgpu::Backend,
    pub sync_mode: UpscalerSyncMode,
    pub library_path: PathBuf,
    pub config: UpscalerConfig,
    #[cfg(feature = "dlss-ngx")]
    _library: Option<libloading::Library>,
}

impl DlssNgxRuntime {
    /// Returns `true` only when a user-supplied `nvngx_dlss` library is present at runtime.
    pub fn is_dll_present() -> bool {
        locate_dlss_library().is_some()
    }

    pub fn sync_mode_for_backend(backend: wgpu::Backend) -> UpscalerSyncMode {
        match backend {
            wgpu::Backend::Vulkan => UpscalerSyncMode::Inline,
            wgpu::Backend::Dx12 => UpscalerSyncMode::SplitSubmit,
            _ => UpscalerSyncMode::Inline,
        }
    }

    /// Attempt to open a user-supplied `nvngx_dlss` shared library via `libloading`.
    /// Returns `Err(...)` cleanly when absent so the caller falls back to pure-WGSL `taau.mjs`.
    pub fn try_load(backend: wgpu::Backend, config: UpscalerConfig) -> Result<Self, String> {
        if !matches!(backend, wgpu::Backend::Vulkan | wgpu::Backend::Dx12) {
            return Err(format!("DLSS-NGX requires Vulkan or DX12 backend, got {backend:?}"));
        }
        let path = locate_dlss_library().ok_or_else(|| {
            format!(
                "user-supplied '{DLSS_LIB_NAME}' not found (set GELATIN_DLSS_DIR); falling back to pure-WGSL TAAU"
            )
        })?;
        #[cfg(feature = "dlss-ngx")]
        let lib = unsafe {
            libloading::Library::new(&path)
                .map_err(|e| format!("failed to load '{}': {e}; falling back to TAAU", path.display()))?
        };
        Ok(Self {
            backend,
            sync_mode: Self::sync_mode_for_backend(backend),
            library_path: path,
            config,
            #[cfg(feature = "dlss-ngx")]
            _library: Some(lib),
        })
    }

    pub const fn kind(&self) -> NativeUpscalerKind {
        NativeUpscalerKind::DlssNgx
    }

    pub fn describe_dispatch(&self, params: UpscaleFrameParams) -> String {
        let mv_scale = self.config.motion_vector_scale();
        format!(
            "dlss-ngx backend={:?} syncMode={} in={}x{} out={}x{} mvScale=({:.1},{:.1}) jitter=({:.3},{:.3}) reset={}",
            self.backend,
            self.sync_mode.as_str(),
            self.config.render_width,
            self.config.render_height,
            self.config.display_width,
            self.config.display_height,
            mv_scale[0],
            mv_scale[1],
            params.jitter_x,
            params.jitter_y,
            params.reset
        )
    }
}
