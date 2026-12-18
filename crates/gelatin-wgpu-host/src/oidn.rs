//! Opt-in Tier 2 Intel Open Image Denoise (OIDN, Apache-2.0) runtime bridge (`--features oidn`).
//!
//! Strictly for **offline / interactive `pathtrace.mjs` still denoising** (15–50 ms/frame) —
//! NEVER placed inside the real-time 60 FPS TAAU slot.
//!
//! Dynamically locates a user- or system-installed `OpenImageDenoise` shared library at runtime
//! via `libloading` (zero vendored binaries in the repository). Falls back gracefully to returning
//! `Err(...)` (leaving raw accumulated HDR untouched) when the shared library is not installed.

#[cfg(feature = "oidn")]
use std::ffi::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};

#[cfg(target_os = "windows")]
const OIDN_LIB_NAMES: &[&str] = &["OpenImageDenoise.dll"];
#[cfg(target_os = "macos")]
const OIDN_LIB_NAMES: &[&str] = &["libOpenImageDenoise.dylib", "libOpenImageDenoise.2.dylib"];
#[cfg(target_os = "linux")]
const OIDN_LIB_NAMES: &[&str] = &["libOpenImageDenoise.so.2", "libOpenImageDenoise.so"];
#[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
const OIDN_LIB_NAMES: &[&str] = &[];

pub fn locate_oidn_library() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("GELATIN_OIDN_DIR") {
        for name in OIDN_LIB_NAMES {
            let p = Path::new(&dir).join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for name in OIDN_LIB_NAMES {
                let p = dir.join(name);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }
    None
}

/// Optional offline linear-HDR path-trace still denoiser using Open Image Denoise C ABI (`oidn 2.x`).
pub struct OidnStillDenoiser {
    pub library_path: PathBuf,
    #[cfg(feature = "oidn")]
    lib: libloading::Library,
}

impl OidnStillDenoiser {
    pub fn is_available() -> bool {
        locate_oidn_library().is_some()
    }

    pub fn try_load() -> Result<Self, String> {
        let path = locate_oidn_library().ok_or_else(|| {
            String::from("OpenImageDenoise library not found (set GELATIN_OIDN_DIR); skipping offline OIDN denoise")
        })?;
        #[cfg(feature = "oidn")]
        let lib = unsafe {
            libloading::Library::new(&path)
                .map_err(|e| format!("failed to load OIDN '{}': {e}", path.display()))?
        };
        Ok(Self {
            library_path: path,
            #[cfg(feature = "oidn")]
            lib,
        })
    }

    /// Denoise a linear HDR RGBA32F still image (`width * height * 4` floats) in-place via OIDN 2.x C ABI.
    /// Converts RGBA32F -> packed RGB32F -> `oidnExecuteFilter` ("RT", `hdr=true`) -> RGBA32F.
    #[cfg(feature = "oidn")]
    pub fn denoise_rgba32f_hdr(
        &self,
        rgba: &mut [f32],
        width: usize,
        height: usize,
    ) -> Result<(), String> {
        let px_count = width.checked_mul(height).ok_or("dimension overflow")?;
        if rgba.len() < px_count * 4 {
            return Err(format!("RGBA32F buffer too small: {} < {}", rgba.len(), px_count * 4));
        }

        // OIDN 2.x C-ABI constants
        const OIDN_DEVICE_TYPE_DEFAULT: c_int = 0;
        const OIDN_FORMAT_FLOAT3: c_int = 3;

        type FnNewDevice = unsafe extern "C" fn(c_int) -> *mut c_void;
        type FnCommitDevice = unsafe extern "C" fn(*mut c_void);
        type FnReleaseDevice = unsafe extern "C" fn(*mut c_void);
        type FnNewFilter = unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void;
        type FnSetSharedFilterImage = unsafe extern "C" fn(
            *mut c_void, *const c_char, *mut c_void, c_int, usize, usize, usize, usize, usize,
        );
        type FnSetFilterBool = unsafe extern "C" fn(*mut c_void, *const c_char, bool);
        type FnCommitFilter = unsafe extern "C" fn(*mut c_void);
        type FnExecuteFilter = unsafe extern "C" fn(*mut c_void);
        type FnReleaseFilter = unsafe extern "C" fn(*mut c_void);

        unsafe {
            let new_dev: libloading::Symbol<FnNewDevice> = self.lib.get(b"oidnNewDevice\0").map_err(|e| e.to_string())?;
            let commit_dev: libloading::Symbol<FnCommitDevice> = self.lib.get(b"oidnCommitDevice\0").map_err(|e| e.to_string())?;
            let release_dev: libloading::Symbol<FnReleaseDevice> = self.lib.get(b"oidnReleaseDevice\0").map_err(|e| e.to_string())?;
            let new_flt: libloading::Symbol<FnNewFilter> = self.lib.get(b"oidnNewFilter\0").map_err(|e| e.to_string())?;
            let set_img: libloading::Symbol<FnSetSharedFilterImage> = self.lib.get(b"oidnSetSharedFilterImage\0").map_err(|e| e.to_string())?;
            let set_bool: libloading::Symbol<FnSetFilterBool> = self.lib.get(b"oidnSetFilterBool\0").map_err(|e| e.to_string())?;
            let commit_flt: libloading::Symbol<FnCommitFilter> = self.lib.get(b"oidnCommitFilter\0").map_err(|e| e.to_string())?;
            let exec_flt: libloading::Symbol<FnExecuteFilter> = self.lib.get(b"oidnExecuteFilter\0").map_err(|e| e.to_string())?;
            let release_flt: libloading::Symbol<FnReleaseFilter> = self.lib.get(b"oidnReleaseFilter\0").map_err(|e| e.to_string())?;

            let mut rgb_in = vec![0.0f32; px_count * 3];
            let mut rgb_out = vec![0.0f32; px_count * 3];
            for i in 0..px_count {
                rgb_in[i * 3] = rgba[i * 4];
                rgb_in[i * 3 + 1] = rgba[i * 4 + 1];
                rgb_in[i * 3 + 2] = rgba[i * 4 + 2];
            }

            let dev = new_dev(OIDN_DEVICE_TYPE_DEFAULT);
            if dev.is_null() {
                return Err(String::from("oidnNewDevice returned null"));
            }
            commit_dev(dev);
            let flt = new_flt(dev, b"RT\0".as_ptr() as *const c_char);
            if flt.is_null() {
                release_dev(dev);
                return Err(String::from("oidnNewFilter('RT') returned null"));
            }
            set_img(flt, b"color\0".as_ptr() as *const c_char, rgb_in.as_mut_ptr() as *mut c_void, OIDN_FORMAT_FLOAT3, width, height, 0, 12, width * 12);
            set_img(flt, b"output\0".as_ptr() as *const c_char, rgb_out.as_mut_ptr() as *mut c_void, OIDN_FORMAT_FLOAT3, width, height, 0, 12, width * 12);
            set_bool(flt, b"hdr\0".as_ptr() as *const c_char, true);
            commit_flt(flt);
            exec_flt(flt);
            release_flt(flt);
            release_dev(dev);

            for i in 0..px_count {
                rgba[i * 4] = rgb_out[i * 3];
                rgba[i * 4 + 1] = rgb_out[i * 3 + 1];
                rgba[i * 4 + 2] = rgb_out[i * 3 + 2];
            }
        }
        Ok(())
    }

    #[cfg(not(feature = "oidn"))]
    pub fn denoise_rgba32f_hdr(
        &self,
        _rgba: &mut [f32],
        _width: usize,
        _height: usize,
    ) -> Result<(), String> {
        Err(String::from("compile gelatin-wgpu-host with --features oidn to enable OIDN still denoising"))
    }
}
