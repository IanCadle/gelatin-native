//! Direct static bridges to `gelatin_abi`, `gelatin_xform`, and `gelatin_anim`, plus a
//! zero-dependency dynamic loader for Gelatin's native `cdylib` kernels
//! (`gelatin_native_bvh`, `gelatin_native_meshlet`, `gelatin_native_solid`, `gelatin_native_spatial`, `gelatin_native_terrain`).

use std::ffi::CString;
use std::path::{Path, PathBuf};

pub use gelatin_abi::VERSION as GELATIN_ABI_VERSION;
pub use gelatin_anim::{
    blend_morph_targets, compute_skin_matrices, sample_trs_tracks, TrackChannelDesc,
    INTERP_CUBICSPLINE, INTERP_LINEAR, INTERP_STEP, PATH_ROTATION, PATH_SCALE, PATH_TRANSLATION,
    PATH_WEIGHTS,
};
pub use gelatin_xform::{compose_trs_into, mul_mat4_into, update_hierarchy_slice};

#[cfg(windows)]
mod dl {
    use std::ffi::{c_char, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *const c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    }

    pub struct RawLib(*mut c_void);

    impl RawLib {
        pub fn open(path: &Path) -> Result<Self, String> {
            let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
            let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
            if handle.is_null() {
                Err(format!("LoadLibraryW failed for {}", path.display()))
            } else {
                Ok(Self(handle))
            }
        }

        pub unsafe fn symbol(&self, name: &std::ffi::CStr) -> Option<*const c_void> {
            let ptr = GetProcAddress(self.0, name.as_ptr());
            if ptr.is_null() { None } else { Some(ptr) }
        }
    }

    impl Drop for RawLib {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let _ = FreeLibrary(self.0);
                }
            }
        }
    }
}

#[cfg(unix)]
mod dl {
    use std::ffi::{c_char, c_void, CString};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    const RTLD_NOW: i32 = 2;

    extern "C" {
        fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *const c_void;
        fn dlclose(handle: *mut c_void) -> i32;
    }

    pub struct RawLib(*mut c_void);

    impl RawLib {
        pub fn open(path: &Path) -> Result<Self, String> {
            let cpath = CString::new(path.as_os_str().as_bytes())
                .map_err(|_| format!("invalid path: {}", path.display()))?;
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW) };
            if handle.is_null() {
                Err(format!("dlopen failed for {}", path.display()))
            } else {
                Ok(Self(handle))
            }
        }

        pub unsafe fn symbol(&self, name: &std::ffi::CStr) -> Option<*const c_void> {
            let ptr = dlsym(self.0, name.as_ptr());
            if ptr.is_null() { None } else { Some(ptr) }
        }
    }

    impl Drop for RawLib {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let _ = dlclose(self.0);
                }
            }
        }
    }
}

/// Dynamic handle to a compiled native Gelatin kernel DLL (`gelatin_native_meshlet`, `gelatin_native_bvh`, etc.).
pub struct NativeKernelLib {
    raw: dl::RawLib,
    pub path: PathBuf,
}

impl NativeKernelLib {
    pub fn open(path: &Path) -> Result<Self, String> {
        let raw = dl::RawLib::open(path)?;
        Ok(Self {
            raw,
            path: path.to_path_buf(),
        })
    }

    /// Locate a compiled `gelatin_native_<kind>` dynamic library next to the current executable or target dir.
    pub fn find_kernel(kind: &str) -> Option<PathBuf> {
        #[cfg(windows)]
        let file_name = format!("gelatin_native_{kind}.dll");
        #[cfg(target_os = "macos")]
        let file_name = format!("libgelatin_native_{kind}.dylib");
        #[cfg(all(unix, not(target_os = "macos")))]
        let file_name = format!("libgelatin_native_{kind}.so");

        if let Ok(exe) = std::env::current_exe() {
            for ancestor in exe.ancestors().take(4) {
                let direct = ancestor.join(&file_name);
                if direct.exists() {
                    return Some(direct);
                }
                let deps = ancestor.join("deps").join(&file_name);
                if deps.exists() {
                    return Some(deps);
                }
            }
        }
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        for profile in ["release", "debug"] {
            let candidate = manifest_dir.join("../../target").join(profile).join(&file_name);
            if candidate.exists() {
                return Some(candidate);
            }
        }
        None
    }

    /// Query `abi_version()` exported by every Gelatin kernel via `gelatin_abi::wasm_no_std_runtime!()`.
    pub fn abi_version(&self) -> Result<u32, String> {
        let cname = CString::new("abi_version").unwrap();
        let ptr = unsafe { self.raw.symbol(&cname) }
            .ok_or_else(|| format!("symbol abi_version missing in {}", self.path.display()))?;
        let f: extern "C" fn() -> u32 = unsafe { std::mem::transmute(ptr) };
        Ok(f())
    }

    /// Look up an arbitrary C-ABI symbol pointer from the loaded kernel library.
    ///
    /// # Safety
    /// Caller must cast the returned symbol pointer to its exact matching C-ABI function signature.
    pub unsafe fn raw_symbol(&self, name: &str) -> Result<*const std::ffi::c_void, String> {
        let cname = CString::new(name).map_err(|_| format!("invalid symbol name {name}"))?;
        self.raw
            .symbol(&cname)
            .ok_or_else(|| format!("symbol {name} missing in {}", self.path.display()))
    }
}

/// Output summary of running Gelatin's native `gelatin_native_meshlet` DAG builder on a mesh.
#[derive(Clone, Copy, Debug, Default)]
pub struct NativeMeshletDagSummary {
    pub abi_version: u32,
    pub meshlet_count: u32,
    pub group_count: u32,
    pub max_lod: u32,
    pub bvh_node_count: u32,
    pub leaf_count: u32,
    pub coarse_start: u32,
    pub coarse_count: u32,
    pub bounds_min: [f32; 3],
    pub bounds_ext: f32,
}

/// Complete packed GPU VisBuffer meshlet DAG arrays extracted directly from `gelatin_native_meshlet.dll`.
#[derive(Clone, Debug, Default)]
pub struct NativeMeshletDagData {
    pub summary: NativeMeshletDagSummary,
    pub quant_verts: Vec<u32>,
    pub meshlet_verts: Vec<u32>,
    pub meshlet_tris: Vec<u32>,
    pub descriptors: Vec<u32>,
}

static MESHLET_STATE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Invoke `gelatin_native_meshlet` directly via its C-ABI and extract complete GPU-ready slab buffers.
pub fn build_native_meshlet_dag_full(
    lib: &NativeKernelLib,
    positions: &[f32],
    normals: &[f32],
    uvs: &[f32],
    indices: &[u32],
) -> Result<NativeMeshletDagData, String> {
    let _guard = MESHLET_STATE_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let abi = lib.abi_version()?;
    let v_count = positions.len() / 3;
    let i_count = indices.len();
    unsafe {
        let reserve_pos: extern "C" fn(usize) -> *mut f32 = std::mem::transmute(lib.raw_symbol("reserve_positions")?);
        let reserve_nrm: extern "C" fn(usize) -> *mut f32 = std::mem::transmute(lib.raw_symbol("reserve_normals")?);
        let reserve_uv: extern "C" fn(usize) -> *mut f32 = std::mem::transmute(lib.raw_symbol("reserve_uvs")?);
        let reserve_idx: extern "C" fn(usize) -> *mut u32 = std::mem::transmute(lib.raw_symbol("reserve_indices")?);
        let build_dag: extern "C" fn(usize, usize, usize, usize, f32, f32) -> u32 =
            std::mem::transmute(lib.raw_symbol("build_meshlet_dag")?);
        let get_hdr: extern "C" fn() -> *const f32 = std::mem::transmute(lib.raw_symbol("get_header_ptr")?);
        let get_qv: extern "C" fn() -> *const u32 = std::mem::transmute(lib.raw_symbol("get_quant_verts_ptr")?);
        let get_mv: extern "C" fn() -> *const u32 = std::mem::transmute(lib.raw_symbol("get_meshlet_verts_ptr")?);
        let get_mt: extern "C" fn() -> *const u32 = std::mem::transmute(lib.raw_symbol("get_meshlet_tris_ptr")?);
        let get_desc: extern "C" fn() -> *const u32 = std::mem::transmute(lib.raw_symbol("get_descriptors_ptr")?);

        let p_dst = reserve_pos(positions.len());
        let n_dst = reserve_nrm(normals.len());
        let u_dst = reserve_uv(uvs.len());
        let i_dst = reserve_idx(indices.len());
        if p_dst.is_null() || n_dst.is_null() || u_dst.is_null() || i_dst.is_null() {
            return Err("gelatin_native_meshlet staging allocation returned null".into());
        }
        std::ptr::copy_nonoverlapping(positions.as_ptr(), p_dst, positions.len());
        std::ptr::copy_nonoverlapping(normals.as_ptr(), n_dst, normals.len());
        std::ptr::copy_nonoverlapping(uvs.as_ptr(), u_dst, uvs.len());
        std::ptr::copy_nonoverlapping(indices.as_ptr(), i_dst, indices.len());

        let meshlet_count = build_dag(v_count, i_count, 64, 64, 0.5, 0.5);
        let hdr = std::slice::from_raw_parts(get_hdr(), 16);
        let qv_words = (hdr[7] as usize) * 4;
        let mv_words = hdr[8] as usize;
        let mt_words = hdr[9] as usize;
        let desc_words = (meshlet_count as usize) * 20;

        let quant_verts = if qv_words > 0 { std::slice::from_raw_parts(get_qv(), qv_words).to_vec() } else { Vec::new() };
        let meshlet_verts = if mv_words > 0 { std::slice::from_raw_parts(get_mv(), mv_words).to_vec() } else { Vec::new() };
        let meshlet_tris = if mt_words > 0 { std::slice::from_raw_parts(get_mt(), mt_words).to_vec() } else { Vec::new() };
        let descriptors = if desc_words > 0 { std::slice::from_raw_parts(get_desc(), desc_words).to_vec() } else { Vec::new() };

        Ok(NativeMeshletDagData {
            summary: NativeMeshletDagSummary {
                abi_version: abi,
                meshlet_count,
                group_count: hdr[5] as u32,
                max_lod: (hdr[10] as u32).saturating_sub(1),
                bvh_node_count: hdr[6] as u32,
                leaf_count: hdr[13] as u32,
                coarse_start: hdr[11] as u32,
                coarse_count: (hdr[12] as u32).max(1),
                bounds_min: [hdr[0], hdr[1], hdr[2]],
                bounds_ext: hdr[3],
            },
            quant_verts,
            meshlet_verts,
            meshlet_tris,
            descriptors,
        })
    }
}

/// Summary-only convenience wrapper around `build_native_meshlet_dag_full`.
pub fn build_native_meshlet_dag(
    lib: &NativeKernelLib,
    positions: &[f32],
    normals: &[f32],
    uvs: &[f32],
    indices: &[u32],
) -> Result<NativeMeshletDagSummary, String> {
    Ok(build_native_meshlet_dag_full(lib, positions, normals, uvs, indices)?.summary)
}
