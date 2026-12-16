//! Canonical benchmark scene builders (`furnace`, `lights256`, `clod`, `anim36`) matching
//! Gelatin's exact WGSL struct byte layouts (`FrameUniforms = 1408 B`, `MaterialGpu = 160 B`,
//! `RenderInstanceGpu = 64 B`, `PointLightGpu = 64 B`, `VertexInCol = 72 B`, `VertexInSkinned = 104 B`,
//! `SkinMetaGpu = 80 B`, `VisUniforms = 80 B`).

use bytemuck::{Pod, Zeroable};

use crate::kernels::{
    build_native_meshlet_dag_full, compute_skin_matrices, sample_trs_tracks, update_hierarchy_slice,
    NativeKernelLib, NativeMeshletDagData, TrackChannelDesc, INTERP_LINEAR, PATH_ROTATION,
};
use crate::physics::{BodyKind, ColliderDesc, ColliderShape, PhysicsWorldBridge, RigidBodyDesc};
use crate::shaders::{FRAME_UNIFORM_BYTES, MATERIAL_GPU_BYTES, SKIN_META_BYTES};

/// Benchmark scene selector for `gelatin-native-bench`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BenchScene {
    Furnace,
    Lights256,
    Clod,
    Anim36,
}

impl BenchScene {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "furnace" => Ok(Self::Furnace),
            "lights256" => Ok(Self::Lights256),
            "clod" => Ok(Self::Clod),
            "anim36" => Ok(Self::Anim36),
            other => Err(format!(
                "unknown --scene '{other}' (expected: furnace | lights256 | clod | anim36)"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Furnace => "furnace",
            Self::Lights256 => "lights256",
            Self::Clod => "clod",
            Self::Anim36 => "anim36",
        }
    }
}

/// Exact WGSL `VertexInCol` vertex layout (72 bytes = 18 f32s) matching `Gelatin/src/gpu/shaders-core.mjs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct VertexInCol {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub attr: [f32; 4],
    pub v_col: [f32; 4],
    pub uv1: [f32; 2],
    pub tangent: [f32; 4],
}

/// Exact WGSL `VertexInSkinned` layout (104 bytes) matching `PBR_MESH_SKINNED_WGSL`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct VertexInSkinned {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub attr: [f32; 4],
    pub joints: [u32; 4],
    pub weights: [f32; 4],
    pub v_col: [f32; 4],
    pub uv1: [f32; 2],
    pub tangent: [f32; 4],
}

/// Exact WGSL `RenderInstanceGpu` storage struct (`64` bytes = row-major 3x4 affine + `ids: vec4u`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct RenderInstanceGpu {
    pub m0: [f32; 4],
    pub m1: [f32; 4],
    pub m2: [f32; 4],
    pub ids: [u32; 4], // [objectId, materialId, flags (bit 0 = visible), seed]
}

/// Exact WGSL `MaterialGpu` storage struct (`MATERIAL_GPU_BYTES = 160` bytes = 10x `vec4<f32>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MaterialGpu {
    pub base_color_rough: [f32; 4],
    pub metal_clearcoat: [f32; 4],
    pub emissive_strength: [f32; 4],
    pub tex_mapping: [f32; 4],
    pub wear_cavity: [f32; 4],
    pub wear_color_aniso: [f32; 4],
    pub aniso_params: [f32; 4],
    pub optics: [f32; 4],
    pub absorption_sss: [f32; 4],
    pub wind_flags: [f32; 4],
}

/// Exact WGSL `PointLightGpu` storage struct (`64` bytes = 4x `vec4<f32>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LightGpu {
    pub pos_range: [f32; 4],
    pub color_power: [f32; 4],
    pub dir_cos: [f32; 4],
    pub spot_extra: [f32; 4], // .w >= 0.5 active point/spot, > 1.5 directional
}

/// Exact WGSL `SkinMetaGpu` uniform struct (`SKIN_META_BYTES = 80` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SkinMetaGpu {
    pub morph_weights0: [f32; 4],
    pub morph_weights1: [f32; 4],
    pub morph_indices0: [u32; 4],
    pub morph_indices1: [u32; 4],
    pub params: [u32; 4], // x=jointStride, y=morphCount, z=vertexCount, w=0
}

/// Exact WGSL `VisUniforms` uniform struct (`80` bytes) matching `VISBUF_RASTER_WGSL` & `VISBUF_RESOLVE_DIRECT_SKY_WGSL`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct VisUniformsGpu {
    pub geom_off: [u32; 4],   // x=qVertWordOff, y=mVertWordOff, z=mTriWordOff, w=descWordOff
    pub dyn_off: [u32; 4],    // x=instWordOff, y=prevInstWordOff, z=infoWordOff, w=matWordOff
    pub screen: [f32; 4],     // x=width, y=height, z=1/width, w=1/height
    pub cfg: [u32; 4],        // x=vizMode, y=useOwnMat, z=hasOwnTex, w=targetMatId
    pub pass2_base: [u32; 4], // x=clusterBaseOffset (0 for Pass 1, pass1Count for Pass 2)
}

/// Exact WGSL `FrameUniforms` buffer size (`FRAME_UNIFORM_BYTES + 128 = 1408` bytes including `timeInfo`, `clipMeta`, `clipPlanes[6]`).
pub const FRAME_UNIFORM_GPU_BYTES: usize = FRAME_UNIFORM_BYTES + 128;

/// Exact WGSL `FrameUniforms` uniform struct (`FRAME_UNIFORM_GPU_BYTES = 1408` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct FrameUniformsGpu {
    pub view_proj: [f32; 16],
    pub inv_view_proj: [f32; 16],
    pub shadow_view_proj: [f32; 16],
    pub cam_pos_time: [f32; 4],
    pub cam_right_near: [f32; 4],
    pub cam_up_far: [f32; 4],
    pub cam_fwd_fov: [f32; 4],
    pub viewport: [f32; 4],
    pub sun_dir_power: [f32; 4],
    pub sun_color_amb: [f32; 4],
    pub sky_zenith: [f32; 4],
    pub sky_horizon: [f32; 4],
    pub ground_fog: [f32; 4],
    pub water_wind: [f32; 4],
    pub render_params: [f32; 4],
    pub mode_params: [u32; 4],
    pub studio_box0_pos: [f32; 4],
    pub studio_box0_col: [f32; 4],
    pub studio_box1_pos: [f32; 4],
    pub studio_box1_col: [f32; 4],
    pub studio_box2_pos: [f32; 4],
    pub studio_box2_col: [f32; 4],
    pub shadow_params: [f32; 4],
    pub lights: [LightGpu; 8],
    pub shadow_view_proj0: [f32; 16],
    pub shadow_view_proj1: [f32; 16],
    pub shadow_cascade: [f32; 4],
    pub ssao_params: [f32; 4],
    pub prev_view_proj: [f32; 16],
    pub hdri_params: [f32; 4],
    pub post_params: [f32; 4],
    pub time_info: [f32; 4], // [prevTime, dt, drsUvScaleX, drsUvScaleY]
    pub clip_meta: [u32; 4],
    pub clip_planes: [[f32; 4]; 6],
}

/// Packed GPU VisBuffer slab payload for `--scene clod` (100M+ virtual triangles!).
#[derive(Clone, Debug, Default)]
pub struct ClodVisSlabPayload {
    pub vis_uniforms: VisUniformsGpu,
    pub geom_slab: Vec<u32>,
    pub dyn_slab: Vec<u32>,
    pub vis_list: Vec<[u32; 2]>,
    pub virtual_triangle_count: u64,
    pub meshlet_count: u32,
    pub instance_count: u32,
}

/// Persistent animated crowd + `rapier3d` simulation state for `--scene anim36`.
pub struct Anim36Simulation {
    pub char_count: usize,
    pub bones_per_char: usize,
    pub parents: Vec<i32>,
    pub pos: Vec<f32>,
    pub rot: Vec<f32>,
    pub scl: Vec<f32>,
    pub joint_nodes: Vec<u32>,
    pub inv_bind: Vec<f32>,
    pub channels: Vec<TrackChannelDesc>,
    pub times: [f32; 2],
    pub values: Vec<f32>,
    pub anim_world: Vec<f32>,
    pub joint_matrices: Vec<f32>,
    pub xform_world_mats: Vec<f32>,
    pub physics: PhysicsWorldBridge,
    pub crate_body_ids: Vec<usize>,
}

impl Anim36Simulation {
    /// Advance 36×65-bone (`2,340` joints) via `gelatin-anim` SIMD AND step `rapier3d` crates at locked 60 Hz.
    pub fn step_frame(&mut self, time_sec: f32, dt: f32) -> (usize, usize) {
        let mut dummy_w = [];
        let t_loop = time_sec.rem_euclid(1.0);
        let sampled = sample_trs_tracks(
            &self.channels,
            &self.times,
            &self.values,
            t_loop,
            &mut self.pos,
            &mut self.rot,
            &mut self.scl,
            &mut dummy_w,
        );
        compute_skin_matrices(
            &self.parents,
            None,
            &self.pos,
            &self.rot,
            &self.scl,
            &mut self.anim_world,
            &self.joint_nodes,
            &self.inv_bind,
            None,
            &mut self.joint_matrices,
        );
        let st = self.physics.step_fixed(dt);
        (sampled, st.contact_pairs)
    }

    /// Build fresh `RenderInstanceGpu` transforms for the 16 dynamic `rapier3d` rigid-body crates.
    pub fn crate_instances(&self, base_obj_id: u32, mat_id: u32) -> Vec<RenderInstanceGpu> {
        self.crate_body_ids
            .iter()
            .enumerate()
            .filter_map(|(k, &bid)| {
                let (m0, m1, m2) = self.physics.body_affine_rows(bid, [0.45, 0.45, 0.45])?;
                Some(RenderInstanceGpu {
                    m0,
                    m1,
                    m2,
                    ids: [base_obj_id + k as u32, mat_id, 1, base_obj_id + k as u32],
                })
            })
            .collect()
    }
}

/// CPU-prepared GPU scene payload ready to upload into `NativeHost`.
pub struct BuiltSceneData {
    pub scene: BenchScene,
    pub frame: FrameUniformsGpu,
    pub frame_uniforms: Vec<u8>,
    pub vertices: Vec<VertexInCol>,
    pub skinned_vertices: Vec<VertexInSkinned>,
    pub indices: Vec<u32>,
    pub crate_vertices: Vec<VertexInCol>,
    pub crate_indices: Vec<u32>,
    pub materials: Vec<MaterialGpu>,
    pub instances: Vec<RenderInstanceGpu>,
    pub crate_instances: Vec<RenderInstanceGpu>,
    pub lights: Vec<LightGpu>,
    pub joint_matrices: Vec<f32>,
    pub xform_world_mats: Vec<f32>,
    pub clod_slab: Option<ClodVisSlabPayload>,
    pub anim_sim: Option<Anim36Simulation>,
    pub notes: String,
}

// ============================================================================
// Camera & Reversed-Z Perspective Math (Matches Gelatin `mat4.perspectiveReversedZ`)
// ============================================================================

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-12 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0, 0.0, -1.0] }
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn invert_mat4(m: &[f32; 16]) -> [f32; 16] {
    let (a00, a01, a02, a03) = (m[0], m[1], m[2], m[3]);
    let (a10, a11, a12, a13) = (m[4], m[5], m[6], m[7]);
    let (a20, a21, a22, a23) = (m[8], m[9], m[10], m[11]);
    let (a30, a31, a32, a33) = (m[12], m[13], m[14], m[15]);
    let b00 = a00 * a11 - a01 * a10;
    let b01 = a00 * a12 - a02 * a10;
    let b02 = a00 * a13 - a03 * a10;
    let b03 = a01 * a12 - a02 * a11;
    let b04 = a01 * a13 - a03 * a11;
    let b05 = a02 * a13 - a03 * a12;
    let b06 = a20 * a31 - a21 * a30;
    let b07 = a20 * a32 - a22 * a30;
    let b08 = a20 * a33 - a23 * a30;
    let b09 = a21 * a32 - a22 * a31;
    let b10 = a21 * a33 - a23 * a31;
    let b11 = a22 * a33 - a23 * a32;
    let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if det.abs() < 1e-18 {
        return [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
    }
    let inv = 1.0 / det;
    [
        (a11 * b11 - a12 * b10 + a13 * b09) * inv,
        (a02 * b10 - a01 * b11 - a03 * b09) * inv,
        (a31 * b05 - a32 * b04 + a33 * b03) * inv,
        (a22 * b04 - a21 * b05 - a23 * b03) * inv,
        (a12 * b08 - a10 * b11 - a13 * b07) * inv,
        (a00 * b11 - a02 * b08 + a03 * b07) * inv,
        (a32 * b02 - a30 * b05 - a33 * b01) * inv,
        (a20 * b05 - a22 * b02 + a23 * b01) * inv,
        (a10 * b10 - a11 * b08 + a13 * b06) * inv,
        (a01 * b08 - a00 * b10 - a03 * b06) * inv,
        (a30 * b04 - a31 * b02 + a33 * b00) * inv,
        (a21 * b02 - a20 * b04 - a23 * b00) * inv,
        (a11 * b07 - a10 * b09 - a12 * b06) * inv,
        (a00 * b09 - a01 * b07 + a02 * b06) * inv,
        (a31 * b01 - a30 * b03 - a32 * b00) * inv,
        (a20 * b03 - a21 * b01 + a22 * b00) * inv,
    ]
}

/// Build an exact Gelatin `FrameUniformsGpu` (`1408` bytes) with Reversed-Z perspective projection.
#[allow(clippy::too_many_arguments)]
pub fn build_frame_uniforms(
    eye: [f32; 3],
    target: [f32; 3],
    width: u32,
    height: u32,
    fov_y_rad: f32,
    near: f32,
    far: f32,
    time_sec: f32,
    env_mode: u32,
    cluster_lights: u32,
    flags: u32,
) -> FrameUniformsGpu {
    let aspect = (width.max(1) as f32) / (height.max(1) as f32);
    let fwd = normalize3([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
    let right = normalize3(cross3(fwd, [0.0, 1.0, 0.0]));
    let up = cross3(right, fwd);

    let tan_half = (fov_y_rad * 0.5).tan();
    let f = 1.0 / tan_half;
    // Right-handed lookAt view matrix (column-major)
    let view = [
        right[0], up[0], -fwd[0], 0.0,
        right[1], up[1], -fwd[1], 0.0,
        right[2], up[2], -fwd[2], 0.0,
        -dot3(right, eye), -dot3(up, eye), dot3(fwd, eye), 1.0,
    ];
    // Reversed-Z perspective (near -> z=1.0, far -> z=0.0, WebGPU [0, 1] clip Z)
    let nf = near / (far - near);
    let proj = [
        f / aspect, 0.0, 0.0, 0.0,
        0.0, f, 0.0, 0.0,
        0.0, 0.0, nf, -1.0,
        0.0, 0.0, far * nf, 0.0,
    ];
    let mut vp = [0.0f32; 16];
    gelatin_anim::mul_mat4(&proj, &view, &mut vp);
    let inv_vp = invert_mat4(&vp);

    let ident = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];

    let w_f = width.max(1) as f32;
    let h_f = height.max(1) as f32;
    let r_scaled = [
        right[0] * tan_half * aspect,
        right[1] * tan_half * aspect,
        right[2] * tan_half * aspect,
    ];
    let u_scaled = [up[0] * tan_half, up[1] * tan_half, up[2] * tan_half];

    let mut fr = FrameUniformsGpu::zeroed();
    fr.view_proj = vp;
    fr.inv_view_proj = inv_vp;
    fr.shadow_view_proj = ident;
    fr.shadow_view_proj0 = ident;
    fr.shadow_view_proj1 = ident;
    fr.prev_view_proj = vp;
    fr.cam_pos_time = [eye[0], eye[1], eye[2], time_sec];
    fr.cam_right_near = [r_scaled[0], r_scaled[1], r_scaled[2], near];
    fr.cam_up_far = [u_scaled[0], u_scaled[1], u_scaled[2], far];
    fr.cam_fwd_fov = [fwd[0], fwd[1], fwd[2], fov_y_rad];
    fr.viewport = [w_f, h_f, 1.0 / w_f, 1.0 / h_f];
    fr.sun_dir_power = [0.45, 0.78, 0.43, 3.2];
    fr.sun_color_amb = [1.0, 0.96, 0.88, 0.35];
    fr.sky_zenith = [0.16, 0.36, 0.72, 0.0];
    fr.sky_horizon = [0.58, 0.74, 0.92, 0.0];
    fr.ground_fog = [0.18, 0.20, 0.22, 0.0];
    fr.water_wind = [0.0, 0.0, 1.0, 0.0];
    fr.render_params = [1.0, 0.0, 0.0, 0.0]; // exposure=1.0, bloom=0, vignette=0
    fr.mode_params = [env_mode, 0, cluster_lights, flags];
    fr.shadow_params = [0.0, 0.0, 0.0, 0.0];
    fr.hdri_params = [1.0, 0.0, 0.0, 0.0];
    fr.time_info = [time_sec, 0.0, 1.0, 1.0]; // [prevTime, dt, drsUvScaleX, drsUvScaleY]
    fr
}

/// Build animated/resized `FrameUniformsGpu` for any canonical `BenchScene` with optional horizontal camera orbit.
pub fn build_scene_frame_uniforms(
    scene: BenchScene,
    width: u32,
    height: u32,
    time_sec: f32,
    dt_sec: f32,
    orbit_angle_rad: f32,
) -> FrameUniformsGpu {
    let orbit_eye = |base_eye: [f32; 3], target: [f32; 3], angle: f32| -> [f32; 3] {
        if angle.abs() < 1e-6 {
            return base_eye;
        }
        let dx = base_eye[0] - target[0];
        let dz = base_eye[2] - target[2];
        let (s, c) = angle.sin_cos();
        [target[0] + dx * c + dz * s, base_eye[1], target[2] - dx * s + dz * c]
    };

    let mut frame = match scene {
        BenchScene::Furnace => {
            let flags = (1u32 << 23) | (2u32 << 24);
            let target = [0.0, 0.0, 0.0];
            let eye = orbit_eye([0.0, 0.0, 9.0], target, orbit_angle_rad);
            let mut fr = build_frame_uniforms(
                eye,
                target,
                width,
                height,
                40.0f32.to_radians(),
                0.1,
                200.0,
                time_sec,
                5,
                0,
                flags,
            );
            fr.sun_dir_power = [0.0, 1.0, 0.0, 0.0];
            fr.sun_color_amb = [0.0, 0.0, 0.0, 1.0];
            fr.sky_zenith = [0.5, 0.5, 0.5, 0.0];
            fr.sky_horizon = [0.5, 0.5, 0.5, 0.0];
            fr.studio_box2_col = [0.5, 0.5, 0.5, 0.0];
            fr.hdri_params = [1.0, 0.0, 0.0, 2.0];
            fr
        }
        BenchScene::Lights256 => {
            let target = [0.0, 0.5, 0.0];
            let eye = orbit_eye([0.0, 12.0, 18.0], target, orbit_angle_rad);
            let mut fr = build_frame_uniforms(
                eye,
                target,
                width,
                height,
                48.0f32.to_radians(),
                0.2,
                250.0,
                time_sec,
                3,
                256,
                0,
            );
            fr.sun_dir_power = [0.2, 0.4, 0.3, 0.25];
            fr.sky_zenith = [0.02, 0.03, 0.06, 0.0];
            fr.sky_horizon = [0.05, 0.07, 0.12, 0.0];
            fr
        }
        BenchScene::Clod => {
            let target = [0.0, 0.0, -40.0];
            let eye = orbit_eye([0.0, 9.0, 16.0], target, orbit_angle_rad);
            build_frame_uniforms(
                eye,
                target,
                width,
                height,
                50.0f32.to_radians(),
                0.2,
                600.0,
                time_sec,
                0,
                0,
                0,
            )
        }
        BenchScene::Anim36 => {
            let target = [0.0, 1.2, 0.0];
            let eye = orbit_eye([0.0, 6.5, 14.5], target, orbit_angle_rad);
            build_frame_uniforms(
                eye,
                target,
                width,
                height,
                46.0f32.to_radians(),
                0.2,
                250.0,
                time_sec,
                0,
                0,
                0,
            )
        }
    };
    frame.time_info = [(time_sec - dt_sec).max(0.0), dt_sec.max(0.0), 1.0, 1.0];
    frame
}

// ============================================================================
// Geometry Generators
// ============================================================================

/// Generate a procedural UV sphere (matching Gelatin `VertexInCol` layout).
pub fn make_uv_sphere(radius: f32, segs_u: u32, segs_v: u32) -> (Vec<VertexInCol>, Vec<u32>) {
    let mut verts = Vec::with_capacity(((segs_u + 1) * (segs_v + 1)) as usize);
    let mut indices = Vec::with_capacity((segs_u * segs_v * 6) as usize);

    for iv in 0..=segs_v {
        let v = (iv as f32) / (segs_v as f32);
        let phi = v * core::f32::consts::PI;
        let (sp, cp) = phi.sin_cos();
        for iu in 0..=segs_u {
            let u = (iu as f32) / (segs_u as f32);
            let theta = u * core::f32::consts::TAU;
            let (st, ct) = theta.sin_cos();
            let nx = sp * ct;
            let ny = cp;
            let nz = sp * st;
            verts.push(VertexInCol {
                position: [nx * radius, ny * radius, nz * radius],
                normal: [nx, ny, nz],
                uv: [u, v],
                attr: [0.0, 1.0, 0.0, 1.0],
                v_col: [1.0, 1.0, 1.0, 1.0],
                uv1: [u, v],
                tangent: [-st, 0.0, ct, 1.0],
            });
        }
    }

    let ring = segs_u + 1;
    for iv in 0..segs_v {
        for iu in 0..segs_u {
            let a = iv * ring + iu;
            let b = a + 1;
            let c = a + ring;
            let d = c + 1;
            // Outward counter-clockwise (CCW) winding matching Gelatin's canonical right-handed convention.
            indices.extend_from_slice(&[a, b, c, b, d, c]);
        }
    }
    (verts, indices)
}

/// Generate a unit box (`[-1, 1]^3`) with outward normals for `rapier3d` dynamic crates.
pub fn make_unit_box() -> (Vec<VertexInCol>, Vec<u32>) {
    let faces: [([f32; 3], [[f32; 3]; 4], [f32; 4]); 6] = [
        ([0.0, 0.0, 1.0], [[-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]], [1.0, 0.0, 0.0, 1.0]),
        ([0.0, 0.0, -1.0], [[1.0, -1.0, -1.0], [-1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [1.0, 1.0, -1.0]], [-1.0, 0.0, 0.0, 1.0]),
        ([1.0, 0.0, 0.0], [[1.0, -1.0, 1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [1.0, 1.0, 1.0]], [0.0, 0.0, -1.0, 1.0]),
        ([-1.0, 0.0, 0.0], [[-1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [-1.0, 1.0, -1.0]], [0.0, 0.0, 1.0, 1.0]),
        ([0.0, 1.0, 0.0], [[-1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0]], [1.0, 0.0, 0.0, 1.0]),
        ([0.0, -1.0, 0.0], [[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, -1.0, 1.0], [-1.0, -1.0, 1.0]], [1.0, 0.0, 0.0, 1.0]),
    ];
    let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mut verts = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (n, corners, tan) in faces {
        let base = verts.len() as u32;
        for (k, p) in corners.iter().enumerate() {
            verts.push(VertexInCol {
                position: *p,
                normal: n,
                uv: uvs[k],
                attr: [0.0, 1.0, 0.0, 1.0],
                v_col: [1.0, 1.0, 1.0, 1.0],
                uv1: uvs[k],
                tangent: tan,
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (verts, indices)
}

pub fn make_instance_translate(x: f32, y: f32, z: f32, material_id: u32, obj_id: u32) -> RenderInstanceGpu {
    RenderInstanceGpu {
        m0: [1.0, 0.0, 0.0, x],
        m1: [0.0, 1.0, 0.0, y],
        m2: [0.0, 0.0, 1.0, z],
        ids: [obj_id, material_id, 1, obj_id],
    }
}

pub fn make_pbr_material(albedo: [f32; 3], roughness: f32, metalness: f32) -> MaterialGpu {
    let mut m = MaterialGpu::zeroed();
    m.base_color_rough = [albedo[0], albedo[1], albedo[2], roughness];
    m.metal_clearcoat = [metalness, 0.0, 0.0, 1.5];
    m.tex_mapping = [-1.0, 1.0, 0.0, 1.0]; // texLayer = -1 (untextured)
    m
}

/// Pack `NativeMeshletDagData` into exact `VISBUF_RASTER_WGSL` + `VISBUF_RESOLVE_DIRECT_SKY_WGSL`
/// `geomSlab`, `dynSlab`, `visList`, and `VisUniformsGpu` buffers for `inst_grid^2` instances.
pub fn pack_clod_vis_slab(
    dag: &NativeMeshletDagData,
    width: u32,
    height: u32,
    grid_side: u32,
    base_tris: u64,
) -> ClodVisSlabPayload {
    let qv_off = 0u32;
    let mv_off = dag.quant_verts.len() as u32;
    let mt_off = mv_off + dag.meshlet_verts.len() as u32;
    let desc_off = mt_off + dag.meshlet_tris.len() as u32;

    let mut geom_slab = Vec::with_capacity(
        dag.quant_verts.len() + dag.meshlet_verts.len() + dag.meshlet_tris.len() + dag.descriptors.len(),
    );
    geom_slab.extend_from_slice(&dag.quant_verts);
    geom_slab.extend_from_slice(&dag.meshlet_verts);
    geom_slab.extend_from_slice(&dag.meshlet_tris);
    geom_slab.extend_from_slice(&dag.descriptors);
    if geom_slab.is_empty() {
        geom_slab.resize(64, 0);
    }

    // Build `grid_side x grid_side` instance grid (each instance = 24 u32 words in `dynSlab`).
    let inst_count = grid_side * grid_side;
    let inst_word_off = 0u32;
    let info_word_off = inst_count * 24;
    let mat_word_off = info_word_off + 48;

    let mut dyn_slab = vec![0u32; (mat_word_off + 40) as usize];
    let half = (grid_side as f32 - 1.0) * 0.5;
    for iz in 0..grid_side {
        for ix in 0..grid_side {
            let idx = iz * grid_side + ix;
            let o = (inst_word_off + idx * 24) as usize;
            let tx = (ix as f32 - half) * 4.5;
            let tz = -(iz as f32) * 4.5;
            let rows: [f32; 12] = [
                1.0, 0.0, 0.0, tx,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, tz,
            ];
            for (k, &v) in rows.iter().enumerate() {
                dyn_slab[o + k] = v.to_bits();
            }
            dyn_slab[o + 18] = 0; // matId
            dyn_slab[o + 19] = idx + 1; // pickId
            dyn_slab[o + 22] = 0; // instFlags
            dyn_slab[o + 23] = 0; // aIdx
        }
    }
    // Asset quantization bounds at `info_word_off + aIdx*48 + 8..12`
    let bo = (info_word_off + 8) as usize;
    dyn_slab[bo] = dag.summary.bounds_min[0].to_bits();
    dyn_slab[bo + 1] = dag.summary.bounds_min[1].to_bits();
    dyn_slab[bo + 2] = dag.summary.bounds_min[2].to_bits();
    dyn_slab[bo + 3] = dag.summary.bounds_ext.to_bits();

    // Build visible CLOD meshlet list matching `VISBUF_RASTER_WGSL` (`pair.x = inst_idx`, `pair.y = meshlet_idx`):
    // - Full LOD-0 `0..leaf_cnt` meshlets for the 24 near hero spheres centered directly in front of camera `[0, 9, 16]` -> `[0, 0, -40]`
    // - Complete watertight coarse root meshlets (`coarse_start..coarse_start+coarse_count`) for all remaining instances across the 56x56 horizon!
    let total_m = dag.summary.meshlet_count.max(1);
    let leaf_cnt = dag.summary.leaf_count.max(1).min(total_m);
    let coarse_start = dag.summary.coarse_start.min(total_m.saturating_sub(1));
    let coarse_end = (coarse_start + dag.summary.coarse_count.max(1)).min(total_m);
    let mid = grid_side / 2;
    let hero_x_lo = mid.saturating_sub(3);
    let hero_x_hi = (mid + 2).min(grid_side.saturating_sub(1));
    let mut vis_list = Vec::new();
    for iz in 0..grid_side {
        for ix in 0..grid_side {
            let inst_idx = iz * grid_side + ix;
            let is_near_hero = iz <= 3 && ix >= hero_x_lo && ix <= hero_x_hi;
            if is_near_hero {
                for m in 0..leaf_cnt {
                    vis_list.push([inst_idx, m]);
                }
            } else {
                for m in coarse_start..coarse_end {
                    vis_list.push([inst_idx, m]);
                }
            }
        }
    }
    if vis_list.is_empty() {
        vis_list.push([0, 0]);
    }

    let vis_uniforms = VisUniformsGpu {
        geom_off: [qv_off, mv_off, mt_off, desc_off],
        dyn_off: [inst_word_off, inst_word_off, info_word_off, mat_word_off],
        screen: [
            width.max(1) as f32,
            height.max(1) as f32,
            1.0 / (width.max(1) as f32),
            1.0 / (height.max(1) as f32),
        ],
        cfg: [0, 0, 0, 0], // vizMode=0 (PBR), useOwnMat=0
        pass2_base: [0, 0, 0, 0],
    };

    ClodVisSlabPayload {
        vis_uniforms,
        geom_slab,
        dyn_slab,
        vis_list,
        virtual_triangle_count: base_tris * (inst_count as u64),
        meshlet_count: dag.summary.meshlet_count,
        instance_count: inst_count,
    }
}

/// Measure white-furnace energy conservation (`max |sphere_luma - bg_corner_luma|` in 0..255 sRGB)
/// probing the dead-center hero sphere AND the center metallic/dielectric row spheres against the 4 background corners.
pub fn measure_furnace_energy_diff(rgba: &[u8], width: u32, height: u32) -> f32 {
    if width < 8 || height < 8 || rgba.len() < (width * height * 4) as usize {
        return 255.0;
    }
    let px = |x: u32, y: u32| -> f32 {
        let cx = x.min(width - 1);
        let cy = y.min(height - 1);
        let i = ((cy * width + cx) * 4) as usize;
        0.2126 * (rgba[i] as f32) + 0.7152 * (rgba[i + 1] as f32) + 0.0722 * (rgba[i + 2] as f32)
    };
    let bg = (px(2, 2) + px(width - 3, 2) + px(2, height - 3) + px(width - 3, height - 3)) * 0.25;
    let cx = width / 2;
    let y_center = height / 2;
    let y_metal_row = ((height as f32) * 0.3245).round() as u32;
    let y_diel_row = ((height as f32) * 0.6755).round() as u32;
    let mut max_diff = 0.0f32;
    for y in [y_center, y_metal_row, y_diel_row] {
        max_diff = max_diff.max((px(cx, y) - bg).abs());
    }
    max_diff
}

/// Build canonical benchmark scene data on CPU (zero GPU calls required).
pub fn build_bench_scene_with_size(scene: BenchScene, width: u32, height: u32) -> BuiltSceneData {
    assert_eq!(std::mem::size_of::<FrameUniformsGpu>(), FRAME_UNIFORM_GPU_BYTES);
    assert_eq!(std::mem::size_of::<MaterialGpu>(), MATERIAL_GPU_BYTES);
    assert_eq!(std::mem::size_of::<RenderInstanceGpu>(), 64);
    assert_eq!(std::mem::size_of::<LightGpu>(), 64);
    assert_eq!(std::mem::size_of::<SkinMetaGpu>(), SKIN_META_BYTES);

    match scene {
        BenchScene::Furnace => {
            // White-furnace PBR energy conservation (matching C-01 `hdri_white_furnace`):
            // Uniform [0.5, 0.5, 0.5] Rgba16Float HDRI (`hdri_params = [1, 0, 0, 2]` -> both sky & PBR IBL sample 0.5 linear!),
            // tonemap=2 (exact linear-to-sRGB via Rgba8UnormSrgb, zero dither), sun=0, vignette=0 -> sphere luminance matches bg <= 1.0!
            let frame = build_scene_frame_uniforms(BenchScene::Furnace, width, height, 0.0, 0.0, 0.0);

            let (vertices, indices) = make_uv_sphere(0.42, 32, 24);
            let mut materials = Vec::new();
            let mut instances = Vec::new();
            // 2 rows of 7 spheres (dielectric bottom y=-1.15, metallic top y=+1.15) across roughness [0.05..1.0]
            for row in 0..2 {
                let metal = row as f32;
                let y = if row == 0 { -1.15 } else { 1.15 };
                for col in 0..7 {
                    let rough = 0.05 + (col as f32) * (0.95 / 6.0);
                    let mid = materials.len() as u32;
                    materials.push(make_pbr_material([1.0, 1.0, 1.0], rough, metal));
                    let x = (col as f32 - 3.0) * 1.15;
                    instances.push(make_instance_translate(x, y, 0.0, mid, mid + 1));
                }
            }
            // Hero dead-center furnace sphere at (0, 0, 0) so `(width/2, height/2)` directly probes a real sphere!
            let hero_mid = materials.len() as u32;
            materials.push(make_pbr_material([1.0, 1.0, 1.0], 0.5, 1.0));
            instances.push(make_instance_translate(0.0, 0.0, 0.0, hero_mid, hero_mid + 1));
            BuiltSceneData {
                scene,
                frame_uniforms: bytemuck::bytes_of(&frame).to_vec(),
                frame,
                vertices,
                skinned_vertices: Vec::new(),
                indices,
                crate_vertices: Vec::new(),
                crate_indices: Vec::new(),
                materials,
                instances,
                crate_instances: Vec::new(),
                lights: Vec::new(),
                joint_matrices: Vec::new(),
                xform_world_mats: Vec::new(),
                clod_slab: None,
                anim_sim: None,
                notes: String::from("15 white-furnace PBR spheres (7 roughness x 2 metalness + center hero, uniform [0.5,0.5,0.5] Rgba16Float HDRI)"),
            }
        }
        BenchScene::Lights256 => {
            // 256 active colored point lights clustered into 16x9x32 grid via CLUSTER_LIGHTS_WGSL
            let frame = build_scene_frame_uniforms(BenchScene::Lights256, width, height, 0.0, 0.0, 0.0);

            let (vertices, indices) = make_uv_sphere(0.35, 16, 12);
            let materials = vec![make_pbr_material([0.75, 0.78, 0.82], 0.35, 0.25)];
            let mut instances = Vec::with_capacity(256);
            let mut lights = Vec::with_capacity(256);
            for i in 0..256u32 {
                let gx = (i % 16) as f32 - 7.5;
                let gz = (i / 16) as f32 - 7.5;
                instances.push(make_instance_translate(gx * 1.2, 0.35, gz * 1.2, 0, i + 1));
                let hue = (i as f32) * 0.024_543_69;
                lights.push(LightGpu {
                    pos_range: [gx * 1.2, 1.4, gz * 1.2, 4.5],
                    color_power: [
                        0.5 + 0.5 * hue.cos(),
                        0.5 + 0.5 * (hue + 2.094).cos(),
                        0.5 + 0.5 * (hue + 4.188).cos(),
                        8.0,
                    ],
                    dir_cos: [0.0, -1.0, 0.0, -2.0], // -2.0 = omnidirectional point light
                    spot_extra: [0.0, 0.0, -1.0, 1.0], // .w = 1.0 active!
                });
            }
            BuiltSceneData {
                scene,
                frame_uniforms: bytemuck::bytes_of(&frame).to_vec(),
                frame,
                vertices,
                skinned_vertices: Vec::new(),
                indices,
                crate_vertices: Vec::new(),
                crate_indices: Vec::new(),
                materials,
                instances,
                crate_instances: Vec::new(),
                lights,
                joint_matrices: Vec::new(),
                xform_world_mats: Vec::new(),
                clod_slab: None,
                anim_sim: None,
                notes: String::from("256 dynamic 16x9x32 clustered colored lights + 256 PBR receiver spheres"),
            }
        }
        BenchScene::Clod => {
            // High-density 32,768-triangle sphere mesh instanced 56x56 = 3,136x => 102.76M virtual triangles!
            let frame = build_scene_frame_uniforms(BenchScene::Clod, width, height, 0.0, 0.0, 0.0);
            let (vertices, indices) = make_uv_sphere(1.8, 128, 128);
            let materials = vec![make_pbr_material([0.62, 0.66, 0.72], 0.42, 0.15)];
            let instances = vec![make_instance_translate(0.0, 0.0, 0.0, 0, 1)];
            let base_tris = (indices.len() / 3) as u64;

            let clod_slab = NativeKernelLib::find_kernel("meshlet")
                .and_then(|p| NativeKernelLib::open(&p).ok())
                .and_then(|lib| {
                    let pos: Vec<f32> = vertices.iter().flat_map(|v| v.position).collect();
                    let nrm: Vec<f32> = vertices.iter().flat_map(|v| v.normal).collect();
                    let uv: Vec<f32> = vertices.iter().flat_map(|v| v.uv).collect();
                    build_native_meshlet_dag_full(&lib, &pos, &nrm, &uv, &indices).ok()
                })
                .map(|dag| pack_clod_vis_slab(&dag, width, height, 56, base_tris));

            let notes = match &clod_slab {
                Some(s) => format!(
                    "CLOD VisBuffer: {} meshlets x {} instances = {:.2}M virtual tris ({} visible draws)",
                    s.meshlet_count,
                    s.instance_count,
                    (s.virtual_triangle_count as f64) * 1e-6,
                    s.vis_list.len()
                ),
                None => format!("CLOD meshlet visibility-buffer mesh ({base_tris} base triangles)"),
            };

            BuiltSceneData {
                scene,
                frame_uniforms: bytemuck::bytes_of(&frame).to_vec(),
                frame,
                vertices,
                skinned_vertices: Vec::new(),
                indices,
                crate_vertices: Vec::new(),
                crate_indices: Vec::new(),
                materials,
                instances,
                crate_instances: Vec::new(),
                lights: Vec::new(),
                joint_matrices: Vec::new(),
                xform_world_mats: Vec::new(),
                clod_slab,
                anim_sim: None,
                notes,
            }
        }
        BenchScene::Anim36 => {
            // 36 characters x 65 bones (2,340 joints) via gelatin-anim SIMD + 16 real rapier3d dynamic crates!
            const CHARS: usize = 36;
            const BONES: usize = 65;
            const TOTAL_JOINTS: usize = CHARS * BONES;
            const CRATE_COUNT: usize = 16;

            let frame = build_scene_frame_uniforms(BenchScene::Anim36, width, height, 0.0, 0.0, 0.0);
            let (vertices, indices) = make_uv_sphere(0.32, 16, 12);
            let skinned_vertices: Vec<VertexInSkinned> = vertices
                .iter()
                .map(|v| {
                    let b_idx = (((v.position[1] + 0.32) / 0.64).clamp(0.0, 1.0) * ((BONES - 1) as f32)) as u32;
                    let b_parent = b_idx.saturating_sub(1);
                    VertexInSkinned {
                        position: v.position,
                        normal: v.normal,
                        uv: v.uv,
                        attr: v.attr,
                        joints: [b_idx, b_parent, 0, 0],
                        weights: [0.75, 0.25, 0.0, 0.0],
                        v_col: v.v_col,
                        uv1: v.uv1,
                        tangent: v.tangent,
                    }
                })
                .collect();
            let (crate_vertices, crate_indices) = make_unit_box();
            let materials = vec![
                make_pbr_material([0.82, 0.58, 0.44], 0.55, 0.05), // characters
                make_pbr_material([0.52, 0.36, 0.22], 0.72, 0.02), // rapier3d crates
            ];
            let mut instances = Vec::with_capacity(CHARS);

            let mut parents = vec![-1i32; TOTAL_JOINTS];
            let mut pos = vec![0.0f32; TOTAL_JOINTS * 3];
            let mut rot = vec![0.0f32; TOTAL_JOINTS * 4];
            let scl = vec![1.0f32; TOTAL_JOINTS * 3];
            let mut joint_nodes = vec![0u32; TOTAL_JOINTS];
            let mut inv_bind = vec![0.0f32; TOTAL_JOINTS * 16];
            let mut channels = Vec::with_capacity(TOTAL_JOINTS);
            let times = [0.0f32, 1.0];
            let mut values = Vec::with_capacity(TOTAL_JOINTS * 8);

            for c in 0..CHARS {
                let gx = ((c % 6) as f32 - 2.5) * 1.8;
                let gz = ((c / 6) as f32 - 2.5) * 1.8;
                instances.push(make_instance_translate(gx, 0.4, gz, 0, (c + 1) as u32));
                let base = c * BONES;
                for b in 0..BONES {
                    let idx = base + b;
                    parents[idx] = if b == 0 { -1 } else { (base + (b - 1) / 2) as i32 };
                    joint_nodes[idx] = idx as u32;
                    pos[idx * 3] = if b == 0 { gx } else { 0.04 };
                    pos[idx * 3 + 1] = 0.08;
                    pos[idx * 3 + 2] = if b == 0 { gz } else { 0.0 };
                    rot[idx * 4 + 3] = 1.0;

                    let m = &mut inv_bind[idx * 16..idx * 16 + 16];
                    m[0] = 1.0;
                    m[5] = 1.0;
                    m[10] = 1.0;
                    m[15] = 1.0;
                    m[13] = -0.05;

                    let v_off = values.len() as u32;
                    let ang = 0.35 * ((b % 7) as f32 - 3.0) * 0.25;
                    let (s, cs) = (0.5 * ang).sin_cos();
                    values.extend_from_slice(&[0.0, 0.0, 0.0, 1.0, 0.0, s, 0.0, cs]);
                    channels.push(TrackChannelDesc {
                        target_node: idx as u32,
                        path: PATH_ROTATION,
                        interp: INTERP_LINEAR,
                        key_count: 2,
                        time_offset: 0,
                        value_offset: v_off,
                        weight_count: 0,
                        _pad: 0,
                    });
                }
            }

            // Build real `rapier3d 0.36.1` physics world with static ground slab + 16 dynamic crates
            let mut physics = PhysicsWorldBridge::new([0.0, -9.81, 0.0]);
            physics.add_ground_slab(40.0, 0.0);
            let mut crate_body_ids = Vec::with_capacity(CRATE_COUNT);
            for k in 0..CRATE_COUNT {
                let row = (k / 4) as f32;
                let col = (k % 4) as f32 - 1.5;
                let bid = physics.add_body(
                    RigidBodyDesc {
                        kind: BodyKind::Dynamic,
                        position: [col * 1.15, 0.65 + row * 1.05, 5.2],
                        mass: 2.0,
                        ..Default::default()
                    },
                    Some(ColliderDesc {
                        shape: ColliderShape::Cuboid { hx: 0.45, hy: 0.45, hz: 0.45 },
                        restitution: 0.2,
                        friction: 0.7,
                    }),
                );
                crate_body_ids.push(bid);
            }

            let mut anim_sim = Anim36Simulation {
                char_count: CHARS,
                bones_per_char: BONES,
                parents,
                pos,
                rot,
                scl,
                joint_nodes,
                inv_bind,
                channels,
                times,
                values,
                anim_world: vec![0.0f32; TOTAL_JOINTS * 16],
                joint_matrices: vec![0.0f32; TOTAL_JOINTS * 16],
                xform_world_mats: vec![0.0f32; TOTAL_JOINTS * 16],
                physics,
                crate_body_ids,
            };
            anim_sim.step_frame(0.42, 1.0 / 60.0);

            // Also sync `gelatin-xform` dirty-hierarchy world-matrix slab over the 2,340-node hierarchy
            let topo_order: Vec<u32> = (0..TOTAL_JOINTS as u32).collect();
            let words = (TOTAL_JOINTS + 31) / 32;
            let mut dirty_bits = vec![0xffff_ffffu32; words];
            let mut world_dirty_bits = vec![0u32; words];
            let mut local_mats = vec![0.0f32; TOTAL_JOINTS * 16];
            update_hierarchy_slice(
                TOTAL_JOINTS,
                true,
                true,
                &anim_sim.parents,
                &topo_order,
                &mut dirty_bits,
                &mut world_dirty_bits,
                &anim_sim.pos,
                &anim_sim.rot,
                &anim_sim.scl,
                &mut local_mats,
                &mut anim_sim.xform_world_mats,
            );

            let crate_instances = anim_sim.crate_instances(100, 1);
            let joint_matrices = anim_sim.joint_matrices.clone();
            let xform_world_mats = anim_sim.xform_world_mats.clone();

            BuiltSceneData {
                scene,
                frame_uniforms: bytemuck::bytes_of(&frame).to_vec(),
                frame,
                vertices,
                skinned_vertices,
                indices,
                crate_vertices,
                crate_indices,
                materials,
                instances,
                crate_instances,
                lights: Vec::new(),
                joint_matrices,
                xform_world_mats,
                clod_slab: None,
                anim_sim: Some(anim_sim),
                notes: format!(
                    "36x65-bone ({TOTAL_JOINTS} joints) via gelatin-anim + {CRATE_COUNT} real rapier3d 0.36 crates"
                ),
            }
        }
    }
}

/// Backward-compatible default 1280x720 scene builder.
pub fn build_bench_scene(scene: BenchScene) -> BuiltSceneData {
    build_bench_scene_with_size(scene, 1280, 720)
}
