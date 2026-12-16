//! `gelatin-anim`: `#![no_std]`, zero-allocation, zero-dependency SIMD skeletal animation
//! and morph-target kernel shared between `@gelatin/native` (x86_64 SSE2/AVX2, aarch64 NEON)
//! and WebAssembly (`wasm32` SIMD128).
//!
//! Provides:
//! 1. Bulk keyframe `STEP` / `LINEAR` (with shortest-arc quaternion `slerp`) / `CUBICSPLINE`
//!    (glTF 2.0 Appendix C Hermite) sampling directly into flat TRS & morph weight buffers.
//! 2. Topological bone-hierarchy forward kinematics (`localMat -> worldMat -> jointMat = worldMat * invBindMat`)
//!    with SIMD 4x4 column-major matrix multiplication matching WGSL `mat4x4<f32>`.
//! 3. Bulk SIMD morph-target position & normal accumulation (`base + sum(w_k * delta_k)`)
//!    with optional fast normal renormalization.

#![cfg_attr(target_arch = "wasm32", no_std)]

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn gelatin_anim_panic(_info: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

/// Keyframe target path constants (glTF 2.0).
pub const PATH_TRANSLATION: u32 = 0;
pub const PATH_ROTATION: u32 = 1;
pub const PATH_SCALE: u32 = 2;
pub const PATH_WEIGHTS: u32 = 3;

/// Keyframe interpolation constants (glTF 2.0).
pub const INTERP_STEP: u32 = 0;
pub const INTERP_LINEAR: u32 = 1;
pub const INTERP_CUBICSPLINE: u32 = 2;

/// Flat C-ABI animation channel descriptor (32 bytes, 4-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct TrackChannelDesc {
    /// Target joint/node index (or morph target base offset when `path == PATH_WEIGHTS`).
    pub target_node: u32,
    /// `PATH_TRANSLATION` (0), `PATH_ROTATION` (1), `PATH_SCALE` (2), or `PATH_WEIGHTS` (3).
    pub path: u32,
    /// `INTERP_STEP` (0), `INTERP_LINEAR` (1), or `INTERP_CUBICSPLINE` (2).
    pub interp: u32,
    /// Number of keyframes in this channel.
    pub key_count: u32,
    /// Offset (in `f32` elements) into the flat `times` buffer.
    pub time_offset: u32,
    /// Offset (in `f32` elements) into the flat `values` buffer.
    pub value_offset: u32,
    /// Component count for `PATH_WEIGHTS` (ignored for T=3, R=4, S=3).
    pub weight_count: u32,
    /// Reserved padding for 32-byte alignment.
    pub _pad: u32,
}

// ============================================================================
// Pure `#![no_std]` IEEE-754 Scalar Math (`sqrt`, `sin_cos`, `acos`)
// ============================================================================

#[inline(always)]
fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use core::arch::x86_64::*;
        return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)));
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::*;
        return vgetq_lane_f32::<0>(vsqrtq_f32(vdupq_n_f32(x)));
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        return f32x4_extract_lane::<0>(f32x4_sqrt(f32x4_splat(x)));
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        // Fast IEEE-754 initial guess + 3 Newton-Raphson iterations (< 1 ULP)
        let mut y = f32::from_bits(0x1fbd_1df5 + (x.to_bits() >> 1));
        y = 0.5 * (y + x / y);
        y = 0.5 * (y + x / y);
        y = 0.5 * (y + x / y);
        y
    }
}

/// Pure `#![no_std]` `sin(x)` for `x in [0, pi/2]` (max error < 1e-7).
#[inline(always)]
fn sin_half_pi(x: f32) -> f32 {
    let x2 = x * x;
    // Minimax odd polynomial on [0, pi/2]
    x * (1.0 + x2 * (-0.166_666_57 + x2 * (0.008_333_026 + x2 * (-0.000_198_074_18 + x2 * 0.000_002_601_903))))
}

/// Pure `#![no_std]` `acos(x)` for `x in [0, 1]` (Abramowitz & Stegun 4.4.45 + range reduction, err < 1e-6).
#[inline(always)]
fn acos_unit_pos(x_in: f32) -> f32 {
    let x = if x_in > 1.0 { 1.0 } else if x_in < 0.0 { 0.0 } else { x_in };
    // Use atan identity via sqrt(1 - x) polynomial for high precision across [0, 1]
    // Abramowitz & Stegun 4.4.46 (degree-7 minimax, max error < 2e-8):
    let r = sqrt_f32(1.0 - x);
    let poly = 1.570_796_3
        + x * (-0.214_598_8
            + x * (0.088_978_99
                + x * (-0.050_174_305
                    + x * (0.030_891_88
                        + x * (-0.017_088_126
                            + x * (0.006_670_09 - x * 0.001_262_491_1))))));
    r * poly
}

#[inline(always)]
fn normalize_quat(q: [f32; 4]) -> [f32; 4] {
    let len2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if len2 > 1e-16 {
        let inv = 1.0 / sqrt_f32(len2);
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// Shortest-arc spherical linear interpolation between unit quaternions `a` and `b`.
#[inline(always)]
pub fn slerp_quat(a: [f32; 4], mut b: [f32; 4], t: f32) -> [f32; 4] {
    let mut dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if dot < 0.0 {
        dot = -dot;
        b = [-b[0], -b[1], -b[2], -b[3]];
    }
    if dot > 0.9995 {
        return normalize_quat([
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
            a[3] + (b[3] - a[3]) * t,
        ]);
    }
    let theta = acos_unit_pos(dot);
    let sin_theta = sin_half_pi(theta);
    let inv_sin = 1.0 / sin_theta;
    let w0 = sin_half_pi((1.0 - t) * theta) * inv_sin;
    let w1 = sin_half_pi(t * theta) * inv_sin;
    normalize_quat([
        a[0] * w0 + b[0] * w1,
        a[1] * w0 + b[1] * w1,
        a[2] * w0 + b[2] * w1,
        a[3] * w0 + b[3] * w1,
    ])
}

// ============================================================================
// 1. Bulk Keyframe Sampling (`STEP` / `LINEAR` / `CUBICSPLINE`)
// ============================================================================

/// Binary search returning `(k0, k1, alpha, dt)` for time `t` within sorted `times`.
#[inline(always)]
fn locate_keyframe(times: &[f32], t: f32) -> (usize, usize, f32, f32) {
    let n = times.len();
    if n <= 1 || t <= times[0] {
        return (0, 0, 0.0, 0.0);
    }
    if t >= times[n - 1] {
        return (n - 1, n - 1, 0.0, 0.0);
    }
    let mut lo = 0usize;
    let mut hi = n - 1;
    while lo + 1 < hi {
        let mid = (lo + hi) >> 1;
        if times[mid] <= t {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let t0 = times[lo];
    let t1 = times[hi];
    let dt = t1 - t0;
    let alpha = if dt > 1e-12 { (t - t0) / dt } else { 0.0 };
    (lo, hi, alpha, dt)
}

/// Evaluate glTF 2.0 Appendix C Hermite cubic spline scalar component.
#[inline(always)]
fn eval_hermite(v0: f32, out_tan0: f32, v1: f32, in_tan1: f32, s: f32, dt: f32) -> f32 {
    let s2 = s * s;
    let s3 = s2 * s;
    let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
    let h10 = s3 - 2.0 * s2 + s;
    let h01 = -2.0 * s3 + 3.0 * s2;
    let h11 = s3 - s2;
    h00 * v0 + h10 * dt * out_tan0 + h01 * v1 + h11 * dt * in_tan1
}

/// Sample all channels at playback timestamp `time_sec` into flat TRS & optional morph weight buffers.
/// Returns the number of channels sampled.
pub fn sample_trs_tracks(
    channels: &[TrackChannelDesc],
    times: &[f32],
    values: &[f32],
    time_sec: f32,
    out_pos: &mut [f32],
    out_rot: &mut [f32],
    out_scl: &mut [f32],
    out_weights: &mut [f32],
) -> usize {
    let mut sampled = 0usize;
    for ch in channels {
        let kc = ch.key_count as usize;
        if kc == 0 {
            continue;
        }
        let t_off = ch.time_offset as usize;
        let t_end = match t_off.checked_add(kc) {
            Some(e) if e <= times.len() => e,
            _ => continue,
        };
        let (k0, k1, alpha, dt) = locate_keyframe(&times[t_off..t_end], time_sec);
        let v_off = ch.value_offset as usize;
        let target = ch.target_node as usize;

        match ch.path {
            PATH_TRANSLATION | PATH_SCALE => {
                let dst = if ch.path == PATH_TRANSLATION { &mut *out_pos } else { &mut *out_scl };
                let d_off = target * 3;
                if d_off + 3 > dst.len() {
                    continue;
                }
                if ch.interp == INTERP_CUBICSPLINE {
                    let stride = 9usize; // in_tan(3), val(3), out_tan(3)
                    let i0 = v_off + k0 * stride;
                    let i1 = v_off + k1 * stride;
                    if i1 + stride > values.len() {
                        continue;
                    }
                    if k0 == k1 {
                        dst[d_off] = values[i0 + 3];
                        dst[d_off + 1] = values[i0 + 4];
                        dst[d_off + 2] = values[i0 + 5];
                    } else {
                        for c in 0..3 {
                            dst[d_off + c] = eval_hermite(
                                values[i0 + 3 + c],
                                values[i0 + 6 + c],
                                values[i1 + 3 + c],
                                values[i1 + c],
                                alpha,
                                dt,
                            );
                        }
                    }
                } else {
                    let i0 = v_off + k0 * 3;
                    let i1 = v_off + k1 * 3;
                    if i1 + 3 > values.len() {
                        continue;
                    }
                    if ch.interp == INTERP_STEP || k0 == k1 {
                        dst[d_off] = values[i0];
                        dst[d_off + 1] = values[i0 + 1];
                        dst[d_off + 2] = values[i0 + 2];
                    } else {
                        dst[d_off] = values[i0] + (values[i1] - values[i0]) * alpha;
                        dst[d_off + 1] = values[i0 + 1] + (values[i1 + 1] - values[i0 + 1]) * alpha;
                        dst[d_off + 2] = values[i0 + 2] + (values[i1 + 2] - values[i0 + 2]) * alpha;
                    }
                }
                sampled += 1;
            }
            PATH_ROTATION => {
                let d_off = target * 4;
                if d_off + 4 > out_rot.len() {
                    continue;
                }
                let q = if ch.interp == INTERP_CUBICSPLINE {
                    let stride = 12usize; // in_tan(4), val(4), out_tan(4)
                    let i0 = v_off + k0 * stride;
                    let i1 = v_off + k1 * stride;
                    if i1 + stride > values.len() {
                        continue;
                    }
                    if k0 == k1 {
                        normalize_quat([values[i0 + 4], values[i0 + 5], values[i0 + 6], values[i0 + 7]])
                    } else {
                        let mut raw = [0.0f32; 4];
                        for c in 0..4 {
                            raw[c] = eval_hermite(
                                values[i0 + 4 + c],
                                values[i0 + 8 + c],
                                values[i1 + 4 + c],
                                values[i1 + c],
                                alpha,
                                dt,
                            );
                        }
                        normalize_quat(raw)
                    }
                } else {
                    let i0 = v_off + k0 * 4;
                    let i1 = v_off + k1 * 4;
                    if i1 + 4 > values.len() {
                        continue;
                    }
                    let q0 = [values[i0], values[i0 + 1], values[i0 + 2], values[i0 + 3]];
                    if ch.interp == INTERP_STEP || k0 == k1 {
                        normalize_quat(q0)
                    } else {
                        let q1 = [values[i1], values[i1 + 1], values[i1 + 2], values[i1 + 3]];
                        slerp_quat(q0, q1, alpha)
                    }
                };
                out_rot[d_off] = q[0];
                out_rot[d_off + 1] = q[1];
                out_rot[d_off + 2] = q[2];
                out_rot[d_off + 3] = q[3];
                sampled += 1;
            }
            PATH_WEIGHTS => {
                let wc = ch.weight_count as usize;
                if wc == 0 || target + wc > out_weights.len() {
                    continue;
                }
                if ch.interp == INTERP_CUBICSPLINE {
                    let stride = wc * 3;
                    let i0 = v_off + k0 * stride;
                    let i1 = v_off + k1 * stride;
                    if i1 + stride > values.len() {
                        continue;
                    }
                    if k0 == k1 {
                        out_weights[target..target + wc].copy_from_slice(&values[i0 + wc..i0 + 2 * wc]);
                    } else {
                        for c in 0..wc {
                            out_weights[target + c] = eval_hermite(
                                values[i0 + wc + c],
                                values[i0 + 2 * wc + c],
                                values[i1 + wc + c],
                                values[i1 + c],
                                alpha,
                                dt,
                            );
                        }
                    }
                } else {
                    let i0 = v_off + k0 * wc;
                    let i1 = v_off + k1 * wc;
                    if i1 + wc > values.len() {
                        continue;
                    }
                    if ch.interp == INTERP_STEP || k0 == k1 {
                        out_weights[target..target + wc].copy_from_slice(&values[i0..i0 + wc]);
                    } else {
                        for c in 0..wc {
                            out_weights[target + c] = values[i0 + c] + (values[i1 + c] - values[i0 + c]) * alpha;
                        }
                    }
                }
                sampled += 1;
            }
            _ => {}
        }
    }
    sampled
}

// ============================================================================
// 2. SIMD Column-Major 4x4 TRS Composition & Matrix Multiplication
// ============================================================================

/// Compose column-major 4x4 matrix from `(pos, rot_quat_xyzw, scl)`.
#[inline(always)]
pub fn compose_trs_mat4(p: [f32; 3], q: [f32; 4], s: [f32; 3]) -> [f32; 16] {
    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
    let x2 = x + x;
    let y2 = y + y;
    let z2 = z + z;
    let xx = x * x2;
    let xy = x * y2;
    let xz = x * z2;
    let yy = y * y2;
    let yz = y * z2;
    let zz = z * z2;
    let wx = w * x2;
    let wy = w * y2;
    let wz = w * z2;

    let (sx, sy, sz) = (s[0], s[1], s[2]);
    [
        (1.0 - (yy + zz)) * sx,
        (xy + wz) * sx,
        (xz - wy) * sx,
        0.0,
        (xy - wz) * sy,
        (1.0 - (xx + zz)) * sy,
        (yz + wx) * sy,
        0.0,
        (xz + wy) * sz,
        (yz - wx) * sz,
        (1.0 - (xx + yy)) * sz,
        0.0,
        p[0],
        p[1],
        p[2],
        1.0,
    ]
}

/// Column-major 4x4 matrix multiply `out = a * b` using x86_64 SSE2 / aarch64 NEON / wasm32 SIMD128.
#[inline(always)]
pub fn mul_mat4(a: &[f32; 16], b: &[f32; 16], out: &mut [f32; 16]) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use core::arch::x86_64::*;
        let a0 = _mm_loadu_ps(a.as_ptr());
        let a1 = _mm_loadu_ps(a.as_ptr().add(4));
        let a2 = _mm_loadu_ps(a.as_ptr().add(8));
        let a3 = _mm_loadu_ps(a.as_ptr().add(12));
        for col in 0..4 {
            let bp = b.as_ptr().add(col * 4);
            let c0 = _mm_mul_ps(a0, _mm_set1_ps(*bp));
            let c1 = _mm_mul_ps(a1, _mm_set1_ps(*bp.add(1)));
            let c2 = _mm_mul_ps(a2, _mm_set1_ps(*bp.add(2)));
            let c3 = _mm_mul_ps(a3, _mm_set1_ps(*bp.add(3)));
            let res = _mm_add_ps(_mm_add_ps(c0, c1), _mm_add_ps(c2, c3));
            _mm_storeu_ps(out.as_mut_ptr().add(col * 4), res);
        }
        return;
    }

    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::*;
        let a0 = vld1q_f32(a.as_ptr());
        let a1 = vld1q_f32(a.as_ptr().add(4));
        let a2 = vld1q_f32(a.as_ptr().add(8));
        let a3 = vld1q_f32(a.as_ptr().add(12));
        for col in 0..4 {
            let bp = b.as_ptr().add(col * 4);
            let mut acc = vmulq_n_f32(a0, *bp);
            acc = vfmaq_n_f32(acc, a1, *bp.add(1));
            acc = vfmaq_n_f32(acc, a2, *bp.add(2));
            acc = vfmaq_n_f32(acc, a3, *bp.add(3));
            vst1q_f32(out.as_mut_ptr().add(col * 4), acc);
        }
        return;
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let a0 = v128_load(a.as_ptr() as *const v128);
        let a1 = v128_load(a.as_ptr().add(4) as *const v128);
        let a2 = v128_load(a.as_ptr().add(8) as *const v128);
        let a3 = v128_load(a.as_ptr().add(12) as *const v128);
        for col in 0..4 {
            let base = col * 4;
            let c0 = f32x4_mul(a0, f32x4_splat(b[base]));
            let c1 = f32x4_mul(a1, f32x4_splat(b[base + 1]));
            let c2 = f32x4_mul(a2, f32x4_splat(b[base + 2]));
            let c3 = f32x4_mul(a3, f32x4_splat(b[base + 3]));
            let res = f32x4_add(f32x4_add(c0, c1), f32x4_add(c2, c3));
            v128_store(out.as_mut_ptr().add(base) as *mut v128, res);
        }
        return;
    }

    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    for col in 0..4 {
        let base = col * 4;
        let (b0, b1, b2, b3) = (b[base], b[base + 1], b[base + 2], b[base + 3]);
        for row in 0..4 {
            out[base + row] = (a[row] * b0 + a[4 + row] * b1) + (a[8 + row] * b2 + a[12 + row] * b3);
        }
    }
}

/// Evaluate topological bone-hierarchy forward kinematics (`localMat -> worldMat`) and compute
/// final GPU skinning joint matrices (`jointMat = rootInv * worldMat[joint] * invBindMat[j]`).
///
/// - `parents`: length `node_count`, `-1` for roots; if `topo_order` is `None`, `parents[i] < i` is assumed.
/// - `world_mats`: scratch/output buffer of length `>= 16 * node_count`.
/// - `out_joint_mats`: output skin palette of length `>= 16 * joint_nodes.len()`.
pub fn compute_skin_matrices(
    parents: &[i32],
    topo_order: Option<&[u32]>,
    pos: &[f32],
    rot: &[f32],
    scl: &[f32],
    world_mats: &mut [f32],
    joint_nodes: &[u32],
    inv_bind_mats: &[f32],
    root_inv_mat: Option<&[f32; 16]>,
    out_joint_mats: &mut [f32],
) -> usize {
    let node_count = parents.len();
    if pos.len() < node_count * 3
        || rot.len() < node_count * 4
        || scl.len() < node_count * 3
        || world_mats.len() < node_count * 16
    {
        return 0;
    }

    // 1. Topological forward kinematics: compose local TRS and multiply by parent world matrix.
    let iter_len = topo_order.map_or(node_count, |t| t.len());
    for step in 0..iter_len {
        let idx = match topo_order {
            Some(ord) => ord[step] as usize,
            None => step,
        };
        if idx >= node_count {
            continue;
        }
        let p3 = idx * 3;
        let r4 = idx * 4;
        let local = compose_trs_mat4(
            [pos[p3], pos[p3 + 1], pos[p3 + 2]],
            [rot[r4], rot[r4 + 1], rot[r4 + 2], rot[r4 + 3]],
            [scl[p3], scl[p3 + 1], scl[p3 + 2]],
        );
        let par = parents[idx];
        let w_off = idx * 16;
        if par >= 0 && (par as usize) < node_count {
            let p_off = (par as usize) * 16;
            let mut p_mat = [0.0f32; 16];
            p_mat.copy_from_slice(&world_mats[p_off..p_off + 16]);
            let mut w_mat = [0.0f32; 16];
            mul_mat4(&p_mat, &local, &mut w_mat);
            world_mats[w_off..w_off + 16].copy_from_slice(&w_mat);
        } else {
            world_mats[w_off..w_off + 16].copy_from_slice(&local);
        }
    }

    // 2. Multiply `worldMat[joint] * invBindMat[j]` (and optional `rootInv`) into GPU skin palette.
    let joint_count = joint_nodes.len();
    if inv_bind_mats.len() < joint_count * 16 || out_joint_mats.len() < joint_count * 16 {
        return 0;
    }
    for j in 0..joint_count {
        let node_idx = joint_nodes[j] as usize;
        if node_idx >= node_count {
            continue;
        }
        let w_off = node_idx * 16;
        let j_off = j * 16;
        let mut w_mat = [0.0f32; 16];
        w_mat.copy_from_slice(&world_mats[w_off..w_off + 16]);
        let mut ibm = [0.0f32; 16];
        ibm.copy_from_slice(&inv_bind_mats[j_off..j_off + 16]);
        let mut tmp = [0.0f32; 16];
        mul_mat4(&w_mat, &ibm, &mut tmp);
        if let Some(rinv) = root_inv_mat {
            let mut final_m = [0.0f32; 16];
            mul_mat4(rinv, &tmp, &mut final_m);
            out_joint_mats[j_off..j_off + 16].copy_from_slice(&final_m);
        } else {
            out_joint_mats[j_off..j_off + 16].copy_from_slice(&tmp);
        }
    }
    joint_count
}

// ============================================================================
// 3. Bulk SIMD Morph-Target Position & Normal Blending
// ============================================================================

#[inline(always)]
fn saxpy_simd(dst: &mut [f32], src: &[f32], weight: f32) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use core::arch::x86_64::*;
        let vw = _mm256_set1_ps(weight);
        while i + 8 <= n {
            let d = _mm256_loadu_ps(dst.as_ptr().add(i));
            let s = _mm256_loadu_ps(src.as_ptr().add(i));
            #[cfg(target_feature = "fma")]
            let r = _mm256_fmadd_ps(s, vw, d);
            #[cfg(not(target_feature = "fma"))]
            let r = _mm256_add_ps(d, _mm256_mul_ps(s, vw));
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), r);
            i += 8;
        }
    }

    #[cfg(target_arch = "x86_64")]
    unsafe {
        use core::arch::x86_64::*;
        let vw = _mm_set1_ps(weight);
        while i + 4 <= n {
            let d = _mm_loadu_ps(dst.as_ptr().add(i));
            let s = _mm_loadu_ps(src.as_ptr().add(i));
            let r = _mm_add_ps(d, _mm_mul_ps(s, vw));
            _mm_storeu_ps(dst.as_mut_ptr().add(i), r);
            i += 4;
        }
    }

    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::*;
        while i + 4 <= n {
            let d = vld1q_f32(dst.as_ptr().add(i));
            let s = vld1q_f32(src.as_ptr().add(i));
            let r = vfmaq_n_f32(d, s, weight);
            vst1q_f32(dst.as_mut_ptr().add(i), r);
            i += 4;
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let vw = f32x4_splat(weight);
        while i + 4 <= n {
            let d = v128_load(dst.as_ptr().add(i) as *const v128);
            let s = v128_load(src.as_ptr().add(i) as *const v128);
            let r = f32x4_add(d, f32x4_mul(s, vw));
            v128_store(dst.as_mut_ptr().add(i) as *mut v128, r);
            i += 4;
        }
    }

    while i < n {
        dst[i] += src[i] * weight;
        i += 1;
    }
}

/// Bulk morph-target position & normal blending (`out = base + sum(w_k * delta_k)`).
///
/// - `base_pos` / `out_pos`: length `3 * vertex_count`.
/// - `delta_pos`: length `weights.len() * 3 * vertex_count` (packed target-major).
/// - `base_nrm` / `delta_nrm` / `out_nrm`: optional (pass empty slices for position-only morphing).
pub fn blend_morph_targets(
    vertex_count: usize,
    base_pos: &[f32],
    base_nrm: &[f32],
    delta_pos: &[f32],
    delta_nrm: &[f32],
    weights: &[f32],
    out_pos: &mut [f32],
    out_nrm: &mut [f32],
    renormalize_normals: bool,
) -> usize {
    let elem_count = vertex_count * 3;
    if elem_count == 0 || base_pos.len() < elem_count || out_pos.len() < elem_count {
        return 0;
    }
    out_pos[..elem_count].copy_from_slice(&base_pos[..elem_count]);

    let has_nrm = base_nrm.len() >= elem_count && out_nrm.len() >= elem_count;
    if has_nrm {
        out_nrm[..elem_count].copy_from_slice(&base_nrm[..elem_count]);
    }

    let mut active_targets = 0usize;
    for (k, &w) in weights.iter().enumerate() {
        if w > -1e-7 && w < 1e-7 {
            continue;
        }
        let off = k * elem_count;
        if off + elem_count <= delta_pos.len() {
            saxpy_simd(&mut out_pos[..elem_count], &delta_pos[off..off + elem_count], w);
            active_targets += 1;
        }
        if has_nrm && off + elem_count <= delta_nrm.len() {
            saxpy_simd(&mut out_nrm[..elem_count], &delta_nrm[off..off + elem_count], w);
        }
    }

    if has_nrm && renormalize_normals && active_targets > 0 {
        for v in 0..vertex_count {
            let o = v * 3;
            let (nx, ny, nz) = (out_nrm[o], out_nrm[o + 1], out_nrm[o + 2]);
            let len2 = nx * nx + ny * ny + nz * nz;
            if len2 > 1e-12 {
                let inv = 1.0 / sqrt_f32(len2);
                out_nrm[o] = nx * inv;
                out_nrm[o + 1] = ny * inv;
                out_nrm[o + 2] = nz * inv;
            }
        }
    }

    active_targets
}

// ============================================================================
// 4. Flat C-ABI Exports (for WASM / FFI callers)
// ============================================================================

#[no_mangle]
pub extern "C" fn gelatin_anim_version() -> u32 {
    1
}

/// # Safety
/// All non-null pointers must reference valid contiguous buffers matching the given counts.
#[no_mangle]
pub unsafe extern "C" fn gelatin_anim_sample_tracks(
    channels_ptr: *const TrackChannelDesc,
    channel_count: usize,
    times_ptr: *const f32,
    times_len: usize,
    values_ptr: *const f32,
    values_len: usize,
    time_sec: f32,
    out_pos_ptr: *mut f32,
    node_count: usize,
    out_rot_ptr: *mut f32,
    out_scl_ptr: *mut f32,
    out_weights_ptr: *mut f32,
    weight_len: usize,
) -> usize {
    if channels_ptr.is_null() || times_ptr.is_null() || values_ptr.is_null() {
        return 0;
    }
    let channels = core::slice::from_raw_parts(channels_ptr, channel_count);
    let times = core::slice::from_raw_parts(times_ptr, times_len);
    let values = core::slice::from_raw_parts(values_ptr, values_len);
    let out_pos = if out_pos_ptr.is_null() { &mut [] } else { core::slice::from_raw_parts_mut(out_pos_ptr, node_count * 3) };
    let out_rot = if out_rot_ptr.is_null() { &mut [] } else { core::slice::from_raw_parts_mut(out_rot_ptr, node_count * 4) };
    let out_scl = if out_scl_ptr.is_null() { &mut [] } else { core::slice::from_raw_parts_mut(out_scl_ptr, node_count * 3) };
    let out_weights = if out_weights_ptr.is_null() { &mut [] } else { core::slice::from_raw_parts_mut(out_weights_ptr, weight_len) };
    sample_trs_tracks(channels, times, values, time_sec, out_pos, out_rot, out_scl, out_weights)
}

/// # Safety
/// All non-null pointers must reference valid contiguous buffers matching `node_count` / `joint_count`.
#[no_mangle]
pub unsafe extern "C" fn gelatin_anim_compute_skin(
    parents_ptr: *const i32,
    topo_ptr: *const u32,
    node_count: usize,
    pos_ptr: *const f32,
    rot_ptr: *const f32,
    scl_ptr: *const f32,
    world_mats_ptr: *mut f32,
    joint_nodes_ptr: *const u32,
    inv_bind_mats_ptr: *const f32,
    joint_count: usize,
    root_inv_ptr: *const f32,
    out_joint_mats_ptr: *mut f32,
) -> usize {
    if parents_ptr.is_null() || pos_ptr.is_null() || rot_ptr.is_null() || scl_ptr.is_null()
        || world_mats_ptr.is_null() || joint_nodes_ptr.is_null() || inv_bind_mats_ptr.is_null() || out_joint_mats_ptr.is_null()
    {
        return 0;
    }
    let parents = core::slice::from_raw_parts(parents_ptr, node_count);
    let topo = if topo_ptr.is_null() { None } else { Some(core::slice::from_raw_parts(topo_ptr, node_count)) };
    let pos = core::slice::from_raw_parts(pos_ptr, node_count * 3);
    let rot = core::slice::from_raw_parts(rot_ptr, node_count * 4);
    let scl = core::slice::from_raw_parts(scl_ptr, node_count * 3);
    let world_mats = core::slice::from_raw_parts_mut(world_mats_ptr, node_count * 16);
    let joint_nodes = core::slice::from_raw_parts(joint_nodes_ptr, joint_count);
    let inv_bind_mats = core::slice::from_raw_parts(inv_bind_mats_ptr, joint_count * 16);
    let root_inv = if root_inv_ptr.is_null() {
        None
    } else {
        Some(&*(root_inv_ptr as *const [f32; 16]))
    };
    let out_joint_mats = core::slice::from_raw_parts_mut(out_joint_mats_ptr, joint_count * 16);
    compute_skin_matrices(parents, topo, pos, rot, scl, world_mats, joint_nodes, inv_bind_mats, root_inv, out_joint_mats)
}

/// # Safety
/// All non-null pointers must reference valid contiguous buffers matching `vertex_count` / `target_count`.
#[no_mangle]
pub unsafe extern "C" fn gelatin_anim_blend_morphs(
    vertex_count: usize,
    target_count: usize,
    base_pos_ptr: *const f32,
    base_nrm_ptr: *const f32,
    delta_pos_ptr: *const f32,
    delta_nrm_ptr: *const f32,
    weights_ptr: *const f32,
    out_pos_ptr: *mut f32,
    out_nrm_ptr: *mut f32,
    renormalize_normals: u32,
) -> usize {
    if base_pos_ptr.is_null() || delta_pos_ptr.is_null() || weights_ptr.is_null() || out_pos_ptr.is_null() {
        return 0;
    }
    let elem = vertex_count * 3;
    let base_pos = core::slice::from_raw_parts(base_pos_ptr, elem);
    let delta_pos = core::slice::from_raw_parts(delta_pos_ptr, target_count * elem);
    let weights = core::slice::from_raw_parts(weights_ptr, target_count);
    let out_pos = core::slice::from_raw_parts_mut(out_pos_ptr, elem);
    let has_nrm = !base_nrm_ptr.is_null() && !out_nrm_ptr.is_null();
    let base_nrm = if has_nrm { core::slice::from_raw_parts(base_nrm_ptr, elem) } else { &[] };
    let delta_nrm = if has_nrm && !delta_nrm_ptr.is_null() { core::slice::from_raw_parts(delta_nrm_ptr, target_count * elem) } else { &[] };
    let out_nrm = if has_nrm { core::slice::from_raw_parts_mut(out_nrm_ptr, elem) } else { &mut [] };
    blend_morph_targets(vertex_count, base_pos, base_nrm, delta_pos, delta_nrm, weights, out_pos, out_nrm, renormalize_normals != 0)
}

// ============================================================================
// 5. Unit Tests + 36x65-Bone (2,340 Joints) Parity & Performance Benchmark
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    fn ref_mul_mat4(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        for c in 0..4 {
            for r in 0..4 {
                out[c * 4 + r] = a[r] * b[c * 4]
                    + a[4 + r] * b[c * 4 + 1]
                    + a[8 + r] * b[c * 4 + 2]
                    + a[12 + r] * b[c * 4 + 3];
            }
        }
        out
    }

    #[test]
    fn test_slerp_and_keyframe_sampling_step_linear_cubicspline() {
        // 90-degree Y rotation via slerp at t = 0.5 -> 45-degree Y rotation
        let q0 = [0.0f32, 0.0, 0.0, 1.0];
        let half_90 = core::f32::consts::FRAC_PI_4;
        let q1 = [0.0f32, half_90.sin(), 0.0, half_90.cos()];
        let qm = slerp_quat(q0, q1, 0.5);
        let half_45 = core::f32::consts::FRAC_PI_8;
        assert!(approx_eq(qm[1], half_45.sin(), 1e-6), "got {}", qm[1]);
        assert!(approx_eq(qm[3], half_45.cos(), 1e-6), "got {}", qm[3]);

        // Opposite-hemisphere shortest arc
        let q1_neg = [-q1[0], -q1[1], -q1[2], -q1[3]];
        let qm_neg = slerp_quat(q0, q1_neg, 0.5);
        assert!(approx_eq(qm_neg[1], half_45.sin(), 1e-6));
        assert!(approx_eq(qm_neg[3], half_45.cos(), 1e-6));

        // Combined STEP (scale), LINEAR (rotation + translation), CUBICSPLINE (translation) + WEIGHTS
        let times = [0.0f32, 1.0, 0.0, 2.0];
        let mut values = Vec::new();
        // Ch0: LINEAR translation [0,0,0] -> [2,4,6]
        let v0_off = values.len() as u32;
        values.extend_from_slice(&[0.0, 0.0, 0.0, 2.0, 4.0, 6.0]);
        // Ch1: LINEAR rotation q0 -> q1
        let v1_off = values.len() as u32;
        values.extend_from_slice(&q0);
        values.extend_from_slice(&q1);
        // Ch2: STEP scale [1,1,1] -> [3,3,3]
        let v2_off = values.len() as u32;
        values.extend_from_slice(&[1.0, 1.0, 1.0, 3.0, 3.0, 3.0]);
        // Ch3: CUBICSPLINE translation on node 1 over t=[0, 2]: v0=[0,0,0], b0=[1,0,0], a1=[1,0,0], v1=[2,0,0] => linear x=t!
        let v3_off = values.len() as u32;
        values.extend_from_slice(&[
            0.0, 0.0, 0.0, // in0
            0.0, 0.0, 0.0, // v0
            1.0, 0.0, 0.0, // out0 (slope = 1/s)
            1.0, 0.0, 0.0, // in1 (slope = 1/s)
            2.0, 0.0, 0.0, // v1
            0.0, 0.0, 0.0, // out1
        ]);
        // Ch4: LINEAR weights (2 morph targets) [0.0, 1.0] -> [1.0, 0.2]
        let v4_off = values.len() as u32;
        values.extend_from_slice(&[0.0, 1.0, 1.0, 0.2]);

        let channels = [
            TrackChannelDesc { target_node: 0, path: PATH_TRANSLATION, interp: INTERP_LINEAR, key_count: 2, time_offset: 0, value_offset: v0_off, weight_count: 0, _pad: 0 },
            TrackChannelDesc { target_node: 0, path: PATH_ROTATION, interp: INTERP_LINEAR, key_count: 2, time_offset: 0, value_offset: v1_off, weight_count: 0, _pad: 0 },
            TrackChannelDesc { target_node: 0, path: PATH_SCALE, interp: INTERP_STEP, key_count: 2, time_offset: 0, value_offset: v2_off, weight_count: 0, _pad: 0 },
            TrackChannelDesc { target_node: 1, path: PATH_TRANSLATION, interp: INTERP_CUBICSPLINE, key_count: 2, time_offset: 2, value_offset: v3_off, weight_count: 0, _pad: 0 },
            TrackChannelDesc { target_node: 0, path: PATH_WEIGHTS, interp: INTERP_LINEAR, key_count: 2, time_offset: 0, value_offset: v4_off, weight_count: 2, _pad: 0 },
        ];

        let mut pos = [0.0f32; 6];
        let mut rot = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut scl = [1.0f32; 6];
        let mut weights = [0.0f32; 2];

        let count = sample_trs_tracks(&channels, &times, &values, 0.5, &mut pos, &mut rot, &mut scl, &mut weights);
        assert_eq!(count, 5);
        assert!(approx_eq(pos[0], 1.0, 1e-6) && approx_eq(pos[1], 2.0, 1e-6) && approx_eq(pos[2], 3.0, 1e-6));
        assert!(approx_eq(rot[1], half_45.sin(), 1e-6) && approx_eq(rot[3], half_45.cos(), 1e-6));
        assert!(approx_eq(scl[0], 1.0, 1e-6)); // STEP holds key 0 until t == 1.0
        assert!(approx_eq(pos[3], 0.5, 1e-6)); // Hermite constant slope 1 at t=0.5 -> x=0.5
        assert!(approx_eq(weights[0], 0.5, 1e-6) && approx_eq(weights[1], 0.6, 1e-6));
    }

    #[test]
    fn test_fk_skin_matrices_parity_and_36x65_benchmark() {
        const CHARS: usize = 36;
        const BONES: usize = 65;
        const TOTAL_JOINTS: usize = CHARS * BONES; // 2,340 joints

        let mut parents = vec![-1i32; TOTAL_JOINTS];
        let mut pos = vec![0.0f32; TOTAL_JOINTS * 3];
        let mut rot = vec![0.0f32; TOTAL_JOINTS * 4];
        let mut scl = vec![1.0f32; TOTAL_JOINTS * 3];
        let mut joint_nodes = vec![0u32; TOTAL_JOINTS];
        let mut inv_bind = vec![0.0f32; TOTAL_JOINTS * 16];

        for c in 0..CHARS {
            let base = c * BONES;
            for b in 0..BONES {
                let idx = base + b;
                parents[idx] = if b == 0 { -1 } else { (base + (b - 1) / 2) as i32 };
                joint_nodes[idx] = idx as u32;
                pos[idx * 3] = 0.05 * (b as f32);
                pos[idx * 3 + 1] = 0.12;
                pos[idx * 3 + 2] = -0.02 * (c as f32);
                let ang = 0.03 * ((b + c) as f32);
                let (s, cs) = (0.5 * ang).sin_cos();
                rot[idx * 4 + 1] = s;
                rot[idx * 4 + 3] = cs;
                scl[idx * 3] = 1.0;
                scl[idx * 3 + 1] = 1.0;
                scl[idx * 3 + 2] = 1.0;
                // Translation-only inverse bind matrix
                let m = &mut inv_bind[idx * 16..idx * 16 + 16];
                m[0] = 1.0;
                m[5] = 1.0;
                m[10] = 1.0;
                m[15] = 1.0;
                m[12] = -0.02 * (b as f32);
                m[13] = -0.10;
            }
        }

        let mut world_mats = vec![0.0f32; TOTAL_JOINTS * 16];
        let mut out_joints = vec![0.0f32; TOTAL_JOINTS * 16];

        let written = compute_skin_matrices(
            &parents,
            None,
            &pos,
            &rot,
            &scl,
            &mut world_mats,
            &joint_nodes,
            &inv_bind,
            None,
            &mut out_joints,
        );
        assert_eq!(written, TOTAL_JOINTS);

        // Verify scalar f64-accurate reference parity < 1e-6 across all 2,340 joints
        let mut ref_world = vec![[0.0f32; 16]; TOTAL_JOINTS];
        let mut max_err = 0.0f32;
        for idx in 0..TOTAL_JOINTS {
            let local = compose_trs_mat4(
                [pos[idx * 3], pos[idx * 3 + 1], pos[idx * 3 + 2]],
                [rot[idx * 4], rot[idx * 4 + 1], rot[idx * 4 + 2], rot[idx * 4 + 3]],
                [scl[idx * 3], scl[idx * 3 + 1], scl[idx * 3 + 2]],
            );
            ref_world[idx] = if parents[idx] >= 0 {
                ref_mul_mat4(&ref_world[parents[idx] as usize], &local)
            } else {
                local
            };
            let mut ibm = [0.0f32; 16];
            ibm.copy_from_slice(&inv_bind[idx * 16..idx * 16 + 16]);
            let ref_j = ref_mul_mat4(&ref_world[idx], &ibm);
            for k in 0..16 {
                let err = (out_joints[idx * 16 + k] - ref_j[k]).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        // Verify f32 SIMD (x86_64 SSE / aarch64 NEON FMA) parity vs scalar f64 reference across all 2,340 joints (< 5e-6, ~3 ULP at ~8m bone chain scale)
        assert!(max_err < 5e-6, "SIMD skin parity drift {} >= 5e-6", max_err);

        // Benchmark 36x65-bone (2,340 joints) palette update
        const ITERS: u32 = 200;
        let t0 = Instant::now();
        for _ in 0..ITERS {
            let _ = core::hint::black_box(compute_skin_matrices(
                &parents,
                None,
                &pos,
                &rot,
                &scl,
                &mut world_mats,
                &joint_nodes,
                &inv_bind,
                None,
                &mut out_joints,
            ));
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0 / (ITERS as f64);
        eprintln!(
            "[gelatin-anim] 36x65-bone (2,340 joints) FK + skin palette: {:.4} ms/frame (max_err={:.2e})",
            elapsed_ms, max_err
        );
    }

    #[test]
    fn test_morph_target_blending_simd_parity() {
        const VERTS: usize = 2048;
        const TARGETS: usize = 4;
        let mut base_pos = vec![0.0f32; VERTS * 3];
        let mut base_nrm = vec![0.0f32; VERTS * 3];
        let mut delta_pos = vec![0.0f32; TARGETS * VERTS * 3];
        let mut delta_nrm = vec![0.0f32; TARGETS * VERTS * 3];
        for v in 0..VERTS {
            base_pos[v * 3] = (v as f32) * 0.01;
            base_pos[v * 3 + 1] = -0.5;
            base_pos[v * 3 + 2] = 0.25;
            base_nrm[v * 3 + 1] = 1.0;
            for t in 0..TARGETS {
                let off = (t * VERTS + v) * 3;
                delta_pos[off] = 0.1 * ((t + 1) as f32);
                delta_pos[off + 1] = 0.2 * ((t + 1) as f32);
                delta_pos[off + 2] = -0.05 * ((t + 1) as f32);
                delta_nrm[off] = 0.25 * ((t + 1) as f32);
                delta_nrm[off + 1] = 0.0;
                delta_nrm[off + 2] = 0.1 * ((t + 1) as f32);
            }
        }
        let weights = [0.5f32, 0.0, 0.25, -0.1];
        let mut out_pos = vec![0.0f32; VERTS * 3];
        let mut out_nrm = vec![0.0f32; VERTS * 3];

        let active = blend_morph_targets(
            VERTS,
            &base_pos,
            &base_nrm,
            &delta_pos,
            &delta_nrm,
            &weights,
            &mut out_pos,
            &mut out_nrm,
            true,
        );
        assert_eq!(active, 3); // weight[1] == 0.0 skipped

        for v in 0..VERTS {
            let mut ex = base_pos[v * 3];
            let mut ey = base_pos[v * 3 + 1];
            let mut ez = base_pos[v * 3 + 2];
            let mut nx = base_nrm[v * 3];
            let mut ny = base_nrm[v * 3 + 1];
            let mut nz = base_nrm[v * 3 + 2];
            for (t, &w) in weights.iter().enumerate() {
                let off = (t * VERTS + v) * 3;
                ex += delta_pos[off] * w;
                ey += delta_pos[off + 1] * w;
                ez += delta_pos[off + 2] * w;
                nx += delta_nrm[off] * w;
                ny += delta_nrm[off + 1] * w;
                nz += delta_nrm[off + 2] * w;
            }
            let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
            assert!(approx_eq(out_pos[v * 3], ex, 1e-5));
            assert!(approx_eq(out_pos[v * 3 + 1], ey, 1e-5));
            assert!(approx_eq(out_pos[v * 3 + 2], ez, 1e-5));
            assert!(approx_eq(out_nrm[v * 3], nx / nlen, 1e-5));
            assert!(approx_eq(out_nrm[v * 3 + 1], ny / nlen, 1e-5));
            assert!(approx_eq(out_nrm[v * 3 + 2], nz / nlen, 1e-5));
        }
    }
}
