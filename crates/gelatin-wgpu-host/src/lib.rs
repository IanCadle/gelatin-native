//! `@gelatin/native` — Zero-drift native `wgpu 31.0.1` + `winit 0.30` host sharing canonical
//! Gelatin WGSL shaders (`extracted from ../Gelatin/src/gpu/`) and SIMD Rust kernels
//! (`gelatin-abi`, `gelatin-xform`, `gelatin-anim`, real `rapier3d 0.36.1`, and native `gelatin-native-*`).

pub mod dlss_ngx;
pub mod host;
pub mod kernels;
pub mod oidn;
pub mod physics;
pub mod pipelines;
pub mod scenes;
pub mod upscaler;

#[allow(dead_code)]
pub mod shaders {
    include!("../generated/shaders.rs");
}

/// Validate all standalone extracted Gelatin WGSL shaders purely on CPU via `naga 31.0.1`.
pub fn validate_all_extracted_shaders_cpu() -> Result<usize, Vec<(String, String)>> {
    let mut errors = Vec::new();
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    for &(name, src) in shaders::STANDALONE_SHADERS {
        match naga::front::wgsl::parse_str(src) {
            Ok(module) => {
                if let Err(e) = validator.validate(&module) {
                    errors.push((name.to_string(), format!("validate error: {e}")));
                }
            }
            Err(e) => {
                errors.push((name.to_string(), format!("parse error: {}", e.emit_to_string(src))));
            }
        }
    }
    if errors.is_empty() {
        Ok(shaders::STANDALONE_SHADERS.len())
    } else {
        Err(errors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::write_rgba8_png;
    use crate::kernels::{build_native_meshlet_dag_full, NativeKernelLib, GELATIN_ABI_VERSION};
    use crate::physics::{BodyKind, ColliderDesc, ColliderShape, PhysicsWorldBridge, RigidBodyDesc};
    use crate::pipelines::{verify_pipeline_shader_contracts_cpu, PercentileStats};
    use crate::scenes::{
        build_bench_scene, measure_furnace_energy_diff, BenchScene, FrameUniformsGpu, LightGpu,
        MaterialGpu, RenderInstanceGpu, SkinMetaGpu, FRAME_UNIFORM_GPU_BYTES,
    };

    #[test]
    fn test_all_extracted_gelatin_wgsl_shaders_and_pipeline_contracts_in_naga_cpu() {
        assert_eq!(std::mem::size_of::<FrameUniformsGpu>(), FRAME_UNIFORM_GPU_BYTES);
        assert_eq!(FRAME_UNIFORM_GPU_BYTES, shaders::FRAME_UNIFORM_BYTES + 128);
        assert_eq!(std::mem::size_of::<MaterialGpu>(), shaders::MATERIAL_GPU_BYTES);
        assert_eq!(std::mem::size_of::<RenderInstanceGpu>(), 64);
        assert_eq!(std::mem::size_of::<LightGpu>(), 64);
        assert_eq!(std::mem::size_of::<SkinMetaGpu>(), shaders::SKIN_META_BYTES);
        assert_eq!(std::mem::size_of::<scenes::VisUniformsGpu>(), 80);

        let count = validate_all_extracted_shaders_cpu().expect("canonical WGSL validation failed");
        assert!(count >= 49, "expected >=49 standalone WGSL modules, got {count}");
        let verified = verify_pipeline_shader_contracts_cpu().expect("pipeline shader contract mismatch");
        assert_eq!(verified, 11);
        eprintln!(
            "[gelatin-wgpu-host] Validated {count}/{count} canonical Gelatin WGSL shaders + {verified}/11 pipeline contracts via naga 31.0.1 (CPU-only)"
        );
    }

    #[test]
    fn test_all_four_bench_scenes_build_with_clod_slab_and_anim_xform_rapier3d() {
        for scene in [
            BenchScene::Furnace,
            BenchScene::Lights256,
            BenchScene::Clod,
            BenchScene::Anim36,
        ] {
            let mut built = build_bench_scene(scene);
            assert_eq!(built.frame_uniforms.len(), FRAME_UNIFORM_GPU_BYTES);
            assert!(!built.vertices.is_empty());
            assert!(!built.indices.is_empty());
            assert!(!built.instances.is_empty());
            if scene == BenchScene::Lights256 {
                assert_eq!(built.lights.len(), 256);
                assert!(built.lights.iter().all(|l| l.spot_extra[3] >= 0.5));
            }
            if scene == BenchScene::Clod {
                if let Some(slab) = &built.clod_slab {
                    assert!(slab.virtual_triangle_count >= 100_000_000, "expected >=100M virtual tris, got {}", slab.virtual_triangle_count);
                    assert!(slab.meshlet_count > 0);
                    eprintln!("[gelatin-wgpu-host] CLOD VisBuffer slab: {}", built.notes);
                }
            }
            if scene == BenchScene::Anim36 {
                assert_eq!(built.joint_matrices.len(), 36 * 65 * 16);
                assert_eq!(built.xform_world_mats.len(), 36 * 65 * 16);
                assert_eq!(built.crate_instances.len(), 16);
                let sim = built.anim_sim.as_mut().expect("anim36 should carry Anim36Simulation");
                // Step 60 locked 60Hz physics frames so crates drop onto ground slab and collide!
                let mut max_contacts = 0usize;
                for f in 0..60 {
                    let (_, contacts) = sim.step_frame((f as f32) / 60.0, 1.0 / 60.0);
                    max_contacts = max_contacts.max(contacts);
                }
                assert!(max_contacts > 0, "expected active rapier3d ground/crate contacts after 1s drop");
                assert!(sim.joint_matrices.iter().all(|v| v.is_finite()));
            }
        }
    }

    #[test]
    fn test_real_rapier3d_rigid_body_collision_and_png_percentile_helpers_cpu() {
        let mut world = PhysicsWorldBridge::new([0.0, -9.81, 0.0]);
        world.add_ground_slab(20.0, 0.0);
        let ball = world.add_body(
            RigidBodyDesc {
                kind: BodyKind::Dynamic,
                position: [0.0, 2.0, 0.0],
                mass: 1.5,
                ..Default::default()
            },
            Some(ColliderDesc {
                shape: ColliderShape::Ball { radius: 0.5 },
                restitution: 0.4,
                friction: 0.5,
            }),
        );
        let mut saw_contact = false;
        for _ in 0..90 {
            let st = world.step_fixed(1.0 / 60.0);
            if st.contact_pairs > 0 {
                saw_contact = true;
            }
        }
        let pos = world.body_position(ball).unwrap();
        assert!(saw_contact, "rapier3d ball should register real contact with ground slab");
        assert!(pos[1] >= 0.45 && pos[1] < 1.5, "expected ball resting/bouncing near y=0.5, got {}", pos[1]);

        // Verify furnace energy diff & percentile math
        let uniform_gray = vec![128u8; 16 * 16 * 4];
        assert!(measure_furnace_energy_diff(&uniform_gray, 16, 16) <= 1e-6);
        let ps = PercentileStats::compute(&[1.0, 2.0, 3.0, 4.0, 10.0]);
        assert_eq!(ps.median_ms, 3.0);
        assert!(ps.p95_ms >= ps.median_ms && ps.p99_ms >= ps.p95_ms);

        // Verify PNG write + decode roundtrip in temp dir (pure CPU)
        let tmp_png = std::env::temp_dir().join("gelatin_native_cpu_test.png");
        let rgba: Vec<u8> = (0..(16 * 16 * 4)).map(|i| (i & 0xff) as u8).collect();
        write_rgba8_png(&tmp_png, 16, 16, &rgba).expect("write_rgba8_png failed");
        let decoder = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(&tmp_png).unwrap()));
        let mut reader = decoder.read_info().unwrap();
        let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).unwrap();
        assert_eq!((info.width, info.height), (16, 16));
        assert_eq!(&buf[..rgba.len()], &rgba[..]);
        let _ = std::fs::remove_file(&tmp_png);
    }

    #[test]
    fn test_native_gelatin_cdylib_kernels_load_when_built() {
        assert_eq!(GELATIN_ABI_VERSION, 7);
        if let Some(meshlet_path) = NativeKernelLib::find_kernel("meshlet") {
            let lib = NativeKernelLib::open(&meshlet_path).expect("failed to load gelatin_native_meshlet");
            assert_eq!(lib.abi_version().unwrap(), GELATIN_ABI_VERSION);
            let (verts, indices) = scenes::make_uv_sphere(1.0, 24, 16);
            let pos: Vec<f32> = verts.iter().flat_map(|v| v.position).collect();
            let nrm: Vec<f32> = verts.iter().flat_map(|v| v.normal).collect();
            let uv: Vec<f32> = verts.iter().flat_map(|v| v.uv).collect();
            let full = build_native_meshlet_dag_full(&lib, &pos, &nrm, &uv, &indices)
                .expect("build_native_meshlet_dag_full failed");
            assert!(full.summary.meshlet_count > 0);
            assert!(!full.quant_verts.is_empty());
            assert!(!full.descriptors.is_empty());
        }
        if let Some(bvh_path) = NativeKernelLib::find_kernel("bvh") {
            let lib = NativeKernelLib::open(&bvh_path).expect("failed to load gelatin_native_bvh");
            assert_eq!(lib.abi_version().unwrap(), GELATIN_ABI_VERSION);
        }
    }

    #[test]
    fn test_clod_visbuf_front_facing_projection_furnace_probes_and_backends_cpu() {
        use crate::host::parse_backend;

        // 1. Backend parser contract
        assert_eq!(parse_backend("auto").unwrap(), None);
        assert_eq!(parse_backend("vulkan").unwrap(), Some(wgpu::Backends::VULKAN));
        assert_eq!(parse_backend("dx12").unwrap(), Some(wgpu::Backends::DX12));
        assert_eq!(parse_backend("d3d12").unwrap(), Some(wgpu::Backends::DX12));
        assert!(parse_backend("bogus").is_err());

        // 2. make_uv_sphere outward CCW winding check
        let (verts, idx) = scenes::make_uv_sphere(1.0, 16, 12);
        let mut checked_tris = 0usize;
        for tri in idx.chunks_exact(3) {
            let p0 = verts[tri[0] as usize].position;
            let p1 = verts[tri[1] as usize].position;
            let p2 = verts[tri[2] as usize].position;
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let cx = e1[1] * e2[2] - e1[2] * e2[1];
            let cy = e1[2] * e2[0] - e1[0] * e2[2];
            let cz = e1[0] * e2[1] - e1[1] * e2[0];
            let area2 = (cx * cx + cy * cy + cz * cz).sqrt();
            if area2 < 1e-6 { continue; }
            let mx = (p0[0] + p1[0] + p2[0]) / 3.0;
            let my = (p0[1] + p1[1] + p2[1]) / 3.0;
            let mz = (p0[2] + p1[2] + p2[2]) / 3.0;
            assert!(cx * mx + cy * my + cz * mz > 0.0, "sphere triangle has inward CW winding");
            checked_tris += 1;
        }
        assert!(checked_tris > 200);

        // 3. Furnace scene contract: uniform HDRI active + center hero sphere + real probe sensitivity
        let furnace = build_bench_scene(BenchScene::Furnace);
        assert_eq!(furnace.frame.hdri_params, [1.0, 0.0, 0.0, 2.0]);
        assert_eq!(furnace.instances.len(), 15);
        let hero = furnace.instances.last().unwrap();
        assert_eq!([hero.m0[3], hero.m1[3], hero.m2[3]], [0.0, 0.0, 0.0]);
        let mut fake = vec![188u8; 64 * 64 * 4];
        assert!(measure_furnace_energy_diff(&fake, 64, 64) <= 1e-5);
        // Darkening the center hero sphere must immediately trip measure_furnace_energy_diff!
        let ci = ((32 * 64 + 32) * 4) as usize;
        fake[ci] = 100; fake[ci + 1] = 100; fake[ci + 2] = 100;
        assert!(measure_furnace_energy_diff(&fake, 64, 64) > 80.0);

        // 4. Pure-CPU simulation of VISBUF_RASTER_WGSL verifying thousands of front-facing CLOD tris land on-screen!
        let clod = build_bench_scene(BenchScene::Clod);
        if let Some(slab) = &clod.clod_slab {
            let vp = clod.frame.view_proj;
            let u = slab.vis_uniforms;
            let mut visible_ccw_tris = 0usize;
            for &[inst_idx, m_idx] in &slab.vis_list {
                let inst_w = (u.dyn_off[0] + inst_idx * 24) as usize;
                let desc_w = (u.geom_off[3] + m_idx * 20) as usize;
                let v_off = slab.geom_slab[desc_w + 14];
                let t_off = slab.geom_slab[desc_w + 15];
                let packed_cnt = slab.geom_slab[desc_w + 16];
                let tri_cnt = (packed_cnt >> 8) & 0xff;
                assert!(tri_cnt <= 124, "tri_cnt {tri_cnt} exceeds 124 (draw 0..372)");
                let a_idx = slab.dyn_slab[inst_w + 23];
                let bo = (u.dyn_off[2] + a_idx * 48 + 8) as usize;
                let bmin = [
                    f32::from_bits(slab.dyn_slab[bo]),
                    f32::from_bits(slab.dyn_slab[bo + 1]),
                    f32::from_bits(slab.dyn_slab[bo + 2]),
                ];
                let sc = f32::from_bits(slab.dyn_slab[bo + 3]) / 65535.0;
                let tx = f32::from_bits(slab.dyn_slab[inst_w + 3]);
                let ty = f32::from_bits(slab.dyn_slab[inst_w + 7]);
                let tz = f32::from_bits(slab.dyn_slab[inst_w + 11]);
                let proj = |lv: u32| -> ([f32; 3], f32) {
                    let gv = slab.geom_slab[(u.geom_off[1] + v_off + lv) as usize];
                    let qo = (u.geom_off[0] + gv * 4) as usize;
                    let w0 = slab.geom_slab[qo];
                    let w1 = slab.geom_slab[qo + 1];
                    let wx = bmin[0] + ((w0 & 0xffff) as f32) * sc + tx;
                    let wy = bmin[1] + ((w0 >> 16) as f32) * sc + ty;
                    let wz = bmin[2] + ((w1 & 0xffff) as f32) * sc + tz;
                    let cx = vp[0] * wx + vp[4] * wy + vp[8] * wz + vp[12];
                    let cy = vp[1] * wx + vp[5] * wy + vp[9] * wz + vp[13];
                    let cz = vp[2] * wx + vp[6] * wy + vp[10] * wz + vp[14];
                    let cw = vp[3] * wx + vp[7] * wy + vp[11] * wz + vp[15];
                    ([cx / cw, cy / cw, cz / cw], cw)
                };
                for ti in 0..tri_cnt {
                    let pt = slab.geom_slab[(u.geom_off[2] + t_off + ti) as usize];
                    let (n0, w0) = proj(pt & 0xff);
                    let (n1, w1) = proj((pt >> 8) & 0xff);
                    let (n2, w2) = proj((pt >> 16) & 0xff);
                    if w0 > 0.0 && w1 > 0.0 && w2 > 0.0 && n0[2] > 0.0 && n0[2] <= 1.0 {
                        let cross2d = (n1[0] - n0[0]) * (n2[1] - n0[1]) - (n1[1] - n0[1]) * (n2[0] - n0[0]);
                        let in_xy = n0[0].abs() <= 1.0 && n0[1].abs() <= 1.0;
                        if cross2d > 0.0 && in_xy {
                            visible_ccw_tris += 1;
                        }
                    }
                }
            }
            eprintln!("[gelatin-wgpu-host] CLOD CPU raster check: {visible_ccw_tris} front-facing CCW in-frustum triangles");
            assert!(visible_ccw_tris >= 10_000, "expected >=10,000 visible front-facing CLOD tris, got {visible_ccw_tris}");
        }
    }

    #[test]
    fn test_wave3_wave4_upscaler_dlss_oidn_and_mit_license_hygiene() {
        use crate::dlss_ngx::DlssNgxRuntime;
        use crate::oidn::OidnStillDenoiser;
        use crate::upscaler::{
            default_active_upscaler, probe_available_upscalers, NativeUpscalerKind, UpscalerConfig,
            UpscalerSyncMode,
        };

        // 1. Motion-vector scaling matches Gelatin `rt.mvv` (`prevUv - curUv`) -> pixel offsets
        let cfg = UpscalerConfig {
            render_width: 960,
            render_height: 540,
            display_width: 1920,
            display_height: 1080,
            hdr: true,
            reactive_mask: true,
        };
        assert_eq!(cfg.motion_vector_scale(), [960.0, 540.0]);

        // 2. Pure-WGSL TAAU baseline is always probed; sync modes match verified wgpu-hal 31.0.1 contracts
        let vk_avail = probe_available_upscalers(wgpu::Backend::Vulkan);
        assert!(vk_avail.contains(&NativeUpscalerKind::TaauWgsl));
        assert_eq!(DlssNgxRuntime::sync_mode_for_backend(wgpu::Backend::Vulkan), UpscalerSyncMode::Inline);
        assert_eq!(DlssNgxRuntime::sync_mode_for_backend(wgpu::Backend::Dx12), UpscalerSyncMode::SplitSubmit);

        let (_active, sync) = default_active_upscaler(wgpu::Backend::Vulkan);
        assert_eq!(sync, UpscalerSyncMode::Inline);

        // 3. When proprietary DLLs are not supplied by the user, DLSS-NGX & OIDN degrade cleanly
        if !DlssNgxRuntime::is_dll_present() {
            assert!(DlssNgxRuntime::try_load(wgpu::Backend::Vulkan, cfg).is_err());
        }
        if !OidnStillDenoiser::is_available() {
            assert!(OidnStillDenoiser::try_load().is_err());
        }

        // 4. Strict MIT license hygiene: 0 proprietary DLLs/SDKs vendored anywhere in repo!
        let repo_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let forbidden = [
            "nvngx_dlss.dll",
            "libnvidia-ngx-dlss.so",
            "dxil.dll",
            "OpenImageDenoise.dll",
            "sl.interposer.dll",
        ];
        fn scan_dir(dir: &std::path::Path, forbidden: &[&str]) {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for ent in entries.flatten() {
                    let p = ent.path();
                    let name = ent.file_name();
                    let name_s = name.to_string_lossy();
                    if name_s == "target" || name_s == ".git" {
                        continue;
                    }
                    if p.is_dir() {
                        scan_dir(&p, forbidden);
                    } else {
                        for bad in forbidden {
                            assert!(
                                !name_s.eq_ignore_ascii_case(bad),
                                "MIT hygiene violation: proprietary binary '{}' must never be vendored!",
                                p.display()
                            );
                        }
                    }
                }
            }
        }
        scan_dir(&repo_root, &forbidden);
    }
}
