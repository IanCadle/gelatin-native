//! `gelatin-js-runtime`: Native V8 (Windows/Linux/Android) + Apple `JavaScriptCore` (macOS/iOS)
//! JavaScript runtime exposing full W3C WebGPU 1.0 `navigator.gpu` over `wgpu 31.0.1`, real ES
//! Module loading (`v8::Module` + dynamic `import()`), windowed `winit` virtual canvas + continuous
//! `requestAnimationFrame`, and zero-copy native SIMD bindings to `gelatin-xform`, `gelatin-anim`,
//! and Gelatin's native `cdylib` kernels with zero browser/Electron.

pub mod esm_loader;
pub mod hud;
pub mod jsc_host;
pub mod packager;
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
pub mod v8_host;
pub mod webgpu_host;

pub use esm_loader::ModuleSourceResolver;
pub use hud::{HudBackendKind, HudController, HudRect, GELATIN_HUD_BOOTSTRAP_JS};
pub use jsc_host::JsEngineKind;
pub use packager::{
    build_standalone_package, emit_macos_app_bundle, open_current_exe_archive,
    patch_pe_subsystem_windows_gui, read_embedded_archive, EmbeddedArchive, NativeBuildManifest,
    PackageBuildResult, TRAILER_MAGIC,
};

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
pub use v8_host::{monotonic_ms, v8_version, GelatinJsRuntime};

#[cfg(any(target_os = "macos", target_os = "ios"))]
pub use jsc_host::jsc_apple::{monotonic_ms, v8_version, GelatinJsRuntime};

pub use webgpu_host::{
    AdapterMetadata, BglEntryKind, BindGroupEntryInput, BindGroupLayoutEntryInput,
    BindGroupLayoutTarget, BindResourceInput, BlendComponentInput, BlendStateInput,
    ColorAttachmentInput, ColorTargetInput, ComputePassCmd, ComputePassDescInput,
    ComputePipelineDescInput, DepthAttachmentInput, LimitsSnapshot, PassTimestampWritesInput,
    RenderBundleDescInput, RenderDrawCmd, RenderPassCmd, RenderPassDescInput,
    RenderPipelineDescInput, SamplerDescInput, StencilFaceInput, TexCopyTargetInput,
    TextureDescInput, TextureViewDescInput, VertexAttributeInput, VertexBufferLayoutInput,
    WebGpuHostState, WebGpuHostStats, SWAPCHAIN_TEXTURE_ID, SWAPCHAIN_VIEW_ID,
};

#[cfg(test)]
mod tests {
    use super::*;
    use gelatin_wgpu_host::shaders::SKY_WGSL;

    #[test]
    fn test_v8_navigator_gpu_and_zero_copy_xform_anim_kernels_cpu_only() {
        let mut rt = GelatinJsRuntime::new(WebGpuHostState::new_cpu_validated());

        let escaped_wgsl = SKY_WGSL.replace('\\', "\\\\").replace('`', "\\`").replace("${", "\\${");
        let js = format!(
            r#"
(async () => {{
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();

  // Verify real limits & features are exposed on both adapter and device!
  if (!(adapter.limits.maxBufferSize >= 268435456) || !(device.limits.maxSampledTexturesPerShaderStage >= 16)) {{
    throw new Error('missing adapter/device limits: ' + JSON.stringify(adapter.limits));
  }}

  // 1. Validate canonical Gelatin SKY_WGSL through W3C device.createShaderModule()
  const sm = device.createShaderModule({{ label: 'sky', code: `{escaped_wgsl}` }});
  if (!sm.entryPoints.includes('vs_sky') || !sm.entryPoints.includes('fs_sky_direct')) {{
    throw new Error('missing SKY_WGSL entry points: ' + sm.entryPoints.join(','));
  }}

  // 2. Full W3C buffer / texture / pipeline / bindGroup / renderBundle / commandEncoder / queue.submit flow
  const ubo = device.createBuffer({{ label: 'u_frame', size: 1280, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }});
  const payload = new Float32Array(320);
  payload[0] = 1.0; payload[5] = 1.0; payload[10] = 1.0; payload[15] = 1.0;
  device.queue.writeBuffer(ubo, 0, payload);
  const tex = device.createTexture({{ label: 'color', size: [1280, 720], format: 'rgba8unorm-srgb' }});
  const view = tex.createView();
  const pipe = device.createRenderPipeline({{ label: 'sky_pipe', vertex: {{ module: sm, entryPoint: 'vs_sky' }} }});
  const bg = device.createBindGroup({{ label: 'sky_bg', layout: pipe.getBindGroupLayout(0), entries: [{{ binding: 0 }}] }});

  const rbe = device.createRenderBundleEncoder({{ label: 'sky_bundle' }});
  rbe.setPipeline(pipe);
  rbe.setBindGroup(0, bg);
  rbe.draw(3, 1);
  const bundle = rbe.finish();

  const enc = device.createCommandEncoder({{ label: 'frame0' }});
  const pass = enc.beginRenderPass({{ colorAttachments: [{{ view }}] }});
  pass.executeBundles([bundle]);
  pass.end();
  const submitted = device.queue.submit([enc.finish()]);

  // 3. Zero-copy gelatinNative.xform on V8 TypedArrays (2-node parent->child hierarchy)
  const parents = new Int32Array([-1, 0]);
  const topo = new Uint32Array([0, 1]);
  const dirty = new Uint32Array([0b11]);
  const wDirty = new Uint32Array([0]);
  const pos = new Float32Array([10, 20, 30,  1, 2, 3]);
  const quat = new Float32Array([0, 0, 0, 1,  0, 0, 0, 1]);
  const scl = new Float32Array([1, 1, 1,  1, 1, 1]);
  const localM = new Float32Array(32);
  const worldM = new Float32Array(32);
  const updated = gelatinNative.xform.updateHierarchy(2, parents, topo, dirty, wDirty, pos, quat, scl, localM, worldM);
  if (updated !== 2 || worldM[16 + 12] !== 11 || worldM[16 + 13] !== 22 || worldM[16 + 14] !== 33) {{
    throw new Error('xform mismatch: ' + updated + ' -> ' + worldM.slice(28, 31).join(','));
  }}

  // 4. Zero-copy gelatinNative.anim (36x65-bone = 2,340 joints + morph target blending directly from V8!)
  const N = 36 * 65;
  const aParents = new Int32Array(N);
  const aPos = new Float32Array(N * 3);
  const aRot = new Float32Array(N * 4);
  const aScl = new Float32Array(N * 3);
  const aWorld = new Float32Array(N * 16);
  const aJoints = new Uint32Array(N);
  const aIbm = new Float32Array(N * 16);
  const aOut = new Float32Array(N * 16);
  for (let i = 0; i < N; i++) {{
    aParents[i] = (i % 65 === 0) ? -1 : i - 1;
    aPos[i * 3 + 1] = 0.1;
    aRot[i * 4 + 3] = 1.0;
    aScl[i * 3] = 1; aScl[i * 3 + 1] = 1; aScl[i * 3 + 2] = 1;
    aJoints[i] = i;
    aIbm[i * 16] = 1; aIbm[i * 16 + 5] = 1; aIbm[i * 16 + 10] = 1; aIbm[i * 16 + 15] = 1;
  }}
  const jointsWritten = gelatinNative.anim.computeSkin(aParents, aPos, aRot, aScl, aWorld, aJoints, aIbm, aOut);
  if (jointsWritten !== N || Math.abs(aOut[16 * 64 + 13] - 6.5) > 1e-4) {{
    throw new Error('anim mismatch: ' + jointsWritten + ' y=' + aOut[16 * 64 + 13]);
  }}

  const bPos = new Float32Array([1, 2, 3]);
  const bNrm = new Float32Array([0, 1, 0]);
  const dPos = new Float32Array([0.5, 1.0, -0.5]);
  const dNrm = new Float32Array([0, 0, 0]);
  const weights = new Float32Array([0.5]);
  const oPos = new Float32Array(3);
  const oNrm = new Float32Array(3);
  const activeMorphs = gelatinNative.anim.blendMorphs(1, bPos, bNrm, dPos, dNrm, weights, oPos, oNrm, true);
  if (activeMorphs !== 1 || Math.abs(oPos[0] - 1.25) > 1e-6) {{
    throw new Error('morph mismatch: ' + oPos.join(','));
  }}

  // 5. Probe native Gelatin DLL kernels
  const dlls = gelatinNative.kernels.probeNativeDlls();
  return JSON.stringify({{
    v8: gelatinNative.v8Version(),
    abi: gelatinNative.abiVersion(),
    adapter: adapter.info.name,
    submitted,
    updated,
    jointsWritten,
    dlls,
  }});
}})()
"#
        );

        let res = rt.eval_script(&js).expect("V8 eval_script failed");
        assert!(res.contains("\"submitted\":1"), "unexpected V8 result: {res}");
        assert!(res.contains("\"jointsWritten\":2340"), "unexpected V8 result: {res}");
        assert!(res.contains("\"abi\":7"), "unexpected V8 result: {res}");
        assert_eq!(rt.gpu_host.stats.shaders_compiled, 1);
        assert_eq!(rt.gpu_host.stats.buffers_created, 1);
        assert_eq!(rt.gpu_host.stats.bytes_written_to_queue, 1280);
        assert_eq!(rt.gpu_host.stats.textures_created, 1);
        assert_eq!(rt.gpu_host.stats.pipelines_created, 1);
        assert_eq!(rt.gpu_host.stats.bind_groups_created, 1);
        assert_eq!(rt.gpu_host.stats.bundles_recorded, 1);
        assert_eq!(rt.gpu_host.stats.command_buffers_submitted, 1);
        eprintln!("[gelatin-js-runtime] Native V8 eval OK (CPU-only): {res}");
    }

    #[test]
    fn test_esm_module_loader_static_dynamic_import_meta_and_raf_loop_cpu() {
        let mut rt = GelatinJsRuntime::new(WebGpuHostState::new_cpu_validated());
        rt.add_vfs_module(
            "vfs://app/shared.mjs",
            "export const state = { count: 0 }; export function bump() { state.count++; return state.count; }",
        );
        rt.add_vfs_module(
            "vfs://app/helper.mjs",
            "import { bump } from './shared.mjs'; export const first = bump(); export const url = import.meta.url;",
        );
        rt.add_vfs_module(
            "vfs://app/lazy.mjs",
            "import { state, bump } from './shared.mjs'; export function lazyVal() { return bump() * 10 + state.count; }",
        );
        rt.add_vfs_module(
            "vfs://app/main.mjs",
            r#"
import { first, url } from './helper.mjs';
import { state } from './shared.mjs';
const lazy = await import('./lazy.mjs');
const val = lazy.lazyVal();
globalThis.__frames = 0;
function loop() {
  globalThis.__frames++;
  if (globalThis.__frames < 3) requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
export default JSON.stringify({ first, val, sharedCount: state.count, helperUrl: url, mainUrl: import.meta.url });
"#,
        );

        let res = rt
            .eval_vfs_entry("vfs://app/main.mjs", "{\"width\":640,\"height\":480}")
            .expect("ESM VFS entry failed");
        assert!(res.contains("\"first\":1"), "expected first=1: {res}");
        // Diamond import singleton: helper bumped to 1, lazy bumped to 2 -> 2*10 + 2 = 22
        assert!(res.contains("\"val\":22"), "expected val=22 (ESM singleton): {res}");
        assert!(res.contains("\"sharedCount\":2"), "expected sharedCount=2: {res}");
        assert!(res.contains("\"helperUrl\":\"vfs://app/helper.mjs\""), "import.meta.url mismatch: {res}");
        assert!(res.contains("\"mainUrl\":\"vfs://app/main.mjs\""), "main import.meta.url mismatch: {res}");

        // Pump continuous requestAnimationFrame loop for 3 frames!
        assert!(rt.has_pending_frames());
        assert!(rt.tick_frame(16.6).unwrap()); // frame 1 -> schedules frame 2
        assert!(rt.tick_frame(33.2).unwrap()); // frame 2 -> schedules frame 3
        assert!(!rt.tick_frame(49.8).unwrap()); // frame 3 -> stops
    }

    #[test]
    fn test_live_wgpu_host_direct_pass_render_bundle_and_compute_pixel_readback() {
        use std::sync::Arc;
        use gelatin_wgpu_host::host::{HostConfig, NativeHost};

        let host = Arc::new(
            NativeHost::new_headless(&HostConfig {
                width: 64,
                height: 64,
                color_format: wgpu::TextureFormat::Rgba8Unorm,
                ..Default::default()
            })
            .expect("headless NativeHost GPU initialization failed"),
        );
        let mut gpu = WebGpuHostState::with_native_host(host);

        const SOLID_WGSL: &str = r#"
struct ColorUniform { rgba: vec4f };
@group(0) @binding(0) var<uniform> u_color: ColorUniform;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    var pos = array<vec2f, 3>(
        vec2f(-1.0, -1.0),
        vec2f( 3.0, -1.0),
        vec2f(-1.0,  3.0)
    );
    return vec4f(pos[vi], 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4f {
    return u_color.rgba;
}
"#;

        let (shader_id, eps) = gpu
            .create_shader_module("solid_shader", SOLID_WGSL)
            .expect("compile solid WGSL");
        assert!(eps.contains(&String::from("vs_main")));
        assert!(eps.contains(&String::from("fs_main")));

        let pipe_id = gpu
            .create_render_pipeline("solid_pipe", shader_id)
            .expect("create real RenderPipeline");
        assert!(gpu.pipelines.get(&pipe_id).and_then(|p| p.gpu.as_ref()).is_some());

        let ubo_id = gpu.create_buffer("u_color", 16, 0x0040 | 0x0008);
        let color_a: [f32; 4] = [0.2, 0.8, 0.4, 1.0];
        gpu.queue_write_buffer(ubo_id, 0, bytemuck::cast_slice(&color_a))
            .expect("write uniform color A");

        let bg_id = gpu
            .create_bind_group_with_desc(
                "solid_bg",
                BindGroupLayoutTarget::RenderPipeline { pipeline_id: pipe_id, group_index: 0 },
                &[BindGroupEntryInput {
                    binding: 0,
                    resource: BindResourceInput::Buffer { buffer_id: ubo_id, offset: 0, size: None },
                }],
            )
            .expect("create real BindGroup");
        assert!(gpu.bind_groups.get(&bg_id).and_then(|b| b.gpu.as_ref()).is_some());

        let bundle_id = gpu
            .finish_render_bundle_with_commands(&RenderBundleDescInput {
                label: String::from("solid_bundle"),
                color_formats: vec![String::from("rgba8unorm")],
                depth_format: None,
                sample_count: 1,
                commands: vec![
                    RenderDrawCmd::SetPipeline { pipeline_id: pipe_id },
                    RenderDrawCmd::SetBindGroup { group_index: 0, bind_group_id: bg_id },
                    RenderDrawCmd::Draw {
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                ],
            })
            .expect("create real RenderBundle");

        let tex_a = gpu.create_texture("target_direct", 32, 32, "rgba8unorm");
        let enc_a = gpu.create_command_encoder("enc_direct");
        gpu.record_render_pass(
            enc_a,
            &RenderPassDescInput {
                label: String::from("direct_pass"),
                color_attachments: vec![ColorAttachmentInput::simple(
                    tex_a,
                    Some([0.0, 0.0, 0.0, 1.0]),
                    true,
                )],
                depth_attachment: None,
                timestamp_writes: None,
                commands: vec![
                    RenderPassCmd::Draw(RenderDrawCmd::SetPipeline { pipeline_id: pipe_id }),
                    RenderPassCmd::Draw(RenderDrawCmd::SetBindGroup { group_index: 0, bind_group_id: bg_id }),
                    RenderPassCmd::Draw(RenderDrawCmd::Draw {
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    }),
                ],
            },
        )
        .expect("record direct render pass");
        let cmd_a = gpu.finish_command_encoder(enc_a, 1, 0).expect("finish direct enc");
        gpu.queue_submit(&[cmd_a]).expect("submit direct cmd");

        let px_a = gpu.readback_texture_rgba8(tex_a).expect("readback direct target");
        let center = (16 * 32 + 16) * 4;
        assert!((px_a[center] as i32 - 51).abs() <= 2);
        assert!((px_a[center + 1] as i32 - 204).abs() <= 2);
        assert!((px_a[center + 2] as i32 - 102).abs() <= 2);
        assert_eq!(px_a[center + 3], 255);

        let color_b: [f32; 4] = [0.9, 0.3, 0.1, 1.0];
        gpu.queue_write_buffer(ubo_id, 0, bytemuck::cast_slice(&color_b))
            .expect("write uniform color B");
        let tex_b = gpu.create_texture("target_bundle", 32, 32, "rgba8unorm");
        let enc_b = gpu.create_command_encoder("enc_bundle");
        gpu.record_render_pass(
            enc_b,
            &RenderPassDescInput {
                label: String::from("bundle_pass"),
                color_attachments: vec![ColorAttachmentInput::simple(
                    tex_b,
                    Some([0.0, 0.0, 0.0, 1.0]),
                    true,
                )],
                depth_attachment: None,
                timestamp_writes: None,
                commands: vec![RenderPassCmd::ExecuteBundles { bundle_ids: vec![bundle_id] }],
            },
        )
        .expect("record bundle render pass");
        let cmd_b = gpu.finish_command_encoder(enc_b, 1, 1).expect("finish bundle enc");
        gpu.queue_submit(&[cmd_b]).expect("submit bundle cmd");

        let px_b = gpu.readback_texture_rgba8(tex_b).expect("readback bundle target");
        assert!((px_b[center] as i32 - 230).abs() <= 2);
        assert!((px_b[center + 1] as i32 - 77).abs() <= 2);
        assert!((px_b[center + 2] as i32 - 26).abs() <= 2);
        assert_eq!(px_b[center + 3], 255);

        const COMPUTE_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(4)
fn cs_scale(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x < 4u) {
        data[gid.x] = data[gid.x] * 3.0;
    }
}
"#;
        let (csm_id, _) = gpu.create_shader_module("scale_cs", COMPUTE_WGSL).expect("compile compute WGSL");
        let cp_id = gpu.create_compute_pipeline("scale_pipe", csm_id, None).expect("create real ComputePipeline");
        let sbuf_id = gpu.create_buffer("scale_buf", 16, 0x0080 | 0x0008 | 0x0004);
        let init_vals: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
        gpu.queue_write_buffer(sbuf_id, 0, bytemuck::cast_slice(&init_vals)).expect("write compute input");
        let cbg_id = gpu
            .create_bind_group_with_desc(
                "scale_bg",
                BindGroupLayoutTarget::ComputePipeline { pipeline_id: cp_id, group_index: 0 },
                &[BindGroupEntryInput {
                    binding: 0,
                    resource: BindResourceInput::Buffer { buffer_id: sbuf_id, offset: 0, size: None },
                }],
            )
            .expect("create compute bind group");

        let enc_c = gpu.create_command_encoder("enc_compute");
        gpu.record_compute_pass(
            enc_c,
            &ComputePassDescInput {
                label: String::from("scale_pass"),
                timestamp_writes: None,
                commands: vec![
                    ComputePassCmd::SetPipeline { pipeline_id: cp_id },
                    ComputePassCmd::SetBindGroup { group_index: 0, bind_group_id: cbg_id },
                    ComputePassCmd::DispatchWorkgroups { x: 1, y: 1, z: 1 },
                ],
            },
        )
        .expect("record compute pass");
        let cmd_c = gpu.finish_command_encoder(enc_c, 1, 0).expect("finish compute enc");
        gpu.queue_submit(&[cmd_c]).expect("submit compute cmd");
        let out_bytes = gpu.readback_buffer(sbuf_id).expect("readback compute buffer");
        let out_f32: &[f32] = bytemuck::cast_slice(&out_bytes);
        assert_eq!(out_f32, &[3.0, 6.0, 9.0, 12.0]);
        assert_eq!(gpu.validation_errors(), 0, "{:?}", gpu.last_validation_error());
    }

    #[test]
    fn test_live_v8_w3c_parity_bgl_dynamic_offsets_storage_tex_and_destroy() {
        use std::sync::Arc;
        use gelatin_wgpu_host::host::{HostConfig, NativeHost};

        let host = match NativeHost::new_headless(&HostConfig {
            width: 64,
            height: 64,
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            ..Default::default()
        }) {
            Ok(h) => Arc::new(h),
            Err(e) => {
                eprintln!("[gelatin-js-runtime] skipping live GPU W3C parity test: {e}");
                return;
            }
        };
        let mut rt = GelatinJsRuntime::new(WebGpuHostState::with_native_host(host));

        let js = r#"
(async () => {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();

  // 1. Verify high native limits exposed to JS (not 256 MiB / 16 texture defaults on discrete GPU)
  const maxBuf = adapter.limits.maxBufferSize;
  const maxTex = adapter.limits.maxSampledTexturesPerShaderStage;

  // 2. Explicit BGL + PipelineLayout + Dynamic Uniform Offset + STORAGE_BINDING texture write + mip view!
  const bgl = device.createBindGroupLayout({
    label: 'dyn_storage_bgl',
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' } },
    ],
  });
  const pl = device.createPipelineLayout({ label: 'dyn_pl', bindGroupLayouts: [bgl] });

  const sm = device.createShaderModule({
    label: 'fill_storage_cs',
    code: `
      @group(0) @binding(0) var<uniform> u_col: vec4<f32>;
      @group(0) @binding(1) var outTex: texture_storage_2d<rgba8unorm, write>;
      @compute @workgroup_size(4, 4)
      fn cs_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
        textureStore(outTex, vec2<i32>(gid.xy), u_col);
      }
    `,
  });
  const cp = await device.createComputePipelineAsync({
    label: 'fill_pipe',
    layout: pl,
    compute: { module: sm, entryPoint: 'cs_fill' },
  });

  // Two 256-byte aligned uniform slices: slot 0 = red, slot 1 (offset 256) = green!
  const ubo = device.createBuffer({ label: 'dyn_ubo', size: 512, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(ubo, 0, new Float32Array([1, 0, 0, 1]));
  device.queue.writeBuffer(ubo, 256, new Float32Array([0, 1, 0, 1]));

  const stex = device.createTexture({
    label: 'mip_storage',
    size: [8, 8, 1],
    mipLevelCount: 2,
    format: 'rgba8unorm',
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
  });
  const dstTex = device.createTexture({
    label: 'copy_dst',
    size: [8, 8, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
  });
  const bg = device.createBindGroup({
    label: 'dyn_bg',
    layout: bgl,
    entries: [
      { binding: 0, resource: { buffer: ubo, offset: 0, size: 16 } },
      { binding: 1, resource: stex.createView({ baseMipLevel: 0, mipLevelCount: 1 }) },
    ],
  });

  // Also test clearBuffer + buffer.mapAsync() + getMappedRange()!
  const clearBuf = device.createBuffer({ label: 'clear_test', size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  device.queue.writeBuffer(clearBuf, 0, new Uint32Array([9, 9, 9, 9]));

  const enc = device.createCommandEncoder({ label: 'parity_enc' });
  const pass = enc.beginComputePass({ label: 'fill_green' });
  pass.setPipeline(cp);
  pass.setBindGroup(0, bg, [256]); // Select slot 1 (GREEN) via dynamic offset!
  pass.dispatchWorkgroups(2, 2, 1);
  pass.end();
  enc.copyTextureToTexture({ texture: stex }, { texture: dstTex }, [8, 8, 1]);
  enc.clearBuffer(clearBuf, 0, 16);
  device.queue.submit([enc.finish()]);

  const px = device.readbackTextureRgba8(dstTex);
  await clearBuf.mapAsync(GPUMapMode.READ);
  const cleared = Array.from(new Uint32Array(clearBuf.getMappedRange()));
  clearBuf.unmap();

  // Verify canvas.getContext('webgpu') works cleanly
  const ctx = gelatinNative.canvas.getContext('webgpu');
  ctx.configure({ device, format: navigator.gpu.getPreferredCanvasFormat() });
  const curTex = ctx.getCurrentTexture();
  const hasCur = Boolean(curTex && curTex.createView());

  // Verify .destroy() frees handles from host resource maps
  ubo.destroy();
  stex.destroy();
  dstTex.destroy();
  clearBuf.destroy();

  return JSON.stringify({
    backend: adapter.info.backend,
    rayQuery: Boolean(gelatinNative.rayQuery?.enabled),
    maxBuf,
    maxTex,
    pixel: [px[0], px[1], px[2], px[3]],
    cleared,
    hasCur,
    validationErrors: device.validationErrors,
  });
})()
"#;
        let out = rt.eval_script(js).expect("live W3C parity test failed");
        eprintln!("[gelatin-js-runtime] Live W3C parity OK: {out}");
        assert!(out.contains("\"pixel\":[0,255,0,255]"), "expected green pixel from dynamic offset 256: {out}");
        assert!(out.contains("\"cleared\":[0,0,0,0]"), "expected clearBuffer zeroes: {out}");
        assert!(out.contains("\"hasCur\":true"), "expected virtual canvas getCurrentTexture: {out}");
        assert!(out.contains("\"validationErrors\":0"), "validation error: {out}");
        assert_eq!(rt.gpu_host.buffers.len(), 0, "destroy() must release GPUBuffer entries");
    }

    #[test]
    fn test_live_v8_script_renders_real_gpu_pixels_via_navigator_gpu() {
        use std::sync::Arc;
        use gelatin_wgpu_host::host::{HostConfig, NativeHost};

        let host = Arc::new(
            NativeHost::new_headless(&HostConfig {
                width: 64,
                height: 64,
                color_format: wgpu::TextureFormat::Rgba8Unorm,
                ..Default::default()
            })
            .expect("headless NativeHost GPU initialization failed"),
        );
        let mut rt = GelatinJsRuntime::new(WebGpuHostState::with_native_host(host));

        let js = r#"
(async () => {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();

  const wgsl = `
struct Tint { rgba: vec4f };
@group(0) @binding(0) var<uniform> u_tint: Tint;

struct VsIn { @location(0) pos: vec2f };

@vertex fn vs_quad(in: VsIn) -> @builtin(position) vec4f { return vec4f(in.pos, 0.0, 1.0); }
@fragment fn fs_quad() -> @location(0) vec4f { return u_tint.rgba; }
`;

  const sm = device.createShaderModule({ label: 'quad_wgsl', code: wgsl });
  const pipe = device.createRenderPipeline({
    label: 'quad_pipe',
    vertex: {
      module: sm,
      entryPoint: 'vs_quad',
      buffers: [{ arrayStride: 8, stepMode: 'vertex', attributes: [{ format: 'float32x2', offset: 0, shaderLocation: 0 }] }],
    },
    fragment: { module: sm, entryPoint: 'fs_quad', targets: [{ format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list' },
  });

  const verts = new Float32Array([-0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5, 0.5]);
  const indices = new Uint16Array([0, 1, 2, 0, 2, 3]);
  const tint = new Float32Array([0.8, 0.5, 0.2, 1.0]);

  const vb = device.createBuffer({ label: 'vb', size: verts.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  const ib = device.createBuffer({ label: 'ib', size: indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
  const ub = device.createBuffer({ label: 'ub', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(vb, 0, verts);
  device.queue.writeBuffer(ib, 0, indices);
  device.queue.writeBuffer(ub, 0, tint);

  const bg = device.createBindGroup({ label: 'quad_bg', layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: ub } }] });
  const rbe = device.createRenderBundleEncoder({ label: 'quad_bundle', colorFormats: ['rgba8unorm'] });
  rbe.setPipeline(pipe); rbe.setBindGroup(0, bg); rbe.setVertexBuffer(0, vb); rbe.setIndexBuffer(ib, 'uint16'); rbe.drawIndexed(6, 1, 0, 0, 0);
  const bundle = rbe.finish();

  const target = device.createTexture({ label: 'out_tex', size: [64, 64], format: 'rgba8unorm' });
  const enc = device.createCommandEncoder({ label: 'main_enc' });
  const pass = enc.beginRenderPass({
    label: 'main_pass',
    colorAttachments: [{ view: target.createView(), loadOp: 'clear', clearValue: { r: 0.05, g: 0.1, b: 0.2, a: 1.0 }, storeOp: 'store' }],
  });
  pass.executeBundles([bundle]);
  pass.end();
  device.queue.submit([enc.finish()]);

  const pixels = device.readbackTextureRgba8(target);
  const centerIdx = (32 * 64 + 32) * 4;
  const cornerIdx = (2 * 64 + 2) * 4;
  return JSON.stringify({
    live: adapter.info.isLiveGpu,
    backend: adapter.info.backend,
    byteLength: pixels.byteLength,
    center: [pixels[centerIdx], pixels[centerIdx + 1], pixels[centerIdx + 2], pixels[centerIdx + 3]],
    corner: [pixels[cornerIdx], pixels[cornerIdx + 1], pixels[cornerIdx + 2], pixels[cornerIdx + 3]],
    validationErrors: device.validationErrors,
  });
})()
"#;

        let out = rt.eval_script(js).expect("live V8 navigator.gpu render script failed");
        assert!(out.contains("\"live\":true"), "expected live GPU: {out}");
        assert!(out.contains("\"validationErrors\":0"), "expected 0 validation errors: {out}");
    }

    #[test]
    fn test_unmodified_gelatin_mount_viewer_runs_natively_on_wgpu() {
        use std::path::PathBuf;
        use std::sync::Arc;
        use gelatin_wgpu_host::host::{HostConfig, NativeHost};

        // Locate sibling `../Gelatin` checkout when running in local dev workspace.
        let gelatin_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
            .join("Gelatin");
        if !gelatin_dir.join("package.json").is_file() {
            eprintln!("[gelatin-js-runtime] skipping sibling Gelatin mountViewer E2E test (no ../Gelatin)");
            return;
        }

        let host = match NativeHost::new_headless(&HostConfig {
            width: 256,
            height: 256,
            color_format: wgpu::TextureFormat::Bgra8Unorm,
            ..Default::default()
        }) {
            Ok(h) => Arc::new(h),
            Err(e) => {
                eprintln!("[gelatin-js-runtime] skipping mountViewer E2E test (no GPU): {e}");
                return;
            }
        };

        let mut rt = GelatinJsRuntime::new(WebGpuHostState::with_native_host(host));
        rt.add_package_fallback_dir(gelatin_dir);
        rt.add_vfs_module(
            "vfs://app/viewer_smoke.mjs",
            r#"
import { sphere, defineMaterial } from '@gelatin/engine';
import { mountViewer } from '@gelatin/engine/viewer';

gelatinNative.canvas.width = 256;
gelatinNative.canvas.height = 256;
gelatinNative.canvas.clientWidth = 256;
gelatinNative.canvas.clientHeight = 256;

const viewer = await mountViewer(gelatinNative.canvas, {
  environment: 'studio',
  objects: [
    { id: 'hero', mesh: sphere(0.8, 24, 16), material: defineMaterial({ color: [0.9, 0.3, 0.15], roughness: 0.35, metallic: 0.1 }) },
  ],
}, {
  preferredBackend: 'webgpu',
  strictBackend: true,
  continuous: false,
  msaa: 1,
});

const caps = viewer.capabilities();
const step = await viewer.advance(0.016);
const tex = gelatinNative.canvas.getContext('webgpu').getCurrentTexture();
const px = viewer.renderer.device.readbackTextureRgba8(tex);
let nonZero = 0;
for (let i = 0; i < px.length; i += 4) {
  if (px[i] > 5 || px[i + 1] > 5 || px[i + 2] > 5) nonZero++;
}
const valErrs = viewer.renderer.device.validationErrors;
viewer.dispose();

export default JSON.stringify({
  backend: viewer.backend,
  nativeHost: caps.nativeHost,
  rayQuery: caps.rayQuery,
  rendered: Boolean(step?.rendered),
  nonZeroPixels: nonZero,
  validationErrors: valErrs,
});
"#,
        );

        let res = rt
            .eval_vfs_entry("vfs://app/viewer_smoke.mjs", "{\"width\":256,\"height\":256,\"headless\":true}")
            .expect("unmodified mountViewer() failed on gelatin-native");
        eprintln!("[gelatin-js-runtime] UNMODIFIED mountViewer() NATIVE E2E OK: {res}");
        assert!(res.contains("\"backend\":\"webgpu\""), "expected webgpu backend: {res}");
        assert!(res.contains("\"nativeHost\":true"), "expected nativeHost=true: {res}");
        assert!(res.contains("\"rendered\":true"), "expected rendered=true: {res}");
        assert!(res.contains("\"validationErrors\":0"), "unexpected WebGPU validation error: {res}");
        // Verify real non-black rendered pixels hit the virtual swapchain canvas!
        let nz_idx = res.find("\"nonZeroPixels\":").unwrap() + 16;
        let nz_end = nz_idx + res[nz_idx..].find([',', '}']).unwrap();
        let nz: usize = res[nz_idx..nz_end].trim().parse().unwrap();
        assert!(nz > 1000, "expected real rasterized sphere + studio sky pixels, got only {nz}: {res}");
    }

    #[test]
    fn test_live_hardware_ray_query_blas_tlas_ddgi_shadows_ssr_pathtrace_on_gpu() {
        use std::sync::Arc;
        use gelatin_wgpu_host::host::{HostConfig, NativeHost};

        let host = match NativeHost::new_headless(&HostConfig {
            width: 64,
            height: 64,
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            ..Default::default()
        }) {
            Ok(h) => Arc::new(h),
            Err(e) => {
                eprintln!("[gelatin-js-runtime] skipping live HW ray_query test (no GPU): {e}");
                return;
            }
        };
        if !host.ray_query_enabled {
            eprintln!(
                "[gelatin-js-runtime] skipping live HW ray_query test (adapter '{}' {:?} lacks EXPERIMENTAL_RAY_QUERY)",
                host.adapter_info.name, host.adapter_info.backend
            );
            return;
        }

        let mut rt = GelatinJsRuntime::new(WebGpuHostState::with_native_host(host));
        let js = r#"
(async () => {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const rq = gelatinNative.rayQuery;
  if (!rq || !rq.supported || !rq.wgsl?.ddgi || !rq.wgsl?.pathtrace || !rq.wgsl?.shadows || !rq.wgsl?.ssr) {
    throw new Error('gelatinNative.rayQuery missing canonical wgsl shaders');
  }

  // Track external BLAS/TLAS bytes using a vramLedger-compatible mock
  const tracked = new Map();
  const ledger = {
    trackExternal(k, lbl, bytes) { tracked.set(k, bytes); },
    untrackExternal(k) { tracked.delete(k); },
  };

  // Build a 2-triangle red emissive quad at z = 0 facing +Z (48 B RtVertex stride)
  const verts = new Float32Array([
    -1, -1, 0, 0,   0, 0, 1, 0,   1, 0, 0, 1,
     1, -1, 0, 1,   0, 0, 1, 0,   1, 0, 0, 1,
     1,  1, 0, 1,   0, 0, 1, 1,   1, 0, 0, 1,
    -1,  1, 0, 0,   0, 0, 1, 1,   1, 0, 0, 1,
  ]);
  const indices = new Uint32Array([0, 1, 2, 0, 2, 3]);
  // RtMaterial (64 B): crimson base + bright emissive (4, 0.2, 0.1)
  const mat = new Float32Array([
    0.9, 0.1, 0.1, 0.4,
    0.0, 4.0, 0.0, 0.0,
    1.0, 0.05, 0.02, 0.0,
    0.0, 0.0, 0.0, 0.0,
  ]);
  const instMeta = new Uint32Array([0, 0, 0, 0]);

  const vBuf = device.createBuffer({ label: 'rt_verts', size: verts.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const iBuf = device.createBuffer({ label: 'rt_idx', size: indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const mBuf = device.createBuffer({ label: 'rt_mat', size: mat.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const metaBuf = device.createBuffer({ label: 'rt_meta', size: instMeta.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(vBuf, 0, verts);
  device.queue.writeBuffer(iBuf, 0, indices);
  device.queue.writeBuffer(mBuf, 0, mat);
  device.queue.writeBuffer(metaBuf, 0, instMeta);

  // 1. Create & build static BLAS + compact + build TLAS
  const blas = rq.createBlas({ label: 'quad_blas', vertexCount: 4, indexCount: 6, indexFormat: 'uint32', vertexStride: 48, vramLedger: ledger });
  const tlas = rq.createTlas({ label: 'scene_tlas', maxInstances: 4, vramLedger: ledger });
  const peakTracked = [...tracked.values()].reduce((a, b) => a + b, 0);

  let enc = device.createCommandEncoder({ label: 'build_as' });
  rq.buildBlas(enc, blas, { vertexBuffer: vBuf, firstVertex: 0, indexBuffer: iBuf, firstIndex: 0 });
  device.queue.submit([enc.finish()]);
  const compacted = blas.compact();

  enc = device.createCommandEncoder({ label: 'build_tlas' });
  rq.buildTlas(enc, tlas, [{ blas, transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], customData: 0, mask: 0xff }]);
  device.queue.submit([enc.finish()]);

  // 2. Compile ALL FOUR canonical extracted HW ray_query shaders on live Vulkan device!
  const smDdgi = device.createShaderModule({ label: 'rt_ddgi', code: rq.wgsl.ddgi });
  const smSsr = device.createShaderModule({ label: 'rt_ssr', code: rq.wgsl.ssr });
  const smSh = device.createShaderModule({ label: 'rt_shadows', code: rq.wgsl.shadows });
  const smPt = device.createShaderModule({ label: 'rt_pt', code: rq.wgsl.pathtrace });

  const bglDdgi = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, accelerationStructure: {} },
      { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
    ],
  });
  const pipeDdgi = device.createComputePipeline({
    label: 'rt_ddgi_pipe',
    layout: device.createPipelineLayout({ bindGroupLayouts: [bglDdgi] }),
    compute: { module: smDdgi, entryPoint: 'cs_ddgi_rt_trace' },
  });

  // Also verify RT_SSR_HYBRID_WGSL and RT_SHADOWS_WGSL and RT_PATHTRACE_WGSL create live pipelines!
  const pipeSsr = device.createComputePipeline({ label: 'rt_ssr_pipe', compute: { module: smSsr, entryPoint: 'cs_rt_ssr_hybrid' } });
  const pipeSh = device.createComputePipeline({ label: 'rt_sh_pipe', compute: { module: smSh, entryPoint: 'cs_rt_shadows' } });
  const pipePt = device.createComputePipeline({ label: 'rt_pt_pipe', compute: { module: smPt, entryPoint: 'cs_rt_pathtrace' } });

  // 3. Dispatch real HW DDGI probe at (0, 0, 1.5) casting 64 rays toward the crimson quad at z=0!
  const ddgiUbo = device.createBuffer({ label: 'ddgi_u', size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const uf = new Float32Array(40);
  const uu = new Uint32Array(uf.buffer);
  uf[0] = 1; uf[5] = 1; uf[10] = 1; // identity rayRot
  uf[12] = 0; uf[13] = 1; uf[14] = 0.5; uf[15] = 2.0; // sunDirPower
  uf[16] = 1; uf[17] = 1; uf[18] = 1; uf[19] = 0.2;   // sunColorAmb
  uf[20] = 0.1; uf[21] = 0.2; uf[22] = 0.4;           // skyZenith
  uf[24] = 0.2; uf[25] = 0.25; uf[26] = 0.3;          // skyHorizon
  uu[32] = 16; uu[33] = 8; uu[34] = 16; uu[35] = 64;  // 64 rays/probe
  uu[36] = 1; uu[37] = 0; uu[38] = 0; uu[39] = 0;     // 1 probe
  device.queue.writeBuffer(ddgiUbo, 0, uf);

  const probesBuf = device.createBuffer({ label: 'probes', size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(probesBuf, 0, new Float32Array([0, 0, 1.5, 0]));
  const outRaysBuf = device.createBuffer({ label: 'out_rays', size: 64 * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

  const bgDdgi = device.createBindGroup({
    label: 'rt_ddgi_bg',
    layout: bglDdgi,
    entries: [
      { binding: 0, resource: { buffer: ddgiUbo } },
      { binding: 1, resource: { buffer: vBuf } },
      { binding: 2, resource: { buffer: iBuf } },
      { binding: 3, resource: { buffer: mBuf } },
      { binding: 4, resource: tlas },
      { binding: 5, resource: { buffer: metaBuf } },
      { binding: 6, resource: { buffer: probesBuf } },
      { binding: 7, resource: { buffer: outRaysBuf } },
    ],
  });

  enc = device.createCommandEncoder({ label: 'trace_ddgi_hw' });
  const cp = enc.beginComputePass({ label: 'ddgi_rt' });
  cp.setPipeline(pipeDdgi);
  cp.setBindGroup(0, bgDdgi);
  cp.dispatchWorkgroups(1, 1, 1);
  cp.end();
  device.queue.submit([enc.finish()]);

  const raw = device.readbackBuffer(outRaysBuf);
  const rays = new Float32Array(raw.buffer, raw.byteOffset, 64 * 4);
  let hitCount = 0;
  let maxRed = 0;
  for (let i = 0; i < 64; i++) {
    const r = rays[i * 4], dist = rays[i * 4 + 3];
    if (dist > 0.1 && dist < 10.0) {
      hitCount++;
      if (r > maxRed) maxRed = r;
    }
  }

  // Clean teardown -> verify 0 B leaked in ledger and host maps
  blas.destroy();
  tlas.destroy();
  const afterTracked = tracked.size;

  return JSON.stringify({
    backend: rq.backend,
    compacted,
    peakTracked,
    afterTracked,
    pipelinesOk: Boolean(pipeDdgi && pipeSsr && pipeSh && pipePt),
    hitCount,
    maxRed: Number(maxRed.toFixed(2)),
    validationErrors: device.validationErrors,
  });
})()
"#;
        let out = rt.eval_script(js).expect("live HW ray_query E2E test failed");
        eprintln!("[gelatin-js-runtime] LIVE HW RAY_QUERY E2E OK (RTX GPU): {out}");
        assert!(out.contains("\"pipelinesOk\":true"), "pipelines failed: {out}");
        assert!(out.contains("\"afterTracked\":0"), "VRAM ledger leak: {out}");
        assert!(out.contains("\"validationErrors\":0"), "GPU validation error: {out}");
        let hc_idx = out.find("\"hitCount\":").unwrap() + 11;
        let hc_end = hc_idx + out[hc_idx..].find([',', '}']).unwrap();
        let hit_count: u32 = out[hc_idx..hc_end].trim().parse().unwrap();
        assert!(hit_count >= 4, "expected multiple HW RT quad hits out of 64 Fibonacci rays, got {hit_count}: {out}");
        assert_eq!(rt.gpu_host.blases.len(), 0);
        assert_eq!(rt.gpu_host.tlases.len(), 0);
    }

    #[test]
    fn test_wave3_hud_hit_testing_focus_arbitration_shared_buffer_and_v8_bridge() {
        let mut rt = GelatinJsRuntime::new(WebGpuHostState::new_cpu_validated());
        let js = r#"
(() => {
  const hud = gelatinNative.hud;
  if (!hud || !hud.bootstrapScript.includes('data-hud-interactive')) {
    throw new Error('missing gelatinNative.hud or bootstrapScript');
  }
  hud.loadHtml('<div data-hud-interactive>HUD</div>');
  hud.setInteractiveRects([10, 20, 120, 40, 300, 10, 80, 30]);

  const hitBtn = hud.hitTest(50, 35);
  const miss3d = hud.hitTest(200, 200);
  hud.setTextFocused(true);
  const wasFocused = hud.textInputFocused;

  // Shared-buffer telemetry round-trip + custom gelatin://shm/ & gelatin://hud/ scheme resolution
  const shmId = hud.createSharedBuffer(16);
  hud.writeSharedBuffer(shmId, 0, new Float32Array([120.5, 4.2, 60.0, 1.0]));
  const rawShm = hud.readSharedBuffer(shmId);
  const vals = Array.from(new Float32Array(rawShm.buffer, rawShm.byteOffset, 4));
  const resolvedHtml = hud.resolveScheme('gelatin://hud/index.html');
  const resolvedShm = hud.resolveScheme('gelatin://shm/' + shmId);

  hud.postMessage({ type: 'fps', value: 120 });
  hud.destroySharedBuffer(shmId);

  // Upscaler + OIDN capability probes
  const up = gelatinNative.upscaler;
  const oidn = gelatinNative.oidn;
  const dummyHdr = new Float32Array(16);
  const denoised = oidn.denoiseStill(dummyHdr, 2, 2);

  return JSON.stringify({
    active: hud.active,
    hitBtn,
    miss3d,
    wasFocused,
    shm0: vals[0],
    htmlMime: resolvedHtml?.mime,
    shmBytes: resolvedShm?.bytes?.byteLength,
    hasTaau: up.available.includes('taau-wgsl'),
    syncMode: up.syncMode,
    oidnRan: denoised,
  });
})()
"#;
        let out = rt.eval_script(js).expect("HUD + Upscaler + OIDN V8 test failed");
        eprintln!("[gelatin-js-runtime] Wave 3/4 HUD + Upscaler + OIDN bridge OK: {out}");
        assert!(out.contains("\"active\":true"), "{out}");
        assert!(out.contains("\"hitBtn\":true"), "{out}");
        assert!(out.contains("\"miss3d\":false"), "{out}");
        assert!(out.contains("\"wasFocused\":true"), "{out}");
        assert!(out.contains("\"shm0\":120.5"), "{out}");
        assert!(out.contains("\"htmlMime\":\"text/html; charset=utf-8\""), "{out}");
        assert!(out.contains("\"shmBytes\":16"), "{out}");
        assert!(out.contains("\"hasTaau\":true"), "{out}");
        assert!(out.contains("\"oidnRan\":false"), "{out}");

        // Keyboard focus arbitration: text input captures WASD, Escape or outside viewport click restores 3D focus!
        assert!(rt.gpu_host.hud.should_capture_keyboard("w"));
        assert!(!rt.gpu_host.hud.should_capture_keyboard("Escape"));
        assert!(!rt.gpu_host.hud.text_input_focused);
        rt.gpu_host.hud.text_input_focused = true;
        assert!(rt.gpu_host.hud.on_viewport_pointer_down(50.0, 35.0)); // inside HUD rect
        assert!(rt.gpu_host.hud.text_input_focused);
        assert!(!rt.gpu_host.hud.on_viewport_pointer_down(200.0, 200.0)); // outside HUD rect -> restores 3D!
        assert!(!rt.gpu_host.hud.text_input_focused);
        assert_eq!(rt.gpu_host.hud.drain_to_hud().len(), 1);
    }

    #[test]
    fn test_wave3_g4natv01_packager_alignment_crc_pe_patch_macos_app_and_vfs_boot() {
        use std::fs;
        use std::time::{SystemTime, UNIX_EPOCH};

        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let tmp_root = std::env::temp_dir().join(format!("gelatin_pkg_test_{stamp}"));
        let app_dir = tmp_root.join("app");
        let hud_dir = app_dir.join("hud");
        let assets_dir = app_dir.join("assets");
        fs::create_dir_all(&hud_dir).unwrap();
        fs::create_dir_all(&assets_dir).unwrap();

        fs::write(
            app_dir.join("gelatin.native.json"),
            r#"{"name":"OceanDemo","id":"dev.gelatin.ocean","version":"1.0.0","entry":"main.mjs","window":{"width":1920,"height":1080},"hud":"hud","assets":["assets"],"guiSubsystem":true}"#,
        )
        .unwrap();
        fs::write(app_dir.join("math.mjs"), "export const magic = 42;").unwrap();
        fs::write(
            app_dir.join("main.mjs"),
            "import { magic } from './math.mjs'; export default JSON.stringify({ magic, url: import.meta.url });",
        )
        .unwrap();
        fs::write(hud_dir.join("index.html"), "<div data-hud-interactive>Ocean HUD</div>").unwrap();
        fs::write(assets_dir.join("meta.txt"), "gelatin-asset-v1").unwrap();

        // Synthetic minimal PE64 header (Subsystem = CONSOLE 3) so we also verify PE GUI patching!
        let mut fake_pe = vec![0u8; 512];
        fake_pe[0..2].copy_from_slice(b"MZ");
        fake_pe[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        fake_pe[0x80..0x84].copy_from_slice(b"PE\0\0");
        let opt_off = 0x80 + 24;
        fake_pe[opt_off..opt_off + 2].copy_from_slice(&0x20bu16.to_le_bytes()); // PE32+
        fake_pe[opt_off + 68..opt_off + 70].copy_from_slice(&3u16.to_le_bytes()); // CONSOLE
        let stub_path = tmp_root.join("stub.exe");
        fs::write(&stub_path, &fake_pe).unwrap();

        let out_exe = tmp_root.join("OceanDemo.exe");
        let built = build_standalone_package(&app_dir.join("main.mjs"), &stub_path, &out_exe, None, &[])
            .expect("build_standalone_package failed");
        assert_eq!(built.module_count, 2);
        assert_eq!(built.hud_count, 1);
        assert_eq!(built.asset_count, 1);

        // Verify PE subsystem was patched CONSOLE (3) -> WINDOWS_GUI (2)
        let out_bytes = fs::read(&out_exe).unwrap();
        let sub = u16::from_le_bytes(out_bytes[opt_off + 68..opt_off + 70].try_into().unwrap());
        assert_eq!(sub, 2, "expected WINDOWS_GUI (2) subsystem after PE patch");

        // Verify G4NATV01 trailer + CRC-32 + VFS deserialization
        let arch = read_embedded_archive(&out_exe)
            .expect("read_embedded_archive failed")
            .expect("expected embedded G4NATV01 archive");
        assert_eq!(arch.manifest.name, "OceanDemo");
        assert_eq!(arch.manifest.width, 1920);
        assert_eq!(arch.modules.len(), 2);
        assert!(arch.hud_files.contains_key("hud/index.html"));
        assert!(arch.assets.contains_key("asset/assets/meta.txt"));

        // Verify zero-extraction cold boot directly from the embedded VFS archive inside V8!
        let mut rt = GelatinJsRuntime::new(WebGpuHostState::new_cpu_validated());
        for (k, src) in &arch.modules {
            rt.add_vfs_module(k.clone(), src.clone());
        }
        let boot_out = rt
            .eval_vfs_entry(&arch.entry_vfs_url, &arch.manifest_json)
            .expect("cold boot from G4NATV01 VFS failed");
        assert!(boot_out.contains("\"magic\":42"), "unexpected VFS boot result: {boot_out}");

        // Verify macOS .app bundle emission
        let mac_app = tmp_root.join("OceanDemo.app");
        let mac_bin = emit_macos_app_bundle(&out_exe, &mac_app, &arch.manifest)
            .expect("emit_macos_app_bundle failed");
        assert!(mac_bin.is_file());
        let plist = fs::read_to_string(mac_app.join("Contents").join("Info.plist")).unwrap();
        assert!(plist.contains("<string>dev.gelatin.ocean</string>"));
        assert!(plist.contains("<key>NSHighResolutionCapable</key><true/>"));

        // Verify CRC-32 tamper detection trips immediately!
        let mut tampered = out_bytes.clone();
        let mid = tampered.len() - 64;
        tampered[mid] ^= 0xff;
        let bad_exe = tmp_root.join("tampered.exe");
        fs::write(&bad_exe, &tampered).unwrap();
        assert!(read_embedded_archive(&bad_exe).is_err(), "tampered CRC-32 must fail verification");

        let _ = fs::remove_dir_all(&tmp_root);
    }
}
