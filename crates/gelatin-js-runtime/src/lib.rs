//! `gelatin-js-runtime`: Native V8 (+ macOS/iOS JavaScriptCore architecture) JavaScript runtime
//! exposing thin W3C `navigator.gpu` over `wgpu 31.0.1` and zero-copy native SIMD bindings to
//! `gelatin-xform`, `gelatin-anim`, and Gelatin's native `cdylib` kernels with zero browser/Electron.

pub mod jsc_host;
pub mod v8_host;
pub mod webgpu_host;

pub use jsc_host::JsEngineKind;
pub use v8_host::{v8_version, GelatinJsRuntime};
pub use webgpu_host::{
    AdapterMetadata, BindGroupEntryInput, BindGroupLayoutTarget, BindResourceInput,
    ColorAttachmentInput, ComputePassCmd, ComputePassDescInput, DepthAttachmentInput,
    RenderBundleDescInput, RenderDrawCmd, RenderPassCmd, RenderPassDescInput,
    RenderPipelineDescInput, SamplerDescInput, VertexAttributeInput, VertexBufferLayoutInput,
    WebGpuHostState, WebGpuHostStats,
};

#[cfg(test)]
mod tests {
    use super::*;
    use gelatin_wgpu_host::shaders::SKY_WGSL;

    #[test]
    fn test_v8_navigator_gpu_and_zero_copy_xform_anim_kernels_cpu_only() {
        let mut rt = GelatinJsRuntime::new(WebGpuHostState::new_cpu_validated());

        // Inject canonical Gelatin SKY_WGSL into JS to prove live naga 31.0.1 shader validation
        // through W3C `navigator.gpu` + full WebGPU resource lifecycle + zero-copy xform/anim/DLL bindings!
        let escaped_wgsl = SKY_WGSL.replace('\\', "\\\\").replace('`', "\\`").replace("${", "\\${");
        let js = format!(
            r#"
(async () => {{
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();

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
        assert!(
            gpu.pipelines.get(&pipe_id).and_then(|p| p.gpu.as_ref()).is_some(),
            "PipelineRecord.gpu must be Some(wgpu::RenderPipeline) on live NativeHost"
        );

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
        assert!(
            gpu.bind_groups.get(&bg_id).and_then(|b| b.gpu.as_ref()).is_some(),
            "BindGroupRecord.gpu must be Some(wgpu::BindGroup) on live NativeHost"
        );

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
        assert!(
            gpu.bundles.get(&bundle_id).and_then(|b| b.gpu.as_ref()).is_some(),
            "RenderBundleRecord.gpu must be Some(wgpu::RenderBundle) on live NativeHost"
        );

        // 1. Direct RenderPass execution -> verify exact RGBA8 pixels
        let tex_a = gpu.create_texture("target_direct", 32, 32, "rgba8unorm");
        let enc_a = gpu.create_command_encoder("enc_direct");
        gpu.record_render_pass(
            enc_a,
            &RenderPassDescInput {
                label: String::from("direct_pass"),
                color_attachments: vec![ColorAttachmentInput {
                    texture_id: tex_a,
                    clear_color: Some([0.0, 0.0, 0.0, 1.0]),
                    store: true,
                }],
                depth_attachment: None,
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
        assert!((px_a[center] as i32 - 51).abs() <= 2, "direct R={}", px_a[center]);
        assert!((px_a[center + 1] as i32 - 204).abs() <= 2, "direct G={}", px_a[center + 1]);
        assert!((px_a[center + 2] as i32 - 102).abs() <= 2, "direct B={}", px_a[center + 2]);
        assert_eq!(px_a[center + 3], 255);

        // 2. RenderBundle execution (`execute_bundles`) with updated uniform color -> verify exact RGBA8 pixels
        let color_b: [f32; 4] = [0.9, 0.3, 0.1, 1.0];
        gpu.queue_write_buffer(ubo_id, 0, bytemuck::cast_slice(&color_b))
            .expect("write uniform color B");
        let tex_b = gpu.create_texture("target_bundle", 32, 32, "rgba8unorm");
        let enc_b = gpu.create_command_encoder("enc_bundle");
        gpu.record_render_pass(
            enc_b,
            &RenderPassDescInput {
                label: String::from("bundle_pass"),
                color_attachments: vec![ColorAttachmentInput {
                    texture_id: tex_b,
                    clear_color: Some([0.0, 0.0, 0.0, 1.0]),
                    store: true,
                }],
                depth_attachment: None,
                commands: vec![RenderPassCmd::ExecuteBundles { bundle_ids: vec![bundle_id] }],
            },
        )
        .expect("record bundle render pass");
        let cmd_b = gpu.finish_command_encoder(enc_b, 1, 1).expect("finish bundle enc");
        gpu.queue_submit(&[cmd_b]).expect("submit bundle cmd");

        let px_b = gpu.readback_texture_rgba8(tex_b).expect("readback bundle target");
        assert!((px_b[center] as i32 - 230).abs() <= 2, "bundle R={}", px_b[center]);
        assert!((px_b[center + 1] as i32 - 77).abs() <= 2, "bundle G={}", px_b[center + 1]);
        assert!((px_b[center + 2] as i32 - 26).abs() <= 2, "bundle B={}", px_b[center + 2]);
        assert_eq!(px_b[center + 3], 255);

        // 3. Real ComputePipeline + ComputePass + readback_buffer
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
        assert!(
            gpu.compute_pipelines.get(&cp_id).and_then(|p| p.gpu.as_ref()).is_some(),
            "ComputePipelineRecord.gpu must be Some(wgpu::ComputePipeline) on live NativeHost"
        );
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
        assert!(gpu.bind_groups.get(&cbg_id).and_then(|b| b.gpu.as_ref()).is_some());

        let enc_c = gpu.create_command_encoder("enc_compute");
        gpu.record_compute_pass(
            enc_c,
            &ComputePassDescInput {
                label: String::from("scale_pass"),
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
        assert_eq!(
            gpu.validation_errors(),
            0,
            "unexpected GPU validation error: {:?}",
            gpu.last_validation_error()
        );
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

struct VsIn {
  @location(0) pos: vec2f,
};

@vertex
fn vs_quad(in: VsIn) -> @builtin(position) vec4f {
  return vec4f(in.pos, 0.0, 1.0);
}

@fragment
fn fs_quad() -> @location(0) vec4f {
  return u_tint.rgba;
}
`;

  const sm = device.createShaderModule({ label: 'quad_wgsl', code: wgsl });
  const pipe = device.createRenderPipeline({
    label: 'quad_pipe',
    vertex: {
      module: sm,
      entryPoint: 'vs_quad',
      buffers: [{
        arrayStride: 8,
        stepMode: 'vertex',
        attributes: [{ format: 'float32x2', offset: 0, shaderLocation: 0 }],
      }],
    },
    fragment: {
      module: sm,
      entryPoint: 'fs_quad',
      targets: [{ format: 'rgba8unorm' }],
    },
    primitive: { topology: 'triangle-list' },
  });

  // Centered quad covering NDC [-0.5, 0.5]^2 so corners show clear color and center shows tinted quad!
  const verts = new Float32Array([
    -0.5, -0.5,
     0.5, -0.5,
     0.5,  0.5,
    -0.5,  0.5,
  ]);
  const indices = new Uint16Array([0, 1, 2, 0, 2, 3]);
  const tint = new Float32Array([0.8, 0.5, 0.2, 1.0]);

  const vb = device.createBuffer({ label: 'vb', size: verts.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  const ib = device.createBuffer({ label: 'ib', size: indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
  const ub = device.createBuffer({ label: 'ub', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(vb, 0, verts);
  device.queue.writeBuffer(ib, 0, indices);
  device.queue.writeBuffer(ub, 0, tint);

  const bg = device.createBindGroup({
    label: 'quad_bg',
    layout: pipe.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: ub } }],
  });

  const rbe = device.createRenderBundleEncoder({ label: 'quad_bundle', colorFormats: ['rgba8unorm'] });
  rbe.setPipeline(pipe);
  rbe.setBindGroup(0, bg);
  rbe.setVertexBuffer(0, vb);
  rbe.setIndexBuffer(ib, 'uint16');
  rbe.drawIndexed(6, 1, 0, 0, 0);
  const bundle = rbe.finish();

  const target = device.createTexture({ label: 'out_tex', size: [64, 64], format: 'rgba8unorm' });
  const enc = device.createCommandEncoder({ label: 'main_enc' });
  const pass = enc.beginRenderPass({
    label: 'main_pass',
    colorAttachments: [{
      view: target.createView(),
      loadOp: 'clear',
      clearValue: { r: 0.05, g: 0.1, b: 0.2, a: 1.0 },
      storeOp: 'store',
    }],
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
        eprintln!("[gelatin-js-runtime] Live V8 GPU pixel readback OK: {out}");

        // Confirm zero `gpu: None` stubs across all created pipelines, bind groups, and render bundles!
        assert_eq!(rt.gpu_host.pipelines.len(), 1);
        assert!(rt.gpu_host.pipelines.values().all(|p| p.gpu.is_some()));
        assert_eq!(rt.gpu_host.bind_groups.len(), 1);
        assert!(rt.gpu_host.bind_groups.values().all(|b| b.gpu.is_some()));
        assert_eq!(rt.gpu_host.bundles.len(), 1);
        assert!(rt.gpu_host.bundles.values().all(|b| b.gpu.is_some()));
        assert_eq!(
            rt.gpu_host.validation_errors(),
            0,
            "unexpected GPU validation error: {:?}",
            rt.gpu_host.last_validation_error()
        );

        assert!(out.contains("\"live\":true"), "expected live GPU: {out}");
        assert!(out.contains("\"byteLength\":16384"), "expected 64x64x4 readback: {out}");
        assert!(out.contains("\"validationErrors\":0"), "expected 0 validation errors: {out}");

        // Parse exact center & corner RGBA tuples from the JS result to assert real rasterized pixels!
        let center_start = out.find("\"center\":[").expect("center missing") + 10;
        let center_end = center_start + out[center_start..].find(']').unwrap();
        let center: Vec<i32> = out[center_start..center_end]
            .split(',')
            .map(|s| s.trim().parse().unwrap())
            .collect();
        let corner_start = out.find("\"corner\":[").expect("corner missing") + 10;
        let corner_end = corner_start + out[corner_start..].find(']').unwrap();
        let corner: Vec<i32> = out[corner_start..corner_end]
            .split(',')
            .map(|s| s.trim().parse().unwrap())
            .collect();

        assert!((center[0] - 204).abs() <= 2 && (center[1] - 128).abs() <= 2 && (center[2] - 51).abs() <= 2 && center[3] == 255, "center={center:?}");
        assert!((corner[0] - 13).abs() <= 2 && (corner[1] - 26).abs() <= 2 && (corner[2] - 51).abs() <= 2 && corner[3] == 255, "corner={corner:?}");
    }

    #[test]
    fn test_live_v8_sampler_texture_depth_and_compute_gpu_end_to_end() {
        use gelatin_wgpu_host::host::{HostConfig, NativeHost, SwapchainMode};
        use std::sync::Arc;

        let host = match NativeHost::new_headless(&HostConfig {
            width: 32,
            height: 32,
            present_mode: SwapchainMode::Immediate,
            title: String::from("Gelatin Live V8 Sampler+Depth+Compute Test"),
            require_timestamps: false,
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            backend: None,
        }) {
            Ok(h) => Arc::new(h),
            Err(e) => {
                eprintln!("[gelatin-js-runtime] skipping live GPU sampler/depth/compute test (no GPU adapter): {e}");
                return;
            }
        };

        let mut rt = GelatinJsRuntime::new(WebGpuHostState::with_native_host(host));
        let js = r#"
(async () => {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();

  // 1. Upload 2x2 RGBA8 texture (left=cyan, right=magenta) + real GPUSampler + texture_2d<f32> sampling + Reverse-Z depth32float!
  const srcTex = device.createTexture({ label: 'src_tex', size: [2, 2], format: 'rgba8unorm' });
  const texels = new Uint8Array([
    0, 255, 255, 255,   255, 0, 255, 255,
    0, 255, 255, 255,   255, 0, 255, 255,
  ]);
  device.queue.writeTexture({ texture: srcTex }, texels, { bytesPerRow: 8 }, { width: 2, height: 2 });
  const samp = device.createSampler({ label: 'nearest_clamp', magFilter: 'nearest', minFilter: 'nearest' });

  const sampleShader = device.createShaderModule({
    label: 'sample_depth_wgsl',
    code: `
      @group(0) @binding(0) var srcTex: texture_2d<f32>;
      @group(0) @binding(1) var srcSamp: sampler;
      struct VsIn { @location(0) pos: vec3<f32>, @location(1) uv: vec2<f32> };
      struct VsOut { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32> };
      @vertex fn vs_main(in: VsIn) -> VsOut {
        var o: VsOut;
        o.clip = vec4<f32>(in.pos, 1.0);
        o.uv = in.uv;
        return o;
      }
      @fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
        return textureSample(srcTex, srcSamp, in.uv);
      }
    `,
  });

  const samplePipe = device.createRenderPipeline({
    label: 'sample_depth_pipe',
    layout: 'auto',
    vertex: {
      module: sampleShader,
      entryPoint: 'vs_main',
      buffers: [{
        arrayStride: 20,
        attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' },
          { shaderLocation: 1, offset: 12, format: 'float32x2' },
        ],
      }],
    },
    fragment: { module: sampleShader, entryPoint: 'fs_main', targets: [{ format: 'rgba8unorm' }] },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater-equal' },
  });

  const sampleBg = device.createBindGroup({
    label: 'sample_bg',
    layout: samplePipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: srcTex.createView() },
      { binding: 1, resource: samp },
    ],
  });

  // Two fullscreen quads: FIRST draw front quad at Reverse-Z z=0.8 sampling left cyan texel (u=0.25),
  // SECOND draw back quad at Reverse-Z z=0.3 sampling right magenta texel (u=0.75).
  // With depthCompare='greater-equal' and depthClearValue=0.0, front cyan MUST occlude back magenta!
  const frontVerts = new Float32Array([
    -1, -1, 0.8, 0.25, 0.5,
     1, -1, 0.8, 0.25, 0.5,
     1,  1, 0.8, 0.25, 0.5,
    -1, -1, 0.8, 0.25, 0.5,
     1,  1, 0.8, 0.25, 0.5,
    -1,  1, 0.8, 0.25, 0.5,
  ]);
  const backVerts = new Float32Array([
    -1, -1, 0.3, 0.75, 0.5,
     1, -1, 0.3, 0.75, 0.5,
     1,  1, 0.3, 0.75, 0.5,
    -1, -1, 0.3, 0.75, 0.5,
     1,  1, 0.3, 0.75, 0.5,
    -1,  1, 0.3, 0.75, 0.5,
  ]);
  const vbFront = device.createBuffer({ label: 'vb_front', size: frontVerts.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  const vbBack = device.createBuffer({ label: 'vb_back', size: backVerts.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(vbFront, 0, frontVerts);
  device.queue.writeBuffer(vbBack, 0, backVerts);

  const colorOut = device.createTexture({ label: 'depth_color_out', size: [32, 32], format: 'rgba8unorm' });
  const depthTex = device.createTexture({ label: 'depth_tex', size: [32, 32], format: 'depth32float' });

  // 2. Real GPUComputePipeline from V8 JS: double each u32 element [10, 20, 30, 40] -> [20, 40, 60, 80]
  const compShader = device.createShaderModule({
    label: 'double_cs',
    code: `
      @group(0) @binding(0) var<storage, read_write> data: array<u32>;
      @compute @workgroup_size(4)
      fn cs_double(@builtin(global_invocation_id) gid: vec3<u32>) {
        if (gid.x < 4u) { data[gid.x] = data[gid.x] * 2u; }
      }
    `,
  });
  const compPipe = device.createComputePipeline({
    label: 'double_pipe',
    layout: 'auto',
    compute: { module: compShader, entryPoint: 'cs_double' },
  });
  const storageBuf = device.createBuffer({
    label: 'comp_storage',
    size: 16,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });
  const readBuf = device.createBuffer({
    label: 'comp_read',
    size: 16,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  device.queue.writeBuffer(storageBuf, 0, new Uint32Array([10, 20, 30, 40]));
  const compBg = device.createBindGroup({
    label: 'comp_bg',
    layout: compPipe.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: storageBuf } }],
  });

  const enc = device.createCommandEncoder({ label: 'combined_enc' });
  const rp = enc.beginRenderPass({
    label: 'depth_sample_pass',
    colorAttachments: [{ view: colorOut.createView(), loadOp: 'clear', clearValue: { r: 0, g: 0, b: 0, a: 1 }, storeOp: 'store' }],
    depthStencilAttachment: { view: depthTex.createView(), depthLoadOp: 'clear', depthClearValue: 0.0, depthStoreOp: 'store' },
  });
  rp.setPipeline(samplePipe);
  rp.setBindGroup(0, sampleBg);
  rp.setVertexBuffer(0, vbFront);
  rp.draw(6);
  rp.setVertexBuffer(0, vbBack);
  rp.draw(6);
  rp.end();

  const cp = enc.beginComputePass({ label: 'double_pass' });
  cp.setPipeline(compPipe);
  cp.setBindGroup(0, compBg);
  cp.dispatchWorkgroups(1, 1, 1);
  cp.end();
  enc.copyBufferToBuffer(storageBuf, 0, readBuf, 0, 16);

  device.queue.submit([enc.finish()]);

  const px = device.readbackTextureRgba8(colorOut);
  const mid = (16 * 32 + 16) * 4;
  const compBytes = device.readbackBuffer(readBuf);
  const compVals = Array.from(new Uint32Array(compBytes.buffer, compBytes.byteOffset, 4));
  return JSON.stringify({
    sampledPixel: [px[mid], px[mid + 1], px[mid + 2], px[mid + 3]],
    computeOut: compVals,
    validationErrors: device.validationErrors,
  });
})()
"#;

        let out = rt.eval_script(js).expect("live V8 sampler+depth+compute script failed");
        eprintln!("[gelatin-js-runtime] Live V8 Sampler+Depth+Compute OK: {out}");

        // Confirm zero `gpu: None` across ALL resource tables!
        assert_eq!(rt.gpu_host.samplers.len(), 1);
        assert!(rt.gpu_host.samplers.values().all(|s| s.gpu.is_some()));
        assert_eq!(rt.gpu_host.pipelines.len(), 1);
        assert!(rt.gpu_host.pipelines.values().all(|p| p.gpu.is_some()));
        assert_eq!(rt.gpu_host.compute_pipelines.len(), 1);
        assert!(rt.gpu_host.compute_pipelines.values().all(|p| p.gpu.is_some()));
        assert_eq!(rt.gpu_host.bind_groups.len(), 2);
        assert!(rt.gpu_host.bind_groups.values().all(|b| b.gpu.is_some()));
        assert_eq!(
            rt.gpu_host.validation_errors(),
            0,
            "unexpected GPU validation error: {:?}",
            rt.gpu_host.last_validation_error()
        );
        assert!(out.contains("\"sampledPixel\":[0,255,255,255]"), "front cyan quad must occlude back magenta: {out}");
        assert!(out.contains("\"computeOut\":[20,40,60,80]"), "compute pass must double u32 array: {out}");
        assert!(out.contains("\"validationErrors\":0"), "expected 0 validation errors: {out}");
    }
}
