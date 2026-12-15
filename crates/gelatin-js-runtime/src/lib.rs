//! `gelatin-js-runtime`: Native V8 (+ macOS/iOS JavaScriptCore architecture) JavaScript runtime
//! exposing thin W3C `navigator.gpu` over `wgpu 31.0.1` and zero-copy native SIMD bindings to
//! `gelatin-xform`, `gelatin-anim`, and Gelatin 4's native `cdylib` kernels with zero browser/Electron.

pub mod jsc_host;
pub mod v8_host;
pub mod webgpu_host;

pub use jsc_host::JsEngineKind;
pub use v8_host::{v8_version, GelatinJsRuntime};
pub use webgpu_host::{AdapterMetadata, WebGpuHostState, WebGpuHostStats};

#[cfg(test)]
mod tests {
    use super::*;
    use gelatin_wgpu_host::shaders::SKY_WGSL;

    #[test]
    fn test_v8_navigator_gpu_and_zero_copy_xform_anim_kernels_cpu_only() {
        let mut rt = GelatinJsRuntime::new(WebGpuHostState::new_cpu_validated());

        // Inject canonical Gelatin 4 SKY_WGSL into JS to prove live naga 31.0.1 shader validation
        // through W3C `navigator.gpu` + full WebGPU resource lifecycle + zero-copy xform/anim/DLL bindings!
        let escaped_wgsl = SKY_WGSL.replace('\\', "\\\\").replace('`', "\\`").replace("${", "\\${");
        let js = format!(
            r#"
(async () => {{
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();

  // 1. Validate canonical Gelatin 4 SKY_WGSL through W3C device.createShaderModule()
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

  // 5. Probe native Gelatin 4 DLL kernels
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
}
