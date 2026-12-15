//! Embedded Google V8 (`v8 158.1.0`) native runtime exposing:
//! 1. Thin W3C `navigator.gpu` (`GPUAdapter`, `GPUDevice`, `GPUQueue`, `GPUBuffer`, `GPUTexture`,
//!    `GPUShaderModule`, `GPURenderPipeline`, `GPUBindGroup`, `GPUCommandEncoder`, `GPURenderBundleEncoder`)
//!    backed directly by `WebGpuHostState` (`wgpu 31.0.1` + `naga 31.0.1`) with zero browser/Electron!
//! 2. Zero-copy `gelatinNative` bindings directly reading/writing V8 TypedArray backing stores
//!    (`v8::ArrayBufferView::data()`) into `gelatin_xform`, `gelatin_anim`, and native Gelatin 4 DLLs!

use std::ffi::c_void;
use std::path::Path;
use std::sync::{Once, OnceLock};
use std::time::Instant;

use gelatin_wgpu_host::kernels::{NativeKernelLib, GELATIN_ABI_VERSION};

use crate::webgpu_host::WebGpuHostState;

static V8_INIT: Once = Once::new();
static RUNTIME_EPOCH: OnceLock<Instant> = OnceLock::new();

fn monotonic_ms() -> f64 {
    RUNTIME_EPOCH
        .get_or_init(Instant::now)
        .elapsed()
        .as_secs_f64()
        * 1000.0
}

pub fn ensure_v8_initialized() {
    V8_INIT.call_once(|| {
        let platform = v8::new_default_platform(0, false).make_shared();
        v8::V8::initialize_platform(platform);
        v8::V8::initialize();
    });
}

pub fn v8_version() -> &'static str {
    v8::V8::get_version()
}

/// Extract `&mut WebGpuHostState` from a V8 callback's `v8::External` data slot.
#[inline]
unsafe fn host_from_args<'a>(args: &v8::FunctionCallbackArguments<'_>) -> &'a mut WebGpuHostState {
    let ext = v8::Local::<v8::External>::try_from(args.data())
        .expect("gelatin V8 host callback missing External data");
    &mut *(ext.value() as *mut WebGpuHostState)
}

/// Zero-copy slice view into a V8 TypedArray (`Float32Array`, `Int32Array`, `Uint32Array`, `Uint8Array`).
unsafe fn typed_array_slice<'a, T>(val: v8::Local<'_, v8::Value>) -> Option<&'a [T]> {
    let view = v8::Local::<v8::ArrayBufferView>::try_from(val).ok()?;
    let byte_len = view.byte_length();
    let elem_size = std::mem::size_of::<T>();
    if elem_size == 0 || byte_len % elem_size != 0 {
        return None;
    }
    let ptr = view.data();
    if ptr.is_null() {
        return Some(&[]);
    }
    Some(std::slice::from_raw_parts(ptr as *const T, byte_len / elem_size))
}

/// Zero-copy mutable slice view into a V8 TypedArray backing store.
unsafe fn typed_array_slice_mut<'a, T>(val: v8::Local<'_, v8::Value>) -> Option<&'a mut [T]> {
    let view = v8::Local::<v8::ArrayBufferView>::try_from(val).ok()?;
    let byte_len = view.byte_length();
    let elem_size = std::mem::size_of::<T>();
    if elem_size == 0 || byte_len % elem_size != 0 {
        return None;
    }
    let ptr = view.data();
    if ptr.is_null() {
        return Some(&mut []);
    }
    Some(std::slice::from_raw_parts_mut(ptr as *mut T, byte_len / elem_size))
}

fn set_prop(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    key: &str,
    val: v8::Local<'_, v8::Value>,
) {
    let k = v8::String::new(scope, key).unwrap();
    obj.set(scope, k.into(), val);
}

fn bind_fn(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    name: &str,
    ext: v8::Local<'_, v8::External>,
    cb: impl v8::MapFnTo<v8::FunctionCallback>,
) {
    let f = v8::Function::builder(cb)
        .data(ext.into())
        .build(scope)
        .expect("v8::Function::builder failed");
    set_prop(scope, obj, name, f.into());
}

// ============================================================================
// Native V8 Callbacks — W3C `navigator.gpu` Bridge (`__gelatinGpuOps`)
// ============================================================================

fn op_adapter_info(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let meta = host.adapter_metadata();
    let out = v8::Object::new(scope);
    let name = v8::String::new(scope, &meta.name).unwrap();
    let backend = v8::String::new(scope, &meta.backend).unwrap();
    let live = v8::Boolean::new(scope, meta.is_live_gpu);
    let ts = v8::Boolean::new(scope, meta.has_timestamp_query);
    set_prop(scope, out, "name", name.into());
    set_prop(scope, out, "backend", backend.into());
    set_prop(scope, out, "isLiveGpu", live.into());
    set_prop(scope, out, "hasTimestampQuery", ts.into());
    rv.set(out.into());
}

fn op_create_buffer(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let label = args.get(0).to_rust_string_lossy(scope);
    let size = args.get(1).number_value(scope).unwrap_or(0.0).max(0.0) as u64;
    let usage = args.get(2).uint32_value(scope).unwrap_or(0);
    let id = host.create_buffer(&label, size, usage);
    rv.set(v8::Integer::new_from_unsigned(scope, id).into());
}

fn op_write_buffer(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let buf_id = args.get(0).uint32_value(scope).unwrap_or(0);
    let offset = args.get(1).number_value(scope).unwrap_or(0.0).max(0.0) as u64;
    let slice = match unsafe { typed_array_slice::<u8>(args.get(2)) } {
        Some(s) => s,
        None => {
            let msg = v8::String::new(scope, "writeBuffer requires an ArrayBufferView").unwrap();
            let err = v8::Exception::type_error(scope, msg);
            scope.throw_exception(err);
            return;
        }
    };
    if let Err(e) = host.queue_write_buffer(buf_id, offset, slice) {
        let msg = v8::String::new(scope, &e).unwrap();
        let err = v8::Exception::error(scope, msg);
        scope.throw_exception(err);
        return;
    }
    rv.set(v8::Boolean::new(scope, true).into());
}

fn op_create_texture(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let label = args.get(0).to_rust_string_lossy(scope);
    let w = args.get(1).uint32_value(scope).unwrap_or(1);
    let h = args.get(2).uint32_value(scope).unwrap_or(1);
    let fmt = args.get(3).to_rust_string_lossy(scope);
    let id = host.create_texture(&label, w, h, &fmt);
    rv.set(v8::Integer::new_from_unsigned(scope, id).into());
}

fn op_create_shader_module(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let label = args.get(0).to_rust_string_lossy(scope);
    let code = args.get(1).to_rust_string_lossy(scope);
    match host.create_shader_module(&label, &code) {
        Ok((id, eps)) => {
            let out = v8::Object::new(scope);
            let id_v = v8::Integer::new_from_unsigned(scope, id);
            set_prop(scope, out, "id", id_v.into());
            let arr = v8::Array::new(scope, eps.len() as i32);
            for (i, ep) in eps.iter().enumerate() {
                let s = v8::String::new(scope, ep).unwrap();
                arr.set_index(scope, i as u32, s.into());
            }
            set_prop(scope, out, "entryPoints", arr.into());
            rv.set(out.into());
        }
        Err(e) => {
            let msg = v8::String::new(scope, &e).unwrap();
            let err = v8::Exception::error(scope, msg);
            scope.throw_exception(err);
        }
    }
}

fn op_create_render_pipeline(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let label = args.get(0).to_rust_string_lossy(scope);
    let shader_id = args.get(1).uint32_value(scope).unwrap_or(0);
    match host.create_render_pipeline(&label, shader_id) {
        Ok(id) => rv.set(v8::Integer::new_from_unsigned(scope, id).into()),
        Err(e) => {
            let msg = v8::String::new(scope, &e).unwrap();
            let err = v8::Exception::error(scope, msg);
            scope.throw_exception(err);
        }
    }
}

fn op_create_bind_group(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let label = args.get(0).to_rust_string_lossy(scope);
    let count = args.get(1).uint32_value(scope).unwrap_or(0) as usize;
    let id = host.create_bind_group(&label, count);
    rv.set(v8::Integer::new_from_unsigned(scope, id).into());
}

fn op_finish_render_bundle(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let label = args.get(0).to_rust_string_lossy(scope);
    let draws = args.get(1).uint32_value(scope).unwrap_or(0);
    let id = host.finish_render_bundle(&label, draws);
    rv.set(v8::Integer::new_from_unsigned(scope, id).into());
}

fn op_create_command_encoder(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let label = args.get(0).to_rust_string_lossy(scope);
    let id = host.create_command_encoder(&label);
    rv.set(v8::Integer::new_from_unsigned(scope, id).into());
}

fn op_finish_command_encoder(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let enc_id = args.get(0).uint32_value(scope).unwrap_or(0);
    let passes = args.get(1).uint32_value(scope).unwrap_or(0);
    let bundles = args.get(2).uint32_value(scope).unwrap_or(0);
    match host.finish_command_encoder(enc_id, passes, bundles) {
        Ok(id) => rv.set(v8::Integer::new_from_unsigned(scope, id).into()),
        Err(e) => {
            let msg = v8::String::new(scope, &e).unwrap();
            let err = v8::Exception::error(scope, msg);
            scope.throw_exception(err);
        }
    }
}

fn op_queue_submit(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let mut ids = Vec::new();
    if let Ok(arr) = v8::Local::<v8::Array>::try_from(args.get(0)) {
        for i in 0..arr.length() {
            if let Some(el) = arr.get_index(scope, i) {
                if let Some(v) = el.uint32_value(scope) {
                    ids.push(v);
                }
            }
        }
    }
    match host.queue_submit(&ids) {
        Ok(total) => rv.set(v8::Integer::new_from_unsigned(scope, total).into()),
        Err(e) => {
            let msg = v8::String::new(scope, &e).unwrap();
            let err = v8::Exception::error(scope, msg);
            scope.throw_exception(err);
        }
    }
}

// ============================================================================
// Native V8 Callbacks — Zero-Copy `gelatinNative` SIMD Kernels
// ============================================================================

fn op_abi_version(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    rv.set(v8::Integer::new_from_unsigned(scope, GELATIN_ABI_VERSION).into());
}

fn op_v8_version(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let s = v8::String::new(scope, v8_version()).unwrap();
    rv.set(s.into());
}

fn op_now_ms(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    rv.set(v8::Number::new(scope, monotonic_ms()).into());
}

fn op_console_log(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    _rv: v8::ReturnValue<v8::Value>,
) {
    let level = args.get(0).to_rust_string_lossy(scope);
    let msg = args.get(1).to_rust_string_lossy(scope);
    match level.as_str() {
        "error" => eprintln!("[gelatin-native][error] {msg}"),
        "warn" => eprintln!("[gelatin-native][warn] {msg}"),
        _ => println!("{msg}"),
    }
}

fn op_xform_compose_trs(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let ok = unsafe {
        match (
            typed_array_slice::<f32>(args.get(0)),
            typed_array_slice::<f32>(args.get(1)),
            typed_array_slice::<f32>(args.get(2)),
            typed_array_slice_mut::<f32>(args.get(3)),
        ) {
            (Some(p), Some(q), Some(s), Some(out)) if p.len() >= 3 && q.len() >= 4 && s.len() >= 3 && out.len() >= 16 => {
                gelatin_xform::compose_trs_into(p, q, s, out);
                true
            }
            _ => false,
        }
    };
    rv.set(v8::Boolean::new(scope, ok).into());
}

fn op_xform_update_hierarchy(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let count = args.get(0).uint32_value(scope).unwrap_or(0) as usize;
    let updated = unsafe {
        match (
            typed_array_slice::<i32>(args.get(1)),
            typed_array_slice::<u32>(args.get(2)),
            typed_array_slice_mut::<u32>(args.get(3)),
            typed_array_slice_mut::<u32>(args.get(4)),
            typed_array_slice::<f32>(args.get(5)),
            typed_array_slice::<f32>(args.get(6)),
            typed_array_slice::<f32>(args.get(7)),
            typed_array_slice_mut::<f32>(args.get(8)),
            typed_array_slice_mut::<f32>(args.get(9)),
        ) {
            (
                Some(parents),
                Some(topo),
                Some(dirty),
                Some(w_dirty),
                Some(pos),
                Some(quat),
                Some(scl),
                Some(local),
                Some(world),
            ) => gelatin_xform::update_hierarchy_slice(
                count, true, true, parents, topo, dirty, w_dirty, pos, quat, scl, local, world,
            ),
            _ => 0,
        }
    };
    rv.set(v8::Integer::new_from_unsigned(scope, updated).into());
}

fn op_anim_compute_skin(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let written = unsafe {
        match (
            typed_array_slice::<i32>(args.get(0)),
            typed_array_slice::<f32>(args.get(1)),
            typed_array_slice::<f32>(args.get(2)),
            typed_array_slice::<f32>(args.get(3)),
            typed_array_slice_mut::<f32>(args.get(4)),
            typed_array_slice::<u32>(args.get(5)),
            typed_array_slice::<f32>(args.get(6)),
            typed_array_slice_mut::<f32>(args.get(7)),
        ) {
            (Some(parents), Some(pos), Some(rot), Some(scl), Some(world), Some(joints), Some(ibm), Some(out)) => {
                gelatin_anim::compute_skin_matrices(parents, None, pos, rot, scl, world, joints, ibm, None, out) as u32
            }
            _ => 0,
        }
    };
    rv.set(v8::Integer::new_from_unsigned(scope, written).into());
}

fn op_anim_blend_morphs(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let v_count = args.get(0).uint32_value(scope).unwrap_or(0) as usize;
    let renorm = args.get(8).boolean_value(scope);
    let active = unsafe {
        match (
            typed_array_slice::<f32>(args.get(1)),
            typed_array_slice::<f32>(args.get(2)),
            typed_array_slice::<f32>(args.get(3)),
            typed_array_slice::<f32>(args.get(4)),
            typed_array_slice::<f32>(args.get(5)),
            typed_array_slice_mut::<f32>(args.get(6)),
            typed_array_slice_mut::<f32>(args.get(7)),
        ) {
            (Some(bp), Some(bn), Some(dp), Some(dn), Some(w), Some(op), Some(on)) => {
                gelatin_anim::blend_morph_targets(v_count, bp, bn, dp, dn, w, op, on, renorm) as u32
            }
            _ => 0,
        }
    };
    rv.set(v8::Integer::new_from_unsigned(scope, active).into());
}

fn op_probe_native_dlls(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let out = v8::Object::new(scope);
    for kind in ["bvh", "meshlet", "solid", "spatial", "terrain"] {
        let ver = NativeKernelLib::find_kernel(kind)
            .and_then(|p| NativeKernelLib::open(&p).ok())
            .and_then(|lib| lib.abi_version().ok())
            .unwrap_or(0);
        let v = v8::Integer::new_from_unsigned(scope, ver);
        set_prop(scope, out, kind, v.into());
    }
    rv.set(out.into());
}

// ============================================================================
// W3C `navigator.gpu` JS Facade Installed at Context Bootstrap
// ============================================================================

const W3C_NAVIGATOR_GPU_BOOTSTRAP_JS: &str = r#"
(() => {
  const ops = globalThis.__gelatinGpuOps;
  globalThis.GPUBufferUsage = Object.freeze({
    MAP_READ: 0x0001, MAP_WRITE: 0x0002, COPY_SRC: 0x0004, COPY_DST: 0x0008,
    INDEX: 0x0010, VERTEX: 0x0020, UNIFORM: 0x0040, STORAGE: 0x0080,
    INDIRECT: 0x0100, QUERY_RESOLVE: 0x0200,
  });
  globalThis.GPUTextureUsage = Object.freeze({
    COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04,
    STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: 0x10,
  });
  globalThis.GPUShaderStage = Object.freeze({ VERTEX: 0x1, FRAGMENT: 0x2, COMPUTE: 0x4 });
  globalThis.GPUMapMode = Object.freeze({ READ: 0x1, WRITE: 0x2 });

  class GPUBuffer {
    constructor(id, size, usage, label) { this._id = id; this.size = size; this.usage = usage; this.label = label; }
    destroy() {}
  }
  class GPUTextureView {
    constructor(tex, label) { this._texture = tex; this.label = label || ''; }
  }
  class GPUTexture {
    constructor(id, width, height, format, label) {
      this._id = id; this.width = width; this.height = height; this.format = format; this.label = label;
    }
    createView(desc = {}) { return new GPUTextureView(this, desc.label); }
    destroy() {}
  }
  class GPUShaderModule {
    constructor(id, entryPoints, label) { this._id = id; this.entryPoints = entryPoints; this.label = label; }
    getCompilationInfo() { return Promise.resolve({ messages: [] }); }
  }
  class GPURenderPipeline {
    constructor(id, label) { this._id = id; this.label = label; }
    getBindGroupLayout(index) { return { _pipelineId: this._id, _groupIndex: index }; }
  }
  class GPUBindGroup {
    constructor(id, label) { this._id = id; this.label = label; }
  }
  class GPURenderBundle {
    constructor(id, drawCalls, label) { this._id = id; this.drawCalls = drawCalls; this.label = label; }
  }
  class GPURenderBundleEncoder {
    constructor(label) { this.label = label || ''; this._draws = 0; }
    setPipeline() {}
    setBindGroup() {}
    setVertexBuffer() {}
    setIndexBuffer() {}
    draw() { this._draws++; }
    drawIndexed() { this._draws++; }
    finish(desc = {}) {
      const lbl = desc.label || this.label;
      return new GPURenderBundle(ops.finishRenderBundle(lbl, this._draws), this._draws, lbl);
    }
  }
  class GPUCommandBuffer {
    constructor(id, label) { this._id = id; this.label = label; }
  }
  class GPURenderPassEncoder {
    constructor(enc) { this._enc = enc; }
    setPipeline() {}
    setBindGroup() {}
    setVertexBuffer() {}
    setIndexBuffer() {}
    draw() {}
    drawIndexed() {}
    executeBundles(bundles) { this._enc._bundles += (bundles ? bundles.length : 0); }
    end() {}
  }
  class GPUCommandEncoder {
    constructor(id, label) { this._id = id; this.label = label || ''; this._passes = 0; this._bundles = 0; }
    beginRenderPass() { this._passes++; return new GPURenderPassEncoder(this); }
    copyBufferToBuffer() {}
    copyTextureToBuffer() {}
    finish(desc = {}) {
      const cmdId = ops.finishCommandEncoder(this._id, this._passes, this._bundles);
      return new GPUCommandBuffer(cmdId, desc.label || this.label);
    }
  }
  class GPUQueue {
    writeBuffer(buf, offset, data) { return ops.writeBuffer(buf._id, offset || 0, data); }
    submit(cmds) { return ops.queueSubmit((cmds || []).map((c) => c._id)); }
    onSubmittedWorkDone() { return Promise.resolve(); }
  }
  class GPUDevice {
    constructor(info) { this.label = info.name; this.queue = new GPUQueue(); this.features = new Set(info.hasTimestampQuery ? ['timestamp-query'] : []); }
    createBuffer(desc) {
      const lbl = desc.label || '';
      return new GPUBuffer(ops.createBuffer(lbl, desc.size || 0, desc.usage || 0), desc.size || 0, desc.usage || 0, lbl);
    }
    createTexture(desc) {
      const lbl = desc.label || '';
      const sz = desc.size || { width: 1, height: 1 };
      const w = Array.isArray(sz) ? sz[0] : (sz.width || 1);
      const h = Array.isArray(sz) ? (sz[1] || 1) : (sz.height || 1);
      const fmt = desc.format || 'rgba8unorm';
      return new GPUTexture(ops.createTexture(lbl, w, h, fmt), w, h, fmt, lbl);
    }
    createShaderModule(desc) {
      const lbl = desc.label || '';
      const res = ops.createShaderModule(lbl, desc.code || '');
      return new GPUShaderModule(res.id, res.entryPoints, lbl);
    }
    createRenderPipeline(desc) {
      const lbl = desc.label || '';
      const smId = desc.vertex?.module?._id || 0;
      return new GPURenderPipeline(ops.createRenderPipeline(lbl, smId), lbl);
    }
    createBindGroup(desc) {
      const lbl = desc.label || '';
      const count = Array.isArray(desc.entries) ? desc.entries.length : 0;
      return new GPUBindGroup(ops.createBindGroup(lbl, count), lbl);
    }
    createRenderBundleEncoder(desc = {}) { return new GPURenderBundleEncoder(desc.label); }
    createCommandEncoder(desc = {}) {
      const lbl = desc.label || '';
      return new GPUCommandEncoder(ops.createCommandEncoder(lbl), lbl);
    }
    destroy() {}
  }
  class GPUAdapter {
    constructor(info) { this.info = info; this.features = new Set(info.hasTimestampQuery ? ['timestamp-query'] : []); }
    requestDevice() { return Promise.resolve(new GPUDevice(this.info)); }
  }
  globalThis.navigator = globalThis.navigator || {};
  globalThis.navigator.gpu = {
    requestAdapter() { return Promise.resolve(new GPUAdapter(ops.adapterInfo())); },
    getPreferredCanvasFormat() { return 'bgra8unorm'; },
  };
  globalThis.performance = globalThis.performance || {
    now() { return gelatinNative.nowMs(); },
  };
  globalThis.console = globalThis.console || {
    log(...a) { gelatinNative._log('log', a.map(String).join(' ')); },
    warn(...a) { gelatinNative._log('warn', a.map(String).join(' ')); },
    error(...a) { gelatinNative._log('error', a.map(String).join(' ')); },
  };
  globalThis.requestAnimationFrame = globalThis.requestAnimationFrame || ((cb) => {
    Promise.resolve().then(() => cb(performance.now()));
    return 1;
  });
})();
"#;

/// Embedded native V8 runtime owning an isolate, `WebGpuHostState`, and zero-copy `gelatinNative` hooks.
pub struct GelatinJsRuntime {
    isolate: v8::OwnedIsolate,
    // Heap-pinned so raw `*mut c_void` stored inside V8 `External` remains valid for the isolate's lifetime.
    pub gpu_host: Box<WebGpuHostState>,
}

impl GelatinJsRuntime {
    pub fn new(gpu_host: WebGpuHostState) -> Self {
        ensure_v8_initialized();
        let isolate = v8::Isolate::new(v8::CreateParams::default());
        Self {
            isolate,
            gpu_host: Box::new(gpu_host),
        }
    }

    /// Evaluate a JS program with `navigator.gpu` + `gelatinNative` installed, draining all Promise microtasks
    /// and returning the stringified result (or resolving a returned top-level Promise).
    pub fn eval_script(&mut self, source: &str) -> Result<String, String> {
        let host_ptr: *mut c_void = (&mut *self.gpu_host as *mut WebGpuHostState) as *mut c_void;

        v8::scope!(let handle_scope, &mut self.isolate);
        let context = v8::Context::new(handle_scope, Default::default());
        let scope = &mut v8::ContextScope::new(handle_scope, context);

        let global = context.global(scope);
        let ext = v8::External::new(scope, host_ptr);

        // Install `__gelatinGpuOps` backing `navigator.gpu`
        let gpu_ops = v8::Object::new(scope);
        bind_fn(scope, gpu_ops, "adapterInfo", ext, op_adapter_info);
        bind_fn(scope, gpu_ops, "createBuffer", ext, op_create_buffer);
        bind_fn(scope, gpu_ops, "writeBuffer", ext, op_write_buffer);
        bind_fn(scope, gpu_ops, "createTexture", ext, op_create_texture);
        bind_fn(scope, gpu_ops, "createShaderModule", ext, op_create_shader_module);
        bind_fn(scope, gpu_ops, "createRenderPipeline", ext, op_create_render_pipeline);
        bind_fn(scope, gpu_ops, "createBindGroup", ext, op_create_bind_group);
        bind_fn(scope, gpu_ops, "finishRenderBundle", ext, op_finish_render_bundle);
        bind_fn(scope, gpu_ops, "createCommandEncoder", ext, op_create_command_encoder);
        bind_fn(scope, gpu_ops, "finishCommandEncoder", ext, op_finish_command_encoder);
        bind_fn(scope, gpu_ops, "queueSubmit", ext, op_queue_submit);
        set_prop(scope, global, "__gelatinGpuOps", gpu_ops.into());

        // Install zero-copy `gelatinNative` SIMD bridge
        let native = v8::Object::new(scope);
        bind_fn(scope, native, "abiVersion", ext, op_abi_version);
        bind_fn(scope, native, "v8Version", ext, op_v8_version);
        bind_fn(scope, native, "nowMs", ext, op_now_ms);
        bind_fn(scope, native, "_log", ext, op_console_log);

        let xform = v8::Object::new(scope);
        bind_fn(scope, xform, "composeTrs", ext, op_xform_compose_trs);
        bind_fn(scope, xform, "updateHierarchy", ext, op_xform_update_hierarchy);
        set_prop(scope, native, "xform", xform.into());

        let anim = v8::Object::new(scope);
        bind_fn(scope, anim, "computeSkin", ext, op_anim_compute_skin);
        bind_fn(scope, anim, "blendMorphs", ext, op_anim_blend_morphs);
        set_prop(scope, native, "anim", anim.into());

        let kernels = v8::Object::new(scope);
        bind_fn(scope, kernels, "probeNativeDlls", ext, op_probe_native_dlls);
        set_prop(scope, native, "kernels", kernels.into());

        set_prop(scope, global, "gelatinNative", native.into());

        // Bootstrap W3C `navigator.gpu` classes
        {
            let boot_str = v8::String::new(scope, W3C_NAVIGATOR_GPU_BOOTSTRAP_JS).unwrap();
            let boot_script = v8::Script::compile(scope, boot_str, None)
                .ok_or("failed to compile W3C navigator.gpu bootstrap")?;
            boot_script
                .run(scope)
                .ok_or("failed to run W3C navigator.gpu bootstrap")?;
        }

        // Run user script inside a TryCatch scope
        v8::tc_scope!(let tc, scope);
        let code = v8::String::new(tc, source).ok_or("invalid UTF-8 JS source")?;
        let script = match v8::Script::compile(tc, code, None) {
            Some(s) => s,
            None => {
                let msg = tc
                    .exception()
                    .and_then(|e| e.to_string(tc))
                    .map(|s| s.to_rust_string_lossy(tc))
                    .unwrap_or_else(|| "JS compile error".to_string());
                return Err(msg);
            }
        };
        let result = match script.run(tc) {
            Some(v) => v,
            None => {
                let msg = tc
                    .exception()
                    .and_then(|e| e.to_string(tc))
                    .map(|s| s.to_rust_string_lossy(tc))
                    .unwrap_or_else(|| "JS runtime error".to_string());
                return Err(msg);
            }
        };
        tc.perform_microtask_checkpoint();

        if let Ok(promise) = v8::Local::<v8::Promise>::try_from(result) {
            match promise.state() {
                v8::PromiseState::Fulfilled => {
                    let val = promise.result(tc);
                    Ok(val.to_rust_string_lossy(tc))
                }
                v8::PromiseState::Rejected => {
                    let reason = promise.result(tc);
                    Err(format!("Unhandled promise rejection: {}", reason.to_rust_string_lossy(tc)))
                }
                v8::PromiseState::Pending => Err("Top-level Promise remained pending".into()),
            }
        } else {
            Ok(result.to_rust_string_lossy(tc))
        }
    }

    /// Load and evaluate a `.js`/`.mjs` entry file inside the embedded V8 runtime.
    /// Automatically strips `export default`/`export ` markers and wraps top-level `await`
    /// so standalone Gelatin JS/TS bundles execute directly without Electron or a browser.
    pub fn eval_entry_file(&mut self, path: &Path, config_json: &str) -> Result<String, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read entry '{}': {e}", path.display()))?;
        let cleaned = strip_simple_esm_exports(&raw);
        let wrapped = format!(
            "globalThis.GELATIN_CONFIG = {config_json};\n(async () => {{\n{cleaned}\n}})()"
        );
        self.eval_script(&wrapped)
    }
}

fn strip_simple_esm_exports(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("export default ") {
            out.push_str("return ");
            out.push_str(rest);
        } else if let Some(rest) = trimmed.strip_prefix("export ") {
            out.push_str(rest);
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    out
}
