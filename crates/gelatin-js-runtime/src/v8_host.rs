//! Embedded Google V8 (`v8 158.1.0`) native runtime exposing:
//! 1. Thin W3C `navigator.gpu` (`GPUAdapter`, `GPUDevice`, `GPUQueue`, `GPUBuffer`, `GPUTexture`,
//!    `GPUShaderModule`, `GPURenderPipeline`, `GPUBindGroup`, `GPUCommandEncoder`, `GPURenderBundleEncoder`)
//!    backed directly by `WebGpuHostState` (`wgpu 31.0.1` + `naga 31.0.1`) with zero browser/Electron!
//! 2. Zero-copy `gelatinNative` bindings directly reading/writing V8 TypedArray backing stores
//!    (`v8::ArrayBufferView::data()`) into `gelatin_xform`, `gelatin_anim`, and native Gelatin DLLs!

use std::ffi::c_void;
use std::path::Path;
use std::sync::{Once, OnceLock};
use std::time::Instant;

use gelatin_wgpu_host::kernels::{NativeKernelLib, GELATIN_ABI_VERSION};

use crate::webgpu_host::{
    BindGroupEntryInput, BindGroupLayoutTarget, BindResourceInput, ColorAttachmentInput,
    ComputePassCmd, ComputePassDescInput, DepthAttachmentInput, RenderBundleDescInput,
    RenderDrawCmd, RenderPassCmd, RenderPassDescInput, RenderPipelineDescInput, SamplerDescInput,
    VertexAttributeInput, VertexBufferLayoutInput, WebGpuHostState,
};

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

fn get_prop<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    obj: v8::Local<'_, v8::Object>,
    key: &str,
) -> Option<v8::Local<'s, v8::Value>> {
    let k = v8::String::new(scope, key)?;
    let v = obj.get(scope, k.into())?;
    if v.is_undefined() || v.is_null() {
        None
    } else {
        Some(v)
    }
}

fn get_str_prop(scope: &mut v8::PinScope<'_, '_>, obj: v8::Local<'_, v8::Object>, key: &str) -> Option<String> {
    get_prop(scope, obj, key).map(|v| v.to_rust_string_lossy(scope))
}

fn get_u32_prop(scope: &mut v8::PinScope<'_, '_>, obj: v8::Local<'_, v8::Object>, key: &str) -> Option<u32> {
    get_prop(scope, obj, key).and_then(|v| v.uint32_value(scope))
}

fn get_i32_prop(scope: &mut v8::PinScope<'_, '_>, obj: v8::Local<'_, v8::Object>, key: &str) -> Option<i32> {
    get_prop(scope, obj, key).and_then(|v| v.int32_value(scope))
}

fn get_u64_prop(scope: &mut v8::PinScope<'_, '_>, obj: v8::Local<'_, v8::Object>, key: &str) -> Option<u64> {
    get_prop(scope, obj, key)
        .and_then(|v| v.number_value(scope))
        .map(|n| n.max(0.0) as u64)
}

fn get_f64_prop(scope: &mut v8::PinScope<'_, '_>, obj: v8::Local<'_, v8::Object>, key: &str) -> Option<f64> {
    get_prop(scope, obj, key).and_then(|v| v.number_value(scope))
}

fn get_bool_prop(scope: &mut v8::PinScope<'_, '_>, obj: v8::Local<'_, v8::Object>, key: &str) -> Option<bool> {
    get_prop(scope, obj, key).map(|v| v.boolean_value(scope))
}

fn throw_js_error(scope: &mut v8::PinScope<'_, '_>, msg: &str) {
    let s = v8::String::new(scope, msg).unwrap();
    let err = v8::Exception::error(scope, s);
    scope.throw_exception(err);
}

fn parse_draw_cmd_from_js(
    scope: &mut v8::PinScope<'_, '_>,
    cmd_obj: v8::Local<'_, v8::Object>,
) -> Result<RenderDrawCmd, String> {
    let op = get_str_prop(scope, cmd_obj, "op").unwrap_or_default();
    match op.as_str() {
        "setPipeline" => Ok(RenderDrawCmd::SetPipeline {
            pipeline_id: get_u32_prop(scope, cmd_obj, "pipelineId").unwrap_or(0),
        }),
        "setBindGroup" => Ok(RenderDrawCmd::SetBindGroup {
            group_index: get_u32_prop(scope, cmd_obj, "index").unwrap_or(0),
            bind_group_id: get_u32_prop(scope, cmd_obj, "bindGroupId").unwrap_or(0),
        }),
        "setVertexBuffer" => Ok(RenderDrawCmd::SetVertexBuffer {
            slot: get_u32_prop(scope, cmd_obj, "slot").unwrap_or(0),
            buffer_id: get_u32_prop(scope, cmd_obj, "bufferId").unwrap_or(0),
            offset: get_u64_prop(scope, cmd_obj, "offset").unwrap_or(0),
            size: get_u64_prop(scope, cmd_obj, "size"),
        }),
        "setIndexBuffer" => Ok(RenderDrawCmd::SetIndexBuffer {
            buffer_id: get_u32_prop(scope, cmd_obj, "bufferId").unwrap_or(0),
            format: get_str_prop(scope, cmd_obj, "format").unwrap_or_else(|| String::from("uint32")),
            offset: get_u64_prop(scope, cmd_obj, "offset").unwrap_or(0),
            size: get_u64_prop(scope, cmd_obj, "size"),
        }),
        "draw" => Ok(RenderDrawCmd::Draw {
            vertex_count: get_u32_prop(scope, cmd_obj, "vertexCount").unwrap_or(0),
            instance_count: get_u32_prop(scope, cmd_obj, "instanceCount").unwrap_or(1),
            first_vertex: get_u32_prop(scope, cmd_obj, "firstVertex").unwrap_or(0),
            first_instance: get_u32_prop(scope, cmd_obj, "firstInstance").unwrap_or(0),
        }),
        "drawIndexed" => Ok(RenderDrawCmd::DrawIndexed {
            index_count: get_u32_prop(scope, cmd_obj, "indexCount").unwrap_or(0),
            instance_count: get_u32_prop(scope, cmd_obj, "instanceCount").unwrap_or(1),
            first_index: get_u32_prop(scope, cmd_obj, "firstIndex").unwrap_or(0),
            base_vertex: get_i32_prop(scope, cmd_obj, "baseVertex").unwrap_or(0),
            first_instance: get_u32_prop(scope, cmd_obj, "firstInstance").unwrap_or(0),
        }),
        other => Err(format!("unknown render command op '{other}'")),
    }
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

fn op_write_texture(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let tex_id = args.get(0).uint32_value(scope).unwrap_or(0);
    let slice = match unsafe { typed_array_slice::<u8>(args.get(1)) } {
        Some(s) => s,
        None => {
            let msg = v8::String::new(scope, "writeTexture requires an ArrayBufferView").unwrap();
            let err = v8::Exception::type_error(scope, msg);
            scope.throw_exception(err);
            return;
        }
    };
    let bytes_per_row = args.get(2).uint32_value(scope).unwrap_or(4);
    let width = args.get(3).uint32_value(scope).unwrap_or(1);
    let height = args.get(4).uint32_value(scope).unwrap_or(1);
    if let Err(e) = host.queue_write_texture(tex_id, slice, bytes_per_row, Some(height.max(1)), width, height) {
        throw_js_error(scope, &e);
        return;
    }
    rv.set(v8::Boolean::new(scope, true).into());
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

fn op_create_sampler(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let mut desc = SamplerDescInput::default();
    if let Ok(obj) = v8::Local::<v8::Object>::try_from(args.get(0)) {
        if let Some(s) = get_str_prop(scope, obj, "label") { desc.label = s; }
        if let Some(s) = get_str_prop(scope, obj, "magFilter") { desc.mag_filter = s; }
        if let Some(s) = get_str_prop(scope, obj, "minFilter") { desc.min_filter = s; }
        if let Some(s) = get_str_prop(scope, obj, "mipmapFilter") { desc.mipmap_filter = s; }
        if let Some(s) = get_str_prop(scope, obj, "addressModeU") { desc.address_mode_u = s; }
        if let Some(s) = get_str_prop(scope, obj, "addressModeV") { desc.address_mode_v = s; }
        if let Some(s) = get_str_prop(scope, obj, "addressModeW") { desc.address_mode_w = s; }
    }
    let id = host.create_sampler(&desc);
    rv.set(v8::Integer::new_from_unsigned(scope, id).into());
}

fn op_create_render_pipeline(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let res = if let Ok(obj) = v8::Local::<v8::Object>::try_from(args.get(0)) {
        let label = get_str_prop(scope, obj, "label").unwrap_or_default();
        let vs_id = get_u32_prop(scope, obj, "vertexShaderId").unwrap_or(0);
        let vs_entry = get_str_prop(scope, obj, "vertexEntry");
        let fs_id = get_u32_prop(scope, obj, "fragmentShaderId").filter(|&id| id > 0);
        let fs_entry = get_str_prop(scope, obj, "fragmentEntry");
        let auto_fragment = get_bool_prop(scope, obj, "autoFragment").unwrap_or(fs_id.is_none());

        let mut vertex_buffers = Vec::new();
        if let Some(vb_val) = get_prop(scope, obj, "vertexBuffers") {
            if let Ok(vb_arr) = v8::Local::<v8::Array>::try_from(vb_val) {
                for i in 0..vb_arr.length() {
                    if let Some(el) = vb_arr.get_index(scope, i).and_then(|v| v8::Local::<v8::Object>::try_from(v).ok()) {
                        let array_stride = get_u64_prop(scope, el, "arrayStride").unwrap_or(0);
                        let step_mode = get_str_prop(scope, el, "stepMode").unwrap_or_else(|| String::from("vertex"));
                        let mut attributes = Vec::new();
                        if let Some(a_val) = get_prop(scope, el, "attributes") {
                            if let Ok(a_arr) = v8::Local::<v8::Array>::try_from(a_val) {
                                for j in 0..a_arr.length() {
                                    if let Some(ao) = a_arr.get_index(scope, j).and_then(|v| v8::Local::<v8::Object>::try_from(v).ok()) {
                                        attributes.push(VertexAttributeInput {
                                            format: get_str_prop(scope, ao, "format").unwrap_or_else(|| String::from("float32x3")),
                                            offset: get_u64_prop(scope, ao, "offset").unwrap_or(0),
                                            shader_location: get_u32_prop(scope, ao, "shaderLocation").unwrap_or(j),
                                        });
                                    }
                                }
                            }
                        }
                        vertex_buffers.push(VertexBufferLayoutInput {
                            array_stride,
                            step_mode,
                            attributes,
                        });
                    }
                }
            }
        }

        let mut color_formats = Vec::new();
        if let Some(cf_val) = get_prop(scope, obj, "colorFormats") {
            if let Ok(cf_arr) = v8::Local::<v8::Array>::try_from(cf_val) {
                for i in 0..cf_arr.length() {
                    if let Some(el) = cf_arr.get_index(scope, i) {
                        color_formats.push(el.to_rust_string_lossy(scope));
                    }
                }
            }
        }

        let desc = RenderPipelineDescInput {
            label,
            vertex_shader_id: vs_id,
            vertex_entry: vs_entry,
            fragment_shader_id: fs_id,
            fragment_entry: fs_entry,
            auto_fragment,
            vertex_buffers,
            color_formats,
            blend_alpha: get_bool_prop(scope, obj, "blendAlpha").unwrap_or(false),
            depth_format: get_str_prop(scope, obj, "depthFormat"),
            depth_write_enabled: get_bool_prop(scope, obj, "depthWriteEnabled").unwrap_or(true),
            depth_compare: get_str_prop(scope, obj, "depthCompare").unwrap_or_else(|| String::from("greater-equal")),
            topology: get_str_prop(scope, obj, "topology").unwrap_or_else(|| String::from("triangle-list")),
            cull_mode: get_str_prop(scope, obj, "cullMode"),
            sample_count: get_u32_prop(scope, obj, "sampleCount").unwrap_or(1),
        };
        host.create_render_pipeline_with_desc(&desc)
    } else {
        let label = args.get(0).to_rust_string_lossy(scope);
        let shader_id = args.get(1).uint32_value(scope).unwrap_or(0);
        host.create_render_pipeline(&label, shader_id)
    };
    match res {
        Ok(id) => rv.set(v8::Integer::new_from_unsigned(scope, id).into()),
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_create_compute_pipeline(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let label = args.get(0).to_rust_string_lossy(scope);
    let shader_id = args.get(1).uint32_value(scope).unwrap_or(0);
    let ep_val = args.get(2);
    let ep = if ep_val.is_undefined() || ep_val.is_null() {
        None
    } else {
        Some(ep_val.to_rust_string_lossy(scope))
    };
    match host.create_compute_pipeline(&label, shader_id, ep.as_deref()) {
        Ok(id) => rv.set(v8::Integer::new_from_unsigned(scope, id).into()),
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_create_bind_group(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let Ok(obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_js_error(scope, "createBindGroup requires a descriptor object");
        return;
    };
    let label = get_str_prop(scope, obj, "label").unwrap_or_default();
    let pipeline_id = get_u32_prop(scope, obj, "pipelineId").unwrap_or(0);
    let group_index = get_u32_prop(scope, obj, "groupIndex").unwrap_or(0);
    let is_compute = get_bool_prop(scope, obj, "isCompute").unwrap_or(false);
    let target = if is_compute {
        BindGroupLayoutTarget::ComputePipeline { pipeline_id, group_index }
    } else {
        BindGroupLayoutTarget::RenderPipeline { pipeline_id, group_index }
    };

    let mut entries = Vec::new();
    if let Some(e_val) = get_prop(scope, obj, "entries") {
        if let Ok(arr) = v8::Local::<v8::Array>::try_from(e_val) {
            for i in 0..arr.length() {
                if let Some(eo) = arr.get_index(scope, i).and_then(|v| v8::Local::<v8::Object>::try_from(v).ok()) {
                    let binding = get_u32_prop(scope, eo, "binding").unwrap_or(i);
                    let kind = get_str_prop(scope, eo, "kind").unwrap_or_default();
                    let resource = match kind.as_str() {
                        "buffer" => BindResourceInput::Buffer {
                            buffer_id: get_u32_prop(scope, eo, "bufferId").unwrap_or(0),
                            offset: get_u64_prop(scope, eo, "offset").unwrap_or(0),
                            size: get_u64_prop(scope, eo, "size"),
                        },
                        "texture" => BindResourceInput::TextureView {
                            texture_id: get_u32_prop(scope, eo, "textureId").unwrap_or(0),
                        },
                        "sampler" => BindResourceInput::Sampler {
                            sampler_id: get_u32_prop(scope, eo, "samplerId").unwrap_or(0),
                        },
                        _ => BindResourceInput::NonePlaceholder,
                    };
                    entries.push(BindGroupEntryInput { binding, resource });
                }
            }
        }
    }

    match host.create_bind_group_with_desc(&label, target, &entries) {
        Ok(id) => rv.set(v8::Integer::new_from_unsigned(scope, id).into()),
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_finish_render_bundle(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let Ok(obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_js_error(scope, "finishRenderBundle requires a descriptor object");
        return;
    };
    let label = get_str_prop(scope, obj, "label").unwrap_or_default();
    let mut color_formats = Vec::new();
    if let Some(cf_val) = get_prop(scope, obj, "colorFormats") {
        if let Ok(cf_arr) = v8::Local::<v8::Array>::try_from(cf_val) {
            for i in 0..cf_arr.length() {
                if let Some(el) = cf_arr.get_index(scope, i) {
                    color_formats.push(el.to_rust_string_lossy(scope));
                }
            }
        }
    }
    let depth_format = get_str_prop(scope, obj, "depthFormat");
    let sample_count = get_u32_prop(scope, obj, "sampleCount").unwrap_or(1);

    let mut commands = Vec::new();
    if let Some(c_val) = get_prop(scope, obj, "commands") {
        if let Ok(arr) = v8::Local::<v8::Array>::try_from(c_val) {
            for i in 0..arr.length() {
                if let Some(co) = arr.get_index(scope, i).and_then(|v| v8::Local::<v8::Object>::try_from(v).ok()) {
                    match parse_draw_cmd_from_js(scope, co) {
                        Ok(cmd) => commands.push(cmd),
                        Err(e) => {
                            throw_js_error(scope, &e);
                            return;
                        }
                    }
                }
            }
        }
    }

    let desc = RenderBundleDescInput {
        label,
        color_formats,
        depth_format,
        sample_count,
        commands,
    };
    match host.finish_render_bundle_with_commands(&desc) {
        Ok(id) => rv.set(v8::Integer::new_from_unsigned(scope, id).into()),
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_record_render_pass(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let enc_id = args.get(0).uint32_value(scope).unwrap_or(0);
    let Ok(obj) = v8::Local::<v8::Object>::try_from(args.get(1)) else {
        throw_js_error(scope, "recordRenderPass requires a pass descriptor object");
        return;
    };
    let label = get_str_prop(scope, obj, "label").unwrap_or_default();

    let mut color_attachments = Vec::new();
    if let Some(ca_val) = get_prop(scope, obj, "colorAttachments") {
        if let Ok(arr) = v8::Local::<v8::Array>::try_from(ca_val) {
            for i in 0..arr.length() {
                if let Some(co) = arr.get_index(scope, i).and_then(|v| v8::Local::<v8::Object>::try_from(v).ok()) {
                    let texture_id = get_u32_prop(scope, co, "textureId").unwrap_or(0);
                    let load_op = get_str_prop(scope, co, "loadOp").unwrap_or_else(|| String::from("clear"));
                    let clear_color = if load_op.eq_ignore_ascii_case("load") {
                        None
                    } else if let Some(cv) = get_prop(scope, co, "clearColor").and_then(|v| v8::Local::<v8::Array>::try_from(v).ok()) {
                        let r = cv.get_index(scope, 0).and_then(|v| v.number_value(scope)).unwrap_or(0.0);
                        let g = cv.get_index(scope, 1).and_then(|v| v.number_value(scope)).unwrap_or(0.0);
                        let b = cv.get_index(scope, 2).and_then(|v| v.number_value(scope)).unwrap_or(0.0);
                        let a = cv.get_index(scope, 3).and_then(|v| v.number_value(scope)).unwrap_or(1.0);
                        Some([r, g, b, a])
                    } else {
                        Some([0.0, 0.0, 0.0, 1.0])
                    };
                    let store = get_bool_prop(scope, co, "store").unwrap_or(true);
                    color_attachments.push(ColorAttachmentInput { texture_id, clear_color, store });
                }
            }
        }
    }

    let depth_attachment = get_prop(scope, obj, "depthAttachment")
        .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())
        .map(|da| {
            let load_op = get_str_prop(scope, da, "loadOp").unwrap_or_else(|| String::from("clear"));
            let clear_value = if load_op.eq_ignore_ascii_case("load") {
                None
            } else {
                Some(get_f64_prop(scope, da, "clearValue").unwrap_or(0.0) as f32)
            };
            DepthAttachmentInput {
                texture_id: get_u32_prop(scope, da, "textureId").unwrap_or(0),
                clear_value,
            }
        });

    let mut commands = Vec::new();
    if let Some(c_val) = get_prop(scope, obj, "commands") {
        if let Ok(arr) = v8::Local::<v8::Array>::try_from(c_val) {
            for i in 0..arr.length() {
                if let Some(co) = arr.get_index(scope, i).and_then(|v| v8::Local::<v8::Object>::try_from(v).ok()) {
                    let op = get_str_prop(scope, co, "op").unwrap_or_default();
                    if op == "executeBundles" {
                        let mut bundle_ids = Vec::new();
                        if let Some(bv) = get_prop(scope, co, "bundleIds") {
                            if let Ok(ba) = v8::Local::<v8::Array>::try_from(bv) {
                                for j in 0..ba.length() {
                                    if let Some(bid) = ba.get_index(scope, j).and_then(|v| v.uint32_value(scope)) {
                                        bundle_ids.push(bid);
                                    }
                                }
                            }
                        }
                        commands.push(RenderPassCmd::ExecuteBundles { bundle_ids });
                    } else {
                        match parse_draw_cmd_from_js(scope, co) {
                            Ok(cmd) => commands.push(RenderPassCmd::Draw(cmd)),
                            Err(e) => {
                                throw_js_error(scope, &e);
                                return;
                            }
                        }
                    }
                }
            }
        }
    }

    let desc = RenderPassDescInput {
        label,
        color_attachments,
        depth_attachment,
        commands,
    };
    match host.record_render_pass(enc_id, &desc) {
        Ok(()) => rv.set(v8::Boolean::new(scope, true).into()),
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_record_compute_pass(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let enc_id = args.get(0).uint32_value(scope).unwrap_or(0);
    let Ok(obj) = v8::Local::<v8::Object>::try_from(args.get(1)) else {
        throw_js_error(scope, "recordComputePass requires a descriptor object");
        return;
    };
    let label = get_str_prop(scope, obj, "label").unwrap_or_default();
    let mut commands = Vec::new();
    if let Some(c_val) = get_prop(scope, obj, "commands") {
        if let Ok(arr) = v8::Local::<v8::Array>::try_from(c_val) {
            for i in 0..arr.length() {
                if let Some(co) = arr.get_index(scope, i).and_then(|v| v8::Local::<v8::Object>::try_from(v).ok()) {
                    let op = get_str_prop(scope, co, "op").unwrap_or_default();
                    match op.as_str() {
                        "setPipeline" => commands.push(ComputePassCmd::SetPipeline {
                            pipeline_id: get_u32_prop(scope, co, "pipelineId").unwrap_or(0),
                        }),
                        "setBindGroup" => commands.push(ComputePassCmd::SetBindGroup {
                            group_index: get_u32_prop(scope, co, "index").unwrap_or(0),
                            bind_group_id: get_u32_prop(scope, co, "bindGroupId").unwrap_or(0),
                        }),
                        "dispatchWorkgroups" => commands.push(ComputePassCmd::DispatchWorkgroups {
                            x: get_u32_prop(scope, co, "x").unwrap_or(1),
                            y: get_u32_prop(scope, co, "y").unwrap_or(1),
                            z: get_u32_prop(scope, co, "z").unwrap_or(1),
                        }),
                        other => {
                            throw_js_error(scope, &format!("unknown compute pass op '{other}'"));
                            return;
                        }
                    }
                }
            }
        }
    }
    match host.record_compute_pass(enc_id, &ComputePassDescInput { label, commands }) {
        Ok(()) => rv.set(v8::Boolean::new(scope, true).into()),
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_copy_buffer_to_buffer(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let enc_id = args.get(0).uint32_value(scope).unwrap_or(0);
    let src_id = args.get(1).uint32_value(scope).unwrap_or(0);
    let src_off = args.get(2).number_value(scope).unwrap_or(0.0).max(0.0) as u64;
    let dst_id = args.get(3).uint32_value(scope).unwrap_or(0);
    let dst_off = args.get(4).number_value(scope).unwrap_or(0.0).max(0.0) as u64;
    let size = args.get(5).number_value(scope).unwrap_or(0.0).max(0.0) as u64;
    match host.copy_buffer_to_buffer(enc_id, src_id, src_off, dst_id, dst_off, size) {
        Ok(()) => rv.set(v8::Boolean::new(scope, true).into()),
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_readback_texture_rgba8(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let tex_id = args.get(0).uint32_value(scope).unwrap_or(0);
    match host.readback_texture_rgba8(tex_id) {
        Ok(bytes) => {
            let len = bytes.len();
            let backing = v8::ArrayBuffer::new_backing_store_from_vec(bytes).make_shared();
            let ab = v8::ArrayBuffer::with_backing_store(scope, &backing);
            let u8a = v8::Uint8Array::new(scope, ab, 0, len).unwrap();
            rv.set(u8a.into());
        }
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_readback_buffer(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let buf_id = args.get(0).uint32_value(scope).unwrap_or(0);
    match host.readback_buffer(buf_id) {
        Ok(bytes) => {
            let len = bytes.len();
            let backing = v8::ArrayBuffer::new_backing_store_from_vec(bytes).make_shared();
            let ab = v8::ArrayBuffer::with_backing_store(scope, &backing);
            let u8a = v8::Uint8Array::new(scope, ab, 0, len).unwrap();
            rv.set(u8a.into());
        }
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_validation_errors(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    rv.set(v8::Integer::new_from_unsigned(scope, host.validation_errors()).into());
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
  class GPUSampler {
    constructor(id, label) { this._id = id; this._isSampler = true; this.label = label || ''; }
  }
  class GPUShaderModule {
    constructor(id, entryPoints, label) { this._id = id; this.entryPoints = entryPoints; this.label = label; }
    getCompilationInfo() { return Promise.resolve({ messages: [] }); }
  }
  class GPURenderPipeline {
    constructor(id, label) { this._id = id; this.label = label; }
    getBindGroupLayout(index) { return { _pipelineId: this._id, _groupIndex: index || 0, _isCompute: false }; }
  }
  class GPUComputePipeline {
    constructor(id, label) { this._id = id; this.label = label; }
    getBindGroupLayout(index) { return { _pipelineId: this._id, _groupIndex: index || 0, _isCompute: true }; }
  }
  class GPUBindGroup {
    constructor(id, label) { this._id = id; this.label = label; }
  }
  class GPURenderBundle {
    constructor(id, drawCalls, label) { this._id = id; this.drawCalls = drawCalls; this.label = label; }
  }
  class GPURenderBundleEncoder {
    constructor(desc = {}) {
      this.label = desc.label || '';
      this._colorFormats = Array.isArray(desc.colorFormats) && desc.colorFormats.length > 0 ? desc.colorFormats.filter(Boolean) : ['rgba8unorm'];
      this._depthFormat = desc.depthStencilFormat || null;
      this._sampleCount = desc.sampleCount || 1;
      this._draws = 0;
      this._cmds = [];
    }
    setPipeline(pipe) { this._cmds.push({ op: 'setPipeline', pipelineId: pipe?._id || 0 }); }
    setBindGroup(index, bg) { this._cmds.push({ op: 'setBindGroup', index: index || 0, bindGroupId: bg?._id || 0 }); }
    setVertexBuffer(slot, buf, offset = 0, size) {
      this._cmds.push({ op: 'setVertexBuffer', slot: slot || 0, bufferId: buf?._id || 0, offset: offset || 0, ...(size !== undefined ? { size } : {}) });
    }
    setIndexBuffer(buf, format = 'uint32', offset = 0, size) {
      this._cmds.push({ op: 'setIndexBuffer', bufferId: buf?._id || 0, format, offset: offset || 0, ...(size !== undefined ? { size } : {}) });
    }
    draw(vertexCount, instanceCount = 1, firstVertex = 0, firstInstance = 0) {
      this._draws++;
      this._cmds.push({ op: 'draw', vertexCount: vertexCount || 0, instanceCount: instanceCount || 1, firstVertex: firstVertex || 0, firstInstance: firstInstance || 0 });
    }
    drawIndexed(indexCount, instanceCount = 1, firstIndex = 0, baseVertex = 0, firstInstance = 0) {
      this._draws++;
      this._cmds.push({ op: 'drawIndexed', indexCount: indexCount || 0, instanceCount: instanceCount || 1, firstIndex: firstIndex || 0, baseVertex: baseVertex || 0, firstInstance: firstInstance || 0 });
    }
    finish(desc = {}) {
      const lbl = desc.label || this.label;
      const id = ops.finishRenderBundle({
        label: lbl,
        colorFormats: this._colorFormats,
        depthFormat: this._depthFormat,
        sampleCount: this._sampleCount,
        commands: this._cmds,
      });
      return new GPURenderBundle(id, this._draws, lbl);
    }
  }
  class GPUCommandBuffer {
    constructor(id, label) { this._id = id; this.label = label; }
  }
  function normalizeClearColor(cv) {
    if (!cv) return [0, 0, 0, 1];
    if (Array.isArray(cv)) return [cv[0] ?? 0, cv[1] ?? 0, cv[2] ?? 0, cv[3] ?? 1];
    return [cv.r ?? 0, cv.g ?? 0, cv.b ?? 0, cv.a ?? 1];
  }
  class GPURenderPassEncoder {
    constructor(enc, desc = {}) {
      this._enc = enc;
      this._label = desc.label || '';
      this._colorAttachments = (desc.colorAttachments || []).filter(Boolean).map((a) => ({
        textureId: a.view?._texture?._id || a.view?._id || 0,
        loadOp: a.loadOp || 'clear',
        clearColor: normalizeClearColor(a.clearValue),
        store: a.storeOp !== 'discard',
      }));
      this._depthAttachment = desc.depthStencilAttachment ? {
        textureId: desc.depthStencilAttachment.view?._texture?._id || desc.depthStencilAttachment.view?._id || 0,
        loadOp: desc.depthStencilAttachment.depthLoadOp || 'clear',
        clearValue: desc.depthStencilAttachment.depthClearValue ?? 0.0,
      } : null;
      this._cmds = [];
    }
    setPipeline(pipe) { this._cmds.push({ op: 'setPipeline', pipelineId: pipe?._id || 0 }); }
    setBindGroup(index, bg) { this._cmds.push({ op: 'setBindGroup', index: index || 0, bindGroupId: bg?._id || 0 }); }
    setVertexBuffer(slot, buf, offset = 0, size) {
      this._cmds.push({ op: 'setVertexBuffer', slot: slot || 0, bufferId: buf?._id || 0, offset: offset || 0, ...(size !== undefined ? { size } : {}) });
    }
    setIndexBuffer(buf, format = 'uint32', offset = 0, size) {
      this._cmds.push({ op: 'setIndexBuffer', bufferId: buf?._id || 0, format, offset: offset || 0, ...(size !== undefined ? { size } : {}) });
    }
    draw(vertexCount, instanceCount = 1, firstVertex = 0, firstInstance = 0) {
      this._cmds.push({ op: 'draw', vertexCount: vertexCount || 0, instanceCount: instanceCount || 1, firstVertex: firstVertex || 0, firstInstance: firstInstance || 0 });
    }
    drawIndexed(indexCount, instanceCount = 1, firstIndex = 0, baseVertex = 0, firstInstance = 0) {
      this._cmds.push({ op: 'drawIndexed', indexCount: indexCount || 0, instanceCount: instanceCount || 1, firstIndex: firstIndex || 0, baseVertex: baseVertex || 0, firstInstance: firstInstance || 0 });
    }
    executeBundles(bundles) {
      const ids = (bundles || []).map((b) => b?._id || 0).filter(Boolean);
      this._enc._bundles += ids.length;
      this._cmds.push({ op: 'executeBundles', bundleIds: ids });
    }
    end() {
      ops.recordRenderPass(this._enc._id, {
        label: this._label,
        colorAttachments: this._colorAttachments,
        depthAttachment: this._depthAttachment,
        commands: this._cmds,
      });
    }
  }
  class GPUComputePassEncoder {
    constructor(enc, desc = {}) {
      this._enc = enc;
      this._label = desc.label || '';
      this._cmds = [];
    }
    setPipeline(pipe) { this._cmds.push({ op: 'setPipeline', pipelineId: pipe?._id || 0 }); }
    setBindGroup(index, bg) { this._cmds.push({ op: 'setBindGroup', index: index || 0, bindGroupId: bg?._id || 0 }); }
    dispatchWorkgroups(x = 1, y = 1, z = 1) { this._cmds.push({ op: 'dispatchWorkgroups', x, y, z }); }
    end() { ops.recordComputePass(this._enc._id, { label: this._label, commands: this._cmds }); }
  }
  class GPUCommandEncoder {
    constructor(id, label) { this._id = id; this.label = label || ''; this._passes = 0; this._bundles = 0; }
    beginRenderPass(desc = {}) { this._passes++; return new GPURenderPassEncoder(this, desc); }
    beginComputePass(desc = {}) { this._passes++; return new GPUComputePassEncoder(this, desc); }
    copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
      ops.copyBufferToBuffer(this._id, src._id, srcOff || 0, dst._id, dstOff || 0, size || 0);
    }
    copyTextureToBuffer() {}
    finish(desc = {}) {
      const cmdId = ops.finishCommandEncoder(this._id, this._passes, this._bundles);
      return new GPUCommandBuffer(cmdId, desc.label || this.label);
    }
  }
  class GPUQueue {
    writeBuffer(buf, offset, data) { return ops.writeBuffer(buf._id, offset || 0, data); }
    writeTexture(dest, data, dataLayout = {}, size = {}) {
      const tex = dest?.texture || dest;
      const w = Array.isArray(size) ? size[0] : (size.width || tex?.width || 1);
      const h = Array.isArray(size) ? (size[1] || 1) : (size.height || tex?.height || 1);
      const bpr = dataLayout.bytesPerRow || (w * 4);
      return ops.writeTexture(tex._id, data, bpr, w, h);
    }
    submit(cmds) { return ops.queueSubmit((cmds || []).map((c) => c._id)); }
    onSubmittedWorkDone() { return Promise.resolve(); }
  }
  class GPUDevice {
    constructor(info) { this.label = info.name; this.queue = new GPUQueue(); this.features = new Set(info.hasTimestampQuery ? ['timestamp-query'] : []); }
    get validationErrors() { return ops.validationErrors(); }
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
    createSampler(desc = {}) {
      const lbl = desc.label || '';
      return new GPUSampler(ops.createSampler(desc), lbl);
    }
    createShaderModule(desc) {
      const lbl = desc.label || '';
      const res = ops.createShaderModule(lbl, desc.code || '');
      return new GPUShaderModule(res.id, res.entryPoints, lbl);
    }
    createRenderPipeline(desc = {}) {
      const lbl = desc.label || '';
      const hasFrag = Boolean(desc.fragment);
      const hasDepth = Boolean(desc.depthStencil);
      const targets = hasFrag && Array.isArray(desc.fragment.targets)
        ? desc.fragment.targets.filter(Boolean).map((t) => t.format || 'rgba8unorm')
        : (!hasFrag && hasDepth ? [] : ['rgba8unorm']);
      const blendAlpha = Boolean(hasFrag && Array.isArray(desc.fragment.targets) && desc.fragment.targets.some((t) => Boolean(t?.blend)));
      const id = ops.createRenderPipeline({
        label: lbl,
        vertexShaderId: desc.vertex?.module?._id || 0,
        vertexEntry: desc.vertex?.entryPoint || null,
        fragmentShaderId: hasFrag ? (desc.fragment.module?._id || 0) : 0,
        fragmentEntry: hasFrag ? (desc.fragment.entryPoint || null) : null,
        autoFragment: !hasFrag && !hasDepth,
        vertexBuffers: Array.isArray(desc.vertex?.buffers) ? desc.vertex.buffers.filter(Boolean) : [],
        colorFormats: targets,
        blendAlpha,
        depthFormat: desc.depthStencil?.format || null,
        depthWriteEnabled: desc.depthStencil?.depthWriteEnabled ?? true,
        depthCompare: desc.depthStencil?.depthCompare || 'greater-equal',
        topology: desc.primitive?.topology || 'triangle-list',
        cullMode: desc.primitive?.cullMode || null,
        sampleCount: desc.multisample?.count || 1,
      });
      return new GPURenderPipeline(id, lbl);
    }
    createComputePipeline(desc = {}) {
      const lbl = desc.label || '';
      const id = ops.createComputePipeline(lbl, desc.compute?.module?._id || 0, desc.compute?.entryPoint || null);
      return new GPUComputePipeline(id, lbl);
    }
    createBindGroup(desc = {}) {
      const lbl = desc.label || '';
      const layout = desc.layout || {};
      const entries = (Array.isArray(desc.entries) ? desc.entries : []).map((e) => {
        const res = e?.resource;
        if (res && res.buffer && res.buffer._id) {
          return { binding: e.binding, kind: 'buffer', bufferId: res.buffer._id, offset: res.offset || 0, ...(res.size !== undefined ? { size: res.size } : {}) };
        }
        if (res && res._texture && res._texture._id) {
          return { binding: e.binding, kind: 'texture', textureId: res._texture._id };
        }
        if (res && res._isSampler && res._id) {
          return { binding: e.binding, kind: 'sampler', samplerId: res._id };
        }
        if (res && res._id) {
          return { binding: e.binding, kind: 'buffer', bufferId: res._id, offset: 0 };
        }
        return { binding: e?.binding || 0, kind: 'none' };
      });
      const id = ops.createBindGroup({
        label: lbl,
        pipelineId: layout._pipelineId || 0,
        groupIndex: layout._groupIndex || 0,
        isCompute: Boolean(layout._isCompute),
        entries,
      });
      return new GPUBindGroup(id, lbl);
    }
    createRenderBundleEncoder(desc = {}) { return new GPURenderBundleEncoder(desc); }
    createCommandEncoder(desc = {}) {
      const lbl = desc.label || '';
      return new GPUCommandEncoder(ops.createCommandEncoder(lbl), lbl);
    }
    readbackTextureRgba8(tex) { return ops.readbackTextureRgba8(tex?._id || tex?._texture?._id || 0); }
    readbackBuffer(buf) { return ops.readbackBuffer(buf?._id || 0); }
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
        bind_fn(scope, gpu_ops, "writeTexture", ext, op_write_texture);
        bind_fn(scope, gpu_ops, "createTexture", ext, op_create_texture);
        bind_fn(scope, gpu_ops, "createSampler", ext, op_create_sampler);
        bind_fn(scope, gpu_ops, "createShaderModule", ext, op_create_shader_module);
        bind_fn(scope, gpu_ops, "createRenderPipeline", ext, op_create_render_pipeline);
        bind_fn(scope, gpu_ops, "createComputePipeline", ext, op_create_compute_pipeline);
        bind_fn(scope, gpu_ops, "createBindGroup", ext, op_create_bind_group);
        bind_fn(scope, gpu_ops, "finishRenderBundle", ext, op_finish_render_bundle);
        bind_fn(scope, gpu_ops, "createCommandEncoder", ext, op_create_command_encoder);
        bind_fn(scope, gpu_ops, "recordRenderPass", ext, op_record_render_pass);
        bind_fn(scope, gpu_ops, "recordComputePass", ext, op_record_compute_pass);
        bind_fn(scope, gpu_ops, "copyBufferToBuffer", ext, op_copy_buffer_to_buffer);
        bind_fn(scope, gpu_ops, "finishCommandEncoder", ext, op_finish_command_encoder);
        bind_fn(scope, gpu_ops, "queueSubmit", ext, op_queue_submit);
        bind_fn(scope, gpu_ops, "readbackTextureRgba8", ext, op_readback_texture_rgba8);
        bind_fn(scope, gpu_ops, "readbackBuffer", ext, op_readback_buffer);
        bind_fn(scope, gpu_ops, "validationErrors", ext, op_validation_errors);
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
