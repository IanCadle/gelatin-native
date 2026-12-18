//! Embedded Google V8 (`v8 158.1.0`) native runtime exposing:
//! 1. Full W3C WebGPU 1.0 `navigator.gpu` (`GPUAdapter` with real limits/features/info, `GPUDevice`,
//!    `GPUQueue`, `GPUBuffer`, `GPUTexture`, `GPUTextureView`, `GPUSampler`, `GPUBindGroupLayout`,
//!    `GPUPipelineLayout`, `GPUShaderModule`, `GPURenderPipeline`, `GPUComputePipeline`,
//!    `GPUBindGroup`, `GPUQuerySet`, `GPUCommandEncoder`, `GPURenderBundleEncoder`, `GPUCanvasContext`)
//!    backed directly by `WebGpuHostState` (`wgpu 31.0.1` + `naga 31.0.1`).
//! 2. Real ES Module (`v8::Module`) static `import`, dynamic `import()`, and `import.meta.url`
//!    resolution across filesystem, `node_modules` `"exports"`, and embedded VFS archives.
//! 3. Persistent session with continuous `requestAnimationFrame`, virtual `HTMLCanvasElement`,
//!    and native pointer/wheel/keyboard/resize event dispatch so unmodified `mountViewer()` apps
//!    render natively in a `winit` window or headless target.
//! 4. Zero-copy `gelatinNative` bindings directly reading/writing V8 TypedArray backing stores
//!    into `gelatin_xform`, `gelatin_anim`, and native Gelatin DLLs.

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::{Once, OnceLock};
use std::time::Instant;

use gelatin_wgpu_host::kernels::{NativeKernelLib, GELATIN_ABI_VERSION};
use gelatin_wgpu_host::shaders::{
    RT_DDGI_TRACE_WGSL, RT_PATHTRACE_WGSL, RT_SHADOWS_WGSL, RT_SSR_HYBRID_WGSL,
};

use crate::esm_loader::{path_to_file_url, ModuleSourceResolver};
use crate::hud::GELATIN_HUD_BOOTSTRAP_JS;
use crate::webgpu_host::{
    BglEntryKind, BindGroupEntryInput, BindGroupLayoutEntryInput, BindGroupLayoutTarget,
    BindResourceInput, BlendComponentInput, BlendStateInput, ColorAttachmentInput, ColorTargetInput,
    ComputePassCmd, ComputePassDescInput, ComputePipelineDescInput, DepthAttachmentInput,
    LimitsSnapshot, PassTimestampWritesInput, RenderBundleDescInput, RenderDrawCmd, RenderPassCmd,
    RenderPassDescInput, RenderPipelineDescInput, SamplerDescInput, StencilFaceInput,
    TexCopyTargetInput, TextureDescInput, TextureViewDescInput, TlasInstanceInput,
    VertexAttributeInput, VertexBufferLayoutInput, WebGpuHostState,
};

static V8_INIT: Once = Once::new();
static RUNTIME_EPOCH: OnceLock<Instant> = OnceLock::new();

pub fn monotonic_ms() -> f64 {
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

/// Stored inside the V8 Isolate slot to resolve static `import`, dynamic `import()`,
/// and `import.meta.url` with strict ECMAScript module singleton identity.
struct V8ModuleLoader {
    resolver: ModuleSourceResolver,
    by_url: HashMap<String, v8::Global<v8::Module>>,
    url_by_hash: HashMap<i32, String>,
}

impl V8ModuleLoader {
    fn new(resolver: ModuleSourceResolver) -> Self {
        Self {
            resolver,
            by_url: HashMap::new(),
            url_by_hash: HashMap::new(),
        }
    }
}

/// Extract `&mut WebGpuHostState` from a V8 callback's `v8::External` data slot.
#[inline]
unsafe fn host_from_args<'a>(args: &v8::FunctionCallbackArguments<'_>) -> &'a mut WebGpuHostState {
    let ext = v8::Local::<v8::External>::try_from(args.data())
        .expect("gelatin V8 host callback missing External data");
    &mut *(ext.value() as *mut WebGpuHostState)
}

/// Zero-copy slice view into a V8 TypedArray or ArrayBuffer.
unsafe fn raw_bytes_slice<'a>(val: v8::Local<'_, v8::Value>) -> Option<&'a [u8]> {
    if let Ok(view) = v8::Local::<v8::ArrayBufferView>::try_from(val) {
        let byte_len = view.byte_length();
        let ptr = view.data();
        if ptr.is_null() {
            return Some(&[]);
        }
        return Some(std::slice::from_raw_parts(ptr as *const u8, byte_len));
    }
    if let Ok(ab) = v8::Local::<v8::ArrayBuffer>::try_from(val) {
        let byte_len = ab.byte_length();
        let backing = ab.get_backing_store();
        let ptr = backing.data().map(|p| p.as_ptr()).unwrap_or(std::ptr::null_mut());
        if ptr.is_null() {
            return Some(&[]);
        }
        return Some(std::slice::from_raw_parts(ptr as *const u8, byte_len));
    }
    None
}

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

fn limits_to_v8<'s>(scope: &mut v8::PinScope<'s, '_>, l: &LimitsSnapshot) -> v8::Local<'s, v8::Object> {
    let o = v8::Object::new(scope);
    fn set_u(scope: &mut v8::PinScope<'_, '_>, o: v8::Local<'_, v8::Object>, k: &str, v: u32) {
        let nv = v8::Integer::new_from_unsigned(scope, v);
        set_prop(scope, o, k, nv.into());
    }
    fn set_u64(scope: &mut v8::PinScope<'_, '_>, o: v8::Local<'_, v8::Object>, k: &str, v: u64) {
        let nv = v8::Number::new(scope, v as f64);
        set_prop(scope, o, k, nv.into());
    }
    set_u(scope, o, "maxTextureDimension1D", l.max_texture_dimension_1d);
    set_u(scope, o, "maxTextureDimension2D", l.max_texture_dimension_2d);
    set_u(scope, o, "maxTextureDimension3D", l.max_texture_dimension_3d);
    set_u(scope, o, "maxTextureArrayLayers", l.max_texture_array_layers);
    set_u(scope, o, "maxBindGroups", l.max_bind_groups);
    set_u(scope, o, "maxBindGroupsPlusVertexBuffers", l.max_bind_groups + l.max_vertex_buffers);
    set_u(scope, o, "maxBindingsPerBindGroup", l.max_bindings_per_bind_group);
    set_u(scope, o, "maxDynamicUniformBuffersPerPipelineLayout", l.max_dynamic_uniform_buffers_per_pipeline_layout);
    set_u(scope, o, "maxDynamicStorageBuffersPerPipelineLayout", l.max_dynamic_storage_buffers_per_pipeline_layout);
    set_u(scope, o, "maxSampledTexturesPerShaderStage", l.max_sampled_textures_per_shader_stage);
    set_u(scope, o, "maxSamplersPerShaderStage", l.max_samplers_per_shader_stage);
    set_u(scope, o, "maxStorageBuffersPerShaderStage", l.max_storage_buffers_per_shader_stage);
    set_u(scope, o, "maxStorageTexturesPerShaderStage", l.max_storage_textures_per_shader_stage);
    set_u(scope, o, "maxUniformBuffersPerShaderStage", l.max_uniform_buffers_per_shader_stage);
    set_u64(scope, o, "maxUniformBufferBindingSize", l.max_uniform_buffer_binding_size);
    set_u64(scope, o, "maxStorageBufferBindingSize", l.max_storage_buffer_binding_size);
    set_u(scope, o, "minUniformBufferOffsetAlignment", l.min_uniform_buffer_offset_alignment);
    set_u(scope, o, "minStorageBufferOffsetAlignment", l.min_storage_buffer_offset_alignment);
    set_u(scope, o, "maxVertexBuffers", l.max_vertex_buffers);
    set_u64(scope, o, "maxBufferSize", l.max_buffer_size);
    set_u(scope, o, "maxVertexAttributes", l.max_vertex_attributes);
    set_u(scope, o, "maxVertexBufferArrayStride", l.max_vertex_buffer_array_stride);
    set_u(scope, o, "maxInterStageShaderVariables", l.max_inter_stage_shader_variables);
    set_u(scope, o, "maxColorAttachments", l.max_color_attachments);
    set_u(scope, o, "maxColorAttachmentBytesPerSample", l.max_color_attachment_bytes_per_sample);
    set_u(scope, o, "maxComputeWorkgroupStorageSize", l.max_compute_workgroup_storage_size);
    set_u(scope, o, "maxComputeInvocationsPerWorkgroup", l.max_compute_invocations_per_workgroup);
    set_u(scope, o, "maxComputeWorkgroupSizeX", l.max_compute_workgroup_size_x);
    set_u(scope, o, "maxComputeWorkgroupSizeY", l.max_compute_workgroup_size_y);
    set_u(scope, o, "maxComputeWorkgroupSizeZ", l.max_compute_workgroup_size_z);
    set_u(scope, o, "maxComputeWorkgroupsPerDimension", l.max_compute_workgroups_per_dimension);
    o
}

fn parse_u32_vec_prop(scope: &mut v8::PinScope<'_, '_>, obj: v8::Local<'_, v8::Object>, key: &str) -> Vec<u32> {
    let mut out = Vec::new();
    if let Some(val) = get_prop(scope, obj, key) {
        if let Ok(arr) = v8::Local::<v8::Array>::try_from(val) {
            for i in 0..arr.length() {
                if let Some(el) = arr.get_index(scope, i).and_then(|v| v.uint32_value(scope)) {
                    out.push(el);
                }
            }
        }
    }
    out
}

fn parse_constants_prop(scope: &mut v8::PinScope<'_, '_>, obj: v8::Local<'_, v8::Object>, key: &str) -> Vec<(String, f64)> {
    let mut out = Vec::new();
    if let Some(val) = get_prop(scope, obj, key) {
        if let Ok(co) = v8::Local::<v8::Object>::try_from(val) {
            if let Some(names) = co.get_own_property_names(scope, Default::default()) {
                for i in 0..names.length() {
                    if let Some(k) = names.get_index(scope, i) {
                        if let Some(v) = co.get(scope, k).and_then(|x| x.number_value(scope)) {
                            out.push((k.to_rust_string_lossy(scope), v));
                        }
                    }
                }
            }
        }
    }
    out
}

fn parse_tex_target(scope: &mut v8::PinScope<'_, '_>, obj: v8::Local<'_, v8::Object>) -> TexCopyTargetInput {
    let origin = get_prop(scope, obj, "origin")
        .and_then(|v| v8::Local::<v8::Array>::try_from(v).ok())
        .map(|a| {
            [
                a.get_index(scope, 0).and_then(|v| v.uint32_value(scope)).unwrap_or(0),
                a.get_index(scope, 1).and_then(|v| v.uint32_value(scope)).unwrap_or(0),
                a.get_index(scope, 2).and_then(|v| v.uint32_value(scope)).unwrap_or(0),
            ]
        })
        .unwrap_or([0, 0, 0]);
    TexCopyTargetInput {
        texture_id: get_u32_prop(scope, obj, "textureId").unwrap_or(0),
        mip_level: get_u32_prop(scope, obj, "mipLevel").unwrap_or(0),
        origin,
        aspect: get_str_prop(scope, obj, "aspect").unwrap_or_else(|| String::from("all")),
    }
}

fn parse_timestamp_writes(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
) -> Option<PassTimestampWritesInput> {
    let tw = get_prop(scope, obj, "timestampWrites")
        .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())?;
    let qs_id = get_u32_prop(scope, tw, "querySetId")?;
    Some(PassTimestampWritesInput {
        query_set_id: qs_id,
        beginning_of_pass_write_index: get_u32_prop(scope, tw, "beginningOfPassWriteIndex"),
        end_of_pass_write_index: get_u32_prop(scope, tw, "endOfPassWriteIndex"),
    })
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
        "setBindGroup" => {
            let group_index = get_u32_prop(scope, cmd_obj, "index").unwrap_or(0);
            let bind_group_id = get_u32_prop(scope, cmd_obj, "bindGroupId").unwrap_or(0);
            let dynamic_offsets = parse_u32_vec_prop(scope, cmd_obj, "dynamicOffsets");
            if dynamic_offsets.is_empty() {
                Ok(RenderDrawCmd::SetBindGroup { group_index, bind_group_id })
            } else {
                Ok(RenderDrawCmd::SetBindGroupDynamic {
                    group_index,
                    bind_group_id,
                    dynamic_offsets,
                })
            }
        }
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
        "setViewport" => Ok(RenderDrawCmd::SetViewport {
            x: get_f64_prop(scope, cmd_obj, "x").unwrap_or(0.0) as f32,
            y: get_f64_prop(scope, cmd_obj, "y").unwrap_or(0.0) as f32,
            width: get_f64_prop(scope, cmd_obj, "width").unwrap_or(1.0) as f32,
            height: get_f64_prop(scope, cmd_obj, "height").unwrap_or(1.0) as f32,
            min_depth: get_f64_prop(scope, cmd_obj, "minDepth").unwrap_or(0.0) as f32,
            max_depth: get_f64_prop(scope, cmd_obj, "maxDepth").unwrap_or(1.0) as f32,
        }),
        "setScissorRect" => Ok(RenderDrawCmd::SetScissorRect {
            x: get_u32_prop(scope, cmd_obj, "x").unwrap_or(0),
            y: get_u32_prop(scope, cmd_obj, "y").unwrap_or(0),
            width: get_u32_prop(scope, cmd_obj, "width").unwrap_or(1),
            height: get_u32_prop(scope, cmd_obj, "height").unwrap_or(1),
        }),
        "setStencilReference" => Ok(RenderDrawCmd::SetStencilReference {
            reference: get_u32_prop(scope, cmd_obj, "reference").unwrap_or(0),
        }),
        "setBlendConstant" => {
            let color = get_prop(scope, cmd_obj, "color")
                .and_then(|v| v8::Local::<v8::Array>::try_from(v).ok())
                .map(|a| {
                    [
                        a.get_index(scope, 0).and_then(|v| v.number_value(scope)).unwrap_or(0.0),
                        a.get_index(scope, 1).and_then(|v| v.number_value(scope)).unwrap_or(0.0),
                        a.get_index(scope, 2).and_then(|v| v.number_value(scope)).unwrap_or(0.0),
                        a.get_index(scope, 3).and_then(|v| v.number_value(scope)).unwrap_or(1.0),
                    ]
                })
                .unwrap_or([0.0, 0.0, 0.0, 1.0]);
            Ok(RenderDrawCmd::SetBlendConstant { color })
        }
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
        "drawIndirect" => Ok(RenderDrawCmd::DrawIndirect {
            indirect_buffer_id: get_u32_prop(scope, cmd_obj, "bufferId").unwrap_or(0),
            indirect_offset: get_u64_prop(scope, cmd_obj, "offset").unwrap_or(0),
        }),
        "drawIndexedIndirect" => Ok(RenderDrawCmd::DrawIndexedIndirect {
            indirect_buffer_id: get_u32_prop(scope, cmd_obj, "bufferId").unwrap_or(0),
            indirect_offset: get_u64_prop(scope, cmd_obj, "offset").unwrap_or(0),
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
    let s_name = v8::String::new(scope, &meta.name).unwrap();
    let s_vendor = v8::String::new(scope, &meta.vendor).unwrap();
    let s_arch = v8::String::new(scope, &meta.architecture).unwrap();
    let s_dev = v8::String::new(scope, &meta.device).unwrap();
    let s_desc = v8::String::new(scope, &meta.description).unwrap();
    let s_backend = v8::String::new(scope, &meta.backend).unwrap();
    let s_fmt = v8::String::new(scope, &meta.preferred_canvas_format).unwrap();
    set_prop(scope, out, "name", s_name.into());
    set_prop(scope, out, "vendor", s_vendor.into());
    set_prop(scope, out, "architecture", s_arch.into());
    set_prop(scope, out, "device", s_dev.into());
    set_prop(scope, out, "description", s_desc.into());
    set_prop(scope, out, "backend", s_backend.into());
    set_prop(scope, out, "preferredCanvasFormat", s_fmt.into());
    let live = v8::Boolean::new(scope, meta.is_live_gpu);
    let ts = v8::Boolean::new(scope, meta.has_timestamp_query);
    let rq = v8::Boolean::new(scope, meta.ray_query_enabled);
    set_prop(scope, out, "isLiveGpu", live.into());
    set_prop(scope, out, "hasTimestampQuery", ts.into());
    set_prop(scope, out, "rayQueryEnabled", rq.into());
    let feat_arr = v8::Array::new(scope, meta.features.len() as i32);
    for (i, f) in meta.features.iter().enumerate() {
        let fs = v8::String::new(scope, f).unwrap();
        feat_arr.set_index(scope, i as u32, fs.into());
    }
    set_prop(scope, out, "features", feat_arr.into());
    let alim = limits_to_v8(scope, &meta.adapter_limits);
    let dlim = limits_to_v8(scope, &meta.device_limits);
    set_prop(scope, out, "adapterLimits", alim.into());
    set_prop(scope, out, "deviceLimits", dlim.into());
    rv.set(out.into());
}

fn op_has_swapchain_frame(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    rv.set(v8::Boolean::new(scope, host.has_swapchain_frame()).into());
}

fn op_swapchain_size(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let (w, h) = host.swapchain_size();
    let arr = v8::Array::new(scope, 2);
    let wv = v8::Integer::new_from_unsigned(scope, w);
    let hv = v8::Integer::new_from_unsigned(scope, h);
    arr.set_index(scope, 0, wv.into());
    arr.set_index(scope, 1, hv.into());
    rv.set(arr.into());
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

fn op_destroy_buffer(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    _rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let id = args.get(0).uint32_value(scope).unwrap_or(0);
    host.destroy_buffer(id);
}

fn op_write_buffer(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let buf_id = args.get(0).uint32_value(scope).unwrap_or(0);
    let offset = args.get(1).number_value(scope).unwrap_or(0.0).max(0.0) as u64;
    let raw = match unsafe { raw_bytes_slice(args.get(2)) } {
        Some(s) => s,
        None => {
            let msg = v8::String::new(scope, "writeBuffer requires an ArrayBufferView or ArrayBuffer").unwrap();
            let err = v8::Exception::type_error(scope, msg);
            scope.throw_exception(err);
            return;
        }
    };
    let byte_off = args.get(3).number_value(scope).unwrap_or(0.0).max(0.0) as usize;
    let byte_len = if args.length() > 4 && !args.get(4).is_undefined() && !args.get(4).is_null() {
        args.get(4).number_value(scope).unwrap_or(0.0).max(0.0) as usize
    } else {
        raw.len().saturating_sub(byte_off)
    };
    let start = byte_off.min(raw.len());
    let end = start.saturating_add(byte_len).min(raw.len());
    if let Err(e) = host.queue_write_buffer(buf_id, offset, &raw[start..end]) {
        throw_js_error(scope, &e);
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
    let id = if let Ok(obj) = v8::Local::<v8::Object>::try_from(args.get(0)) {
        let mut view_formats = Vec::new();
        if let Some(vf) = get_prop(scope, obj, "viewFormats") {
            if let Ok(arr) = v8::Local::<v8::Array>::try_from(vf) {
                for i in 0..arr.length() {
                    if let Some(el) = arr.get_index(scope, i) {
                        view_formats.push(el.to_rust_string_lossy(scope));
                    }
                }
            }
        }
        let desc = TextureDescInput {
            label: get_str_prop(scope, obj, "label").unwrap_or_default(),
            width: get_u32_prop(scope, obj, "width").unwrap_or(1),
            height: get_u32_prop(scope, obj, "height").unwrap_or(1),
            depth_or_array_layers: get_u32_prop(scope, obj, "depthOrArrayLayers").unwrap_or(1),
            mip_level_count: get_u32_prop(scope, obj, "mipLevelCount").unwrap_or(1),
            sample_count: get_u32_prop(scope, obj, "sampleCount").unwrap_or(1),
            dimension: get_str_prop(scope, obj, "dimension").unwrap_or_else(|| String::from("2d")),
            format: get_str_prop(scope, obj, "format").unwrap_or_else(|| String::from("rgba8unorm")),
            usage: get_u32_prop(scope, obj, "usage").unwrap_or(0),
            view_formats,
        };
        host.create_texture_with_desc(&desc)
    } else {
        let label = args.get(0).to_rust_string_lossy(scope);
        let w = args.get(1).uint32_value(scope).unwrap_or(1);
        let h = args.get(2).uint32_value(scope).unwrap_or(1);
        let fmt = args.get(3).to_rust_string_lossy(scope);
        host.create_texture(&label, w, h, &fmt)
    };
    rv.set(v8::Integer::new_from_unsigned(scope, id).into());
}

fn op_destroy_texture(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    _rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let id = args.get(0).uint32_value(scope).unwrap_or(0);
    host.destroy_texture(id);
}

fn op_create_texture_view(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let tex_id = args.get(0).uint32_value(scope).unwrap_or(0);
    let mut desc = TextureViewDescInput::default();
    if let Ok(obj) = v8::Local::<v8::Object>::try_from(args.get(1)) {
        if let Some(s) = get_str_prop(scope, obj, "label") { desc.label = s; }
        desc.format = get_str_prop(scope, obj, "format");
        desc.dimension = get_str_prop(scope, obj, "dimension");
        if let Some(s) = get_str_prop(scope, obj, "aspect") { desc.aspect = s; }
        if let Some(v) = get_u32_prop(scope, obj, "baseMipLevel") { desc.base_mip_level = v; }
        desc.mip_level_count = get_u32_prop(scope, obj, "mipLevelCount");
        if let Some(v) = get_u32_prop(scope, obj, "baseArrayLayer") { desc.base_array_layer = v; }
        desc.array_layer_count = get_u32_prop(scope, obj, "arrayLayerCount");
    }
    match host.create_texture_view(tex_id, &desc) {
        Ok(id) => rv.set(v8::Integer::new_from_unsigned(scope, id).into()),
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_write_texture(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    if let Ok(obj) = v8::Local::<v8::Object>::try_from(args.get(0)) {
        let slice = match unsafe { raw_bytes_slice(args.get(1)) } {
            Some(s) => s,
            None => {
                throw_js_error(scope, "writeTexture requires an ArrayBufferView or ArrayBuffer");
                return;
            }
        };
        let target = parse_tex_target(scope, obj);
        let offset = get_u64_prop(scope, obj, "offset").unwrap_or(0);
        let bpr = get_u32_prop(scope, obj, "bytesPerRow");
        let rpi = get_u32_prop(scope, obj, "rowsPerImage");
        let w = get_u32_prop(scope, obj, "width").unwrap_or(1);
        let h = get_u32_prop(scope, obj, "height").unwrap_or(1);
        let d = get_u32_prop(scope, obj, "depthOrArrayLayers").unwrap_or(1);
        if let Err(e) = host.queue_write_texture_ex(&target, slice, offset, bpr, rpi, [w, h, d]) {
            throw_js_error(scope, &e);
            return;
        }
    } else {
        let tex_id = args.get(0).uint32_value(scope).unwrap_or(0);
        let slice = match unsafe { raw_bytes_slice(args.get(1)) } {
            Some(s) => s,
            None => {
                throw_js_error(scope, "writeTexture requires an ArrayBufferView");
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
        Err(e) => throw_js_error(scope, &e),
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
        if let Some(v) = get_f64_prop(scope, obj, "lodMinClamp") { desc.lod_min_clamp = v as f32; }
        if let Some(v) = get_f64_prop(scope, obj, "lodMaxClamp") { desc.lod_max_clamp = v as f32; }
        desc.compare = get_str_prop(scope, obj, "compare");
        if let Some(v) = get_u32_prop(scope, obj, "maxAnisotropy") { desc.max_anisotropy = v as u16; }
    }
    let id = host.create_sampler(&desc);
    rv.set(v8::Integer::new_from_unsigned(scope, id).into());
}

fn op_create_bind_group_layout(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let Ok(obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_js_error(scope, "createBindGroupLayout requires a descriptor object");
        return;
    };
    let label = get_str_prop(scope, obj, "label").unwrap_or_default();
    let mut entries = Vec::new();
    if let Some(e_val) = get_prop(scope, obj, "entries") {
        if let Ok(arr) = v8::Local::<v8::Array>::try_from(e_val) {
            for i in 0..arr.length() {
                if let Some(eo) = arr.get_index(scope, i).and_then(|v| v8::Local::<v8::Object>::try_from(v).ok()) {
                    let binding = get_u32_prop(scope, eo, "binding").unwrap_or(i);
                    let visibility = get_u32_prop(scope, eo, "visibility").unwrap_or(0x7);
                    let kind = if let Some(bo) = get_prop(scope, eo, "buffer").and_then(|v| v8::Local::<v8::Object>::try_from(v).ok()) {
                        BglEntryKind::Buffer {
                            ty: get_str_prop(scope, bo, "type").unwrap_or_else(|| String::from("uniform")),
                            has_dynamic_offset: get_bool_prop(scope, bo, "hasDynamicOffset").unwrap_or(false),
                            min_binding_size: get_u64_prop(scope, bo, "minBindingSize").unwrap_or(0),
                        }
                    } else if let Some(so) = get_prop(scope, eo, "sampler").and_then(|v| v8::Local::<v8::Object>::try_from(v).ok()) {
                        BglEntryKind::Sampler {
                            ty: get_str_prop(scope, so, "type").unwrap_or_else(|| String::from("filtering")),
                        }
                    } else if let Some(to) = get_prop(scope, eo, "texture").and_then(|v| v8::Local::<v8::Object>::try_from(v).ok()) {
                        BglEntryKind::Texture {
                            sample_type: get_str_prop(scope, to, "sampleType").unwrap_or_else(|| String::from("float")),
                            view_dimension: get_str_prop(scope, to, "viewDimension").unwrap_or_else(|| String::from("2d")),
                            multisampled: get_bool_prop(scope, to, "multisampled").unwrap_or(false),
                        }
                    } else if let Some(st) = get_prop(scope, eo, "storageTexture").and_then(|v| v8::Local::<v8::Object>::try_from(v).ok()) {
                        BglEntryKind::StorageTexture {
                            access: get_str_prop(scope, st, "access").unwrap_or_else(|| String::from("write-only")),
                            format: get_str_prop(scope, st, "format").unwrap_or_else(|| String::from("rgba16float")),
                            view_dimension: get_str_prop(scope, st, "viewDimension").unwrap_or_else(|| String::from("2d")),
                        }
                    } else if get_prop(scope, eo, "accelerationStructure").is_some() {
                        BglEntryKind::AccelerationStructure
                    } else {
                        BglEntryKind::Buffer {
                            ty: String::from("uniform"),
                            has_dynamic_offset: false,
                            min_binding_size: 0,
                        }
                    };
                    entries.push(BindGroupLayoutEntryInput { binding, visibility, kind });
                }
            }
        }
    }
    match host.create_bind_group_layout(&label, &entries) {
        Ok(id) => rv.set(v8::Integer::new_from_unsigned(scope, id).into()),
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_create_pipeline_layout(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let Ok(obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_js_error(scope, "createPipelineLayout requires a descriptor object");
        return;
    };
    let label = get_str_prop(scope, obj, "label").unwrap_or_default();
    let bgl_ids = parse_u32_vec_prop(scope, obj, "bindGroupLayoutIds");
    match host.create_pipeline_layout(&label, &bgl_ids) {
        Ok(id) => rv.set(v8::Integer::new_from_unsigned(scope, id).into()),
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_create_query_set(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let label = args.get(0).to_rust_string_lossy(scope);
    let kind = args.get(1).to_rust_string_lossy(scope);
    let count = args.get(2).uint32_value(scope).unwrap_or(2);
    match host.create_query_set(&label, &kind, count) {
        Ok(id) => rv.set(v8::Integer::new_from_unsigned(scope, id).into()),
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_destroy_query_set(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    _rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    host.destroy_query_set(args.get(0).uint32_value(scope).unwrap_or(0));
}

fn parse_blend_comp(scope: &mut v8::PinScope<'_, '_>, obj: v8::Local<'_, v8::Object>) -> BlendComponentInput {
    BlendComponentInput {
        src_factor: get_str_prop(scope, obj, "srcFactor").unwrap_or_else(|| String::from("one")),
        dst_factor: get_str_prop(scope, obj, "dstFactor").unwrap_or_else(|| String::from("zero")),
        operation: get_str_prop(scope, obj, "operation").unwrap_or_else(|| String::from("add")),
    }
}

fn parse_stencil_face(scope: &mut v8::PinScope<'_, '_>, obj: v8::Local<'_, v8::Object>) -> StencilFaceInput {
    StencilFaceInput {
        compare: get_str_prop(scope, obj, "compare").unwrap_or_else(|| String::from("always")),
        fail_op: get_str_prop(scope, obj, "failOp").unwrap_or_else(|| String::from("keep")),
        depth_fail_op: get_str_prop(scope, obj, "depthFailOp").unwrap_or_else(|| String::from("keep")),
        pass_op: get_str_prop(scope, obj, "passOp").unwrap_or_else(|| String::from("keep")),
    }
}

fn op_create_render_pipeline(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let res = if let Ok(obj) = v8::Local::<v8::Object>::try_from(args.get(0)) {
        let label = get_str_prop(scope, obj, "label").unwrap_or_default();
        let pipeline_layout_id = get_u32_prop(scope, obj, "pipelineLayoutId").filter(|&id| id > 0);
        let vs_id = get_u32_prop(scope, obj, "vertexShaderId").unwrap_or(0);
        let vs_entry = get_str_prop(scope, obj, "vertexEntry");
        let vertex_constants = parse_constants_prop(scope, obj, "vertexConstants");
        let fs_id = get_u32_prop(scope, obj, "fragmentShaderId").filter(|&id| id > 0);
        let fs_entry = get_str_prop(scope, obj, "fragmentEntry");
        let fragment_constants = parse_constants_prop(scope, obj, "fragmentConstants");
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

        let mut color_targets = Vec::new();
        if let Some(ct_val) = get_prop(scope, obj, "colorTargets") {
            if let Ok(ct_arr) = v8::Local::<v8::Array>::try_from(ct_val) {
                for i in 0..ct_arr.length() {
                    if let Some(to) = ct_arr.get_index(scope, i).and_then(|v| v8::Local::<v8::Object>::try_from(v).ok()) {
                        let format = get_str_prop(scope, to, "format").unwrap_or_else(|| String::from("rgba8unorm"));
                        let write_mask = get_u32_prop(scope, to, "writeMask").unwrap_or(0xF);
                        let blend = get_prop(scope, to, "blend")
                            .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())
                            .map(|bo| {
                                let color = get_prop(scope, bo, "color")
                                    .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())
                                    .map(|c| parse_blend_comp(scope, c))
                                    .unwrap_or(BlendComponentInput {
                                        src_factor: String::from("one"),
                                        dst_factor: String::from("zero"),
                                        operation: String::from("add"),
                                    });
                                let alpha = get_prop(scope, bo, "alpha")
                                    .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())
                                    .map(|c| parse_blend_comp(scope, c))
                                    .unwrap_or(BlendComponentInput {
                                        src_factor: String::from("one"),
                                        dst_factor: String::from("zero"),
                                        operation: String::from("add"),
                                    });
                                BlendStateInput { color, alpha }
                            });
                        color_targets.push(ColorTargetInput { format, blend, write_mask });
                    }
                }
            }
        }

        let stencil_front = get_prop(scope, obj, "stencilFront")
            .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())
            .map(|o| parse_stencil_face(scope, o));
        let stencil_back = get_prop(scope, obj, "stencilBack")
            .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())
            .map(|o| parse_stencil_face(scope, o));

        let desc = RenderPipelineDescInput {
            label,
            pipeline_layout_id,
            vertex_shader_id: vs_id,
            vertex_entry: vs_entry,
            vertex_constants,
            fragment_shader_id: fs_id,
            fragment_entry: fs_entry,
            fragment_constants,
            auto_fragment,
            vertex_buffers,
            color_formats,
            color_targets,
            blend_alpha: get_bool_prop(scope, obj, "blendAlpha").unwrap_or(false),
            depth_format: get_str_prop(scope, obj, "depthFormat"),
            depth_write_enabled: get_bool_prop(scope, obj, "depthWriteEnabled").unwrap_or(true),
            depth_compare: get_str_prop(scope, obj, "depthCompare").unwrap_or_else(|| String::from("greater-equal")),
            depth_bias: get_i32_prop(scope, obj, "depthBias").unwrap_or(0),
            depth_bias_slope_scale: get_f64_prop(scope, obj, "depthBiasSlopeScale").unwrap_or(0.0) as f32,
            depth_bias_clamp: get_f64_prop(scope, obj, "depthBiasClamp").unwrap_or(0.0) as f32,
            stencil_front,
            stencil_back,
            stencil_read_mask: get_u32_prop(scope, obj, "stencilReadMask").unwrap_or(0xff),
            stencil_write_mask: get_u32_prop(scope, obj, "stencilWriteMask").unwrap_or(0xff),
            topology: get_str_prop(scope, obj, "topology").unwrap_or_else(|| String::from("triangle-list")),
            strip_index_format: get_str_prop(scope, obj, "stripIndexFormat"),
            front_face: get_str_prop(scope, obj, "frontFace").unwrap_or_else(|| String::from("ccw")),
            cull_mode: get_str_prop(scope, obj, "cullMode"),
            unclipped_depth: get_bool_prop(scope, obj, "unclippedDepth").unwrap_or(false),
            sample_count: get_u32_prop(scope, obj, "sampleCount").unwrap_or(1),
            alpha_to_coverage_enabled: get_bool_prop(scope, obj, "alphaToCoverageEnabled").unwrap_or(false),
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
    let res = if let Ok(obj) = v8::Local::<v8::Object>::try_from(args.get(0)) {
        let desc = ComputePipelineDescInput {
            label: get_str_prop(scope, obj, "label").unwrap_or_default(),
            pipeline_layout_id: get_u32_prop(scope, obj, "pipelineLayoutId").filter(|&id| id > 0),
            shader_id: get_u32_prop(scope, obj, "shaderId").unwrap_or(0),
            entry_point: get_str_prop(scope, obj, "entryPoint"),
            constants: parse_constants_prop(scope, obj, "constants"),
        };
        host.create_compute_pipeline_with_desc(&desc)
    } else {
        let label = args.get(0).to_rust_string_lossy(scope);
        let shader_id = args.get(1).uint32_value(scope).unwrap_or(0);
        let ep_val = args.get(2);
        let ep = if ep_val.is_undefined() || ep_val.is_null() {
            None
        } else {
            Some(ep_val.to_rust_string_lossy(scope))
        };
        host.create_compute_pipeline(&label, shader_id, ep.as_deref())
    };
    match res {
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
    let explicit_layout_id = get_u32_prop(scope, obj, "layoutId").filter(|&id| id > 0);
    let target = if let Some(layout_id) = explicit_layout_id {
        BindGroupLayoutTarget::Explicit { layout_id }
    } else {
        let pipeline_id = get_u32_prop(scope, obj, "pipelineId").unwrap_or(0);
        let group_index = get_u32_prop(scope, obj, "groupIndex").unwrap_or(0);
        let is_compute = get_bool_prop(scope, obj, "isCompute").unwrap_or(false);
        if is_compute {
            BindGroupLayoutTarget::ComputePipeline { pipeline_id, group_index }
        } else {
            BindGroupLayoutTarget::RenderPipeline { pipeline_id, group_index }
        }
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
                        "textureView" => BindResourceInput::TextureViewById {
                            view_id: get_u32_prop(scope, eo, "viewId").unwrap_or(0),
                        },
                        "texture" => BindResourceInput::TextureView {
                            texture_id: get_u32_prop(scope, eo, "textureId").unwrap_or(0),
                        },
                        "sampler" => BindResourceInput::Sampler {
                            sampler_id: get_u32_prop(scope, eo, "samplerId").unwrap_or(0),
                        },
                        "tlas" => BindResourceInput::Tlas {
                            tlas_id: get_u32_prop(scope, eo, "tlasId").unwrap_or(0),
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
                    let view_id = get_u32_prop(scope, co, "viewId").unwrap_or(0);
                    let resolve_view_id = get_u32_prop(scope, co, "resolveViewId").filter(|&id| id > 0);
                    let depth_slice = get_u32_prop(scope, co, "depthSlice");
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
                    color_attachments.push(ColorAttachmentInput {
                        texture_id,
                        view_id,
                        resolve_view_id,
                        depth_slice,
                        clear_color,
                        store,
                    });
                }
            }
        }
    }

    let depth_attachment = get_prop(scope, obj, "depthAttachment")
        .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())
        .map(|da| {
            let load_op = get_str_prop(scope, da, "loadOp");
            let has_depth_ops = load_op.is_some();
            let clear_value = if load_op.as_deref().unwrap_or("load").eq_ignore_ascii_case("load") {
                None
            } else {
                Some(get_f64_prop(scope, da, "clearValue").unwrap_or(0.0) as f32)
            };
            let s_load = get_str_prop(scope, da, "stencilLoadOp");
            let has_stencil_ops = s_load.is_some();
            let stencil_load_clear = s_load.as_deref().map(|s| s.eq_ignore_ascii_case("clear")).unwrap_or(false);
            DepthAttachmentInput {
                texture_id: get_u32_prop(scope, da, "textureId").unwrap_or(0),
                view_id: get_u32_prop(scope, da, "viewId").unwrap_or(0),
                clear_value,
                depth_store: get_bool_prop(scope, da, "depthStore").unwrap_or(true),
                depth_read_only: get_bool_prop(scope, da, "depthReadOnly").unwrap_or(false),
                has_depth_ops,
                stencil_clear_value: get_u32_prop(scope, da, "stencilClearValue"),
                stencil_load_clear,
                stencil_store: get_bool_prop(scope, da, "stencilStore").unwrap_or(true),
                stencil_read_only: get_bool_prop(scope, da, "stencilReadOnly").unwrap_or(false),
                has_stencil_ops,
            }
        });

    let timestamp_writes = parse_timestamp_writes(scope, obj);

    let mut commands = Vec::new();
    if let Some(c_val) = get_prop(scope, obj, "commands") {
        if let Ok(arr) = v8::Local::<v8::Array>::try_from(c_val) {
            for i in 0..arr.length() {
                if let Some(co) = arr.get_index(scope, i).and_then(|v| v8::Local::<v8::Object>::try_from(v).ok()) {
                    let op = get_str_prop(scope, co, "op").unwrap_or_default();
                    if op == "executeBundles" {
                        let bundle_ids = parse_u32_vec_prop(scope, co, "bundleIds");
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
        timestamp_writes,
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
    let timestamp_writes = parse_timestamp_writes(scope, obj);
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
                        "setBindGroup" => {
                            let group_index = get_u32_prop(scope, co, "index").unwrap_or(0);
                            let bind_group_id = get_u32_prop(scope, co, "bindGroupId").unwrap_or(0);
                            let dynamic_offsets = parse_u32_vec_prop(scope, co, "dynamicOffsets");
                            if dynamic_offsets.is_empty() {
                                commands.push(ComputePassCmd::SetBindGroup { group_index, bind_group_id });
                            } else {
                                commands.push(ComputePassCmd::SetBindGroupDynamic {
                                    group_index,
                                    bind_group_id,
                                    dynamic_offsets,
                                });
                            }
                        }
                        "dispatchWorkgroups" => commands.push(ComputePassCmd::DispatchWorkgroups {
                            x: get_u32_prop(scope, co, "x").unwrap_or(1),
                            y: get_u32_prop(scope, co, "y").unwrap_or(1),
                            z: get_u32_prop(scope, co, "z").unwrap_or(1),
                        }),
                        "dispatchWorkgroupsIndirect" => commands.push(ComputePassCmd::DispatchWorkgroupsIndirect {
                            indirect_buffer_id: get_u32_prop(scope, co, "bufferId").unwrap_or(0),
                            indirect_offset: get_u64_prop(scope, co, "offset").unwrap_or(0),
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
    match host.record_compute_pass(enc_id, &ComputePassDescInput { label, timestamp_writes, commands }) {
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

fn op_copy_texture_to_texture(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let enc_id = args.get(0).uint32_value(scope).unwrap_or(0);
    let (Ok(src_o), Ok(dst_o)) = (
        v8::Local::<v8::Object>::try_from(args.get(1)),
        v8::Local::<v8::Object>::try_from(args.get(2)),
    ) else {
        throw_js_error(scope, "copyTextureToTexture requires src and dst objects");
        return;
    };
    let src = parse_tex_target(scope, src_o);
    let dst = parse_tex_target(scope, dst_o);
    let w = args.get(3).uint32_value(scope).unwrap_or(1);
    let h = args.get(4).uint32_value(scope).unwrap_or(1);
    let d = args.get(5).uint32_value(scope).unwrap_or(1);
    match host.copy_texture_to_texture(enc_id, &src, &dst, [w, h, d]) {
        Ok(()) => rv.set(v8::Boolean::new(scope, true).into()),
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_copy_texture_to_buffer(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let enc_id = args.get(0).uint32_value(scope).unwrap_or(0);
    let (Ok(src_o), Ok(dst_o)) = (
        v8::Local::<v8::Object>::try_from(args.get(1)),
        v8::Local::<v8::Object>::try_from(args.get(2)),
    ) else {
        throw_js_error(scope, "copyTextureToBuffer requires src and dst objects");
        return;
    };
    let src = parse_tex_target(scope, src_o);
    let dst_buf = get_u32_prop(scope, dst_o, "bufferId").unwrap_or(0);
    let dst_off = get_u64_prop(scope, dst_o, "offset").unwrap_or(0);
    let bpr = get_u32_prop(scope, dst_o, "bytesPerRow");
    let rpi = get_u32_prop(scope, dst_o, "rowsPerImage");
    let w = args.get(3).uint32_value(scope).unwrap_or(1);
    let h = args.get(4).uint32_value(scope).unwrap_or(1);
    let d = args.get(5).uint32_value(scope).unwrap_or(1);
    match host.copy_texture_to_buffer(enc_id, &src, dst_buf, dst_off, bpr, rpi, [w, h, d]) {
        Ok(()) => rv.set(v8::Boolean::new(scope, true).into()),
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_copy_buffer_to_texture(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let enc_id = args.get(0).uint32_value(scope).unwrap_or(0);
    let (Ok(src_o), Ok(dst_o)) = (
        v8::Local::<v8::Object>::try_from(args.get(1)),
        v8::Local::<v8::Object>::try_from(args.get(2)),
    ) else {
        throw_js_error(scope, "copyBufferToTexture requires src and dst objects");
        return;
    };
    let src_buf = get_u32_prop(scope, src_o, "bufferId").unwrap_or(0);
    let src_off = get_u64_prop(scope, src_o, "offset").unwrap_or(0);
    let bpr = get_u32_prop(scope, src_o, "bytesPerRow");
    let rpi = get_u32_prop(scope, src_o, "rowsPerImage");
    let dst = parse_tex_target(scope, dst_o);
    let w = args.get(3).uint32_value(scope).unwrap_or(1);
    let h = args.get(4).uint32_value(scope).unwrap_or(1);
    let d = args.get(5).uint32_value(scope).unwrap_or(1);
    match host.copy_buffer_to_texture(enc_id, src_buf, src_off, bpr, rpi, &dst, [w, h, d]) {
        Ok(()) => rv.set(v8::Boolean::new(scope, true).into()),
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_clear_buffer(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let enc_id = args.get(0).uint32_value(scope).unwrap_or(0);
    let buf_id = args.get(1).uint32_value(scope).unwrap_or(0);
    let off = args.get(2).number_value(scope).unwrap_or(0.0).max(0.0) as u64;
    let size = if args.length() > 3 && !args.get(3).is_undefined() && !args.get(3).is_null() {
        Some(args.get(3).number_value(scope).unwrap_or(0.0).max(0.0) as u64)
    } else {
        None
    };
    match host.clear_buffer(enc_id, buf_id, off, size) {
        Ok(()) => rv.set(v8::Boolean::new(scope, true).into()),
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_resolve_query_set(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let enc_id = args.get(0).uint32_value(scope).unwrap_or(0);
    let qs_id = args.get(1).uint32_value(scope).unwrap_or(0);
    let first = args.get(2).uint32_value(scope).unwrap_or(0);
    let count = args.get(3).uint32_value(scope).unwrap_or(0);
    let dst_id = args.get(4).uint32_value(scope).unwrap_or(0);
    let dst_off = args.get(5).number_value(scope).unwrap_or(0.0).max(0.0) as u64;
    match host.resolve_query_set(enc_id, qs_id, first, count, dst_id, dst_off) {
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
    let offset = if args.length() > 1 && !args.get(1).is_undefined() && !args.get(1).is_null() {
        args.get(1).number_value(scope).unwrap_or(0.0).max(0.0) as u64
    } else {
        0
    };
    let size = if args.length() > 2 && !args.get(2).is_undefined() && !args.get(2).is_null() {
        Some(args.get(2).number_value(scope).unwrap_or(0.0).max(0.0) as u64)
    } else {
        None
    };
    match host.readback_buffer_range(buf_id, offset, size) {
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

fn op_take_last_validation_error(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    match host.take_last_validation_error() {
        Some(msg) => {
            let s = v8::String::new(scope, &msg).unwrap();
            rv.set(s.into());
        }
        None => rv.set(v8::null(scope).into()),
    }
}

fn op_poll_device(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    _rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let wait = args.get(0).boolean_value(scope);
    host.poll_device(wait);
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
        Err(e) => throw_js_error(scope, &e),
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
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_rt_wgsl_sources(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let out = v8::Object::new(scope);
    let s_ddgi = v8::String::new(scope, RT_DDGI_TRACE_WGSL).unwrap();
    let s_ssr = v8::String::new(scope, RT_SSR_HYBRID_WGSL).unwrap();
    let s_sh = v8::String::new(scope, RT_SHADOWS_WGSL).unwrap();
    let s_pt = v8::String::new(scope, RT_PATHTRACE_WGSL).unwrap();
    set_prop(scope, out, "ddgi", s_ddgi.into());
    set_prop(scope, out, "ssr", s_ssr.into());
    set_prop(scope, out, "shadows", s_sh.into());
    set_prop(scope, out, "pathtrace", s_pt.into());
    rv.set(out.into());
}

fn op_rt_create_blas(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let Ok(obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_js_error(scope, "createBlas requires a descriptor object");
        return;
    };
    let label = get_str_prop(scope, obj, "label").unwrap_or_default();
    let vertex_count = get_u32_prop(scope, obj, "vertexCount").unwrap_or(3);
    let index_count = get_u32_prop(scope, obj, "indexCount").filter(|&c| c > 0);
    let index_format = get_str_prop(scope, obj, "indexFormat");
    let vertex_stride = get_u64_prop(scope, obj, "vertexStride").unwrap_or(48);
    let dynamic_fast_build = get_bool_prop(scope, obj, "dynamic").unwrap_or(false);
    match host.create_blas(
        &label,
        vertex_count,
        index_count,
        index_format.as_deref(),
        vertex_stride,
        dynamic_fast_build,
    ) {
        Ok((id, bytes)) => {
            let res = v8::Object::new(scope);
            let id_v = v8::Integer::new_from_unsigned(scope, id);
            let bytes_v = v8::Number::new(scope, bytes as f64);
            set_prop(scope, res, "id", id_v.into());
            set_prop(scope, res, "estimatedBytes", bytes_v.into());
            rv.set(res.into());
        }
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_rt_build_blas(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let enc_id = args.get(0).uint32_value(scope).unwrap_or(0);
    let blas_id = args.get(1).uint32_value(scope).unwrap_or(0);
    let vbuf_id = args.get(2).uint32_value(scope).unwrap_or(0);
    let first_v = args.get(3).uint32_value(scope).unwrap_or(0);
    let ibuf_id = args.get(4).uint32_value(scope).filter(|&id| id > 0);
    let first_i = args.get(5).uint32_value(scope);
    match host.build_blas(enc_id, blas_id, vbuf_id, first_v, ibuf_id, first_i) {
        Ok(()) => rv.set(v8::Boolean::new(scope, true).into()),
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_rt_compact_blas(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let blas_id = args.get(0).uint32_value(scope).unwrap_or(0);
    match host.compact_blas(blas_id) {
        Ok((ok, bytes)) => {
            let res = v8::Object::new(scope);
            let ok_v = v8::Boolean::new(scope, ok);
            let b_v = v8::Number::new(scope, bytes as f64);
            set_prop(scope, res, "compacted", ok_v.into());
            set_prop(scope, res, "estimatedBytes", b_v.into());
            rv.set(res.into());
        }
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_rt_destroy_blas(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    _rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    host.destroy_blas(args.get(0).uint32_value(scope).unwrap_or(0));
}

fn op_rt_create_tlas(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let label = args.get(0).to_rust_string_lossy(scope);
    let max_inst = args.get(1).uint32_value(scope).unwrap_or(1);
    match host.create_tlas(&label, max_inst) {
        Ok((id, bytes)) => {
            let res = v8::Object::new(scope);
            let id_v = v8::Integer::new_from_unsigned(scope, id);
            let b_v = v8::Number::new(scope, bytes as f64);
            set_prop(scope, res, "id", id_v.into());
            set_prop(scope, res, "estimatedBytes", b_v.into());
            rv.set(res.into());
        }
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_rt_build_tlas(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let enc_id = args.get(0).uint32_value(scope).unwrap_or(0);
    let tlas_id = args.get(1).uint32_value(scope).unwrap_or(0);
    let mut instances = Vec::new();
    if let Ok(arr) = v8::Local::<v8::Array>::try_from(args.get(2)) {
        for i in 0..arr.length() {
            if let Some(io) = arr.get_index(scope, i).and_then(|v| v8::Local::<v8::Object>::try_from(v).ok()) {
                let blas_id = get_u32_prop(scope, io, "blasId").unwrap_or(0);
                let custom_data = get_u32_prop(scope, io, "customData").unwrap_or(i);
                let mask = get_u32_prop(scope, io, "mask").unwrap_or(0xff) as u8;
                let mut transform = [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
                if let Some(tv) = get_prop(scope, io, "transform") {
                    if let Some(sl) = unsafe { typed_array_slice::<f32>(tv) } {
                        for k in 0..sl.len().min(12) {
                            transform[k] = sl[k];
                        }
                    } else if let Ok(ta) = v8::Local::<v8::Array>::try_from(tv) {
                        for k in 0..ta.length().min(12) {
                            if let Some(v) = ta.get_index(scope, k).and_then(|x| x.number_value(scope)) {
                                transform[k as usize] = v as f32;
                            }
                        }
                    }
                }
                instances.push(TlasInstanceInput {
                    blas_id,
                    transform,
                    custom_data,
                    mask,
                });
            }
        }
    }
    match host.build_tlas(enc_id, tlas_id, &instances) {
        Ok(()) => rv.set(v8::Boolean::new(scope, true).into()),
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_rt_destroy_tlas(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    _rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    host.destroy_tlas(args.get(0).uint32_value(scope).unwrap_or(0));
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
// Wave 3 & Wave 4 Ops — Native Upscaler (MetalFX/DLSS), Transparent HUD & OIDN
// ============================================================================

fn op_upscaler_info(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let (avail, active, sync_mode) = host.upscaler_info();
    let out = v8::Object::new(scope);
    let arr = v8::Array::new(scope, avail.len() as i32);
    for (idx, name) in avail.iter().enumerate() {
        let s = v8::String::new(scope, name).unwrap();
        arr.set_index(scope, idx as u32, s.into());
    }
    set_prop(scope, out, "available", arr.into());
    let active_val: v8::Local<v8::Value> = match active {
        Some(a) => v8::String::new(scope, a).unwrap().into(),
        None => v8::null(scope).into(),
    };
    set_prop(scope, out, "active", active_val);
    let sm = v8::String::new(scope, sync_mode.as_str()).unwrap();
    set_prop(scope, out, "syncMode", sm.into());
    rv.set(out.into());
}

fn op_upscaler_execute(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let enc_id = args.get(0).uint32_value(scope).unwrap_or(0);
    let Ok(desc) = v8::Local::<v8::Object>::try_from(args.get(1)) else {
        rv.set(v8::Boolean::new(scope, false).into());
        return;
    };
    let color_id = get_u32_prop(scope, desc, "colorViewId").unwrap_or(0);
    let depth_id = get_u32_prop(scope, desc, "depthViewId").unwrap_or(0);
    let motion_id = get_u32_prop(scope, desc, "motionViewId").unwrap_or(0);
    let reactive_id = get_u32_prop(scope, desc, "reactiveViewId");
    let output_id = get_u32_prop(scope, desc, "outputViewId").unwrap_or(0);
    let cfg = gelatin_wgpu_host::upscaler::UpscalerConfig {
        render_width: get_u32_prop(scope, desc, "renderWidth").unwrap_or(1),
        render_height: get_u32_prop(scope, desc, "renderHeight").unwrap_or(1),
        display_width: get_u32_prop(scope, desc, "displayWidth").unwrap_or(1),
        display_height: get_u32_prop(scope, desc, "displayHeight").unwrap_or(1),
        hdr: true,
        reactive_mask: reactive_id.is_some(),
    };
    let params = gelatin_wgpu_host::upscaler::UpscaleFrameParams {
        jitter_x: get_f64_prop(scope, desc, "jitterX").unwrap_or(0.0) as f32,
        jitter_y: get_f64_prop(scope, desc, "jitterY").unwrap_or(0.0) as f32,
        reset: get_bool_prop(scope, desc, "reset").unwrap_or(false),
        sharpness: get_f64_prop(scope, desc, "sharpness").unwrap_or(0.25) as f32,
    };
    match host.execute_native_upscaler(
        enc_id,
        color_id,
        depth_id,
        motion_id,
        reactive_id,
        output_id,
        cfg,
        params,
    ) {
        Ok(handled) => rv.set(v8::Boolean::new(scope, handled).into()),
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_oidn_info(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let out = v8::Object::new(scope);
    let comp = v8::Boolean::new(scope, cfg!(feature = "oidn"));
    let avail = v8::Boolean::new(scope, host.oidn_available());
    set_prop(scope, out, "compiled", comp.into());
    set_prop(scope, out, "available", avail.into());
    rv.set(out.into());
}

fn op_oidn_denoise_still(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let w = args.get(1).uint32_value(scope).unwrap_or(0) as usize;
    let h = args.get(2).uint32_value(scope).unwrap_or(0) as usize;
    let Some(slice) = (unsafe { typed_array_slice_mut::<f32>(args.get(0)) }) else {
        throw_js_error(scope, "oidn.denoiseStill expects a Float32Array RGBA32F buffer");
        return;
    };
    match host.oidn_denoise_still(slice, w, h) {
        Ok(ran) => rv.set(v8::Boolean::new(scope, ran).into()),
        Err(e) => throw_js_error(scope, &e),
    }
}

fn op_hud_info(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let out = v8::Object::new(scope);
    let b = v8::String::new(scope, host.hud.backend.as_str()).unwrap();
    let act = v8::Boolean::new(scope, host.hud.active);
    let foc = v8::Boolean::new(scope, host.hud.text_input_focused);
    let boot = v8::String::new(scope, GELATIN_HUD_BOOTSTRAP_JS).unwrap();
    set_prop(scope, out, "backend", b.into());
    set_prop(scope, out, "active", act.into());
    set_prop(scope, out, "textInputFocused", foc.into());
    set_prop(scope, out, "bootstrapScript", boot.into());
    rv.set(out.into());
}

fn op_hud_load_html(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    _rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let html = args.get(0).to_rust_string_lossy(scope);
    host.hud.load_html(html);
}

fn op_hud_set_rects(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    _rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let mut flat = Vec::new();
    if let Ok(arr) = v8::Local::<v8::Array>::try_from(args.get(0)) {
        for i in 0..arr.length() {
            if let Some(n) = arr.get_index(scope, i).and_then(|v| v.number_value(scope)) {
                flat.push(n);
            }
        }
    }
    host.hud.set_interactive_rects_flat(&flat);
}

fn op_hud_hit_test(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let x = args.get(0).number_value(scope).unwrap_or(0.0);
    let y = args.get(1).number_value(scope).unwrap_or(0.0);
    rv.set(v8::Boolean::new(scope, host.hud.hit_test(x, y)).into());
}

fn op_hud_set_text_focused(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    _rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    host.hud.text_input_focused = args.get(0).boolean_value(scope);
}

fn op_hud_post_message(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    _rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let msg = args.get(0).to_rust_string_lossy(scope);
    host.hud.post_to_hud(msg);
}

fn op_hud_drain_messages(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let msgs = host.hud.drain_from_hud();
    let arr = v8::Array::new(scope, msgs.len() as i32);
    for (i, m) in msgs.iter().enumerate() {
        let s = v8::String::new(scope, m).unwrap();
        arr.set_index(scope, i as u32, s.into());
    }
    rv.set(arr.into());
}

fn op_hud_create_shm(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let len = args.get(0).uint32_value(scope).unwrap_or(64) as usize;
    let id = host.hud.create_shared_buffer(len);
    rv.set(v8::Integer::new_from_unsigned(scope, id).into());
}

fn op_hud_write_shm(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    _rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let id = args.get(0).uint32_value(scope).unwrap_or(0);
    let offset = args.get(1).uint32_value(scope).unwrap_or(0) as usize;
    let Some(bytes) = (unsafe { raw_bytes_slice(args.get(2)) }) else {
        throw_js_error(scope, "writeSharedBuffer expects ArrayBuffer or TypedArray");
        return;
    };
    if let Err(e) = host.hud.write_shared_buffer(id, offset, bytes) {
        throw_js_error(scope, &e);
    }
}

fn op_hud_read_shm(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let id = args.get(0).uint32_value(scope).unwrap_or(0);
    let Some(bytes) = host.hud.read_shared_buffer(id) else {
        rv.set(v8::null(scope).into());
        return;
    };
    let len = bytes.len();
    let store = v8::ArrayBuffer::new_backing_store_from_vec(bytes.to_vec()).make_shared();
    let ab = v8::ArrayBuffer::with_backing_store(scope, &store);
    let u8a = v8::Uint8Array::new(scope, ab, 0, len).unwrap();
    rv.set(u8a.into());
}

fn op_hud_destroy_shm(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    _rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let id = args.get(0).uint32_value(scope).unwrap_or(0);
    host.hud.destroy_shared_buffer(id);
}

fn op_hud_resolve_scheme(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments<'_>,
    mut rv: v8::ReturnValue<v8::Value>,
) {
    let host = unsafe { host_from_args(&args) };
    let url = args.get(0).to_rust_string_lossy(scope);
    let Some((mime, bytes)) = host.hud.resolve_custom_scheme(&url) else {
        rv.set(v8::null(scope).into());
        return;
    };
    let out = v8::Object::new(scope);
    let m = v8::String::new(scope, &mime).unwrap();
    let len = bytes.len();
    let store = v8::ArrayBuffer::new_backing_store_from_vec(bytes).make_shared();
    let ab = v8::ArrayBuffer::with_backing_store(scope, &store);
    let u8a = v8::Uint8Array::new(scope, ab, 0, len).unwrap();
    set_prop(scope, out, "mime", m.into());
    set_prop(scope, out, "bytes", u8a.into());
    rv.set(out.into());
}

// ============================================================================
// W3C `navigator.gpu` + Virtual Canvas + rAF Event Loop JS Bootstrap
// ============================================================================

const W3C_NAVIGATOR_GPU_BOOTSTRAP_JS: &str = r#"
(() => {
  const ops = globalThis.__gelatinGpuOps;
  const SWAPCHAIN_TEX_ID = 4294967294;
  const SWAPCHAIN_VIEW_ID = 4294967295;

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
  globalThis.GPUColorWrite = Object.freeze({ RED: 0x1, GREEN: 0x2, BLUE: 0x4, ALPHA: 0x8, ALL: 0xF });

  function parseExtent3D(size, fallbackW = 1, fallbackH = 1, fallbackD = 1) {
    if (!size) return [fallbackW, fallbackH, fallbackD];
    if (Array.isArray(size)) return [size[0] || fallbackW, size[1] || fallbackH, size[2] || fallbackD];
    return [size.width || fallbackW, size.height || fallbackH, size.depthOrArrayLayers || fallbackD];
  }
  function parseOrigin3D(origin) {
    if (!origin) return [0, 0, 0];
    if (Array.isArray(origin)) return [origin[0] || 0, origin[1] || 0, origin[2] || 0];
    return [origin.x || 0, origin.y || 0, origin.z || 0];
  }
  function normalizeClearColor(cv) {
    if (!cv) return [0, 0, 0, 1];
    if (Array.isArray(cv)) return [cv[0] ?? 0, cv[1] ?? 0, cv[2] ?? 0, cv[3] ?? 1];
    return [cv.r ?? 0, cv.g ?? 0, cv.b ?? 0, cv.a ?? 1];
  }

  class GPUBuffer {
    constructor(id, size, usage, label) {
      this._id = id;
      this.size = size;
      this.usage = usage;
      this.label = label;
      this.mapState = 'unmapped';
      this._mappedAb = null;
      this._mappedOffset = 0;
    }
    mapAsync(mode = 1, offset = 0, size) {
      try {
        const bytes = ops.readbackBuffer(this._id, offset || 0, size);
        this._mappedAb = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
        this._mappedOffset = offset || 0;
        this.mapState = 'mapped';
        return Promise.resolve();
      } catch (e) {
        return Promise.reject(e);
      }
    }
    getMappedRange(offset = 0, size) {
      if (!this._mappedAb) return new ArrayBuffer(size || 0);
      const start = Math.max(0, (offset || 0) - this._mappedOffset);
      if (size === undefined && start === 0) return this._mappedAb;
      const end = size === undefined ? this._mappedAb.byteLength : Math.min(this._mappedAb.byteLength, start + size);
      return this._mappedAb.slice(start, end);
    }
    unmap() {
      this._mappedAb = null;
      this.mapState = 'unmapped';
    }
    destroy() {
      this._mappedAb = null;
      this.mapState = 'unmapped';
      if (this._id) { ops.destroyBuffer(this._id); this._id = 0; }
    }
  }

  class GPUTextureView {
    constructor(id, tex, label) {
      this._id = id;
      this._texture = tex;
      this.label = label || '';
    }
  }

  class GPUTexture {
    constructor(id, width, height, depthOrArrayLayers, mipLevelCount, sampleCount, dimension, format, usage, label) {
      this._id = id;
      this.width = width;
      this.height = height;
      this.depthOrArrayLayers = depthOrArrayLayers || 1;
      this.mipLevelCount = mipLevelCount || 1;
      this.sampleCount = sampleCount || 1;
      this.dimension = dimension || '2d';
      this.format = format;
      this.usage = usage || 0;
      this.label = label || '';
    }
    createView(desc = {}) {
      if (this._id === SWAPCHAIN_TEX_ID) {
        return new GPUTextureView(SWAPCHAIN_VIEW_ID, this, desc.label || 'swapchain_view');
      }
      const vid = ops.createTextureView(this._id, desc || {});
      return new GPUTextureView(vid, this, desc?.label);
    }
    destroy() {
      if (this._id && this._id !== SWAPCHAIN_TEX_ID) {
        ops.destroyTexture(this._id);
        this._id = 0;
      }
    }
  }

  class GPUSampler {
    constructor(id, label) { this._id = id; this._isSampler = true; this.label = label || ''; }
  }
  class GPUBindGroupLayout {
    constructor(id, label) { this._id = id; this._isExplicitBgl = true; this.label = label || ''; }
  }
  class GPUPipelineLayout {
    constructor(id, label) { this._id = id; this.label = label || ''; }
  }
  class GPUQuerySet {
    constructor(id, type, count, label) { this._id = id; this.type = type; this.count = count; this.label = label || ''; }
    destroy() { if (this._id) { ops.destroyQuerySet(this._id); this._id = 0; } }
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

  function normalizeDynOffsets(dynamicOffsets, start, len) {
    if (!dynamicOffsets) return undefined;
    if (Array.isArray(dynamicOffsets)) return dynamicOffsets.length ? dynamicOffsets : undefined;
    if (ArrayBuffer.isView(dynamicOffsets)) {
      const s = start || 0;
      const n = len === undefined ? (dynamicOffsets.length - s) : len;
      if (n <= 0) return undefined;
      const out = [];
      for (let i = 0; i < n; i++) out.push(dynamicOffsets[s + i] >>> 0);
      return out;
    }
    return undefined;
  }

  class GPURenderBundleEncoder {
    constructor(desc = {}) {
      this.label = desc.label || '';
      this._colorFormats = Array.isArray(desc.colorFormats)
        ? desc.colorFormats.filter(Boolean)
        : (desc.depthStencilFormat ? [] : ['rgba8unorm']);
      this._depthFormat = desc.depthStencilFormat || null;
      this._sampleCount = desc.sampleCount || 1;
      this._draws = 0;
      this._cmds = [];
    }
    setPipeline(pipe) { this._cmds.push({ op: 'setPipeline', pipelineId: pipe?._id || 0 }); }
    setBindGroup(index, bg, dynamicOffsets, offStart, offLen) {
      const dyn = normalizeDynOffsets(dynamicOffsets, offStart, offLen);
      this._cmds.push({ op: 'setBindGroup', index: index || 0, bindGroupId: bg?._id || 0, ...(dyn ? { dynamicOffsets: dyn } : {}) });
    }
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
    drawIndirect(buf, offset = 0) {
      this._draws++;
      this._cmds.push({ op: 'drawIndirect', bufferId: buf?._id || 0, offset: offset || 0 });
    }
    drawIndexedIndirect(buf, offset = 0) {
      this._draws++;
      this._cmds.push({ op: 'drawIndexedIndirect', bufferId: buf?._id || 0, offset: offset || 0 });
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

  function packTimestampWrites(tw) {
    if (!tw || !tw.querySet?._id) return null;
    return {
      querySetId: tw.querySet._id,
      ...(tw.beginningOfPassWriteIndex !== undefined ? { beginningOfPassWriteIndex: tw.beginningOfPassWriteIndex } : {}),
      ...(tw.endOfPassWriteIndex !== undefined ? { endOfPassWriteIndex: tw.endOfPassWriteIndex } : {}),
    };
  }

  class GPURenderPassEncoder {
    constructor(enc, desc = {}) {
      this._enc = enc;
      this._label = desc.label || '';
      this._colorAttachments = (desc.colorAttachments || []).filter(Boolean).map((a) => ({
        textureId: a.view?._texture?._id || 0,
        viewId: a.view?._id || 0,
        ...(a.resolveTarget?._id ? { resolveViewId: a.resolveTarget._id } : {}),
        ...(a.depthSlice !== undefined ? { depthSlice: a.depthSlice } : {}),
        loadOp: a.loadOp || 'clear',
        clearColor: normalizeClearColor(a.clearValue),
        store: a.storeOp !== 'discard',
      }));
      const da = desc.depthStencilAttachment;
      this._depthAttachment = da ? {
        textureId: da.view?._texture?._id || 0,
        viewId: da.view?._id || 0,
        ...(da.depthLoadOp ? { loadOp: da.depthLoadOp } : {}),
        clearValue: da.depthClearValue ?? 0.0,
        depthStore: da.depthStoreOp !== 'discard',
        depthReadOnly: Boolean(da.depthReadOnly),
        ...(da.stencilLoadOp ? { stencilLoadOp: da.stencilLoadOp } : {}),
        ...(da.stencilClearValue !== undefined ? { stencilClearValue: da.stencilClearValue } : {}),
        stencilStore: da.stencilStoreOp !== 'discard',
        stencilReadOnly: Boolean(da.stencilReadOnly),
      } : null;
      this._timestampWrites = packTimestampWrites(desc.timestampWrites);
      this._cmds = [];
    }
    setPipeline(pipe) { this._cmds.push({ op: 'setPipeline', pipelineId: pipe?._id || 0 }); }
    setBindGroup(index, bg, dynamicOffsets, offStart, offLen) {
      const dyn = normalizeDynOffsets(dynamicOffsets, offStart, offLen);
      this._cmds.push({ op: 'setBindGroup', index: index || 0, bindGroupId: bg?._id || 0, ...(dyn ? { dynamicOffsets: dyn } : {}) });
    }
    setVertexBuffer(slot, buf, offset = 0, size) {
      this._cmds.push({ op: 'setVertexBuffer', slot: slot || 0, bufferId: buf?._id || 0, offset: offset || 0, ...(size !== undefined ? { size } : {}) });
    }
    setIndexBuffer(buf, format = 'uint32', offset = 0, size) {
      this._cmds.push({ op: 'setIndexBuffer', bufferId: buf?._id || 0, format, offset: offset || 0, ...(size !== undefined ? { size } : {}) });
    }
    setViewport(x, y, width, height, minDepth = 0, maxDepth = 1) {
      this._cmds.push({ op: 'setViewport', x, y, width, height, minDepth, maxDepth });
    }
    setScissorRect(x, y, width, height) {
      this._cmds.push({ op: 'setScissorRect', x, y, width, height });
    }
    setStencilReference(reference) {
      this._cmds.push({ op: 'setStencilReference', reference: reference >>> 0 });
    }
    setBlendConstant(color) {
      this._cmds.push({ op: 'setBlendConstant', color: normalizeClearColor(color) });
    }
    draw(vertexCount, instanceCount = 1, firstVertex = 0, firstInstance = 0) {
      this._cmds.push({ op: 'draw', vertexCount: vertexCount || 0, instanceCount: instanceCount || 1, firstVertex: firstVertex || 0, firstInstance: firstInstance || 0 });
    }
    drawIndexed(indexCount, instanceCount = 1, firstIndex = 0, baseVertex = 0, firstInstance = 0) {
      this._cmds.push({ op: 'drawIndexed', indexCount: indexCount || 0, instanceCount: instanceCount || 1, firstIndex: firstIndex || 0, baseVertex: baseVertex || 0, firstInstance: firstInstance || 0 });
    }
    drawIndirect(buf, offset = 0) {
      this._cmds.push({ op: 'drawIndirect', bufferId: buf?._id || 0, offset: offset || 0 });
    }
    drawIndexedIndirect(buf, offset = 0) {
      this._cmds.push({ op: 'drawIndexedIndirect', bufferId: buf?._id || 0, offset: offset || 0 });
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
        ...(this._timestampWrites ? { timestampWrites: this._timestampWrites } : {}),
        commands: this._cmds,
      });
    }
  }

  class GPUComputePassEncoder {
    constructor(enc, desc = {}) {
      this._enc = enc;
      this._label = desc.label || '';
      this._timestampWrites = packTimestampWrites(desc.timestampWrites);
      this._cmds = [];
    }
    setPipeline(pipe) { this._cmds.push({ op: 'setPipeline', pipelineId: pipe?._id || 0 }); }
    setBindGroup(index, bg, dynamicOffsets, offStart, offLen) {
      const dyn = normalizeDynOffsets(dynamicOffsets, offStart, offLen);
      this._cmds.push({ op: 'setBindGroup', index: index || 0, bindGroupId: bg?._id || 0, ...(dyn ? { dynamicOffsets: dyn } : {}) });
    }
    dispatchWorkgroups(x = 1, y = 1, z = 1) { this._cmds.push({ op: 'dispatchWorkgroups', x, y, z }); }
    dispatchWorkgroupsIndirect(buf, offset = 0) {
      this._cmds.push({ op: 'dispatchWorkgroupsIndirect', bufferId: buf?._id || 0, offset: offset || 0 });
    }
    end() {
      ops.recordComputePass(this._enc._id, {
        label: this._label,
        ...(this._timestampWrites ? { timestampWrites: this._timestampWrites } : {}),
        commands: this._cmds,
      });
    }
  }

  class GPUCommandEncoder {
    constructor(id, label) { this._id = id; this.label = label || ''; this._passes = 0; this._bundles = 0; }
    beginRenderPass(desc = {}) { this._passes++; return new GPURenderPassEncoder(this, desc); }
    beginComputePass(desc = {}) { this._passes++; return new GPUComputePassEncoder(this, desc); }
    copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
      ops.copyBufferToBuffer(this._id, src._id, srcOff || 0, dst._id, dstOff || 0, size || 0);
    }
    copyTextureToTexture(src, dst, copySize) {
      const [w, h, d] = parseExtent3D(copySize);
      ops.copyTextureToTexture(
        this._id,
        { textureId: src.texture._id, mipLevel: src.mipLevel || 0, origin: parseOrigin3D(src.origin), aspect: src.aspect || 'all' },
        { textureId: dst.texture._id, mipLevel: dst.mipLevel || 0, origin: parseOrigin3D(dst.origin), aspect: dst.aspect || 'all' },
        w, h, d
      );
    }
    copyTextureToBuffer(src, dst, copySize) {
      const [w, h, d] = parseExtent3D(copySize);
      ops.copyTextureToBuffer(
        this._id,
        { textureId: src.texture._id, mipLevel: src.mipLevel || 0, origin: parseOrigin3D(src.origin), aspect: src.aspect || 'all' },
        { bufferId: dst.buffer._id, offset: dst.offset || 0, ...(dst.bytesPerRow ? { bytesPerRow: dst.bytesPerRow } : {}), ...(dst.rowsPerImage ? { rowsPerImage: dst.rowsPerImage } : {}) },
        w, h, d
      );
    }
    copyBufferToTexture(src, dst, copySize) {
      const [w, h, d] = parseExtent3D(copySize);
      ops.copyBufferToTexture(
        this._id,
        { bufferId: src.buffer._id, offset: src.offset || 0, ...(src.bytesPerRow ? { bytesPerRow: src.bytesPerRow } : {}), ...(src.rowsPerImage ? { rowsPerImage: src.rowsPerImage } : {}) },
        { textureId: dst.texture._id, mipLevel: dst.mipLevel || 0, origin: parseOrigin3D(dst.origin), aspect: dst.aspect || 'all' },
        w, h, d
      );
    }
    clearBuffer(buf, offset = 0, size) {
      ops.clearBuffer(this._id, buf._id, offset || 0, size);
    }
    resolveQuerySet(qs, firstQuery, queryCount, dst, dstOffset = 0) {
      ops.resolveQuerySet(this._id, qs._id, firstQuery || 0, queryCount || 0, dst._id, dstOffset || 0);
    }
    finish(desc = {}) {
      const cmdId = ops.finishCommandEncoder(this._id, this._passes, this._bundles);
      return new GPUCommandBuffer(cmdId, desc.label || this.label);
    }
  }

  class GPUQueue {
    writeBuffer(buf, bufOffset, data, dataOffset = 0, size) {
      const bpe = (ArrayBuffer.isView(data) && data.BYTES_PER_ELEMENT) ? data.BYTES_PER_ELEMENT : 1;
      const byteOff = (dataOffset || 0) * bpe;
      const byteLen = size !== undefined ? (size * bpe) : undefined;
      return ops.writeBuffer(buf._id, bufOffset || 0, data, byteOff, byteLen);
    }
    writeTexture(dest, data, dataLayout = {}, size = {}) {
      const tex = dest?.texture || dest;
      const [w, h, d] = parseExtent3D(size, tex?.width || 1, tex?.height || 1, 1);
      return ops.writeTexture({
        textureId: tex._id,
        mipLevel: dest?.mipLevel || 0,
        origin: parseOrigin3D(dest?.origin),
        aspect: dest?.aspect || 'all',
        offset: dataLayout?.offset || 0,
        ...(dataLayout?.bytesPerRow ? { bytesPerRow: dataLayout.bytesPerRow } : {}),
        ...(dataLayout?.rowsPerImage ? { rowsPerImage: dataLayout.rowsPerImage } : {}),
        width: w, height: h, depthOrArrayLayers: d,
      }, data);
    }
    submit(cmds) { return ops.queueSubmit((cmds || []).map((c) => c._id)); }
    onSubmittedWorkDone() {
      ops.pollDevice(false);
      return Promise.resolve();
    }
  }

  class GPUDevice {
    constructor(info) {
      this.label = info.name;
      this.queue = new GPUQueue();
      this.features = new Set(Array.isArray(info.features) ? info.features : (info.hasTimestampQuery ? ['timestamp-query'] : []));
      this.limits = Object.freeze({ ...(info.deviceLimits || {}) });
      this.lost = new Promise(() => {});
      this._errorScopes = [];
      this._listeners = new Map();
    }
    get validationErrors() { return ops.validationErrors(); }
    pushErrorScope(filter = 'validation') {
      this._errorScopes.push({ filter, startCount: ops.validationErrors() });
    }
    popErrorScope() {
      const scope = this._errorScopes.pop();
      if (!scope) return Promise.resolve(null);
      if (ops.validationErrors() > scope.startCount) {
        const msg = ops.takeLastValidationError() || 'WebGPU validation error';
        return Promise.resolve({ message: msg });
      }
      return Promise.resolve(null);
    }
    addEventListener(type, fn) {
      let set = this._listeners.get(type);
      if (!set) { set = new Set(); this._listeners.set(type, set); }
      set.add(fn);
    }
    removeEventListener(type, fn) { this._listeners.get(type)?.delete(fn); }
    createBuffer(desc) {
      const lbl = desc.label || '';
      return new GPUBuffer(ops.createBuffer(lbl, desc.size || 0, desc.usage || 0), desc.size || 0, desc.usage || 0, lbl);
    }
    createTexture(desc) {
      const lbl = desc.label || '';
      const [w, h, d] = parseExtent3D(desc.size, 1, 1, 1);
      const fmt = desc.format || 'rgba8unorm';
      const dim = desc.dimension || '2d';
      const mips = desc.mipLevelCount || 1;
      const samples = desc.sampleCount || 1;
      const usage = desc.usage || 0;
      const id = ops.createTexture({
        label: lbl, width: w, height: h, depthOrArrayLayers: d,
        mipLevelCount: mips, sampleCount: samples, dimension: dim,
        format: fmt, usage, viewFormats: Array.isArray(desc.viewFormats) ? desc.viewFormats : [],
      });
      return new GPUTexture(id, w, h, d, mips, samples, dim, fmt, usage, lbl);
    }
    createSampler(desc = {}) {
      const lbl = desc.label || '';
      return new GPUSampler(ops.createSampler(desc), lbl);
    }
    createBindGroupLayout(desc = {}) {
      const lbl = desc.label || '';
      return new GPUBindGroupLayout(ops.createBindGroupLayout({ label: lbl, entries: desc.entries || [] }), lbl);
    }
    createPipelineLayout(desc = {}) {
      const lbl = desc.label || '';
      const ids = (desc.bindGroupLayouts || []).filter(Boolean).map((l) => l._id || 0);
      return new GPUPipelineLayout(ops.createPipelineLayout({ label: lbl, bindGroupLayoutIds: ids }), lbl);
    }
    createQuerySet(desc = {}) {
      const lbl = desc.label || '';
      const ty = desc.type || 'timestamp';
      const cnt = desc.count || 2;
      return new GPUQuerySet(ops.createQuerySet(lbl, ty, cnt), ty, cnt, lbl);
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
      const rawTargets = hasFrag && Array.isArray(desc.fragment.targets) ? desc.fragment.targets.filter(Boolean) : null;
      const colorTargets = rawTargets ? rawTargets.map((t) => ({
        format: t.format || 'rgba8unorm',
        writeMask: t.writeMask !== undefined ? t.writeMask : 0xF,
        ...(t.blend ? { blend: t.blend } : {}),
      })) : [];
      const targets = rawTargets ? rawTargets.map((t) => t.format || 'rgba8unorm') : (!hasFrag && hasDepth ? [] : ['rgba8unorm']);
      const blendAlpha = Boolean(rawTargets && rawTargets.some((t) => Boolean(t?.blend)));
      const layoutId = (desc.layout && typeof desc.layout === 'object' && desc.layout._id) ? desc.layout._id : 0;
      const id = ops.createRenderPipeline({
        label: lbl,
        ...(layoutId ? { pipelineLayoutId: layoutId } : {}),
        vertexShaderId: desc.vertex?.module?._id || 0,
        vertexEntry: desc.vertex?.entryPoint || null,
        ...(desc.vertex?.constants ? { vertexConstants: desc.vertex.constants } : {}),
        fragmentShaderId: hasFrag ? (desc.fragment.module?._id || 0) : 0,
        fragmentEntry: hasFrag ? (desc.fragment.entryPoint || null) : null,
        ...(hasFrag && desc.fragment?.constants ? { fragmentConstants: desc.fragment.constants } : {}),
        autoFragment: !hasFrag && !hasDepth,
        vertexBuffers: Array.isArray(desc.vertex?.buffers) ? desc.vertex.buffers.filter(Boolean) : [],
        colorFormats: targets,
        colorTargets,
        blendAlpha,
        depthFormat: desc.depthStencil?.format || null,
        depthWriteEnabled: desc.depthStencil?.depthWriteEnabled ?? true,
        depthCompare: desc.depthStencil?.depthCompare || 'greater-equal',
        depthBias: desc.depthStencil?.depthBias || 0,
        depthBiasSlopeScale: desc.depthStencil?.depthBiasSlopeScale || 0,
        depthBiasClamp: desc.depthStencil?.depthBiasClamp || 0,
        ...(desc.depthStencil?.stencilFront ? { stencilFront: desc.depthStencil.stencilFront } : {}),
        ...(desc.depthStencil?.stencilBack ? { stencilBack: desc.depthStencil.stencilBack } : {}),
        stencilReadMask: desc.depthStencil?.stencilReadMask ?? 0xff,
        stencilWriteMask: desc.depthStencil?.stencilWriteMask ?? 0xff,
        topology: desc.primitive?.topology || 'triangle-list',
        ...(desc.primitive?.stripIndexFormat ? { stripIndexFormat: desc.primitive.stripIndexFormat } : {}),
        frontFace: desc.primitive?.frontFace || 'ccw',
        cullMode: desc.primitive?.cullMode || null,
        unclippedDepth: Boolean(desc.primitive?.unclippedDepth),
        sampleCount: desc.multisample?.count || 1,
        alphaToCoverageEnabled: Boolean(desc.multisample?.alphaToCoverageEnabled),
      });
      return new GPURenderPipeline(id, lbl);
    }
    createRenderPipelineAsync(desc = {}) {
      try { return Promise.resolve(this.createRenderPipeline(desc)); } catch (e) { return Promise.reject(e); }
    }
    createComputePipeline(desc = {}) {
      const lbl = desc.label || '';
      const layoutId = (desc.layout && typeof desc.layout === 'object' && desc.layout._id) ? desc.layout._id : 0;
      const id = ops.createComputePipeline({
        label: lbl,
        ...(layoutId ? { pipelineLayoutId: layoutId } : {}),
        shaderId: desc.compute?.module?._id || 0,
        entryPoint: desc.compute?.entryPoint || null,
        ...(desc.compute?.constants ? { constants: desc.compute.constants } : {}),
      });
      return new GPUComputePipeline(id, lbl);
    }
    createComputePipelineAsync(desc = {}) {
      try { return Promise.resolve(this.createComputePipeline(desc)); } catch (e) { return Promise.reject(e); }
    }
    createBindGroup(desc = {}) {
      const lbl = desc.label || '';
      const layout = desc.layout || {};
      const entries = (Array.isArray(desc.entries) ? desc.entries : []).map((e) => {
        const res = e?.resource;
        if (res && res.buffer && res.buffer._id) {
          return { binding: e.binding, kind: 'buffer', bufferId: res.buffer._id, offset: res.offset || 0, ...(res.size !== undefined ? { size: res.size } : {}) };
        }
        if (res && res._texture && res._id) {
          return { binding: e.binding, kind: 'textureView', viewId: res._id };
        }
        if (res && res._texture && res._texture._id) {
          return { binding: e.binding, kind: 'texture', textureId: res._texture._id };
        }
        if (res && res._isSampler && res._id) {
          return { binding: e.binding, kind: 'sampler', samplerId: res._id };
        }
        if (res && res._isTlas && res._id) {
          return { binding: e.binding, kind: 'tlas', tlasId: res._id };
        }
        if (res && res._id) {
          return { binding: e.binding, kind: 'buffer', bufferId: res._id, offset: 0 };
        }
        return { binding: e?.binding || 0, kind: 'none' };
      });
      const id = ops.createBindGroup({
        label: lbl,
        ...(layout._isExplicitBgl ? { layoutId: layout._id } : {
          pipelineId: layout._pipelineId || 0,
          groupIndex: layout._groupIndex || 0,
          isCompute: Boolean(layout._isCompute),
        }),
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
    constructor(info) {
      this.info = info;
      this.features = new Set(Array.isArray(info.features) ? info.features : (info.hasTimestampQuery ? ['timestamp-query'] : []));
      this.limits = Object.freeze({ ...(info.adapterLimits || {}) });
    }
    requestDevice(_desc = {}) { return Promise.resolve(new GPUDevice(this.info)); }
  }

  class GPUCanvasContext {
    constructor(canvas) {
      this.canvas = canvas;
      this._config = null;
      this._offscreenTex = null;
    }
    configure(config = {}) {
      this._config = { ...config };
      if (this._offscreenTex) { this._offscreenTex.destroy(); this._offscreenTex = null; }
    }
    unconfigure() {
      this._config = null;
      if (this._offscreenTex) { this._offscreenTex.destroy(); this._offscreenTex = null; }
    }
    getConfiguration() { return this._config; }
    getCurrentTexture() {
      const fmt = this._config?.format || ops.adapterInfo().preferredCanvasFormat || 'bgra8unorm';
      if (ops.hasSwapchainFrame()) {
        const [w, h] = ops.swapchainSize();
        return new GPUTexture(SWAPCHAIN_TEX_ID, w, h, 1, 1, 1, '2d', fmt, GPUTextureUsage.RENDER_ATTACHMENT, 'swapchain');
      }
      const w = Math.max(1, this.canvas.width | 0);
      const h = Math.max(1, this.canvas.height | 0);
      if (!this._offscreenTex || this._offscreenTex.width !== w || this._offscreenTex.height !== h || this._offscreenTex.format !== fmt) {
        if (this._offscreenTex) this._offscreenTex.destroy();
        const dev = this._config?.device;
        const usage = (this._config?.usage || GPUTextureUsage.RENDER_ATTACHMENT) | GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT;
        this._offscreenTex = dev
          ? dev.createTexture({ label: 'native_offscreen_swapchain', size: [w, h], format: fmt, usage })
          : new GPUTexture(ops.createTexture({ label: 'native_offscreen_swapchain', width: w, height: h, format: fmt, usage }), w, h, 1, 1, 1, '2d', fmt, usage, 'native_offscreen_swapchain');
      }
      return this._offscreenTex;
    }
  }

  class NativeEventTarget {
    constructor() { this._evListeners = new Map(); }
    addEventListener(type, fn) {
      if (typeof fn !== 'function') return;
      let s = this._evListeners.get(type);
      if (!s) { s = new Set(); this._evListeners.set(type, s); }
      s.add(fn);
    }
    removeEventListener(type, fn) { this._evListeners.get(type)?.delete(fn); }
    dispatchEvent(ev) {
      const s = this._evListeners.get(ev.type);
      if (!s) return true;
      for (const fn of [...s]) { try { fn.call(this, ev); } catch (e) { console.error(e); } }
      return !ev.defaultPrevented;
    }
  }

  const resizeObservers = new Set();
  class ResizeObserver {
    constructor(cb) { this._cb = cb; this._targets = new Set(); }
    observe(target) { this._targets.add(target); resizeObservers.add(this); }
    unobserve(target) { this._targets.delete(target); }
    disconnect() { this._targets.clear(); resizeObservers.delete(this); }
    _notify() {
      const entries = [...this._targets].map((t) => ({ target: t, contentRect: t.getBoundingClientRect() }));
      if (entries.length) this._cb(entries, this);
    }
  }

  class HTMLCanvasElement extends NativeEventTarget {
    constructor(width = 1280, height = 720) {
      super();
      this.tagName = 'CANVAS';
      this.nodeName = 'CANVAS';
      this.width = width;
      this.height = height;
      this.clientWidth = width;
      this.clientHeight = height;
      this.style = {};
      this.tabIndex = 0;
      this._attrs = new Map();
      this._ctx = null;
    }
    getContext(kind) {
      if (kind === 'webgpu') {
        if (!this._ctx) this._ctx = new GPUCanvasContext(this);
        return this._ctx;
      }
      return null;
    }
    getBoundingClientRect() {
      return { left: 0, top: 0, x: 0, y: 0, width: this.clientWidth, height: this.clientHeight, right: this.clientWidth, bottom: this.clientHeight };
    }
    setAttribute(k, v) { this._attrs.set(k, String(v)); }
    getAttribute(k) { return this._attrs.get(k) ?? null; }
    hasAttribute(k) { return this._attrs.has(k); }
    removeAttribute(k) { this._attrs.delete(k); }
    focus() {}
    blur() {}
    remove() {}
    setPointerCapture() {}
    releasePointerCapture() {}
    requestPointerLock() {}
    appendChild(child) { return child; }
    replaceWith() {}
  }

  // Real continuous requestAnimationFrame + setTimeout scheduler driven by Rust event loop
  let nextRafId = 1;
  const rafQueue = new Map();
  let nextTimerId = 1;
  const timerQueue = new Map();

  globalThis.requestAnimationFrame = (cb) => {
    const id = nextRafId++;
    rafQueue.set(id, cb);
    return id;
  };
  globalThis.cancelAnimationFrame = (id) => { rafQueue.delete(id); };
  globalThis.setTimeout = (cb, delayMs = 0, ...args) => {
    const id = nextTimerId++;
    timerQueue.set(id, { cb, args, due: performance.now() + Math.max(0, Number(delayMs) || 0) });
    return id;
  };
  globalThis.clearTimeout = (id) => { timerQueue.delete(id); };
  globalThis.queueMicrotask = globalThis.queueMicrotask || ((fn) => Promise.resolve().then(fn));

  const primaryCanvas = new HTMLCanvasElement(1280, 720);
  const windowEvents = new NativeEventTarget();
  const docEvents = new NativeEventTarget();

  globalThis.HTMLCanvasElement = HTMLCanvasElement;
  globalThis.ResizeObserver = ResizeObserver;
  globalThis.window = globalThis;
  globalThis.self = globalThis;
  globalThis.devicePixelRatio = 1;
  globalThis.innerWidth = primaryCanvas.clientWidth;
  globalThis.innerHeight = primaryCanvas.clientHeight;
  globalThis.addEventListener = (t, f) => windowEvents.addEventListener(t, f);
  globalThis.removeEventListener = (t, f) => windowEvents.removeEventListener(t, f);
  globalThis.dispatchEvent = (e) => windowEvents.dispatchEvent(e);
  globalThis.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });

  globalThis.document = {
    visibilityState: 'visible',
    hidden: false,
    pointerLockElement: null,
    activeElement: primaryCanvas,
    body: primaryCanvas,
    documentElement: primaryCanvas,
    createElement(tag) {
      if (String(tag).toLowerCase() === 'canvas') return new HTMLCanvasElement(primaryCanvas.width, primaryCanvas.height);
      const el = new NativeEventTarget();
      el.tagName = String(tag).toUpperCase();
      el.style = {};
      el.appendChild = (c) => c;
      el.getBoundingClientRect = () => primaryCanvas.getBoundingClientRect();
      el.setAttribute = () => {};
      el.remove = () => {};
      return el;
    },
    querySelector() { return primaryCanvas; },
    getElementById() { return primaryCanvas; },
    exitPointerLock() {},
    addEventListener(t, f) { docEvents.addEventListener(t, f); },
    removeEventListener(t, f) { docEvents.removeEventListener(t, f); },
    dispatchEvent(e) { return docEvents.dispatchEvent(e); },
  };

  if (typeof globalThis.AbortController === 'undefined') {
    class AbortSignal extends NativeEventTarget {
      constructor() { super(); this.aborted = false; this.reason = undefined; }
    }
    class AbortController {
      constructor() { this.signal = new AbortSignal(); }
      abort(reason) {
        if (this.signal.aborted) return;
        this.signal.aborted = true;
        this.signal.reason = reason ?? new Error('Aborted');
        this.signal.dispatchEvent({ type: 'abort', target: this.signal });
      }
    }
    globalThis.AbortSignal = AbortSignal;
    globalThis.AbortController = AbortController;
  }

  if (typeof globalThis.TextEncoder === 'undefined') {
    globalThis.TextEncoder = class TextEncoder {
      encode(str = '') {
        const s = String(str), out = [];
        for (let i = 0; i < s.length; i++) {
          let c = s.charCodeAt(i);
          if (c < 0x80) out.push(c);
          else if (c < 0x800) out.push(0xc0 | (c >> 6), 0x80 | (c & 0x3f));
          else if (c >= 0xd800 && c <= 0xdbff && i + 1 < s.length) {
            const c2 = s.charCodeAt(++i);
            const cp = 0x10000 + (((c & 0x3ff) << 10) | (c2 & 0x3ff));
            out.push(0xf0 | (cp >> 18), 0x80 | ((cp >> 12) & 0x3f), 0x80 | ((cp >> 6) & 0x3f), 0x80 | (cp & 0x3f));
          } else out.push(0xe0 | (c >> 12), 0x80 | ((c >> 6) & 0x3f), 0x80 | (c & 0x3f));
        }
        return new Uint8Array(out);
      }
    };
  }

  if (typeof globalThis.TextDecoder === 'undefined') {
    globalThis.TextDecoder = class TextDecoder {
      decode(bytes) {
        const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes.buffer || bytes, bytes.byteOffset || 0, bytes.byteLength || bytes.length || 0);
        let s = '', i = 0;
        while (i < u8.length) {
          const b0 = u8[i++];
          if (b0 < 0x80) s += String.fromCharCode(b0);
          else if (b0 < 0xe0) s += String.fromCharCode(((b0 & 0x1f) << 6) | (u8[i++] & 0x3f));
          else if (b0 < 0xf0) s += String.fromCharCode(((b0 & 0x0f) << 12) | ((u8[i++] & 0x3f) << 6) | (u8[i++] & 0x3f));
          else {
            const cp = ((b0 & 0x07) << 18) | ((u8[i++] & 0x3f) << 12) | ((u8[i++] & 0x3f) << 6) | (u8[i++] & 0x3f);
            const t = cp - 0x10000;
            s += String.fromCharCode(0xd800 + (t >> 10), 0xdc00 + (t & 0x3ff));
          }
        }
        return s;
      }
    };
  }

  globalThis.navigator = globalThis.navigator || {};
  globalThis.navigator.userAgent = globalThis.navigator.userAgent || 'GelatinNative/1.8';
  globalThis.navigator.gpu = {
    requestAdapter() { return Promise.resolve(new GPUAdapter(ops.adapterInfo())); },
    getPreferredCanvasFormat() { return ops.adapterInfo().preferredCanvasFormat || 'bgra8unorm'; },
  };
  globalThis.performance = globalThis.performance || {
    now() { return gelatinNative.nowMs(); },
  };
  globalThis.console = globalThis.console || {
    log(...a) { gelatinNative._log('log', a.map(String).join(' ')); },
    warn(...a) { gelatinNative._log('warn', a.map(String).join(' ')); },
    error(...a) { gelatinNative._log('error', a.map(String).join(' ')); },
  };

  // Expose native runtime metadata + primary canvas on `globalThis.gelatinNative`
  const bootInfo = ops.adapterInfo();
  globalThis.gelatinNative.nativeHost = true;
  globalThis.gelatinNative.backend = bootInfo.backend;
  globalThis.gelatinNative.canvas = primaryCanvas;
  globalThis.gelatinNative.rayQuery = bootInfo.rayQueryEnabled ? {
    supported: true,
    enabled: true,
    backend: bootInfo.backend,
    wgsl: Object.freeze(ops.rtWgslSources()),
    createBlas(desc = {}) {
      const lbl = desc.label || 'blas';
      const r = ops.rtCreateBlas({
        label: lbl,
        vertexCount: desc.vertexCount || 3,
        indexCount: desc.indexCount || 0,
        indexFormat: desc.indexFormat || 'uint32',
        vertexStride: desc.vertexStride || 48,
        dynamic: Boolean(desc.dynamic),
      });
      const ledger = desc.vramLedger || null;
      const key = `rt:blas:${r.id}`;
      if (ledger?.trackExternal) ledger.trackExternal(key, `rt:blas:${lbl}`, r.estimatedBytes, 'buffer');
      return {
        _id: r.id,
        _isBlas: true,
        label: lbl,
        estimatedBytes: r.estimatedBytes,
        compact() {
          const c = ops.rtCompactBlas(this._id);
          if (c.compacted) {
            this.estimatedBytes = c.estimatedBytes;
            if (ledger?.trackExternal) ledger.trackExternal(key, `rt:blas:${lbl}`, c.estimatedBytes, 'buffer');
          }
          return c.compacted;
        },
        destroy() {
          if (this._id) {
            ops.rtDestroyBlas(this._id);
            this._id = 0;
            if (ledger?.untrackExternal) ledger.untrackExternal(key);
          }
        },
      };
    },
    buildBlas(encoder, blas, geom = {}) {
      return ops.rtBuildBlas(
        encoder._id,
        blas._id,
        geom.vertexBuffer?._id || 0,
        geom.firstVertex || 0,
        geom.indexBuffer?._id || 0,
        geom.firstIndex || 0
      );
    },
    createTlas(desc = {}) {
      const lbl = desc.label || 'tlas';
      const maxInstances = Math.max(1, desc.maxInstances || 1);
      const r = ops.rtCreateTlas(lbl, maxInstances);
      const ledger = desc.vramLedger || null;
      const key = `rt:tlas:${r.id}`;
      if (ledger?.trackExternal) ledger.trackExternal(key, `rt:tlas:${lbl}`, r.estimatedBytes, 'buffer');
      return {
        _id: r.id,
        _isTlas: true,
        label: lbl,
        maxInstances,
        estimatedBytes: r.estimatedBytes,
        destroy() {
          if (this._id) {
            ops.rtDestroyTlas(this._id);
            this._id = 0;
            if (ledger?.untrackExternal) ledger.untrackExternal(key);
          }
        },
      };
    },
    buildTlas(encoder, tlas, instances = []) {
      const packed = instances.map((inst, idx) => ({
        blasId: inst.blas?._id || inst.blasId || 0,
        transform: inst.transform || [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0],
        customData: inst.customData ?? idx,
        mask: inst.mask ?? 0xff,
      }));
      return ops.rtBuildTlas(encoder._id, tlas._id, packed);
    },
  } : null;
  const upInfo = ops.upscalerInfo();
  globalThis.gelatinNative.upscaler = {
    available: upInfo.available || [],
    active: upInfo.active ?? null,
    syncMode: upInfo.syncMode || 'inline',
    execute(encoder, desc = {}) {
      if (!this.active) return false;
      return Boolean(ops.upscalerExecute(encoder?._id || 0, {
        colorViewId: desc.colorView?._id || 0,
        depthViewId: desc.depthView?._id || 0,
        motionViewId: desc.motionView?._id || 0,
        reactiveViewId: desc.reactiveView?._id || undefined,
        outputViewId: desc.outputView?._id || 0,
        renderWidth: desc.renderWidth || 1,
        renderHeight: desc.renderHeight || 1,
        displayWidth: desc.displayWidth || 1,
        displayHeight: desc.displayHeight || 1,
        jitterX: desc.jitterX || 0,
        jitterY: desc.jitterY || 0,
        reset: Boolean(desc.reset),
        sharpness: desc.sharpness ?? 0.25,
      }));
    },
  };
  const oidnInfo = ops.oidnInfo();
  globalThis.gelatinNative.oidn = {
    compiled: Boolean(oidnInfo.compiled),
    available: Boolean(oidnInfo.available),
    denoiseStill(rgbaF32, width, height) {
      return Boolean(ops.oidnDenoiseStill(rgbaF32, width | 0, height | 0));
    },
  };
  const hudInfo = ops.hudInfo();
  globalThis.gelatinNative.hud = {
    backend: hudInfo.backend,
    bootstrapScript: hudInfo.bootstrapScript,
    get active() { return ops.hudInfo().active; },
    get textInputFocused() { return ops.hudInfo().textInputFocused; },
    loadHtml(html) { ops.hudLoadHtml(String(html)); },
    setInteractiveRects(rects) { ops.hudSetRects(Array.isArray(rects) ? rects : []); },
    hitTest(x, y) { return Boolean(ops.hudHitTest(x, y)); },
    setTextFocused(v) { ops.hudSetTextFocused(Boolean(v)); },
    postMessage(msg) { ops.hudPostMessage(typeof msg === 'string' ? msg : JSON.stringify(msg)); },
    drainMessages() { return ops.hudDrainMessages(); },
    createSharedBuffer(byteLen) { return ops.hudCreateShm(byteLen | 0); },
    writeSharedBuffer(id, offset, data) { ops.hudWriteShm(id | 0, offset | 0, data); },
    readSharedBuffer(id) { return ops.hudReadShm(id | 0); },
    destroySharedBuffer(id) { ops.hudDestroyShm(id | 0); },
    resolveScheme(url) { return ops.hudResolveScheme(String(url)); },
  };

  // Host frame & input hooks invoked by Rust winit/headless loop
  globalThis.__gelatinHost = {
    hasPending() { return rafQueue.size > 0 || timerQueue.size > 0; },
    pumpFrame(nowMs) {
      const t = nowMs ?? performance.now();
      for (const [id, item] of [...timerQueue.entries()]) {
        if (item.due <= t) {
          timerQueue.delete(id);
          item.cb(...item.args);
        }
      }
      const batch = [...rafQueue.entries()];
      rafQueue.clear();
      for (const [, cb] of batch) {
        cb(t);
      }
      return rafQueue.size > 0 || timerQueue.size > 0;
    },
    dispatchResize(width, height, dpr) {
      const s = Math.max(1, dpr || 1);
      globalThis.devicePixelRatio = s;
      const cssW = Math.max(1, Math.round(width / s));
      const cssH = Math.max(1, Math.round(height / s));
      primaryCanvas.width = Math.max(1, width | 0);
      primaryCanvas.height = Math.max(1, height | 0);
      primaryCanvas.clientWidth = cssW;
      primaryCanvas.clientHeight = cssH;
      globalThis.innerWidth = cssW;
      globalThis.innerHeight = cssH;
      for (const ro of resizeObservers) ro._notify();
      windowEvents.dispatchEvent({ type: 'resize', target: globalThis });
    },
    dispatchPointer(type, x, y, button, buttons, pointerId) {
      const ev = {
        type, clientX: x, clientY: y, offsetX: x, offsetY: y,
        button, buttons, pointerId: pointerId || 1, pointerType: 'mouse',
        target: primaryCanvas, defaultPrevented: false,
        preventDefault() { this.defaultPrevented = true; },
        stopPropagation() {},
      };
      primaryCanvas.dispatchEvent(ev);
      windowEvents.dispatchEvent(ev);
    },
    dispatchWheel(dx, dy, x, y) {
      const ev = {
        type: 'wheel', deltaX: dx, deltaY: dy, deltaMode: 0, clientX: x, clientY: y,
        target: primaryCanvas, defaultPrevented: false,
        preventDefault() { this.defaultPrevented = true; },
        stopPropagation() {},
      };
      primaryCanvas.dispatchEvent(ev);
    },
    dispatchKey(type, key, code, shiftKey, ctrlKey, altKey) {
      const ev = {
        type, key, code, shiftKey, ctrlKey, altKey, metaKey: false, repeat: false,
        target: primaryCanvas, defaultPrevented: false,
        preventDefault() { this.defaultPrevented = true; },
        stopPropagation() {},
      };
      primaryCanvas.dispatchEvent(ev);
      windowEvents.dispatchEvent(ev);
      docEvents.dispatchEvent(ev);
    },
  };
})();
"#;

// ============================================================================
// V8 ES Module Callbacks (`v8::Module` static import, dynamic import, import.meta)
// ============================================================================

fn compile_and_register_module<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    url: &str,
    source_code: &str,
) -> Result<v8::Local<'s, v8::Module>, String> {
    if let Some(existing_global) = scope
        .get_slot::<V8ModuleLoader>()
        .and_then(|l| l.by_url.get(url).cloned())
    {
        return Ok(v8::Local::new(scope, existing_global));
    }

    let resource_name = v8::String::new(scope, url).ok_or("invalid module url")?;
    let origin = v8::ScriptOrigin::new(
        scope,
        resource_name.into(),
        0,
        0,
        false,
        0,
        None,
        false,
        false,
        true,
        None,
    );
    let code_str = v8::String::new(scope, source_code).ok_or("invalid UTF-8 module source")?;
    let mut source = v8::script_compiler::Source::new(code_str, Some(&origin));

    {
        v8::tc_scope!(let tc, scope);
        let module = match v8::script_compiler::compile_module(tc, &mut source) {
            Some(m) => m,
            None => {
                let msg = tc
                    .exception()
                    .and_then(|e| e.to_string(tc))
                    .map(|s| s.to_rust_string_lossy(tc))
                    .unwrap_or_else(|| format!("ESM syntax error in '{url}'"));
                return Err(msg);
            }
        };

        let hash = module.get_identity_hash().get();
        let global_mod = v8::Global::new(tc, module);
        if let Some(loader) = tc.get_slot_mut::<V8ModuleLoader>() {
            loader.url_by_hash.insert(hash, url.to_string());
            loader.by_url.insert(url.to_string(), global_mod);
        }
    }

    // Re-retrieve local in outer scope via Global
    let cached = scope
        .get_slot::<V8ModuleLoader>()
        .and_then(|l| l.by_url.get(url).cloned())
        .ok_or_else(|| String::from("module loader slot missing"))?;
    Ok(v8::Local::new(scope, cached))
}

fn resolve_module_callback<'s>(
    context: v8::Local<'s, v8::Context>,
    specifier: v8::Local<'s, v8::String>,
    _import_attributes: v8::Local<'s, v8::FixedArray>,
    referrer: v8::Local<'s, v8::Module>,
) -> Option<v8::Local<'s, v8::Module>> {
    let scope = std::pin::pin!(unsafe { v8::CallbackScope::new(context) });
    let scope = &mut scope.init();
    let spec = specifier.to_rust_string_lossy(scope);
    let ref_hash = referrer.get_identity_hash().get();
    let resolved = {
        let Some(loader) = scope.get_slot::<V8ModuleLoader>() else {
            throw_js_error(scope, "missing V8ModuleLoader slot");
            return None;
        };
        let ref_url = loader.url_by_hash.get(&ref_hash).map(String::as_str);
        loader.resolver.resolve(ref_url, &spec)
    };
    let (url, src) = match resolved {
        Ok(pair) => pair,
        Err(e) => {
            throw_js_error(scope, &e);
            return None;
        }
    };
    match compile_and_register_module(scope, &url, &src) {
        Ok(m) => Some(m),
        Err(e) => {
            throw_js_error(scope, &e);
            return None;
        }
    }
}

fn dynamic_import_callback<'s, 'i>(
    scope: &mut v8::PinScope<'s, 'i>,
    _host_defined_options: v8::Local<'s, v8::Data>,
    resource_name: v8::Local<'s, v8::Value>,
    specifier: v8::Local<'s, v8::String>,
    _import_attributes: v8::Local<'s, v8::FixedArray>,
) -> Option<v8::Local<'s, v8::Promise>> {
    let resolver = v8::PromiseResolver::new(scope)?;
    let promise = resolver.get_promise(scope);

    let ref_url = if resource_name.is_string() {
        Some(resource_name.to_rust_string_lossy(scope))
    } else {
        None
    };
    let spec = specifier.to_rust_string_lossy(scope);

    let resolved = {
        let Some(loader) = scope.get_slot::<V8ModuleLoader>() else {
            let err = v8::String::new(scope, "missing V8ModuleLoader slot").unwrap();
            let exc = v8::Exception::error(scope, err);
            resolver.reject(scope, exc);
            return Some(promise);
        };
        loader.resolver.resolve(ref_url.as_deref(), &spec)
    };

    let (url, src) = match resolved {
        Ok(pair) => pair,
        Err(e) => {
            let s = v8::String::new(scope, &e).unwrap();
            let exc = v8::Exception::error(scope, s);
            resolver.reject(scope, exc);
            return Some(promise);
        }
    };

    let module = match compile_and_register_module(scope, &url, &src) {
        Ok(m) => m,
        Err(e) => {
            let s = v8::String::new(scope, &e).unwrap();
            let exc = v8::Exception::error(scope, s);
            resolver.reject(scope, exc);
            return Some(promise);
        }
    };

    if module.get_status() == v8::ModuleStatus::Uninstantiated {
        if module.instantiate_module(scope, resolve_module_callback).is_none() {
            let s = v8::String::new(scope, &format!("failed to instantiate dynamic import '{spec}'")).unwrap();
            let exc = v8::Exception::error(scope, s);
            resolver.reject(scope, exc);
            return Some(promise);
        }
    }

    if module.get_status() == v8::ModuleStatus::Instantiated {
        match module.evaluate(scope) {
            Some(eval_val) => {
                if let Ok(p) = v8::Local::<v8::Promise>::try_from(eval_val) {
                    scope.perform_microtask_checkpoint();
                    if p.state() == v8::PromiseState::Rejected {
                        let reason = p.result(scope);
                        resolver.reject(scope, reason);
                        return Some(promise);
                    }
                }
            }
            None => {
                let s = v8::String::new(scope, &format!("failed to evaluate dynamic import '{spec}'")).unwrap();
                let exc = v8::Exception::error(scope, s);
                resolver.reject(scope, exc);
                return Some(promise);
            }
        }
    }

    let ns = module.get_module_namespace();
    resolver.resolve(scope, ns);
    Some(promise)
}

unsafe extern "C" fn init_import_meta_callback(
    context: v8::Local<v8::Context>,
    module: v8::Local<v8::Module>,
    meta: v8::Local<v8::Object>,
) {
    let scope = std::pin::pin!(unsafe { v8::CallbackScope::new(context) });
    let scope = &mut scope.init();
    let hash = module.get_identity_hash().get();
    let url = scope
        .get_slot::<V8ModuleLoader>()
        .and_then(|l| l.url_by_hash.get(&hash).cloned())
        .unwrap_or_default();
    if let Some(u) = v8::String::new(scope, &url) {
        set_prop(scope, meta, "url", u.into());
    }
}

// ============================================================================
// GelatinJsRuntime — Persistent Session + ESM Loader + One-Shot Script Eval
// ============================================================================

/// Embedded native V8 runtime owning an isolate, persistent context, `WebGpuHostState`,
/// real ES module resolver, and zero-copy `gelatinNative` hooks.
pub struct GelatinJsRuntime {
    isolate: v8::OwnedIsolate,
    session_context: Option<v8::Global<v8::Context>>,
    // Heap-pinned so raw `*mut c_void` stored inside V8 `External` remains valid for the isolate's lifetime.
    pub gpu_host: Box<WebGpuHostState>,
}

impl GelatinJsRuntime {
    pub fn new(gpu_host: WebGpuHostState) -> Self {
        ensure_v8_initialized();
        let mut isolate = v8::Isolate::new(v8::CreateParams::default());
        isolate.set_slot(V8ModuleLoader::new(ModuleSourceResolver::new()));
        isolate.set_host_import_module_dynamically_callback(dynamic_import_callback);
        isolate.set_host_initialize_import_meta_object_callback(init_import_meta_callback);
        Self {
            isolate,
            session_context: None,
            gpu_host: Box::new(gpu_host),
        }
    }

    pub fn add_vfs_module(&mut self, key: impl Into<String>, source: impl Into<String>) {
        if let Some(loader) = self.isolate.get_slot_mut::<V8ModuleLoader>() {
            loader.resolver.add_vfs_module(key, source);
        }
    }

    pub fn add_package_fallback_dir(&mut self, dir: PathBuf) {
        if let Some(loader) = self.isolate.get_slot_mut::<V8ModuleLoader>() {
            loader.resolver.add_package_fallback_dir(dir);
        }
    }

    fn install_host_bindings(
        scope: &mut v8::PinScope<'_, '_>,
        global: v8::Local<'_, v8::Object>,
        host_ptr: *mut c_void,
    ) -> Result<(), String> {
        let ext = v8::External::new(scope, host_ptr);

        let gpu_ops = v8::Object::new(scope);
        bind_fn(scope, gpu_ops, "adapterInfo", ext, op_adapter_info);
        bind_fn(scope, gpu_ops, "hasSwapchainFrame", ext, op_has_swapchain_frame);
        bind_fn(scope, gpu_ops, "swapchainSize", ext, op_swapchain_size);
        bind_fn(scope, gpu_ops, "createBuffer", ext, op_create_buffer);
        bind_fn(scope, gpu_ops, "destroyBuffer", ext, op_destroy_buffer);
        bind_fn(scope, gpu_ops, "writeBuffer", ext, op_write_buffer);
        bind_fn(scope, gpu_ops, "createTexture", ext, op_create_texture);
        bind_fn(scope, gpu_ops, "destroyTexture", ext, op_destroy_texture);
        bind_fn(scope, gpu_ops, "createTextureView", ext, op_create_texture_view);
        bind_fn(scope, gpu_ops, "writeTexture", ext, op_write_texture);
        bind_fn(scope, gpu_ops, "createSampler", ext, op_create_sampler);
        bind_fn(scope, gpu_ops, "createBindGroupLayout", ext, op_create_bind_group_layout);
        bind_fn(scope, gpu_ops, "createPipelineLayout", ext, op_create_pipeline_layout);
        bind_fn(scope, gpu_ops, "createQuerySet", ext, op_create_query_set);
        bind_fn(scope, gpu_ops, "destroyQuerySet", ext, op_destroy_query_set);
        bind_fn(scope, gpu_ops, "createShaderModule", ext, op_create_shader_module);
        bind_fn(scope, gpu_ops, "createRenderPipeline", ext, op_create_render_pipeline);
        bind_fn(scope, gpu_ops, "createComputePipeline", ext, op_create_compute_pipeline);
        bind_fn(scope, gpu_ops, "createBindGroup", ext, op_create_bind_group);
        bind_fn(scope, gpu_ops, "finishRenderBundle", ext, op_finish_render_bundle);
        bind_fn(scope, gpu_ops, "createCommandEncoder", ext, op_create_command_encoder);
        bind_fn(scope, gpu_ops, "recordRenderPass", ext, op_record_render_pass);
        bind_fn(scope, gpu_ops, "recordComputePass", ext, op_record_compute_pass);
        bind_fn(scope, gpu_ops, "copyBufferToBuffer", ext, op_copy_buffer_to_buffer);
        bind_fn(scope, gpu_ops, "copyTextureToTexture", ext, op_copy_texture_to_texture);
        bind_fn(scope, gpu_ops, "copyTextureToBuffer", ext, op_copy_texture_to_buffer);
        bind_fn(scope, gpu_ops, "copyBufferToTexture", ext, op_copy_buffer_to_texture);
        bind_fn(scope, gpu_ops, "clearBuffer", ext, op_clear_buffer);
        bind_fn(scope, gpu_ops, "resolveQuerySet", ext, op_resolve_query_set);
        bind_fn(scope, gpu_ops, "finishCommandEncoder", ext, op_finish_command_encoder);
        bind_fn(scope, gpu_ops, "queueSubmit", ext, op_queue_submit);
        bind_fn(scope, gpu_ops, "pollDevice", ext, op_poll_device);
        bind_fn(scope, gpu_ops, "readbackTextureRgba8", ext, op_readback_texture_rgba8);
        bind_fn(scope, gpu_ops, "readbackBuffer", ext, op_readback_buffer);
        bind_fn(scope, gpu_ops, "validationErrors", ext, op_validation_errors);
        bind_fn(scope, gpu_ops, "takeLastValidationError", ext, op_take_last_validation_error);
        bind_fn(scope, gpu_ops, "rtWgslSources", ext, op_rt_wgsl_sources);
        bind_fn(scope, gpu_ops, "rtCreateBlas", ext, op_rt_create_blas);
        bind_fn(scope, gpu_ops, "rtBuildBlas", ext, op_rt_build_blas);
        bind_fn(scope, gpu_ops, "rtCompactBlas", ext, op_rt_compact_blas);
        bind_fn(scope, gpu_ops, "rtDestroyBlas", ext, op_rt_destroy_blas);
        bind_fn(scope, gpu_ops, "rtCreateTlas", ext, op_rt_create_tlas);
        bind_fn(scope, gpu_ops, "rtBuildTlas", ext, op_rt_build_tlas);
        bind_fn(scope, gpu_ops, "rtDestroyTlas", ext, op_rt_destroy_tlas);
        bind_fn(scope, gpu_ops, "upscalerInfo", ext, op_upscaler_info);
        bind_fn(scope, gpu_ops, "upscalerExecute", ext, op_upscaler_execute);
        bind_fn(scope, gpu_ops, "oidnInfo", ext, op_oidn_info);
        bind_fn(scope, gpu_ops, "oidnDenoiseStill", ext, op_oidn_denoise_still);
        bind_fn(scope, gpu_ops, "hudInfo", ext, op_hud_info);
        bind_fn(scope, gpu_ops, "hudLoadHtml", ext, op_hud_load_html);
        bind_fn(scope, gpu_ops, "hudSetRects", ext, op_hud_set_rects);
        bind_fn(scope, gpu_ops, "hudHitTest", ext, op_hud_hit_test);
        bind_fn(scope, gpu_ops, "hudSetTextFocused", ext, op_hud_set_text_focused);
        bind_fn(scope, gpu_ops, "hudPostMessage", ext, op_hud_post_message);
        bind_fn(scope, gpu_ops, "hudDrainMessages", ext, op_hud_drain_messages);
        bind_fn(scope, gpu_ops, "hudCreateShm", ext, op_hud_create_shm);
        bind_fn(scope, gpu_ops, "hudWriteShm", ext, op_hud_write_shm);
        bind_fn(scope, gpu_ops, "hudReadShm", ext, op_hud_read_shm);
        bind_fn(scope, gpu_ops, "hudDestroyShm", ext, op_hud_destroy_shm);
        bind_fn(scope, gpu_ops, "hudResolveScheme", ext, op_hud_resolve_scheme);
        set_prop(scope, global, "__gelatinGpuOps", gpu_ops.into());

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

        let boot_str = v8::String::new(scope, W3C_NAVIGATOR_GPU_BOOTSTRAP_JS).unwrap();
        let boot_script = v8::Script::compile(scope, boot_str, None)
            .ok_or("failed to compile W3C navigator.gpu bootstrap")?;
        boot_script
            .run(scope)
            .ok_or("failed to run W3C navigator.gpu bootstrap")?;
        Ok(())
    }

    /// Ensure the persistent V8 session context is initialized (with `GELATIN_CONFIG` installed).
    pub fn ensure_session(&mut self, config_json: Option<&str>) -> Result<(), String> {
        let host_ptr: *mut c_void = (&mut *self.gpu_host as *mut WebGpuHostState) as *mut c_void;
        if self.session_context.is_none() {
            v8::scope!(let handle_scope, &mut self.isolate);
            let context = v8::Context::new(handle_scope, Default::default());
            let scope = &mut v8::ContextScope::new(handle_scope, context);
            let global = context.global(scope);
            Self::install_host_bindings(scope, global, host_ptr)?;
            let gctx = v8::Global::new(scope, context);
            self.session_context = Some(gctx);
        }
        if let Some(cfg) = config_json {
            let gctx = self.session_context.clone().unwrap();
            v8::scope!(let handle_scope, &mut self.isolate);
            let context = v8::Local::new(handle_scope, gctx);
            let scope = &mut v8::ContextScope::new(handle_scope, context);
            let stmt = format!("globalThis.GELATIN_CONFIG = {cfg};");
            let code = v8::String::new(scope, &stmt).unwrap();
            if let Some(s) = v8::Script::compile(scope, code, None) {
                let _ = s.run(scope);
            }
        }
        Ok(())
    }

    /// Evaluate a classic JS script with `navigator.gpu` + `gelatinNative` installed, draining
    /// Promise microtasks and returning the stringified result.
    pub fn eval_script(&mut self, source: &str) -> Result<String, String> {
        let host_ptr: *mut c_void = (&mut *self.gpu_host as *mut WebGpuHostState) as *mut c_void;

        v8::scope!(let handle_scope, &mut self.isolate);
        let context = v8::Context::new(handle_scope, Default::default());
        let scope = &mut v8::ContextScope::new(handle_scope, context);
        let global = context.global(scope);
        Self::install_host_bindings(scope, global, host_ptr)?;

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
                v8::PromiseState::Fulfilled => Ok(promise.result(tc).to_rust_string_lossy(tc)),
                v8::PromiseState::Rejected => Err(format!(
                    "Unhandled promise rejection: {}",
                    promise.result(tc).to_rust_string_lossy(tc)
                )),
                v8::PromiseState::Pending => Err("Top-level Promise remained pending".into()),
            }
        } else {
            Ok(result.to_rust_string_lossy(tc))
        }
    }

    /// Load, instantiate, and evaluate a real ES Module (`v8::Module`) inside the persistent session.
    /// Supports static `import`, dynamic `import()`, top-level `await`, and `import.meta.url`.
    pub fn load_module_source(
        &mut self,
        canonical_url: &str,
        source: &str,
        config_json: &str,
    ) -> Result<String, String> {
        self.ensure_session(Some(config_json))?;
        let gctx = self.session_context.clone().unwrap();
        v8::scope!(let handle_scope, &mut self.isolate);
        let context = v8::Local::new(handle_scope, gctx);
        let scope = &mut v8::ContextScope::new(handle_scope, context);

        let module = compile_and_register_module(scope, canonical_url, source)?;
        v8::tc_scope!(let tc, scope);
        if module.get_status() == v8::ModuleStatus::Uninstantiated {
            if module.instantiate_module(tc, resolve_module_callback).is_none() {
                let msg = tc
                    .exception()
                    .and_then(|e| e.to_string(tc))
                    .map(|s| s.to_rust_string_lossy(tc))
                    .unwrap_or_else(|| format!("failed to instantiate module '{canonical_url}'"));
                return Err(msg);
            }
        }

        let eval_res = match module.evaluate(tc) {
            Some(v) => v,
            None => {
                let msg = tc
                    .exception()
                    .and_then(|e| e.to_string(tc))
                    .map(|s| s.to_rust_string_lossy(tc))
                    .unwrap_or_else(|| format!("failed to evaluate module '{canonical_url}'"));
                return Err(msg);
            }
        };
        tc.perform_microtask_checkpoint();

        if let Ok(promise) = v8::Local::<v8::Promise>::try_from(eval_res) {
            if promise.state() == v8::PromiseState::Rejected {
                return Err(format!(
                    "Module evaluation rejected: {}",
                    promise.result(tc).to_rust_string_lossy(tc)
                ));
            }
        }

        // Return stringified `default` export if present, else `"ok"`.
        let ns = module.get_module_namespace();
        if let Ok(ns_obj) = v8::Local::<v8::Object>::try_from(ns) {
            if let Some(def) = get_prop(tc, ns_obj, "default") {
                if !def.is_function() {
                    return Ok(def.to_rust_string_lossy(tc));
                }
            }
        }
        Ok(String::from("ok"))
    }

    /// Load and execute a `.js`/`.mjs` entry file as a real ES Module (`v8::Module`).
    pub fn eval_entry_file(&mut self, path: &Path, config_json: &str) -> Result<String, String> {
        let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let raw = std::fs::read_to_string(&canon)
            .map_err(|e| format!("failed to read entry '{}': {e}", path.display()))?;
        let url = path_to_file_url(&canon);
        self.load_module_source(&url, &raw, config_json)
    }

    /// Load and execute a VFS ES Module (used by `G4NATV01` single-binary bundles and unit tests).
    pub fn eval_vfs_entry(&mut self, vfs_url: &str, config_json: &str) -> Result<String, String> {
        let (url, src) = self
            .isolate
            .get_slot::<V8ModuleLoader>()
            .ok_or_else(|| String::from("missing V8ModuleLoader"))?
            .resolver
            .resolve(None, vfs_url)?;
        self.load_module_source(&url, &src, config_json)
    }

    /// Pump one `requestAnimationFrame` + due timers tick on the persistent session context.
    /// Returns `true` if more rAF callbacks or timers remain scheduled.
    pub fn tick_frame(&mut self, now_ms: f64) -> Result<bool, String> {
        let Some(gctx) = self.session_context.clone() else {
            return Ok(false);
        };
        v8::scope!(let handle_scope, &mut self.isolate);
        let context = v8::Local::new(handle_scope, gctx);
        let scope = &mut v8::ContextScope::new(handle_scope, context);
        v8::tc_scope!(let tc, scope);

        let global = context.global(tc);
        let Some(host_val) = get_prop(tc, global, "__gelatinHost") else {
            return Ok(false);
        };
        let Ok(host_obj) = v8::Local::<v8::Object>::try_from(host_val) else {
            return Ok(false);
        };
        let Some(pump_val) = get_prop(tc, host_obj, "pumpFrame") else {
            return Ok(false);
        };
        let Ok(pump_fn) = v8::Local::<v8::Function>::try_from(pump_val) else {
            return Ok(false);
        };
        let arg = v8::Number::new(tc, now_ms);
        let res = match pump_fn.call(tc, host_obj.into(), &[arg.into()]) {
            Some(v) => v,
            None => {
                let msg = tc
                    .exception()
                    .and_then(|e| e.to_string(tc))
                    .map(|s| s.to_rust_string_lossy(tc))
                    .unwrap_or_else(|| String::from("JS frame callback error"));
                return Err(msg);
            }
        };
        tc.perform_microtask_checkpoint();
        Ok(res.boolean_value(tc))
    }

    pub fn has_pending_frames(&mut self) -> bool {
        let Some(gctx) = self.session_context.clone() else {
            return false;
        };
        v8::scope!(let handle_scope, &mut self.isolate);
        let context = v8::Local::new(handle_scope, gctx);
        let scope = &mut v8::ContextScope::new(handle_scope, context);
        let global = context.global(scope);
        let Some(host_obj) = get_prop(scope, global, "__gelatinHost")
            .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())
        else {
            return false;
        };
        let Some(f) = get_prop(scope, host_obj, "hasPending")
            .and_then(|v| v8::Local::<v8::Function>::try_from(v).ok())
        else {
            return false;
        };
        f.call(scope, host_obj.into(), &[])
            .map(|v| v.boolean_value(scope))
            .unwrap_or(false)
    }

    pub fn dispatch_resize(&mut self, width: u32, height: u32, dpr: f64) {
        let Some(gctx) = self.session_context.clone() else { return; };
        v8::scope!(let handle_scope, &mut self.isolate);
        let context = v8::Local::new(handle_scope, gctx);
        let scope = &mut v8::ContextScope::new(handle_scope, context);
        let global = context.global(scope);
        if let Some(host_obj) = get_prop(scope, global, "__gelatinHost")
            .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())
        {
            if let Some(f) = get_prop(scope, host_obj, "dispatchResize")
                .and_then(|v| v8::Local::<v8::Function>::try_from(v).ok())
            {
                let a0 = v8::Integer::new_from_unsigned(scope, width);
                let a1 = v8::Integer::new_from_unsigned(scope, height);
                let a2 = v8::Number::new(scope, dpr);
                let _ = f.call(scope, host_obj.into(), &[a0.into(), a1.into(), a2.into()]);
                scope.perform_microtask_checkpoint();
            }
        }
    }

    pub fn dispatch_pointer_event(
        &mut self,
        kind: &str,
        x: f64,
        y: f64,
        button: i32,
        buttons: u32,
        pointer_id: i32,
    ) {
        let Some(gctx) = self.session_context.clone() else { return; };
        v8::scope!(let handle_scope, &mut self.isolate);
        let context = v8::Local::new(handle_scope, gctx);
        let scope = &mut v8::ContextScope::new(handle_scope, context);
        let global = context.global(scope);
        if let Some(host_obj) = get_prop(scope, global, "__gelatinHost")
            .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())
        {
            if let Some(f) = get_prop(scope, host_obj, "dispatchPointer")
                .and_then(|v| v8::Local::<v8::Function>::try_from(v).ok())
            {
                let a0 = v8::String::new(scope, kind).unwrap();
                let a1 = v8::Number::new(scope, x);
                let a2 = v8::Number::new(scope, y);
                let a3 = v8::Integer::new(scope, button);
                let a4 = v8::Integer::new_from_unsigned(scope, buttons);
                let a5 = v8::Integer::new(scope, pointer_id);
                let _ = f.call(scope, host_obj.into(), &[a0.into(), a1.into(), a2.into(), a3.into(), a4.into(), a5.into()]);
                scope.perform_microtask_checkpoint();
            }
        }
    }

    pub fn dispatch_wheel_event(&mut self, dx: f64, dy: f64, x: f64, y: f64) {
        let Some(gctx) = self.session_context.clone() else { return; };
        v8::scope!(let handle_scope, &mut self.isolate);
        let context = v8::Local::new(handle_scope, gctx);
        let scope = &mut v8::ContextScope::new(handle_scope, context);
        let global = context.global(scope);
        if let Some(host_obj) = get_prop(scope, global, "__gelatinHost")
            .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())
        {
            if let Some(f) = get_prop(scope, host_obj, "dispatchWheel")
                .and_then(|v| v8::Local::<v8::Function>::try_from(v).ok())
            {
                let a0 = v8::Number::new(scope, dx);
                let a1 = v8::Number::new(scope, dy);
                let a2 = v8::Number::new(scope, x);
                let a3 = v8::Number::new(scope, y);
                let _ = f.call(scope, host_obj.into(), &[a0.into(), a1.into(), a2.into(), a3.into()]);
                scope.perform_microtask_checkpoint();
            }
        }
    }

    pub fn dispatch_key_event(&mut self, kind: &str, key: &str, code: &str, shift: bool, ctrl: bool, alt: bool) {
        let Some(gctx) = self.session_context.clone() else { return; };
        v8::scope!(let handle_scope, &mut self.isolate);
        let context = v8::Local::new(handle_scope, gctx);
        let scope = &mut v8::ContextScope::new(handle_scope, context);
        let global = context.global(scope);
        if let Some(host_obj) = get_prop(scope, global, "__gelatinHost")
            .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())
        {
            if let Some(f) = get_prop(scope, host_obj, "dispatchKey")
                .and_then(|v| v8::Local::<v8::Function>::try_from(v).ok())
            {
                let a0 = v8::String::new(scope, kind).unwrap();
                let a1 = v8::String::new(scope, key).unwrap();
                let a2 = v8::String::new(scope, code).unwrap();
                let a3 = v8::Boolean::new(scope, shift);
                let a4 = v8::Boolean::new(scope, ctrl);
                let a5 = v8::Boolean::new(scope, alt);
                let _ = f.call(scope, host_obj.into(), &[a0.into(), a1.into(), a2.into(), a3.into(), a4.into(), a5.into()]);
                scope.perform_microtask_checkpoint();
            }
        }
    }
}
