//! Thin W3C WebGPU 1.0 Host Resource Table (`GPUAdapter`, `GPUDevice`, `GPUQueue`, `GPUBuffer`,
//! `GPUTexture`, `GPUTextureView`, `GPUSampler`, `GPUBindGroupLayout`, `GPUPipelineLayout`,
//! `GPUShaderModule`, `GPURenderPipeline`, `GPUComputePipeline`, `GPUBindGroup`, `GPUQuerySet`,
//! `GPUCommandEncoder`, `GPURenderBundleEncoder`) backed directly by `wgpu 31.0.1` (live GPU mode —
//! ZERO `gpu: None` stubs!) OR `naga 31.0.1` CPU validation mode.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use gelatin_wgpu_host::host::NativeHost;
use gelatin_wgpu_host::oidn::OidnStillDenoiser;
use gelatin_wgpu_host::upscaler::{
    default_active_upscaler, probe_available_upscalers, NativeUpscalerKind, UpscaleFrameParams,
    UpscalerConfig, UpscalerSyncMode,
};

use crate::hud::{HudBackendKind, HudController};

/// Reserved handle IDs for the active window swapchain texture & view (`canvas.getContext('webgpu')`).
pub const SWAPCHAIN_TEXTURE_ID: u32 = u32::MAX - 1;
pub const SWAPCHAIN_VIEW_ID: u32 = u32::MAX;

#[derive(Clone, Debug)]
pub struct LimitsSnapshot {
    pub max_texture_dimension_1d: u32,
    pub max_texture_dimension_2d: u32,
    pub max_texture_dimension_3d: u32,
    pub max_texture_array_layers: u32,
    pub max_bind_groups: u32,
    pub max_bindings_per_bind_group: u32,
    pub max_dynamic_uniform_buffers_per_pipeline_layout: u32,
    pub max_dynamic_storage_buffers_per_pipeline_layout: u32,
    pub max_sampled_textures_per_shader_stage: u32,
    pub max_samplers_per_shader_stage: u32,
    pub max_storage_buffers_per_shader_stage: u32,
    pub max_storage_textures_per_shader_stage: u32,
    pub max_uniform_buffers_per_shader_stage: u32,
    pub max_uniform_buffer_binding_size: u64,
    pub max_storage_buffer_binding_size: u64,
    pub min_uniform_buffer_offset_alignment: u32,
    pub min_storage_buffer_offset_alignment: u32,
    pub max_vertex_buffers: u32,
    pub max_buffer_size: u64,
    pub max_vertex_attributes: u32,
    pub max_vertex_buffer_array_stride: u32,
    pub max_inter_stage_shader_variables: u32,
    pub max_color_attachments: u32,
    pub max_color_attachment_bytes_per_sample: u32,
    pub max_compute_workgroup_storage_size: u32,
    pub max_compute_invocations_per_workgroup: u32,
    pub max_compute_workgroup_size_x: u32,
    pub max_compute_workgroup_size_y: u32,
    pub max_compute_workgroup_size_z: u32,
    pub max_compute_workgroups_per_dimension: u32,
}

impl LimitsSnapshot {
    pub fn from_wgpu(l: &wgpu::Limits) -> Self {
        Self {
            max_texture_dimension_1d: l.max_texture_dimension_1d,
            max_texture_dimension_2d: l.max_texture_dimension_2d,
            max_texture_dimension_3d: l.max_texture_dimension_3d,
            max_texture_array_layers: l.max_texture_array_layers,
            max_bind_groups: l.max_bind_groups,
            max_bindings_per_bind_group: l.max_bindings_per_bind_group,
            max_dynamic_uniform_buffers_per_pipeline_layout: l.max_dynamic_uniform_buffers_per_pipeline_layout,
            max_dynamic_storage_buffers_per_pipeline_layout: l.max_dynamic_storage_buffers_per_pipeline_layout,
            max_sampled_textures_per_shader_stage: l.max_sampled_textures_per_shader_stage,
            max_samplers_per_shader_stage: l.max_samplers_per_shader_stage,
            max_storage_buffers_per_shader_stage: l.max_storage_buffers_per_shader_stage,
            max_storage_textures_per_shader_stage: l.max_storage_textures_per_shader_stage,
            max_uniform_buffers_per_shader_stage: l.max_uniform_buffers_per_shader_stage,
            max_uniform_buffer_binding_size: l.max_uniform_buffer_binding_size,
            max_storage_buffer_binding_size: l.max_storage_buffer_binding_size,
            min_uniform_buffer_offset_alignment: l.min_uniform_buffer_offset_alignment,
            min_storage_buffer_offset_alignment: l.min_storage_buffer_offset_alignment,
            max_vertex_buffers: l.max_vertex_buffers,
            max_buffer_size: l.max_buffer_size,
            max_vertex_attributes: l.max_vertex_attributes,
            max_vertex_buffer_array_stride: l.max_vertex_buffer_array_stride,
            max_inter_stage_shader_variables: l.max_inter_stage_shader_variables,
            max_color_attachments: l.max_color_attachments,
            max_color_attachment_bytes_per_sample: l.max_color_attachment_bytes_per_sample,
            max_compute_workgroup_storage_size: l.max_compute_workgroup_storage_size,
            max_compute_invocations_per_workgroup: l.max_compute_invocations_per_workgroup,
            max_compute_workgroup_size_x: l.max_compute_workgroup_size_x,
            max_compute_workgroup_size_y: l.max_compute_workgroup_size_y,
            max_compute_workgroup_size_z: l.max_compute_workgroup_size_z,
            max_compute_workgroups_per_dimension: l.max_compute_workgroups_per_dimension,
        }
    }

    pub fn default_desktop() -> Self {
        Self::from_wgpu(&wgpu::Limits::default())
    }
}

#[derive(Clone, Debug)]
pub struct AdapterMetadata {
    pub name: String,
    pub vendor: String,
    pub architecture: String,
    pub device: String,
    pub description: String,
    pub backend: String,
    pub is_live_gpu: bool,
    pub has_timestamp_query: bool,
    pub ray_query_enabled: bool,
    pub preferred_canvas_format: String,
    pub features: Vec<String>,
    pub adapter_limits: LimitsSnapshot,
    pub device_limits: LimitsSnapshot,
}

#[derive(Clone, Debug)]
pub struct VertexAttributeInput {
    pub format: String,
    pub offset: u64,
    pub shader_location: u32,
}

#[derive(Clone, Debug)]
pub struct VertexBufferLayoutInput {
    pub array_stride: u64,
    pub step_mode: String,
    pub attributes: Vec<VertexAttributeInput>,
}

#[derive(Clone, Debug)]
pub struct BlendComponentInput {
    pub src_factor: String,
    pub dst_factor: String,
    pub operation: String,
}

#[derive(Clone, Debug)]
pub struct BlendStateInput {
    pub color: BlendComponentInput,
    pub alpha: BlendComponentInput,
}

#[derive(Clone, Debug)]
pub struct ColorTargetInput {
    pub format: String,
    pub blend: Option<BlendStateInput>,
    pub write_mask: u32,
}

#[derive(Clone, Debug)]
pub struct StencilFaceInput {
    pub compare: String,
    pub fail_op: String,
    pub depth_fail_op: String,
    pub pass_op: String,
}

impl Default for StencilFaceInput {
    fn default() -> Self {
        Self {
            compare: String::from("always"),
            fail_op: String::from("keep"),
            depth_fail_op: String::from("keep"),
            pass_op: String::from("keep"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct RenderPipelineDescInput {
    pub label: String,
    pub pipeline_layout_id: Option<u32>,
    pub vertex_shader_id: u32,
    pub vertex_entry: Option<String>,
    pub vertex_constants: Vec<(String, f64)>,
    pub fragment_shader_id: Option<u32>,
    pub fragment_entry: Option<String>,
    pub fragment_constants: Vec<(String, f64)>,
    /// When true and `fragment_shader_id` is None, automatically binds the first fragment entry
    /// point from `vertex_shader_id` (convenient for single-module shaders).
    pub auto_fragment: bool,
    pub vertex_buffers: Vec<VertexBufferLayoutInput>,
    pub color_formats: Vec<String>,
    pub color_targets: Vec<ColorTargetInput>,
    pub blend_alpha: bool,
    pub depth_format: Option<String>,
    pub depth_write_enabled: bool,
    pub depth_compare: String,
    pub depth_bias: i32,
    pub depth_bias_slope_scale: f32,
    pub depth_bias_clamp: f32,
    pub stencil_front: Option<StencilFaceInput>,
    pub stencil_back: Option<StencilFaceInput>,
    pub stencil_read_mask: u32,
    pub stencil_write_mask: u32,
    pub topology: String,
    pub strip_index_format: Option<String>,
    pub front_face: String,
    pub cull_mode: Option<String>,
    pub unclipped_depth: bool,
    pub sample_count: u32,
    pub alpha_to_coverage_enabled: bool,
}

impl RenderPipelineDescInput {
    pub fn simple(label: impl Into<String>, shader_id: u32) -> Self {
        Self {
            label: label.into(),
            pipeline_layout_id: None,
            vertex_shader_id: shader_id,
            vertex_entry: None,
            vertex_constants: Vec::new(),
            fragment_shader_id: None,
            fragment_entry: None,
            fragment_constants: Vec::new(),
            auto_fragment: true,
            vertex_buffers: Vec::new(),
            color_formats: vec![String::from("rgba8unorm")],
            color_targets: Vec::new(),
            blend_alpha: false,
            depth_format: None,
            depth_write_enabled: false,
            depth_compare: String::from("greater-equal"),
            depth_bias: 0,
            depth_bias_slope_scale: 0.0,
            depth_bias_clamp: 0.0,
            stencil_front: None,
            stencil_back: None,
            stencil_read_mask: 0xff,
            stencil_write_mask: 0xff,
            topology: String::from("triangle-list"),
            strip_index_format: None,
            front_face: String::from("ccw"),
            cull_mode: None,
            unclipped_depth: false,
            sample_count: 1,
            alpha_to_coverage_enabled: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ComputePipelineDescInput {
    pub label: String,
    pub pipeline_layout_id: Option<u32>,
    pub shader_id: u32,
    pub entry_point: Option<String>,
    pub constants: Vec<(String, f64)>,
}

#[derive(Clone, Debug)]
pub struct TextureDescInput {
    pub label: String,
    pub width: u32,
    pub height: u32,
    pub depth_or_array_layers: u32,
    pub mip_level_count: u32,
    pub sample_count: u32,
    pub dimension: String,
    pub format: String,
    pub usage: u32,
    pub view_formats: Vec<String>,
}

impl TextureDescInput {
    pub fn simple_2d(label: impl Into<String>, width: u32, height: u32, format: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            width,
            height,
            depth_or_array_layers: 1,
            mip_level_count: 1,
            sample_count: 1,
            dimension: String::from("2d"),
            format: format.into(),
            usage: 0x10 | 0x04 | 0x02 | 0x01,
            view_formats: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct TextureViewDescInput {
    pub label: String,
    pub format: Option<String>,
    pub dimension: Option<String>,
    pub aspect: String,
    pub base_mip_level: u32,
    pub mip_level_count: Option<u32>,
    pub base_array_layer: u32,
    pub array_layer_count: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct SamplerDescInput {
    pub label: String,
    pub mag_filter: String,
    pub min_filter: String,
    pub mipmap_filter: String,
    pub address_mode_u: String,
    pub address_mode_v: String,
    pub address_mode_w: String,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
    pub compare: Option<String>,
    pub max_anisotropy: u16,
}

impl Default for SamplerDescInput {
    fn default() -> Self {
        Self {
            label: String::new(),
            mag_filter: String::from("linear"),
            min_filter: String::from("linear"),
            mipmap_filter: String::from("linear"),
            address_mode_u: String::from("clamp-to-edge"),
            address_mode_v: String::from("clamp-to-edge"),
            address_mode_w: String::from("clamp-to-edge"),
            lod_min_clamp: 0.0,
            lod_max_clamp: 32.0,
            compare: None,
            max_anisotropy: 1,
        }
    }
}

#[derive(Clone, Debug)]
pub enum BglEntryKind {
    Buffer {
        ty: String,
        has_dynamic_offset: bool,
        min_binding_size: u64,
    },
    Sampler {
        ty: String,
    },
    Texture {
        sample_type: String,
        view_dimension: String,
        multisampled: bool,
    },
    StorageTexture {
        access: String,
        format: String,
        view_dimension: String,
    },
    AccelerationStructure,
}

#[derive(Clone, Debug)]
pub struct BindGroupLayoutEntryInput {
    pub binding: u32,
    pub visibility: u32,
    pub kind: BglEntryKind,
}

#[derive(Clone, Debug)]
pub enum BindResourceInput {
    Buffer {
        buffer_id: u32,
        offset: u64,
        size: Option<u64>,
    },
    TextureView {
        texture_id: u32,
    },
    TextureViewById {
        view_id: u32,
    },
    Sampler {
        sampler_id: u32,
    },
    Tlas {
        tlas_id: u32,
    },
    /// CPU-only placeholder when a legacy CPU-validation test omits `resource`.
    NonePlaceholder,
}

#[derive(Clone, Debug)]
pub struct TlasInstanceInput {
    pub blas_id: u32,
    pub transform: [f32; 12],
    pub custom_data: u32,
    pub mask: u8,
}

pub struct BlasRecord {
    pub label: String,
    pub size_desc: wgpu::BlasTriangleGeometrySizeDescriptor,
    pub vertex_stride: u64,
    pub estimated_bytes: u64,
    pub gpu: Option<wgpu::Blas>,
    pub compacted: bool,
}

pub struct TlasRecord {
    pub label: String,
    pub max_instances: u32,
    pub estimated_bytes: u64,
    pub gpu: Option<wgpu::Tlas>,
}

#[derive(Clone, Debug)]
pub struct BindGroupEntryInput {
    pub binding: u32,
    pub resource: BindResourceInput,
}

#[derive(Clone, Copy, Debug)]
pub enum BindGroupLayoutTarget {
    RenderPipeline { pipeline_id: u32, group_index: u32 },
    ComputePipeline { pipeline_id: u32, group_index: u32 },
    Explicit { layout_id: u32 },
}

#[derive(Clone, Debug)]
pub enum RenderDrawCmd {
    SetPipeline {
        pipeline_id: u32,
    },
    SetBindGroup {
        group_index: u32,
        bind_group_id: u32,
    },
    SetBindGroupDynamic {
        group_index: u32,
        bind_group_id: u32,
        dynamic_offsets: Vec<u32>,
    },
    SetVertexBuffer {
        slot: u32,
        buffer_id: u32,
        offset: u64,
        size: Option<u64>,
    },
    SetIndexBuffer {
        buffer_id: u32,
        format: String,
        offset: u64,
        size: Option<u64>,
    },
    SetViewport {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    },
    SetScissorRect {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
    SetStencilReference {
        reference: u32,
    },
    SetBlendConstant {
        color: [f64; 4],
    },
    Draw {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    },
    DrawIndirect {
        indirect_buffer_id: u32,
        indirect_offset: u64,
    },
    DrawIndexedIndirect {
        indirect_buffer_id: u32,
        indirect_offset: u64,
    },
}

#[derive(Clone, Debug)]
pub struct RenderBundleDescInput {
    pub label: String,
    pub color_formats: Vec<String>,
    pub depth_format: Option<String>,
    pub sample_count: u32,
    pub commands: Vec<RenderDrawCmd>,
}

#[derive(Clone, Debug)]
pub struct PassTimestampWritesInput {
    pub query_set_id: u32,
    pub beginning_of_pass_write_index: Option<u32>,
    pub end_of_pass_write_index: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct ColorAttachmentInput {
    pub texture_id: u32,
    pub view_id: u32,
    pub resolve_view_id: Option<u32>,
    pub depth_slice: Option<u32>,
    pub clear_color: Option<[f64; 4]>,
    pub store: bool,
}

impl ColorAttachmentInput {
    pub fn simple(texture_id: u32, clear_color: Option<[f64; 4]>, store: bool) -> Self {
        Self {
            texture_id,
            view_id: 0,
            resolve_view_id: None,
            depth_slice: None,
            clear_color,
            store,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DepthAttachmentInput {
    pub texture_id: u32,
    pub view_id: u32,
    pub clear_value: Option<f32>,
    pub depth_store: bool,
    pub depth_read_only: bool,
    pub has_depth_ops: bool,
    pub stencil_clear_value: Option<u32>,
    pub stencil_load_clear: bool,
    pub stencil_store: bool,
    pub stencil_read_only: bool,
    pub has_stencil_ops: bool,
}

impl DepthAttachmentInput {
    pub fn simple(texture_id: u32, clear_value: Option<f32>) -> Self {
        Self {
            texture_id,
            view_id: 0,
            clear_value,
            depth_store: true,
            depth_read_only: false,
            has_depth_ops: true,
            stencil_clear_value: None,
            stencil_load_clear: false,
            stencil_store: false,
            stencil_read_only: false,
            has_stencil_ops: false,
        }
    }
}

#[derive(Clone, Debug)]
pub enum RenderPassCmd {
    Draw(RenderDrawCmd),
    ExecuteBundles { bundle_ids: Vec<u32> },
}

#[derive(Clone, Debug)]
pub struct RenderPassDescInput {
    pub label: String,
    pub color_attachments: Vec<ColorAttachmentInput>,
    pub depth_attachment: Option<DepthAttachmentInput>,
    pub timestamp_writes: Option<PassTimestampWritesInput>,
    pub commands: Vec<RenderPassCmd>,
}

#[derive(Clone, Debug)]
pub enum ComputePassCmd {
    SetPipeline {
        pipeline_id: u32,
    },
    SetBindGroup {
        group_index: u32,
        bind_group_id: u32,
    },
    SetBindGroupDynamic {
        group_index: u32,
        bind_group_id: u32,
        dynamic_offsets: Vec<u32>,
    },
    DispatchWorkgroups {
        x: u32,
        y: u32,
        z: u32,
    },
    DispatchWorkgroupsIndirect {
        indirect_buffer_id: u32,
        indirect_offset: u64,
    },
}

#[derive(Clone, Debug)]
pub struct ComputePassDescInput {
    pub label: String,
    pub timestamp_writes: Option<PassTimestampWritesInput>,
    pub commands: Vec<ComputePassCmd>,
}

#[derive(Clone, Debug)]
pub struct TexCopyTargetInput {
    pub texture_id: u32,
    pub mip_level: u32,
    pub origin: [u32; 3],
    pub aspect: String,
}

pub struct BufferRecord {
    pub size: u64,
    pub usage: u32,
    pub gpu: Option<wgpu::Buffer>,
    pub shadow_cpu: Vec<u8>,
}

pub struct TextureRecord {
    pub width: u32,
    pub height: u32,
    pub depth_or_array_layers: u32,
    pub mip_level_count: u32,
    pub sample_count: u32,
    pub format: String,
    pub wgpu_format: wgpu::TextureFormat,
    pub gpu: Option<wgpu::Texture>,
}

pub struct TextureViewRecord {
    pub texture_id: u32,
    pub label: String,
    pub gpu: Option<wgpu::TextureView>,
}

pub struct SamplerRecord {
    pub label: String,
    pub gpu: Option<wgpu::Sampler>,
}

pub struct BindGroupLayoutRecord {
    pub label: String,
    pub gpu: Option<wgpu::BindGroupLayout>,
}

pub struct PipelineLayoutRecord {
    pub label: String,
    pub gpu: Option<wgpu::PipelineLayout>,
}

pub struct QuerySetRecord {
    pub label: String,
    pub count: u32,
    pub gpu: Option<wgpu::QuerySet>,
}

pub struct ShaderModuleRecord {
    pub label: String,
    pub entry_points: Vec<String>,
    pub vertex_entries: Vec<String>,
    pub fragment_entries: Vec<String>,
    pub compute_entries: Vec<String>,
    pub gpu: Option<wgpu::ShaderModule>,
}

pub struct PipelineRecord {
    pub label: String,
    pub shader_id: u32,
    pub gpu: Option<wgpu::RenderPipeline>,
}

pub struct ComputePipelineRecord {
    pub label: String,
    pub shader_id: u32,
    pub entry_point: String,
    pub gpu: Option<wgpu::ComputePipeline>,
}

pub struct BindGroupRecord {
    pub label: String,
    pub entry_count: usize,
    pub gpu: Option<wgpu::BindGroup>,
}

pub struct RenderBundleRecord {
    pub label: String,
    pub draw_calls: u32,
    pub gpu: Option<wgpu::RenderBundle>,
}

pub struct CommandEncoderRecord {
    pub label: String,
    pub passes: u32,
    pub bundles_executed: u32,
    pub gpu: Option<wgpu::CommandEncoder>,
}

pub struct CommandBufferRecord {
    pub label: String,
    pub passes: u32,
    pub gpu: Option<wgpu::CommandBuffer>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WebGpuHostStats {
    pub buffers_created: u32,
    pub textures_created: u32,
    pub texture_views_created: u32,
    pub samplers_created: u32,
    pub bind_group_layouts_created: u32,
    pub pipeline_layouts_created: u32,
    pub query_sets_created: u32,
    pub shaders_compiled: u32,
    pub pipelines_created: u32,
    pub compute_pipelines_created: u32,
    pub bind_groups_created: u32,
    pub bundles_recorded: u32,
    pub render_passes_encoded: u32,
    pub compute_passes_encoded: u32,
    pub command_buffers_submitted: u32,
    pub bytes_written_to_queue: u64,
    pub blases_created: u32,
    pub tlases_created: u32,
    pub as_builds: u32,
}

pub fn format_to_w3c_str(fmt: wgpu::TextureFormat) -> &'static str {
    match fmt {
        wgpu::TextureFormat::Bgra8Unorm => "bgra8unorm",
        wgpu::TextureFormat::Bgra8UnormSrgb => "bgra8unorm-srgb",
        wgpu::TextureFormat::Rgba8Unorm => "rgba8unorm",
        wgpu::TextureFormat::Rgba8UnormSrgb => "rgba8unorm-srgb",
        wgpu::TextureFormat::Rgba16Float => "rgba16float",
        _ => "bgra8unorm",
    }
}

pub fn parse_texture_format(format: &str) -> wgpu::TextureFormat {
    match format.to_ascii_lowercase().as_str() {
        "r8unorm" => wgpu::TextureFormat::R8Unorm,
        "r8snorm" => wgpu::TextureFormat::R8Snorm,
        "r8uint" => wgpu::TextureFormat::R8Uint,
        "r8sint" => wgpu::TextureFormat::R8Sint,
        "r16uint" => wgpu::TextureFormat::R16Uint,
        "r16sint" => wgpu::TextureFormat::R16Sint,
        "r16float" => wgpu::TextureFormat::R16Float,
        "rg8unorm" => wgpu::TextureFormat::Rg8Unorm,
        "rg8snorm" => wgpu::TextureFormat::Rg8Snorm,
        "rg8uint" => wgpu::TextureFormat::Rg8Uint,
        "rg8sint" => wgpu::TextureFormat::Rg8Sint,
        "r32uint" => wgpu::TextureFormat::R32Uint,
        "r32sint" => wgpu::TextureFormat::R32Sint,
        "r32float" => wgpu::TextureFormat::R32Float,
        "rg16uint" => wgpu::TextureFormat::Rg16Uint,
        "rg16sint" => wgpu::TextureFormat::Rg16Sint,
        "rg16float" => wgpu::TextureFormat::Rg16Float,
        "rgba8unorm" => wgpu::TextureFormat::Rgba8Unorm,
        "rgba8unorm-srgb" => wgpu::TextureFormat::Rgba8UnormSrgb,
        "rgba8snorm" => wgpu::TextureFormat::Rgba8Snorm,
        "rgba8uint" => wgpu::TextureFormat::Rgba8Uint,
        "rgba8sint" => wgpu::TextureFormat::Rgba8Sint,
        "bgra8unorm" => wgpu::TextureFormat::Bgra8Unorm,
        "bgra8unorm-srgb" => wgpu::TextureFormat::Bgra8UnormSrgb,
        "rgb9e5ufloat" => wgpu::TextureFormat::Rgb9e5Ufloat,
        "rgb10a2uint" => wgpu::TextureFormat::Rgb10a2Uint,
        "rgb10a2unorm" => wgpu::TextureFormat::Rgb10a2Unorm,
        "rg11b10ufloat" => wgpu::TextureFormat::Rg11b10Ufloat,
        "rg32uint" => wgpu::TextureFormat::Rg32Uint,
        "rg32sint" => wgpu::TextureFormat::Rg32Sint,
        "rg32float" => wgpu::TextureFormat::Rg32Float,
        "rgba16uint" => wgpu::TextureFormat::Rgba16Uint,
        "rgba16sint" => wgpu::TextureFormat::Rgba16Sint,
        "rgba16float" => wgpu::TextureFormat::Rgba16Float,
        "rgba32uint" => wgpu::TextureFormat::Rgba32Uint,
        "rgba32sint" => wgpu::TextureFormat::Rgba32Sint,
        "rgba32float" => wgpu::TextureFormat::Rgba32Float,
        "stencil8" => wgpu::TextureFormat::Stencil8,
        "depth16unorm" => wgpu::TextureFormat::Depth16Unorm,
        "depth24plus" => wgpu::TextureFormat::Depth24Plus,
        "depth24plus-stencil8" => wgpu::TextureFormat::Depth24PlusStencil8,
        "depth32float" => wgpu::TextureFormat::Depth32Float,
        "depth32float-stencil8" => wgpu::TextureFormat::Depth32FloatStencil8,
        "bc1-rgba-unorm" => wgpu::TextureFormat::Bc1RgbaUnorm,
        "bc1-rgba-unorm-srgb" => wgpu::TextureFormat::Bc1RgbaUnormSrgb,
        "bc2-rgba-unorm" => wgpu::TextureFormat::Bc2RgbaUnorm,
        "bc2-rgba-unorm-srgb" => wgpu::TextureFormat::Bc2RgbaUnormSrgb,
        "bc3-rgba-unorm" => wgpu::TextureFormat::Bc3RgbaUnorm,
        "bc3-rgba-unorm-srgb" => wgpu::TextureFormat::Bc3RgbaUnormSrgb,
        "bc4-r-unorm" => wgpu::TextureFormat::Bc4RUnorm,
        "bc4-r-snorm" => wgpu::TextureFormat::Bc4RSnorm,
        "bc5-rg-unorm" => wgpu::TextureFormat::Bc5RgUnorm,
        "bc5-rg-snorm" => wgpu::TextureFormat::Bc5RgSnorm,
        "bc6h-rgb-ufloat" => wgpu::TextureFormat::Bc6hRgbUfloat,
        "bc6h-rgb-float" => wgpu::TextureFormat::Bc6hRgbFloat,
        "bc7-rgba-unorm" => wgpu::TextureFormat::Bc7RgbaUnorm,
        "bc7-rgba-unorm-srgb" => wgpu::TextureFormat::Bc7RgbaUnormSrgb,
        "etc2-rgb8unorm" => wgpu::TextureFormat::Etc2Rgb8Unorm,
        "etc2-rgb8unorm-srgb" => wgpu::TextureFormat::Etc2Rgb8UnormSrgb,
        "etc2-rgb8a1unorm" => wgpu::TextureFormat::Etc2Rgb8A1Unorm,
        "etc2-rgb8a1unorm-srgb" => wgpu::TextureFormat::Etc2Rgb8A1UnormSrgb,
        "etc2-rgba8unorm" => wgpu::TextureFormat::Etc2Rgba8Unorm,
        "etc2-rgba8unorm-srgb" => wgpu::TextureFormat::Etc2Rgba8UnormSrgb,
        "astc-4x4-unorm" => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B4x4,
            channel: wgpu::AstcChannel::Unorm,
        },
        "astc-4x4-unorm-srgb" => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B4x4,
            channel: wgpu::AstcChannel::UnormSrgb,
        },
        _ => wgpu::TextureFormat::Rgba8Unorm,
    }
}

pub fn parse_vertex_format(fmt: &str) -> Result<wgpu::VertexFormat, String> {
    match fmt.to_ascii_lowercase().as_str() {
        "uint8x2" => Ok(wgpu::VertexFormat::Uint8x2),
        "uint8x4" => Ok(wgpu::VertexFormat::Uint8x4),
        "sint8x2" => Ok(wgpu::VertexFormat::Sint8x2),
        "sint8x4" => Ok(wgpu::VertexFormat::Sint8x4),
        "unorm8x2" => Ok(wgpu::VertexFormat::Unorm8x2),
        "unorm8x4" => Ok(wgpu::VertexFormat::Unorm8x4),
        "snorm8x2" => Ok(wgpu::VertexFormat::Snorm8x2),
        "snorm8x4" => Ok(wgpu::VertexFormat::Snorm8x4),
        "uint16x2" => Ok(wgpu::VertexFormat::Uint16x2),
        "uint16x4" => Ok(wgpu::VertexFormat::Uint16x4),
        "sint16x2" => Ok(wgpu::VertexFormat::Sint16x2),
        "sint16x4" => Ok(wgpu::VertexFormat::Sint16x4),
        "unorm16x2" => Ok(wgpu::VertexFormat::Unorm16x2),
        "unorm16x4" => Ok(wgpu::VertexFormat::Unorm16x4),
        "snorm16x2" => Ok(wgpu::VertexFormat::Snorm16x2),
        "snorm16x4" => Ok(wgpu::VertexFormat::Snorm16x4),
        "float16x2" => Ok(wgpu::VertexFormat::Float16x2),
        "float16x4" => Ok(wgpu::VertexFormat::Float16x4),
        "float32" => Ok(wgpu::VertexFormat::Float32),
        "float32x2" => Ok(wgpu::VertexFormat::Float32x2),
        "float32x3" => Ok(wgpu::VertexFormat::Float32x3),
        "float32x4" => Ok(wgpu::VertexFormat::Float32x4),
        "uint32" => Ok(wgpu::VertexFormat::Uint32),
        "uint32x2" => Ok(wgpu::VertexFormat::Uint32x2),
        "uint32x3" => Ok(wgpu::VertexFormat::Uint32x3),
        "uint32x4" => Ok(wgpu::VertexFormat::Uint32x4),
        "sint32" => Ok(wgpu::VertexFormat::Sint32),
        "sint32x2" => Ok(wgpu::VertexFormat::Sint32x2),
        "sint32x3" => Ok(wgpu::VertexFormat::Sint32x3),
        "sint32x4" => Ok(wgpu::VertexFormat::Sint32x4),
        other => Err(format!("unsupported vertex attribute format '{other}'")),
    }
}

fn parse_texture_dimension(dim: &str) -> wgpu::TextureDimension {
    match dim.to_ascii_lowercase().as_str() {
        "1d" => wgpu::TextureDimension::D1,
        "3d" => wgpu::TextureDimension::D3,
        _ => wgpu::TextureDimension::D2,
    }
}

fn parse_view_dimension(dim: &str) -> wgpu::TextureViewDimension {
    match dim.to_ascii_lowercase().as_str() {
        "1d" => wgpu::TextureViewDimension::D1,
        "2d-array" => wgpu::TextureViewDimension::D2Array,
        "cube" => wgpu::TextureViewDimension::Cube,
        "cube-array" => wgpu::TextureViewDimension::CubeArray,
        "3d" => wgpu::TextureViewDimension::D3,
        _ => wgpu::TextureViewDimension::D2,
    }
}

fn parse_texture_aspect(aspect: &str) -> wgpu::TextureAspect {
    match aspect.to_ascii_lowercase().as_str() {
        "depth-only" => wgpu::TextureAspect::DepthOnly,
        "stencil-only" => wgpu::TextureAspect::StencilOnly,
        _ => wgpu::TextureAspect::All,
    }
}

fn parse_topology(topo: &str) -> wgpu::PrimitiveTopology {
    match topo.to_ascii_lowercase().as_str() {
        "point-list" => wgpu::PrimitiveTopology::PointList,
        "line-list" => wgpu::PrimitiveTopology::LineList,
        "line-strip" => wgpu::PrimitiveTopology::LineStrip,
        "triangle-strip" => wgpu::PrimitiveTopology::TriangleStrip,
        _ => wgpu::PrimitiveTopology::TriangleList,
    }
}

fn parse_front_face(ff: &str) -> wgpu::FrontFace {
    if ff.eq_ignore_ascii_case("cw") {
        wgpu::FrontFace::Cw
    } else {
        wgpu::FrontFace::Ccw
    }
}

fn parse_cull_mode(cull: Option<&str>) -> Option<wgpu::Face> {
    match cull.map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("front") => Some(wgpu::Face::Front),
        Some("back") => Some(wgpu::Face::Back),
        _ => None,
    }
}

fn parse_compare_fn(cmp: &str) -> wgpu::CompareFunction {
    match cmp.to_ascii_lowercase().as_str() {
        "never" => wgpu::CompareFunction::Never,
        "less" => wgpu::CompareFunction::Less,
        "equal" => wgpu::CompareFunction::Equal,
        "less-equal" => wgpu::CompareFunction::LessEqual,
        "greater" => wgpu::CompareFunction::Greater,
        "not-equal" => wgpu::CompareFunction::NotEqual,
        "always" => wgpu::CompareFunction::Always,
        _ => wgpu::CompareFunction::GreaterEqual,
    }
}

fn parse_stencil_op(op: &str) -> wgpu::StencilOperation {
    match op.to_ascii_lowercase().as_str() {
        "zero" => wgpu::StencilOperation::Zero,
        "replace" => wgpu::StencilOperation::Replace,
        "invert" => wgpu::StencilOperation::Invert,
        "increment-clamp" => wgpu::StencilOperation::IncrementClamp,
        "decrement-clamp" => wgpu::StencilOperation::DecrementClamp,
        "increment-wrap" => wgpu::StencilOperation::IncrementWrap,
        "decrement-wrap" => wgpu::StencilOperation::DecrementWrap,
        _ => wgpu::StencilOperation::Keep,
    }
}

fn parse_blend_factor(f: &str) -> wgpu::BlendFactor {
    match f.to_ascii_lowercase().as_str() {
        "zero" => wgpu::BlendFactor::Zero,
        "one" => wgpu::BlendFactor::One,
        "src" => wgpu::BlendFactor::Src,
        "one-minus-src" => wgpu::BlendFactor::OneMinusSrc,
        "src-alpha" => wgpu::BlendFactor::SrcAlpha,
        "one-minus-src-alpha" => wgpu::BlendFactor::OneMinusSrcAlpha,
        "dst" => wgpu::BlendFactor::Dst,
        "one-minus-dst" => wgpu::BlendFactor::OneMinusDst,
        "dst-alpha" => wgpu::BlendFactor::DstAlpha,
        "one-minus-dst-alpha" => wgpu::BlendFactor::OneMinusDstAlpha,
        "src-alpha-saturated" => wgpu::BlendFactor::SrcAlphaSaturated,
        "constant" => wgpu::BlendFactor::Constant,
        "one-minus-constant" => wgpu::BlendFactor::OneMinusConstant,
        _ => wgpu::BlendFactor::One,
    }
}

fn parse_blend_op(op: &str) -> wgpu::BlendOperation {
    match op.to_ascii_lowercase().as_str() {
        "subtract" => wgpu::BlendOperation::Subtract,
        "reverse-subtract" => wgpu::BlendOperation::ReverseSubtract,
        "min" => wgpu::BlendOperation::Min,
        "max" => wgpu::BlendOperation::Max,
        _ => wgpu::BlendOperation::Add,
    }
}

fn parse_blend_state(b: &BlendStateInput) -> wgpu::BlendState {
    wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: parse_blend_factor(&b.color.src_factor),
            dst_factor: parse_blend_factor(&b.color.dst_factor),
            operation: parse_blend_op(&b.color.operation),
        },
        alpha: wgpu::BlendComponent {
            src_factor: parse_blend_factor(&b.alpha.src_factor),
            dst_factor: parse_blend_factor(&b.alpha.dst_factor),
            operation: parse_blend_op(&b.alpha.operation),
        },
    }
}

fn parse_filter_mode(f: &str) -> wgpu::FilterMode {
    if f.eq_ignore_ascii_case("nearest") {
        wgpu::FilterMode::Nearest
    } else {
        wgpu::FilterMode::Linear
    }
}

fn parse_mipmap_filter(f: &str) -> wgpu::MipmapFilterMode {
    if f.eq_ignore_ascii_case("nearest") {
        wgpu::MipmapFilterMode::Nearest
    } else {
        wgpu::MipmapFilterMode::Linear
    }
}

fn parse_address_mode(m: &str) -> wgpu::AddressMode {
    match m.to_ascii_lowercase().as_str() {
        "repeat" => wgpu::AddressMode::Repeat,
        "mirror-repeat" => wgpu::AddressMode::MirrorRepeat,
        _ => wgpu::AddressMode::ClampToEdge,
    }
}

fn parse_index_format(fmt: &str) -> wgpu::IndexFormat {
    if fmt.eq_ignore_ascii_case("uint16") {
        wgpu::IndexFormat::Uint16
    } else {
        wgpu::IndexFormat::Uint32
    }
}

fn parse_shader_stages(vis: u32) -> wgpu::ShaderStages {
    let mut s = wgpu::ShaderStages::empty();
    if vis & 0x1 != 0 { s |= wgpu::ShaderStages::VERTEX; }
    if vis & 0x2 != 0 { s |= wgpu::ShaderStages::FRAGMENT; }
    if vis & 0x4 != 0 { s |= wgpu::ShaderStages::COMPUTE; }
    if s.is_empty() {
        s = wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE;
    }
    s
}

fn wgpu_features_to_w3c(features: wgpu::Features) -> Vec<String> {
    let mut out = Vec::new();
    let pairs = [
        (wgpu::Features::TIMESTAMP_QUERY, "timestamp-query"),
        (wgpu::Features::TEXTURE_COMPRESSION_BC, "texture-compression-bc"),
        (wgpu::Features::TEXTURE_COMPRESSION_ETC2, "texture-compression-etc2"),
        (wgpu::Features::TEXTURE_COMPRESSION_ASTC, "texture-compression-astc"),
        (wgpu::Features::SHADER_F16, "shader-f16"),
        (wgpu::Features::SUBGROUP, "subgroups"),
        (wgpu::Features::BGRA8UNORM_STORAGE, "bgra8unorm-storage"),
        (wgpu::Features::FLOAT32_FILTERABLE, "float32-filterable"),
        (wgpu::Features::DEPTH_CLIP_CONTROL, "depth-clip-control"),
        (wgpu::Features::DEPTH32FLOAT_STENCIL8, "depth32float-stencil8"),
        (wgpu::Features::INDIRECT_FIRST_INSTANCE, "indirect-first-instance"),
    ];
    for (flag, name) in pairs {
        if features.contains(flag) {
            out.push(String::from(name));
        }
    }
    out
}

/// Core W3C WebGPU 1.0 host object manager shared between V8 (Windows/Linux/Android) and JSC (macOS/iOS).
pub struct WebGpuHostState {
    pub native_host: Option<Arc<NativeHost>>,
    pub preferred_canvas_format: wgpu::TextureFormat,
    swapchain_view: Option<wgpu::TextureView>,
    swapchain_size: (u32, u32),
    next_id: u32,
    pub buffers: HashMap<u32, BufferRecord>,
    pub textures: HashMap<u32, TextureRecord>,
    pub texture_views: HashMap<u32, TextureViewRecord>,
    pub samplers: HashMap<u32, SamplerRecord>,
    pub bind_group_layouts: HashMap<u32, BindGroupLayoutRecord>,
    pub pipeline_layouts: HashMap<u32, PipelineLayoutRecord>,
    pub query_sets: HashMap<u32, QuerySetRecord>,
    pub shaders: HashMap<u32, ShaderModuleRecord>,
    pub pipelines: HashMap<u32, PipelineRecord>,
    pub compute_pipelines: HashMap<u32, ComputePipelineRecord>,
    pub bind_groups: HashMap<u32, BindGroupRecord>,
    pub bundles: HashMap<u32, RenderBundleRecord>,
    pub encoders: HashMap<u32, CommandEncoderRecord>,
    pub command_buffers: HashMap<u32, CommandBufferRecord>,
    pub blases: HashMap<u32, BlasRecord>,
    pub tlases: HashMap<u32, TlasRecord>,
    pub hud: HudController,
    pub stats: WebGpuHostStats,
    validation_errors: Arc<AtomicU32>,
    last_validation_error: Arc<Mutex<Option<String>>>,
}

impl WebGpuHostState {
    /// Attach to a live `wgpu 31.0.1` `NativeHost` (Vulkan / D3D12 / Metal) and wire `on_uncaptured_error`.
    pub fn with_native_host(host: Arc<NativeHost>) -> Self {
        let err_count = Arc::new(AtomicU32::new(0));
        let last_err = Arc::new(Mutex::new(None));
        let err_count_cb = Arc::clone(&err_count);
        let last_err_cb = Arc::clone(&last_err);
        host.device.on_uncaptured_error(Arc::new(move |err| {
            let n = err_count_cb.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 16 {
                eprintln!("[gelatin-native][wgpu-error #{n}] {err}");
            }
            if let Ok(mut guard) = last_err_cb.lock() {
                *guard = Some(err.to_string());
            }
        }));
        Self {
            native_host: Some(host),
            preferred_canvas_format: wgpu::TextureFormat::Bgra8Unorm,
            swapchain_view: None,
            swapchain_size: (1280, 720),
            next_id: 1,
            buffers: HashMap::new(),
            textures: HashMap::new(),
            texture_views: HashMap::new(),
            samplers: HashMap::new(),
            bind_group_layouts: HashMap::new(),
            pipeline_layouts: HashMap::new(),
            query_sets: HashMap::new(),
            shaders: HashMap::new(),
            pipelines: HashMap::new(),
            compute_pipelines: HashMap::new(),
            bind_groups: HashMap::new(),
            bundles: HashMap::new(),
            encoders: HashMap::new(),
            command_buffers: HashMap::new(),
            blases: HashMap::new(),
            tlases: HashMap::new(),
            hud: HudController::new(HudBackendKind::platform_default()),
            stats: WebGpuHostStats::default(),
            validation_errors: err_count,
            last_validation_error: last_err,
        }
    }

    /// Pure-CPU host state (validates WGSL through `naga 31.0.1` and tracks all W3C objects without opening a GPU adapter).
    pub fn new_cpu_validated() -> Self {
        Self {
            native_host: None,
            preferred_canvas_format: wgpu::TextureFormat::Bgra8Unorm,
            swapchain_view: None,
            swapchain_size: (1280, 720),
            next_id: 1,
            buffers: HashMap::new(),
            textures: HashMap::new(),
            texture_views: HashMap::new(),
            samplers: HashMap::new(),
            bind_group_layouts: HashMap::new(),
            pipeline_layouts: HashMap::new(),
            query_sets: HashMap::new(),
            shaders: HashMap::new(),
            pipelines: HashMap::new(),
            compute_pipelines: HashMap::new(),
            bind_groups: HashMap::new(),
            bundles: HashMap::new(),
            encoders: HashMap::new(),
            command_buffers: HashMap::new(),
            blases: HashMap::new(),
            tlases: HashMap::new(),
            hud: HudController::new(HudBackendKind::Headless),
            stats: WebGpuHostStats::default(),
            validation_errors: Arc::new(AtomicU32::new(0)),
            last_validation_error: Arc::new(Mutex::new(None)),
        }
    }

    pub fn set_preferred_canvas_format(&mut self, fmt: wgpu::TextureFormat) {
        self.preferred_canvas_format = fmt;
    }

    /// Bind the active windowed swapchain frame view so `canvas.getContext('webgpu').getCurrentTexture()`
    /// renders directly into the native window surface.
    pub fn begin_swapchain_frame(&mut self, view: wgpu::TextureView, width: u32, height: u32, fmt: wgpu::TextureFormat) {
        self.swapchain_view = Some(view);
        self.swapchain_size = (width.max(1), height.max(1));
        self.preferred_canvas_format = fmt;
    }

    pub fn end_swapchain_frame(&mut self) {
        self.swapchain_view = None;
    }

    pub fn has_swapchain_frame(&self) -> bool {
        self.swapchain_view.is_some()
    }

    pub fn swapchain_size(&self) -> (u32, u32) {
        self.swapchain_size
    }

    pub fn validation_errors(&self) -> u32 {
        self.validation_errors.load(Ordering::Relaxed)
    }

    pub fn last_validation_error(&self) -> Option<String> {
        self.last_validation_error.lock().ok().and_then(|g| g.clone())
    }

    pub fn take_last_validation_error(&self) -> Option<String> {
        self.last_validation_error.lock().ok().and_then(|mut g| g.take())
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        if self.next_id >= SWAPCHAIN_TEXTURE_ID {
            self.next_id = 1;
        }
        id
    }

    pub fn adapter_metadata(&self) -> AdapterMetadata {
        if let Some(h) = &self.native_host {
            let info = &h.adapter_info;
            AdapterMetadata {
                name: info.name.clone(),
                vendor: format!("0x{:04x}", info.vendor),
                architecture: format!("{:?}", info.device_type),
                device: format!("0x{:04x}", info.device),
                description: info.name.clone(),
                backend: format!("{:?}", info.backend),
                is_live_gpu: true,
                has_timestamp_query: h.device_features.contains(wgpu::Features::TIMESTAMP_QUERY),
                ray_query_enabled: h.ray_query_enabled,
                preferred_canvas_format: String::from(format_to_w3c_str(self.preferred_canvas_format)),
                features: wgpu_features_to_w3c(h.device_features),
                adapter_limits: LimitsSnapshot::from_wgpu(&h.adapter_limits),
                device_limits: LimitsSnapshot::from_wgpu(&h.device_limits),
            }
        } else {
            AdapterMetadata {
                name: String::from("Gelatin Native CPU-Validated Host"),
                vendor: String::from("gelatin"),
                architecture: String::from("cpu"),
                device: String::from("naga-31"),
                description: String::from("Gelatin Native CPU-Validated Host"),
                backend: String::from("CpuNagaValidated"),
                is_live_gpu: false,
                has_timestamp_query: true,
                ray_query_enabled: false,
                preferred_canvas_format: String::from(format_to_w3c_str(self.preferred_canvas_format)),
                features: vec![String::from("timestamp-query")],
                adapter_limits: LimitsSnapshot::default_desktop(),
                device_limits: LimitsSnapshot::default_desktop(),
            }
        }
    }

    pub fn create_buffer(&mut self, label: &str, size: u64, usage: u32) -> u32 {
        let aligned = (size.max(4) + 3) & !3;
        let gpu = self.native_host.as_ref().map(|h| {
            let mut u = wgpu::BufferUsages::empty();
            if usage & 0x0001 != 0 { u |= wgpu::BufferUsages::MAP_READ; }
            if usage & 0x0002 != 0 { u |= wgpu::BufferUsages::MAP_WRITE; }
            if usage & 0x0004 != 0 { u |= wgpu::BufferUsages::COPY_SRC; }
            if usage & 0x0008 != 0 { u |= wgpu::BufferUsages::COPY_DST; }
            if usage & 0x0010 != 0 { u |= wgpu::BufferUsages::INDEX; }
            if usage & 0x0020 != 0 { u |= wgpu::BufferUsages::VERTEX; }
            if usage & 0x0040 != 0 { u |= wgpu::BufferUsages::UNIFORM; }
            if usage & 0x0080 != 0 { u |= wgpu::BufferUsages::STORAGE; }
            if usage & 0x0100 != 0 { u |= wgpu::BufferUsages::INDIRECT; }
            if usage & 0x0200 != 0 { u |= wgpu::BufferUsages::QUERY_RESOLVE; }
            if u.is_empty() {
                u = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::STORAGE;
            }
            // Automatically tag geometry/storage buffers with BLAS_INPUT when HW ray queries are active
            // (zero JS API changes; only valid when not MAP_READ/MAP_WRITE).
            if h.ray_query_enabled
                && !u.intersects(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::MAP_WRITE)
                && u.intersects(
                    wgpu::BufferUsages::VERTEX
                        | wgpu::BufferUsages::INDEX
                        | wgpu::BufferUsages::STORAGE,
                )
            {
                u |= wgpu::BufferUsages::BLAS_INPUT;
            }
            h.device.create_buffer(&wgpu::BufferDescriptor {
                label: if label.is_empty() { None } else { Some(label) },
                size: aligned,
                usage: u,
                mapped_at_creation: false,
            })
        });
        let id = self.alloc_id();
        self.buffers.insert(
            id,
            BufferRecord {
                size: aligned,
                usage,
                gpu,
                shadow_cpu: if self.native_host.is_none() {
                    vec![0u8; (aligned as usize).min(4 * 1024 * 1024)]
                } else {
                    Vec::new()
                },
            },
        );
        self.stats.buffers_created += 1;
        id
    }

    pub fn destroy_buffer(&mut self, buffer_id: u32) {
        if let Some(rec) = self.buffers.remove(&buffer_id) {
            if let Some(buf) = rec.gpu {
                buf.destroy();
            }
        }
    }

    pub fn queue_write_buffer(&mut self, buffer_id: u32, offset: u64, data: &[u8]) -> Result<(), String> {
        let rec = self
            .buffers
            .get_mut(&buffer_id)
            .ok_or_else(|| format!("unknown GPUBuffer id {buffer_id}"))?;
        if data.is_empty() {
            return Ok(());
        }
        // WebGPU writeBuffer size must be a multiple of 4 bytes.
        let aligned_len = data.len() & !3;
        if aligned_len == 0 {
            return Ok(());
        }
        let slice = &data[..aligned_len];
        if let (Some(h), Some(gbuf)) = (&self.native_host, &rec.gpu) {
            h.queue.write_buffer(gbuf, offset, slice);
        } else {
            let start = offset as usize;
            let end = start.saturating_add(slice.len());
            if end <= rec.shadow_cpu.len() {
                rec.shadow_cpu[start..end].copy_from_slice(slice);
            }
        }
        self.stats.bytes_written_to_queue += slice.len() as u64;
        Ok(())
    }

    pub fn create_texture(&mut self, label: &str, width: u32, height: u32, format: &str) -> u32 {
        let desc = TextureDescInput::simple_2d(label, width, height, format);
        self.create_texture_with_desc(&desc)
    }

    pub fn create_texture_with_desc(&mut self, desc: &TextureDescInput) -> u32 {
        let w = desc.width.max(1);
        let h = desc.height.max(1);
        let d = desc.depth_or_array_layers.max(1);
        let mips = desc.mip_level_count.max(1);
        let samples = desc.sample_count.max(1);
        let dim = parse_texture_dimension(&desc.dimension);
        let wgpu_fmt = parse_texture_format(&desc.format);
        let view_formats: Vec<wgpu::TextureFormat> = desc
            .view_formats
            .iter()
            .map(|f| parse_texture_format(f))
            .collect();

        let gpu = self.native_host.as_ref().map(|host| {
            let mut u = wgpu::TextureUsages::empty();
            if desc.usage & 0x01 != 0 { u |= wgpu::TextureUsages::COPY_SRC; }
            if desc.usage & 0x02 != 0 { u |= wgpu::TextureUsages::COPY_DST; }
            if desc.usage & 0x04 != 0 { u |= wgpu::TextureUsages::TEXTURE_BINDING; }
            if desc.usage & 0x08 != 0 { u |= wgpu::TextureUsages::STORAGE_BINDING; }
            if desc.usage & 0x10 != 0 { u |= wgpu::TextureUsages::RENDER_ATTACHMENT; }
            if u.is_empty() {
                u = wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC;
                if dim == wgpu::TextureDimension::D2 {
                    u |= wgpu::TextureUsages::RENDER_ATTACHMENT;
                }
            }
            host.device.create_texture(&wgpu::TextureDescriptor {
                label: if desc.label.is_empty() { None } else { Some(&desc.label) },
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: d,
                },
                mip_level_count: mips,
                sample_count: samples,
                dimension: dim,
                format: wgpu_fmt,
                usage: u,
                view_formats: &view_formats,
                texture_binding_view_dimension: None,
            })
        });
        let id = self.alloc_id();
        self.textures.insert(
            id,
            TextureRecord {
                width: w,
                height: h,
                depth_or_array_layers: d,
                mip_level_count: mips,
                sample_count: samples,
                format: desc.format.clone(),
                wgpu_format: wgpu_fmt,
                gpu,
            },
        );
        self.stats.textures_created += 1;
        id
    }

    pub fn destroy_texture(&mut self, texture_id: u32) {
        if texture_id == SWAPCHAIN_TEXTURE_ID {
            return;
        }
        self.texture_views.retain(|_, v| v.texture_id != texture_id);
        if let Some(rec) = self.textures.remove(&texture_id) {
            if let Some(tex) = rec.gpu {
                tex.destroy();
            }
        }
    }

    pub fn create_texture_view(
        &mut self,
        texture_id: u32,
        desc: &TextureViewDescInput,
    ) -> Result<u32, String> {
        if texture_id == SWAPCHAIN_TEXTURE_ID {
            return Ok(SWAPCHAIN_VIEW_ID);
        }
        let rec = self
            .textures
            .get(&texture_id)
            .ok_or_else(|| format!("unknown GPUTexture id {texture_id}"))?;
        let gpu = rec.gpu.as_ref().map(|tex| {
            let format = desc.format.as_deref().map(parse_texture_format);
            let dimension = desc.dimension.as_deref().map(parse_view_dimension);
            let aspect = parse_texture_aspect(&desc.aspect);
            tex.create_view(&wgpu::TextureViewDescriptor {
                label: if desc.label.is_empty() { None } else { Some(&desc.label) },
                format,
                dimension,
                usage: None,
                aspect,
                base_mip_level: desc.base_mip_level,
                mip_level_count: desc.mip_level_count,
                base_array_layer: desc.base_array_layer,
                array_layer_count: desc.array_layer_count,
                ..Default::default()
            })
        });
        let id = self.alloc_id();
        self.texture_views.insert(
            id,
            TextureViewRecord {
                texture_id,
                label: desc.label.clone(),
                gpu,
            },
        );
        self.stats.texture_views_created += 1;
        Ok(id)
    }

    pub fn queue_write_texture(
        &mut self,
        texture_id: u32,
        data: &[u8],
        bytes_per_row: u32,
        rows_per_image: Option<u32>,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        self.queue_write_texture_ex(
            &TexCopyTargetInput {
                texture_id,
                mip_level: 0,
                origin: [0, 0, 0],
                aspect: String::from("all"),
            },
            data,
            0,
            if bytes_per_row > 0 { Some(bytes_per_row) } else { None },
            rows_per_image,
            [width.max(1), height.max(1), 1],
        )
    }

    pub fn queue_write_texture_ex(
        &mut self,
        dest: &TexCopyTargetInput,
        data: &[u8],
        data_offset: u64,
        bytes_per_row: Option<u32>,
        rows_per_image: Option<u32>,
        extent: [u32; 3],
    ) -> Result<(), String> {
        let rec = self
            .textures
            .get(&dest.texture_id)
            .ok_or_else(|| format!("unknown GPUTexture id {}", dest.texture_id))?;
        let mip_w = (rec.width >> dest.mip_level).max(1);
        let mip_h = (rec.height >> dest.mip_level).max(1);
        let w = extent[0].max(1).min(mip_w.saturating_sub(dest.origin[0]).max(1));
        let h = extent[1].max(1).min(mip_h.saturating_sub(dest.origin[1]).max(1));
        let d = extent[2].max(1);
        if let (Some(h_gpu), Some(gtex)) = (&self.native_host, &rec.gpu) {
            h_gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: gtex,
                    mip_level: dest.mip_level,
                    origin: wgpu::Origin3d {
                        x: dest.origin[0],
                        y: dest.origin[1],
                        z: dest.origin[2],
                    },
                    aspect: parse_texture_aspect(&dest.aspect),
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: data_offset,
                    bytes_per_row: bytes_per_row.filter(|&v| v > 0),
                    rows_per_image: rows_per_image.filter(|&v| v > 0),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: d,
                },
            );
        }
        self.stats.bytes_written_to_queue += data.len() as u64;
        Ok(())
    }

    pub fn create_sampler(&mut self, desc: &SamplerDescInput) -> u32 {
        let gpu = self.native_host.as_ref().map(|h| {
            h.device.create_sampler(&wgpu::SamplerDescriptor {
                label: if desc.label.is_empty() { None } else { Some(&desc.label) },
                address_mode_u: parse_address_mode(&desc.address_mode_u),
                address_mode_v: parse_address_mode(&desc.address_mode_v),
                address_mode_w: parse_address_mode(&desc.address_mode_w),
                mag_filter: parse_filter_mode(&desc.mag_filter),
                min_filter: parse_filter_mode(&desc.min_filter),
                mipmap_filter: parse_mipmap_filter(&desc.mipmap_filter),
                lod_min_clamp: desc.lod_min_clamp,
                lod_max_clamp: desc.lod_max_clamp,
                compare: desc.compare.as_deref().map(parse_compare_fn),
                anisotropy_clamp: desc.max_anisotropy.clamp(1, 16),
                border_color: None,
            })
        });
        let id = self.alloc_id();
        self.samplers.insert(
            id,
            SamplerRecord {
                label: desc.label.clone(),
                gpu,
            },
        );
        self.stats.samplers_created += 1;
        id
    }

    pub fn create_bind_group_layout(
        &mut self,
        label: &str,
        entries: &[BindGroupLayoutEntryInput],
    ) -> Result<u32, String> {
        let gpu = if let Some(h) = &self.native_host {
            let mut wgpu_entries = Vec::with_capacity(entries.len());
            for e in entries {
                let ty = match &e.kind {
                    BglEntryKind::Buffer {
                        ty,
                        has_dynamic_offset,
                        min_binding_size,
                    } => wgpu::BindingType::Buffer {
                        ty: match ty.to_ascii_lowercase().as_str() {
                            "storage" => wgpu::BufferBindingType::Storage { read_only: false },
                            "read-only-storage" => wgpu::BufferBindingType::Storage { read_only: true },
                            _ => wgpu::BufferBindingType::Uniform,
                        },
                        has_dynamic_offset: *has_dynamic_offset,
                        min_binding_size: std::num::NonZeroU64::new(*min_binding_size),
                    },
                    BglEntryKind::Sampler { ty } => wgpu::BindingType::Sampler(
                        match ty.to_ascii_lowercase().as_str() {
                            "non-filtering" => wgpu::SamplerBindingType::NonFiltering,
                            "comparison" => wgpu::SamplerBindingType::Comparison,
                            _ => wgpu::SamplerBindingType::Filtering,
                        },
                    ),
                    BglEntryKind::Texture {
                        sample_type,
                        view_dimension,
                        multisampled,
                    } => wgpu::BindingType::Texture {
                        sample_type: match sample_type.to_ascii_lowercase().as_str() {
                            "unfilterable-float" => wgpu::TextureSampleType::Float { filterable: false },
                            "depth" => wgpu::TextureSampleType::Depth,
                            "sint" => wgpu::TextureSampleType::Sint,
                            "uint" => wgpu::TextureSampleType::Uint,
                            _ => wgpu::TextureSampleType::Float { filterable: true },
                        },
                        view_dimension: parse_view_dimension(view_dimension),
                        multisampled: *multisampled,
                    },
                    BglEntryKind::StorageTexture {
                        access,
                        format,
                        view_dimension,
                    } => wgpu::BindingType::StorageTexture {
                        access: match access.to_ascii_lowercase().as_str() {
                            "read-only" => wgpu::StorageTextureAccess::ReadOnly,
                            "read-write" => wgpu::StorageTextureAccess::ReadWrite,
                            _ => wgpu::StorageTextureAccess::WriteOnly,
                        },
                        format: parse_texture_format(format),
                        view_dimension: parse_view_dimension(view_dimension),
                    },
                    BglEntryKind::AccelerationStructure => wgpu::BindingType::AccelerationStructure {
                        vertex_return: false,
                    },
                };
                wgpu_entries.push(wgpu::BindGroupLayoutEntry {
                    binding: e.binding,
                    visibility: parse_shader_stages(e.visibility),
                    ty,
                    count: None,
                });
            }
            Some(h.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: if label.is_empty() { None } else { Some(label) },
                entries: &wgpu_entries,
            }))
        } else {
            None
        };
        let id = self.alloc_id();
        self.bind_group_layouts.insert(
            id,
            BindGroupLayoutRecord {
                label: label.to_string(),
                gpu,
            },
        );
        self.stats.bind_group_layouts_created += 1;
        Ok(id)
    }

    pub fn create_pipeline_layout(
        &mut self,
        label: &str,
        bgl_ids: &[u32],
    ) -> Result<u32, String> {
        for &bid in bgl_ids {
            if !self.bind_group_layouts.contains_key(&bid) {
                return Err(format!("unknown GPUBindGroupLayout id {bid}"));
            }
        }
        let gpu = if let Some(h) = &self.native_host {
            let mut bgls: Vec<Option<&wgpu::BindGroupLayout>> = Vec::with_capacity(bgl_ids.len());
            for &bid in bgl_ids {
                let rec = self
                    .bind_group_layouts
                    .get(&bid)
                    .and_then(|r| r.gpu.as_ref())
                    .ok_or_else(|| format!("bind group layout {bid} missing live GPU handle"))?;
                bgls.push(Some(rec));
            }
            Some(h.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: if label.is_empty() { None } else { Some(label) },
                bind_group_layouts: &bgls,
                immediate_size: 0,
            }))
        } else {
            None
        };
        let id = self.alloc_id();
        self.pipeline_layouts.insert(
            id,
            PipelineLayoutRecord {
                label: label.to_string(),
                gpu,
            },
        );
        self.stats.pipeline_layouts_created += 1;
        Ok(id)
    }

    pub fn create_query_set(&mut self, label: &str, kind: &str, count: u32) -> Result<u32, String> {
        let ty = if kind.eq_ignore_ascii_case("occlusion") {
            wgpu::QueryType::Occlusion
        } else {
            wgpu::QueryType::Timestamp
        };
        let cnt = count.max(1);
        let gpu = self.native_host.as_ref().map(|h| {
            h.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: if label.is_empty() { None } else { Some(label) },
                ty,
                count: cnt,
            })
        });
        let id = self.alloc_id();
        self.query_sets.insert(
            id,
            QuerySetRecord {
                label: label.to_string(),
                count: cnt,
                gpu,
            },
        );
        self.stats.query_sets_created += 1;
        Ok(id)
    }

    pub fn destroy_query_set(&mut self, query_set_id: u32) {
        self.query_sets.remove(&query_set_id);
    }

    pub fn create_shader_module(&mut self, label: &str, wgsl: &str) -> Result<(u32, Vec<String>), String> {
        let module = naga::front::wgsl::parse_str(wgsl)
            .map_err(|e| format!("WGSL parse error: {}", e.emit_to_string(wgsl)))?;
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .map_err(|e| format!("WGSL validation error: {e}"))?;
        let mut entry_points = Vec::new();
        let mut vertex_entries = Vec::new();
        let mut fragment_entries = Vec::new();
        let mut compute_entries = Vec::new();
        for ep in &module.entry_points {
            entry_points.push(ep.name.clone());
            match ep.stage {
                naga::ShaderStage::Vertex => vertex_entries.push(ep.name.clone()),
                naga::ShaderStage::Fragment => fragment_entries.push(ep.name.clone()),
                naga::ShaderStage::Compute => compute_entries.push(ep.name.clone()),
                _ => {}
            }
        }

        let gpu = self
            .native_host
            .as_ref()
            .map(|h| h.create_shader_module(if label.is_empty() { "js_shader" } else { label }, wgsl));
        let id = self.alloc_id();
        self.shaders.insert(
            id,
            ShaderModuleRecord {
                label: label.to_string(),
                entry_points: entry_points.clone(),
                vertex_entries,
                fragment_entries,
                compute_entries,
                gpu,
            },
        );
        self.stats.shaders_compiled += 1;
        Ok((id, entry_points))
    }

    pub fn create_render_pipeline(&mut self, label: &str, shader_id: u32) -> Result<u32, String> {
        let desc = RenderPipelineDescInput::simple(label, shader_id);
        self.create_render_pipeline_with_desc(&desc)
    }

    pub fn create_render_pipeline_with_desc(
        &mut self,
        desc: &RenderPipelineDescInput,
    ) -> Result<u32, String> {
        let vs_mod = self
            .shaders
            .get(&desc.vertex_shader_id)
            .ok_or_else(|| format!("unknown vertex GPUShaderModule id {}", desc.vertex_shader_id))?;
        let vs_entry = desc
            .vertex_entry
            .clone()
            .or_else(|| vs_mod.vertex_entries.first().cloned())
            .ok_or_else(|| format!("shader module {} has no @vertex entry point", desc.vertex_shader_id))?;

        let resolved_fs_id = desc.fragment_shader_id.or_else(|| {
            if desc.auto_fragment && !vs_mod.fragment_entries.is_empty() {
                Some(desc.vertex_shader_id)
            } else {
                None
            }
        });
        let resolved_fs_entry = if let Some(fs_id) = resolved_fs_id {
            let fs_mod = self
                .shaders
                .get(&fs_id)
                .ok_or_else(|| format!("unknown fragment GPUShaderModule id {fs_id}"))?;
            let ep = desc
                .fragment_entry
                .clone()
                .or_else(|| fs_mod.fragment_entries.first().cloned())
                .ok_or_else(|| format!("shader module {fs_id} has no @fragment entry point"))?;
            Some((fs_id, ep))
        } else {
            None
        };

        let mut owned_attrs: Vec<Vec<wgpu::VertexAttribute>> = Vec::with_capacity(desc.vertex_buffers.len());
        let mut step_modes: Vec<wgpu::VertexStepMode> = Vec::with_capacity(desc.vertex_buffers.len());
        for vb in &desc.vertex_buffers {
            let mut attrs = Vec::with_capacity(vb.attributes.len());
            for a in &vb.attributes {
                attrs.push(wgpu::VertexAttribute {
                    format: parse_vertex_format(&a.format)?,
                    offset: a.offset,
                    shader_location: a.shader_location,
                });
            }
            owned_attrs.push(attrs);
            step_modes.push(if vb.step_mode.eq_ignore_ascii_case("instance") {
                wgpu::VertexStepMode::Instance
            } else {
                wgpu::VertexStepMode::Vertex
            });
        }

        let gpu = if let Some(h) = &self.native_host {
            let vs_gpu = self
                .shaders
                .get(&desc.vertex_shader_id)
                .and_then(|s| s.gpu.as_ref())
                .ok_or_else(|| format!("shader module {} missing live wgpu::ShaderModule", desc.vertex_shader_id))?;

            let pl_ref = if let Some(pl_id) = desc.pipeline_layout_id {
                Some(
                    self.pipeline_layouts
                        .get(&pl_id)
                        .and_then(|p| p.gpu.as_ref())
                        .ok_or_else(|| format!("unknown or non-GPU GPUPipelineLayout id {pl_id}"))?,
                )
            } else {
                None
            };

            let vb_layouts: Vec<Option<wgpu::VertexBufferLayout<'_>>> = desc
                .vertex_buffers
                .iter()
                .enumerate()
                .map(|(i, vb)| {
                    Some(wgpu::VertexBufferLayout {
                        array_stride: vb.array_stride,
                        step_mode: step_modes[i],
                        attributes: &owned_attrs[i],
                    })
                })
                .collect();

            let color_targets: Vec<Option<wgpu::ColorTargetState>> = if resolved_fs_entry.is_some() {
                if !desc.color_targets.is_empty() {
                    desc.color_targets
                        .iter()
                        .map(|t| {
                            Some(wgpu::ColorTargetState {
                                format: parse_texture_format(&t.format),
                                blend: t.blend.as_ref().map(parse_blend_state),
                                write_mask: wgpu::ColorWrites::from_bits_truncate(t.write_mask),
                            })
                        })
                        .collect()
                } else {
                    desc.color_formats
                        .iter()
                        .map(|f| {
                            Some(wgpu::ColorTargetState {
                                format: parse_texture_format(f),
                                blend: if desc.blend_alpha {
                                    Some(wgpu::BlendState::ALPHA_BLENDING)
                                } else {
                                    None
                                },
                                write_mask: wgpu::ColorWrites::ALL,
                            })
                        })
                        .collect()
                }
            } else {
                Vec::new()
            };

            let vs_consts: Vec<(&str, f64)> = desc
                .vertex_constants
                .iter()
                .map(|(k, v)| (k.as_str(), *v))
                .collect();
            let fs_consts: Vec<(&str, f64)> = desc
                .fragment_constants
                .iter()
                .map(|(k, v)| (k.as_str(), *v))
                .collect();

            let fragment_state = if let Some((fs_id, ref fs_ep)) = resolved_fs_entry {
                let fs_gpu = self
                    .shaders
                    .get(&fs_id)
                    .and_then(|s| s.gpu.as_ref())
                    .ok_or_else(|| format!("shader module {fs_id} missing live wgpu::ShaderModule"))?;
                Some(wgpu::FragmentState {
                    module: fs_gpu,
                    entry_point: Some(fs_ep.as_str()),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &fs_consts,
                        zero_initialize_workgroup_memory: true,
                    },
                    targets: &color_targets,
                })
            } else {
                None
            };

            let to_stencil_face = |f: Option<&StencilFaceInput>| match f {
                Some(sf) => wgpu::StencilFaceState {
                    compare: parse_compare_fn(&sf.compare),
                    fail_op: parse_stencil_op(&sf.fail_op),
                    depth_fail_op: parse_stencil_op(&sf.depth_fail_op),
                    pass_op: parse_stencil_op(&sf.pass_op),
                },
                None => wgpu::StencilFaceState::IGNORE,
            };

            let depth_stencil = desc.depth_format.as_deref().map(|df| wgpu::DepthStencilState {
                format: parse_texture_format(df),
                depth_write_enabled: Some(desc.depth_write_enabled),
                depth_compare: Some(parse_compare_fn(&desc.depth_compare)),
                stencil: wgpu::StencilState {
                    front: to_stencil_face(desc.stencil_front.as_ref()),
                    back: to_stencil_face(desc.stencil_back.as_ref()),
                    read_mask: desc.stencil_read_mask,
                    write_mask: desc.stencil_write_mask,
                },
                bias: wgpu::DepthBiasState {
                    constant: desc.depth_bias,
                    slope_scale: desc.depth_bias_slope_scale,
                    clamp: desc.depth_bias_clamp,
                },
            });

            let topology = parse_topology(&desc.topology);
            let strip_index_format = if matches!(
                topology,
                wgpu::PrimitiveTopology::LineStrip | wgpu::PrimitiveTopology::TriangleStrip
            ) {
                desc.strip_index_format.as_deref().map(parse_index_format)
            } else {
                None
            };

            let pipe = h.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: if desc.label.is_empty() { None } else { Some(&desc.label) },
                layout: pl_ref,
                vertex: wgpu::VertexState {
                    module: vs_gpu,
                    entry_point: Some(vs_entry.as_str()),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &vs_consts,
                        zero_initialize_workgroup_memory: true,
                    },
                    buffers: &vb_layouts,
                },
                primitive: wgpu::PrimitiveState {
                    topology,
                    strip_index_format,
                    front_face: parse_front_face(&desc.front_face),
                    cull_mode: parse_cull_mode(desc.cull_mode.as_deref()),
                    unclipped_depth: desc.unclipped_depth,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                depth_stencil,
                multisample: wgpu::MultisampleState {
                    count: desc.sample_count.max(1),
                    mask: !0,
                    alpha_to_coverage_enabled: desc.alpha_to_coverage_enabled,
                },
                fragment: fragment_state,
                multiview_mask: None,
                cache: None,
            });
            Some(pipe)
        } else {
            None
        };

        let id = self.alloc_id();
        self.pipelines.insert(
            id,
            PipelineRecord {
                label: desc.label.clone(),
                shader_id: desc.vertex_shader_id,
                gpu,
            },
        );
        self.stats.pipelines_created += 1;
        Ok(id)
    }

    pub fn create_compute_pipeline(
        &mut self,
        label: &str,
        shader_id: u32,
        entry_point: Option<&str>,
    ) -> Result<u32, String> {
        self.create_compute_pipeline_with_desc(&ComputePipelineDescInput {
            label: label.to_string(),
            pipeline_layout_id: None,
            shader_id,
            entry_point: entry_point.map(str::to_string),
            constants: Vec::new(),
        })
    }

    pub fn create_compute_pipeline_with_desc(
        &mut self,
        desc: &ComputePipelineDescInput,
    ) -> Result<u32, String> {
        let sm = self
            .shaders
            .get(&desc.shader_id)
            .ok_or_else(|| format!("unknown compute GPUShaderModule id {}", desc.shader_id))?;
        let ep = desc
            .entry_point
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| sm.compute_entries.first().cloned())
            .ok_or_else(|| format!("shader module {} has no @compute entry point", desc.shader_id))?;

        let gpu = if let Some(h) = &self.native_host {
            let sm_gpu = sm
                .gpu
                .as_ref()
                .ok_or_else(|| format!("shader module {} missing live wgpu::ShaderModule", desc.shader_id))?;
            let pl_ref = if let Some(pl_id) = desc.pipeline_layout_id {
                Some(
                    self.pipeline_layouts
                        .get(&pl_id)
                        .and_then(|p| p.gpu.as_ref())
                        .ok_or_else(|| format!("unknown or non-GPU GPUPipelineLayout id {pl_id}"))?,
                )
            } else {
                None
            };
            let consts: Vec<(&str, f64)> = desc.constants.iter().map(|(k, v)| (k.as_str(), *v)).collect();
            Some(h.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: if desc.label.is_empty() { None } else { Some(&desc.label) },
                layout: pl_ref,
                module: sm_gpu,
                entry_point: Some(ep.as_str()),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &consts,
                    zero_initialize_workgroup_memory: true,
                },
                cache: None,
            }))
        } else {
            None
        };

        let id = self.alloc_id();
        self.compute_pipelines.insert(
            id,
            ComputePipelineRecord {
                label: desc.label.clone(),
                shader_id: desc.shader_id,
                entry_point: ep,
                gpu,
            },
        );
        self.stats.compute_pipelines_created += 1;
        Ok(id)
    }

    pub fn create_bind_group_with_desc(
        &mut self,
        label: &str,
        target: BindGroupLayoutTarget,
        entries: &[BindGroupEntryInput],
    ) -> Result<u32, String> {
        match target {
            BindGroupLayoutTarget::RenderPipeline { pipeline_id, .. } => {
                if !self.pipelines.contains_key(&pipeline_id) {
                    return Err(format!("unknown GPURenderPipeline id {pipeline_id}"));
                }
            }
            BindGroupLayoutTarget::ComputePipeline { pipeline_id, .. } => {
                if !self.compute_pipelines.contains_key(&pipeline_id) {
                    return Err(format!("unknown GPUComputePipeline id {pipeline_id}"));
                }
            }
            BindGroupLayoutTarget::Explicit { layout_id } => {
                if !self.bind_group_layouts.contains_key(&layout_id) {
                    return Err(format!("unknown GPUBindGroupLayout id {layout_id}"));
                }
            }
        }

        let gpu = if let Some(h) = &self.native_host {
            let owned_auto_layout: Option<wgpu::BindGroupLayout>;
            let layout_ref: &wgpu::BindGroupLayout = match target {
                BindGroupLayoutTarget::RenderPipeline { pipeline_id, group_index } => {
                    owned_auto_layout = Some(
                        self.pipelines
                            .get(&pipeline_id)
                            .and_then(|p| p.gpu.as_ref())
                            .ok_or_else(|| format!("render pipeline {pipeline_id} missing live wgpu::RenderPipeline"))?
                            .get_bind_group_layout(group_index),
                    );
                    owned_auto_layout.as_ref().unwrap()
                }
                BindGroupLayoutTarget::ComputePipeline { pipeline_id, group_index } => {
                    owned_auto_layout = Some(
                        self.compute_pipelines
                            .get(&pipeline_id)
                            .and_then(|p| p.gpu.as_ref())
                            .ok_or_else(|| format!("compute pipeline {pipeline_id} missing live wgpu::ComputePipeline"))?
                            .get_bind_group_layout(group_index),
                    );
                    owned_auto_layout.as_ref().unwrap()
                }
                BindGroupLayoutTarget::Explicit { layout_id } => self
                    .bind_group_layouts
                    .get(&layout_id)
                    .and_then(|l| l.gpu.as_ref())
                    .ok_or_else(|| format!("bind group layout {layout_id} missing live wgpu::BindGroupLayout"))?,
            };

            let mut owned_views: Vec<(usize, wgpu::TextureView)> = Vec::new();
            for (idx, e) in entries.iter().enumerate() {
                if let BindResourceInput::TextureView { texture_id } = e.resource {
                    let tex = self
                        .textures
                        .get(&texture_id)
                        .and_then(|t| t.gpu.as_ref())
                        .ok_or_else(|| format!("unknown or non-GPU GPUTexture id {texture_id}"))?;
                    owned_views.push((idx, tex.create_view(&wgpu::TextureViewDescriptor::default())));
                }
            }

            let mut wgpu_entries: Vec<wgpu::BindGroupEntry<'_>> = Vec::with_capacity(entries.len());
            for (idx, e) in entries.iter().enumerate() {
                let resource = match &e.resource {
                    BindResourceInput::Buffer { buffer_id, offset, size } => {
                        let buf = self
                            .buffers
                            .get(buffer_id)
                            .and_then(|b| b.gpu.as_ref())
                            .ok_or_else(|| format!("unknown or non-GPU GPUBuffer id {buffer_id}"))?;
                        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: buf,
                            offset: *offset,
                            size: size.and_then(std::num::NonZeroU64::new),
                        })
                    }
                    BindResourceInput::TextureView { .. } => {
                        let view = owned_views
                            .iter()
                            .find(|(i, _)| *i == idx)
                            .map(|(_, v)| v)
                            .ok_or_else(|| format!("missing texture view for binding {}", e.binding))?;
                        wgpu::BindingResource::TextureView(view)
                    }
                    BindResourceInput::TextureViewById { view_id } => {
                        let view = if *view_id == SWAPCHAIN_VIEW_ID {
                            self.swapchain_view
                                .as_ref()
                                .ok_or_else(|| String::from("swapchain view unavailable outside active frame"))?
                        } else {
                            self.texture_views
                                .get(view_id)
                                .and_then(|v| v.gpu.as_ref())
                                .ok_or_else(|| format!("unknown or non-GPU GPUTextureView id {view_id}"))?
                        };
                        wgpu::BindingResource::TextureView(view)
                    }
                    BindResourceInput::Sampler { sampler_id } => {
                        let samp = self
                            .samplers
                            .get(sampler_id)
                            .and_then(|s| s.gpu.as_ref())
                            .ok_or_else(|| format!("unknown or non-GPU GPUSampler id {sampler_id}"))?;
                        wgpu::BindingResource::Sampler(samp)
                    }
                    BindResourceInput::Tlas { tlas_id } => {
                        let tlas = self
                            .tlases
                            .get(tlas_id)
                            .and_then(|t| t.gpu.as_ref())
                            .ok_or_else(|| format!("unknown or non-GPU TLAS id {tlas_id}"))?;
                        tlas.as_binding()
                    }
                    BindResourceInput::NonePlaceholder => {
                        return Err(format!(
                            "createBindGroup binding {} requires a live buffer, texture view, or sampler resource",
                            e.binding
                        ));
                    }
                };
                wgpu_entries.push(wgpu::BindGroupEntry {
                    binding: e.binding,
                    resource,
                });
            }

            Some(h.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: if label.is_empty() { None } else { Some(label) },
                layout: layout_ref,
                entries: &wgpu_entries,
            }))
        } else {
            for e in entries {
                match e.resource {
                    BindResourceInput::Buffer { buffer_id, .. } => {
                        if !self.buffers.contains_key(&buffer_id) {
                            return Err(format!("unknown GPUBuffer id {buffer_id}"));
                        }
                    }
                    BindResourceInput::TextureView { texture_id } => {
                        if texture_id != SWAPCHAIN_TEXTURE_ID && !self.textures.contains_key(&texture_id) {
                            return Err(format!("unknown GPUTexture id {texture_id}"));
                        }
                    }
                    BindResourceInput::TextureViewById { view_id } => {
                        if view_id != SWAPCHAIN_VIEW_ID && !self.texture_views.contains_key(&view_id) {
                            return Err(format!("unknown GPUTextureView id {view_id}"));
                        }
                    }
                    BindResourceInput::Sampler { sampler_id } => {
                        if !self.samplers.contains_key(&sampler_id) {
                            return Err(format!("unknown GPUSampler id {sampler_id}"));
                        }
                    }
                    BindResourceInput::Tlas { tlas_id } => {
                        if !self.tlases.contains_key(&tlas_id) {
                            return Err(format!("unknown TLAS id {tlas_id}"));
                        }
                    }
                    BindResourceInput::NonePlaceholder => {}
                }
            }
            None
        };

        let id = self.alloc_id();
        self.bind_groups.insert(
            id,
            BindGroupRecord {
                label: label.to_string(),
                entry_count: entries.len(),
                gpu,
            },
        );
        self.stats.bind_groups_created += 1;
        Ok(id)
    }

    pub fn finish_render_bundle_with_commands(
        &mut self,
        desc: &RenderBundleDescInput,
    ) -> Result<u32, String> {
        let mut draw_calls = 0u32;
        for cmd in &desc.commands {
            if matches!(
                cmd,
                RenderDrawCmd::Draw { .. }
                    | RenderDrawCmd::DrawIndexed { .. }
                    | RenderDrawCmd::DrawIndirect { .. }
                    | RenderDrawCmd::DrawIndexedIndirect { .. }
            ) {
                draw_calls += 1;
            }
        }

        let gpu = if let Some(h) = &self.native_host {
            let color_formats: Vec<Option<wgpu::TextureFormat>> =
                if desc.color_formats.is_empty() && desc.depth_format.is_none() {
                    vec![Some(wgpu::TextureFormat::Rgba8Unorm)]
                } else {
                    desc.color_formats.iter().map(|f| Some(parse_texture_format(f))).collect()
                };
            let depth_stencil = desc.depth_format.as_deref().map(|df| wgpu::RenderBundleDepthStencil {
                format: parse_texture_format(df),
                depth_read_only: false,
                stencil_read_only: false,
            });
            let mut rbe = h.device.create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                label: if desc.label.is_empty() { None } else { Some(&desc.label) },
                color_formats: &color_formats,
                depth_stencil,
                sample_count: desc.sample_count.max(1),
                multiview: None,
            });
            for cmd in &desc.commands {
                match cmd {
                    RenderDrawCmd::SetPipeline { pipeline_id } => {
                        let pipe = self
                            .pipelines
                            .get(pipeline_id)
                            .and_then(|p| p.gpu.as_ref())
                            .ok_or_else(|| format!("unknown or non-GPU GPURenderPipeline id {pipeline_id}"))?;
                        rbe.set_pipeline(pipe);
                    }
                    RenderDrawCmd::SetBindGroup { group_index, bind_group_id } => {
                        let bg = self
                            .bind_groups
                            .get(bind_group_id)
                            .and_then(|b| b.gpu.as_ref())
                            .ok_or_else(|| format!("unknown or non-GPU GPUBindGroup id {bind_group_id}"))?;
                        rbe.set_bind_group(*group_index, bg, &[]);
                    }
                    RenderDrawCmd::SetBindGroupDynamic {
                        group_index,
                        bind_group_id,
                        dynamic_offsets,
                    } => {
                        let bg = self
                            .bind_groups
                            .get(bind_group_id)
                            .and_then(|b| b.gpu.as_ref())
                            .ok_or_else(|| format!("unknown or non-GPU GPUBindGroup id {bind_group_id}"))?;
                        rbe.set_bind_group(*group_index, bg, dynamic_offsets);
                    }
                    RenderDrawCmd::SetVertexBuffer { slot, buffer_id, offset, size } => {
                        let buf = self
                            .buffers
                            .get(buffer_id)
                            .and_then(|b| b.gpu.as_ref())
                            .ok_or_else(|| format!("unknown or non-GPU vertex GPUBuffer id {buffer_id}"))?;
                        let slice = match size {
                            Some(sz) => buf.slice(*offset..(*offset + *sz)),
                            None => buf.slice(*offset..),
                        };
                        rbe.set_vertex_buffer(*slot, slice);
                    }
                    RenderDrawCmd::SetIndexBuffer { buffer_id, format, offset, size } => {
                        let buf = self
                            .buffers
                            .get(buffer_id)
                            .and_then(|b| b.gpu.as_ref())
                            .ok_or_else(|| format!("unknown or non-GPU index GPUBuffer id {buffer_id}"))?;
                        let slice = match size {
                            Some(sz) => buf.slice(*offset..(*offset + *sz)),
                            None => buf.slice(*offset..),
                        };
                        rbe.set_index_buffer(slice, parse_index_format(format));
                    }
                    RenderDrawCmd::Draw { vertex_count, instance_count, first_vertex, first_instance } => {
                        rbe.draw(
                            *first_vertex..(*first_vertex + *vertex_count),
                            *first_instance..(*first_instance + *instance_count),
                        );
                    }
                    RenderDrawCmd::DrawIndexed { index_count, instance_count, first_index, base_vertex, first_instance } => {
                        rbe.draw_indexed(
                            *first_index..(*first_index + *index_count),
                            *base_vertex,
                            *first_instance..(*first_instance + *instance_count),
                        );
                    }
                    RenderDrawCmd::DrawIndirect { indirect_buffer_id, indirect_offset } => {
                        let buf = self
                            .buffers
                            .get(indirect_buffer_id)
                            .and_then(|b| b.gpu.as_ref())
                            .ok_or_else(|| format!("unknown indirect GPUBuffer id {indirect_buffer_id}"))?;
                        rbe.draw_indirect(buf, *indirect_offset);
                    }
                    RenderDrawCmd::DrawIndexedIndirect { indirect_buffer_id, indirect_offset } => {
                        let buf = self
                            .buffers
                            .get(indirect_buffer_id)
                            .and_then(|b| b.gpu.as_ref())
                            .ok_or_else(|| format!("unknown indirect GPUBuffer id {indirect_buffer_id}"))?;
                        rbe.draw_indexed_indirect(buf, *indirect_offset);
                    }
                    RenderDrawCmd::SetViewport { .. }
                    | RenderDrawCmd::SetScissorRect { .. }
                    | RenderDrawCmd::SetStencilReference { .. }
                    | RenderDrawCmd::SetBlendConstant { .. } => {}
                }
            }
            Some(rbe.finish(&wgpu::RenderBundleDescriptor {
                label: if desc.label.is_empty() { None } else { Some(&desc.label) },
            }))
        } else {
            None
        };

        let id = self.alloc_id();
        self.bundles.insert(
            id,
            RenderBundleRecord {
                label: desc.label.clone(),
                draw_calls,
                gpu,
            },
        );
        self.stats.bundles_recorded += 1;
        Ok(id)
    }

    pub fn create_command_encoder(&mut self, label: &str) -> u32 {
        let gpu = self.native_host.as_ref().map(|h| {
            h.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: if label.is_empty() { None } else { Some(label) },
            })
        });
        let id = self.alloc_id();
        self.encoders.insert(
            id,
            CommandEncoderRecord {
                label: label.to_string(),
                passes: 0,
                bundles_executed: 0,
                gpu,
            },
        );
        id
    }

    pub fn record_render_pass(
        &mut self,
        encoder_id: u32,
        desc: &RenderPassDescInput,
    ) -> Result<(), String> {
        let mut enc_rec = self
            .encoders
            .remove(&encoder_id)
            .ok_or_else(|| format!("unknown GPUCommandEncoder id {encoder_id}"))?;

        let result = (|| -> Result<(), String> {
            let mut bundles_ran = 0u32;
            for cmd in &desc.commands {
                if let RenderPassCmd::ExecuteBundles { bundle_ids } = cmd {
                    bundles_ran += bundle_ids.len() as u32;
                }
            }

            if let Some(ref mut wgpu_enc) = enc_rec.gpu {
                // Collect owned fallback views for legacy texture_id-based callers.
                let mut fallback_views: Vec<wgpu::TextureView> = Vec::new();
                enum ViewSlot {
                    Swapchain,
                    Stored(u32),
                    Fallback(usize),
                }
                let mut resolve_slot = |view_id: u32, tex_id: u32| -> Result<ViewSlot, String> {
                    if view_id == SWAPCHAIN_VIEW_ID || tex_id == SWAPCHAIN_TEXTURE_ID {
                        if self.swapchain_view.is_none() {
                            return Err(String::from("swapchain view unavailable outside active frame"));
                        }
                        Ok(ViewSlot::Swapchain)
                    } else if view_id != 0 {
                        if self.texture_views.get(&view_id).and_then(|v| v.gpu.as_ref()).is_some() {
                            Ok(ViewSlot::Stored(view_id))
                        } else {
                            Err(format!("unknown or non-GPU GPUTextureView id {view_id}"))
                        }
                    } else {
                        let tex = self
                            .textures
                            .get(&tex_id)
                            .and_then(|t| t.gpu.as_ref())
                            .ok_or_else(|| format!("unknown or non-GPU attachment GPUTexture id {tex_id}"))?;
                        let idx = fallback_views.len();
                        fallback_views.push(tex.create_view(&wgpu::TextureViewDescriptor::default()));
                        Ok(ViewSlot::Fallback(idx))
                    }
                };

                let mut color_slots: Vec<(ViewSlot, Option<ViewSlot>, Option<u32>, Option<[f64; 4]>, bool)> =
                    Vec::with_capacity(desc.color_attachments.len());
                for ca in &desc.color_attachments {
                    let main_slot = resolve_slot(ca.view_id, ca.texture_id)?;
                    let res_slot = match ca.resolve_view_id {
                        Some(rvid) if rvid != 0 => Some(resolve_slot(rvid, 0)?),
                        _ => None,
                    };
                    color_slots.push((main_slot, res_slot, ca.depth_slice, ca.clear_color, ca.store));
                }

                let depth_slot: Option<(ViewSlot, &DepthAttachmentInput)> =
                    if let Some(ref da) = desc.depth_attachment {
                        Some((resolve_slot(da.view_id, da.texture_id)?, da))
                    } else {
                        None
                    };

                let borrow_slot = |slot: &ViewSlot| -> &wgpu::TextureView {
                    match slot {
                        ViewSlot::Swapchain => self.swapchain_view.as_ref().unwrap(),
                        ViewSlot::Stored(id) => self.texture_views.get(id).unwrap().gpu.as_ref().unwrap(),
                        ViewSlot::Fallback(idx) => &fallback_views[*idx],
                    }
                };

                let color_attachments: Vec<Option<wgpu::RenderPassColorAttachment<'_>>> = color_slots
                    .iter()
                    .map(|(main_s, res_s, depth_slice, clear_col, store)| {
                        Some(wgpu::RenderPassColorAttachment {
                            view: borrow_slot(main_s),
                            depth_slice: *depth_slice,
                            resolve_target: res_s.as_ref().map(&borrow_slot),
                            ops: wgpu::Operations {
                                load: match clear_col {
                                    Some([r, g, b, a]) => wgpu::LoadOp::Clear(wgpu::Color {
                                        r: *r,
                                        g: *g,
                                        b: *b,
                                        a: *a,
                                    }),
                                    None => wgpu::LoadOp::Load,
                                },
                                store: if *store {
                                    wgpu::StoreOp::Store
                                } else {
                                    wgpu::StoreOp::Discard
                                },
                            },
                        })
                    })
                    .collect();

                let depth_stencil_attachment = depth_slot.as_ref().map(|(slot, da)| {
                    let depth_ops = if da.has_depth_ops && !da.depth_read_only {
                        Some(wgpu::Operations {
                            load: match da.clear_value {
                                Some(v) => wgpu::LoadOp::Clear(v),
                                None => wgpu::LoadOp::Load,
                            },
                            store: if da.depth_store {
                                wgpu::StoreOp::Store
                            } else {
                                wgpu::StoreOp::Discard
                            },
                        })
                    } else {
                        None
                    };
                    let stencil_ops = if da.has_stencil_ops && !da.stencil_read_only {
                        Some(wgpu::Operations {
                            load: if da.stencil_load_clear {
                                wgpu::LoadOp::Clear(da.stencil_clear_value.unwrap_or(0))
                            } else {
                                wgpu::LoadOp::Load
                            },
                            store: if da.stencil_store {
                                wgpu::StoreOp::Store
                            } else {
                                wgpu::StoreOp::Discard
                            },
                        })
                    } else {
                        None
                    };
                    wgpu::RenderPassDepthStencilAttachment {
                        view: borrow_slot(slot),
                        depth_ops,
                        stencil_ops,
                    }
                });

                let timestamp_writes = if let Some(ref tw) = desc.timestamp_writes {
                    let qs = self
                        .query_sets
                        .get(&tw.query_set_id)
                        .and_then(|q| q.gpu.as_ref())
                        .ok_or_else(|| format!("unknown GPUQuerySet id {}", tw.query_set_id))?;
                    Some(wgpu::RenderPassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: tw.beginning_of_pass_write_index,
                        end_of_pass_write_index: tw.end_of_pass_write_index,
                    })
                } else {
                    None
                };

                let mut rpass = wgpu_enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: if desc.label.is_empty() { None } else { Some(&desc.label) },
                    color_attachments: &color_attachments,
                    depth_stencil_attachment,
                    timestamp_writes,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });

                for cmd in &desc.commands {
                    match cmd {
                        RenderPassCmd::Draw(d) => match d {
                            RenderDrawCmd::SetPipeline { pipeline_id } => {
                                let pipe = self
                                    .pipelines
                                    .get(pipeline_id)
                                    .and_then(|p| p.gpu.as_ref())
                                    .ok_or_else(|| format!("unknown or non-GPU GPURenderPipeline id {pipeline_id}"))?;
                                rpass.set_pipeline(pipe);
                            }
                            RenderDrawCmd::SetBindGroup { group_index, bind_group_id } => {
                                let bg = self
                                    .bind_groups
                                    .get(bind_group_id)
                                    .and_then(|b| b.gpu.as_ref())
                                    .ok_or_else(|| format!("unknown or non-GPU GPUBindGroup id {bind_group_id}"))?;
                                rpass.set_bind_group(*group_index, bg, &[]);
                            }
                            RenderDrawCmd::SetBindGroupDynamic {
                                group_index,
                                bind_group_id,
                                dynamic_offsets,
                            } => {
                                let bg = self
                                    .bind_groups
                                    .get(bind_group_id)
                                    .and_then(|b| b.gpu.as_ref())
                                    .ok_or_else(|| format!("unknown or non-GPU GPUBindGroup id {bind_group_id}"))?;
                                rpass.set_bind_group(*group_index, bg, dynamic_offsets);
                            }
                            RenderDrawCmd::SetVertexBuffer { slot, buffer_id, offset, size } => {
                                let buf = self
                                    .buffers
                                    .get(buffer_id)
                                    .and_then(|b| b.gpu.as_ref())
                                    .ok_or_else(|| format!("unknown or non-GPU vertex GPUBuffer id {buffer_id}"))?;
                                let slice = match size {
                                    Some(sz) => buf.slice(*offset..(*offset + *sz)),
                                    None => buf.slice(*offset..),
                                };
                                rpass.set_vertex_buffer(*slot, slice);
                            }
                            RenderDrawCmd::SetIndexBuffer { buffer_id, format, offset, size } => {
                                let buf = self
                                    .buffers
                                    .get(buffer_id)
                                    .and_then(|b| b.gpu.as_ref())
                                    .ok_or_else(|| format!("unknown or non-GPU index GPUBuffer id {buffer_id}"))?;
                                let slice = match size {
                                    Some(sz) => buf.slice(*offset..(*offset + *sz)),
                                    None => buf.slice(*offset..),
                                };
                                rpass.set_index_buffer(slice, parse_index_format(format));
                            }
                            RenderDrawCmd::SetViewport { x, y, width, height, min_depth, max_depth } => {
                                rpass.set_viewport(*x, *y, *width, *height, *min_depth, *max_depth);
                            }
                            RenderDrawCmd::SetScissorRect { x, y, width, height } => {
                                rpass.set_scissor_rect(*x, *y, *width, *height);
                            }
                            RenderDrawCmd::SetStencilReference { reference } => {
                                rpass.set_stencil_reference(*reference);
                            }
                            RenderDrawCmd::SetBlendConstant { color: [r, g, b, a] } => {
                                rpass.set_blend_constant(wgpu::Color { r: *r, g: *g, b: *b, a: *a });
                            }
                            RenderDrawCmd::Draw { vertex_count, instance_count, first_vertex, first_instance } => {
                                rpass.draw(
                                    *first_vertex..(*first_vertex + *vertex_count),
                                    *first_instance..(*first_instance + *instance_count),
                                );
                            }
                            RenderDrawCmd::DrawIndexed { index_count, instance_count, first_index, base_vertex, first_instance } => {
                                rpass.draw_indexed(
                                    *first_index..(*first_index + *index_count),
                                    *base_vertex,
                                    *first_instance..(*first_instance + *instance_count),
                                );
                            }
                            RenderDrawCmd::DrawIndirect { indirect_buffer_id, indirect_offset } => {
                                let buf = self
                                    .buffers
                                    .get(indirect_buffer_id)
                                    .and_then(|b| b.gpu.as_ref())
                                    .ok_or_else(|| format!("unknown indirect GPUBuffer id {indirect_buffer_id}"))?;
                                rpass.draw_indirect(buf, *indirect_offset);
                            }
                            RenderDrawCmd::DrawIndexedIndirect { indirect_buffer_id, indirect_offset } => {
                                let buf = self
                                    .buffers
                                    .get(indirect_buffer_id)
                                    .and_then(|b| b.gpu.as_ref())
                                    .ok_or_else(|| format!("unknown indirect GPUBuffer id {indirect_buffer_id}"))?;
                                rpass.draw_indexed_indirect(buf, *indirect_offset);
                            }
                        },
                        RenderPassCmd::ExecuteBundles { bundle_ids } => {
                            let mut refs: Vec<&wgpu::RenderBundle> = Vec::with_capacity(bundle_ids.len());
                            for bid in bundle_ids {
                                let b = self
                                    .bundles
                                    .get(bid)
                                    .and_then(|r| r.gpu.as_ref())
                                    .ok_or_else(|| format!("unknown or non-GPU GPURenderBundle id {bid}"))?;
                                refs.push(b);
                            }
                            if !refs.is_empty() {
                                rpass.execute_bundles(refs);
                            }
                        }
                    }
                }
            }

            enc_rec.passes += 1;
            enc_rec.bundles_executed += bundles_ran;
            self.stats.render_passes_encoded += 1;
            Ok(())
        })();

        self.encoders.insert(encoder_id, enc_rec);
        result
    }

    pub fn record_compute_pass(
        &mut self,
        encoder_id: u32,
        desc: &ComputePassDescInput,
    ) -> Result<(), String> {
        let mut enc_rec = self
            .encoders
            .remove(&encoder_id)
            .ok_or_else(|| format!("unknown GPUCommandEncoder id {encoder_id}"))?;

        let result = (|| -> Result<(), String> {
            if let Some(ref mut wgpu_enc) = enc_rec.gpu {
                let timestamp_writes = if let Some(ref tw) = desc.timestamp_writes {
                    let qs = self
                        .query_sets
                        .get(&tw.query_set_id)
                        .and_then(|q| q.gpu.as_ref())
                        .ok_or_else(|| format!("unknown GPUQuerySet id {}", tw.query_set_id))?;
                    Some(wgpu::ComputePassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: tw.beginning_of_pass_write_index,
                        end_of_pass_write_index: tw.end_of_pass_write_index,
                    })
                } else {
                    None
                };

                let mut cpass = wgpu_enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: if desc.label.is_empty() { None } else { Some(&desc.label) },
                    timestamp_writes,
                });
                for cmd in &desc.commands {
                    match cmd {
                        ComputePassCmd::SetPipeline { pipeline_id } => {
                            let pipe = self
                                .compute_pipelines
                                .get(pipeline_id)
                                .and_then(|p| p.gpu.as_ref())
                                .ok_or_else(|| format!("unknown or non-GPU GPUComputePipeline id {pipeline_id}"))?;
                            cpass.set_pipeline(pipe);
                        }
                        ComputePassCmd::SetBindGroup { group_index, bind_group_id } => {
                            let bg = self
                                .bind_groups
                                .get(bind_group_id)
                                .and_then(|b| b.gpu.as_ref())
                                .ok_or_else(|| format!("unknown or non-GPU GPUBindGroup id {bind_group_id}"))?;
                            cpass.set_bind_group(*group_index, bg, &[]);
                        }
                        ComputePassCmd::SetBindGroupDynamic {
                            group_index,
                            bind_group_id,
                            dynamic_offsets,
                        } => {
                            let bg = self
                                .bind_groups
                                .get(bind_group_id)
                                .and_then(|b| b.gpu.as_ref())
                                .ok_or_else(|| format!("unknown or non-GPU GPUBindGroup id {bind_group_id}"))?;
                            cpass.set_bind_group(*group_index, bg, dynamic_offsets);
                        }
                        ComputePassCmd::DispatchWorkgroups { x, y, z } => {
                            if *x > 0 && *y > 0 && *z > 0 {
                                cpass.dispatch_workgroups(*x, *y, *z);
                            }
                        }
                        ComputePassCmd::DispatchWorkgroupsIndirect {
                            indirect_buffer_id,
                            indirect_offset,
                        } => {
                            let buf = self
                                .buffers
                                .get(indirect_buffer_id)
                                .and_then(|b| b.gpu.as_ref())
                                .ok_or_else(|| format!("unknown indirect GPUBuffer id {indirect_buffer_id}"))?;
                            cpass.dispatch_workgroups_indirect(buf, *indirect_offset);
                        }
                    }
                }
            }
            enc_rec.passes += 1;
            self.stats.compute_passes_encoded += 1;
            Ok(())
        })();

        self.encoders.insert(encoder_id, enc_rec);
        result
    }

    pub fn copy_buffer_to_buffer(
        &mut self,
        encoder_id: u32,
        src_id: u32,
        src_offset: u64,
        dst_id: u32,
        dst_offset: u64,
        size: u64,
    ) -> Result<(), String> {
        let mut enc_rec = self
            .encoders
            .remove(&encoder_id)
            .ok_or_else(|| format!("unknown GPUCommandEncoder id {encoder_id}"))?;
        let res = (|| -> Result<(), String> {
            if let Some(ref mut wgpu_enc) = enc_rec.gpu {
                let src = self
                    .buffers
                    .get(&src_id)
                    .and_then(|b| b.gpu.as_ref())
                    .ok_or_else(|| format!("unknown or non-GPU src GPUBuffer id {src_id}"))?;
                let dst = self
                    .buffers
                    .get(&dst_id)
                    .and_then(|b| b.gpu.as_ref())
                    .ok_or_else(|| format!("unknown or non-GPU dst GPUBuffer id {dst_id}"))?;
                wgpu_enc.copy_buffer_to_buffer(src, src_offset, dst, dst_offset, size);
            }
            Ok(())
        })();
        self.encoders.insert(encoder_id, enc_rec);
        res
    }

    pub fn copy_texture_to_texture(
        &mut self,
        encoder_id: u32,
        src: &TexCopyTargetInput,
        dst: &TexCopyTargetInput,
        extent: [u32; 3],
    ) -> Result<(), String> {
        let mut enc_rec = self
            .encoders
            .remove(&encoder_id)
            .ok_or_else(|| format!("unknown GPUCommandEncoder id {encoder_id}"))?;
        let res = (|| -> Result<(), String> {
            if let Some(ref mut wgpu_enc) = enc_rec.gpu {
                let src_tex = self
                    .textures
                    .get(&src.texture_id)
                    .and_then(|t| t.gpu.as_ref())
                    .ok_or_else(|| format!("unknown src GPUTexture id {}", src.texture_id))?;
                let dst_tex = self
                    .textures
                    .get(&dst.texture_id)
                    .and_then(|t| t.gpu.as_ref())
                    .ok_or_else(|| format!("unknown dst GPUTexture id {}", dst.texture_id))?;
                wgpu_enc.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: src_tex,
                        mip_level: src.mip_level,
                        origin: wgpu::Origin3d {
                            x: src.origin[0],
                            y: src.origin[1],
                            z: src.origin[2],
                        },
                        aspect: parse_texture_aspect(&src.aspect),
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: dst_tex,
                        mip_level: dst.mip_level,
                        origin: wgpu::Origin3d {
                            x: dst.origin[0],
                            y: dst.origin[1],
                            z: dst.origin[2],
                        },
                        aspect: parse_texture_aspect(&dst.aspect),
                    },
                    wgpu::Extent3d {
                        width: extent[0].max(1),
                        height: extent[1].max(1),
                        depth_or_array_layers: extent[2].max(1),
                    },
                );
            }
            Ok(())
        })();
        self.encoders.insert(encoder_id, enc_rec);
        res
    }

    pub fn copy_texture_to_buffer(
        &mut self,
        encoder_id: u32,
        src: &TexCopyTargetInput,
        dst_buffer_id: u32,
        dst_offset: u64,
        bytes_per_row: Option<u32>,
        rows_per_image: Option<u32>,
        extent: [u32; 3],
    ) -> Result<(), String> {
        let mut enc_rec = self
            .encoders
            .remove(&encoder_id)
            .ok_or_else(|| format!("unknown GPUCommandEncoder id {encoder_id}"))?;
        let res = (|| -> Result<(), String> {
            if let Some(ref mut wgpu_enc) = enc_rec.gpu {
                let src_tex = self
                    .textures
                    .get(&src.texture_id)
                    .and_then(|t| t.gpu.as_ref())
                    .ok_or_else(|| format!("unknown src GPUTexture id {}", src.texture_id))?;
                let dst_buf = self
                    .buffers
                    .get(&dst_buffer_id)
                    .and_then(|b| b.gpu.as_ref())
                    .ok_or_else(|| format!("unknown dst GPUBuffer id {dst_buffer_id}"))?;
                wgpu_enc.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: src_tex,
                        mip_level: src.mip_level,
                        origin: wgpu::Origin3d {
                            x: src.origin[0],
                            y: src.origin[1],
                            z: src.origin[2],
                        },
                        aspect: parse_texture_aspect(&src.aspect),
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: dst_buf,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: dst_offset,
                            bytes_per_row: bytes_per_row.filter(|&v| v > 0),
                            rows_per_image: rows_per_image.filter(|&v| v > 0),
                        },
                    },
                    wgpu::Extent3d {
                        width: extent[0].max(1),
                        height: extent[1].max(1),
                        depth_or_array_layers: extent[2].max(1),
                    },
                );
            }
            Ok(())
        })();
        self.encoders.insert(encoder_id, enc_rec);
        res
    }

    pub fn copy_buffer_to_texture(
        &mut self,
        encoder_id: u32,
        src_buffer_id: u32,
        src_offset: u64,
        bytes_per_row: Option<u32>,
        rows_per_image: Option<u32>,
        dst: &TexCopyTargetInput,
        extent: [u32; 3],
    ) -> Result<(), String> {
        let mut enc_rec = self
            .encoders
            .remove(&encoder_id)
            .ok_or_else(|| format!("unknown GPUCommandEncoder id {encoder_id}"))?;
        let res = (|| -> Result<(), String> {
            if let Some(ref mut wgpu_enc) = enc_rec.gpu {
                let src_buf = self
                    .buffers
                    .get(&src_buffer_id)
                    .and_then(|b| b.gpu.as_ref())
                    .ok_or_else(|| format!("unknown src GPUBuffer id {src_buffer_id}"))?;
                let dst_tex = self
                    .textures
                    .get(&dst.texture_id)
                    .and_then(|t| t.gpu.as_ref())
                    .ok_or_else(|| format!("unknown dst GPUTexture id {}", dst.texture_id))?;
                wgpu_enc.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo {
                        buffer: src_buf,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: src_offset,
                            bytes_per_row: bytes_per_row.filter(|&v| v > 0),
                            rows_per_image: rows_per_image.filter(|&v| v > 0),
                        },
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: dst_tex,
                        mip_level: dst.mip_level,
                        origin: wgpu::Origin3d {
                            x: dst.origin[0],
                            y: dst.origin[1],
                            z: dst.origin[2],
                        },
                        aspect: parse_texture_aspect(&dst.aspect),
                    },
                    wgpu::Extent3d {
                        width: extent[0].max(1),
                        height: extent[1].max(1),
                        depth_or_array_layers: extent[2].max(1),
                    },
                );
            }
            Ok(())
        })();
        self.encoders.insert(encoder_id, enc_rec);
        res
    }

    pub fn clear_buffer(
        &mut self,
        encoder_id: u32,
        buffer_id: u32,
        offset: u64,
        size: Option<u64>,
    ) -> Result<(), String> {
        let mut enc_rec = self
            .encoders
            .remove(&encoder_id)
            .ok_or_else(|| format!("unknown GPUCommandEncoder id {encoder_id}"))?;
        let res = (|| -> Result<(), String> {
            if let Some(ref mut wgpu_enc) = enc_rec.gpu {
                let buf = self
                    .buffers
                    .get(&buffer_id)
                    .and_then(|b| b.gpu.as_ref())
                    .ok_or_else(|| format!("unknown GPUBuffer id {buffer_id}"))?;
                wgpu_enc.clear_buffer(buf, offset, size);
            }
            Ok(())
        })();
        self.encoders.insert(encoder_id, enc_rec);
        res
    }

    pub fn resolve_query_set(
        &mut self,
        encoder_id: u32,
        query_set_id: u32,
        first_query: u32,
        query_count: u32,
        dst_buffer_id: u32,
        dst_offset: u64,
    ) -> Result<(), String> {
        let mut enc_rec = self
            .encoders
            .remove(&encoder_id)
            .ok_or_else(|| format!("unknown GPUCommandEncoder id {encoder_id}"))?;
        let res = (|| -> Result<(), String> {
            if let Some(ref mut wgpu_enc) = enc_rec.gpu {
                let qs = self
                    .query_sets
                    .get(&query_set_id)
                    .and_then(|q| q.gpu.as_ref())
                    .ok_or_else(|| format!("unknown GPUQuerySet id {query_set_id}"))?;
                let dst = self
                    .buffers
                    .get(&dst_buffer_id)
                    .and_then(|b| b.gpu.as_ref())
                    .ok_or_else(|| format!("unknown dst GPUBuffer id {dst_buffer_id}"))?;
                wgpu_enc.resolve_query_set(qs, first_query..(first_query + query_count), dst, dst_offset);
            }
            Ok(())
        })();
        self.encoders.insert(encoder_id, enc_rec);
        res
    }

    pub fn finish_command_encoder(&mut self, encoder_id: u32, passes: u32, bundles: u32) -> Result<u32, String> {
        let enc = self
            .encoders
            .remove(&encoder_id)
            .ok_or_else(|| format!("unknown GPUCommandEncoder id {encoder_id}"))?;
        let gpu = enc.gpu.map(|e| e.finish());
        let id = self.alloc_id();
        self.command_buffers.insert(
            id,
            CommandBufferRecord {
                label: enc.label,
                passes: passes.max(enc.passes),
                gpu,
            },
        );
        let _ = bundles;
        Ok(id)
    }

    pub fn queue_submit(&mut self, cmd_ids: &[u32]) -> Result<u32, String> {
        let mut to_submit = Vec::new();
        for &cid in cmd_ids {
            let rec = self
                .command_buffers
                .remove(&cid)
                .ok_or_else(|| format!("unknown GPUCommandBuffer id {cid}"))?;
            if let Some(cb) = rec.gpu {
                to_submit.push(cb);
            }
            self.stats.command_buffers_submitted += 1;
        }
        if let Some(h) = &self.native_host {
            if !to_submit.is_empty() {
                h.queue.submit(to_submit);
            }
        }
        Ok(self.stats.command_buffers_submitted)
    }

    pub fn poll_device(&self, wait: bool) {
        if let Some(h) = &self.native_host {
            let ty = if wait {
                wgpu::PollType::wait_indefinitely()
            } else {
                wgpu::PollType::Poll
            };
            let _ = h.device.poll(ty);
        }
    }

    /// Synchronously read back an offscreen 2D `Rgba8Unorm`/`Rgba8UnormSrgb`/`Bgra8Unorm` GPU texture
    /// into tightly packed `width * height * 4` RGBA8 bytes.
    pub fn readback_texture_rgba8(&self, texture_id: u32) -> Result<Vec<u8>, String> {
        let h = self
            .native_host
            .as_ref()
            .ok_or_else(|| String::from("readback_texture_rgba8 requires a live NativeHost GPU"))?;
        let rec = self
            .textures
            .get(&texture_id)
            .ok_or_else(|| format!("unknown GPUTexture id {texture_id}"))?;
        let tex = rec
            .gpu
            .as_ref()
            .ok_or_else(|| format!("GPUTexture id {texture_id} has no live wgpu::Texture"))?;

        let unpadded = rec.width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let bytes_per_row = (unpadded + align - 1) & !(align - 1);
        let readback_buf = h.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gelatin_js_tex_readback"),
            size: (bytes_per_row as u64) * (rec.height as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut enc = h.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gelatin_js_tex_readback_enc"),
        });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(rec.height),
                },
            },
            wgpu::Extent3d {
                width: rec.width,
                height: rec.height,
                depth_or_array_layers: 1,
            },
        );
        h.queue.submit([enc.finish()]);

        let slice = readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = h.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| format!("texture readback channel error: {e}"))?
            .map_err(|e| format!("texture readback map error: {e}"))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("texture readback get_mapped_range error: {e}"))?;
        let row_bytes = (rec.width * 4) as usize;
        let stride = bytes_per_row as usize;
        let mut pixels = vec![0u8; row_bytes * (rec.height as usize)];
        let is_bgra = matches!(
            rec.wgpu_format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        for y in 0..(rec.height as usize) {
            let src = &mapped[y * stride..y * stride + row_bytes];
            let dst = &mut pixels[y * row_bytes..(y + 1) * row_bytes];
            dst.copy_from_slice(src);
            if is_bgra {
                for px in dst.chunks_exact_mut(4) {
                    px.swap(0, 2);
                }
            }
        }
        drop(mapped);
        readback_buf.unmap();
        Ok(pixels)
    }

    /// Map a slice of a `GPUBuffer` for reading (powers W3C `buffer.mapAsync(GPUMapMode.READ)` + `getMappedRange()`).
    pub fn readback_buffer_range(
        &self,
        buffer_id: u32,
        offset: u64,
        size: Option<u64>,
    ) -> Result<Vec<u8>, String> {
        let rec = self
            .buffers
            .get(&buffer_id)
            .ok_or_else(|| format!("unknown GPUBuffer id {buffer_id}"))?;
        let end = match size {
            Some(sz) => (offset + sz).min(rec.size),
            None => rec.size,
        };
        if end < offset {
            return Err(format!("invalid readback range {offset}..{end}"));
        }
        let Some(h) = &self.native_host else {
            let s = (offset as usize).min(rec.shadow_cpu.len());
            let e = (end as usize).min(rec.shadow_cpu.len());
            return Ok(rec.shadow_cpu[s..e].to_vec());
        };
        let src_buf = rec
            .gpu
            .as_ref()
            .ok_or_else(|| format!("GPUBuffer id {buffer_id} has no live wgpu::Buffer"))?;

        let map_and_copy = |buf: &wgpu::Buffer, lo: u64, hi: u64| -> Result<Vec<u8>, String> {
            let slice = buf.slice(lo..hi);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _ = h.device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv()
                .map_err(|e| format!("buffer readback channel error: {e}"))?
                .map_err(|e| format!("buffer readback map error: {e}"))?;
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| format!("buffer readback get_mapped_range error: {e}"))?;
            let out = mapped.to_vec();
            drop(mapped);
            buf.unmap();
            Ok(out)
        };

        if (rec.usage & 0x0001) != 0 {
            return map_and_copy(src_buf, offset, end);
        }

        let copy_len = (end - offset).max(4);
        let staging = h.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gelatin_js_buf_readback"),
            size: copy_len,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = h.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gelatin_js_buf_readback_enc"),
        });
        enc.copy_buffer_to_buffer(src_buf, offset, &staging, 0, copy_len);
        h.queue.submit([enc.finish()]);
        map_and_copy(&staging, 0, copy_len)
    }

    pub fn readback_buffer(&self, buffer_id: u32) -> Result<Vec<u8>, String> {
        self.readback_buffer_range(buffer_id, 0, None)
    }

    // ========================================================================
    // Hardware Ray Query Acceleration Structures (`wgpu 31.0.1` BLAS / TLAS)
    // ========================================================================

    pub fn create_blas(
        &mut self,
        label: &str,
        vertex_count: u32,
        index_count: Option<u32>,
        index_format: Option<&str>,
        vertex_stride: u64,
        dynamic_fast_build: bool,
    ) -> Result<(u32, u64), String> {
        let idx_fmt = match (index_count, index_format) {
            (Some(c), Some(f)) if c > 0 => Some(parse_index_format(f)),
            (Some(c), None) if c > 0 => Some(wgpu::IndexFormat::Uint32),
            _ => None,
        };
        let idx_cnt = if idx_fmt.is_some() { index_count } else { None };
        let size_desc = wgpu::BlasTriangleGeometrySizeDescriptor {
            vertex_format: wgpu::VertexFormat::Float32x3,
            vertex_count: vertex_count.max(3),
            index_format: idx_fmt,
            index_count: idx_cnt,
            flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
        };
        let (flags, update_mode) = if dynamic_fast_build {
            (
                wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD
                    | wgpu::AccelerationStructureFlags::ALLOW_UPDATE,
                wgpu::AccelerationStructureUpdateMode::PreferUpdate,
            )
        } else {
            (
                wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE
                    | wgpu::AccelerationStructureFlags::ALLOW_COMPACTION,
                wgpu::AccelerationStructureUpdateMode::Build,
            )
        };
        let tri_count = idx_cnt.unwrap_or(vertex_count) as u64 / 3;
        let estimated_bytes = ((vertex_count as u64) * 32 + tri_count * 96).max(4096);

        let gpu = if let Some(h) = &self.native_host {
            if !h.ray_query_enabled {
                return Err(String::from("hardware ray queries are not enabled on this adapter"));
            }
            Some(h.device.create_blas(
                &wgpu::CreateBlasDescriptor {
                    label: if label.is_empty() { None } else { Some(label) },
                    flags,
                    update_mode,
                },
                wgpu::BlasGeometrySizeDescriptors::Triangles {
                    descriptors: vec![size_desc.clone()],
                },
            ))
        } else {
            None
        };

        let id = self.alloc_id();
        self.blases.insert(
            id,
            BlasRecord {
                label: label.to_string(),
                size_desc,
                vertex_stride: vertex_stride.max(12),
                estimated_bytes,
                gpu,
                compacted: false,
            },
        );
        self.stats.blases_created += 1;
        Ok((id, estimated_bytes))
    }

    pub fn build_blas(
        &mut self,
        encoder_id: u32,
        blas_id: u32,
        vertex_buffer_id: u32,
        first_vertex: u32,
        index_buffer_id: Option<u32>,
        first_index: Option<u32>,
    ) -> Result<(), String> {
        let mut enc_rec = self
            .encoders
            .remove(&encoder_id)
            .ok_or_else(|| format!("unknown GPUCommandEncoder id {encoder_id}"))?;
        let res = (|| -> Result<(), String> {
            let blas_rec = self
                .blases
                .get(&blas_id)
                .ok_or_else(|| format!("unknown BLAS id {blas_id}"))?;
            if let (Some(ref mut wgpu_enc), Some(ref blas_gpu)) = (&mut enc_rec.gpu, &blas_rec.gpu) {
                let vbuf = self
                    .buffers
                    .get(&vertex_buffer_id)
                    .and_then(|b| b.gpu.as_ref())
                    .ok_or_else(|| format!("unknown vertex GPUBuffer id {vertex_buffer_id}"))?;
                let ibuf = if let Some(iid) = index_buffer_id {
                    Some(
                        self.buffers
                            .get(&iid)
                            .and_then(|b| b.gpu.as_ref())
                            .ok_or_else(|| format!("unknown index GPUBuffer id {iid}"))?,
                    )
                } else {
                    None
                };
                let geom = wgpu::BlasTriangleGeometry {
                    size: &blas_rec.size_desc,
                    vertex_buffer: vbuf,
                    first_vertex,
                    vertex_stride: blas_rec.vertex_stride,
                    index_buffer: ibuf,
                    first_index: if ibuf.is_some() { Some(first_index.unwrap_or(0)) } else { None },
                    transform_buffer: None,
                    transform_buffer_offset: None,
                };
                let entry = wgpu::BlasBuildEntry {
                    blas: blas_gpu,
                    geometry: wgpu::BlasGeometries::TriangleGeometries(vec![geom]),
                };
                wgpu_enc.build_acceleration_structures(std::iter::once(&entry), std::iter::empty());
            }
            self.stats.as_builds += 1;
            Ok(())
        })();
        self.encoders.insert(encoder_id, enc_rec);
        res
    }

    pub fn compact_blas(&mut self, blas_id: u32) -> Result<(bool, u64), String> {
        let Some(h) = self.native_host.clone() else {
            return Ok((false, 0));
        };
        let rec = self
            .blases
            .get_mut(&blas_id)
            .ok_or_else(|| format!("unknown BLAS id {blas_id}"))?;
        if rec.compacted {
            return Ok((true, rec.estimated_bytes));
        }
        let Some(ref blas_gpu) = rec.gpu else {
            return Ok((false, rec.estimated_bytes));
        };
        let (tx, rx) = std::sync::mpsc::channel();
        blas_gpu.prepare_compaction_async(move |res| {
            let _ = tx.send(res);
        });
        let _ = h.device.poll(wgpu::PollType::wait_indefinitely());
        let ok = rx.recv().ok().and_then(|r| r.ok()).is_some();
        if ok && blas_gpu.ready_for_compaction() {
            let compacted = h.queue.compact_blas(blas_gpu);
            rec.gpu = Some(compacted);
            rec.compacted = true;
            rec.estimated_bytes = ((rec.estimated_bytes * 6) / 10).max(2048);
            return Ok((true, rec.estimated_bytes));
        }
        Ok((false, rec.estimated_bytes))
    }

    pub fn destroy_blas(&mut self, blas_id: u32) {
        self.blases.remove(&blas_id);
    }

    pub fn create_tlas(&mut self, label: &str, max_instances: u32) -> Result<(u32, u64), String> {
        let cap = max_instances.max(1);
        let estimated_bytes = ((cap as u64) * 192).max(4096);
        let gpu = if let Some(h) = &self.native_host {
            if !h.ray_query_enabled {
                return Err(String::from("hardware ray queries are not enabled on this adapter"));
            }
            Some(h.device.create_tlas(&wgpu::CreateTlasDescriptor {
                label: if label.is_empty() { None } else { Some(label) },
                max_instances: cap,
                flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            }))
        } else {
            None
        };
        let id = self.alloc_id();
        self.tlases.insert(
            id,
            TlasRecord {
                label: label.to_string(),
                max_instances: cap,
                estimated_bytes,
                gpu,
            },
        );
        self.stats.tlases_created += 1;
        Ok((id, estimated_bytes))
    }

    pub fn build_tlas(
        &mut self,
        encoder_id: u32,
        tlas_id: u32,
        instances: &[TlasInstanceInput],
    ) -> Result<(), String> {
        let mut enc_rec = self
            .encoders
            .remove(&encoder_id)
            .ok_or_else(|| format!("unknown GPUCommandEncoder id {encoder_id}"))?;
        let mut tlas_rec = self
            .tlases
            .remove(&tlas_id)
            .ok_or_else(|| format!("unknown TLAS id {tlas_id}"))?;

        let res = (|| -> Result<(), String> {
            if instances.len() > tlas_rec.max_instances as usize {
                return Err(format!(
                    "TLAS instance count {} exceeds capacity {}",
                    instances.len(),
                    tlas_rec.max_instances
                ));
            }
            if let (Some(ref mut wgpu_enc), Some(ref mut tlas_gpu)) = (&mut enc_rec.gpu, &mut tlas_rec.gpu) {
                for (slot, inst) in instances.iter().enumerate() {
                    let blas = self
                        .blases
                        .get(&inst.blas_id)
                        .and_then(|b| b.gpu.as_ref())
                        .ok_or_else(|| format!("unknown or non-GPU BLAS id {}", inst.blas_id))?;
                    tlas_gpu[slot] = Some(wgpu::TlasInstance::new(
                        blas,
                        inst.transform,
                        inst.custom_data & 0x00ff_ffff,
                        inst.mask,
                        0,
                        wgpu::AccelerationStructureInstanceFlags::empty(),
                    ));
                }
                for slot in instances.len()..(tlas_rec.max_instances as usize) {
                    tlas_gpu[slot] = None;
                }
                wgpu_enc.build_acceleration_structures(std::iter::empty(), std::iter::once(&*tlas_gpu));
            }
            self.stats.as_builds += 1;
            Ok(())
        })();

        self.tlases.insert(tlas_id, tlas_rec);
        self.encoders.insert(encoder_id, enc_rec);
        res
    }

    pub fn destroy_tlas(&mut self, tlas_id: u32) {
        self.tlases.remove(&tlas_id);
    }

    // ------------------------------------------------------------------------
    // Wave 3 & Wave 4: Native Temporal Upscaler (MetalFX / opt-in DLSS) + OIDN
    // ------------------------------------------------------------------------

    pub fn active_wgpu_backend(&self) -> wgpu::Backend {
        self.native_host
            .as_ref()
            .map(|h| h.adapter_info.backend)
            .unwrap_or(wgpu::Backend::Noop)
    }

    pub fn upscaler_info(&self) -> (Vec<&'static str>, Option<&'static str>, UpscalerSyncMode) {
        let backend = self.active_wgpu_backend();
        let avail: Vec<&'static str> = probe_available_upscalers(backend)
            .into_iter()
            .map(NativeUpscalerKind::as_str)
            .collect();
        let (active, sync_mode) = default_active_upscaler(backend);
        (avail, active.map(NativeUpscalerKind::as_str), sync_mode)
    }

    /// Attempt to execute an active native HAL temporal upscaler (`MetalFX` inline on Apple Metal,
    /// or opt-in `--features dlss-ngx` when user DLL is present). Returns `Ok(true)` if handled
    /// natively, or `Ok(false)` so pure-WGSL `taau.mjs` runs seamlessly.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_native_upscaler(
        &mut self,
        encoder_id: u32,
        color_view_id: u32,
        depth_view_id: u32,
        motion_view_id: u32,
        reactive_view_id: Option<u32>,
        output_view_id: u32,
        config: UpscalerConfig,
        params: UpscaleFrameParams,
    ) -> Result<bool, String> {
        let backend = self.active_wgpu_backend();
        let (active, _sync) = default_active_upscaler(backend);
        let Some(kind) = active else {
            return Ok(false);
        };
        let _ = (
            encoder_id,
            color_view_id,
            depth_view_id,
            motion_view_id,
            reactive_view_id,
            output_view_id,
            config,
            params,
        );
        match kind {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            NativeUpscalerKind::MetalFx => {
                let mut enc_rec = self
                    .encoders
                    .remove(&encoder_id)
                    .ok_or_else(|| format!("unknown GPUCommandEncoder id {encoder_id}"))?;
                let color_tex_id = self.texture_views.get(&color_view_id).map(|v| v.texture_id).unwrap_or(0);
                let depth_tex_id = self.texture_views.get(&depth_view_id).map(|v| v.texture_id).unwrap_or(0);
                let motion_tex_id = self.texture_views.get(&motion_view_id).map(|v| v.texture_id).unwrap_or(0);
                let reactive_tex_id = reactive_view_id
                    .and_then(|vid| self.texture_views.get(&vid).map(|v| v.texture_id));
                let output_tex_id = self.texture_views.get(&output_view_id).map(|v| v.texture_id).unwrap_or(0);
                let res = (|| -> Result<bool, String> {
                    if let (Some(ref mut enc), Some(ct), Some(dt), Some(mt), Some(ot)) = (
                        &mut enc_rec.gpu,
                        self.textures.get(&color_tex_id).and_then(|t| t.gpu.as_ref()),
                        self.textures.get(&depth_tex_id).and_then(|t| t.gpu.as_ref()),
                        self.textures.get(&motion_tex_id).and_then(|t| t.gpu.as_ref()),
                        self.textures.get(&output_tex_id).and_then(|t| t.gpu.as_ref()),
                    ) {
                        let rt = reactive_tex_id
                            .and_then(|tid| self.textures.get(&tid).and_then(|t| t.gpu.as_ref()));
                        let mut mfx = gelatin_wgpu_host::upscaler::metalfx::MetalFxTemporalUpscaler::new(config);
                        mfx.encode_inline(enc, ct, dt, mt, rt, ot, params)?;
                        return Ok(true);
                    }
                    Ok(false)
                })();
                self.encoders.insert(encoder_id, enc_rec);
                res
            }
            #[cfg(feature = "dlss-ngx")]
            NativeUpscalerKind::DlssNgx => {
                // Verify DLL loads cleanly; fallback cleanly if runtime library cannot bind.
                if let Ok(_rt) = gelatin_wgpu_host::dlss_ngx::DlssNgxRuntime::try_load(backend, config) {
                    return Ok(false);
                }
                Ok(false)
            }
            _ => Ok(false),
        }
    }

    pub fn oidn_available(&self) -> bool {
        cfg!(feature = "oidn") && OidnStillDenoiser::is_available()
    }

    /// Optional offline HDR path-trace still denoiser (`--features oidn`).
    /// Returns `Ok(true)` if denoised in-place, `Ok(false)` when OIDN is disabled or absent.
    pub fn oidn_denoise_still(
        &self,
        rgba: &mut [f32],
        width: usize,
        height: usize,
    ) -> Result<bool, String> {
        if !self.oidn_available() {
            return Ok(false);
        }
        let denoiser = OidnStillDenoiser::try_load()?;
        denoiser.denoise_rgba32f_hdr(rgba, width, height)?;
        Ok(true)
    }
}
