//! Thin W3C WebGPU Host Resource Table (`GPUAdapter`, `GPUDevice`, `GPUQueue`, `GPUBuffer`,
//! `GPUTexture`, `GPUSampler`, `GPUShaderModule`, `GPURenderPipeline`, `GPUComputePipeline`,
//! `GPUBindGroup`, `GPUCommandEncoder`, `GPURenderBundleEncoder`) backed directly by
//! `wgpu 31.0.1` (live GPU mode — ZERO `gpu: None` stubs!) OR `naga 31.0.1` CPU validation
//! mode (zero D3D12/Vulkan/Metal calls during CPU-only tests).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use gelatin_wgpu_host::host::NativeHost;

#[derive(Clone, Debug)]
pub struct AdapterMetadata {
    pub name: String,
    pub backend: String,
    pub is_live_gpu: bool,
    pub has_timestamp_query: bool,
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
pub struct RenderPipelineDescInput {
    pub label: String,
    pub vertex_shader_id: u32,
    pub vertex_entry: Option<String>,
    pub fragment_shader_id: Option<u32>,
    pub fragment_entry: Option<String>,
    /// When true and `fragment_shader_id` is None, automatically binds the first fragment entry
    /// point from `vertex_shader_id` (convenient for single-module shaders).
    pub auto_fragment: bool,
    pub vertex_buffers: Vec<VertexBufferLayoutInput>,
    pub color_formats: Vec<String>,
    pub blend_alpha: bool,
    pub depth_format: Option<String>,
    pub depth_write_enabled: bool,
    pub depth_compare: String,
    pub topology: String,
    pub cull_mode: Option<String>,
    pub sample_count: u32,
}

impl RenderPipelineDescInput {
    pub fn simple(label: impl Into<String>, shader_id: u32) -> Self {
        Self {
            label: label.into(),
            vertex_shader_id: shader_id,
            vertex_entry: None,
            fragment_shader_id: None,
            fragment_entry: None,
            auto_fragment: true,
            vertex_buffers: Vec::new(),
            color_formats: vec![String::from("rgba8unorm")],
            blend_alpha: false,
            depth_format: None,
            depth_write_enabled: false,
            depth_compare: String::from("greater-equal"),
            topology: String::from("triangle-list"),
            cull_mode: None,
            sample_count: 1,
        }
    }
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
        }
    }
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
    Sampler {
        sampler_id: u32,
    },
    /// CPU-only placeholder when a legacy CPU-validation test omits `resource`.
    NonePlaceholder,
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
pub struct ColorAttachmentInput {
    pub texture_id: u32,
    pub clear_color: Option<[f64; 4]>,
    pub store: bool,
}

#[derive(Clone, Debug)]
pub struct DepthAttachmentInput {
    pub texture_id: u32,
    pub clear_value: Option<f32>,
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
    pub commands: Vec<RenderPassCmd>,
}

#[derive(Clone, Debug)]
pub enum ComputePassCmd {
    SetPipeline { pipeline_id: u32 },
    SetBindGroup { group_index: u32, bind_group_id: u32 },
    DispatchWorkgroups { x: u32, y: u32, z: u32 },
}

#[derive(Clone, Debug)]
pub struct ComputePassDescInput {
    pub label: String,
    pub commands: Vec<ComputePassCmd>,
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
    pub format: String,
    pub wgpu_format: wgpu::TextureFormat,
    pub gpu: Option<wgpu::Texture>,
}

pub struct SamplerRecord {
    pub label: String,
    pub gpu: Option<wgpu::Sampler>,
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
    pub samplers_created: u32,
    pub shaders_compiled: u32,
    pub pipelines_created: u32,
    pub compute_pipelines_created: u32,
    pub bind_groups_created: u32,
    pub bundles_recorded: u32,
    pub render_passes_encoded: u32,
    pub compute_passes_encoded: u32,
    pub command_buffers_submitted: u32,
    pub bytes_written_to_queue: u64,
}

pub fn parse_texture_format(format: &str) -> wgpu::TextureFormat {
    match format.to_ascii_lowercase().as_str() {
        "rgba16float" => wgpu::TextureFormat::Rgba16Float,
        "rgba32float" => wgpu::TextureFormat::Rgba32Float,
        "r8unorm" => wgpu::TextureFormat::R8Unorm,
        "rg8unorm" => wgpu::TextureFormat::Rg8Unorm,
        "rg16float" => wgpu::TextureFormat::Rg16Float,
        "r32float" => wgpu::TextureFormat::R32Float,
        "r32uint" => wgpu::TextureFormat::R32Uint,
        "depth32float" => wgpu::TextureFormat::Depth32Float,
        "depth24plus" => wgpu::TextureFormat::Depth24Plus,
        "depth16unorm" => wgpu::TextureFormat::Depth16Unorm,
        "bgra8unorm" => wgpu::TextureFormat::Bgra8Unorm,
        "bgra8unorm-srgb" => wgpu::TextureFormat::Bgra8UnormSrgb,
        "rgba8unorm-srgb" => wgpu::TextureFormat::Rgba8UnormSrgb,
        _ => wgpu::TextureFormat::Rgba8Unorm,
    }
}

pub fn parse_vertex_format(fmt: &str) -> Result<wgpu::VertexFormat, String> {
    match fmt.to_ascii_lowercase().as_str() {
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
        "unorm8x4" => Ok(wgpu::VertexFormat::Unorm8x4),
        "snorm8x4" => Ok(wgpu::VertexFormat::Snorm8x4),
        "uint16x2" => Ok(wgpu::VertexFormat::Uint16x2),
        "uint16x4" => Ok(wgpu::VertexFormat::Uint16x4),
        "float16x2" => Ok(wgpu::VertexFormat::Float16x2),
        "float16x4" => Ok(wgpu::VertexFormat::Float16x4),
        other => Err(format!("unsupported vertex attribute format '{other}'")),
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

/// Core W3C WebGPU host object manager shared between V8 (Windows/Linux/Android) and JSC (macOS/iOS).
pub struct WebGpuHostState {
    pub native_host: Option<Arc<NativeHost>>,
    next_id: u32,
    pub buffers: HashMap<u32, BufferRecord>,
    pub textures: HashMap<u32, TextureRecord>,
    pub samplers: HashMap<u32, SamplerRecord>,
    pub shaders: HashMap<u32, ShaderModuleRecord>,
    pub pipelines: HashMap<u32, PipelineRecord>,
    pub compute_pipelines: HashMap<u32, ComputePipelineRecord>,
    pub bind_groups: HashMap<u32, BindGroupRecord>,
    pub bundles: HashMap<u32, RenderBundleRecord>,
    pub encoders: HashMap<u32, CommandEncoderRecord>,
    pub command_buffers: HashMap<u32, CommandBufferRecord>,
    pub stats: WebGpuHostStats,
    validation_errors: Arc<AtomicU32>,
    last_validation_error: Arc<Mutex<Option<String>>>,
}

impl WebGpuHostState {
    /// Attach to a live `wgpu 31.0.1` `NativeHost` (D3D12 / Vulkan / Metal) and wire `on_uncaptured_error`.
    pub fn with_native_host(host: Arc<NativeHost>) -> Self {
        let err_count = Arc::new(AtomicU32::new(0));
        let last_err = Arc::new(Mutex::new(None));
        let err_count_cb = Arc::clone(&err_count);
        let last_err_cb = Arc::clone(&last_err);
        host.device.on_uncaptured_error(Arc::new(move |err| {
            err_count_cb.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut guard) = last_err_cb.lock() {
                *guard = Some(err.to_string());
            }
        }));
        Self {
            native_host: Some(host),
            next_id: 1,
            buffers: HashMap::new(),
            textures: HashMap::new(),
            samplers: HashMap::new(),
            shaders: HashMap::new(),
            pipelines: HashMap::new(),
            compute_pipelines: HashMap::new(),
            bind_groups: HashMap::new(),
            bundles: HashMap::new(),
            encoders: HashMap::new(),
            command_buffers: HashMap::new(),
            stats: WebGpuHostStats::default(),
            validation_errors: err_count,
            last_validation_error: last_err,
        }
    }

    /// Pure-CPU host state (validates WGSL through `naga 31.0.1` and tracks all W3C objects without opening a GPU adapter).
    pub fn new_cpu_validated() -> Self {
        Self {
            native_host: None,
            next_id: 1,
            buffers: HashMap::new(),
            textures: HashMap::new(),
            samplers: HashMap::new(),
            shaders: HashMap::new(),
            pipelines: HashMap::new(),
            compute_pipelines: HashMap::new(),
            bind_groups: HashMap::new(),
            bundles: HashMap::new(),
            encoders: HashMap::new(),
            command_buffers: HashMap::new(),
            stats: WebGpuHostStats::default(),
            validation_errors: Arc::new(AtomicU32::new(0)),
            last_validation_error: Arc::new(Mutex::new(None)),
        }
    }

    pub fn validation_errors(&self) -> u32 {
        self.validation_errors.load(Ordering::Relaxed)
    }

    pub fn last_validation_error(&self) -> Option<String> {
        self.last_validation_error.lock().ok().and_then(|g| g.clone())
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }

    pub fn adapter_metadata(&self) -> AdapterMetadata {
        if let Some(h) = &self.native_host {
            AdapterMetadata {
                name: h.adapter_info.name.clone(),
                backend: format!("{:?}", h.adapter_info.backend),
                is_live_gpu: true,
                has_timestamp_query: h.timestamps.is_some(),
            }
        } else {
            AdapterMetadata {
                name: String::from("Gelatin Native CPU-Validated Host"),
                backend: String::from("CpuNagaValidated"),
                is_live_gpu: false,
                has_timestamp_query: true,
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

    pub fn queue_write_buffer(&mut self, buffer_id: u32, offset: u64, data: &[u8]) -> Result<(), String> {
        let rec = self
            .buffers
            .get_mut(&buffer_id)
            .ok_or_else(|| format!("unknown GPUBuffer id {buffer_id}"))?;
        if let (Some(h), Some(gbuf)) = (&self.native_host, &rec.gpu) {
            h.queue.write_buffer(gbuf, offset, data);
        } else {
            let start = offset as usize;
            let end = start.saturating_add(data.len());
            if end <= rec.shadow_cpu.len() {
                rec.shadow_cpu[start..end].copy_from_slice(data);
            }
        }
        self.stats.bytes_written_to_queue += data.len() as u64;
        Ok(())
    }

    pub fn create_texture(&mut self, label: &str, width: u32, height: u32, format: &str) -> u32 {
        let w = width.max(1);
        let h = height.max(1);
        let wgpu_fmt = parse_texture_format(format);
        let gpu = self.native_host.as_ref().map(|host| {
            host.device.create_texture(&wgpu::TextureDescriptor {
                label: if label.is_empty() { None } else { Some(label) },
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu_fmt,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        });
        let id = self.alloc_id();
        self.textures.insert(
            id,
            TextureRecord {
                width: w,
                height: h,
                format: format.to_string(),
                wgpu_format: wgpu_fmt,
                gpu,
            },
        );
        self.stats.textures_created += 1;
        id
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
        let rec = self
            .textures
            .get(&texture_id)
            .ok_or_else(|| format!("unknown GPUTexture id {texture_id}"))?;
        let w = width.max(1).min(rec.width);
        let h = height.max(1).min(rec.height);
        if let (Some(h_gpu), Some(gtex)) = (&self.native_host, &rec.gpu) {
            h_gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: gtex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row.max(1)),
                    rows_per_image,
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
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
                ..Default::default()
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

    /// Shorthand single-shader render pipeline builder (auto-reflects vertex + fragment entries
    /// and compiles a REAL `wgpu::RenderPipeline` when a live `NativeHost` is attached).
    pub fn create_render_pipeline(&mut self, label: &str, shader_id: u32) -> Result<u32, String> {
        let desc = RenderPipelineDescInput::simple(label, shader_id);
        self.create_render_pipeline_with_desc(&desc)
    }

    /// Full W3C-aligned render pipeline builder creating a REAL `wgpu::RenderPipeline` (`gpu: Some(...)`)
    /// whenever `native_host` is attached.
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

        // Pre-convert vertex buffer attribute descriptors so slices outlive the pipeline descriptor.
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
                let fmts: Vec<wgpu::TextureFormat> = if desc.color_formats.is_empty() {
                    vec![wgpu::TextureFormat::Rgba8Unorm]
                } else {
                    desc.color_formats.iter().map(|f| parse_texture_format(f)).collect()
                };
                fmts.into_iter()
                    .map(|format| {
                        Some(wgpu::ColorTargetState {
                            format,
                            blend: if desc.blend_alpha {
                                Some(wgpu::BlendState::ALPHA_BLENDING)
                            } else {
                                None
                            },
                            write_mask: wgpu::ColorWrites::ALL,
                        })
                    })
                    .collect()
            } else {
                Vec::new()
            };

            let fragment_state = if let Some((fs_id, ref fs_ep)) = resolved_fs_entry {
                let fs_gpu = self
                    .shaders
                    .get(&fs_id)
                    .and_then(|s| s.gpu.as_ref())
                    .ok_or_else(|| format!("shader module {fs_id} missing live wgpu::ShaderModule"))?;
                Some(wgpu::FragmentState {
                    module: fs_gpu,
                    entry_point: Some(fs_ep.as_str()),
                    compilation_options: Default::default(),
                    targets: &color_targets,
                })
            } else {
                None
            };

            let depth_stencil = desc.depth_format.as_deref().map(|df| wgpu::DepthStencilState {
                format: parse_texture_format(df),
                depth_write_enabled: Some(desc.depth_write_enabled),
                depth_compare: Some(parse_compare_fn(&desc.depth_compare)),
                stencil: Default::default(),
                bias: Default::default(),
            });

            let pipe = h.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: if desc.label.is_empty() { None } else { Some(&desc.label) },
                layout: None,
                vertex: wgpu::VertexState {
                    module: vs_gpu,
                    entry_point: Some(vs_entry.as_str()),
                    compilation_options: Default::default(),
                    buffers: &vb_layouts,
                },
                primitive: wgpu::PrimitiveState {
                    topology: parse_topology(&desc.topology),
                    cull_mode: parse_cull_mode(desc.cull_mode.as_deref()),
                    ..Default::default()
                },
                depth_stencil,
                multisample: wgpu::MultisampleState {
                    count: desc.sample_count.max(1),
                    mask: !0,
                    alpha_to_coverage_enabled: false,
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

    /// Create a REAL `wgpu::ComputePipeline` (`gpu: Some(...)`) when `native_host` is attached.
    pub fn create_compute_pipeline(
        &mut self,
        label: &str,
        shader_id: u32,
        entry_point: Option<&str>,
    ) -> Result<u32, String> {
        let sm = self
            .shaders
            .get(&shader_id)
            .ok_or_else(|| format!("unknown compute GPUShaderModule id {shader_id}"))?;
        let ep = entry_point
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| sm.compute_entries.first().cloned())
            .ok_or_else(|| format!("shader module {shader_id} has no @compute entry point"))?;

        let gpu = if let Some(h) = &self.native_host {
            let sm_gpu = sm
                .gpu
                .as_ref()
                .ok_or_else(|| format!("shader module {shader_id} missing live wgpu::ShaderModule"))?;
            Some(h.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: if label.is_empty() { None } else { Some(label) },
                layout: None,
                module: sm_gpu,
                entry_point: Some(ep.as_str()),
                compilation_options: Default::default(),
                cache: None,
            }))
        } else {
            None
        };

        let id = self.alloc_id();
        self.compute_pipelines.insert(
            id,
            ComputePipelineRecord {
                label: label.to_string(),
                shader_id,
                entry_point: ep,
                gpu,
            },
        );
        self.stats.compute_pipelines_created += 1;
        Ok(id)
    }

    /// Create a REAL `wgpu::BindGroup` (`gpu: Some(...)`) from live buffers/textures/samplers
    /// using the target pipeline's `get_bind_group_layout(group_index)`.
    pub fn create_bind_group_with_desc(
        &mut self,
        label: &str,
        target: BindGroupLayoutTarget,
        entries: &[BindGroupEntryInput],
    ) -> Result<u32, String> {
        // Validate pipeline existence in both CPU and GPU modes.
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
        }

        let gpu = if let Some(h) = &self.native_host {
            let layout = match target {
                BindGroupLayoutTarget::RenderPipeline { pipeline_id, group_index } => self
                    .pipelines
                    .get(&pipeline_id)
                    .and_then(|p| p.gpu.as_ref())
                    .ok_or_else(|| format!("render pipeline {pipeline_id} missing live wgpu::RenderPipeline"))?
                    .get_bind_group_layout(group_index),
                BindGroupLayoutTarget::ComputePipeline { pipeline_id, group_index } => self
                    .compute_pipelines
                    .get(&pipeline_id)
                    .and_then(|p| p.gpu.as_ref())
                    .ok_or_else(|| format!("compute pipeline {pipeline_id} missing live wgpu::ComputePipeline"))?
                    .get_bind_group_layout(group_index),
            };

            // Pre-create TextureViews so borrowed views outlive BindGroupDescriptor.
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
                    BindResourceInput::Sampler { sampler_id } => {
                        let samp = self
                            .samplers
                            .get(sampler_id)
                            .and_then(|s| s.gpu.as_ref())
                            .ok_or_else(|| format!("unknown or non-GPU GPUSampler id {sampler_id}"))?;
                        wgpu::BindingResource::Sampler(samp)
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
                layout: &layout,
                entries: &wgpu_entries,
            }))
        } else {
            // CPU-only validation still checks explicit resource IDs when provided.
            for e in entries {
                match e.resource {
                    BindResourceInput::Buffer { buffer_id, .. } => {
                        if !self.buffers.contains_key(&buffer_id) {
                            return Err(format!("unknown GPUBuffer id {buffer_id}"));
                        }
                    }
                    BindResourceInput::TextureView { texture_id } => {
                        if !self.textures.contains_key(&texture_id) {
                            return Err(format!("unknown GPUTexture id {texture_id}"));
                        }
                    }
                    BindResourceInput::Sampler { sampler_id } => {
                        if !self.samplers.contains_key(&sampler_id) {
                            return Err(format!("unknown GPUSampler id {sampler_id}"));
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

    /// Record and finish a REAL `wgpu::RenderBundle` (`gpu: Some(...)`) when `native_host` is attached.
    pub fn finish_render_bundle_with_commands(
        &mut self,
        desc: &RenderBundleDescInput,
    ) -> Result<u32, String> {
        let mut draw_calls = 0u32;
        for cmd in &desc.commands {
            if matches!(cmd, RenderDrawCmd::Draw { .. } | RenderDrawCmd::DrawIndexed { .. }) {
                draw_calls += 1;
            }
        }

        let gpu = if let Some(h) = &self.native_host {
            let color_formats: Vec<Option<wgpu::TextureFormat>> = if desc.color_formats.is_empty() {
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

    /// Encode a REAL `wgpu::RenderPass` (supporting direct draws AND `execute_bundles`) onto an open command encoder.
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
                // Pre-create TextureViews so borrowed references outlive RenderPassDescriptor.
                let mut color_views: Vec<(wgpu::TextureView, Option<[f64; 4]>, bool)> =
                    Vec::with_capacity(desc.color_attachments.len());
                for ca in &desc.color_attachments {
                    let tex = self
                        .textures
                        .get(&ca.texture_id)
                        .and_then(|t| t.gpu.as_ref())
                        .ok_or_else(|| format!("unknown or non-GPU color attachment GPUTexture id {}", ca.texture_id))?;
                    color_views.push((
                        tex.create_view(&wgpu::TextureViewDescriptor::default()),
                        ca.clear_color,
                        ca.store,
                    ));
                }

                let depth_view: Option<(wgpu::TextureView, Option<f32>)> =
                    if let Some(ref da) = desc.depth_attachment {
                        let tex = self
                            .textures
                            .get(&da.texture_id)
                            .and_then(|t| t.gpu.as_ref())
                            .ok_or_else(|| {
                                format!("unknown or non-GPU depth attachment GPUTexture id {}", da.texture_id)
                            })?;
                        Some((tex.create_view(&wgpu::TextureViewDescriptor::default()), da.clear_value))
                    } else {
                        None
                    };

                let color_attachments: Vec<Option<wgpu::RenderPassColorAttachment<'_>>> = color_views
                    .iter()
                    .map(|(view, clear_col, store)| {
                        Some(wgpu::RenderPassColorAttachment {
                            view,
                            depth_slice: None,
                            resolve_target: None,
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

                let depth_stencil_attachment =
                    depth_view.as_ref().map(|(view, clear_val)| wgpu::RenderPassDepthStencilAttachment {
                        view,
                        depth_ops: Some(wgpu::Operations {
                            load: match clear_val {
                                Some(v) => wgpu::LoadOp::Clear(*v),
                                None => wgpu::LoadOp::Load,
                            },
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    });

                let mut rpass = wgpu_enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: if desc.label.is_empty() { None } else { Some(&desc.label) },
                    color_attachments: &color_attachments,
                    depth_stencil_attachment,
                    timestamp_writes: None,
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
                                    .ok_or_else(|| {
                                        format!("unknown or non-GPU GPURenderPipeline id {pipeline_id}")
                                    })?;
                                rpass.set_pipeline(pipe);
                            }
                            RenderDrawCmd::SetBindGroup { group_index, bind_group_id } => {
                                let bg = self
                                    .bind_groups
                                    .get(bind_group_id)
                                    .and_then(|b| b.gpu.as_ref())
                                    .ok_or_else(|| {
                                        format!("unknown or non-GPU GPUBindGroup id {bind_group_id}")
                                    })?;
                                rpass.set_bind_group(*group_index, bg, &[]);
                            }
                            RenderDrawCmd::SetVertexBuffer { slot, buffer_id, offset, size } => {
                                let buf = self
                                    .buffers
                                    .get(buffer_id)
                                    .and_then(|b| b.gpu.as_ref())
                                    .ok_or_else(|| {
                                        format!("unknown or non-GPU vertex GPUBuffer id {buffer_id}")
                                    })?;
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
                                    .ok_or_else(|| {
                                        format!("unknown or non-GPU index GPUBuffer id {buffer_id}")
                                    })?;
                                let slice = match size {
                                    Some(sz) => buf.slice(*offset..(*offset + *sz)),
                                    None => buf.slice(*offset..),
                                };
                                rpass.set_index_buffer(slice, parse_index_format(format));
                            }
                            RenderDrawCmd::Draw {
                                vertex_count,
                                instance_count,
                                first_vertex,
                                first_instance,
                            } => {
                                rpass.draw(
                                    *first_vertex..(*first_vertex + *vertex_count),
                                    *first_instance..(*first_instance + *instance_count),
                                );
                            }
                            RenderDrawCmd::DrawIndexed {
                                index_count,
                                instance_count,
                                first_index,
                                base_vertex,
                                first_instance,
                            } => {
                                rpass.draw_indexed(
                                    *first_index..(*first_index + *index_count),
                                    *base_vertex,
                                    *first_instance..(*first_instance + *instance_count),
                                );
                            }
                        },
                        RenderPassCmd::ExecuteBundles { bundle_ids } => {
                            let mut refs: Vec<&wgpu::RenderBundle> = Vec::with_capacity(bundle_ids.len());
                            for bid in bundle_ids {
                                let b = self
                                    .bundles
                                    .get(bid)
                                    .and_then(|r| r.gpu.as_ref())
                                    .ok_or_else(|| {
                                        format!("unknown or non-GPU GPURenderBundle id {bid}")
                                    })?;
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

        // Always restore the encoder so subsequent error handling or cleanup can find it.
        self.encoders.insert(encoder_id, enc_rec);
        result
    }

    /// Encode a REAL `wgpu::ComputePass` onto an open command encoder.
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
                let mut cpass = wgpu_enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: if desc.label.is_empty() { None } else { Some(&desc.label) },
                    timestamp_writes: None,
                });
                for cmd in &desc.commands {
                    match cmd {
                        ComputePassCmd::SetPipeline { pipeline_id } => {
                            let pipe = self
                                .compute_pipelines
                                .get(pipeline_id)
                                .and_then(|p| p.gpu.as_ref())
                                .ok_or_else(|| {
                                    format!("unknown or non-GPU GPUComputePipeline id {pipeline_id}")
                                })?;
                            cpass.set_pipeline(pipe);
                        }
                        ComputePassCmd::SetBindGroup { group_index, bind_group_id } => {
                            let bg = self
                                .bind_groups
                                .get(bind_group_id)
                                .and_then(|b| b.gpu.as_ref())
                                .ok_or_else(|| {
                                    format!("unknown or non-GPU GPUBindGroup id {bind_group_id}")
                                })?;
                            cpass.set_bind_group(*group_index, bg, &[]);
                        }
                        ComputePassCmd::DispatchWorkgroups { x, y, z } => {
                            cpass.dispatch_workgroups((*x).max(1), (*y).max(1), (*z).max(1));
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

    /// Synchronously read back an offscreen 2D `Rgba8Unorm`/`Rgba8UnormSrgb`/`Bgra8Unorm` GPU texture
    /// into tightly packed `width * height * 4` RGBA8 bytes (flushing the device queue cleanly).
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

    /// Synchronously read back raw bytes from a `GPUBuffer`.
    /// Supports both `MAP_READ | COPY_DST` staging buffers (mapped directly per WebGPU spec)
    /// and `COPY_SRC` GPU buffers (copied to a temporary staging buffer).
    pub fn readback_buffer(&self, buffer_id: u32) -> Result<Vec<u8>, String> {
        let rec = self
            .buffers
            .get(&buffer_id)
            .ok_or_else(|| format!("unknown GPUBuffer id {buffer_id}"))?;
        let Some(h) = &self.native_host else {
            return Ok(rec.shadow_cpu.clone());
        };
        let src_buf = rec
            .gpu
            .as_ref()
            .ok_or_else(|| format!("GPUBuffer id {buffer_id} has no live wgpu::Buffer"))?;

        let map_and_copy = |buf: &wgpu::Buffer| -> Result<Vec<u8>, String> {
            let slice = buf.slice(..);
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

        // W3C GPUBufferUsage.MAP_READ = 0x0001 (cannot be combined with COPY_SRC in WebGPU)
        if (rec.usage & 0x0001) != 0 {
            return map_and_copy(src_buf);
        }

        let staging = h.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gelatin_js_buf_readback"),
            size: rec.size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = h.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gelatin_js_buf_readback_enc"),
        });
        enc.copy_buffer_to_buffer(src_buf, 0, &staging, 0, rec.size);
        h.queue.submit([enc.finish()]);
        map_and_copy(&staging)
    }
}
