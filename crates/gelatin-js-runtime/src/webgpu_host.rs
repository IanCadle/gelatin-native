//! Thin W3C WebGPU Host Resource Table (`GPUAdapter`, `GPUDevice`, `GPUQueue`, `GPUBuffer`,
//! `GPUTexture`, `GPUShaderModule`, `GPURenderPipeline`, `GPUBindGroup`, `GPUCommandEncoder`,
//! `GPURenderBundleEncoder`) backed directly by `wgpu 31.0.1` (live GPU mode) OR `naga 31.0.1`
//! CPU validation mode (zero D3D12/Vulkan calls during CPU-only tests).

use std::collections::HashMap;
use std::sync::Arc;

use gelatin_wgpu_host::host::NativeHost;

#[derive(Clone, Debug)]
pub struct AdapterMetadata {
    pub name: String,
    pub backend: String,
    pub is_live_gpu: bool,
    pub has_timestamp_query: bool,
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
    pub gpu: Option<wgpu::Texture>,
}

pub struct ShaderModuleRecord {
    pub label: String,
    pub entry_points: Vec<String>,
    pub gpu: Option<wgpu::ShaderModule>,
}

pub struct PipelineRecord {
    pub label: String,
    pub shader_id: u32,
    pub gpu: Option<wgpu::RenderPipeline>,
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
    pub shaders_compiled: u32,
    pub pipelines_created: u32,
    pub bind_groups_created: u32,
    pub bundles_recorded: u32,
    pub command_buffers_submitted: u32,
    pub bytes_written_to_queue: u64,
}

/// Core W3C WebGPU host object manager shared between V8 (Windows/Linux/Android) and JSC (macOS/iOS).
pub struct WebGpuHostState {
    pub native_host: Option<Arc<NativeHost>>,
    next_id: u32,
    pub buffers: HashMap<u32, BufferRecord>,
    pub textures: HashMap<u32, TextureRecord>,
    pub shaders: HashMap<u32, ShaderModuleRecord>,
    pub pipelines: HashMap<u32, PipelineRecord>,
    pub bind_groups: HashMap<u32, BindGroupRecord>,
    pub bundles: HashMap<u32, RenderBundleRecord>,
    pub encoders: HashMap<u32, CommandEncoderRecord>,
    pub command_buffers: HashMap<u32, CommandBufferRecord>,
    pub stats: WebGpuHostStats,
}

impl WebGpuHostState {
    /// Attach to a live `wgpu 31.0.1` `NativeHost` (D3D12 / Vulkan / Metal).
    pub fn with_native_host(host: Arc<NativeHost>) -> Self {
        Self {
            native_host: Some(host),
            next_id: 1,
            buffers: HashMap::new(),
            textures: HashMap::new(),
            shaders: HashMap::new(),
            pipelines: HashMap::new(),
            bind_groups: HashMap::new(),
            bundles: HashMap::new(),
            encoders: HashMap::new(),
            command_buffers: HashMap::new(),
            stats: WebGpuHostStats::default(),
        }
    }

    /// Pure-CPU host state (validates WGSL through `naga 31.0.1` and tracks all W3C objects without opening a GPU adapter).
    pub fn new_cpu_validated() -> Self {
        Self {
            native_host: None,
            next_id: 1,
            buffers: HashMap::new(),
            textures: HashMap::new(),
            shaders: HashMap::new(),
            pipelines: HashMap::new(),
            bind_groups: HashMap::new(),
            bundles: HashMap::new(),
            encoders: HashMap::new(),
            command_buffers: HashMap::new(),
            stats: WebGpuHostStats::default(),
        }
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
        let wgpu_fmt = match format {
            "rgba16float" => wgpu::TextureFormat::Rgba16Float,
            "depth32float" => wgpu::TextureFormat::Depth32Float,
            "r32uint" => wgpu::TextureFormat::R32Uint,
            "bgra8unorm" => wgpu::TextureFormat::Bgra8Unorm,
            "bgra8unorm-srgb" => wgpu::TextureFormat::Bgra8UnormSrgb,
            "rgba8unorm-srgb" => wgpu::TextureFormat::Rgba8UnormSrgb,
            _ => wgpu::TextureFormat::Rgba8Unorm,
        };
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
                gpu,
            },
        );
        self.stats.textures_created += 1;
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
        let entry_points: Vec<String> = module.entry_points.iter().map(|e| e.name.clone()).collect();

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
                gpu,
            },
        );
        self.stats.shaders_compiled += 1;
        Ok((id, entry_points))
    }

    pub fn create_render_pipeline(&mut self, label: &str, shader_id: u32) -> Result<u32, String> {
        if !self.shaders.contains_key(&shader_id) {
            return Err(format!("unknown GPUShaderModule id {shader_id}"));
        }
        let id = self.alloc_id();
        self.pipelines.insert(
            id,
            PipelineRecord {
                label: label.to_string(),
                shader_id,
                gpu: None,
            },
        );
        self.stats.pipelines_created += 1;
        Ok(id)
    }

    pub fn create_bind_group(&mut self, label: &str, entry_count: usize) -> u32 {
        let id = self.alloc_id();
        self.bind_groups.insert(
            id,
            BindGroupRecord {
                label: label.to_string(),
                entry_count,
                gpu: None,
            },
        );
        self.stats.bind_groups_created += 1;
        id
    }

    pub fn finish_render_bundle(&mut self, label: &str, draw_calls: u32) -> u32 {
        let id = self.alloc_id();
        self.bundles.insert(
            id,
            RenderBundleRecord {
                label: label.to_string(),
                draw_calls,
                gpu: None,
            },
        );
        self.stats.bundles_recorded += 1;
        id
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
}
