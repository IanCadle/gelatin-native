//! Native `wgpu 31.0.1` + `winit 0.30` renderer host, offscreen headless target,
//! `GPURenderBundle` replay cache, hardware `TIMESTAMP_QUERY` pool, PNG readback,
//! and thin W3C WebGPU-compatible command surface.

use std::collections::HashMap;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

/// Swapchain presentation mode selection (`Immediate` for uncapped benchmarks, `Fifo` for interactive).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwapchainMode {
    Immediate,
    Fifo,
}

impl SwapchainMode {
    pub fn to_wgpu(self) -> wgpu::PresentMode {
        match self {
            Self::Immediate => wgpu::PresentMode::Immediate,
            Self::Fifo => wgpu::PresentMode::Fifo,
        }
    }
}

/// Parse CLI `--backend <vulkan|dx12|metal|gl|auto>` into an explicit `wgpu::Backends` mask (`None` = env/PRIMARY).
pub fn parse_backend(s: &str) -> Result<Option<wgpu::Backends>, String> {
    match s.to_ascii_lowercase().as_str() {
        "auto" | "default" => Ok(None),
        "vulkan" | "vk" => Ok(Some(wgpu::Backends::VULKAN)),
        "dx12" | "d3d12" => Ok(Some(wgpu::Backends::DX12)),
        "metal" | "mtl" => Ok(Some(wgpu::Backends::METAL)),
        "gl" | "opengl" => Ok(Some(wgpu::Backends::GL)),
        other => Err(format!(
            "unknown --backend '{other}' (expected: auto | vulkan | dx12 | metal | gl)"
        )),
    }
}

/// Host initialization parameters shared across headless and windowed runs.
#[derive(Clone, Debug)]
pub struct HostConfig {
    pub width: u32,
    pub height: u32,
    pub present_mode: SwapchainMode,
    pub title: String,
    pub require_timestamps: bool,
    pub color_format: wgpu::TextureFormat,
    /// Optional explicit backend override (`None` respects `WGPU_BACKEND` env var, falling back to `Backends::PRIMARY`).
    pub backend: Option<wgpu::Backends>,
}

impl Default for HostConfig {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            present_mode: SwapchainMode::Immediate,
            title: String::from("Gelatin Native"),
            require_timestamps: false,
            color_format: wgpu::TextureFormat::Rgba8UnormSrgb,
            backend: None,
        }
    }
}

/// Hardware GPU + CPU timing metrics captured per frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameTimingReport {
    pub frame_index: u32,
    pub cpu_encode_ms: f64,
    pub gpu_pass_ms: Option<f64>,
}

/// Hardware `TIMESTAMP_QUERY` query pool resolving exact GPU pass duration in milliseconds.
pub struct GpuTimestampPool {
    query_set: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    capacity: u32,
    timestamp_period_ns: f32,
}

impl GpuTimestampPool {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, capacity: u32) -> Self {
        let cap = capacity.max(2);
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("gelatin_timestamp_queries"),
            ty: wgpu::QueryType::Timestamp,
            count: cap,
        });
        let byte_size = (cap as u64) * 8;
        let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gelatin_timestamp_resolve"),
            size: byte_size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gelatin_timestamp_readback"),
            size: byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            query_set,
            resolve_buf,
            readback_buf,
            capacity: cap,
            timestamp_period_ns: queue.get_timestamp_period(),
        }
    }

    pub fn pass_writes(&self, start_slot: u32, end_slot: u32) -> wgpu::RenderPassTimestampWrites<'_> {
        wgpu::RenderPassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(start_slot),
            end_of_pass_write_index: Some(end_slot),
        }
    }

    pub fn resolve(&self, encoder: &mut wgpu::CommandEncoder, count: u32) {
        let n = count.min(self.capacity);
        encoder.resolve_query_set(&self.query_set, 0..n, &self.resolve_buf, 0);
        encoder.copy_buffer_to_buffer(&self.resolve_buf, 0, &self.readback_buf, 0, (n as u64) * 8);
    }

    pub fn read_pass_ms(&self, device: &wgpu::Device, start_slot: u32, end_slot: u32) -> Option<f64> {
        self.read_passes_ms(device, &[(start_slot, end_slot)])
    }

    /// Map timestamp readback once and sum durations of all `(start_slot, end_slot)` passes in milliseconds.
    pub fn read_passes_ms(&self, device: &wgpu::Device, ranges: &[(u32, u32)]) -> Option<f64> {
        let slice = self.readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let ok = rx.recv().ok()?.is_ok();
        if !ok {
            return None;
        }
        let data = slice.get_mapped_range().ok()?;
        let ticks: &[u64] = bytemuck::cast_slice(&data);
        let mut total_ns = 0.0f64;
        for &(start_slot, end_slot) in ranges {
            let t0 = *ticks.get(start_slot as usize)?;
            let t1 = *ticks.get(end_slot as usize)?;
            total_ns += (t1.saturating_sub(t0) as f64) * (self.timestamp_period_ns as f64);
        }
        drop(data);
        self.readback_buf.unmap();
        Some(total_ns * 1e-6)
    }
}

/// Offscreen color + Reversed-Z `Depth32Float` render target with aligned PNG readback buffer.
pub struct OffscreenTarget {
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
    pub color_tex: wgpu::Texture,
    pub color_view: wgpu::TextureView,
    pub depth_tex: wgpu::Texture,
    pub depth_view: wgpu::TextureView,
    pub bytes_per_row: u32,
    pub readback_buf: wgpu::Buffer,
}

impl OffscreenTarget {
    pub fn new(device: &wgpu::Device, width: u32, height: u32, format: wgpu::TextureFormat) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gelatin_offscreen_color"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gelatin_offscreen_depth_rz"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let unpadded = w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let bytes_per_row = (unpadded + align - 1) & !(align - 1);
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gelatin_offscreen_readback"),
            size: (bytes_per_row as u64) * (h as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        Self {
            width: w,
            height: h,
            format,
            color_tex,
            color_view,
            depth_tex,
            depth_view,
            bytes_per_row,
            readback_buf,
        }
    }

    pub fn encode_copy_to_readback(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Synchronously maps and unpads `Rgba8` pixel rows from the GPU readback buffer.
    pub fn readback_rgba8(&self, device: &wgpu::Device) -> Result<Vec<u8>, String> {
        let slice = self.readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| format!("readback channel error: {e}"))?
            .map_err(|e| format!("readback map error: {e}"))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("readback get_mapped_range error: {e}"))?;
        let row_bytes = (self.width * 4) as usize;
        let stride = self.bytes_per_row as usize;
        let mut pixels = vec![0u8; row_bytes * (self.height as usize)];
        for y in 0..(self.height as usize) {
            let src = &mapped[y * stride..y * stride + row_bytes];
            pixels[y * row_bytes..(y + 1) * row_bytes].copy_from_slice(src);
        }
        drop(mapped);
        self.readback_buf.unmap();
        Ok(pixels)
    }
}

/// Reusable `GPURenderBundle` cache keyed by pass label for zero-CPU-overhead static draw replay.
#[derive(Default)]
pub struct RenderBundleCache {
    bundles: HashMap<String, wgpu::RenderBundle>,
}

impl RenderBundleCache {
    pub fn new() -> Self {
        Self { bundles: HashMap::new() }
    }

    pub fn insert(&mut self, key: impl Into<String>, bundle: wgpu::RenderBundle) {
        self.bundles.insert(key.into(), bundle);
    }

    pub fn get(&self, key: &str) -> Option<&wgpu::RenderBundle> {
        self.bundles.get(key)
    }

    pub fn clear(&mut self) {
        self.bundles.clear();
    }

    pub fn len(&self) -> usize {
        self.bundles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bundles.is_empty()
    }
}

/// Thin W3C WebGPU-aligned native host owning `Instance`, `Adapter`, `Device`, `Queue`,
/// optional hardware `GpuTimestampPool`, and `RenderBundleCache`.
pub struct NativeHost {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub adapter_info: wgpu::AdapterInfo,
    pub adapter_limits: wgpu::Limits,
    pub device_limits: wgpu::Limits,
    pub device_features: wgpu::Features,
    pub ray_query_enabled: bool,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub timestamps: Option<GpuTimestampPool>,
    pub bundle_cache: RenderBundleCache,
}

impl NativeHost {
    fn create_instance_for_backends(backends: wgpu::Backends) -> wgpu::Instance {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = backends;
        wgpu::Instance::new(desc)
    }

    pub fn create_instance(config: &HostConfig) -> wgpu::Instance {
        let backends = config
            .backend
            .or_else(wgpu::Backends::from_env)
            .unwrap_or_else(|| {
                #[cfg(target_os = "windows")]
                {
                    // Prefer Vulkan 1.2+ on Windows for in-process Naga SPIR-V ray queries
                    // with zero proprietary dxil.dll dependency (falls back to PRIMARY if unavailable).
                    wgpu::Backends::VULKAN | wgpu::Backends::DX12
                }
                #[cfg(not(target_os = "windows"))]
                {
                    wgpu::Backends::PRIMARY
                }
            });
        Self::create_instance_for_backends(backends)
    }

    /// Initialize a headless offscreen `wgpu 31.0.1` device (Vulkan-first on Windows auto, D3D12 / Metal).
    pub fn new_headless(config: &HostConfig) -> Result<Self, String> {
        #[cfg(target_os = "windows")]
        if config.backend.is_none() && std::env::var_os("WGPU_BACKEND").is_none() {
            let vk_inst = Self::create_instance_for_backends(wgpu::Backends::VULKAN);
            if let Ok(host) = Self::from_instance_and_surface(vk_inst, None, config) {
                return Ok(host);
            }
        }
        let instance = Self::create_instance(config);
        Self::from_instance_and_surface(instance, None, config)
    }

    /// Build requested device limits clamped to adapter capabilities (matching Gelatin's desktop caps:
    /// up to 2 GiB buffers, 1 GiB storage bindings, 32 sampled textures, 2048 array layers, plus
    /// acceleration structure limits when hardware ray queries are enabled).
    pub fn build_requested_limits(adapter_limits: &wgpu::Limits, enable_ray_query: bool) -> wgpu::Limits {
        let mut lim = wgpu::Limits::default();
        lim.max_texture_dimension_1d = adapter_limits.max_texture_dimension_1d.min(16384).max(lim.max_texture_dimension_1d);
        lim.max_texture_dimension_2d = adapter_limits.max_texture_dimension_2d.min(16384).max(lim.max_texture_dimension_2d);
        lim.max_texture_dimension_3d = adapter_limits.max_texture_dimension_3d.min(2048).max(lim.max_texture_dimension_3d);
        lim.max_texture_array_layers = adapter_limits.max_texture_array_layers.min(2048).max(lim.max_texture_array_layers);
        lim.max_bind_groups = adapter_limits.max_bind_groups.min(8).max(lim.max_bind_groups);
        lim.max_bindings_per_bind_group = adapter_limits.max_bindings_per_bind_group.min(1000).max(lim.max_bindings_per_bind_group);
        lim.max_sampled_textures_per_shader_stage = adapter_limits
            .max_sampled_textures_per_shader_stage
            .min(32)
            .max(lim.max_sampled_textures_per_shader_stage);
        lim.max_samplers_per_shader_stage = adapter_limits
            .max_samplers_per_shader_stage
            .min(32)
            .max(lim.max_samplers_per_shader_stage);
        lim.max_storage_buffers_per_shader_stage = adapter_limits
            .max_storage_buffers_per_shader_stage
            .min(16)
            .max(lim.max_storage_buffers_per_shader_stage);
        lim.max_storage_textures_per_shader_stage = adapter_limits
            .max_storage_textures_per_shader_stage
            .min(8)
            .max(lim.max_storage_textures_per_shader_stage);
        lim.max_uniform_buffers_per_shader_stage = adapter_limits
            .max_uniform_buffers_per_shader_stage
            .min(16)
            .max(lim.max_uniform_buffers_per_shader_stage);
        lim.max_uniform_buffer_binding_size = adapter_limits
            .max_uniform_buffer_binding_size
            .min(65536)
            .max(lim.max_uniform_buffer_binding_size);
        lim.max_storage_buffer_binding_size = adapter_limits
            .max_storage_buffer_binding_size
            .min(1024 * 1024 * 1024)
            .max(lim.max_storage_buffer_binding_size);
        lim.max_buffer_size = adapter_limits
            .max_buffer_size
            .min(2 * 1024 * 1024 * 1024)
            .max(lim.max_buffer_size);
        lim.max_compute_workgroup_storage_size = adapter_limits
            .max_compute_workgroup_storage_size
            .min(65536)
            .max(lim.max_compute_workgroup_storage_size);
        lim.max_compute_invocations_per_workgroup = adapter_limits
            .max_compute_invocations_per_workgroup
            .min(1024)
            .max(lim.max_compute_invocations_per_workgroup);
        lim.max_compute_workgroup_size_x = adapter_limits.max_compute_workgroup_size_x.min(1024).max(lim.max_compute_workgroup_size_x);
        lim.max_compute_workgroup_size_y = adapter_limits.max_compute_workgroup_size_y.min(1024).max(lim.max_compute_workgroup_size_y);
        lim.max_compute_workgroup_size_z = adapter_limits.max_compute_workgroup_size_z.min(64).max(lim.max_compute_workgroup_size_z);
        lim.max_compute_workgroups_per_dimension = adapter_limits
            .max_compute_workgroups_per_dimension
            .min(65535)
            .max(lim.max_compute_workgroups_per_dimension);
        lim.max_color_attachments = adapter_limits.max_color_attachments.min(8).max(lim.max_color_attachments);
        lim.max_color_attachment_bytes_per_sample = adapter_limits
            .max_color_attachment_bytes_per_sample
            .min(64)
            .max(lim.max_color_attachment_bytes_per_sample);
        lim.min_uniform_buffer_offset_alignment = adapter_limits.min_uniform_buffer_offset_alignment;
        lim.min_storage_buffer_offset_alignment = adapter_limits.min_storage_buffer_offset_alignment;
        if enable_ray_query {
            lim = lim.using_acceleration_structure_values(adapter_limits.clone());
        }
        lim
    }

    pub fn from_instance_and_surface(
        instance: wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'_>>,
        config: &HostConfig,
    ) -> Result<Self, String> {
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface,
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("wgpu request_adapter failed: {e}"))?;

        let adapter_info = adapter.get_info();
        let adapter_limits = adapter.limits();
        let supported = adapter.features();
        let mut required_features = wgpu::Features::empty();

        let has_timestamps = supported.contains(wgpu::Features::TIMESTAMP_QUERY);
        if has_timestamps {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        } else if config.require_timestamps {
            return Err(format!(
                "adapter '{}' lacks TIMESTAMP_QUERY feature",
                adapter_info.name
            ));
        }

        // Request standard Gelatin Policy-R1 optional features when supported by the adapter.
        for feat in [
            wgpu::Features::TEXTURE_COMPRESSION_BC,
            wgpu::Features::TEXTURE_COMPRESSION_ETC2,
            wgpu::Features::TEXTURE_COMPRESSION_ASTC,
            wgpu::Features::SHADER_F16,
            wgpu::Features::SUBGROUP,
        ] {
            if supported.contains(feat) {
                required_features |= feat;
            }
        }

        // Enable hardware ray queries (`enable wgpu_ray_query;`) when supported and not disabled.
        let disable_rq = std::env::var("GELATIN_DISABLE_RAY_QUERY")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let ray_query_enabled =
            !disable_rq && supported.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);
        if ray_query_enabled {
            required_features |= wgpu::Features::EXPERIMENTAL_RAY_QUERY;
        }

        let required_limits = Self::build_requested_limits(&adapter_limits, ray_query_enabled);
        let experimental_features = if ray_query_enabled {
            unsafe { wgpu::ExperimentalFeatures::enabled() }
        } else {
            wgpu::ExperimentalFeatures::disabled()
        };

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("gelatin_native_device"),
            required_features,
            required_limits,
            experimental_features,
            ..Default::default()
        }))
        .map_err(|e| format!("wgpu request_device failed: {e}"))?;

        let device_limits = device.limits();
        let device_features = device.features();

        let timestamps = if has_timestamps {
            Some(GpuTimestampPool::new(&device, &queue, 16))
        } else {
            None
        };

        Ok(Self {
            instance,
            adapter,
            adapter_info,
            adapter_limits,
            device_limits,
            device_features,
            ray_query_enabled,
            device,
            queue,
            timestamps,
            bundle_cache: RenderBundleCache::new(),
        })
    }

    /// Initialize a windowed `NativeHost` + configured `wgpu::Surface<'static>` (Windows Vulkan-first
    /// when `config.backend` is `None` and `WGPU_BACKEND` is unset).
    pub fn new_for_window(
        window: Arc<Window>,
        config: &HostConfig,
    ) -> Result<(Self, wgpu::Surface<'static>, wgpu::SurfaceConfiguration), String> {
        let init_with = |instance: wgpu::Instance| -> Result<(Self, wgpu::Surface<'static>, wgpu::SurfaceConfiguration), String> {
            let surface = instance
                .create_surface(window.clone())
                .map_err(|e| format!("wgpu create_surface failed: {e}"))?;
            let host = Self::from_instance_and_surface(instance, Some(&surface), config)?;
            let caps = surface.get_capabilities(&host.adapter);
            let sz = window.inner_size();
            let mut sc = surface
                .get_default_config(&host.adapter, sz.width.max(1), sz.height.max(1))
                .ok_or_else(|| String::from("surface incompatible with selected adapter"))?;
            // Prefer non-sRGB BGRA/RGBA8 format matching navigator.gpu.getPreferredCanvasFormat()
            // so Gelatin's AgX composite shader outputs sRGB once without double-gamma.
            if let Some(fmt) = caps.formats.iter().copied().find(|f| {
                matches!(
                    f,
                    wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm
                )
            }) {
                sc.format = fmt;
            }
            sc.usage |= caps.usages & (wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST);
            let desired_pm = config.present_mode.to_wgpu();
            if caps.present_modes.contains(&desired_pm) {
                sc.present_mode = desired_pm;
            }
            sc.desired_maximum_frame_latency = 2;
            surface.configure(&host.device, &sc);
            Ok((host, surface, sc))
        };

        #[cfg(target_os = "windows")]
        if config.backend.is_none() && std::env::var_os("WGPU_BACKEND").is_none() {
            if let Ok(ok) = init_with(Self::create_instance_for_backends(wgpu::Backends::VULKAN)) {
                return Ok(ok);
            }
        }
        init_with(Self::create_instance(config))
    }

    /// Create a WGSL `ShaderModule` (thin W3C WebGPU surface).
    pub fn create_shader_module(&self, label: &str, wgsl: &str) -> wgpu::ShaderModule {
        self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        })
    }

    /// Allocate & upload a GPU buffer directly from raw bytes (zero-copy staging via `queue.write_buffer`).
    pub fn create_buffer_with_bytes(&self, label: &str, bytes: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let size = (bytes.len().max(16) as u64 + 3) & !3;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !bytes.is_empty() {
            self.queue.write_buffer(&buf, 0, bytes);
        }
        buf
    }

    /// Create a `RenderBundleEncoder` matching an `OffscreenTarget` or swapchain format.
    pub fn create_render_bundle_encoder<'a>(
        &'a self,
        label: &'a str,
        color_format: wgpu::TextureFormat,
        depth_format: Option<wgpu::TextureFormat>,
    ) -> wgpu::RenderBundleEncoder<'a> {
        let color_formats = [Some(color_format)];
        self.device.create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
            label: Some(label),
            color_formats: &color_formats,
            depth_stencil: depth_format.map(|format| wgpu::RenderBundleDepthStencil {
                format,
                depth_read_only: false,
                stencil_read_only: false,
            }),
            sample_count: 1,
            multiview: None,
        })
    }

    /// Execute a timed headless offscreen render pass (replaying any cached `GPURenderBundle`s)
    /// and optionally read back the final RGBA8 image to PNG.
    pub fn render_offscreen_clear_and_bundles(
        &self,
        target: &OffscreenTarget,
        clear_color: wgpu::Color,
        bundle_keys: &[&str],
        frame_index: u32,
        readback_png: Option<&Path>,
    ) -> Result<FrameTimingReport, String> {
        let t0 = Instant::now();
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gelatin_offscreen_encoder"),
        });

        {
            let ts_writes = self.timestamps.as_ref().map(|tp| tp.pass_writes(0, 1));
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gelatin_main_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0), // Reversed-Z far plane = 0.0
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: ts_writes,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            for key in bundle_keys {
                if let Some(bundle) = self.bundle_cache.get(key) {
                    rpass.execute_bundles(std::iter::once(bundle));
                }
            }
        }

        if let Some(tp) = &self.timestamps {
            tp.resolve(&mut encoder, 2);
        }
        if readback_png.is_some() {
            target.encode_copy_to_readback(&mut encoder);
        }

        let cpu_encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.queue.submit(std::iter::once(encoder.finish()));

        let gpu_pass_ms = self
            .timestamps
            .as_ref()
            .and_then(|tp| tp.read_pass_ms(&self.device, 0, 1));

        if let Some(out_path) = readback_png {
            let rgba = target.readback_rgba8(&self.device)?;
            write_rgba8_png(out_path, target.width, target.height, &rgba)?;
        }

        Ok(FrameTimingReport {
            frame_index,
            cpu_encode_ms,
            gpu_pass_ms,
        })
    }

    /// Launch a `winit 0.30` windowed benchmark/preview loop configured with `PresentMode::Immediate`
    /// (for uncapped benchmarking) or `Fifo`, executing up to `max_frames` frames.
    pub fn run_windowed(config: HostConfig, max_frames: u32) -> Result<Vec<FrameTimingReport>, String> {
        let event_loop = EventLoop::new().map_err(|e| format!("winit EventLoop error: {e}"))?;
        event_loop.set_control_flow(ControlFlow::Poll);
        let mut app = WindowedBenchApp {
            config,
            max_frames,
            window: None,
            surface: None,
            surface_config: None,
            host: None,
            reports: Vec::new(),
            init_error: None,
        };
        event_loop
            .run_app(&mut app)
            .map_err(|e| format!("winit run_app error: {e}"))?;
        if let Some(err) = app.init_error {
            return Err(err);
        }
        Ok(app.reports)
    }
}

struct WindowedBenchApp {
    config: HostConfig,
    max_frames: u32,
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    surface_config: Option<wgpu::SurfaceConfiguration>,
    host: Option<NativeHost>,
    reports: Vec<FrameTimingReport>,
    init_error: Option<String>,
}

impl ApplicationHandler for WindowedBenchApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(self.config.title.clone())
            .with_inner_size(PhysicalSize::new(self.config.width, self.config.height));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                self.init_error = Some(format!("winit create_window failed: {e}"));
                event_loop.exit();
                return;
            }
        };
        let instance = NativeHost::create_instance(&self.config);
        let surface = match instance.create_surface(window.clone()) {
            Ok(s) => s,
            Err(e) => {
                self.init_error = Some(format!("wgpu create_surface failed: {e}"));
                event_loop.exit();
                return;
            }
        };
        let host = match NativeHost::from_instance_and_surface(instance, Some(&surface), &self.config) {
            Ok(h) => h,
            Err(e) => {
                self.init_error = Some(e);
                event_loop.exit();
                return;
            }
        };
        let caps = surface.get_capabilities(&host.adapter);
        let sz = window.inner_size();
        let mut sc = match surface.get_default_config(&host.adapter, sz.width.max(1), sz.height.max(1)) {
            Some(c) => c,
            None => {
                self.init_error = Some("surface incompatible with selected adapter".into());
                event_loop.exit();
                return;
            }
        };
        let desired_pm = self.config.present_mode.to_wgpu();
        if caps.present_modes.contains(&desired_pm) {
            sc.present_mode = desired_pm;
        }
        sc.desired_maximum_frame_latency = 2;
        surface.configure(&host.device, &sc);
        self.window = Some(window);
        self.surface = Some(surface);
        self.surface_config = Some(sc);
        self.host = Some(host);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if let (Some(surface), Some(sc), Some(host)) = (&self.surface, &mut self.surface_config, &self.host) {
                    if new_size.width > 0 && new_size.height > 0 {
                        sc.width = new_size.width;
                        sc.height = new_size.height;
                        surface.configure(&host.device, sc);
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                if let (Some(surface), Some(sc), Some(host), Some(window)) =
                    (&self.surface, &self.surface_config, &self.host, &self.window)
                {
                    let frame_idx = self.reports.len() as u32;
                    let t0 = Instant::now();
                    let frame = match surface.get_current_texture() {
                        wgpu::CurrentSurfaceTexture::Success(tex)
                        | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
                        wgpu::CurrentSurfaceTexture::Outdated => {
                            surface.configure(&host.device, sc);
                            return;
                        }
                        wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => return,
                        _ => {
                            event_loop.exit();
                            return;
                        }
                    };
                    let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
                    let mut encoder = host.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("gelatin_swapchain_encoder"),
                    });
                    {
                        let ts = host.timestamps.as_ref().map(|tp| tp.pass_writes(0, 1));
                        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("gelatin_swapchain_pass"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.04, g: 0.06, b: 0.09, a: 1.0 }),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: ts,
                            occlusion_query_set: None,
                            multiview_mask: None,
                        });
                    }
                    if let Some(tp) = &host.timestamps {
                        tp.resolve(&mut encoder, 2);
                    }
                    let cpu_encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    host.queue.submit(std::iter::once(encoder.finish()));
                    host.queue.present(frame);
                    let gpu_pass_ms = host
                        .timestamps
                        .as_ref()
                        .and_then(|tp| tp.read_pass_ms(&host.device, 0, 1));
                    self.reports.push(FrameTimingReport {
                        frame_index: frame_idx,
                        cpu_encode_ms,
                        gpu_pass_ms,
                    });
                    if self.max_frames > 0 && self.reports.len() >= self.max_frames as usize {
                        event_loop.exit();
                    } else {
                        window.request_redraw();
                    }
                }
            }
            _ => {}
        }
    }
}

/// Encode tightly-packed `RGBA8` pixel data into a standard PNG file.
pub fn write_rgba8_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
    let expected = (width as usize) * (height as usize) * 4;
    if rgba.len() < expected {
        return Err(format!(
            "RGBA8 buffer too small: got {} bytes, expected {}",
            rgba.len(),
            expected
        ));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
        }
    }
    let file = File::create(path).map_err(|e| format!("create {} failed: {e}", path.display()))?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|e| format!("png write_header failed: {e}"))?;
    writer
        .write_image_data(&rgba[..expected])
        .map_err(|e| format!("png write_image_data failed: {e}"))?;
    Ok(())
}
