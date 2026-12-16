//! Real `wgpu 31.0.1` Metal Surface + Headless Offscreen GPU Backend for `gelatin-mobile-ios`.
//!
//! - On Apple targets (`target_os = "ios"` / `target_os = "macos"`): wraps Swift/UIKit's
//!   `CAMetalLayer *` via `wgpu::SurfaceTargetUnsafe::CoreAnimationLayer(layer)` on `Backends::METAL`,
//!   configures a `Fifo` swapchain, encodes canonical Gelatin WGSL render passes via
//!   `gelatin_wgpu_host::pipelines::SceneRenderSession`, and presents every frame.
//! - On ALL targets (Windows/Linux/macOS/iOS headless verification): acquires a real `wgpu::Device`
//!   + `OffscreenTarget` (`Rgba8UnormSrgb` + Reversed-Z `Depth32Float`) with live `on_uncaptured_error`
//!   validation tracking, hardware `TIMESTAMP_QUERY` GPU timing, and RGBA8 pixel readback.

#[cfg(any(target_os = "ios", target_os = "macos"))]
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use gelatin_wgpu_host::host::{GpuTimestampPool, OffscreenTarget};
use gelatin_wgpu_host::pipelines::SceneRenderSession;
use gelatin_wgpu_host::scenes::BenchScene;

/// Live metrics captured from a genuine `wgpu` GPU frame submission.
#[derive(Clone, Debug)]
pub struct IosFrameMetrics {
    pub rendered_frames: u64,
    pub cpu_ms: f64,
    pub gpu_ms: Option<f64>,
    pub vram_mib: f64,
    pub validation_errors: u32,
    pub backend: &'static str,
    pub render_mode: &'static str,
    pub adapter_name: String,
    pub vertices: usize,
    pub triangles: usize,
    pub rapier_contacts: usize,
}

enum IosRenderTarget {
    #[cfg(any(target_os = "ios", target_os = "macos"))]
    MetalSurface {
        surface: wgpu::Surface<'static>,
        config: wgpu::SurfaceConfiguration,
    },
    Headless(OffscreenTarget),
}

/// Live `wgpu 31.0.1` renderer driving canonical Gelatin WGSL pipelines on iOS Metal or headless GPU.
pub struct IosGpuBackend {
    _instance: wgpu::Instance,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: wgpu::AdapterInfo,
    timestamps: Option<GpuTimestampPool>,
    validation_errors: Arc<AtomicU32>,
    last_error_message: Arc<Mutex<Option<String>>>,
    target: IosRenderTarget,
    session: SceneRenderSession,
    rendered_frames: u64,
    last_cpu_ms: f64,
    last_gpu_ms: Option<f64>,
    has_readback_frame: bool,
}

fn backend_str(backend: wgpu::Backend) -> &'static str {
    match backend {
        wgpu::Backend::Metal => "metal",
        wgpu::Backend::Vulkan => "vulkan",
        wgpu::Backend::Dx12 => "dx12",
        wgpu::Backend::Gl => "gl",
        wgpu::Backend::BrowserWebGpu => "webgpu",
        wgpu::Backend::Noop => "noop",
    }
}

fn create_instance(backends: wgpu::Backends, validation_layers: bool) -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    desc.flags = if validation_layers {
        wgpu::InstanceFlags::VALIDATION
    } else {
        wgpu::InstanceFlags::empty()
    };
    wgpu::Instance::new(desc)
}

fn request_device_with_error_hook(
    adapter: &wgpu::Adapter,
) -> Result<
    (
        wgpu::Device,
        wgpu::Queue,
        Option<GpuTimestampPool>,
        Arc<AtomicU32>,
        Arc<Mutex<Option<String>>>,
    ),
    String,
> {
    let supported = adapter.features();
    let has_timestamps = supported.contains(wgpu::Features::TIMESTAMP_QUERY);
    let mut required_features = wgpu::Features::empty();
    if has_timestamps {
        required_features |= wgpu::Features::TIMESTAMP_QUERY;
    }

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("gelatin_ios_wgpu_device"),
        required_features,
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .map_err(|e| format!("wgpu request_device failed: {e}"))?;

    let validation_errors = Arc::new(AtomicU32::new(0));
    let last_error_message = Arc::new(Mutex::new(None));
    {
        let errs = Arc::clone(&validation_errors);
        let msg = Arc::clone(&last_error_message);
        device.on_uncaptured_error(Arc::new(move |err: wgpu::Error| {
            errs.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut guard) = msg.lock() {
                *guard = Some(err.to_string());
            }
        }));
    }

    let timestamps = if has_timestamps {
        Some(GpuTimestampPool::new(&device, &queue, 16))
    } else {
        None
    };

    Ok((device, queue, timestamps, validation_errors, last_error_message))
}

impl IosGpuBackend {
    /// Attach to a real Apple `CAMetalLayer *` via `wgpu 31.0.1` `Backends::METAL`.
    ///
    /// # Safety
    /// `layer` must be a valid non-null `CAMetalLayer *` owned by the hosting UIView/NSView for the
    /// lifetime of this backend (or until replaced/dropped).
    #[cfg(any(target_os = "ios", target_os = "macos"))]
    pub unsafe fn new_metal_layer(
        layer: *mut c_void,
        scene: BenchScene,
        width: u32,
        height: u32,
        validation_layers: bool,
    ) -> Result<Self, String> {
        if layer.is_null() {
            return Err("CAMetalLayer pointer is null".to_string());
        }
        let w = width.max(1);
        let h = height.max(1);
        let instance = create_instance(wgpu::Backends::METAL, validation_layers);
        let surface = instance
            .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::CoreAnimationLayer(layer))
            .map_err(|e| format!("wgpu create_surface_unsafe(CoreAnimationLayer) failed: {e}"))?;

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: Some(&surface),
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("wgpu Metal request_adapter failed: {e}"))?;

        let adapter_info = adapter.get_info();
        let (device, queue, timestamps, validation_errors, last_error_message) =
            request_device_with_error_hook(&adapter)?;

        let caps = surface.get_capabilities(&adapter);
        let format = if caps.formats.contains(&wgpu::TextureFormat::Bgra8UnormSrgb) {
            wgpu::TextureFormat::Bgra8UnormSrgb
        } else if let Some(&srgb) = caps.formats.iter().find(|f| {
            matches!(
                f,
                wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Rgba8UnormSrgb
            )
        }) {
            srgb
        } else {
            caps.formats
                .first()
                .copied()
                .ok_or_else(|| "Metal surface reported zero supported formats".to_string())?
        };
        let alpha_mode = caps
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Opaque);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: w,
            height: h,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: Vec::new(),
        };
        surface.configure(&device, &config);

        let session = SceneRenderSession::new(&device, &queue, scene, w, h, format)?;

        Ok(Self {
            _instance: instance,
            device,
            queue,
            adapter_info,
            timestamps,
            validation_errors,
            last_error_message,
            target: IosRenderTarget::MetalSurface { surface, config },
            session,
            rendered_frames: 0,
            last_cpu_ms: 0.0,
            last_gpu_ms: None,
            has_readback_frame: false,
        })
    }

    /// Initialize a real offscreen headless `wgpu 31.0.1` device + `Rgba8UnormSrgb`/`Depth32Float`
    /// render target (runs on Windows/Linux/macOS CI and headless iOS verification).
    pub fn new_headless(
        scene: BenchScene,
        width: u32,
        height: u32,
        validation_layers: bool,
    ) -> Result<Self, String> {
        let w = width.max(1);
        let h = height.max(1);
        #[cfg(any(target_os = "ios", target_os = "macos"))]
        let backends = wgpu::Backends::METAL;
        #[cfg(not(any(target_os = "ios", target_os = "macos")))]
        let backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY);

        let instance = create_instance(backends, validation_layers);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .or_else(|_| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                force_fallback_adapter: true,
                compatible_surface: None,
                apply_limit_buckets: false,
            }))
        })
        .map_err(|e| format!("wgpu headless request_adapter failed: {e}"))?;

        let adapter_info = adapter.get_info();
        let (device, queue, timestamps, validation_errors, last_error_message) =
            request_device_with_error_hook(&adapter)?;

        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let offscreen = OffscreenTarget::new(&device, w, h, format);
        let session = SceneRenderSession::new(&device, &queue, scene, w, h, format)?;

        Ok(Self {
            _instance: instance,
            device,
            queue,
            adapter_info,
            timestamps,
            validation_errors,
            last_error_message,
            target: IosRenderTarget::Headless(offscreen),
            session,
            rendered_frames: 0,
            last_cpu_ms: 0.0,
            last_gpu_ms: None,
            has_readback_frame: false,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        match &mut self.target {
            #[cfg(any(target_os = "ios", target_os = "macos"))]
            IosRenderTarget::MetalSurface { surface, config } => {
                if config.width != w || config.height != h {
                    config.width = w;
                    config.height = h;
                    surface.configure(&self.device, config);
                }
            }
            IosRenderTarget::Headless(offscreen) => {
                if offscreen.width != w || offscreen.height != h {
                    *offscreen = OffscreenTarget::new(&self.device, w, h, offscreen.format);
                    self.has_readback_frame = false;
                }
            }
        }
        self.session.resize(&self.device, &self.queue, w, h);
    }

    /// Execute one real `wgpu 31.0.1` frame (uniform update, render pass(es), submit, and present/readback copy).
    pub fn render_frame(&mut self, dt_sec: f32) -> Result<IosFrameMetrics, String> {
        let t0 = Instant::now();
        self.session.update_frame(&self.queue, dt_sec);

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gelatin_ios_frame_enc"),
        });

        let ts_slots: u32;
        match &mut self.target {
            #[cfg(any(target_os = "ios", target_os = "macos"))]
            IosRenderTarget::MetalSurface { surface, config } => {
                let frame = match surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(tex)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
                    wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                        surface.configure(&self.device, config);
                        match surface.get_current_texture() {
                            wgpu::CurrentSurfaceTexture::Success(tex)
                            | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
                            other => {
                                return Err(format!(
                                    "Metal surface get_current_texture retry failed: {other:?}"
                                ))
                            }
                        }
                    }
                    wgpu::CurrentSurfaceTexture::Timeout
                    | wgpu::CurrentSurfaceTexture::Occluded => {
                        return Err("Metal surface temporarily occluded or timed out".to_string());
                    }
                    other => {
                        return Err(format!("Metal surface get_current_texture error: {other:?}"));
                    }
                };
                let view = frame
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                ts_slots = self
                    .session
                    .encode_frame(&mut enc, &view, self.timestamps.as_ref());
                if ts_slots > 0 {
                    if let Some(tp) = &self.timestamps {
                        tp.resolve(&mut enc, ts_slots);
                    }
                }
                self.last_cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.queue.submit(std::iter::once(enc.finish()));
                self.queue.present(frame);
            }
            IosRenderTarget::Headless(offscreen) => {
                ts_slots = self
                    .session
                    .encode_frame(&mut enc, &offscreen.color_view, self.timestamps.as_ref());
                if ts_slots > 0 {
                    if let Some(tp) = &self.timestamps {
                        tp.resolve(&mut enc, ts_slots);
                    }
                }
                offscreen.encode_copy_to_readback(&mut enc);
                self.last_cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.queue.submit(std::iter::once(enc.finish()));
                self.has_readback_frame = true;
            }
        }

        // Read optional hardware GPU timestamp duration (which also waits on queue completion & delivers any validation errors).
        self.last_gpu_ms = if ts_slots == 4 {
            self.timestamps
                .as_ref()
                .and_then(|tp| tp.read_passes_ms(&self.device, &[(0, 1), (2, 3)]))
        } else if ts_slots == 2 {
            self.timestamps
                .as_ref()
                .and_then(|tp| tp.read_pass_ms(&self.device, 0, 1))
        } else {
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            None
        };

        self.rendered_frames = self.rendered_frames.saturating_add(1);
        Ok(self.current_metrics())
    }

    /// Synchronously read back unpadded `width * height * 4` RGBA8 pixels of the last rendered headless frame.
    pub fn readback_last_frame_rgba8(&mut self) -> Result<Vec<u8>, String> {
        match &self.target {
            IosRenderTarget::Headless(offscreen) => {
                if !self.has_readback_frame {
                    return Err("no headless frame rendered yet — call step_frame() first".to_string());
                }
                offscreen.readback_rgba8(&self.device)
            }
            #[cfg(any(target_os = "ios", target_os = "macos"))]
            IosRenderTarget::MetalSurface { .. } => {
                Err("readback_last_frame_rgba8 is only supported on headless targets (CAMetalLayer is framebufferOnly)".to_string())
            }
        }
    }

    pub fn validation_errors(&self) -> u32 {
        self.validation_errors.load(Ordering::Relaxed)
    }

    pub fn last_error_message(&self) -> Option<String> {
        self.last_error_message.lock().ok().and_then(|g| g.clone())
    }

    pub fn rendered_frames(&self) -> u64 {
        self.rendered_frames
    }

    pub fn last_cpu_ms(&self) -> f64 {
        self.last_cpu_ms
    }

    pub fn last_gpu_ms(&self) -> Option<f64> {
        self.last_gpu_ms
    }

    pub fn backend_name(&self) -> &'static str {
        backend_str(self.adapter_info.backend)
    }

    pub fn render_mode(&self) -> &'static str {
        match &self.target {
            #[cfg(any(target_os = "ios", target_os = "macos"))]
            IosRenderTarget::MetalSurface { .. } => "metal-surface",
            IosRenderTarget::Headless(_) => "headless",
        }
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_info.name
    }

    pub fn estimated_vram_mib(&self) -> f64 {
        let extra_target_bytes = match &self.target {
            IosRenderTarget::Headless(off) => {
                (off.width as u64) * (off.height as u64) * 4 + off.readback_buf.size()
            }
            #[cfg(any(target_os = "ios", target_os = "macos"))]
            IosRenderTarget::MetalSurface { config, .. } => {
                (config.width as u64) * (config.height as u64) * 4 * 2
            }
        };
        ((self.session.estimated_vram_bytes() + extra_target_bytes) as f64) / (1024.0 * 1024.0)
    }

    pub fn current_metrics(&self) -> IosFrameMetrics {
        IosFrameMetrics {
            rendered_frames: self.rendered_frames,
            cpu_ms: self.last_cpu_ms,
            gpu_ms: self.last_gpu_ms,
            vram_mib: self.estimated_vram_mib(),
            validation_errors: self.validation_errors(),
            backend: self.backend_name(),
            render_mode: self.render_mode(),
            adapter_name: self.adapter_info.name.clone(),
            vertices: self.session.vertex_count(),
            triangles: self.session.triangle_count(),
            rapier_contacts: self.session.rapier_contacts(),
        }
    }
}
