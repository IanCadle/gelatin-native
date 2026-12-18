//! `gelatin-native` — Standalone Native Runner CLI (`gelatin build --native`).
//! Executes either:
//!   1. `--entry <script.mjs>` inside embedded Google V8 (`v8 158.1.0`) or Apple `JavaScriptCore`
//!      + full W3C WebGPU 1.0 `navigator.gpu` over native `wgpu 31.0.1` + real ES Module loader +
//!      windowed `winit 0.30` swapchain & continuous `requestAnimationFrame` loop (or `--headless` /
//!      `--cpu-only`) + zero-copy SIMD kernels (`gelatin-xform`, `gelatin-anim`, Gelatin DLLs).
//!   2. `--scene furnace|lights256|clod|anim36` directly on Gelatin's canonical Rust/wgpu pipelines.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, ModifiersState};
use winit::window::{Window, WindowId};

use gelatin_js_runtime::{
    build_standalone_package, emit_macos_app_bundle, monotonic_ms, open_current_exe_archive,
    v8_version, EmbeddedArchive, GelatinJsRuntime, JsEngineKind, NativeBuildManifest,
    WebGpuHostState,
};
use gelatin_wgpu_host::host::{parse_backend, HostConfig, NativeHost, SwapchainMode};
use gelatin_wgpu_host::pipelines::{run_headless_scene_bench, verify_pipeline_shader_contracts_cpu};
use gelatin_wgpu_host::scenes::{build_bench_scene_with_size, BenchScene};
use gelatin_wgpu_host::validate_all_extracted_shaders_cpu;

#[derive(Debug)]
struct BuildArgs {
    entry: PathBuf,
    output: Option<PathBuf>,
    stub: Option<PathBuf>,
    macos_app: Option<PathBuf>,
    gui_subsystem: bool,
    pkg_roots: Vec<PathBuf>,
    json: bool,
}

#[derive(Debug)]
struct RunnerArgs {
    build: Option<BuildArgs>,
    entry: Option<PathBuf>,
    scene: Option<BenchScene>,
    scene_explicit: bool,
    width: u32,
    height: u32,
    frames: u32,
    frames_explicit: bool,
    present_mode: SwapchainMode,
    backend: Option<wgpu::Backends>,
    headless: bool,
    cpu_only: bool,
    json: bool,
    out_png: Option<PathBuf>,
}

fn parse_build_args(args: &[String]) -> Result<BuildArgs, String> {
    let mut entry: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut stub: Option<PathBuf> = None;
    let mut macos_app: Option<PathBuf> = None;
    let mut gui_subsystem = false;
    let mut pkg_roots: Vec<PathBuf> = Vec::new();
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" | "-o" => {
                i += 1;
                output = Some(PathBuf::from(args.get(i).ok_or("--out requires a path")?));
            }
            "--stub" => {
                i += 1;
                stub = Some(PathBuf::from(args.get(i).ok_or("--stub requires a binary path")?));
            }
            "--macos-app" => {
                i += 1;
                macos_app = Some(PathBuf::from(args.get(i).ok_or("--macos-app requires a .app dir")?));
            }
            "--pkg-root" => {
                i += 1;
                pkg_roots.push(PathBuf::from(args.get(i).ok_or("--pkg-root requires a dir")?));
            }
            "--gui" => gui_subsystem = true,
            "--json" => json = true,
            a if !a.starts_with('-') && entry.is_none() => entry = Some(PathBuf::from(a)),
            other => return Err(format!("unknown build argument '{other}'")),
        }
        i += 1;
    }
    let entry = entry.ok_or("usage: gelatin-native build <entry.mjs> [--out <exe>] [--stub <runner>] [--macos-app <App.app>] [--gui] [--pkg-root <dir>] [--json]")?;
    Ok(BuildArgs {
        entry,
        output,
        stub,
        macos_app,
        gui_subsystem,
        pkg_roots,
        json,
    })
}

fn parse_args<I: IntoIterator<Item = String>>(iter: I) -> Result<RunnerArgs, String> {
    let args: Vec<String> = iter.into_iter().collect();
    if args.first().map(String::as_str) == Some("build") {
        let b = parse_build_args(&args[1..])?;
        return Ok(RunnerArgs {
            build: Some(b),
            entry: None,
            scene: None,
            scene_explicit: false,
            width: 1280,
            height: 720,
            frames: 60,
            frames_explicit: false,
            present_mode: SwapchainMode::Fifo,
            backend: None,
            headless: false,
            cpu_only: false,
            json: false,
            out_png: None,
        });
    }

    let mut entry = None;
    let mut scene = None;
    let mut scene_explicit = false;
    let mut width = 1280u32;
    let mut height = 720u32;
    let mut frames = 60u32;
    let mut frames_explicit = false;
    let mut present_mode = SwapchainMode::Fifo;
    let mut present_explicit = false;
    let mut backend = None;
    let mut headless = false;
    let mut cpu_only = false;
    let mut json = false;
    let mut out_png = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--entry" => {
                i += 1;
                entry = Some(PathBuf::from(
                    args.get(i).ok_or("--entry requires a script path")?,
                ));
            }
            "--scene" => {
                i += 1;
                let s = args.get(i).ok_or("--scene requires furnace|lights256|clod|anim36")?;
                scene = Some(BenchScene::parse(s)?);
                scene_explicit = true;
            }
            "--width" => {
                i += 1;
                width = args
                    .get(i)
                    .ok_or("--width requires an integer")?
                    .parse()
                    .map_err(|_| "invalid --width")?;
            }
            "--height" => {
                i += 1;
                height = args
                    .get(i)
                    .ok_or("--height requires an integer")?
                    .parse()
                    .map_err(|_| "invalid --height")?;
            }
            "--frames" => {
                i += 1;
                frames = args
                    .get(i)
                    .ok_or("--frames requires an integer")?
                    .parse()
                    .map_err(|_| "invalid --frames")?;
                frames_explicit = true;
            }
            "--present" => {
                i += 1;
                present_mode = match args.get(i).map(|s| s.as_str()) {
                    Some("immediate") => SwapchainMode::Immediate,
                    Some("fifo") => SwapchainMode::Fifo,
                    _ => return Err("--present must be 'immediate' or 'fifo'".into()),
                };
                present_explicit = true;
            }
            "--backend" => {
                i += 1;
                let v = args.get(i).ok_or("--backend requires vulkan|dx12|metal|gl|auto")?;
                backend = parse_backend(v)?;
            }
            "--headless" => headless = true,
            "--cpu-only" => cpu_only = true,
            "--json" => json = true,
            "--out" => {
                i += 1;
                out_png = Some(PathBuf::from(args.get(i).ok_or("--out requires a path")?));
            }
            "--help" | "-h" => {
                println!(
                    "gelatin-native — Standalone Native Runner & Zero-Toolchain Packager ({} / {:?})\n\
                     USAGE:\n\
                       gelatin-native build <entry.mjs> [--out <app.exe>] [--stub <runner>] [--macos-app <App.app>] [--gui] [--pkg-root <dir>] [--json]\n\
                       gelatin-native --entry <script.mjs> [--width 1280] [--height 720] [--frames 0] [--present fifo|immediate] [--backend auto|vulkan|dx12|metal] [--headless] [--cpu-only] [--json]\n\
                       gelatin-native --scene <furnace|lights256|clod|anim36> [--width 1280] [--height 720] [--frames 60] [--present immediate|fifo] [--headless] [--cpu-only] [--json] [--out path.png]",
                    v8_version(),
                    JsEngineKind::platform_default()
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
        i += 1;
    }

    if entry.is_none() && scene.is_none() {
        scene = Some(BenchScene::Furnace);
    }
    if scene.is_some() && !present_explicit {
        present_mode = SwapchainMode::Immediate;
    }

    Ok(RunnerArgs {
        build: None,
        entry,
        scene,
        scene_explicit,
        width,
        height,
        frames,
        frames_explicit,
        present_mode,
        backend,
        headless,
        cpu_only,
        json,
        out_png,
    })
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn build_config_json(args: &RunnerArgs, entry_path: &PathBuf) -> String {
    format!(
        "{{\"width\":{},\"height\":{},\"frames\":{},\"cpuOnly\":{},\"headless\":{},\"entry\":\"{}\"}}",
        args.width,
        args.height,
        args.frames,
        args.cpu_only,
        args.headless,
        json_escape(&entry_path.display().to_string())
    )
}

fn print_entry_summary(
    args: &RunnerArgs,
    entry_path: &PathBuf,
    rt: &GelatinJsRuntime,
    result: &str,
    frames_rendered: u32,
    elapsed_ms: f64,
) {
    let stats = rt.gpu_host.stats;
    let meta = rt.gpu_host.adapter_metadata();
    if args.json {
        println!(
            "{{\"mode\":\"entry\",\"entry\":\"{}\",\"v8Version\":\"{}\",\"adapter\":\"{}\",\"backend\":\"{}\",\"cpuOnly\":{},\"headless\":{},\"framesRendered\":{},\"elapsedMs\":{:.3},\"shadersCompiled\":{},\"buffersCreated\":{},\"texturesCreated\":{},\"pipelinesCreated\":{},\"bundlesRecorded\":{},\"commandBuffersSubmitted\":{},\"bytesWrittenToQueue\":{},\"result\":\"{}\"}}",
            json_escape(&entry_path.display().to_string()),
            json_escape(v8_version()),
            json_escape(&meta.name),
            json_escape(&meta.backend),
            args.cpu_only,
            args.headless,
            frames_rendered,
            elapsed_ms,
            stats.shaders_compiled,
            stats.buffers_created,
            stats.textures_created,
            stats.pipelines_created,
            stats.bundles_recorded,
            stats.command_buffers_submitted,
            stats.bytes_written_to_queue,
            json_escape(result)
        );
    } else {
        println!(
            "[gelatin-native] entry={} backend={} frames={} elapsed={:.3}ms shaders={} submits={} result={}",
            entry_path.display(),
            meta.backend,
            frames_rendered,
            elapsed_ms,
            stats.shaders_compiled,
            stats.command_buffers_submitted,
            result
        );
    }
}

enum EntrySource {
    DiskFile(PathBuf),
    Embedded(EmbeddedArchive),
}

struct WindowedEntryApp {
    args: HostConfig,
    source: EntrySource,
    config_json: String,
    max_frames: u32,
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    surface_config: Option<wgpu::SurfaceConfiguration>,
    host: Option<Arc<NativeHost>>,
    runtime: Option<GelatinJsRuntime>,
    entry_result: String,
    frames_rendered: u32,
    cursor_pos: (f64, f64),
    mouse_buttons: u32,
    modifiers: ModifiersState,
    error: Option<String>,
}

impl ApplicationHandler for WindowedEntryApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(self.args.title.clone())
            .with_inner_size(PhysicalSize::new(self.args.width, self.args.height));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                self.error = Some(format!("winit create_window failed: {e}"));
                event_loop.exit();
                return;
            }
        };
        let (host, surface, sc) = match NativeHost::new_for_window(window.clone(), &self.args) {
            Ok(tup) => tup,
            Err(e) => {
                self.error = Some(e);
                event_loop.exit();
                return;
            }
        };
        let host_arc = Arc::new(host);
        let mut gpu_state = WebGpuHostState::with_native_host(Arc::clone(&host_arc));
        gpu_state.set_preferred_canvas_format(sc.format);
        let mut rt = GelatinJsRuntime::new(gpu_state);

        let dpr = window.scale_factor();
        let _ = rt.ensure_session(Some(&self.config_json));
        rt.dispatch_resize(sc.width, sc.height, dpr);

        let eval_res = match &self.source {
            EntrySource::DiskFile(path) => rt.eval_entry_file(path, &self.config_json),
            EntrySource::Embedded(arch) => {
                mount_embedded_archive(&mut rt, arch);
                rt.eval_vfs_entry(&arch.entry_vfs_url, &self.config_json)
            }
        };
        match eval_res {
            Ok(res) => self.entry_result = res,
            Err(e) => {
                self.error = Some(e);
                event_loop.exit();
                return;
            }
        }

        window.request_redraw();
        self.window = Some(window);
        self.surface = Some(surface);
        self.surface_config = Some(sc);
        self.host = Some(host_arc);
        self.runtime = Some(rt);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::ModifiersChanged(mods) => {
                self.modifiers = mods.state();
            }
            WindowEvent::Resized(new_size) => {
                if let (Some(surface), Some(sc), Some(host), Some(window), Some(rt)) = (
                    &self.surface,
                    &mut self.surface_config,
                    &self.host,
                    &self.window,
                    &mut self.runtime,
                ) {
                    if new_size.width > 0 && new_size.height > 0 {
                        sc.width = new_size.width;
                        sc.height = new_size.height;
                        surface.configure(&host.device, sc);
                        rt.dispatch_resize(sc.width, sc.height, window.scale_factor());
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let dpr = self.window.as_ref().map(|w| w.scale_factor()).unwrap_or(1.0);
                self.cursor_pos = (position.x / dpr, position.y / dpr);
                if let Some(rt) = &mut self.runtime {
                    if !rt.gpu_host.hud.hit_test(self.cursor_pos.0, self.cursor_pos.1) {
                        rt.dispatch_pointer_event(
                            "pointermove",
                            self.cursor_pos.0,
                            self.cursor_pos.1,
                            -1,
                            self.mouse_buttons,
                            1,
                        );
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let (btn_idx, mask) = match button {
                    MouseButton::Left => (0, 1u32),
                    MouseButton::Middle => (1, 4u32),
                    MouseButton::Right => (2, 2u32),
                    _ => (0, 0u32),
                };
                let kind = match state {
                    ElementState::Pressed => {
                        self.mouse_buttons |= mask;
                        "pointerdown"
                    }
                    ElementState::Released => {
                        self.mouse_buttons &= !mask;
                        "pointerup"
                    }
                };
                if let Some(rt) = &mut self.runtime {
                    let over_hud = if state == ElementState::Pressed {
                        rt.gpu_host
                            .hud
                            .on_viewport_pointer_down(self.cursor_pos.0, self.cursor_pos.1)
                    } else {
                        rt.gpu_host.hud.hit_test(self.cursor_pos.0, self.cursor_pos.1)
                    };
                    if !over_hud {
                        rt.dispatch_pointer_event(
                            kind,
                            self.cursor_pos.0,
                            self.cursor_pos.1,
                            btn_idx,
                            self.mouse_buttons,
                            1,
                        );
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let (dx, dy) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => (-x as f64 * 40.0, -y as f64 * 40.0),
                    MouseScrollDelta::PixelDelta(p) => (-p.x, -p.y),
                };
                if let Some(rt) = &mut self.runtime {
                    if !rt.gpu_host.hud.hit_test(self.cursor_pos.0, self.cursor_pos.1) {
                        rt.dispatch_wheel_event(dx, dy, self.cursor_pos.0, self.cursor_pos.1);
                    }
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let kind = if event.state == ElementState::Pressed {
                    "keydown"
                } else {
                    "keyup"
                };
                let key_str = match &event.logical_key {
                    Key::Character(s) => s.to_string(),
                    Key::Named(n) => format!("{n:?}"),
                    _ => String::new(),
                };
                let code_str = format!("{:?}", event.physical_key);
                if let Some(rt) = &mut self.runtime {
                    if !rt.gpu_host.hud.should_capture_keyboard(&key_str) {
                        rt.dispatch_key_event(
                            kind,
                            &key_str,
                            &code_str,
                            self.modifiers.shift_key(),
                            self.modifiers.control_key(),
                            self.modifiers.alt_key(),
                        );
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let (Some(surface), Some(sc), Some(host), Some(window), Some(rt)) = (
                    &self.surface,
                    &self.surface_config,
                    &self.host,
                    &self.window,
                    &mut self.runtime,
                ) else {
                    return;
                };

                let frame = match surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(tex)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
                    wgpu::CurrentSurfaceTexture::Outdated => {
                        surface.configure(&host.device, sc);
                        window.request_redraw();
                        return;
                    }
                    wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                        window.request_redraw();
                        return;
                    }
                    _ => {
                        event_loop.exit();
                        return;
                    }
                };

                let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
                rt.gpu_host.begin_swapchain_frame(view, sc.width, sc.height, sc.format);
                let tick_res = rt.tick_frame(monotonic_ms());
                rt.gpu_host.end_swapchain_frame();
                host.queue.present(frame);

                if let Err(e) = tick_res {
                    self.error = Some(e);
                    event_loop.exit();
                    return;
                }

                self.frames_rendered += 1;
                if self.max_frames > 0 && self.frames_rendered >= self.max_frames {
                    event_loop.exit();
                } else {
                    window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn mount_embedded_archive(rt: &mut GelatinJsRuntime, arch: &EmbeddedArchive) {
    for (k, src) in &arch.modules {
        rt.add_vfs_module(k.clone(), src.clone());
    }
    for (k, bytes) in &arch.hud_files {
        let rel = k.strip_prefix("hud/").unwrap_or(k);
        rt.gpu_host.hud.mount_vfs_file(rel, bytes.clone());
    }
}

fn run_build(b: &BuildArgs) -> Result<(), String> {
    let t0 = Instant::now();
    let stub = match &b.stub {
        Some(p) => p.clone(),
        None => std::env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?,
    };
    let out_path = match &b.output {
        Some(p) => p.clone(),
        None => {
            let stem = b
                .entry
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("gelatin-app");
            let ext = if cfg!(target_os = "windows") { ".exe" } else { "" };
            PathBuf::from(format!("dist/{stem}{ext}"))
        }
    };

    let mut manifest_override = None;
    if b.gui_subsystem {
        let entry_dir = b.entry.parent().unwrap_or_else(|| std::path::Path::new("."));
        let cfg_path = entry_dir.join("gelatin.native.json");
        let mut m = if cfg_path.is_file() {
            let raw = std::fs::read_to_string(&cfg_path).map_err(|e| e.to_string())?;
            NativeBuildManifest::from_json_str(&raw)
        } else {
            let stem = b.entry.file_stem().and_then(|s| s.to_str()).unwrap_or("GelatinApp");
            NativeBuildManifest {
                name: stem.to_string(),
                ..Default::default()
            }
        };
        m.gui_subsystem = true;
        manifest_override = Some(m);
    }

    let built = build_standalone_package(&b.entry, &stub, &out_path, manifest_override, &b.pkg_roots)?;
    let mut mac_bundle = None;
    if let Some(app_dir) = &b.macos_app {
        let arch = gelatin_js_runtime::read_embedded_archive(&built.output_path)?
            .ok_or("failed to re-read packaged G4NATV01 manifest")?;
        let dst = emit_macos_app_bundle(&built.output_path, app_dir, &arch.manifest)?;
        mac_bundle = Some(dst);
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if b.json {
        println!(
            "{{\"mode\":\"build\",\"output\":\"{}\",\"totalBytes\":{},\"archiveBytes\":{},\"modules\":{},\"hudFiles\":{},\"assets\":{},\"crc32\":\"0x{:08x}\",\"elapsedMs\":{:.3}}}",
            json_escape(&built.output_path.display().to_string()),
            built.total_bytes,
            built.archive_bytes,
            built.module_count,
            built.hud_count,
            built.asset_count,
            built.crc32,
            elapsed_ms
        );
    } else {
        println!(
            "[gelatin-native build] OK -> {} ({:.2} MB, {} modules, {} HUD files, {} assets, CRC32=0x{:08x}, {:.1}ms){}",
            built.output_path.display(),
            built.total_bytes as f64 / (1024.0 * 1024.0),
            built.module_count,
            built.hud_count,
            built.asset_count,
            built.crc32,
            elapsed_ms,
            mac_bundle
                .map(|p| format!(" + macOS .app -> {}", p.display()))
                .unwrap_or_default()
        );
    }
    Ok(())
}

fn run_embedded(args: &RunnerArgs, arch: EmbeddedArchive) -> Result<(), String> {
    let t0 = Instant::now();
    let label_path = PathBuf::from(&arch.entry_vfs_url);
    let width = if args.width != 1280 { args.width } else { arch.manifest.width };
    let height = if args.height != 720 { args.height } else { arch.manifest.height };
    let config_json = format!(
        "{{\"width\":{},\"height\":{},\"frames\":{},\"cpuOnly\":{},\"headless\":{},\"packaged\":true,\"entry\":\"{}\",\"appName\":\"{}\"}}",
        width,
        height,
        args.frames,
        args.cpu_only,
        args.headless,
        json_escape(&arch.entry_vfs_url),
        json_escape(&arch.manifest.name)
    );

    if !args.headless && !args.cpu_only {
        let host_cfg = HostConfig {
            width,
            height,
            present_mode: args.present_mode,
            title: arch.manifest.name.clone(),
            require_timestamps: false,
            color_format: wgpu::TextureFormat::Bgra8Unorm,
            backend: args.backend,
        };
        let event_loop = EventLoop::new().map_err(|e| format!("winit EventLoop error: {e}"))?;
        event_loop.set_control_flow(ControlFlow::Poll);
        let mut app = WindowedEntryApp {
            args: host_cfg,
            source: EntrySource::Embedded(arch),
            config_json,
            max_frames: if args.frames_explicit { args.frames } else { 0 },
            window: None,
            surface: None,
            surface_config: None,
            host: None,
            runtime: None,
            entry_result: String::new(),
            frames_rendered: 0,
            cursor_pos: (0.0, 0.0),
            mouse_buttons: 0,
            modifiers: ModifiersState::empty(),
            error: None,
        };
        event_loop
            .run_app(&mut app)
            .map_err(|e| format!("winit run_app error: {e}"))?;
        if let Some(err) = app.error {
            return Err(err);
        }
        if let Some(rt) = &app.runtime {
            print_entry_summary(
                args,
                &label_path,
                rt,
                &app.entry_result,
                app.frames_rendered,
                t0.elapsed().as_secs_f64() * 1000.0,
            );
        }
        return Ok(());
    }

    let gpu_state = if args.cpu_only {
        WebGpuHostState::new_cpu_validated()
    } else {
        let host_cfg = HostConfig {
            width,
            height,
            present_mode: args.present_mode,
            title: arch.manifest.name.clone(),
            require_timestamps: false,
            color_format: wgpu::TextureFormat::Bgra8Unorm,
            backend: args.backend,
        };
        let host = NativeHost::new_headless(&host_cfg)?;
        WebGpuHostState::with_native_host(Arc::new(host))
    };

    let mut rt = GelatinJsRuntime::new(gpu_state);
    mount_embedded_archive(&mut rt, &arch);
    rt.ensure_session(Some(&config_json))?;
    rt.dispatch_resize(width, height, 1.0);
    let result = rt.eval_vfs_entry(&arch.entry_vfs_url, &config_json)?;

    let max_ticks = if args.frames_explicit { args.frames } else { 1 };
    let mut frames_rendered = 0u32;
    while frames_rendered < max_ticks && rt.has_pending_frames() {
        let _ = rt.tick_frame(monotonic_ms())?;
        frames_rendered += 1;
    }

    print_entry_summary(
        args,
        &label_path,
        &rt,
        &result,
        frames_rendered,
        t0.elapsed().as_secs_f64() * 1000.0,
    );
    Ok(())
}

fn run_entry(args: &RunnerArgs, entry_path: &PathBuf) -> Result<(), String> {
    let t0 = Instant::now();
    let config_json = build_config_json(args, entry_path);

    if !args.headless && !args.cpu_only {
        let host_cfg = HostConfig {
            width: args.width,
            height: args.height,
            present_mode: args.present_mode,
            title: format!("Gelatin Native — {}", entry_path.display()),
            require_timestamps: false,
            color_format: wgpu::TextureFormat::Bgra8Unorm,
            backend: args.backend,
        };
        let event_loop = EventLoop::new().map_err(|e| format!("winit EventLoop error: {e}"))?;
        event_loop.set_control_flow(ControlFlow::Poll);
        let mut app = WindowedEntryApp {
            args: host_cfg,
            source: EntrySource::DiskFile(entry_path.clone()),
            config_json,
            max_frames: if args.frames_explicit { args.frames } else { 0 },
            window: None,
            surface: None,
            surface_config: None,
            host: None,
            runtime: None,
            entry_result: String::new(),
            frames_rendered: 0,
            cursor_pos: (0.0, 0.0),
            mouse_buttons: 0,
            modifiers: ModifiersState::empty(),
            error: None,
        };
        event_loop
            .run_app(&mut app)
            .map_err(|e| format!("winit run_app error: {e}"))?;
        if let Some(err) = app.error {
            return Err(err);
        }
        if let Some(rt) = &app.runtime {
            print_entry_summary(
                args,
                entry_path,
                rt,
                &app.entry_result,
                app.frames_rendered,
                t0.elapsed().as_secs_f64() * 1000.0,
            );
        }
        return Ok(());
    }

    let gpu_state = if args.cpu_only {
        WebGpuHostState::new_cpu_validated()
    } else {
        let host_cfg = HostConfig {
            width: args.width,
            height: args.height,
            present_mode: args.present_mode,
            title: format!("Gelatin Native — {}", entry_path.display()),
            require_timestamps: false,
            color_format: wgpu::TextureFormat::Bgra8Unorm,
            backend: args.backend,
        };
        let host = NativeHost::new_headless(&host_cfg)?;
        WebGpuHostState::with_native_host(Arc::new(host))
    };

    let mut rt = GelatinJsRuntime::new(gpu_state);
    rt.ensure_session(Some(&config_json))?;
    rt.dispatch_resize(args.width, args.height, 1.0);
    let result = rt.eval_entry_file(entry_path, &config_json)?;

    // If the entry scheduled requestAnimationFrame callbacks, pump them up to `--frames`.
    let max_ticks = if args.frames_explicit { args.frames } else { 1 };
    let mut frames_rendered = 0u32;
    while frames_rendered < max_ticks && rt.has_pending_frames() {
        let _ = rt.tick_frame(monotonic_ms())?;
        frames_rendered += 1;
    }

    print_entry_summary(
        args,
        entry_path,
        &rt,
        &result,
        frames_rendered,
        t0.elapsed().as_secs_f64() * 1000.0,
    );
    Ok(())
}

fn run_scene(args: &RunnerArgs, scene: BenchScene) -> Result<(), String> {
    let t_build = Instant::now();
    let mut built = build_bench_scene_with_size(scene, args.width, args.height);
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

    if args.cpu_only {
        let validated_shaders = validate_all_extracted_shaders_cpu()
            .map_err(|errs| format!("WGSL validation failed on {} module(s)", errs.len()))?;
        let contracts = verify_pipeline_shader_contracts_cpu()?;
        if args.json {
            println!(
                "{{\"mode\":\"scene\",\"scene\":\"{}\",\"cpuOnly\":true,\"width\":{},\"height\":{},\"frames\":{},\"vertices\":{},\"triangles\":{},\"instances\":{},\"lights\":{},\"buildMs\":{:.3},\"validatedShaders\":{},\"validatedContracts\":{},\"v8Version\":\"{}\",\"notes\":\"{}\"}}",
                built.scene.name(),
                args.width,
                args.height,
                args.frames,
                built.vertices.len(),
                built.indices.len() / 3,
                built.instances.len(),
                built.lights.len(),
                build_ms,
                validated_shaders,
                contracts,
                json_escape(v8_version()),
                json_escape(&built.notes)
            );
        } else {
            println!(
                "[gelatin-native] CPU-only scene={} verts={} tris={} instances={} lights={} shaders={}/{} contracts={}/11 build={:.3}ms ({})",
                built.scene.name(),
                built.vertices.len(),
                built.indices.len() / 3,
                built.instances.len(),
                built.lights.len(),
                validated_shaders,
                validated_shaders,
                contracts,
                build_ms,
                built.notes
            );
        }
        return Ok(());
    }

    let host_cfg = HostConfig {
        width: args.width,
        height: args.height,
        present_mode: args.present_mode,
        title: format!("Gelatin Native — {}", built.scene.name()),
        require_timestamps: false,
        color_format: wgpu::TextureFormat::Rgba8UnormSrgb,
        backend: args.backend,
    };

    if args.headless {
        let host = NativeHost::new_headless(&host_cfg)?;
        let rep = run_headless_scene_bench(
            &host,
            &mut built,
            args.width,
            args.height,
            args.frames,
            args.out_png.as_deref(),
        )?;
        if args.json {
            let gpu_med = rep.gpu_pass.map(|g| format!("{:.4}", g.median_ms)).unwrap_or_else(|| "null".into());
            let gpu_p95 = rep.gpu_pass.map(|g| format!("{:.4}", g.p95_ms)).unwrap_or_else(|| "null".into());
            let gpu_p99 = rep.gpu_pass.map(|g| format!("{:.4}", g.p99_ms)).unwrap_or_else(|| "null".into());
            let fdiff = rep.furnace_diff.map(|d| format!("{:.4}", d)).unwrap_or_else(|| "null".into());
            println!(
                "{{\"mode\":\"scene\",\"scene\":\"{}\",\"cpuOnly\":false,\"adapter\":\"{}\",\"backend\":\"{:?}\",\"width\":{},\"height\":{},\"frames\":{},\"buildMs\":{:.3},\"cpuMedianMs\":{:.4},\"cpuP95Ms\":{:.4},\"cpuP99Ms\":{:.4},\"gpuMedianMs\":{},\"gpuP95Ms\":{},\"gpuP99Ms\":{},\"virtualTriangles\":{},\"rapierContacts\":{},\"furnaceDiff\":{}}}",
                rep.scene,
                json_escape(&host.adapter_info.name),
                host.adapter_info.backend,
                args.width,
                args.height,
                rep.frames,
                build_ms,
                rep.cpu_encode.median_ms,
                rep.cpu_encode.p95_ms,
                rep.cpu_encode.p99_ms,
                gpu_med,
                gpu_p95,
                gpu_p99,
                rep.virtual_triangles,
                rep.rapier_contacts,
                fdiff
            );
        } else {
            println!(
                "[gelatin-native] DONE scene={} frames={} cpuMedian={:.4}ms gpuMedian={:?} vtris={} contacts={}",
                rep.scene,
                rep.frames,
                rep.cpu_encode.median_ms,
                rep.gpu_pass.map(|g| g.median_ms),
                rep.virtual_triangles,
                rep.rapier_contacts
            );
        }
    } else {
        let reports = NativeHost::run_windowed(host_cfg, args.frames)?;
        let n = reports.len().max(1) as f64;
        let avg_cpu = reports.iter().map(|r| r.cpu_encode_ms).sum::<f64>() / n;
        println!(
            "[gelatin-native] windowed {:?} {} frames: avgCpuEncode={:.4}ms",
            args.present_mode,
            reports.len(),
            avg_cpu
        );
    }
    Ok(())
}

fn main() {
    let args = match parse_args(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("[gelatin-native] argument error: {e}");
            std::process::exit(2);
        }
    };

    let res = if let Some(build_args) = &args.build {
        run_build(build_args)
    } else if let Some(entry) = &args.entry {
        run_entry(&args, entry)
    } else if !args.scene_explicit {
        match open_current_exe_archive() {
            Ok(Some(arch)) => run_embedded(&args, arch),
            Ok(None) => {
                if let Some(scene) = args.scene {
                    run_scene(&args, scene)
                } else {
                    Err("expected --entry <script.mjs> or --scene <name>".into())
                }
            }
            Err(e) => Err(e),
        }
    } else if let Some(scene) = args.scene {
        run_scene(&args, scene)
    } else {
        Err("expected --entry <script.mjs> or --scene <name>".into())
    };

    if let Err(e) = res {
        eprintln!("[gelatin-native] error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_runner_cli_arg_parsing() {
        let parsed = parse_args(vec![
            "--entry".into(),
            "app/main.mjs".into(),
            "--width".into(),
            "2560".into(),
            "--height".into(),
            "1440".into(),
            "--frames".into(),
            "1000".into(),
            "--cpu-only".into(),
            "--json".into(),
        ])
        .expect("parse --entry args");
        assert_eq!(parsed.entry.as_deref(), Some(std::path::Path::new("app/main.mjs")));
        assert_eq!(parsed.width, 2560);
        assert_eq!(parsed.height, 1440);
        assert_eq!(parsed.frames, 1000);
        assert!(parsed.frames_explicit);
        assert!(parsed.cpu_only);
        assert!(parsed.json);

        let parsed_scene = parse_args(vec!["--scene".into(), "clod".into(), "--present".into(), "immediate".into()])
            .expect("parse --scene args");
        assert_eq!(parsed_scene.scene, Some(BenchScene::Clod));
    }
}
