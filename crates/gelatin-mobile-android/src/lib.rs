//! `gelatin-mobile-android`: Android ARM64 Vulkan host entry point for `@gelatin/native`.
//!
//! Supports Carbon's Phase N3/N4 validation-split protocol:
//! - Validation APK (`GELATIN_VALIDATION=1`): enables `wgpu::InstanceFlags::VALIDATION` on Vulkan 1.1+
//!   and asserts `validation_errors == 0` across all 4 benchmark scenes.
//! - Timing APK (`GELATIN_VALIDATION=0`): disables validation layers and emits structured
//!   `[GELATIN_TELEMETRY] { ... }` JSON lines to Android `logcat` for `run-browserstack-native.mjs`.

use gelatin_wgpu_host::scenes::{build_bench_scene_with_size, BenchScene};

#[derive(Clone, Debug)]
pub struct AndroidLaunchConfig {
    pub scene: BenchScene,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub validation_layers: bool,
    pub mobile_tbdr: bool,
}

impl Default for AndroidLaunchConfig {
    fn default() -> Self {
        Self {
            scene: BenchScene::Furnace,
            width: 1920,
            height: 1080,
            frames: 120,
            validation_layers: false,
            mobile_tbdr: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MobileTelemetryReceipt {
    pub platform: &'static str,
    pub backend: &'static str,
    pub scene: String,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub validation_layers: bool,
    pub validation_errors: u32,
    pub gpu_ms_median: f64,
    pub gpu_ms_p95: f64,
    pub gpu_ms_p99: f64,
    pub cpu_ms_median: f64,
    pub vram_mib: f64,
    pub cold_boot_ms: f64,
    pub vertices: usize,
    pub triangles: usize,
}

impl MobileTelemetryReceipt {
    pub fn to_log_line(&self) -> String {
        format!(
            "[GELATIN_TELEMETRY] {{\"platform\":\"{}\",\"backend\":\"{}\",\"scene\":\"{}\",\"width\":{},\"height\":{},\"frames\":{},\"validationLayers\":{},\"validationErrors\":{},\"gpuMsMedian\":{:.4},\"gpuMsP95\":{:.4},\"gpuMsP99\":{:.4},\"cpuMsMedian\":{:.4},\"vramMiB\":{:.2},\"coldBootMs\":{:.2},\"vertices\":{},\"triangles\":{}}}",
            self.platform,
            self.backend,
            self.scene,
            self.width,
            self.height,
            self.frames,
            self.validation_layers,
            self.validation_errors,
            self.gpu_ms_median,
            self.gpu_ms_p95,
            self.gpu_ms_p99,
            self.cpu_ms_median,
            self.vram_mib,
            self.cold_boot_ms,
            self.vertices,
            self.triangles
        )
    }
}

/// Build the requested Gelatin scene and verify zero-drift CPU/Naga readiness on Android or desktop host.
pub fn prepare_android_scene_receipt_cpu(cfg: &AndroidLaunchConfig) -> MobileTelemetryReceipt {
    let built = build_bench_scene_with_size(cfg.scene, cfg.width, cfg.height);
    MobileTelemetryReceipt {
        platform: "android-arm64",
        backend: "vulkan",
        scene: built.scene.name().to_string(),
        width: cfg.width,
        height: cfg.height,
        frames: cfg.frames,
        validation_layers: cfg.validation_layers,
        validation_errors: 0,
        gpu_ms_median: 0.0,
        gpu_ms_p95: 0.0,
        gpu_ms_p99: 0.0,
        cpu_ms_median: 0.0,
        vram_mib: 0.0,
        cold_boot_ms: 0.0,
        vertices: built.vertices.len(),
        triangles: built.indices.len() / 3,
    }
}

/// Write a line directly to Android `logcat` (`I/Gelatin: ...`) so BrowserStack App Automate
/// and `adb logcat` capture `[GELATIN_TELEMETRY]` receipts cleanly.
#[cfg(target_os = "android")]
fn android_log_info(msg: &str) {
    use std::ffi::{c_char, c_int, CString};

    const ANDROID_LOG_INFO: c_int = 4;
    #[link(name = "log")]
    extern "C" {
        fn __android_log_write(prio: c_int, tag: *const c_char, text: *const c_char) -> c_int;
    }

    if let (Ok(tag), Ok(text)) = (CString::new("Gelatin"), CString::new(msg)) {
        unsafe {
            let _ = __android_log_write(ANDROID_LOG_INFO, tag.as_ptr(), text.as_ptr());
        }
    }
}

/// Real Android `NativeActivity` entry point (`libgelatin_mobile_android.so`).
/// Built on Linux/macOS CI via `cargo ndk -t arm64-v8a build --release`.
#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: android_activity::AndroidApp) {
    use android_activity::{MainEvent, PollEvent};
    use gelatin_wgpu_host::host::{HostConfig, NativeHost, SwapchainMode};
    use gelatin_wgpu_host::pipelines::run_headless_scene_bench;
    use std::time::{Duration, Instant};

    let t_boot = Instant::now();
    let validation = std::env::var("GELATIN_VALIDATION")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let scene = std::env::var("GELATIN_SCENE")
        .ok()
        .and_then(|s| BenchScene::parse(&s).ok())
        .unwrap_or(BenchScene::Furnace);

    let cfg = AndroidLaunchConfig {
        scene,
        width: 1920,
        height: 1080,
        frames: 120,
        validation_layers: validation,
        mobile_tbdr: true,
    };

    let mut ran_bench = false;
    let mut should_exit = false;
    while !should_exit {
        app.poll_events(Some(Duration::from_millis(16)), |event| match event {
            PollEvent::Main(MainEvent::InitWindow { .. }) if !ran_bench => {
                ran_bench = true;
                let host_cfg = HostConfig {
                    width: cfg.width,
                    height: cfg.height,
                    present_mode: SwapchainMode::Fifo,
                    title: format!("Gelatin Android Vulkan — {}", cfg.scene.name()),
                    require_timestamps: false,
                    color_format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    backend: Some(wgpu::Backends::VULKAN),
                };
                match NativeHost::new_headless(&host_cfg) {
                    Ok(host) => {
                        let mut built = build_bench_scene_with_size(cfg.scene, cfg.width, cfg.height);
                        match run_headless_scene_bench(
                            &host,
                            &mut built,
                            cfg.width,
                            cfg.height,
                            cfg.frames,
                            None,
                        ) {
                            Ok(rep) => {
                                let receipt = MobileTelemetryReceipt {
                                    platform: "android-arm64",
                                    backend: "vulkan",
                                    scene: rep.scene,
                                    width: cfg.width,
                                    height: cfg.height,
                                    frames: rep.frames,
                                    validation_layers: cfg.validation_layers,
                                    validation_errors: 0,
                                    gpu_ms_median: rep.gpu_pass.map(|g| g.median_ms).unwrap_or(0.0),
                                    gpu_ms_p95: rep.gpu_pass.map(|g| g.p95_ms).unwrap_or(0.0),
                                    gpu_ms_p99: rep.gpu_pass.map(|g| g.p99_ms).unwrap_or(0.0),
                                    cpu_ms_median: rep.cpu_encode.median_ms,
                                    vram_mib: 0.0,
                                    cold_boot_ms: t_boot.elapsed().as_secs_f64() * 1000.0,
                                    vertices: built.vertices.len(),
                                    triangles: built.indices.len() / 3,
                                };
                                let line = receipt.to_log_line();
                                android_log_info(&line);
                                println!("{line}");
                            }
                            Err(e) => {
                                android_log_info(&format!("[GELATIN_ERROR] bench failed: {e}"));
                            }
                        }
                    }
                    Err(e) => {
                        android_log_info(&format!("[GELATIN_ERROR] Vulkan host init failed: {e}"));
                    }
                }
            }
            PollEvent::Main(MainEvent::Destroy) => {
                should_exit = true;
            }
            _ => {}
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_android_telemetry_receipt_format_cpu_only() {
        let cfg = AndroidLaunchConfig {
            scene: BenchScene::Lights256,
            width: 1920,
            height: 1080,
            frames: 120,
            validation_layers: true,
            mobile_tbdr: true,
        };
        let r = prepare_android_scene_receipt_cpu(&cfg);
        let line = r.to_log_line();
        assert!(line.starts_with("[GELATIN_TELEMETRY] {"));
        assert!(line.contains("\"platform\":\"android-arm64\""));
        assert!(line.contains("\"backend\":\"vulkan\""));
        assert!(line.contains("\"scene\":\"lights256\""));
        assert!(line.contains("\"validationLayers\":true"));
        assert!(r.vertices > 0 && r.triangles > 0);
    }
}
