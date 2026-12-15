//! `gelatin-native` — Standalone Native Runner CLI (`gelatin build --native`).
//! Executes either:
//!   1. `--entry <script.mjs>` inside embedded Google V8 (`v8 158.1.0`) + W3C `navigator.gpu`
//!      over native `wgpu 31.0.1` + zero-copy native SIMD kernels (`gelatin-xform`, `gelatin-anim`,
//!      Gelatin 4 DLLs) — zero Chromium, zero Electron!
//!   2. `--scene furnace|lights256|clod|anim36` directly on Gelatin's canonical Rust/wgpu pipelines
//!      with `--cpu-only` (Naga 31.0.1 validation + CPU kernel/scene build telemetry) or live GPU
//!      (`--headless` / windowed) + structured `--json` receipts.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use gelatin_js_runtime::{v8_version, GelatinJsRuntime, JsEngineKind, WebGpuHostState};
use gelatin_wgpu_host::host::{parse_backend, HostConfig, NativeHost, SwapchainMode};
use gelatin_wgpu_host::pipelines::{run_headless_scene_bench, verify_pipeline_shader_contracts_cpu};
use gelatin_wgpu_host::scenes::{build_bench_scene_with_size, BenchScene};
use gelatin_wgpu_host::validate_all_extracted_shaders_cpu;

#[derive(Debug)]
struct RunnerArgs {
    entry: Option<PathBuf>,
    scene: Option<BenchScene>,
    width: u32,
    height: u32,
    frames: u32,
    present_mode: SwapchainMode,
    backend: Option<wgpu::Backends>,
    headless: bool,
    cpu_only: bool,
    json: bool,
    out_png: Option<PathBuf>,
}

fn parse_args<I: IntoIterator<Item = String>>(iter: I) -> Result<RunnerArgs, String> {
    let mut entry = None;
    let mut scene = None;
    let mut width = 1280u32;
    let mut height = 720u32;
    let mut frames = 60u32;
    let mut present_mode = SwapchainMode::Immediate;
    let mut backend = None;
    let mut headless = false;
    let mut cpu_only = false;
    let mut json = false;
    let mut out_png = None;

    let args: Vec<String> = iter.into_iter().collect();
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
            }
            "--present" => {
                i += 1;
                present_mode = match args.get(i).map(|s| s.as_str()) {
                    Some("immediate") => SwapchainMode::Immediate,
                    Some("fifo") => SwapchainMode::Fifo,
                    _ => return Err("--present must be 'immediate' or 'fifo'".into()),
                };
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
                    "gelatin-native — Standalone Native Runner (V8 {} / {:?})\n\
                     USAGE:\n\
                       gelatin-native --entry <script.mjs> [--width 1280] [--height 720] [--frames 60] [--headless] [--cpu-only] [--json]\n\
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

    Ok(RunnerArgs {
        entry,
        scene,
        width,
        height,
        frames,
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

fn run_entry(args: &RunnerArgs, entry_path: &PathBuf) -> Result<(), String> {
    let t0 = Instant::now();
    let gpu_state = if args.cpu_only {
        WebGpuHostState::new_cpu_validated()
    } else {
        let host_cfg = HostConfig {
            width: args.width,
            height: args.height,
            present_mode: args.present_mode,
            title: format!("Gelatin Native — {}", entry_path.display()),
            require_timestamps: false,
            color_format: wgpu::TextureFormat::Rgba8UnormSrgb,
            backend: args.backend,
        };
        let host = NativeHost::new_headless(&host_cfg)?;
        WebGpuHostState::with_native_host(Arc::new(host))
    };

    let mut rt = GelatinJsRuntime::new(gpu_state);
    let config_json = format!(
        "{{\"width\":{},\"height\":{},\"frames\":{},\"cpuOnly\":{},\"headless\":{},\"entry\":\"{}\"}}",
        args.width,
        args.height,
        args.frames,
        args.cpu_only,
        args.headless,
        json_escape(&entry_path.display().to_string())
    );
    let result = rt.eval_entry_file(entry_path, &config_json)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let stats = rt.gpu_host.stats;
    let meta = rt.gpu_host.adapter_metadata();

    if args.json {
        println!(
            "{{\"mode\":\"entry\",\"entry\":\"{}\",\"v8Version\":\"{}\",\"adapter\":\"{}\",\"backend\":\"{}\",\"cpuOnly\":{},\"elapsedMs\":{:.3},\"shadersCompiled\":{},\"buffersCreated\":{},\"texturesCreated\":{},\"pipelinesCreated\":{},\"bundlesRecorded\":{},\"commandBuffersSubmitted\":{},\"bytesWrittenToQueue\":{},\"result\":\"{}\"}}",
            json_escape(&entry_path.display().to_string()),
            json_escape(v8_version()),
            json_escape(&meta.name),
            json_escape(&meta.backend),
            args.cpu_only,
            elapsed_ms,
            stats.shaders_compiled,
            stats.buffers_created,
            stats.textures_created,
            stats.pipelines_created,
            stats.bundles_recorded,
            stats.command_buffers_submitted,
            stats.bytes_written_to_queue,
            json_escape(&result)
        );
    } else {
        println!(
            "[gelatin-native] entry={} backend={} elapsed={:.3}ms shaders={} submits={} result={}",
            entry_path.display(),
            meta.backend,
            elapsed_ms,
            stats.shaders_compiled,
            stats.command_buffers_submitted,
            result
        );
    }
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
                "[gelatin-native] CPU-only scene={} verts={} tris={} instances={} lights={} shaders={}/{} contracts={}/7 build={:.3}ms ({})",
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

    let res = if let Some(entry) = &args.entry {
        run_entry(&args, entry)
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
        assert!(parsed.cpu_only);
        assert!(parsed.json);

        let parsed_scene = parse_args(vec!["--scene".into(), "clod".into(), "--present".into(), "immediate".into()])
            .expect("parse --scene args");
        assert_eq!(parsed_scene.scene, Some(BenchScene::Clod));
    }
}
