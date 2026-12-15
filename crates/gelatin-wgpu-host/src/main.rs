//! `gelatin-native-bench` CLI binary supporting `--scene furnace | lights256 | clod | anim36`.
//! Executes real canonical Gelatin 4 `wgpu 31.0.1` render/compute pipelines with hardware `TIMESTAMP_QUERY`
//! (`median`, `p95`, `p99`), PNG readback, `gelatin-anim`, `gelatin_native_meshlet`, and real `rapier3d`.

use std::path::PathBuf;
use std::time::Instant;

use gelatin_wgpu_host::host::{parse_backend, HostConfig, NativeHost, SwapchainMode};
use gelatin_wgpu_host::pipelines::{run_headless_scene_bench, verify_pipeline_shader_contracts_cpu};
use gelatin_wgpu_host::scenes::{build_bench_scene_with_size, BenchScene};
use gelatin_wgpu_host::validate_all_extracted_shaders_cpu;

struct CliArgs {
    scene: BenchScene,
    width: u32,
    height: u32,
    frames: u32,
    present_mode: SwapchainMode,
    backend: Option<wgpu::Backends>,
    headless: bool,
    cpu_only: bool,
    validate_shaders: bool,
    json: bool,
    out_png: Option<PathBuf>,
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

fn parse_args() -> Result<CliArgs, String> {
    let mut scene = BenchScene::Furnace;
    let mut width = 1280u32;
    let mut height = 720u32;
    let mut frames = 60u32;
    let mut present_mode = SwapchainMode::Immediate;
    let mut backend = None;
    let mut headless = false;
    let mut cpu_only = false;
    let mut validate_shaders = false;
    let mut json = false;
    let mut out_png = None;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--scene" => {
                i += 1;
                let v = args.get(i).ok_or("--scene requires a value")?;
                scene = BenchScene::parse(v)?;
            }
            "--width" => {
                i += 1;
                width = args
                    .get(i)
                    .ok_or("--width requires a value")?
                    .parse()
                    .map_err(|_| "invalid --width")?;
            }
            "--height" => {
                i += 1;
                height = args
                    .get(i)
                    .ok_or("--height requires a value")?
                    .parse()
                    .map_err(|_| "invalid --height")?;
            }
            "--frames" => {
                i += 1;
                frames = args
                    .get(i)
                    .ok_or("--frames requires a value")?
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
            "--validate-shaders" => validate_shaders = true,
            "--json" => json = true,
            "--out" => {
                i += 1;
                out_png = Some(PathBuf::from(args.get(i).ok_or("--out requires a path")?));
            }
            "--help" | "-h" => {
                println!(
                    "gelatin-native-bench --scene <furnace|lights256|clod|anim36> [--width 1280] [--height 720] [--frames 60] [--present immediate|fifo] [--backend vulkan|dx12|auto] [--headless] [--json] [--out path.png] [--cpu-only] [--validate-shaders]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
        i += 1;
    }

    Ok(CliArgs {
        scene,
        width,
        height,
        frames,
        present_mode,
        backend,
        headless,
        cpu_only,
        validate_shaders,
        json,
        out_png,
    })
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };

    if args.validate_shaders {
        match validate_all_extracted_shaders_cpu() {
            Ok(n) => {
                let c = verify_pipeline_shader_contracts_cpu().expect("shader contract error");
                println!(
                    "[gelatin-native-bench] Validated {n}/{n} canonical Gelatin4 WGSL modules + {c}/7 pipeline contracts via naga 31.0.1"
                );
            }
            Err(errs) => {
                for (name, msg) in errs {
                    eprintln!("shader error ({name}): {msg}");
                }
                std::process::exit(1);
            }
        }
    }

    let t_build = Instant::now();
    let mut built = build_bench_scene_with_size(args.scene, args.width, args.height);
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;
    if !args.json {
        println!(
            "[gelatin-native-bench] scene={} verts={} tris={} instances={} lights={} ({}; CPU build {:.3} ms)",
            built.scene.name(),
            built.vertices.len(),
            built.indices.len() / 3,
            built.instances.len(),
            built.lights.len(),
            built.notes,
            build_ms
        );
    }

    if args.cpu_only {
        if args.json {
            println!(
                "{{\"mode\":\"scene\",\"scene\":\"{}\",\"cpuOnly\":true,\"width\":{},\"height\":{},\"frames\":{},\"vertices\":{},\"triangles\":{},\"instances\":{},\"lights\":{},\"buildMs\":{:.3},\"notes\":\"{}\"}}",
                built.scene.name(),
                args.width,
                args.height,
                args.frames,
                built.vertices.len(),
                built.indices.len() / 3,
                built.instances.len(),
                built.lights.len(),
                build_ms,
                json_escape(&built.notes)
            );
        }
        return;
    }

    let host_cfg = HostConfig {
        width: args.width,
        height: args.height,
        present_mode: args.present_mode,
        title: format!("Gelatin Native — {}", args.scene.name()),
        require_timestamps: false,
        color_format: wgpu::TextureFormat::Rgba8UnormSrgb,
        backend: args.backend,
    };

    if args.headless {
        let host = match NativeHost::new_headless(&host_cfg) {
            Ok(h) => h,
            Err(e) => {
                eprintln!("headless init failed: {e}");
                std::process::exit(1);
            }
        };
        if !args.json {
            println!(
                "[gelatin-native-bench] GPU adapter='{}' backend={:?} timestamps={}",
                host.adapter_info.name,
                host.adapter_info.backend,
                host.timestamps.is_some()
            );
        }
        let rep = match run_headless_scene_bench(
            &host,
            &mut built,
            args.width,
            args.height,
            args.frames,
            args.out_png.as_deref(),
        ) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("bench failed: {e}");
                std::process::exit(1);
            }
        };
        if args.json {
            let gpu_med = rep.gpu_pass.map(|g| format!("{:.4}", g.median_ms)).unwrap_or_else(|| "null".into());
            let gpu_p95 = rep.gpu_pass.map(|g| format!("{:.4}", g.p95_ms)).unwrap_or_else(|| "null".into());
            let gpu_p99 = rep.gpu_pass.map(|g| format!("{:.4}", g.p99_ms)).unwrap_or_else(|| "null".into());
            let fdiff = rep.furnace_diff.map(|d| format!("{:.4}", d)).unwrap_or_else(|| "null".into());
            println!(
                "{{\"mode\":\"scene\",\"scene\":\"{}\",\"cpuOnly\":false,\"adapter\":\"{}\",\"backend\":\"{:?}\",\"timestamps\":{},\"width\":{},\"height\":{},\"frames\":{},\"buildMs\":{:.3},\"cpuMedianMs\":{:.4},\"cpuP95Ms\":{:.4},\"cpuP99Ms\":{:.4},\"gpuMedianMs\":{},\"gpuP95Ms\":{},\"gpuP99Ms\":{},\"virtualTriangles\":{},\"rapierContacts\":{},\"furnaceDiff\":{},\"notes\":\"{}\"}}",
                rep.scene,
                json_escape(&host.adapter_info.name),
                host.adapter_info.backend,
                host.timestamps.is_some(),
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
                fdiff,
                json_escape(&built.notes)
            );
        } else {
            let gpu_str = match rep.gpu_pass {
                Some(g) => format!(
                    "median={:.4}ms p95={:.4}ms p99={:.4}ms",
                    g.median_ms, g.p95_ms, g.p99_ms
                ),
                None => String::from("n/a"),
            };
            println!(
                "[gelatin-native-bench] DONE scene={} frames={} cpu(median={:.4}ms p95={:.4}ms p99={:.4}ms) gpu({}) vtris={} contacts={}{}",
                rep.scene,
                rep.frames,
                rep.cpu_encode.median_ms,
                rep.cpu_encode.p95_ms,
                rep.cpu_encode.p99_ms,
                gpu_str,
                rep.virtual_triangles,
                rep.rapier_contacts,
                rep.furnace_diff
                    .map(|d| format!(" furnace_diff={d:.3}"))
                    .unwrap_or_default()
            );
        }
    } else {
        match NativeHost::run_windowed(host_cfg, args.frames) {
            Ok(reports) => {
                let n = reports.len().max(1) as f64;
                let avg_cpu = reports.iter().map(|r| r.cpu_encode_ms).sum::<f64>() / n;
                println!(
                    "[gelatin-native-bench] windowed {:?} {} frames: avg_cpu_encode={:.4} ms",
                    args.present_mode,
                    reports.len(),
                    avg_cpu
                );
            }
            Err(e) => {
                eprintln!("windowed run failed: {e}");
                std::process::exit(1);
            }
        }
    }
}
