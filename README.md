# `@gelatin/native`

Zero-drift native Rust + `wgpu 31.0.1` + embedded Google V8 (`15.8`) runtime, SIMD kernel suite, and mobile host for **Gelatin 4** — sharing **100% canonical extracted Gelatin 4 WGSL shaders** (`41/41` standalone modules + `7/7` pipeline contracts validated via `naga 31.0.1`) and native SIMD crates (`gelatin-abi`, `gelatin-xform`, `gelatin-anim`, `rapier3d 0.36.1`, and all 5 Gelatin 4 native cdylib kernels) with **zero Chromium and zero Electron**.

## Binary Footprint & Architecture

| Binary / Crate | Footprint / Role |
| :--- | :--- |
| **`gelatin-native-bench.exe`** (`crates/gelatin-wgpu-host`) | **`8.15 MB`** pure Rust `wgpu 31.0.1` + `winit 0.30` native host (`Vulkan` / `Direct3D 12` / `Metal`), `GPURenderBundle` replay, hardware `TIMESTAMP_QUERY`, PNG readback, `--backend vulkan\|dx12\|auto`, `--json` |
| **`gelatin-native.exe`** (`crates/gelatin-js-runtime`) | **`50.60 MB`** standalone JS/TS runner embedding **Google V8 `15.8.62.23`** (`v8 158.1.0`) + W3C `navigator.gpu` over native `wgpu 31.0.1` + zero-copy native SIMD kernels (with `JavaScriptCore` mobile host in `src/jsc_host.rs`) |
| **`crates/gelatin-anim`** | Native SIMD forward-kinematics, keyframe sampling (`STEP`/`LINEAR`/`CUBICSPLINE`), morph-target blending, and `36×65` (`2,340` joints) skin matrix palette (`0.030 ms/frame`) |
| **`crates/native-kernels/{bvh,meshlet,solid,spatial,terrain}`** | Native C-ABI `cdylib` wrappers compiling Gelatin 4's exact Rust kernel sources (`ABI v7`) with zero duplication |
| **`crates/gelatin-mobile-android`** & `mobile/android/` | Android `arm64-v8a` Vulkan `android-activity` / `GameActivity` host + Gradle scaffold |
| **`crates/gelatin-mobile-ios`** & `mobile/ios/` | iOS `aarch64` Metal C-ABI staticlib + `GelatinMetalViewController.swift` + `JavaScriptCore` host (`project.yml`, Ad-Hoc `ExportOptions`) |
| **`.github/workflows/build-native-mobile.yml`** & **`scripts/run-browserstack-native.mjs`** | Automated Android APK + iOS IPA mobile CI builds and BrowserStack App Automate real-device verification runner |

## Live RTX 3060 Hardware `TIMESTAMP_QUERY` Results — Vulkan vs Direct3D 12

Measured at **`1280×720`**, `120` frames, `--headless --json`, on **NVIDIA GeForce RTX 3060** (`timestamps=true`, `0` wgpu validation errors, all `9/9` rendered PNGs visually verified):

| Scene / Binary | Backend | CPU Build (ms) | CPU med / p95 / p99 (ms) | GPU med / p95 / p99 (ms) | GPU FPS | Verification |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`furnace`** (15 spheres, uniform `[0.5,0.5,0.5]` `Rgba16Float` HDRI) | **Vulkan** | `0.091` | `0.0024` / `0.0039` / `0.0067` | **`0.0840`** / `0.0840` / `0.0911` | **11,905** | `furnaceDiff = 1.000 / 255` · **PASS** |
| **`furnace`** (15 spheres, uniform `[0.5,0.5,0.5]` `Rgba16Float` HDRI) | **Dx12** | `0.077` | `0.0030` / `0.0049` / `0.0194` | **`0.1004`** / `0.1034` / `0.1116` | **9,960** | `furnaceDiff = 1.000 / 255` · **PASS** |
| **`lights256`** (`256` clustered lights + `256` PBR spheres) | **Vulkan** | `0.052` | `0.0044` / `0.0195` / `0.1187` | **`1.4572`** / `1.5821` / `1.6579` | **686** | `98,304` vtris · **PASS** |
| **`lights256`** (`256` clustered lights + `256` PBR spheres) | **Dx12** | `0.086` | `0.0070` / `0.0146` / `0.0311` | **`1.5084`** / `1.7572` / `1.8227` | **663** | `98,304` vtris · **PASS** |
| **`clod`** (`102.76M` virtual tris, `16,888` draws, raster + resolve) | **Vulkan** | `25.943` | `0.0036` / `0.0056` / `0.0107` | **`0.7455`** / `0.7465` / `0.7484` | **1,341** | `1,287 × 3,136` CLOD · **PASS** |
| **`clod`** (`102.76M` virtual tris, `16,888` draws, raster + resolve) | **Dx12** | `29.212` | `0.0035` / `0.0067` / `0.0131` | **`0.8366`** / `0.8387` / `0.8428` | **1,195** | `1,287 × 3,136` CLOD · **PASS** |
| **`anim36`** (`2,340` SIMD joints + `16` `rapier3d 0.36` crates) | **Vulkan** | `0.921` | `0.1316` / `0.1741` / `0.2244` | **`0.0451`** / `0.0471` / `0.0573` | **22,173** | `contacts = 16` · **PASS** |
| **`anim36`** (`2,340` SIMD joints + `16` `rapier3d 0.36` crates) | **Dx12** | `0.935` | `0.1467` / `0.2173` / `0.2312` | **`0.0492`** / `0.0512` / `0.0522` | **20,325** | `contacts = 16` · **PASS** |
| **V8 `gelatin-native.exe`** (`lights256`, embedded V8 `15.8`) | **Vulkan** | `0.058` | `0.0041` / `0.0105` / `0.0172` | **`1.4459`** / `1.5749` / `1.5985` | **692** | JSON + PNG · **PASS** |
| **V8 `gelatin-native.exe`** (`lights256`, embedded V8 `15.8`) | **Dx12** | `0.080` | `0.0037` / `0.0073` / `0.0187` | **`1.5104`** / `1.7633` / `1.7766` | **662** | JSON + PNG · **PASS** |

## Quick Start

Requires sibling checkouts of `../Gelatin4` and `../gelatin-three-bridge` (referenced by path in `Cargo.toml` for zero-drift shader & kernel sharing):

```bash
# Build all native binaries & 5 SIMD cdylib kernels in release mode
cargo +stable-x86_64-pc-windows-msvc build --release --workspace

# Run the pure-CPU release test suite (12/12 tests: Naga 41/41 WGSL, CLOD CPU raster, V8, Rapier3D, SIMD anim)
cargo +stable-x86_64-pc-windows-msvc test --release --workspace

# Run a headless native GPU benchmark (Vulkan or Direct3D 12)
./target/release/gelatin-native-bench --scene clod --backend vulkan --width 1280 --height 720 --frames 120 --headless --json --out out/vulkan-clod.png
./target/release/gelatin-native-bench --scene clod --backend dx12 --width 1280 --height 720 --frames 120 --headless --json --out out/dx12-clod.png

# Run via embedded V8 15.8 + W3C navigator.gpu host
./target/release/gelatin-native --scene lights256 --backend dx12 --headless --json
./target/release/gelatin-native --entry app/main.mjs --headless --json
```

## Scripts

- `scripts/extract-shaders.mjs` — Synchronizes `crates/gelatin-wgpu-host/generated/wgsl/*.wgsl` directly from `../Gelatin4/src/{gpu,meshlet}/`.
- `scripts/build-native-kernels.mjs` — Builds all 5 native cdylib kernels (`bvh`, `meshlet`, `solid`, `spatial`, `terrain`).
- `scripts/bench-native-engines.mjs` — Automated multi-scene native benchmark harness.
- `scripts/run-browserstack-native.mjs` — BrowserStack App Automate mobile device upload & telemetry runner.

## License

MIT
