<p align="center">
  <a href="https://gelatin.dev">
    <img src="./docs/banner.jpg" alt="Gelatin Native — Rust · wgpu · V8 · Desktop & Mobile Runtime" width="100%" />
  </a>
</p>

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-16a34a?style=flat-square" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/wgpu-31.0.1-2563eb?style=flat-square" alt="wgpu 31.0.1" />
  <img src="https://img.shields.io/badge/V8-15.8-0f172a?style=flat-square" alt="Embedded V8 15.8" />
  <a href="https://github.com/IanCadle/gelatin-native/actions"><img src="https://img.shields.io/github/actions/workflow/status/IanCadle/gelatin-native/build-native-mobile.yml?branch=main&style=flat-square&label=Mobile%20CI" alt="Mobile CI" /></a>
  <a href="https://gelatin.dev"><img src="https://img.shields.io/badge/website-gelatin.dev-0891b2?style=flat-square" alt="gelatin.dev" /></a>
</p>

# Gelatin Native (`@gelatin/native`)

**Gelatin Native** is the standalone Rust + **`wgpu 31.0.1`** + embedded **Google V8 (`15.8`)** / Apple **`JavaScriptCore`** desktop and mobile runtime for [**Gelatin**](https://github.com/IanCadle/Gelatin). It compiles and runs Gelatin's exact canonical WGSL shaders (**`60/60` standalone modules + `11/11` pipeline contracts** validated via `naga 31.0.1`, including portable **`enable wgpu_ray_query;`** hardware RT shaders) and native SIMD crates directly on **Vulkan**, **Direct3D 12**, **Metal**, **Android ARM64**, and **iOS ARM64** — producing self-contained native executables with zero Electron or Chromium bundle.

- **Website:** [gelatin.dev](https://gelatin.dev)
- **Core engine:** [`IanCadle/Gelatin`](https://github.com/IanCadle/Gelatin)
- **Three.js migration toolkit:** [`IanCadle/gelatin-three-bridge`](https://github.com/IanCadle/gelatin-three-bridge)
- **AI agents & LLMs:** read [`llms.txt`](./llms.txt) for crate layout, CLI flags, shader sync, and mobile build commands.

## Architecture & Binary Footprint

| Binary / Crate | Footprint / Role |
| :--- | :--- |
| **`gelatin-native-bench`** (`crates/gelatin-wgpu-host`) | **`~8.2 MB`** pure Rust `wgpu 31.0.1` + `winit 0.30` native host (`Vulkan` / `Direct3D 12` / `Metal`), `GPURenderBundle` replay, hardware `TIMESTAMP_QUERY`, headless PNG readback, `--backend vulkan\|dx12\|metal\|auto`, `--json` |
| **`gelatin-native`** (`crates/gelatin-js-runtime`) | Standalone JS/TS runner & zero-toolchain **`G4NATV01`** packager (`gelatin-native build`): full W3C WebGPU 1.0 `navigator.gpu` + real ES Module loader + windowed `winit 0.30` swapchain & continuous `rAF` + **`wgpu_ray_query`** BLAS/TLAS hardware RT + Apple **`MetalFX`** / opt-in `--features dlss-ngx,oidn` + transparent native HUD overlay (`WebView2 Composition` / `WKWebView`), embedding V8 `15.8` on Win/Linux/Android and Apple `JavaScriptCore` on macOS/iOS |
| **`crates/gelatin-anim`** | Native SIMD forward kinematics, glTF keyframe sampling (`STEP`/`LINEAR`/`CUBICSPLINE`), morph-target blending, and `36×65` (`2,340` joints) skin matrix palette (`0.030 ms/frame`) |
| **`crates/native-kernels/{bvh,meshlet,solid,spatial,terrain}`** | Native C-ABI `cdylib` wrappers compiling Gelatin's exact `#![no_std]` Rust kernel sources (`WASM_ABI_VERSION = 7`) with zero duplication |
| **`crates/gelatin-mobile-android`** & `mobile/android/` | Android `arm64-v8a` Vulkan `android-activity` / `GameActivity` native host + Gradle build |
| **`crates/gelatin-mobile-ios`** & `mobile/ios/` | iOS `aarch64` Metal C-ABI static library + `GelatinMetalViewController.swift` + `JavaScriptCore` host (`project.yml`, Xcode 16) |
| **`.github/workflows/build-native-mobile.yml`** & **`scripts/run-browserstack-native.mjs`** | Automated Android ARM64 APK + Apple Metal / iOS ARM64 builds and BrowserStack App Automate real-device telemetry runner |

## Hardware-Verified Performance & Parity

### Desktop — NVIDIA GeForce RTX 3060 (Vulkan & Direct3D 12)

Measured at **`1280×720`**, `120` frames, `--headless --json` (`TIMESTAMP_QUERY` hardware timers, `0` wgpu validation errors, rendered PNGs verified):

| Scene / Binary | Backend | CPU Build (ms) | CPU med / p95 / p99 (ms) | GPU med / p95 / p99 (ms) | GPU FPS | Verification |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`furnace`** (15 spheres, uniform `Rgba16Float` HDRI) | **Vulkan** | `0.091` | `0.0024` / `0.0039` / `0.0067` | **`0.0840`** / `0.0840` / `0.0911` | **11,905** | `furnaceDiff = 1.000 / 255` · **PASS** |
| **`furnace`** (15 spheres, uniform `Rgba16Float` HDRI) | **Dx12** | `0.077` | `0.0030` / `0.0049` / `0.0194` | **`0.1004`** / `0.1034` / `0.1116` | **9,960** | `furnaceDiff = 1.000 / 255` · **PASS** |
| **`lights256`** (`256` clustered lights + `256` PBR spheres) | **Vulkan** | `0.052` | `0.0044` / `0.0195` / `0.1187` | **`1.4572`** / `1.5821` / `1.6579` | **686** | `98,304` vtris · **PASS** |
| **`lights256`** (`256` clustered lights + `256` PBR spheres) | **Dx12** | `0.086` | `0.0070` / `0.0146` / `0.0311` | **`1.5084`** / `1.7572` / `1.8227` | **663** | `98,304` vtris · **PASS** |
| **`clod`** (`102.76M` virtual tris, `16,888` draws) | **Vulkan** | `25.943` | `0.0036` / `0.0056` / `0.0107` | **`0.7455`** / `0.7465` / `0.7484` | **1,341** | `1,287 × 3,136` CLOD · **PASS** |
| **`clod`** (`102.76M` virtual tris, `16,888` draws) | **Dx12** | `29.212` | `0.0035` / `0.0067` / `0.0131` | **`0.8366`** / `0.8387` / `0.8428` | **1,195** | `1,287 × 3,136` CLOD · **PASS** |
| **`anim36`** (`2,340` SIMD joints + `16` `rapier3d 0.36` crates) | **Vulkan** | `0.921` | `0.1316` / `0.1741` / `0.2244` | **`0.0451`** / `0.0471` / `0.0573` | **22,173** | `contacts = 16` · **PASS** |
| **`anim36`** (`2,340` SIMD joints + `16` `rapier3d 0.36` crates) | **Dx12** | `0.935` | `0.1467` / `0.2173` / `0.2312` | **`0.0492`** / `0.0512` / `0.0522` | **20,325** | `contacts = 16` · **PASS** |
| **V8 `gelatin-native`** (`lights256`, embedded V8 `15.8`) | **Vulkan** | `0.058` | `0.0041` / `0.0105` / `0.0172` | **`1.4459`** / `1.5749` / `1.5985` | **692** | JSON + PNG · **PASS** |
| **V8 `gelatin-native`** (`lights256`, embedded V8 `15.8`) | **Dx12** | `0.080` | `0.0037` / `0.0073` / `0.0187` | **`1.5104`** / `1.7633` / `1.7766` | **662** | JSON + PNG · **PASS** |

### Mobile & Apple Silicon — Android Vulkan & Apple Metal

| Platform / Target | Scene / Suite | Result |
| :--- | :--- | :--- |
| **Samsung Galaxy S25 (`arm64-v8a` Vulkan APK)** | `lights256` @ `1920×1080` | **`453 FPS`** (`2.21 ms/frame`, `2.7 µs` CPU median, `0` errors) |
| **Samsung Galaxy S25 (`arm64-v8a` Vulkan APK)** | `clod` @ `1920×1080` | **`452 FPS`** (`2.21 ms/frame`, `2.7 µs` CPU median, `0` errors) |
| **Apple Silicon macOS (`Metal`)** | Native GPU & `naga 31.0.1` suite | **3/3 live Apple Metal GPU tests PASS**, `0` errors |
| **iOS `aarch64-apple-ios` (Xcode 16)** | `GelatinMobile.app` Metal staticlib | **`BUILD SUCCEEDED`**, `0` errors |

## Quick Start

Core runtime crates (`gelatin-wgpu-host`, `gelatin-js-runtime`, `gelatin-anim`, and both mobile targets) build standalone using vendored `crates/vendor/` crates and extracted canonical shaders. Re-syncing shaders or building the 5 native `cdylib` kernels uses a sibling `../Gelatin` checkout.

```bash
# Build default native runtime binaries in release mode
cargo build --release

# Run the workspace test suite (Naga 60/60 WGSL + 11/11 contracts, HW Ray Queries, mountViewer E2E, G4NATV01 packager, HUD, Rapier3D, SIMD anim)
cargo test --release

# Run an unmodified Gelatin ESM app in a live native Vulkan/Metal/DX12 window
./target/release/gelatin-native --entry app/main.mjs --backend auto

# Package into a zero-toolchain standalone executable (appends 64B-aligned G4NATV01 VFS + CRC-32 trailer)
./target/release/gelatin-native build app/main.mjs --out dist/MyGame.exe --gui

# Optional Tier-2 proprietary/denoiser bridges (strict MIT hygiene: runtime libloading only, 0 vendored DLLs)
cargo build --release --features "dlss-ngx oidn"
```

## Scripts

- `scripts/extract-shaders.mjs` — Synchronizes `crates/gelatin-wgpu-host/generated/wgsl/*.wgsl` and `crates/vendor/` directly from `../Gelatin/src/{gpu,meshlet}/`.
- `scripts/build-native-kernels.mjs` — Builds all 5 native SIMD `cdylib` kernels (`bvh`, `meshlet`, `solid`, `spatial`, `terrain`).
- `scripts/bench-native-engines.mjs` — Automated multi-scene native benchmark harness.
- `scripts/run-browserstack-native.mjs` — BrowserStack App Automate mobile device upload & telemetry runner.

## License

Released under the [MIT License](./LICENSE). Third-party crate notices are listed in [`NOTICE`](./NOTICE).
