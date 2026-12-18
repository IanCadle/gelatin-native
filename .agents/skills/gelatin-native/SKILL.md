---
name: gelatin-native
description: Build, run, and verify native desktop and mobile Gelatin apps using `@gelatin/native` (`wgpu 31.0.1` + embedded V8 / Apple JavaScriptCore).
---

# Gelatin Native (`@gelatin/native`)

Read [`llms.txt`](../../../llms.txt) before authoring or modifying native host code. Never duplicate or hand-fork WGSL inside `crates/gelatin-wgpu-host/generated/wgsl/`; fix shaders at the root in `@gelatin/engine` and re-run `node scripts/extract-shaders.mjs`.

## Workflow

1. **Sync shaders & ABI crates** from sibling `../Gelatin` whenever WGSL or ABI changes:
   `node scripts/extract-shaders.mjs`
2. **Run unmodified Gelatin ESM entrypoints natively** (windowed by default, `--headless` for CI, `--cpu-only` for Naga validation):
   `gelatin-native --entry app/main.mjs [--width 1280] [--height 720] [--backend auto|vulkan|dx12|metal] [--headless] [--json]`
3. **Branch on capabilities, not OS** inside your JS/TS app via `viewer.capabilities()` (`nativeHost`, `rayQuery`, `nativeUpscalers`, `nativeHud`) and `globalThis.gelatinNative`. Keep `navigator.gpu` 100% W3C-standard.
4. **Verify workspace & Naga 31.0.1 contracts** before pushing:
   `cargo test --workspace`

## Invariants

- **Windows `--backend auto` prefers Vulkan 1.2+** so `naga 31.0.1` emits SPIR-V in-process with zero proprietary `dxil.dll`.
- **Apple targets (`macos`, `ios`) target-gate `v8` off** and link system `JavaScriptCore.framework` for ~9.5 MB App Store-compliant binaries.
- **Strict MIT hygiene:** never vendor proprietary binaries (`dxil.dll`, `nvngx_dlss.dll`) into the repository.
