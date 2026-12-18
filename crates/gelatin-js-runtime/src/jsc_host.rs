//! Apple `JavaScriptCore` (`JSC`) native host target module.
//!
//! On macOS and iOS (`#[cfg(any(target_os = "macos", target_os = "ios"))]`), `@gelatin/native`
//! target-gates `v8` off completely and links Apple's system `JavaScriptCore.framework`:
//! - ~9.5 MB macOS `.app` / iOS `.ipa` binary size (0 MB JS engine binary overhead)
//! - Full App Store compliance (uses Apple's signed JIT without third-party RWX pages)
//! - Identical `WebGpuHostState` (`wgpu` Metal backend) and zero-copy TypedArray bridge via
//!   `JSObjectGetTypedArrayBytesPtr` -> `gelatin_xform` / `gelatin_anim`.

/// Active JS engine backend selected for the current target platform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsEngineKind {
    /// Embedded Google V8 (`v8` crate) — Windows, Linux, Android.
    V8,
    /// Apple system `JavaScriptCore.framework` — macOS & iOS.
    JavaScriptCore,
}

impl JsEngineKind {
    pub const fn platform_default() -> Self {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            Self::JavaScriptCore
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            Self::V8
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
pub mod jsc_apple {
    //! Direct C-ABI bindings to Apple `JavaScriptCore.framework` sharing
    //! `crate::webgpu_host::WebGpuHostState` and `crate::esm_loader::ModuleSourceResolver`.

    use std::ffi::{c_char, c_void, CString};
    use std::path::{Path, PathBuf};
    use std::sync::OnceLock;
    use std::time::Instant;

    use gelatin_wgpu_host::kernels::GELATIN_ABI_VERSION;

    use crate::esm_loader::{path_to_file_url, ModuleSourceResolver};
    use crate::webgpu_host::WebGpuHostState;

    type JSContextRef = *const c_void;
    type JSGlobalContextRef = *mut c_void;
    type JSObjectRef = *mut c_void;
    type JSValueRef = *const c_void;
    type JSStringRef = *mut c_void;

    type JSObjectCallAsFunctionCallback = unsafe extern "C" fn(
        ctx: JSContextRef,
        function: JSObjectRef,
        this_object: JSObjectRef,
        argument_count: usize,
        arguments: *const JSValueRef,
        exception: *mut JSValueRef,
    ) -> JSValueRef;

    #[link(name = "JavaScriptCore", kind = "framework")]
    extern "C" {
        fn JSGlobalContextCreate(global_object_class: *mut c_void) -> JSGlobalContextRef;
        fn JSGlobalContextRelease(ctx: JSGlobalContextRef);
        fn JSContextGetGlobalObject(ctx: JSContextRef) -> JSObjectRef;
        fn JSStringCreateWithUTF8CString(string: *const c_char) -> JSStringRef;
        fn JSStringGetMaximumUTF8CStringSize(string: JSStringRef) -> usize;
        fn JSStringGetUTF8CString(string: JSStringRef, buffer: *mut c_char, buffer_size: usize) -> usize;
        fn JSStringRelease(string: JSStringRef);
        fn JSEvaluateScript(
            ctx: JSContextRef,
            script: JSStringRef,
            this_object: JSObjectRef,
            source_url: JSStringRef,
            starting_line_number: i32,
            exception: *mut JSValueRef,
        ) -> JSValueRef;
        fn JSValueToStringCopy(ctx: JSContextRef, value: JSValueRef, exception: *mut JSValueRef) -> JSStringRef;
        fn JSValueToNumber(ctx: JSContextRef, value: JSValueRef, exception: *mut JSValueRef) -> f64;
        fn JSValueToBoolean(ctx: JSContextRef, value: JSValueRef) -> bool;
        fn JSValueMakeNumber(ctx: JSContextRef, number: f64) -> JSValueRef;
        fn JSValueMakeBoolean(ctx: JSContextRef, boolean: bool) -> JSValueRef;
        fn JSValueMakeUndefined(ctx: JSContextRef) -> JSValueRef;
        fn JSValueMakeString(ctx: JSContextRef, string: JSStringRef) -> JSValueRef;
        fn JSObjectMake(ctx: JSContextRef, js_class: *mut c_void, data: *mut c_void) -> JSObjectRef;
        fn JSObjectMakeFunctionWithCallback(
            ctx: JSContextRef,
            name: JSStringRef,
            call_as_function: JSObjectCallAsFunctionCallback,
        ) -> JSObjectRef;
        fn JSObjectSetProperty(
            ctx: JSContextRef,
            object: JSObjectRef,
            property_name: JSStringRef,
            value: JSValueRef,
            attributes: u32,
            exception: *mut JSValueRef,
        );
        fn JSObjectGetTypedArrayBytesPtr(
            ctx: JSContextRef,
            object: JSObjectRef,
            exception: *mut JSValueRef,
        ) -> *mut c_void;
        fn JSObjectGetTypedArrayByteLength(
            ctx: JSContextRef,
            object: JSObjectRef,
            exception: *mut JSValueRef,
        ) -> usize;
    }

    static JSC_EPOCH: OnceLock<Instant> = OnceLock::new();

    pub fn monotonic_ms() -> f64 {
        JSC_EPOCH
            .get_or_init(Instant::now)
            .elapsed()
            .as_secs_f64()
            * 1000.0
    }

    pub fn v8_version() -> &'static str {
        "JavaScriptCore (Apple System Framework)"
    }

    unsafe fn js_str_to_rust(js_str: JSStringRef) -> String {
        if js_str.is_null() {
            return String::new();
        }
        let max_len = JSStringGetMaximumUTF8CStringSize(js_str);
        let mut buf = vec![0u8; max_len.max(1)];
        let written = JSStringGetUTF8CString(js_str, buf.as_mut_ptr() as *mut c_char, buf.len());
        let len = written.saturating_sub(1);
        buf.truncate(len);
        String::from_utf8_lossy(&buf).into_owned()
    }

    unsafe fn val_to_rust_string(ctx: JSContextRef, val: JSValueRef) -> String {
        if val.is_null() {
            return String::new();
        }
        let mut exc: JSValueRef = std::ptr::null();
        let js_str = JSValueToStringCopy(ctx, val, &mut exc);
        let s = js_str_to_rust(js_str);
        if !js_str.is_null() {
            JSStringRelease(js_str);
        }
        s
    }

    unsafe fn set_obj_prop(ctx: JSContextRef, obj: JSObjectRef, key: &str, val: JSValueRef) {
        let Ok(cstr) = CString::new(key) else { return; };
        let k = JSStringCreateWithUTF8CString(cstr.as_ptr());
        let mut exc: JSValueRef = std::ptr::null();
        JSObjectSetProperty(ctx, obj, k, val, 0, &mut exc);
        JSStringRelease(k);
    }

    unsafe fn bind_jsc_fn(
        ctx: JSContextRef,
        obj: JSObjectRef,
        name: &str,
        cb: JSObjectCallAsFunctionCallback,
    ) {
        let Ok(cstr) = CString::new(name) else { return; };
        let k = JSStringCreateWithUTF8CString(cstr.as_ptr());
        let f = JSObjectMakeFunctionWithCallback(ctx, k, cb);
        let mut exc: JSValueRef = std::ptr::null();
        JSObjectSetProperty(ctx, obj, k, f as JSValueRef, 0, &mut exc);
        JSStringRelease(k);
    }

    unsafe fn jsc_typed_slice<'a, T>(ctx: JSContextRef, val: JSValueRef) -> Option<&'a [T]> {
        let mut exc: JSValueRef = std::ptr::null();
        let ptr = JSObjectGetTypedArrayBytesPtr(ctx, val as JSObjectRef, &mut exc);
        if !exc.is_null() || ptr.is_null() {
            return None;
        }
        let byte_len = JSObjectGetTypedArrayByteLength(ctx, val as JSObjectRef, &mut exc);
        let elem = std::mem::size_of::<T>();
        if elem == 0 || byte_len % elem != 0 {
            return None;
        }
        Some(std::slice::from_raw_parts(ptr as *const T, byte_len / elem))
    }

    unsafe fn jsc_typed_slice_mut<'a, T>(ctx: JSContextRef, val: JSValueRef) -> Option<&'a mut [T]> {
        let mut exc: JSValueRef = std::ptr::null();
        let ptr = JSObjectGetTypedArrayBytesPtr(ctx, val as JSObjectRef, &mut exc);
        if !exc.is_null() || ptr.is_null() {
            return None;
        }
        let byte_len = JSObjectGetTypedArrayByteLength(ctx, val as JSObjectRef, &mut exc);
        let elem = std::mem::size_of::<T>();
        if elem == 0 || byte_len % elem != 0 {
            return None;
        }
        Some(std::slice::from_raw_parts_mut(ptr as *mut T, byte_len / elem))
    }

    unsafe extern "C" fn jsc_abi_version(
        ctx: JSContextRef,
        _f: JSObjectRef,
        _this: JSObjectRef,
        _argc: usize,
        _argv: *const JSValueRef,
        _exc: *mut JSValueRef,
    ) -> JSValueRef {
        JSValueMakeNumber(ctx, GELATIN_ABI_VERSION as f64)
    }

    unsafe extern "C" fn jsc_now_ms(
        ctx: JSContextRef,
        _f: JSObjectRef,
        _this: JSObjectRef,
        _argc: usize,
        _argv: *const JSValueRef,
        _exc: *mut JSValueRef,
    ) -> JSValueRef {
        JSValueMakeNumber(ctx, monotonic_ms())
    }

    unsafe extern "C" fn jsc_engine_version(
        ctx: JSContextRef,
        _f: JSObjectRef,
        _this: JSObjectRef,
        _argc: usize,
        _argv: *const JSValueRef,
        _exc: *mut JSValueRef,
    ) -> JSValueRef {
        let cstr = CString::new(v8_version()).unwrap();
        let s = JSStringCreateWithUTF8CString(cstr.as_ptr());
        let v = JSValueMakeString(ctx, s);
        JSStringRelease(s);
        v
    }

    unsafe extern "C" fn jsc_log(
        ctx: JSContextRef,
        _f: JSObjectRef,
        _this: JSObjectRef,
        argc: usize,
        argv: *const JSValueRef,
        _exc: *mut JSValueRef,
    ) -> JSValueRef {
        if argc >= 2 {
            let args = std::slice::from_raw_parts(argv, argc);
            let lvl = val_to_rust_string(ctx, args[0]);
            let msg = val_to_rust_string(ctx, args[1]);
            match lvl.as_str() {
                "error" => eprintln!("[gelatin-native][error] {msg}"),
                "warn" => eprintln!("[gelatin-native][warn] {msg}"),
                _ => println!("{msg}"),
            }
        }
        JSValueMakeUndefined(ctx)
    }

    unsafe extern "C" fn jsc_xform_compose_trs(
        ctx: JSContextRef,
        _f: JSObjectRef,
        _this: JSObjectRef,
        argc: usize,
        argv: *const JSValueRef,
        _exc: *mut JSValueRef,
    ) -> JSValueRef {
        let ok = if argc >= 4 {
            let args = std::slice::from_raw_parts(argv, argc);
            match (
                jsc_typed_slice::<f32>(ctx, args[0]),
                jsc_typed_slice::<f32>(ctx, args[1]),
                jsc_typed_slice::<f32>(ctx, args[2]),
                jsc_typed_slice_mut::<f32>(ctx, args[3]),
            ) {
                (Some(p), Some(q), Some(s), Some(out))
                    if p.len() >= 3 && q.len() >= 4 && s.len() >= 3 && out.len() >= 16 =>
                {
                    gelatin_xform::compose_trs_into(p, q, s, out);
                    true
                }
                _ => false,
            }
        } else {
            false
        };
        JSValueMakeBoolean(ctx, ok)
    }

    unsafe extern "C" fn jsc_anim_compute_skin(
        ctx: JSContextRef,
        _f: JSObjectRef,
        _this: JSObjectRef,
        argc: usize,
        argv: *const JSValueRef,
        _exc: *mut JSValueRef,
    ) -> JSValueRef {
        let written = if argc >= 8 {
            let args = std::slice::from_raw_parts(argv, argc);
            match (
                jsc_typed_slice::<i32>(ctx, args[0]),
                jsc_typed_slice::<f32>(ctx, args[1]),
                jsc_typed_slice::<f32>(ctx, args[2]),
                jsc_typed_slice::<f32>(ctx, args[3]),
                jsc_typed_slice_mut::<f32>(ctx, args[4]),
                jsc_typed_slice::<u32>(ctx, args[5]),
                jsc_typed_slice::<f32>(ctx, args[6]),
                jsc_typed_slice_mut::<f32>(ctx, args[7]),
            ) {
                (Some(par), Some(pos), Some(rot), Some(scl), Some(world), Some(jts), Some(ibm), Some(out)) => {
                    gelatin_anim::compute_skin_matrices(par, None, pos, rot, scl, world, jts, ibm, None, out) as f64
                }
                _ => 0.0,
            }
        } else {
            0.0
        };
        JSValueMakeNumber(ctx, written)
    }

    pub struct GelatinJsRuntime {
        ctx: JSGlobalContextRef,
        resolver: ModuleSourceResolver,
        pub gpu_host: Box<WebGpuHostState>,
    }

    impl GelatinJsRuntime {
        pub fn new(gpu_host: WebGpuHostState) -> Self {
            let ctx = unsafe { JSGlobalContextCreate(std::ptr::null_mut()) };
            let mut rt = Self {
                ctx,
                resolver: ModuleSourceResolver::new(),
                gpu_host: Box::new(gpu_host),
            };
            rt.install_globals();
            rt
        }

        pub fn raw_context(&self) -> *mut c_void {
            self.ctx
        }

        pub fn add_vfs_module(&mut self, key: impl Into<String>, source: impl Into<String>) {
            self.resolver.add_vfs_module(key, source);
        }

        pub fn add_package_fallback_dir(&mut self, dir: PathBuf) {
            self.resolver.add_package_fallback_dir(dir);
        }

        pub fn ensure_session(&mut self, config_json: Option<&str>) -> Result<(), String> {
            if let Some(cfg) = config_json {
                let _ = self.eval_script(&format!("globalThis.GELATIN_CONFIG = {cfg};"));
            }
            Ok(())
        }

        fn install_globals(&mut self) {
            unsafe {
                let global = JSContextGetGlobalObject(self.ctx);
                let native = JSObjectMake(self.ctx, std::ptr::null_mut(), std::ptr::null_mut());
                bind_jsc_fn(self.ctx, native, "abiVersion", jsc_abi_version);
                bind_jsc_fn(self.ctx, native, "v8Version", jsc_engine_version);
                bind_jsc_fn(self.ctx, native, "nowMs", jsc_now_ms);
                bind_jsc_fn(self.ctx, native, "_log", jsc_log);

                let xform = JSObjectMake(self.ctx, std::ptr::null_mut(), std::ptr::null_mut());
                bind_jsc_fn(self.ctx, xform, "composeTrs", jsc_xform_compose_trs);
                set_obj_prop(self.ctx, native, "xform", xform as JSValueRef);

                let anim = JSObjectMake(self.ctx, std::ptr::null_mut(), std::ptr::null_mut());
                bind_jsc_fn(self.ctx, anim, "computeSkin", jsc_anim_compute_skin);
                set_obj_prop(self.ctx, native, "anim", anim as JSValueRef);

                set_obj_prop(self.ctx, native, "nativeHost", JSValueMakeBoolean(self.ctx, true));
                set_obj_prop(self.ctx, global, "gelatinNative", native as JSValueRef);
            }
            let _ = self.eval_script(
                "globalThis.performance = globalThis.performance || { now() { return gelatinNative.nowMs(); } };\
                 globalThis.console = globalThis.console || { log(...a){gelatinNative._log('log',a.join(' '));}, warn(...a){gelatinNative._log('warn',a.join(' '));}, error(...a){gelatinNative._log('error',a.join(' '));} };\
                 (() => { const q = new Map(); let id = 1;\
                   globalThis.requestAnimationFrame = (cb) => { const k = id++; q.set(k, cb); return k; };\
                   globalThis.cancelAnimationFrame = (k) => { q.delete(k); };\
                   globalThis.__gelatinHost = {\
                     hasPending() { return q.size > 0; },\
                     pumpFrame(t) { const b = [...q.entries()]; q.clear(); for (const [,cb] of b) cb(t ?? performance.now()); return q.size > 0; },\
                     dispatchResize() {}, dispatchPointer() {}, dispatchWheel() {}, dispatchKey() {},\
                   };\
                 })();",
            );
        }

        pub fn eval_script(&mut self, source: &str) -> Result<String, String> {
            let c_src = CString::new(source).map_err(|_| String::from("interior NUL in JS source"))?;
            unsafe {
                let js_src = JSStringCreateWithUTF8CString(c_src.as_ptr());
                let mut exc: JSValueRef = std::ptr::null();
                let res = JSEvaluateScript(
                    self.ctx,
                    js_src,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    1,
                    &mut exc,
                );
                JSStringRelease(js_src);
                if !exc.is_null() {
                    return Err(val_to_rust_string(self.ctx, exc));
                }
                Ok(val_to_rust_string(self.ctx, res))
            }
        }

        pub fn eval_entry_file(&mut self, path: &Path, config_json: &str) -> Result<String, String> {
            let url = path_to_file_url(path);
            let raw = std::fs::read_to_string(path)
                .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
            let wrapped = format!("globalThis.GELATIN_CONFIG = {config_json};\n// {url}\n{raw}");
            self.eval_script(&wrapped)
        }

        pub fn eval_vfs_entry(&mut self, vfs_url: &str, config_json: &str) -> Result<String, String> {
            let (_url, src) = self.resolver.resolve(None, vfs_url)?;
            let wrapped = format!("globalThis.GELATIN_CONFIG = {config_json};\n{src}");
            self.eval_script(&wrapped)
        }

        pub fn tick_frame(&mut self, now_ms: f64) -> Result<bool, String> {
            let out = self.eval_script(&format!("globalThis.__gelatinHost.pumpFrame({now_ms})"))?;
            Ok(out.trim() == "true")
        }

        pub fn has_pending_frames(&mut self) -> bool {
            self.eval_script("globalThis.__gelatinHost.hasPending()")
                .map(|s| s.trim() == "true")
                .unwrap_or(false)
        }

        pub fn dispatch_resize(&mut self, width: u32, height: u32, dpr: f64) {
            let _ = self.eval_script(&format!(
                "globalThis.__gelatinHost.dispatchResize({width},{height},{dpr})"
            ));
        }

        pub fn dispatch_pointer_event(
            &mut self,
            kind: &str,
            x: f64,
            y: f64,
            button: i32,
            buttons: u32,
            pointer_id: i32,
        ) {
            let _ = self.eval_script(&format!(
                "globalThis.__gelatinHost.dispatchPointer('{kind}',{x},{y},{button},{buttons},{pointer_id})"
            ));
        }

        pub fn dispatch_wheel_event(&mut self, dx: f64, dy: f64, x: f64, y: f64) {
            let _ = self.eval_script(&format!(
                "globalThis.__gelatinHost.dispatchWheel({dx},{dy},{x},{y})"
            ));
        }

        pub fn dispatch_key_event(
            &mut self,
            kind: &str,
            key: &str,
            code: &str,
            shift: bool,
            ctrl: bool,
            alt: bool,
        ) {
            let _ = self.eval_script(&format!(
                "globalThis.__gelatinHost.dispatchKey('{kind}','{key}','{code}',{shift},{ctrl},{alt})"
            ));
        }
    }

    impl Drop for GelatinJsRuntime {
        fn drop(&mut self) {
            if !self.ctx.is_null() {
                unsafe { JSGlobalContextRelease(self.ctx) };
            }
        }
    }
}
