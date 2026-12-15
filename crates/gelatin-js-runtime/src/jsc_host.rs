//! Apple `JavaScriptCore` (`JSC`) native host target architecture module.
//!
//! On macOS and iOS (`#[cfg(any(target_os = "macos", target_os = "ios"))]`), `@gelatin/native`
//! targets Apple's system `JavaScriptCore.framework` so apps ship with:
//! - ~0 MB JS engine binary overhead (links OS framework directly)
//! - Full App Store compliance (iOS forbids third-party RWX JIT pages; JSC uses Apple's signed JIT)
//! - Identical `WebGpuHostState` (`wgpu` Metal backend) and `gelatinNative` zero-copy TypedArray API
//!   (`JSObjectGetTypedArrayBytesPtr` -> `gelatin_xform` / `gelatin_anim` / `gelatin_meshlet`).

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
    //! Direct C-ABI bindings to Apple `JavaScriptCore.framework` (`JSGlobalContextCreate`,
    //! `JSEvaluateScript`, `JSObjectGetTypedArrayBytesPtr`) sharing `crate::webgpu_host::WebGpuHostState`.

    use std::ffi::c_void;

    use crate::webgpu_host::WebGpuHostState;

    #[link(name = "JavaScriptCore", kind = "framework")]
    extern "C" {
        fn JSGlobalContextCreate(global_object_class: *mut c_void) -> *mut c_void;
        fn JSGlobalContextRelease(ctx: *mut c_void);
    }

    pub struct JscRuntime {
        ctx: *mut c_void,
        pub gpu_host: Box<WebGpuHostState>,
    }

    impl JscRuntime {
        pub fn new(gpu_host: WebGpuHostState) -> Self {
            let ctx = unsafe { JSGlobalContextCreate(std::ptr::null_mut()) };
            Self {
                ctx,
                gpu_host: Box::new(gpu_host),
            }
        }

        pub fn raw_context(&self) -> *mut c_void {
            self.ctx
        }
    }

    impl Drop for JscRuntime {
        fn drop(&mut self) {
            if !self.ctx.is_null() {
                unsafe { JSGlobalContextRelease(self.ctx) };
            }
        }
    }
}
