//! Zero-dependency ES Module specifier resolver shared by V8 (`v8::Module`), Apple JSC,
//! and `gelatin-native build` (`G4NATV01` embedded VFS archives).
//!
//! Resolves:
//! - Virtual VFS modules (`vfs://...`) for zero-extraction single-binary executables
//! - Relative filesystem ESM paths (`./foo.mjs`, `../bar.js`, `file:///...`)
//! - Bare package specifiers (`@gelatin/engine`, `@gelatin/engine/viewer`, etc.) via
//!   `node_modules/<pkg>/package.json` `"exports"` + sibling `../Gelatin` dev fallback.

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};

#[derive(Default, Clone, Debug)]
pub struct ModuleSourceResolver {
    pub vfs: HashMap<String, String>,
    pub package_fallbacks: Vec<PathBuf>,
}

impl ModuleSourceResolver {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_vfs_module(&mut self, key: impl Into<String>, source: impl Into<String>) {
        let norm = normalize_vfs_key(&key.into());
        self.vfs.insert(norm, source.into());
    }

    pub fn add_package_fallback_dir(&mut self, dir: PathBuf) {
        self.package_fallbacks.push(dir);
    }

    /// Resolve `(referrer_url, specifier)` -> `(canonical_url, utf8_source)`.
    pub fn resolve(&self, referrer: Option<&str>, specifier: &str) -> Result<(String, String), String> {
        let spec = specifier.trim();
        if spec.is_empty() {
            return Err(String::from("empty module specifier"));
        }

        // 1. Direct or relative VFS resolution (used by `G4NATV01` packager and in-memory tests).
        if spec.starts_with("vfs://") {
            let key = normalize_vfs_key(spec);
            if let Some(src) = self.vfs.get(&key) {
                return Ok((key, src.clone()));
            }
            return Err(format!("VFS module not found: '{spec}'"));
        }
        if let Some(ref_url) = referrer {
            if ref_url.starts_with("vfs://") && (spec.starts_with("./") || spec.starts_with("../") || spec.starts_with('/')) {
                let resolved = resolve_vfs_relative(ref_url, spec);
                if let Some(src) = self.vfs.get(&resolved) {
                    return Ok((resolved, src.clone()));
                }
                return Err(format!("VFS relative module '{spec}' not found from '{ref_url}' (resolved '{resolved}')"));
            }
        }
        if let Some(src) = self.vfs.get(spec) {
            return Ok((spec.to_string(), src.clone()));
        }
        let vfs_pkg_key = format!("vfs://pkg/{spec}");
        if let Some(src) = self.vfs.get(&vfs_pkg_key) {
            return Ok((vfs_pkg_key, src.clone()));
        }

        // 2. Absolute file:// URL
        if spec.starts_with("file://") {
            let path = file_url_to_path(spec)?;
            return load_disk_module(&path);
        }

        // 3. Relative filesystem path (`./`, `../`) or absolute OS path
        if spec.starts_with("./") || spec.starts_with("../") || Path::new(spec).is_absolute() {
            let base_dir = referrer
                .and_then(|r| file_url_to_path(r).ok())
                .and_then(|p| p.parent().map(Path::to_path_buf))
                .or_else(|| std::env::current_dir().ok())
                .unwrap_or_else(|| PathBuf::from("."));
            let candidate = if Path::new(spec).is_absolute() {
                PathBuf::from(spec)
            } else {
                base_dir.join(spec)
            };
            return load_disk_module(&candidate);
        }

        // 4. Bare package specifier (`@scope/name[/subpath]` or `pkg[/subpath]`)
        let (pkg_name, subpath) = split_bare_specifier(spec);
        let search_start = referrer
            .and_then(|r| file_url_to_path(r).ok())
            .and_then(|p| p.parent().map(Path::to_path_buf))
            .or_else(|| std::env::current_dir().ok())
            .unwrap_or_else(|| PathBuf::from("."));

        // Walk up ancestor directories searching `node_modules/<pkg_name>`
        let mut cur = Some(search_start.as_path());
        while let Some(dir) = cur {
            let nm_pkg = dir.join("node_modules").join(&pkg_name);
            if nm_pkg.join("package.json").is_file() {
                if let Ok(resolved) = resolve_package_subpath(&nm_pkg, &subpath) {
                    return load_disk_module(&resolved);
                }
            }
            // Sibling checkout convenience for `@gelatin/engine` in monorepo/Desktop layouts
            if pkg_name == "@gelatin/engine" {
                let sib = dir.join("Gelatin");
                if is_gelatin_engine_dir(&sib) {
                    if let Ok(resolved) = resolve_package_subpath(&sib, &subpath) {
                        return load_disk_module(&resolved);
                    }
                }
            }
            cur = dir.parent();
        }

        // Explicit package fallback directories (e.g. configured by host / tests)
        for fb in &self.package_fallbacks {
            let candidate_pkg = if fb.join("package.json").is_file() {
                fb.clone()
            } else {
                fb.join("node_modules").join(&pkg_name)
            };
            if candidate_pkg.join("package.json").is_file() {
                if pkg_name != "@gelatin/engine" || is_gelatin_engine_dir(&candidate_pkg) {
                    if let Ok(resolved) = resolve_package_subpath(&candidate_pkg, &subpath) {
                        return load_disk_module(&resolved);
                    }
                }
            }
        }

        Err(format!(
            "cannot resolve ES module '{spec}' from '{}'",
            referrer.unwrap_or("<root>")
        ))
    }
}

pub fn path_to_file_url(path: &Path) -> String {
    let abs = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let raw = abs.to_string_lossy().replace('\\', "/");
    // Strip Windows extended-length prefix `//?/C:/...`
    let cleaned = raw.strip_prefix("//?/").unwrap_or(&raw);
    if cleaned.starts_with('/') {
        format!("file://{cleaned}")
    } else {
        format!("file:///{cleaned}")
    }
}

pub fn file_url_to_path(url: &str) -> Result<PathBuf, String> {
    if let Some(rest) = url.strip_prefix("file:///") {
        // On Windows `file:///C:/foo` -> `C:/foo`; on Unix `file:///home/foo` -> `/home/foo`
        #[cfg(target_os = "windows")]
        {
            Ok(PathBuf::from(rest))
        }
        #[cfg(not(target_os = "windows"))]
        {
            Ok(PathBuf::from(format!("/{rest}")))
        }
    } else if let Some(rest) = url.strip_prefix("file://") {
        Ok(PathBuf::from(rest))
    } else {
        Ok(PathBuf::from(url))
    }
}

fn load_disk_module(path: &Path) -> Result<(String, String), String> {
    let resolved = if path.is_file() {
        path.to_path_buf()
    } else if path.with_extension("mjs").is_file() {
        path.with_extension("mjs")
    } else if path.with_extension("js").is_file() {
        path.with_extension("js")
    } else if path.join("index.mjs").is_file() {
        path.join("index.mjs")
    } else if path.join("index.js").is_file() {
        path.join("index.js")
    } else {
        return Err(format!("module file not found: '{}'", path.display()));
    };
    let canon = std::fs::canonicalize(&resolved).unwrap_or(resolved);
    let src = std::fs::read_to_string(&canon)
        .map_err(|e| format!("failed to read module '{}': {e}", canon.display()))?;
    Ok((path_to_file_url(&canon), src))
}

fn normalize_vfs_key(key: &str) -> String {
    if let Some(rest) = key.strip_prefix("vfs://") {
        let mut parts: Vec<&str> = Vec::new();
        for seg in rest.split('/') {
            match seg {
                "" | "." => {}
                ".." => {
                    parts.pop();
                }
                s => parts.push(s),
            }
        }
        format!("vfs://{}", parts.join("/"))
    } else {
        key.to_string()
    }
}

fn resolve_vfs_relative(referrer: &str, spec: &str) -> String {
    let base = referrer.strip_prefix("vfs://").unwrap_or(referrer);
    let parent = match base.rfind('/') {
        Some(idx) => &base[..idx],
        None => "",
    };
    let joined = if spec.starts_with('/') {
        format!("vfs://{}", spec.trim_start_matches('/'))
    } else if parent.is_empty() {
        format!("vfs://{spec}")
    } else {
        format!("vfs://{parent}/{spec}")
    };
    normalize_vfs_key(&joined)
}

fn split_bare_specifier(spec: &str) -> (String, String) {
    if spec.starts_with('@') {
        let mut it = spec.splitn(3, '/');
        let scope = it.next().unwrap_or("");
        let name = it.next().unwrap_or("");
        let sub = it.next().unwrap_or("");
        let pkg = if name.is_empty() {
            scope.to_string()
        } else {
            format!("{scope}/{name}")
        };
        let export_key = if sub.is_empty() {
            String::from(".")
        } else {
            format!("./{sub}")
        };
        (pkg, export_key)
    } else {
        let mut it = spec.splitn(2, '/');
        let pkg = it.next().unwrap_or("").to_string();
        let sub = it.next().unwrap_or("");
        let export_key = if sub.is_empty() {
            String::from(".")
        } else {
            format!("./{sub}")
        };
        (pkg, export_key)
    }
}

fn is_gelatin_engine_dir(dir: &Path) -> bool {
    let pj = dir.join("package.json");
    if let Ok(text) = std::fs::read_to_string(pj) {
        text.contains("\"@gelatin/engine\"")
    } else {
        false
    }
}

/// Minimal zero-dep resolver for Node `package.json` `"exports"` and `"module"`/`"main"` fields.
fn resolve_package_subpath(pkg_dir: &Path, export_key: &str) -> Result<PathBuf, String> {
    let pj_path = pkg_dir.join("package.json");
    let text = std::fs::read_to_string(&pj_path)
        .map_err(|e| format!("failed to read {}: {e}", pj_path.display()))?;

    if let Some(rel) = find_package_export_target(&text, export_key) {
        let p = normalize_path(&pkg_dir.join(rel));
        if p.is_file() {
            return Ok(p);
        }
    }

    if export_key == "." {
        for field in ["module", "main"] {
            if let Some(rel) = extract_top_level_string(&text, field) {
                let p = normalize_path(&pkg_dir.join(rel));
                if p.is_file() {
                    return Ok(p);
                }
            }
        }
        let idx = pkg_dir.join("src").join("index.mjs");
        if idx.is_file() {
            return Ok(idx);
        }
    } else {
        let sub_rel = export_key.trim_start_matches("./");
        let direct = pkg_dir.join(sub_rel);
        if direct.is_file() {
            return Ok(direct);
        }
        if direct.with_extension("mjs").is_file() {
            return Ok(direct.with_extension("mjs"));
        }
        if direct.join("index.mjs").is_file() {
            return Ok(direct.join("index.mjs"));
        }
    }

    Err(format!(
        "subpath '{export_key}' not exported by '{}'",
        pkg_dir.display()
    ))
}

fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Extract the `"import"` / `"default"` string target for `export_key` inside `"exports": { ... }`.
fn find_package_export_target(json: &str, export_key: &str) -> Option<String> {
    let exports_idx = json.find("\"exports\"")?;
    let brace_start = json[exports_idx..].find('{')? + exports_idx;
    let exports_block = slice_balanced_braces(json, brace_start)?;
    let needle = format!("\"{export_key}\"");
    let mut search_pos = 0usize;
    while let Some(rel_idx) = exports_block[search_pos..].find(&needle) {
        let key_pos = search_pos + rel_idx;
        let after_key = &exports_block[key_pos + needle.len()..];
        let trimmed = after_key.trim_start();
        if let Some(after_colon) = trimmed.strip_prefix(':') {
            let val = after_colon.trim_start();
            if val.starts_with('"') {
                return parse_json_string(val);
            }
            if val.starts_with('{') {
                let offset_in_block = exports_block.len() - val.len();
                if let Some(sub_obj) = slice_balanced_braces(exports_block, offset_in_block) {
                    for cond in ["import", "default"] {
                        if let Some(target) = extract_top_level_string(sub_obj, cond) {
                            return Some(target);
                        }
                    }
                }
            }
        }
        search_pos = key_pos + needle.len();
    }
    None
}

fn slice_balanced_braces(s: &str, start: usize) -> Option<&str> {
    let bytes = s.as_bytes();
    if bytes.get(start) != Some(&b'{') {
        return None;
    }
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for (i, &b) in bytes[start..].iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&s[start..=start + i]);
                }
            }
            _ => {}
        }
    }
    None
}

fn extract_top_level_string(obj: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let idx = obj.find(&needle)?;
    let after = obj[idx + needle.len()..].trim_start().strip_prefix(':')?.trim_start();
    parse_json_string(after)
}

fn parse_json_string(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'"') {
        return None;
    }
    let mut out = String::new();
    let mut esc = false;
    for &b in &bytes[1..] {
        if esc {
            out.push(b as char);
            esc = false;
        } else if b == b'\\' {
            esc = true;
        } else if b == b'"' {
            return Some(out);
        } else {
            out.push(b as char);
        }
    }
    None
}
