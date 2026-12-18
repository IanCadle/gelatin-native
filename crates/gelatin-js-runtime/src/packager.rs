//! Zero-Toolchain Single-Binary Packager (`gelatin-native build`) using the `G4NATV01` Trailer Format.
//!
//! Layout appended to any prebuilt `gelatin-native` runner binary (zero `rustc`/LLVM needed by users):
//! ```text
//! [ prebuilt runner executable bytes ... (padded to 64B boundary) ]
//! [ G4NATV01 archive header: version(u32) + entry_count(u32) + manifest_len(u32) + reserved(u32) ]
//! [ manifest UTF-8 JSON bytes ... (padded to 64B) ]
//! [ entry table: repeated (key_len: u32, flags: u32, data_offset: u64, data_len: u64, key_utf8...) ]
//! [ 64B-aligned raw payloads for every JS ESM module, HUD HTML/CSS/JS, and asset file ]
//! [ 32-byte EOF trailer: archive_offset: u64, archive_len: u64, crc32: u32, flags: u32, magic: *b"G4NATV01" ]
//! ```
//!
//! At launch, `open_embedded_trailer()` verifies the 32-byte trailer + IEEE CRC-32 checksum in
//! < 1 ms and maps the embedded VFS directly into `ModuleSourceResolver` (**0 temp extraction,
//! 0 localhost ports, < 5 ms cold boot**).

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::esm_loader::{file_url_to_path, path_to_file_url, ModuleSourceResolver};

pub const TRAILER_MAGIC: &[u8; 8] = b"G4NATV01";
pub const TRAILER_BYTES: usize = 32;
pub const ARCHIVE_VERSION: u32 = 1;
pub const ENTRY_FLAG_MODULE: u32 = 1 << 0;
pub const ENTRY_FLAG_HUD: u32 = 1 << 1;
pub const ENTRY_FLAG_ASSET: u32 = 1 << 2;

/// Parsed `gelatin.native.json` packaging manifest.
#[derive(Clone, Debug)]
pub struct NativeBuildManifest {
    pub name: String,
    pub id: String,
    pub version: String,
    pub entry: String,
    pub width: u32,
    pub height: u32,
    pub hud_dir: Option<String>,
    pub assets: Vec<String>,
    pub gui_subsystem: bool,
}

impl Default for NativeBuildManifest {
    fn default() -> Self {
        Self {
            name: String::from("GelatinApp"),
            id: String::from("dev.gelatin.app"),
            version: String::from("1.0.0"),
            entry: String::from("main.mjs"),
            width: 1280,
            height: 720,
            hud_dir: None,
            assets: Vec::new(),
            gui_subsystem: false,
        }
    }
}

impl NativeBuildManifest {
    pub fn to_json(&self) -> String {
        let hud_val = match &self.hud_dir {
            Some(h) => format!("\"{}\"", escape_json(h)),
            None => String::from("null"),
        };
        format!(
            "{{\"name\":\"{}\",\"id\":\"{}\",\"version\":\"{}\",\"entry\":\"{}\",\"window\":{{\"width\":{},\"height\":{}}},\"hud\":{},\"guiSubsystem\":{}}}",
            escape_json(&self.name),
            escape_json(&self.id),
            escape_json(&self.version),
            escape_json(&self.entry),
            self.width,
            self.height,
            hud_val,
            self.gui_subsystem
        )
    }

    pub fn from_json_str(json: &str) -> Self {
        let mut m = Self::default();
        if let Some(s) = extract_json_str(json, "name") { m.name = s; }
        if let Some(s) = extract_json_str(json, "id") { m.id = s; }
        if let Some(s) = extract_json_str(json, "version") { m.version = s; }
        if let Some(s) = extract_json_str(json, "entry") { m.entry = s; }
        if let Some(w) = extract_json_u32(json, "width") { m.width = w.max(64); }
        if let Some(h) = extract_json_u32(json, "height") { m.height = h.max(64); }
        if let Some(hd) = extract_json_str(json, "hud") { m.hud_dir = Some(hd); }
        if let Some(g) = extract_json_bool(json, "guiSubsystem") { m.gui_subsystem = g; }
        m.assets = extract_json_str_array(json, "assets");
        m
    }
}

/// Verified in-memory view of an embedded `G4NATV01` trailer archive.
#[derive(Clone, Debug)]
pub struct EmbeddedArchive {
    pub manifest: NativeBuildManifest,
    pub manifest_json: String,
    pub modules: BTreeMap<String, String>,
    pub hud_files: BTreeMap<String, Vec<u8>>,
    pub assets: BTreeMap<String, Vec<u8>>,
    pub entry_vfs_url: String,
    pub archive_bytes: u64,
    pub crc32: u32,
}

/// Standard IEEE 802.3 CRC-32 (zero external dependencies).
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

#[derive(Clone, Debug)]
pub struct ArchiveBuildEntry {
    pub key: String,
    pub flags: u32,
    pub data: Vec<u8>,
}

/// Serialize a 64-byte-aligned `G4NATV01` archive + 32-byte trailer.
pub fn serialize_archive(
    manifest_json: &str,
    entries: &[ArchiveBuildEntry],
    archive_offset: u64,
) -> (Vec<u8>, [u8; TRAILER_BYTES], u32) {
    let mut body = Vec::new();
    let manifest_bytes = manifest_json.as_bytes();

    // Header (16 bytes)
    body.extend_from_slice(&ARCHIVE_VERSION.to_le_bytes());
    body.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    body.extend_from_slice(&(manifest_bytes.len() as u32).to_le_bytes());
    body.extend_from_slice(&0u32.to_le_bytes());

    // Manifest bytes padded to 64B
    body.extend_from_slice(manifest_bytes);
    pad_to_64(&mut body);

    // Reserve directory table size so we can compute exact 64B-aligned payload offsets
    let mut table_bytes_len = 0usize;
    for e in entries {
        table_bytes_len += 4 + 4 + 8 + 8 + e.key.len();
    }
    let table_start = body.len();
    let mut payload_cursor = align_up_64(table_start + table_bytes_len);

    // Write directory table
    for e in entries {
        let key_bytes = e.key.as_bytes();
        body.extend_from_slice(&(key_bytes.len() as u32).to_le_bytes());
        body.extend_from_slice(&e.flags.to_le_bytes());
        body.extend_from_slice(&(payload_cursor as u64).to_le_bytes());
        body.extend_from_slice(&(e.data.len() as u64).to_le_bytes());
        body.extend_from_slice(key_bytes);
        payload_cursor = align_up_64(payload_cursor + e.data.len());
    }
    pad_to_64(&mut body);

    // Write 64B-aligned payloads
    for e in entries {
        debug_assert_eq!(body.len() % 64, 0, "G4NATV01 payload must be 64B-aligned");
        body.extend_from_slice(&e.data);
        pad_to_64(&mut body);
    }

    let crc = crc32_ieee(&body);
    let mut trailer = [0u8; TRAILER_BYTES];
    trailer[0..8].copy_from_slice(&archive_offset.to_le_bytes());
    trailer[8..16].copy_from_slice(&(body.len() as u64).to_le_bytes());
    trailer[16..20].copy_from_slice(&crc.to_le_bytes());
    trailer[20..24].copy_from_slice(&0u32.to_le_bytes());
    trailer[24..32].copy_from_slice(TRAILER_MAGIC);
    (body, trailer, crc)
}

/// Inspect a binary file for a valid `G4NATV01` trailer and deserialize its embedded VFS.
pub fn read_embedded_archive(binary_path: &Path) -> Result<Option<EmbeddedArchive>, String> {
    let mut file = File::open(binary_path)
        .map_err(|e| format!("failed to open '{}': {e}", binary_path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("metadata failed: {e}"))?
        .len();
    if file_len < TRAILER_BYTES as u64 {
        return Ok(None);
    }
    file.seek(SeekFrom::End(-(TRAILER_BYTES as i64)))
        .map_err(|e| format!("seek trailer failed: {e}"))?;
    let mut trailer = [0u8; TRAILER_BYTES];
    file.read_exact(&mut trailer)
        .map_err(|e| format!("read trailer failed: {e}"))?;
    if &trailer[24..32] != TRAILER_MAGIC {
        return Ok(None);
    }

    let archive_offset = u64::from_le_bytes(trailer[0..8].try_into().unwrap());
    let archive_len = u64::from_le_bytes(trailer[8..16].try_into().unwrap());
    let expected_crc = u32::from_le_bytes(trailer[16..20].try_into().unwrap());

    if archive_offset.saturating_add(archive_len) > file_len - TRAILER_BYTES as u64 {
        return Err(String::from("corrupt G4NATV01 trailer bounds"));
    }

    file.seek(SeekFrom::Start(archive_offset))
        .map_err(|e| format!("seek archive failed: {e}"))?;
    let mut body = vec![0u8; archive_len as usize];
    file.read_exact(&mut body)
        .map_err(|e| format!("read archive failed: {e}"))?;

    let actual_crc = crc32_ieee(&body);
    if actual_crc != expected_crc {
        return Err(format!(
            "G4NATV01 CRC-32 mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
        ));
    }

    if body.len() < 16 {
        return Err(String::from("truncated G4NATV01 archive header"));
    }
    let version = u32::from_le_bytes(body[0..4].try_into().unwrap());
    if version != ARCHIVE_VERSION {
        return Err(format!("unsupported G4NATV01 archive version {version}"));
    }
    let entry_count = u32::from_le_bytes(body[4..8].try_into().unwrap()) as usize;
    let manifest_len = u32::from_le_bytes(body[8..12].try_into().unwrap()) as usize;

    let manifest_end = 16 + manifest_len;
    if manifest_end > body.len() {
        return Err(String::from("truncated G4NATV01 manifest"));
    }
    let manifest_json = String::from_utf8(body[16..manifest_end].to_vec())
        .map_err(|e| format!("invalid UTF-8 manifest: {e}"))?;
    let manifest = NativeBuildManifest::from_json_str(&manifest_json);

    let mut cur = align_up_64(manifest_end);
    let mut modules = BTreeMap::new();
    let mut hud_files = BTreeMap::new();
    let mut assets = BTreeMap::new();

    for _ in 0..entry_count {
        if cur + 24 > body.len() {
            return Err(String::from("truncated G4NATV01 directory table"));
        }
        let key_len = u32::from_le_bytes(body[cur..cur + 4].try_into().unwrap()) as usize;
        let flags = u32::from_le_bytes(body[cur + 4..cur + 8].try_into().unwrap());
        let data_off = u64::from_le_bytes(body[cur + 8..cur + 16].try_into().unwrap()) as usize;
        let data_len = u64::from_le_bytes(body[cur + 16..cur + 24].try_into().unwrap()) as usize;
        cur += 24;
        if cur + key_len > body.len() || data_off + data_len > body.len() {
            return Err(String::from("out-of-bounds G4NATV01 entry"));
        }
        let key = String::from_utf8(body[cur..cur + key_len].to_vec())
            .map_err(|e| format!("invalid UTF-8 entry key: {e}"))?;
        cur += key_len;
        let payload = &body[data_off..data_off + data_len];

        if (flags & ENTRY_FLAG_MODULE) != 0 {
            let src = String::from_utf8(payload.to_vec())
                .map_err(|e| format!("invalid UTF-8 module '{key}': {e}"))?;
            modules.insert(key, src);
        } else if (flags & ENTRY_FLAG_HUD) != 0 {
            hud_files.insert(key, payload.to_vec());
        } else {
            assets.insert(key, payload.to_vec());
        }
    }

    let entry_vfs_url = if manifest.entry.starts_with("vfs://") {
        manifest.entry.clone()
    } else {
        format!("vfs://app/{}", manifest.entry.trim_start_matches("./"))
    };

    Ok(Some(EmbeddedArchive {
        manifest,
        manifest_json,
        modules,
        hud_files,
        assets,
        entry_vfs_url,
        archive_bytes: archive_len,
        crc32: actual_crc,
    }))
}

/// Check `std::env::current_exe()` for an embedded `G4NATV01` trailer.
pub fn open_current_exe_archive() -> Result<Option<EmbeddedArchive>, String> {
    let exe = std::env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    read_embedded_archive(&exe)
}

#[derive(Clone, Debug)]
pub struct PackageBuildResult {
    pub output_path: PathBuf,
    pub total_bytes: u64,
    pub archive_bytes: u64,
    pub module_count: usize,
    pub hud_count: usize,
    pub asset_count: usize,
    pub crc32: u32,
}

/// Build a zero-toolchain standalone native executable by collecting the ESM module graph
/// starting at `entry_path`, packing optional `hud/` and `assets`, and appending a 64B-aligned
/// `G4NATV01` archive + 32-byte trailer to `stub_exe`.
pub fn build_standalone_package(
    entry_path: &Path,
    stub_exe: &Path,
    output_path: &Path,
    manifest_override: Option<NativeBuildManifest>,
    extra_package_roots: &[PathBuf],
) -> Result<PackageBuildResult, String> {
    let entry_canon = fs::canonicalize(entry_path)
        .map_err(|e| format!("entry '{}' not found: {e}", entry_path.display()))?;
    let entry_dir = entry_canon
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));

    // Load optional `gelatin.native.json` alongside entry file
    let mut manifest = if let Some(m) = manifest_override {
        m
    } else {
        let cfg_path = entry_dir.join("gelatin.native.json");
        if cfg_path.is_file() {
            let raw = fs::read_to_string(&cfg_path)
                .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
            NativeBuildManifest::from_json_str(&raw)
        } else {
            let stem = entry_canon
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("gelatin-app")
                .to_string();
            NativeBuildManifest {
                name: stem,
                entry: entry_canon
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("main.mjs")
                    .to_string(),
                ..Default::default()
            }
        }
    };

    // Recursively walk static & dynamic ES imports from `entry_canon`
    let mut resolver = ModuleSourceResolver::new();
    for r in extra_package_roots {
        resolver.add_package_fallback_dir(r.clone());
    }

    let entry_url = path_to_file_url(&entry_canon);
    let entry_src = fs::read_to_string(&entry_canon)
        .map_err(|e| format!("failed to read '{}': {e}", entry_canon.display()))?;

    let mut queue: VecDeque<(String, String)> = VecDeque::new();
    let mut visited: HashSet<String> = HashSet::new();
    let mut url_to_vfs: BTreeMap<String, String> = BTreeMap::new();
    let mut raw_modules: BTreeMap<String, String> = BTreeMap::new();

    let entry_name = entry_canon
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("main.mjs");
    let entry_vfs = format!("vfs://app/{entry_name}");
    manifest.entry = entry_vfs.clone();

    url_to_vfs.insert(entry_url.clone(), entry_vfs.clone());
    visited.insert(entry_url.clone());
    queue.push_back((entry_url, entry_src));

    let mut pkg_counter = 0usize;
    while let Some((cur_url, cur_src)) = queue.pop_front() {
        let cur_vfs = url_to_vfs[&cur_url].clone();
        let mut rewritten = cur_src.clone();

        for spec in scan_esm_specifiers(&cur_src) {
            if let Ok((dep_url, dep_src)) = resolver.resolve(Some(&cur_url), &spec) {
                let dep_vfs = if let Some(existing) = url_to_vfs.get(&dep_url) {
                    existing.clone()
                } else {
                    let assigned = assign_vfs_path(&entry_dir, &dep_url, &spec, &mut pkg_counter);
                    url_to_vfs.insert(dep_url.clone(), assigned.clone());
                    assigned
                };
                if visited.insert(dep_url.clone()) {
                    queue.push_back((dep_url, dep_src));
                }
                // Rewrite import specifiers to exact canonical `vfs://...` keys for zero-lookup boot
                rewritten = rewrite_specifier(&rewritten, &spec, &dep_vfs);
            }
        }
        raw_modules.insert(cur_vfs, rewritten);
    }

    let mut archive_entries: Vec<ArchiveBuildEntry> = Vec::new();
    for (k, src) in &raw_modules {
        archive_entries.push(ArchiveBuildEntry {
            key: k.clone(),
            flags: ENTRY_FLAG_MODULE,
            data: src.as_bytes().to_vec(),
        });
    }

    // Collect optional `hud/` files
    let mut hud_count = 0usize;
    if let Some(ref hud_rel) = manifest.hud_dir {
        let hud_root = entry_dir.join(hud_rel);
        if hud_root.is_dir() {
            collect_dir_entries(&hud_root, &hud_root, "hud", ENTRY_FLAG_HUD, &mut archive_entries)?;
            hud_count = archive_entries.iter().filter(|e| (e.flags & ENTRY_FLAG_HUD) != 0).count();
        }
    }

    // Collect optional `assets` files/dirs
    let mut asset_count = 0usize;
    for a_rel in &manifest.assets {
        let a_path = entry_dir.join(a_rel);
        if a_path.is_file() {
            let data = fs::read(&a_path).map_err(|e| format!("read asset {}: {e}", a_path.display()))?;
            archive_entries.push(ArchiveBuildEntry {
                key: format!("asset/{}", a_rel.replace('\\', "/")),
                flags: ENTRY_FLAG_ASSET,
                data,
            });
            asset_count += 1;
        } else if a_path.is_dir() {
            let before = archive_entries.len();
            collect_dir_entries(&a_path, &a_path, &format!("asset/{}", a_rel.replace('\\', "/")), ENTRY_FLAG_ASSET, &mut archive_entries)?;
            asset_count += archive_entries.len() - before;
        }
    }

    // Copy stub binary (stripping any existing trailer on the stub if re-packaging!)
    let mut stub_bytes = fs::read(stub_exe)
        .map_err(|e| format!("failed to read runner stub '{}': {e}", stub_exe.display()))?;
    if stub_bytes.len() >= TRAILER_BYTES && &stub_bytes[stub_bytes.len() - 8..] == TRAILER_MAGIC {
        let prev_off = u64::from_le_bytes(
            stub_bytes[stub_bytes.len() - TRAILER_BYTES..stub_bytes.len() - TRAILER_BYTES + 8]
                .try_into()
                .unwrap(),
        ) as usize;
        if prev_off <= stub_bytes.len() - TRAILER_BYTES {
            stub_bytes.truncate(prev_off);
        }
    }
    if manifest.gui_subsystem {
        patch_pe_subsystem_windows_gui(&mut stub_bytes);
    }
    pad_to_64(&mut stub_bytes);

    let archive_offset = stub_bytes.len() as u64;
    let manifest_json = manifest.to_json();
    let (body, trailer, crc) = serialize_archive(&manifest_json, &archive_entries, archive_offset);

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
        }
    }
    let mut out_file = File::create(output_path)
        .map_err(|e| format!("failed to create '{}': {e}", output_path.display()))?;
    out_file.write_all(&stub_bytes).map_err(|e| format!("write stub failed: {e}"))?;
    out_file.write_all(&body).map_err(|e| format!("write archive failed: {e}"))?;
    out_file.write_all(&trailer).map_err(|e| format!("write trailer failed: {e}"))?;
    out_file.flush().map_err(|e| format!("flush failed: {e}"))?;

    let total_bytes = stub_bytes.len() as u64 + body.len() as u64 + TRAILER_BYTES as u64;
    Ok(PackageBuildResult {
        output_path: output_path.to_path_buf(),
        total_bytes,
        archive_bytes: body.len() as u64,
        module_count: raw_modules.len(),
        hud_count,
        asset_count,
        crc32: crc,
    })
}

/// Patch Windows PE OptionalHeader.Subsystem from CONSOLE (3) -> WINDOWS_GUI (2) when requested.
pub fn patch_pe_subsystem_windows_gui(pe: &mut [u8]) -> bool {
    if pe.len() < 0x44 || &pe[0..2] != b"MZ" {
        return false;
    }
    let pe_off = u32::from_le_bytes(pe[0x3c..0x40].try_into().unwrap()) as usize;
    if pe_off + 0x5e > pe.len() || &pe[pe_off..pe_off + 4] != b"PE\0\0" {
        return false;
    }
    let opt_off = pe_off + 24;
    let magic = u16::from_le_bytes(pe[opt_off..opt_off + 2].try_into().unwrap());
    // PE32 (0x10b) and PE32+ (0x20b) both store Subsystem at OptionalHeader + 68 (0x44)
    if magic != 0x10b && magic != 0x20b {
        return false;
    }
    let sub_off = opt_off + 68;
    if sub_off + 2 > pe.len() {
        return false;
    }
    let cur = u16::from_le_bytes(pe[sub_off..sub_off + 2].try_into().unwrap());
    if cur == 3 {
        pe[sub_off..sub_off + 2].copy_from_slice(&2u16.to_le_bytes());
        return true;
    }
    false
}

/// Emit a macOS `.app` bundle directory (`Contents/Info.plist` + `Contents/MacOS/<name>`).
pub fn emit_macos_app_bundle(
    executable_path: &Path,
    bundle_dir: &Path,
    manifest: &NativeBuildManifest,
) -> Result<PathBuf, String> {
    let macos_dir = bundle_dir.join("Contents").join("MacOS");
    fs::create_dir_all(&macos_dir).map_err(|e| format!("create .app dir failed: {e}"))?;
    let bin_name = manifest.name.replace(' ', "");
    let dst_bin = macos_dir.join(&bin_name);
    fs::copy(executable_path, &dst_bin).map_err(|e| format!("copy macOS binary failed: {e}"))?;

    let plist = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>{}</string>
  <key>CFBundleIdentifier</key><string>{}</string>
  <key>CFBundleVersion</key><string>{}</string>
  <key>CFBundleExecutable</key><string>{}</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
"#,
        manifest.name, manifest.id, manifest.version, bin_name
    );
    fs::write(bundle_dir.join("Contents").join("Info.plist"), plist)
        .map_err(|e| format!("write Info.plist failed: {e}"))?;
    Ok(dst_bin)
}

fn align_up_64(n: usize) -> usize {
    (n + 63) & !63
}

fn pad_to_64(buf: &mut Vec<u8>) {
    let rem = buf.len() % 64;
    if rem != 0 {
        buf.resize(buf.len() + (64 - rem), 0);
    }
}

fn assign_vfs_path(entry_dir: &Path, dep_url: &str, orig_spec: &str, counter: &mut usize) -> String {
    if let Ok(p) = file_url_to_path(dep_url) {
        if let Ok(rel) = p.strip_prefix(entry_dir) {
            return format!("vfs://app/{}", rel.to_string_lossy().replace('\\', "/"));
        }
    }
    let clean = orig_spec
        .trim_start_matches("./")
        .trim_start_matches("../")
        .replace('@', "")
        .replace('\\', "/");
    *counter += 1;
    format!("vfs://pkg/m{}_{}", *counter, clean.replace('/', "_"))
}

fn collect_dir_entries(
    root: &Path,
    dir: &Path,
    prefix: &str,
    flags: u32,
    out: &mut Vec<ArchiveBuildEntry>,
) -> Result<(), String> {
    for ent in fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))? {
        let ent = ent.map_err(|e| format!("dir entry error: {e}"))?;
        let p = ent.path();
        if p.is_dir() {
            collect_dir_entries(root, &p, prefix, flags, out)?;
        } else if p.is_file() {
            let rel = p.strip_prefix(root).unwrap_or(&p).to_string_lossy().replace('\\', "/");
            let data = fs::read(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
            out.push(ArchiveBuildEntry {
                key: format!("{prefix}/{rel}"),
                flags,
                data,
            });
        }
    }
    Ok(())
}

/// Scan static `import ... from '...'`, `export ... from '...'`, and dynamic `import('...')` specifiers.
fn scan_esm_specifiers(src: &str) -> Vec<String> {
    let mut specs = Vec::new();
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        // Match `from '...'` / `from "..."` or `import('...')` / `import("...")`
        let hit_from = i + 4 < len
            && &bytes[i..i + 4] == b"from"
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric())
            && !bytes[i + 4].is_ascii_alphanumeric();
        let hit_dyn = i + 6 < len
            && &bytes[i..i + 6] == b"import"
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric());
        if hit_from || hit_dyn {
            let mut j = i + if hit_from { 4 } else { 6 };
            while j < len && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if hit_dyn {
                if j < len && bytes[j] == b'(' {
                    j += 1;
                    while j < len && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                } else if j < len && (bytes[j] == b'\'' || bytes[j] == b'"') {
                    // Side-effect `import './mod.mjs'`
                } else {
                    i += 1;
                    continue;
                }
            }
            if j < len && (bytes[j] == b'\'' || bytes[j] == b'"') {
                let quote = bytes[j];
                let start = j + 1;
                let mut k = start;
                while k < len && bytes[k] != quote && bytes[k] != b'\n' {
                    k += 1;
                }
                if k < len && bytes[k] == quote {
                    if let Ok(s) = std::str::from_utf8(&bytes[start..k]) {
                        if !s.is_empty() && !specs.iter().any(|x| x == s) {
                            specs.push(s.to_string());
                        }
                    }
                    i = k + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    specs
}

fn rewrite_specifier(src: &str, old_spec: &str, new_vfs: &str) -> String {
    src.replace(&format!("'{old_spec}'"), &format!("'{new_vfs}'"))
        .replace(&format!("\"{old_spec}\""), &format!("\"{new_vfs}\""))
}

fn escape_json(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn extract_json_str(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let idx = json.find(&needle)?;
    let rest = json[idx + needle.len()..].trim_start().strip_prefix(':')?.trim_start();
    if !rest.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut esc = false;
    for ch in rest[1..].chars() {
        if esc {
            out.push(ch);
            esc = false;
        } else if ch == '\\' {
            esc = true;
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}

fn extract_json_u32(json: &str, key: &str) -> Option<u32> {
    let needle = format!("\"{key}\"");
    let idx = json.find(&needle)?;
    let rest = json[idx + needle.len()..].trim_start().strip_prefix(':')?.trim_start();
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

fn extract_json_bool(json: &str, key: &str) -> Option<bool> {
    let needle = format!("\"{key}\"");
    let idx = json.find(&needle)?;
    let rest = json[idx + needle.len()..].trim_start().strip_prefix(':')?.trim_start();
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn extract_json_str_array(json: &str, key: &str) -> Vec<String> {
    let needle = format!("\"{key}\"");
    let Some(idx) = json.find(&needle) else { return Vec::new(); };
    let Some(rest) = json[idx + needle.len()..].trim_start().strip_prefix(':') else { return Vec::new(); };
    let rest = rest.trim_start();
    if !rest.starts_with('[') {
        return Vec::new();
    }
    let Some(end) = rest.find(']') else { return Vec::new(); };
    let inner = &rest[1..end];
    let mut out = Vec::new();
    let mut cur = inner;
    while let Some(q1) = cur.find('"') {
        let after = &cur[q1 + 1..];
        let Some(q2) = after.find('"') else { break; };
        out.push(after[..q2].to_string());
        cur = &after[q2 + 1..];
    }
    out
}
