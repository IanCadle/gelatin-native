use std::{env, fs, path::PathBuf};

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let src_path = manifest_dir.join("../../../../Gelatin4/crates/gelatin-terrain/src/lib.rs");
    println!("cargo:rerun-if-changed={}", src_path.display());
    let src = fs::read_to_string(&src_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {}", src_path.display(), e));
    // Strip crate-level inner attributes (#![no_std]) and inner doc comments (//!) so include!() works cleanly
    // while keeping 100% of Gelatin4's source code verbatim (zero duplication, zero edits to Gelatin4).
    let patched: String = src
        .lines()
        .map(|line| {
            let trimmed = line.trim_start();
            if trimmed == "#![no_std]" {
                "// #![no_std] (linked against host std for native cdylib)".to_string()
            } else if trimmed.starts_with("//!") {
                line.replacen("//!", "//", 1)
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    fs::write(out_dir.join("kernel.rs"), patched).unwrap();
}
