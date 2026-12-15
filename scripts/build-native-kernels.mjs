#!/usr/bin/env node
// Builds all 5 zero-duplication native Gelatin 4 cdylib kernels (`gelatin-native-{bvh,meshlet,solid,spatial,terrain}`)
// directly from `../Gelatin4/crates/gelatin-*/src/lib.rs` (zero edits to `../Gelatin4`).

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');

const cargoBin = process.platform === 'win32'
  ? path.join(process.env.USERPROFILE || '', '.cargo', 'bin', 'cargo.exe')
  : 'cargo';
const cargoCmd = fs.existsSync(cargoBin) ? cargoBin : 'cargo';

execFileSync(
  cargoCmd,
  [
    'build',
    '--release',
    '-p', 'gelatin-native-bvh',
    '-p', 'gelatin-native-meshlet',
    '-p', 'gelatin-native-solid',
    '-p', 'gelatin-native-spatial',
    '-p', 'gelatin-native-terrain',
  ],
  { cwd: rootDir, stdio: 'inherit' },
);

const relDir = path.join(rootDir, 'target', 'release');
const ext = process.platform === 'win32' ? '.dll' : process.platform === 'darwin' ? '.dylib' : '.so';
const libs = fs.readdirSync(relDir).filter((f) => f.endsWith(ext) && f.includes('gelatin_native_'));
console.log(`[build-native-kernels] Built ${libs.length} native Gelatin4 kernel libraries:`, libs.join(', '));
