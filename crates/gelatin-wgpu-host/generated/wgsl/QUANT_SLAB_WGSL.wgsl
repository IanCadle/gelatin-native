
struct VisUniforms {
  geomOff: vec4u,   // x=qVertWordOff, y=mVertWordOff, z=mTriWordOff, w=descWordOff
  dynOff: vec4u,    // x=instWordOff, y=prevInstWordOff, z=infoWordOff, w=matWordOff
  screen: vec4f,    // x=width, y=height, z=1/width, w=1/height
  cfg: vec4u,       // x=vizMode, y=useOwnMat, z=hasOwnTex, w=targetMatId
  pass2Base: vec4u, // x=clusterBaseOffset (0 for Pass 1, pass1Count for Pass 2)
};

fn qOctDecode(packed: u32) -> vec3f {
  let e = unpack2x16snorm(packed);
  var v = vec3f(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
  if (v.z < 0.0) {
    let sx = select(-1.0, 1.0, v.x >= 0.0);
    let sy = select(-1.0, 1.0, v.y >= 0.0);
    v = vec3f((1.0 - abs(v.y)) * sx, (1.0 - abs(v.x)) * sy, v.z);
  }
  return safeNormalize(v, vec3f(0.0, 1.0, 0.0));
}
struct UnpackedVert {
  pos: vec3f,
  norm: vec3f,
  uv: vec2f,
  attr: vec4f,
};
fn readQuantPos(baseWord: u32, vIdx: u32, bMin: vec3f, bExt: f32) -> vec3f {
  let o = baseWord + vIdx * 4u;
  let w0 = geomSlab[o];
  let w1 = geomSlab[o + 1u];
  let sc = bExt * (1.0 / 65535.0);
  return bMin + vec3f(f32(w0 & 0xffffu), f32(w0 >> 16u), f32(w1 & 0xffffu)) * sc;
}
fn readQuantVert(baseWord: u32, vIdx: u32, bMin: vec3f, bExt: f32) -> UnpackedVert {
  let o = baseWord + vIdx * 4u;
  let w0 = geomSlab[o];
  let w1 = geomSlab[o + 1u];
  let w2 = geomSlab[o + 2u];
  let w3 = geomSlab[o + 3u];
  let sc = bExt * (1.0 / 65535.0);
  let pos = bMin + vec3f(f32(w0 & 0xffffu), f32(w0 >> 16u), f32(w1 & 0xffffu)) * sc;
  let ex = unpack4x8unorm(w1);
  let norm = qOctDecode(w2);
  let uv = unpack2x16float(w3);
  return UnpackedVert(pos, norm, uv, vec4f(ex.z, ex.w, 0.0, 1.0));
}
fn readMat4x3Pos(baseWord: u32, p: vec3f) -> vec3f {
  let q = vec4f(p, 1.0);
  let r0 = vec4f(bitcast<f32>(dynSlab[baseWord]), bitcast<f32>(dynSlab[baseWord + 1u]), bitcast<f32>(dynSlab[baseWord + 2u]), bitcast<f32>(dynSlab[baseWord + 3u]));
  let r1 = vec4f(bitcast<f32>(dynSlab[baseWord + 4u]), bitcast<f32>(dynSlab[baseWord + 5u]), bitcast<f32>(dynSlab[baseWord + 6u]), bitcast<f32>(dynSlab[baseWord + 7u]));
  let r2 = vec4f(bitcast<f32>(dynSlab[baseWord + 8u]), bitcast<f32>(dynSlab[baseWord + 9u]), bitcast<f32>(dynSlab[baseWord + 10u]), bitcast<f32>(dynSlab[baseWord + 11u]));
  return vec3f(dot(r0, q), dot(r1, q), dot(r2, q));
}
fn readMat4x3Norm(baseWord: u32, n: vec3f) -> vec3f {
  let a = vec3f(bitcast<f32>(dynSlab[baseWord]), bitcast<f32>(dynSlab[baseWord + 1u]), bitcast<f32>(dynSlab[baseWord + 2u]));
  let b = vec3f(bitcast<f32>(dynSlab[baseWord + 4u]), bitcast<f32>(dynSlab[baseWord + 5u]), bitcast<f32>(dynSlab[baseWord + 6u]));
  let c = vec3f(bitcast<f32>(dynSlab[baseWord + 8u]), bitcast<f32>(dynSlab[baseWord + 9u]), bitcast<f32>(dynSlab[baseWord + 10u]));
  let x = cross(b, c);
  let y = cross(c, a);
  let z = cross(a, b);
  return safeNormalize(vec3f(dot(x, n), dot(y, n), dot(z, n)) * select(1.0, -1.0, dot(a, x) < 0.0), vec3f(0.0, 1.0, 0.0));
}
fn readAssetQuantBounds(infoOff: u32, aIdx: u32) -> vec4f {
  let bo = infoOff + aIdx * 48u + 8u;
  return vec4f(bitcast<f32>(dynSlab[bo]), bitcast<f32>(dynSlab[bo + 1u]), bitcast<f32>(dynSlab[bo + 2u]), bitcast<f32>(dynSlab[bo + 3u]));
}
