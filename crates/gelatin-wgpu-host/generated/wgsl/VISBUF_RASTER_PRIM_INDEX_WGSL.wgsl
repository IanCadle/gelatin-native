enable primitive_index;

struct PointLightGpu{posRange:vec4f,colorPower:vec4f,dirCos:vec4f,spotExtra:vec4f};
struct FrameUniforms{viewProj:mat4x4f,invViewProj:mat4x4f,shadowViewProj:mat4x4f,camPosTime:vec4f,camRightNear:vec4f,camUpFar:vec4f,camFwdFov:vec4f,viewport:vec4f,sunDirPower:vec4f,sunColorAmb:vec4f,skyZenith:vec4f,skyHorizon:vec4f,groundFog:vec4f,waterWind:vec4f,renderParams:vec4f,modeParams:vec4u,studioBox0Pos:vec4f,studioBox0Col:vec4f,studioBox1Pos:vec4f,studioBox1Col:vec4f,studioBox2Pos:vec4f,studioBox2Col:vec4f,shadowParams:vec4f,lights:array<PointLightGpu,8>,shadowViewProj0:mat4x4f,shadowViewProj1:mat4x4f,shadowCascade:vec4f,ssaoParams:vec4f,prevViewProj:mat4x4f,hdriParams:vec4f,postParams:vec4f};
fn safeNormalize(v:vec3f,fb:vec3f)->vec3f{let d=dot(v,v);return select(fb,v*inverseSqrt(d),d>1e-30);}


struct VisUniforms {
  geomOff: vec4u,   // x=qVertWordOff, y=mVertWordOff, z=mTriWordOff, w=descWordOff
  dynOff: vec4u,    // x=instWordOff, y=prevInstWordOff, z=infoWordOff, w=matWordOff
  screen: vec4f,    // x=width, y=height, z=1/width, w=1/height
  cfg: vec4u,       // x=vizMode, y=useOwnMat, z=hasOwnTex, w=targetMatId
  pass2Base: vec4u, // x=clusterBaseOffset (0 for Pass 1, pass1Count for Pass 2)
};

@group(0)@binding(0) var<uniform> u_frame: FrameUniforms;
@group(1)@binding(0) var<uniform> u_vis: VisUniforms;
@group(1)@binding(1) var<storage,read> geomSlab: array<u32>;
@group(1)@binding(2) var<storage,read> dynSlab: array<u32>;
@group(1)@binding(3) var<storage,read> visList: array<vec2u>;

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


struct VisPrimOut {
  @builtin(position) clip: vec4f,
  @location(0) @interpolate(flat) clusterSlot: u32,
};

@vertex fn vs_visbuf_prim(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VisPrimOut {
  var o: VisPrimOut;
  let slot = u_vis.pass2Base.x + ii;
  let pair = visList[slot];
  let instW = u_vis.dynOff.x + pair.x * 24u;
  let descW = u_vis.geomOff.w + pair.y * 20u;
  let packedCnt = geomSlab[descW + 16u];
  let triCnt = (packedCnt >> 8u) & 0xffu;
  let triId = vi / 3u;
  if (triId >= triCnt) {
    o.clip = vec4f(0.0, 0.0, 2.0, 1.0);
    o.clusterSlot = 0u;
    return o;
  }
  let lane = vi - triId * 3u;
  let instFlags = dynSlab[instW + 22u];
  let wLane = select(lane, select(lane, 3u - lane, lane != 0u), (instFlags & 32u) != 0u);
  let vOff = geomSlab[descW + 14u];
  let tOff = geomSlab[descW + 15u];
  let packedTri = geomSlab[u_vis.geomOff.z + tOff + triId];
  let localV = extractBits(packedTri, wLane * 8u, 8u);
  let gv = geomSlab[u_vis.geomOff.y + vOff + localV];
  let aIdx = dynSlab[instW + 23u];
  let qb = readAssetQuantBounds(u_vis.dynOff.z, aIdx);
  let wp = readMat4x3Pos(instW, readQuantPos(u_vis.geomOff.x, gv, qb.xyz, qb.w));
  o.clip = u_frame.viewProj * vec4f(wp, 1.0);
  o.clusterSlot = slot + 1u;
  return o;
}

@fragment fn fs_visbuf_prim(i: VisPrimOut, @builtin(primitive_index) triId: u32) -> @location(0) u32 {
  return (i.clusterSlot << 7u) | (triId & 0x7fu);
}
