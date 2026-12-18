enable wgpu_ray_query;

const RT_PI: f32 = 3.14159265359;
const RT_INV_PI: f32 = 0.31830988618;
const RT_TWO_PI: f32 = 6.28318530718;

struct RtVertex {
  posU: vec4f,
  nrmV: vec4f,
  tanSign: vec4f,
};

struct RtMaterial {
  baseColorRough: vec4f,
  metalEmit: vec4f,
  emissiveExtra: vec4f,
  flagsPad: vec4f,
};

struct RtTlasInstance {
  invM0: vec4f,
  invM1: vec4f,
  invM2: vec4f,
  m0: vec4f,
  m1: vec4f,
  m2: vec4f,
};

struct RtHitSurface {
  hit: bool,
  t: f32,
  worldPos: vec3f,
  worldNormal: vec3f,
  baseColor: vec3f,
  roughness: f32,
  metallic: f32,
  emissive: vec3f,
  frontFace: bool,
};

fn rtSafeNorm(v: vec3f, fb: vec3f) -> vec3f {
  let d = dot(v, v);
  return select(fb, v * inverseSqrt(d), d > 1e-24);
}

fn rtPcgHash(v: u32) -> u32 {
  var state = v * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn rtRand01(seed: ptr<function, u32>) -> f32 {
  *seed = rtPcgHash(*seed);
  return f32(*seed) * (1.0 / 4294967296.0);
}

fn rtDirToEquirectUv(d: vec3f) -> vec2f {
  let n = rtSafeNorm(d, vec3f(0.0, 1.0, 0.0));
  var phi = atan2(n.z, n.x);
  if (phi < 0.0) { phi += RT_TWO_PI; }
  let theta = acos(clamp(n.y, -1.0, 1.0));
  return vec2f(phi / RT_TWO_PI, theta * RT_INV_PI);
}

fn rtBuildOnb(n: vec3f) -> mat3x3f {
  let s = select(1.0, -1.0, n.z < 0.0);
  let a = -1.0 / (s + n.z);
  let b = n.x * n.y * a;
  let t = vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
  let bt = vec3f(b, s + n.y * n.y * a, -n.y);
  return mat3x3f(t, bt, n);
}

fn rtCosineHemisphere(u: vec2f, n: vec3f) -> vec3f {
  let phi = RT_TWO_PI * u.x;
  let cosT = sqrt(max(1.0 - u.y, 0.0));
  let sinT = sqrt(max(u.y, 0.0));
  let localDir = vec3f(cos(phi) * sinT, sin(phi) * sinT, cosT);
  return rtSafeNorm(rtBuildOnb(n) * localDir, n);
}


struct RtShadowUniforms {
  invViewProj: mat4x4f,
  sunDirRadius: vec4f, // xyz = unit sunDir, w = tan(sunAngularRadius)
  viewportSeed: vec4u, // x = width, y = height, z = frameSeed, w = samplesPerPixel
};

@group(0) @binding(0) var<uniform> u_sh: RtShadowUniforms;
@group(0) @binding(1) var depthTex: texture_2d<f32>;
@group(0) @binding(2) var tlas: acceleration_structure;
@group(0) @binding(3) var outShadowTex: texture_storage_2d<rgba8unorm, write>;

fn shWorldPos(px: vec2u, depth: f32) -> vec3f {
  let uv = (vec2f(px) + 0.5) / max(vec2f(u_sh.viewportSeed.xy), vec2f(1.0));
  let ndc = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
  let wp = u_sh.invViewProj * ndc;
  return wp.xyz / max(abs(wp.w), 1e-6);
}

@compute @workgroup_size(8, 8, 1)
fn cs_rt_shadows(@builtin(global_invocation_id) gid: vec3u) {
  let w = u_sh.viewportSeed.x;
  let h = u_sh.viewportSeed.y;
  if (gid.x >= w || gid.y >= h) { return; }

  let px = vec2i(gid.xy);
  let depth = textureLoad(depthTex, px, 0).r;
  if (depth <= 1e-6) {
    textureStore(outShadowTex, px, vec4f(1.0, 1.0, 1.0, 1.0));
    return;
  }

  let wp = shWorldPos(gid.xy, depth);
  let sunDir = rtSafeNorm(u_sh.sunDirRadius.xyz, vec3f(0.3, 0.85, 0.4));
  let radius = max(u_sh.sunDirRadius.w, 0.0);
  let onb = rtBuildOnb(sunDir);
  let spp = clamp(u_sh.viewportSeed.w, 1u, 8u);
  var seed = (gid.y * w + gid.x) * 1973u + u_sh.viewportSeed.z * 9277u + 1337u;

  var lit = 0.0;
  for (var s = 0u; s < spp; s++) {
    let r = sqrt(rtRand01(&seed)) * radius;
    let a = RT_TWO_PI * rtRand01(&seed);
    let jitterDir = rtSafeNorm(sunDir + onb[0] * (cos(a) * r) + onb[1] * (sin(a) * r), sunDir);
    var rq: ray_query;
    rayQueryInitialize(
      &rq,
      tlas,
      RayDesc(RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0xFFu, 0.015, 500.0, wp + sunDir * 0.01, jitterDir),
    );
    rayQueryProceed(&rq);
    if (rayQueryGetCommittedIntersection(&rq).kind == RAY_QUERY_INTERSECTION_NONE) {
      lit += 1.0;
    }
  }
  let vis = lit / f32(spp);
  textureStore(outShadowTex, px, vec4f(vis, vis, vis, 1.0));
}
