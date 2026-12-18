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


struct RtSsrUniforms {
  invViewProj: mat4x4f,
  camPosNear: vec4f,
  sunDirPower: vec4f,
  sunColorAmb: vec4f,
  skyZenith: vec4f,
  skyHorizon: vec4f,
  viewportSeed: vec4u, // x=width, y=height, z=frameSeed, w=maxDistBits
};

@group(0) @binding(0) var<uniform> u_ssr: RtSsrUniforms;
@group(0) @binding(1) var depthTex: texture_2d<f32>;
@group(0) @binding(2) var ssrTex: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> vertices: array<RtVertex>;
@group(0) @binding(4) var<storage, read> indices: array<u32>;
@group(0) @binding(5) var<storage, read> materials: array<RtMaterial>;
@group(0) @binding(6) var<storage, read> instMeta: array<vec4u>;
@group(0) @binding(7) var tlas: acceleration_structure;
@group(1) @binding(0) var outReflTex: texture_storage_2d<rgba16float, write>;

fn reconstructWorldPos(px: vec2u, depth: f32) -> vec3f {
  let uv = (vec2f(px) + 0.5) / max(vec2f(u_ssr.viewportSeed.xy), vec2f(1.0));
  let ndc = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
  let wp = u_ssr.invViewProj * ndc;
  return wp.xyz / max(abs(wp.w), 1e-6);
}

@compute @workgroup_size(8, 8, 1)
fn cs_rt_ssr_hybrid(@builtin(global_invocation_id) gid: vec3u) {
  let w = u_ssr.viewportSeed.x;
  let h = u_ssr.viewportSeed.y;
  if (gid.x >= w || gid.y >= h) { return; }

  let px = vec2i(gid.xy);
  let ssrSample = textureLoad(ssrTex, px, 0);
  let depth = textureLoad(depthTex, px, 0).r;
  // Reversed-Z sky (depth <= 1e-6) or high-confidence SSR hit keeps existing result
  if (depth <= 1e-6 || ssrSample.a >= 0.98) {
    textureStore(outReflTex, px, ssrSample);
    return;
  }

  let wp = reconstructWorldPos(gid.xy, depth);
  let pxR = vec2u(min(gid.x + 1u, w - 1u), gid.y);
  let pxU = vec2u(gid.x, min(gid.y + 1u, h - 1u));
  let dR = textureLoad(depthTex, vec2i(pxR), 0).r;
  let dU = textureLoad(depthTex, vec2i(pxU), 0).r;
  let wpR = reconstructWorldPos(pxR, select(depth, dR, dR > 1e-6));
  let wpU = reconstructWorldPos(pxU, select(depth, dU, dU > 1e-6));
  var worldN = rtSafeNorm(cross(wpU - wp, wpR - wp), vec3f(0.0, 1.0, 0.0));
  let viewDir = rtSafeNorm(u_ssr.camPosNear.xyz - wp, vec3f(0.0, 0.0, 1.0));
  if (dot(worldN, viewDir) < 0.0) { worldN = -worldN; }

  let reflDir = rtSafeNorm(reflect(-viewDir, worldN), worldN);
  var rq: ray_query;
  rayQueryInitialize(&rq, tlas, RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.015, 250.0, wp + worldN * 0.02, reflDir));
  rayQueryProceed(&rq);
  let hit = rayQueryGetCommittedIntersection(&rq);

  var rtColor: vec3f;
  if (hit.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
    let imeta = instMeta[hit.instance_custom_data];
    let iBase = imeta.x + hit.primitive_index * 3u;
    let i0 = imeta.y + indices[iBase];
    let i1 = imeta.y + indices[iBase + 1u];
    let i2 = imeta.y + indices[iBase + 2u];
    let b1 = hit.barycentrics.x;
    let b2 = hit.barycentrics.y;
    let b0 = 1.0 - b1 - b2;
    let localN = rtSafeNorm(
      vertices[i0].nrmV.xyz * b0 + vertices[i1].nrmV.xyz * b1 + vertices[i2].nrmV.xyz * b2,
      vec3f(0.0, 1.0, 0.0),
    );
    let hitN = rtSafeNorm((hit.object_to_world * vec4f(localN, 0.0)).xyz, vec3f(0.0, 1.0, 0.0));
    let mat = materials[imeta.z];
    let sunDir = rtSafeNorm(u_ssr.sunDirPower.xyz, vec3f(0.3, 0.8, 0.4));
    let ndl = max(dot(hitN, sunDir), 0.0);
    rtColor = mat.baseColorRough.rgb * RT_INV_PI * (u_ssr.sunColorAmb.rgb * u_ssr.sunDirPower.w * ndl + u_ssr.skyHorizon.rgb * 0.35)
      + mat.emissiveExtra.rgb * mat.metalEmit.y;
  } else {
    let skyT = clamp(reflDir.y * 0.5 + 0.5, 0.0, 1.0);
    rtColor = mix(u_ssr.skyHorizon.rgb, u_ssr.skyZenith.rgb, pow(skyT, 0.75));
  }

  let fused = mix(rtColor, ssrSample.rgb, clamp(ssrSample.a, 0.0, 1.0));
  textureStore(outReflTex, px, vec4f(min(fused, vec3f(32.0)), 1.0));
}
