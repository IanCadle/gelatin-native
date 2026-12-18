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


struct RtPtUniforms {
  camOriginFov: vec4f,
  camRightAspect: vec4f,
  camUpNear: vec4f,
  camFwdFar: vec4f,
  imgTile: vec4u,    // x=width, y=height, z=tileX, w=tileY
  tileSample: vec4u, // x=tileW, y=tileH, z=sampleIndex, w=maxBounces
  envCounts: vec4u,  // x=instCount, y=hdriW, z=hdriH, w=flags
  envParams: vec4f,  // x=envIntensity, y=rrMinBounce, z=fireflyClamp, w=totalWeight
};

@group(0) @binding(0) var<uniform> u_pt: RtPtUniforms;
@group(0) @binding(1) var<storage, read> vertices: array<RtVertex>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> materials: array<RtMaterial>;
@group(0) @binding(4) var<storage, read> instMeta: array<vec4u>;
@group(0) @binding(5) var tlas: acceleration_structure;

@group(1) @binding(0) var hdriTex: texture_2d<f32>;
@group(1) @binding(1) var prevAccum: texture_2d<f32>;
@group(1) @binding(2) var nextAccum: texture_storage_2d<rgba16float, write>;

fn ptSampleHdri(dir: vec3f) -> vec3f {
  let dims = vec2i(max(u_pt.envCounts.yz, vec2u(1u, 1u)));
  let uv = rtDirToEquirectUv(dir);
  let tx = clamp(i32(uv.x * f32(dims.x)), 0, dims.x - 1);
  let ty = clamp(i32(uv.y * f32(dims.y)), 0, dims.y - 1);
  return max(textureLoad(hdriTex, vec2i(tx, ty), 0).rgb, vec3f(0.0)) * u_pt.envParams.x;
}

@compute @workgroup_size(8, 8, 1)
fn cs_rt_pathtrace(@builtin(global_invocation_id) gid: vec3u) {
  let px = u_pt.imgTile.z + gid.x;
  let py = u_pt.imgTile.w + gid.y;
  let w = u_pt.imgTile.x;
  let h = u_pt.imgTile.y;
  if (gid.x >= u_pt.tileSample.x || gid.y >= u_pt.tileSample.y || px >= w || py >= h) { return; }

  let sampleIdx = u_pt.tileSample.z;
  let maxBounces = clamp(u_pt.tileSample.w, 1u, 12u);
  var seed = (py * w + px) * 1664525u + (sampleIdx + 1u) * 1013904223u;

  let jx = rtRand01(&seed);
  let jy = rtRand01(&seed);
  let ndcX = ((f32(px) + jx) / f32(w)) * 2.0 - 1.0;
  let ndcY = 1.0 - ((f32(py) + jy) / f32(h)) * 2.0;
  let halfH = tan(u_pt.camOriginFov.w * 0.5);
  let halfW = halfH * u_pt.camRightAspect.w;

  var rayOrigin = u_pt.camOriginFov.xyz;
  var rayDir = rtSafeNorm(
    u_pt.camFwdFar.xyz + u_pt.camRightAspect.xyz * (ndcX * halfW) + u_pt.camUpNear.xyz * (ndcY * halfH),
    u_pt.camFwdFar.xyz,
  );

  var throughput = vec3f(1.0);
  var radiance = vec3f(0.0);

  for (var bounce = 0u; bounce <= maxBounces; bounce++) {
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.001, 1000.0, rayOrigin, rayDir));
    rayQueryProceed(&rq);
    let hit = rayQueryGetCommittedIntersection(&rq);

    if (hit.kind != RAY_QUERY_INTERSECTION_TRIANGLE) {
      radiance += throughput * ptSampleHdri(rayDir);
      break;
    }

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
    var n = rtSafeNorm((hit.object_to_world * vec4f(localN, 0.0)).xyz, vec3f(0.0, 1.0, 0.0));
    if (dot(n, rayDir) > 0.0) { n = -n; }

    let mat = materials[imeta.z];
    let baseCol = clamp(mat.baseColorRough.rgb, vec3f(0.0), vec3f(1.0));
    let rough = clamp(mat.baseColorRough.w, 0.04, 1.0);
    let metal = clamp(mat.metalEmit.x, 0.0, 1.0);
    let emit = mat.emissiveExtra.rgb * mat.metalEmit.y;
    radiance += throughput * emit;

    let hitPos = rayOrigin + rayDir * hit.t;
    let f0 = mix(vec3f(0.04), baseCol, metal);
    let specProb = clamp(max(f0.x, max(f0.y, f0.z)) + (1.0 - rough) * 0.25, 0.05, 0.95);
    let chooseSpec = rtRand01(&seed) < specProb;

    if (chooseSpec) {
      let perfectRefl = reflect(rayDir, n);
      let fuzz = rtCosineHemisphere(vec2f(rtRand01(&seed), rtRand01(&seed)), n);
      rayDir = rtSafeNorm(mix(perfectRefl, fuzz, rough * rough), n);
      if (dot(rayDir, n) <= 0.0) { break; }
      throughput *= f0 / specProb;
    } else {
      rayDir = rtCosineHemisphere(vec2f(rtRand01(&seed), rtRand01(&seed)), n);
      throughput *= (baseCol * (1.0 - metal)) / (1.0 - specProb);
    }

    rayOrigin = hitPos + n * 0.002;
    if (f32(bounce) >= u_pt.envParams.y) {
      let p = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 0.95);
      if (rtRand01(&seed) > p) { break; }
      throughput /= p;
    }
  }

  let clampMax = max(u_pt.envParams.z, 1.0);
  radiance = min(max(radiance, vec3f(0.0)), vec3f(clampMax));

  let prev = textureLoad(prevAccum, vec2i(i32(px), i32(py)), 0).rgb;
  let invN = 1.0 / f32(sampleIdx + 1u);
  let accum = select(mix(prev, radiance, invN), radiance, sampleIdx == 0u);
  textureStore(nextAccum, vec2i(i32(px), i32(py)), vec4f(accum, 1.0));
}
