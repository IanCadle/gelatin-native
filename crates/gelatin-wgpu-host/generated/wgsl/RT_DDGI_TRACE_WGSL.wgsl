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


struct DdgiRtUniforms {
  rayRot0: vec4f,
  rayRot1: vec4f,
  rayRot2: vec4f,
  sunDirPower: vec4f,
  sunColorAmb: vec4f,
  skyZenith: vec4f,
  skyHorizon: vec4f,
  gridMinSpacing: vec4f, // xyz = gridMin, w = spacing
  gridCountsMax: vec4u,  // xyz = counts (16,8,16), w = raysPerProbe
  dispatchInfo: vec4u,   // x = probeCount, y = frameSeed, z = vertexStrideVerts, w = flags
};

@group(0) @binding(0) var<uniform> u_ddgi: DdgiRtUniforms;
@group(0) @binding(1) var<storage, read> vertices: array<RtVertex>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> materials: array<RtMaterial>;
@group(0) @binding(4) var tlas: acceleration_structure;
@group(0) @binding(5) var<storage, read> instMeta: array<vec4u>; // x=firstIndex, y=baseVertex, z=matIdx, w=flags
@group(0) @binding(6) var<storage, read> scheduledProbes: array<vec4f>; // xyz=worldOrigin, w=probePhysIdx
@group(0) @binding(7) var<storage, read_write> outRays: array<vec4f>;

fn rtFibonacciDir(rayIdx: u32, rayCount: u32) -> vec3f {
  let n = max(f32(rayCount), 1.0);
  let i = f32(rayIdx) + 0.5;
  let phi = RT_TWO_PI * fract(i * 0.61803398875);
  let cosT = 1.0 - (2.0 * i) / n;
  let sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
  let d = vec3f(cos(phi) * sinT, cosT, sin(phi) * sinT);
  return rtSafeNorm(vec3f(
    dot(u_ddgi.rayRot0.xyz, d),
    dot(u_ddgi.rayRot1.xyz, d),
    dot(u_ddgi.rayRot2.xyz, d),
  ), d);
}

fn rtEvalSky(dir: vec3f) -> vec3f {
  let h = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
  let base = mix(u_ddgi.skyHorizon.rgb, u_ddgi.skyZenith.rgb, pow(h, 0.75));
  let sunDot = max(dot(dir, rtSafeNorm(u_ddgi.sunDirPower.xyz, vec3f(0.3, 0.8, 0.4))), 0.0);
  return base + u_ddgi.sunColorAmb.rgb * pow(sunDot, 24.0) * 0.35;
}

@compute @workgroup_size(64, 1, 1)
fn cs_ddgi_rt_trace(@builtin(global_invocation_id) gid: vec3u) {
  let raysPerProbe = max(u_ddgi.gridCountsMax.w, 1u);
  let totalRays = u_ddgi.dispatchInfo.x * raysPerProbe;
  let idx = gid.x;
  if (idx >= totalRays) { return; }

  let slot = idx / raysPerProbe;
  let rayIdx = idx - slot * raysPerProbe;
  let origin = scheduledProbes[slot].xyz;
  let dir = rtFibonacciDir(rayIdx, raysPerProbe);

  var rq: ray_query;
  rayQueryInitialize(&rq, tlas, RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.002, 500.0, origin, dir));
  rayQueryProceed(&rq);
  let hit = rayQueryGetCommittedIntersection(&rq);

  if (hit.kind != RAY_QUERY_INTERSECTION_TRIANGLE) {
    outRays[idx] = vec4f(rtEvalSky(dir), 500.0);
    return;
  }

  let instIdx = hit.instance_custom_data;
  let imeta = instMeta[instIdx];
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
  // Transform normal to world space via hardware intersection object_to_world 4x3 matrix
  let worldN = rtSafeNorm(
    (hit.object_to_world * vec4f(localN, 0.0)).xyz,
    vec3f(0.0, 1.0, 0.0),
  );

  // Backface hit indicates probe inside solid geometry -> negative distance sentinel for DDGI relocation
  if (!hit.front_face && dot(worldN, dir) > 0.0) {
    outRays[idx] = vec4f(0.0, 0.0, 0.0, -hit.t * 0.2);
    return;
  }

  let mat = materials[imeta.z];
  let albedo = mat.baseColorRough.rgb * (1.0 - clamp(mat.metalEmit.x, 0.0, 1.0));
  let emissive = mat.emissiveExtra.rgb * mat.metalEmit.y;
  let hitPos = origin + dir * hit.t;
  let sunDir = rtSafeNorm(u_ddgi.sunDirPower.xyz, vec3f(0.3, 0.8, 0.4));
  let ndl = max(dot(worldN, sunDir), 0.0);

  var sunVis = 0.0;
  if (ndl > 0.001 && u_ddgi.sunDirPower.w > 0.001) {
    var shq: ray_query;
    rayQueryInitialize(
      &shq,
      tlas,
      RayDesc(RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0xFFu, 0.01, 500.0, hitPos + worldN * 0.015, sunDir),
    );
    rayQueryProceed(&shq);
    if (rayQueryGetCommittedIntersection(&shq).kind == RAY_QUERY_INTERSECTION_NONE) {
      sunVis = 1.0;
    }
  }

  let direct = albedo * RT_INV_PI * (u_ddgi.sunColorAmb.rgb * u_ddgi.sunDirPower.w * ndl * sunVis + u_ddgi.skyHorizon.rgb * u_ddgi.sunColorAmb.w);
  outRays[idx] = vec4f(min(direct + emissive, vec3f(32.0)), hit.t);
}
