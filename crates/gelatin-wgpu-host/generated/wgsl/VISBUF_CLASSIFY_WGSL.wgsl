

struct VisUniforms {
  geomOff: vec4u,   // x=qVertWordOff, y=mVertWordOff, z=mTriWordOff, w=descWordOff
  dynOff: vec4u,    // x=instWordOff, y=prevInstWordOff, z=infoWordOff, w=matWordOff
  screen: vec4f,    // x=width, y=height, z=1/width, w=1/height
  cfg: vec4u,       // x=vizMode, y=useOwnMat, z=hasOwnTex, w=targetMatId
  pass2Base: vec4u, // x=clusterBaseOffset (0 for Pass 1, pass1Count for Pass 2)
};

@group(0)@binding(0) var<uniform> u_vis: VisUniforms;
@group(0)@binding(1) var<storage,read> dynSlab: array<u32>;
@group(0)@binding(2) var<storage,read> visList: array<vec2u>;
@group(0)@binding(3) var visTex: texture_2d<u32>;

@vertex fn vs_visbuf_fsq(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  let x = f32((vi & 1u) * 4u) - 1.0;
  let y = f32((vi & 2u) * 2u) - 1.0;
  return vec4f(x, y, 0.0, 1.0);
}

@fragment fn fs_visbuf_classify(@builtin(position) pos: vec4f) -> @builtin(frag_depth) f32 {
  let vis = textureLoad(visTex, vec2i(pos.xy), 0).x;
  if (vis == 0u) { discard; }
  let cSlot = (vis >> 7u) - 1u;
  let pair = visList[cSlot];
  let instW = u_vis.dynOff.x + pair.x * 24u;
  let matId = dynSlab[instW + 18u];
  return clamp(f32(min(matId, 65533u) + 1u) * (1.0 / 65535.0), 1e-5, 0.9999);
}
