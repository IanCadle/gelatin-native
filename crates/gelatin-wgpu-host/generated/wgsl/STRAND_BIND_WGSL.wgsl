struct StrandBindUniforms{
  counts:vec4u, // x=cvCount, y=relVertBase, z=vertCount, w=strandCount
};
struct StrandBindRoot{
  tri:vec4u,  // x=v0, y=v1, z=v2 (local vertex indices), w=flags
  bary:vec4f, // x=w0, y=w1, z=w2, w=0
};
struct StrandRestCv{
  localPos:vec4f, // xyz=rest CV in root-local orthonormal (T,B,N) frame, w=radius
  info:vec4u,     // x=strandIdx, yzw=0
};
@group(0)@binding(0)var<uniform>u_bind:StrandBindUniforms;
@group(0)@binding(1)var<storage,read>srcVerts:array<f32>;
@group(0)@binding(2)var<storage,read>bindRoots:array<StrandBindRoot>;
@group(0)@binding(3)var<storage,read>restCvs:array<StrandRestCv>;
@group(0)@binding(4)var<storage,read_write>outCur:array<f32>;
fn sbNorm(v:vec3f,fb:vec3f)->vec3f{let d=dot(v,v);return select(fb,v*inverseSqrt(d),d>1e-24);}
fn sbReadPos(localIdx:u32)->vec3f{
  let lim=max(u_bind.counts.z,1u)-1u;
  let vi=u_bind.counts.y+min(localIdx,lim);
  let b=vi*12u;
  return vec3f(srcVerts[b],srcVerts[b+1u],srcVerts[b+2u]);
}
@compute @workgroup_size(64,1,1)
fn cs_bind_strands(@builtin(global_invocation_id)gid:vec3u){
  let ci=gid.x;
  if(ci>=u_bind.counts.x){return;}
  let cv=restCvs[ci];
  let si=min(cv.info.x,max(u_bind.counts.w,1u)-1u);
  let rt=bindRoots[si];
  let p0=sbReadPos(rt.tri.x);
  let p1=sbReadPos(rt.tri.y);
  let p2=sbReadPos(rt.tri.z);
  let rootP=p0*rt.bary.x+p1*rt.bary.y+p2*rt.bary.z;
  let e1=p1-p0;
  let e2=p2-p0;
  let N=sbNorm(cross(e1,e2),vec3f(0.0,1.0,0.0));
  let fbT=sbNorm(cross(select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(N.y)>0.94),N),vec3f(1.0,0.0,0.0));
  let T=sbNorm(e1-N*dot(e1,N),fbT);
  let B=cross(N,T);
  let lp=cv.localPos.xyz;
  let wp=rootP+T*lp.x+B*lp.y+N*lp.z;
  let ob=ci*4u;
  outCur[ob]=wp.x;
  outCur[ob+1u]=wp.y;
  outCur[ob+2u]=wp.z;
  outCur[ob+3u]=cv.localPos.w;
}