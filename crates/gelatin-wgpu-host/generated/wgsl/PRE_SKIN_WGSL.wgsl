struct PreSkinParams{
  morphWeights0:vec4f, morphWeights1:vec4f,
  morphIndices0:vec4u, morphIndices1:vec4u,
  counts:vec4u, // x=vertexCount, y=baseVertex, z=morphCount, w=morphBase
  offsets:vec4u, // x=outBaseVertex, y=jointCount, z=hasPrevJoints, w=0
};
struct BaseVert{px:f32,py:f32,pz:f32,nx:f32,ny:f32,nz:f32,u:f32,v:f32,a0:f32,a1:f32,a2:f32,a3:f32};
struct SkinWeight{j01:u32,j23:u32,w0:f32,w1:f32,w2:f32,w3:f32};
struct SkinnedOut{curPos:vec4f,curNorm:vec4f,prevPos:vec4f};
@group(0)@binding(0)var<uniform>u_ps:PreSkinParams;
@group(0)@binding(1)var<storage,read>srcVerts:array<BaseVert>;
@group(0)@binding(2)var<storage,read>skinWeights:array<SkinWeight>;
@group(0)@binding(3)var<storage,read>curJoints:array<mat4x4f>;
@group(0)@binding(4)var<storage,read>prevJoints:array<mat4x4f>;
@group(0)@binding(5)var<storage,read>morphDeltas:array<vec4f>;
@group(0)@binding(6)var<storage,read_write>outVerts:array<SkinnedOut>;
fn safeNorm(v:vec3f,fb:vec3f)->vec3f{let d=dot(v,v);return select(fb,v*inverseSqrt(d),d>1e-30);}
fn evalSkinMat(sw:SkinWeight,usePrev:bool)->mat4x4f{
  let j0=sw.j01&65535u;let j1=sw.j01>>16u;let j2=sw.j23&65535u;let j3=sw.j23>>16u;
  let ws=sw.w0+sw.w1+sw.w2+sw.w3;
  if(ws<=1e-5){return mat4x4f(vec4f(1.0,0.0,0.0,0.0),vec4f(0.0,1.0,0.0,0.0),vec4f(0.0,0.0,1.0,0.0),vec4f(0.0,0.0,0.0,1.0));}
  let iw=1.0/ws;let mj=max(u_ps.offsets.y,1u)-1u;
  if(usePrev&&u_ps.offsets.z!=0u){
    return prevJoints[min(j0,mj)]*(sw.w0*iw)+prevJoints[min(j1,mj)]*(sw.w1*iw)+prevJoints[min(j2,mj)]*(sw.w2*iw)+prevJoints[min(j3,mj)]*(sw.w3*iw);
  }
  return curJoints[min(j0,mj)]*(sw.w0*iw)+curJoints[min(j1,mj)]*(sw.w1*iw)+curJoints[min(j2,mj)]*(sw.w2*iw)+curJoints[min(j3,mj)]*(sw.w3*iw);
}
@compute @workgroup_size(64,1,1)
fn cs_pre_skin(@builtin(global_invocation_id)gid:vec3u){
  let lv=gid.x;if(lv>=u_ps.counts.x){return;}
  let sv=u_ps.counts.y+lv;let bv=srcVerts[sv];
  var lp=vec3f(bv.px,bv.py,bv.pz);var ln=vec3f(bv.nx,bv.ny,bv.nz);
  let mc=min(u_ps.counts.z,8u);
  if(mc>0u){
    let vs=u_ps.counts.x;let mb=u_ps.counts.w;
    for(var k=0u;k<8u;k++){
      if(k>=mc){break;}
      let w=select(u_ps.morphWeights1[k-4u],u_ps.morphWeights0[k],k<4u);
      let t=select(u_ps.morphIndices1[k-4u],u_ps.morphIndices0[k],k<4u);
      if(abs(w)>1e-5){let ix=mb+(t*vs+lv)*2u;lp+=morphDeltas[ix].xyz*w;ln+=morphDeltas[ix+1u].xyz*w;}
    }
  }
  let sw=skinWeights[sv];
  let sm=evalSkinMat(sw,false);let smP=evalSkinMat(sw,true);
  let cp=(sm*vec4f(lp,1.0)).xyz;let pp=(smP*vec4f(lp,1.0)).xyz;
  let c0=cross(sm[1].xyz,sm[2].xyz);let c1=cross(sm[2].xyz,sm[0].xyz);let c2=cross(sm[0].xyz,sm[1].xyz);
  let cn=safeNorm((c0*ln.x+c1*ln.y+c2*ln.z)*select(1.0,-1.0,dot(sm[0].xyz,c0)<0.0),ln);
  outVerts[u_ps.offsets.x+lv]=SkinnedOut(vec4f(cp,1.0),vec4f(cn,0.0),vec4f(pp,1.0));
}