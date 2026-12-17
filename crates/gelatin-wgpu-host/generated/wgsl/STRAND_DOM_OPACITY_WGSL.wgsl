struct StrandUniforms{
  rootMat:mat4x4f,
  prevRootMat:mat4x4f,
  baseColor:vec4f,   // rgb=linear base color, w=colorVariation
  absorption:vec4f,  // rgb=sigma_a, w=ior
  bsdfParams:vec4f,  // x=betaM, y=betaN, z=cuticleTiltRad, w=dualScatter
  radii:vec4f,       // x=defaultRadius, y=opacity, z=minPixelWidth, w=domDensity
  flags:vec4u,       // x=strideFloats(3|4), y=softTips(0|1), z=receiveShadow(0|1), w=seed
  extra:vec4f,       // x=jitterX, y=jitterY, z=tipFadeStart, w=isWboitPass(0|1)
  pigment:vec4u,     // x=flags(1=sMel,2=sRed,4=sSeed,8=cvCol,16=cvMel,32=cvAlpha), y=strandCount, z=cvColOff, w=cvMelOff
  pigExtra:vec4f,    // x=defaultRedness, yzw=reserved
};
struct DomUniforms{viewProj:mat4x4f,layerDepths:vec4f,params:vec4f};
@group(0)@binding(0)var<uniform>u_strand:StrandUniforms;
@group(0)@binding(1)var<storage,read>curPts:array<f32>;
@group(0)@binding(2)var<storage,read>segments:array<vec4u>;
@group(0)@binding(3)var<uniform>u_dom:DomUniforms;
fn readCurCv(idx:u32,stride:u32,defR:f32)->vec4f{
  let b=idx*stride;
  let p=vec3f(curPts[b],curPts[b+1u],curPts[b+2u]);
  let r=select(defR,curPts[b+3u],stride>=4u);
  return vec4f(p,max(r,1e-5));
}
struct DomVsOut{@builtin(position)clip:vec4f,@location(0)cov:f32};
fn safeN(v:vec3f,fb:vec3f)->vec3f{let d=dot(v,v);return select(fb,v*inverseSqrt(d),d>1e-30);}
@vertex fn vs_dom(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->DomVsOut{
  let seg=segments[ii];
  let st=u_strand.flags.x;let defR=u_strand.radii.x;
  let c0=readCurCv(seg.x,st,defR);let c1=readCurCv(seg.y,st,defR);
  let w0=(u_strand.rootMat*vec4f(c0.xyz,1.0)).xyz;
  let w1=(u_strand.rootMat*vec4f(c1.xyz,1.0)).xyz;
  let T=safeN(w1-w0,vec3f(0.0,1.0,0.0));
  let endB=vi==1u||vi==2u||vi==4u;
  let sideS=select(-1.0,1.0,vi==2u||vi==4u||vi==5u);
  let wp=select(w0,w1,endB);let r=select(c0.w,c1.w,endB);
  let lDir=safeN(vec3f(u_dom.viewProj[0].z,u_dom.viewProj[1].z,u_dom.viewProj[2].z),vec3f(0.0,1.0,0.0));
  let side=safeN(cross(lDir,T),safeN(cross(vec3f(0.0,1.0,0.0),T),vec3f(1.0,0.0,0.0)));
  let cMid=u_dom.viewProj*vec4f(wp,1.0);
  let cEdg=u_dom.viewProj*vec4f(wp+side*r,1.0);
  let domSz=max(1.0/max(u_dom.params.z,1e-5),64.0);
  let nMid=cMid.xy/max(abs(cMid.w),1e-5);
  let nEdg=cEdg.xy/max(abs(cEdg.w),1e-5);
  let trueTx=length((nEdg-nMid)*domSz);
  let clampTx=max(trueTx,1.25);
  let effR=r*(clampTx/max(trueTx,1e-4));
  let cov=clamp(trueTx/clampTx,0.002,1.0);
  let wpExp=wp+side*(sideS*effR);
  let cExp=u_dom.viewProj*vec4f(wpExp,1.0);
  let clipDom=select(cExp,vec4f((cExp.xy/cExp.w)*cMid.w,cMid.z,cMid.w),cMid.w>1e-5&&cExp.w>1e-5);
  return DomVsOut(clipDom,cov);
}
@fragment fn fs_dom_depth(i:DomVsOut)->@location(0)f32{return i.clip.z;}
@group(0)@binding(4)var domDepthTex:texture_2d_array<f32>;
@fragment fn fs_dom_opacity(i:DomVsOut)->@location(0)vec4f{
  let dims=vec2i(textureDimensions(domDepthTex));
  let px=clamp(vec2i(i.clip.xy),vec2i(0),max(dims-vec2i(1),vec2i(0)));
  let ly=clamp(i32(round(u_dom.params.w)),0,3);
  let z0=textureLoad(domDepthTex,px,ly,0).r;
  let dz=max(i.clip.z-z0,0.0);
  let ld=u_dom.layerDepths;
  let tau=i.cov*u_strand.radii.y*u_strand.radii.w;
  var slabs=vec4f(0.0);
  if(dz<=ld.x){slabs.x=tau;}
  else if(dz<=ld.y){slabs.y=tau;}
  else if(dz<=ld.z){slabs.z=tau;}
  else{slabs.w=tau;}
  return slabs;
}