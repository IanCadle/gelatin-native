struct SsssParams{
  dirRadius:vec4f,  // xy = blur axis (1,0) or (0,1), z = worldRadius (m), w = strength
  projParams:vec4f, // x = near, y = far, z = invTanHalfFov, w = aspect
  vpParams:vec4f,   // x = drsScaleX, y = drsScaleY, z = depthFalloff, w = 0
};
@group(0)@binding(0)var<uniform>u_ssss:SsssParams;
@group(0)@binding(1)var srcTex:texture_2d<f32>;
@group(0)@binding(2)var origTex:texture_2d<f32>;
@group(0)@binding(3)var depthTex:texture_depth_2d;
@group(0)@binding(4)var ssssSmp:sampler;
struct VsOut{@builtin(position)pos:vec4f,@location(0)uv:vec2f};
@vertex fn vs_ssss(@builtin(vertex_index)v:u32)->VsOut{
  let p=vec2f(f32((v<<1u)&2u),f32(v&2u))*2.0-1.0;
  return VsOut(vec4f(p,0.0,1.0),vec2f(p.x*0.5+0.5,0.5-p.y*0.5));
}
fn linDepth(z:f32)->f32{
  let n=u_ssss.projParams.x;let fa=u_ssss.projParams.y;
  return (fa*n)/max(n+z*(fa-n),1e-6);
}
const OFF4=array<f32,4>(0.12,0.30,0.62,1.00);
const W0=vec3f(0.233,0.455,0.649);
const W4=array<vec3f,4>(
  vec3f(0.052,0.168,0.162),
  vec3f(0.064,0.094,0.012),
  vec3f(0.118,0.008,0.0015),
  vec3f(0.1495,0.0025,0.0),
);
fn evalJimenez(uv:vec2f)->vec4f{
  let c0=textureSampleLevel(srcTex,ssssSmp,uv,0.0);
  if(c0.a<0.5){return c0;}
  let radScale=clamp(c0.a-1.0,0.0,4.0);
  if(radScale<=0.001){return c0;}
  let dim=vec2f(textureDimensions(depthTex));
  let px0=vec2i(clamp(uv*dim,vec2f(0.0),dim-vec2f(1.0)));
  let d0=linDepth(textureLoad(depthTex,px0,0));
  let radius=u_ssss.dirRadius.z*radScale;
  let uvRad=clamp((radius*u_ssss.projParams.z)/max(d0,0.08),0.001,0.055);
  let stepUv=u_ssss.dirRadius.xy*vec2f(uvRad/max(u_ssss.projParams.w,0.1),uvRad)*u_ssss.vpParams.xy;
  let falloff=u_ssss.vpParams.z;
  var sum=c0.rgb*W0;
  var wSum=W0;
  let uvMax=u_ssss.vpParams.xy-vec2f(0.5)/max(dim,vec2f(1.0));
  for(var k=0u;k<4u;k=k+1u){
    let o=stepUv*OFF4[k];
    let wk=W4[k];
    for(var s=-1;s<=1;s=s+2){
      let suv=clamp(uv+o*f32(s),vec2f(0.0),uvMax);
      let sc=textureSampleLevel(srcTex,ssssSmp,suv,0.0);
      if(sc.a>=1.001){
        let spx=vec2i(clamp(suv*dim,vec2f(0.0),dim-vec2f(1.0)));
        let ds=linDepth(textureLoad(depthTex,spx,0));
        let dz=abs(d0-ds);
        let bw=exp(-dz*dz*falloff);
        let tw=wk*bw;
        sum+=sc.rgb*tw;
        wSum+=tw;
      }else{
        sum+=c0.rgb*wk;
        wSum+=wk;
      }
    }
  }
  return vec4f(sum/max(wSum,vec3f(1e-5)),c0.a);
}
@fragment fn fs_ssss_blur_h(i:VsOut)->@location(0)vec4f{
  return evalJimenez(i.uv*u_ssss.vpParams.xy);
}
@fragment fn fs_ssss_blur_v_comp(i:VsOut)->@location(0)vec4f{
  let uv=i.uv*u_ssss.vpParams.xy;
  let orig=textureSampleLevel(origTex,ssssSmp,uv,0.0);
  if(orig.a<0.5){return vec4f(0.0);}
  let radScale=clamp(orig.a-1.0,0.0,4.0);
  if(radScale<=0.001){return vec4f(0.0);}
  let blurred=evalJimenez(uv).rgb;
  let strength=clamp(u_ssss.dirRadius.w*min(radScale,1.0),0.0,1.0);
  return vec4f((blurred-orig.rgb)*strength,0.0);
}