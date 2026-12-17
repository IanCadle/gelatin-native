struct SsssParams{
  dirRadius:vec4f,  // xy = blur axis (1,0) or (0,1), z = maxWorldRadius (m), w = maxStrength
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
fn viewPosAt(uv:vec2f,d:f32)->vec3f{
  let vUv=uv/max(u_ssss.vpParams.xy,vec2f(1e-4));
  let ndc=vec2f(vUv.x*2.0-1.0,1.0-vUv.y*2.0);
  let th=1.0/max(u_ssss.projParams.z,1e-4);
  return vec3f(ndc.x*u_ssss.projParams.w*th*d,ndc.y*th*d,-d);
}
fn orientN(c:vec3f,vC:vec3f)->vec3f{
  let l2=dot(c,c);
  var n=select(vec3f(0.0,0.0,1.0),c*inverseSqrt(max(l2,1e-12)),l2>1e-12);
  if(dot(n,-vC)<0.0){n=-n;}
  return n;
}
fn depthNormalAt(px:vec2i,dim:vec2f)->vec3f{
  let mx=vec2i(dim)-vec2i(1);
  let pC=clamp(px,vec2i(0),mx);
  let pL=clamp(px-vec2i(1,0),vec2i(0),mx);
  let pR=clamp(px+vec2i(1,0),vec2i(0),mx);
  let pU=clamp(px-vec2i(0,1),vec2i(0),mx);
  let pD=clamp(px+vec2i(0,1),vec2i(0),mx);
  let invD=vec2f(1.0)/max(dim,vec2f(1.0));
  let zC=linDepth(textureLoad(depthTex,pC,0));
  let zL=linDepth(textureLoad(depthTex,pL,0));
  let zR=linDepth(textureLoad(depthTex,pR,0));
  let zU=linDepth(textureLoad(depthTex,pU,0));
  let zD=linDepth(textureLoad(depthTex,pD,0));
  let vC=viewPosAt((vec2f(pC)+vec2f(0.5))*invD,zC);
  let dX=select(vC-viewPosAt((vec2f(pL)+vec2f(0.5))*invD,zL),viewPosAt((vec2f(pR)+vec2f(0.5))*invD,zR)-vC,abs(zR-zC)<abs(zL-zC));
  let dY=select(vC-viewPosAt((vec2f(pU)+vec2f(0.5))*invD,zU),viewPosAt((vec2f(pD)+vec2f(0.5))*invD,zD)-vC,abs(zD-zC)<abs(zU-zC));
  return orientN(cross(dY,dX),vC);
}
fn depthCreaseDot(px:vec2i,dim:vec2f,nRef:vec3f)->f32{
  let mx=vec2i(dim)-vec2i(1);
  let pC=clamp(px,vec2i(0),mx);
  let pL=clamp(px-vec2i(1,0),vec2i(0),mx);
  let pR=clamp(px+vec2i(1,0),vec2i(0),mx);
  let pU=clamp(px-vec2i(0,1),vec2i(0),mx);
  let pD=clamp(px+vec2i(0,1),vec2i(0),mx);
  let invD=vec2f(1.0)/max(dim,vec2f(1.0));
  let zC=linDepth(textureLoad(depthTex,pC,0));
  let zL=linDepth(textureLoad(depthTex,pL,0));
  let zR=linDepth(textureLoad(depthTex,pR,0));
  let zU=linDepth(textureLoad(depthTex,pU,0));
  let zD=linDepth(textureLoad(depthTex,pD,0));
  let vC=viewPosAt((vec2f(pC)+vec2f(0.5))*invD,zC);
  let dXL=vC-viewPosAt((vec2f(pL)+vec2f(0.5))*invD,zL);
  let dXR=viewPosAt((vec2f(pR)+vec2f(0.5))*invD,zR)-vC;
  let dYU=vC-viewPosAt((vec2f(pU)+vec2f(0.5))*invD,zU);
  let dYD=viewPosAt((vec2f(pD)+vec2f(0.5))*invD,zD)-vC;
  let dX=select(dXL,dXR,abs(zR-zC)<abs(zL-zC));
  let dY=select(dYU,dYD,abs(zD-zC)<abs(zU-zC));
  let zTol=max(zC*0.08,0.02);
  var md=max(dot(nRef,orientN(cross(dY,dX),vC)),0.0);
  if(textureLoad(srcTex,pL,0).a>=1.5&&abs(zL-zC)<zTol){md=min(md,max(dot(nRef,orientN(cross(dY,dXL),vC)),0.0));}
  if(textureLoad(srcTex,pR,0).a>=1.5&&abs(zR-zC)<zTol){md=min(md,max(dot(nRef,orientN(cross(dY,dXR),vC)),0.0));}
  if(textureLoad(srcTex,pU,0).a>=1.5&&abs(zU-zC)<zTol){md=min(md,max(dot(nRef,orientN(cross(dYU,dX),vC)),0.0));}
  if(textureLoad(srcTex,pD,0).a>=1.5&&abs(zD-zC)<zTol){md=min(md,max(dot(nRef,orientN(cross(dYD,dX),vC)),0.0));}
  return md;
}
fn decodeSsss(a:f32)->vec2f{
  if(a<1.5){return vec2f(0.0,0.0);}
  let code=u32(round(a))-2u;
  let rQ=min(code>>5u,62u);
  let sQ=code&31u;
  return vec2f(0.0005*exp2(f32(rQ)*0.160738456),f32(sQ)*(1.0/31.0));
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
  let dim=vec2f(textureDimensions(depthTex));
  let px0=vec2i(clamp(uv*dim,vec2f(0.0),dim-vec2f(1.0)));
  let d0=linDepth(textureLoad(depthTex,px0,0));
  let vp0=viewPosAt(uv,d0);
  let nRaw=cross(dpdy(vp0),dpdx(vp0));
  let nLen2=dot(nRaw,nRaw);
  let hasN0=nLen2>1e-12;
  let n0=depthNormalAt(px0,dim);
  let c0=textureLoad(srcTex,px0,0);
  if(c0.a<1.5){return c0;}
  let dec=decodeSsss(c0.a);
  let radius=dec.x;
  if(radius<=1e-5||dec.y<=1e-4){return c0;}
  let uvRad=clamp((radius*u_ssss.projParams.z)/max(d0,0.08),0.001,0.055);
  let stepUv=u_ssss.dirRadius.xy*vec2f(uvRad/max(u_ssss.projParams.w,0.1),uvRad)*u_ssss.vpParams.xy;
  let falloff=1.0/max(radius*radius*9.0,1e-4);
  var sum=c0.rgb*W0;
  var wSum=W0;
  let uvMax=u_ssss.vpParams.xy-vec2f(0.5)/max(dim,vec2f(1.0));
  for(var k=0u;k<4u;k=k+1u){
    let o=stepUv*OFF4[k];
    let wk=W4[k];
    for(var s=-1;s<=1;s=s+2){
      let suv=clamp(uv+o*f32(s),vec2f(0.0),uvMax);
      let spx=vec2i(clamp(suv*dim,vec2f(0.0),dim-vec2f(1.0)));
      let sLoad=textureLoad(srcTex,spx,0);
      if(sLoad.a>=1.5){
        let ds=linDepth(textureLoad(depthTex,spx,0));
        let dz=abs(d0-ds);
        let bwD=exp(-dz*dz*falloff);
        let ns=depthNormalAt(spx,dim);
        let mdS=depthCreaseDot(spx,dim,n0);
        let bwN=select(1.0,smoothstep(0.45,0.92,mdS),hasN0);
        let dirPx=vec2i(round(u_ssss.dirRadius.xy));
        let fracAx=dot(suv*dim-(vec2f(spx)+vec2f(0.5)),u_ssss.dirRadius.xy);
        let spx2=clamp(spx+select(-dirPx,dirPx,fracAx>=0.0),vec2i(0),vec2i(dim)-vec2i(1));
        let md2=select(0.0,depthCreaseDot(spx2,dim,n0),mdS>0.90);
        let sLin=textureSampleLevel(srcTex,ssssSmp,suv,0.0);
        let sRgb=select(sLoad.rgb,sLin.rgb,abs(sLin.a-sLoad.a)<1.0&&mdS>0.90&&md2>0.90);
        let vps=viewPosAt(suv,ds);
        let pErr=max(abs(dot(vps-vp0,n0)),abs(dot(vps-vp0,ns)));
        let bwP=exp(-pErr*pErr*(falloff*4.0));
        let midPx=(px0+spx)/vec2i(2);
        let dMid=linDepth(textureLoad(depthTex,midPx,0));
        let cGap=abs(dMid-0.5*(d0+ds));
        let bwC=exp(-cGap*cGap*(falloff*16.0));
        let tw=wk*(bwD*bwN*bwP*bwC);
        sum+=sRgb*tw;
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
  let blurred=evalJimenez(uv).rgb;
  let dim=vec2f(textureDimensions(depthTex));
  let px0=vec2i(clamp(uv*dim,vec2f(0.0),dim-vec2f(1.0)));
  let orig=textureLoad(origTex,px0,0);
  if(orig.a<1.5){return vec4f(0.0);}
  let dec=decodeSsss(orig.a);
  if(dec.x<=1e-5||dec.y<=1e-4){return vec4f(0.0);}
  return vec4f((blurred-orig.rgb)*dec.y,0.0);
}