struct CsrParams{
  counts:vec4u,    // x=vertexCount, y=relVertBase, z=relExtraBase, w=relOutBase
  skinInfo:vec4u,  // x=hasCsrSkin(0=4wt,1=CSR), y=relSkinBase(4wt), z=skinDataWordOff(CSR), w=jointCount
  morphInfo:vec4u, // x=morphMode(0=none,1=dense,2=CSR), y=morphTargetCount, z=relMorphVec4Base(dense)/morphDataWordOff(CSR), w=weightBase
  extra:vec4u,     // x=weightCount, y=0, z=0, w=0
};
struct BaseVert{px:f32,py:f32,pz:f32,nx:f32,ny:f32,nz:f32,u:f32,v:f32,a0:f32,a1:f32,a2:f32,a3:f32};
struct SkinnedOut{pos:vec4f,norm:vec4f,tan:vec4f};
@group(0)@binding(0)var<uniform>u_csr:CsrParams;
@group(0)@binding(1)var<storage,read>srcVerts:array<BaseVert>;
@group(0)@binding(2)var<storage,read>srcExtras:array<vec4u>;
@group(0)@binding(3)var<storage,read>skinBuf:array<u32>;
@group(0)@binding(4)var<storage,read>curJoints:array<mat4x4f>;
@group(0)@binding(5)var<storage,read>morphWeights:array<f32>;
@group(0)@binding(6)var<storage,read>morphBuf:array<u32>;
@group(0)@binding(7)var<storage,read_write>outVerts:array<SkinnedOut>;
fn safeNorm(v:vec3f,fb:vec3f)->vec3f{let d=dot(v,v);return select(fb,v*inverseSqrt(d),d>1e-30);}
@compute @workgroup_size(64,1,1)
fn cs_pre_skin_csr(@builtin(global_invocation_id)gid:vec3u){
  let lv=gid.x;
  let vc=u_csr.counts.x;
  if(lv>=vc){return;}
  let bv=srcVerts[u_csr.counts.y+lv];
  var lp=vec3f(bv.px,bv.py,bv.pz);
  var ln=vec3f(bv.nx,bv.ny,bv.nz);
  let rt=unpack4x8snorm(srcExtras[u_csr.counts.z+lv].w);
  let mMode=u_csr.morphInfo.x;
  let wBase=u_csr.morphInfo.w;
  let wCnt=u_csr.extra.x;
  if(mMode==1u&&wCnt>0u){
    let tCnt=min(u_csr.morphInfo.y,wCnt);
    let mBase=u_csr.morphInfo.z;
    for(var t=0u;t<tCnt;t=t+1u){
      let w=morphWeights[wBase+t];
      if(abs(w)>1e-6){
        let ix=(mBase+(t*vc+lv)*2u)*4u;
        lp+=vec3f(bitcast<f32>(morphBuf[ix]),bitcast<f32>(morphBuf[ix+1u]),bitcast<f32>(morphBuf[ix+2u]))*w;
        ln+=vec3f(bitcast<f32>(morphBuf[ix+4u]),bitcast<f32>(morphBuf[ix+5u]),bitcast<f32>(morphBuf[ix+6u]))*w;
      }
    }
    ln=safeNorm(ln,vec3f(bv.nx,bv.ny,bv.nz));
  }else if(mMode==2u&&wCnt>0u){
    let mStart=morphBuf[lv];
    let mEnd=morphBuf[lv+1u];
    let mData=u_csr.morphInfo.z;
    for(var k=mStart;k<mEnd;k=k+1u){
      let p=mData+k*8u;
      let tid=morphBuf[p];
      if(tid<wCnt){
        let w=morphWeights[wBase+tid];
        if(abs(w)>1e-6){
          lp+=vec3f(bitcast<f32>(morphBuf[p+1u]),bitcast<f32>(morphBuf[p+2u]),bitcast<f32>(morphBuf[p+3u]))*w;
          ln+=vec3f(bitcast<f32>(morphBuf[p+4u]),bitcast<f32>(morphBuf[p+5u]),bitcast<f32>(morphBuf[p+6u]))*w;
        }
      }
    }
    ln=safeNorm(ln,vec3f(bv.nx,bv.ny,bv.nz));
  }
  var sm=mat4x4f(vec4f(0.0),vec4f(0.0),vec4f(0.0),vec4f(0.0));
  var ws=0.0;
  let mj=max(u_csr.skinInfo.w,1u)-1u;
  if(u_csr.skinInfo.x!=0u){
    let sStart=skinBuf[lv];
    let sEnd=skinBuf[lv+1u];
    let sData=u_csr.skinInfo.z;
    for(var k=sStart;k<sEnd;k=k+1u){
      let p=sData+k*2u;
      let j=min(skinBuf[p],mj);
      let w=bitcast<f32>(skinBuf[p+1u]);
      if(w>0.0){sm=sm+curJoints[j]*w;ws=ws+w;}
    }
  }else{
    let sb=(u_csr.skinInfo.y+lv)*6u;
    let j01=skinBuf[sb];let j23=skinBuf[sb+1u];
    let w0=bitcast<f32>(skinBuf[sb+2u]);let w1=bitcast<f32>(skinBuf[sb+3u]);
    let w2=bitcast<f32>(skinBuf[sb+4u]);let w3=bitcast<f32>(skinBuf[sb+5u]);
    ws=w0+w1+w2+w3;
    if(ws>1e-5){
      sm=curJoints[min(j01&65535u,mj)]*w0+curJoints[min(j01>>16u,mj)]*w1+curJoints[min(j23&65535u,mj)]*w2+curJoints[min(j23>>16u,mj)]*w3;
    }
  }
  if(ws>1e-5){
    let iw=1.0/ws;
    sm=mat4x4f(sm[0]*iw,sm[1]*iw,sm[2]*iw,sm[3]*iw);
  }else{
    sm=mat4x4f(vec4f(1.0,0.0,0.0,0.0),vec4f(0.0,1.0,0.0,0.0),vec4f(0.0,0.0,1.0,0.0),vec4f(0.0,0.0,0.0,1.0));
  }
  let cp=(sm*vec4f(lp,1.0)).xyz;
  let c0=cross(sm[1].xyz,sm[2].xyz);let c1=cross(sm[2].xyz,sm[0].xyz);let c2=cross(sm[0].xyz,sm[1].xyz);
  let detSign=select(1.0,-1.0,dot(sm[0].xyz,c0)<0.0);
  let cn=safeNorm((c0*ln.x+c1*ln.y+c2*ln.z)*detSign,ln);
  let tv0=(sm*vec4f(rt.xyz,0.0)).xyz;
  let tv1=tv0-cn*dot(tv0,cn);
  let hasTan=dot(rt.xyz,rt.xyz)>1e-4&&dot(tv1,tv1)>1e-8;
  let ct=select(vec4f(0.0),vec4f(tv1*inverseSqrt(max(dot(tv1,tv1),1e-12)),select(1.0,-1.0,rt.w<0.0)*detSign),hasTan);
  outVerts[u_csr.counts.w+lv]=SkinnedOut(vec4f(cp,1.0),vec4f(cn,0.0),ct);
}