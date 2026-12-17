override G4_STUDIO:bool=true;override G4_SKY:bool=true;override G4_BOXES:bool=true;override G4_HDRI:bool=true;override G4_CLOUDS:bool=true;override G4_FOG:bool=true;override G4_SHADOW:bool=true;override G4_LAMPS:bool=true;override G4_MANY_LAMPS:bool=true;override G4_LAMP_SHADOWS:bool=true;override G4_VIEWS:bool=true;override G4_ANISO:bool=true;override G4_COAT:bool=true;override G4_SSS:bool=true;override G4_PICTURES:bool=true;override G4_TRIPLANAR:bool=true;override G4_KHR_EXT:bool=true;override G4_DDGI:bool=false;override G4_CLIP:bool=false;override G4_LIGHTMAP:bool=false;override G4_LIGHT_EXT:bool=false;
const PI:f32=3.14159265;const INV_PI:f32=0.31830989;const TWO_PI:f32=6.28318531;
struct PointLightGpu{posRange:vec4f,colorPower:vec4f,dirCos:vec4f,spotExtra:vec4f};
struct FrameUniforms{viewProj:mat4x4f,invViewProj:mat4x4f,shadowViewProj:mat4x4f,camPosTime:vec4f,camRightNear:vec4f,camUpFar:vec4f,camFwdFov:vec4f,viewport:vec4f,sunDirPower:vec4f,sunColorAmb:vec4f,skyZenith:vec4f,skyHorizon:vec4f,groundFog:vec4f,waterWind:vec4f,renderParams:vec4f,modeParams:vec4u,studioBox0Pos:vec4f,studioBox0Col:vec4f,studioBox1Pos:vec4f,studioBox1Col:vec4f,studioBox2Pos:vec4f,studioBox2Col:vec4f,shadowParams:vec4f,lights:array<PointLightGpu,8>,shadowViewProj0:mat4x4f,shadowViewProj1:mat4x4f,shadowCascade:vec4f,ssaoParams:vec4f,prevViewProj:mat4x4f,hdriParams:vec4f,postParams:vec4f,timeInfo:vec4f,clipMeta:vec4u,clipPlanes:array<vec4f,6>};
fn safeNormalize(v:vec3f,fb:vec3f)->vec3f{let d=dot(v,v);return select(fb,v*inverseSqrt(d),d>1e-30);}
struct RenderInstanceGpu{m0:vec4f,m1:vec4f,m2:vec4f,ids:vec4u};
struct MaterialGpu{baseColorRough:vec4f,metalClearcoat:vec4f,emissiveStrength:vec4f,texMapping:vec4f,wearCavity:vec4f,wearColorAniso:vec4f,anisoParams:vec4f,optics:vec4f,absorptionSss:vec4f,windFlags:vec4f};
struct VertexIn{@location(0)position:vec3f,@location(1)normal:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f};
fn rzLin(d:f32,n:f32,fa:f32)->f32{return(fa*n)/max(n+d*(fa-n),1e-6);}
fn recN(xy:vec2f)->vec3f{let n=xy*2.0-1.0;return vec3f(n,sqrt(max(1.0-dot(n,n),0.0025)));}
fn pidC(id:u32)->vec3f{if(id==0u){return vec3f(0.04,0.05,0.07);}let s=(id*2654435761u+17u)*747796405u+2891336453u;let w=((s>>((s>>28u)+4u))^s)*277803737u;let h=(w>>22u)^w;return 0.18+0.82*vec3f(f32(h&255u),f32((h>>8u)&255u),f32((h>>16u)&255u))/255.0;}
fn evalAov(a:u32,al:vec3f,N:vec3f,rg:f32,cv:f32,ao:f32,cz:f32,pid:u32,f:FrameUniforms)->vec4f{
var c=pidC(pid);if(a==1u){c=al;}else if(a==2u){c=N*0.5+0.5;}else if(a==3u){c=vec3f(rg);}
else if(a==4u){c=mix(mix(vec3f(0.18,0.2,0.24),vec3f(1.0,0.62,0.14),clamp(cv*2.2,0.0,1.0)),vec3f(0.12,0.48,0.95),clamp(-cv*2.2,0.0,1.0));}
else if(a==5u){c=vec3f(ao);}else if(a==6u){c=vec3f(clamp(1.0-log2(1.0+rzLin(cz,f.camRightNear.w,f.camUpFar.w)*0.18)*0.14,0.0,1.0));}else if(a==10u){c=vec3f(0.5,0.5,0.0);}return vec4f(c,1.0);}
fn hdriUv(d:vec3f,rot:f32)->vec2f{let s=safeNormalize(d,vec3f(0.0,1.0,0.0));return vec2f(fract((atan2(s.z,s.x)+rot)*(1.0/TWO_PI)+0.5),acos(clamp(s.y,-1.0,1.0))*INV_PI);}
fn h13(a:vec3f)->f32{var q=fract(a*0.1031);q+=dot(q,q.zyx+31.32);return fract((q.x+q.y)*q.z);}
fn vn2(p:vec2f)->f32{let i=floor(p);let f=p-i;let u=f*f*(3.0-2.0*f);return mix(mix(h13(i.xyx),h13((i+vec2f(1.0,0.0)).xyx),u.x),mix(h13((i+vec2f(0.0,1.0)).xyx),h13((i+vec2f(1.0,1.0)).xyx),u.x),u.y);}
const R2=mat2x2f(0.8,-0.6,0.6,0.8);
fn fbm3c(a:vec2f)->f32{var p=a;var s=vn2(p)*0.54;p=R2*p*2.07+vec2f(13.7,9.2);s+=vn2(p)*0.29;p=R2*p*2.11+vec2f(7.3,19.1);return s+vn2(p)*0.17;}
fn evalStudio(d:vec3f,f:FrameUniforms,cards:bool)->vec3f{let y=clamp(d.y,-1.0,1.0);var c=mix(vec3f(0.045,0.052,0.068),vec3f(0.018,0.022,0.03),pow(max(y,0.0),0.55));c=mix(c,vec3f(0.014,0.016,0.021),smoothstep(0.04,-0.35,y))+vec3f(0.028,0.034,0.046)*pow(max(1.0-abs(y-0.06)*2.1,0.0),3.0);if((f.modeParams.w&(1u<<23u))!=0u){c=f.skyZenith.rgb;}if(G4_BOXES&&cards){var sP=array<vec4f,3>(f.studioBox0Pos,f.studioBox1Pos,f.studioBox2Pos);var sC=array<vec4f,3>(f.studioBox0Col,f.studioBox1Col,f.studioBox2Col);for(var i=0u;i<3u;i++){let bd=safeNormalize(sP[i].xyz,vec3f(0.0,1.0,0.0));let pw=sP[i].w;if(pw<=0.001){continue;}let bx=normalize(cross(select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(bd.y)>0.94),bd));let by=cross(bd,bx);let ca=dot(d,bd);if(ca>0.05){let pr=d/ca-bd;let px=dot(pr,bx);let py=dot(pr,by);let hw=max(sC[i].w,0.08);let hh=hw*0.55;let re=smoothstep(0.06,-0.02,max(abs(px)-hw,abs(py)-hh));c+=sC[i].rgb*(pw*0.85*re*(1.0-0.25*clamp(length(vec2f(px/hw,py/hh)),0.0,1.0)));}}}return c;}
fn evalAtmo(d:vec3f,sd:vec3f,f:FrameUniforms)->vec3f{let ct=clamp(dot(d,sd),-1.0,1.0);let h=1.0-max(d.y,0.0);let h2=h*h;let h4=h2*h2;let su=ct*0.5+0.5;var sk=mix(f.skyZenith.rgb,f.skyHorizon.rgb,h2*h*(0.76+0.24*h))+f.sunColorAmb.rgb*(0.55*smoothstep(0.42,-0.05,clamp(sd.y,-0.2,1.0))*h4*h2*su*su*su+0.14*h4);let idn=inverseSqrt(max(1.6084-1.56*ct,0.008));sk+=f.sunColorAmb.rgb*((0.03116254*idn*idn*idn)*select(0.055,0.015,f.modeParams.x==3u)*max(f.sunDirPower.w*0.32,0.25));if(d.y<0.0){sk=mix(sk,f.groundFog.rgb*max(f.sunColorAmb.w,0.2),smoothstep(0.0,-0.35,d.y));}return max(sk,vec3f(0.0));}
fn evalAtmosphereBase(d:vec3f,f:FrameUniforms)->vec3f{return evalAtmo(d,safeNormalize(f.sunDirPower.xyz,vec3f(0.4,0.5,0.7)),f);}
fn evalSkyRadiance(di:vec3f,f:FrameUniforms,cl:bool)->vec3f{let d=safeNormalize(di,vec3f(0.0,1.0,0.0));if((!G4_SKY||(G4_STUDIO&&f.modeParams.x==5u))){return evalStudio(d,f,cl);}let sd=safeNormalize(f.sunDirPower.xyz,vec3f(0.4,0.5,0.7));var c=evalAtmo(d,sd,f);let ct=clamp(dot(d,sd),-1.0,1.0);
if(cl){if(f.modeParams.x==3u){if(d.y>0.01){let h=h13(floor(d*260.0));if(h>0.9965){c+=mix(vec3f(0.75,0.85,1.0),vec3f(1.0,0.92,0.8),fract(h*97.0))*(pow((h-0.9965)/0.0035,2.0)*2.6*(0.65+0.35*sin(f.camPosTime.w*2.5+h*400.0))*smoothstep(0.02,0.22,d.y));}}c+=vec3f(0.78,0.86,1.0)*(smoothstep(0.9991,0.99965,ct)*4.5+pow(max(ct,0.0),48.0)*0.28);}
else{c+=f.sunColorAmb.rgb*(smoothstep(0.99935,0.99982,ct)*28.0+pow(max(ct,0.0),220.0)*2.2)*max(f.sunDirPower.w*0.35,0.4);}
let cv=f.skyZenith.w;if(G4_CLOUDS&&cv>0.01&&d.y>0.015){let uv=d.xz/(d.y+0.13)*0.44+f.waterWind.zw*(f.camPosTime.w*0.014*max(f.waterWind.y*0.12,0.25));let bn=fbm3c(uv);let th=mix(0.66,0.34,cv);let dn=smoothstep(th,th+0.28,bn*0.78+vn2(uv*4.2+vec2f(bn*1.1,-bn*0.8))*0.22);
if(dn>0.005){let uL=uv+sd.xz*0.14;let lt=exp(-smoothstep(th,th+0.32,vn2(uL)*0.62+vn2(uL*2.15+vec2f(9.1,4.7))*0.38)*2.4);let st=smoothstep(0.55,0.88,cv);let bC=mix(mix(f.skyZenith.rgb*0.55,f.skyHorizon.rgb*0.72,0.5),vec3f(0.09,0.115,0.145),st*0.65);let tC=f.sunColorAmb.rgb*(max(f.sunDirPower.w*0.34,0.16)*(0.3+0.95*lt+pow(max(ct,0.0),6.0)*1.45*(1.0-dn*0.42)));c=mix(c,mix(bC*(0.42+0.58*lt),bC*0.55+tC,mix(0.65,0.32,st)+0.35*lt),dn*smoothstep(0.015,0.19,d.y)*mix(0.86,0.94,st));}}}return c;}
fn skyMirror(R:vec3f,rg:f32,blur:f32,f:FrameUniforms)->vec3f{var dim=vec3f(0.16,0.18,0.22);if(!(!G4_SKY||(G4_STUDIO&&f.modeParams.x==5u))){dim=evalAtmosphereBase(vec3f(R.x*0.4,max(R.y*0.4+0.25,0.05),R.z*0.4),f);}
if(rg>=0.72){return dim;}let crisp=select(evalAtmosphereBase(R,f),evalStudio(R,f,rg<0.36),(!G4_SKY||(G4_STUDIO&&f.modeParams.x==5u)));return mix(crisp,dim,blur);}
fn applyAerialFog(c:vec3f,wp:vec3f,f:FrameUniforms)->vec3f{if(!G4_FOG||f.modeParams.x==5u||f.skyHorizon.w<=1e-5){return c;}let tf=wp-f.camPosTime.xyz;let ds=length(tf);let rd=tf/max(ds,1e-4);let hf=exp(-max(wp.y-f.waterWind.x,0.0)*max(f.groundFog.w,0.002));return mix(c,evalSkyRadiance(vec3f(rd.x,max(rd.y,0.005),rd.z),f,false),clamp(1.0-exp(-ds*f.skyHorizon.w*(0.35+0.65*hf)),0.0,0.96));}
fn fSch(c:f32,F:vec3f)->vec3f{let x=clamp(1.0-c,0.0,1.0);let x2=x*x;return F+(vec3f(1.0)-F)*(x2*x2*x);}
fn gSqrt(x:f32,a2:f32)->f32{return sqrt(x*x*(1.0-a2)+a2);}
fn dGgx(nh:f32,a:f32)->f32{let k=a/max(1.0-nh*nh+(nh*a)*(nh*a),1e-8);return k*k*INV_PI;}
fn vGgx(nv:f32,nl:f32,a:f32)->f32{let a2=a*a;return 0.5/max(nl*gSqrt(nv,a2)+nv*gSqrt(nl,a2),1e-5);}
fn envBrdfAB(r:f32,nv:f32)->vec2f{let a=r*r;let a2=a*a;let t=a/(nv+a);let x=1.0-nv;let x2=x*x;let E=clamp(1.0-(a2*(0.4*nv+0.2*a)+2.0*t*(1.0-t)*(0.1+a))/(1.0+0.5*a),0.05,1.0);let B=min((x2*x2*x+2.6*a*x2*x)/(1.0+80.0*a2+5.0*t*r),E);return vec2f(E-B,B);}
fn specE(F0:vec3f,ab:vec2f)->vec3f{return clamp((F0*ab.x+vec3f(ab.y))*(vec3f(1.0)+F0*(1.0/max(ab.x+ab.y,0.05)-1.0)),vec3f(0.0),vec3f(1.0));}
fn boxL(L0:vec3f,R:vec3f,aw:f32)->vec3f{let c=dot(L0,R)*R-L0;return safeNormalize(L0+c*clamp(aw/max(length(c),1e-4),0.0,1.0),L0);}
fn boxSp(nh:f32,nv:f32,nl:f32,a:f32,fl:f32)->f32{return dGgx(nh,a)*(PI*a*a)*clamp(4.0*nv*nl*vGgx(nv,nl,a),0.0,1.0)*fl;}
fn evalSens(opd:f32,sh:vec3f)->vec3f{let ph=TWO_PI*opd*1e-9;let p2=ph*ph;var x=vec3f(0.84667,1.00022,1.0011)*cos(vec3f(1.681e6,1.795e6,2.208e6)*ph+sh)*exp(-p2*vec3f(4.328e9,9.305e9,6.612e9));x.x+=0.15386*cos(2.24e6*ph+sh.x)*exp(-4.528e9*p2);return mat3x3f(3.2405,-0.9693,0.0556,-1.5371,1.876,-0.204,-0.4985,0.0416,1.0572)*x;}
fn evalIrid(n1:f32,n2:f32,c1:f32,th:f32,f0:vec3f)->vec3f{let o=vec3f(1.0);let z=vec3f(0.0);let i2=mix(n1,n2,smoothstep(0.0,0.03,th));let c2s=1.0-(n1/i2)*(n1/i2)*(1.0-c1*c1);if(c2s<0.0){return o;}let c2=sqrt(c2s);let r0=(i2-n1)/(i2+n1);let r12=fSch(c1,vec3f(r0*r0)).x;let t1=1.0-r12;let sf=sqrt(clamp(f0,z,vec3f(0.9999)));let bI=(o+sf)/max(o-sf,vec3f(1e-4));let v2=vec3f(i2);let r1=(bI-v2)/(bI+v2);let r23=fSch(c2,r1*r1);let ph=vec3f(PI-select(0.0,PI,i2<n1))+select(z,vec3f(PI),bI<v2);let op=2.0*i2*th*c2;let r3=clamp(r12*r23,vec3f(1e-5),vec3f(0.9999));let q=sqrt(r3);let rS=t1*t1*r23/(o-r3);let cm=(rS-vec3f(t1))*q;return max(vec3f(r12)+rS+cm*2.0*evalSens(op,ph)+cm*q*2.0*evalSens(2.0*op,2.0*ph),z);}
fn dCh(r:f32,nh:f32)->f32{let a=max(r*r,0.0049);let ir=1.0/a;return(2.0+ir)*pow(max(1.0-nh*nh,0.0078125),ir*0.5)/TWO_PI;}
fn vSh(nv:f32,nl:f32)->f32{return 1.0/max(4.0*(nl+nv-nl*nv),1e-4);}
fn eSh(x:f32,r:f32)->f32{return clamp(0.157*r+(0.92-0.5*r)*pow(1.0-clamp(x,0.0,1.0),2.5+2.5*(1.0-r)),0.0,1.0);}
fn dAn(th:f32,bh:f32,nh:f32,ax:f32,ay:f32)->f32{let a2=ax*ay;let v=vec3f(ay*th,ax*bh,a2*nh);let w2=a2/max(dot(v,v),1e-7);return a2*w2*w2*INV_PI;}
fn vAn(tv:f32,bv:f32,nv:f32,tl:f32,bl:f32,nl:f32,ax:f32,ay:f32)->f32{return 0.5/max(nl*length(vec3f(ax*tv,ay*bv,nv))+nv*length(vec3f(ax*tl,ay*bl,nl)),1e-5);}
fn agx(ci:vec3f)->vec3f{let c=max(ci,vec3f(0.0));var v=vec3f(dot(vec3f(0.84248,0.07843,0.07922),c),dot(vec3f(0.04233,0.87847,0.07917),c),dot(vec3f(0.04238,0.07843,0.87914),c));
v=(clamp(log2(max(v,vec3f(1e-6))),vec3f(-12.47393),vec3f(4.026069))+12.47393)/16.5;let v2=v*v;let v4=v2*v2;v=15.5*v4*v2-40.14*v4*v+31.96*v4-6.868*v2*v+0.4298*v2+0.1191*v-0.00232;
return clamp(vec3f(dot(vec3f(1.19688,-0.09802,-0.09903),v),dot(vec3f(-0.0529,1.1519,-0.09896),v),dot(vec3f(-0.05297,-0.09804,1.15107),v)),vec3f(0.0),vec3f(1.0));}
fn ign(p:vec2f)->f32{return fract(52.982919*fract(dot(p,vec2f(0.06711056,0.00583715))));}
fn triDither(fc:vec2f)->f32{return(ign(fc)+ign(fc+vec2f(17.0,31.0))-1.0)*(0.5/255.0);}
fn linToSrgb(c:vec3f)->vec3f{let x=clamp(c,vec3f(0.0),vec3f(1.0));return select(1.055*pow(max(x,vec3f(1e-6)),vec3f(1.0/2.4))-0.055,x*12.92,x<=vec3f(0.0031308));}
fn pbrNeutral(ci:vec3f)->vec3f{var c=max(ci,vec3f(0.0));let x=min(c.r,min(c.g,c.b));c-=vec3f(select(0.04,x-6.25*x*x,x<0.08));let pk=max(c.r,max(c.g,c.b));if(pk<0.76){return clamp(c,vec3f(0.0),vec3f(1.0));}let np=1.0-0.0576/(pk-0.52);c*=np/pk;return clamp(mix(c,vec3f(np),1.0-1.0/(0.15*(pk-np)+1.0)),vec3f(0.0),vec3f(1.0));}
fn tonemap(c:vec3f,tm:u32,fc:vec2f)->vec3f{let h=(u_frame.modeParams.w&(1u<<22u))!=0u;var m=c;if(tm==0u){m=agx(c);}else{if(tm==1u){m=pbrNeutral(c);}else if(h){return max(c,vec3f(0.0));}if(!h){m=linToSrgb(m);}}return clamp(m+vec3f(triDither(fc)),vec3f(0.0),vec3f(1.0));}
fn directTm(c:vec3f,fc:vec2f,iv:vec2f,ex:f32,vg:f32,tm:u32)->vec3f{let v=fc*iv*2.0-1.0;return tonemap(c*max(ex,0.05)*clamp(1.0-dot(v,v)*vg,0.72,1.0),tm,fc);}
fn xPos(i:RenderInstanceGpu,p:vec3f)->vec3f{let q=vec4f(p,1.0);return vec3f(dot(i.m0,q),dot(i.m1,q),dot(i.m2,q));}
fn xNrm(i:RenderInstanceGpu,n:vec3f)->vec3f{let r0=i.m0.xyz;let r1=i.m1.xyz;let r2=i.m2.xyz;let c0=cross(r1,r2);let c1=cross(r2,r0);let c2=cross(r0,r1);return safeNormalize(vec3f(dot(c0,n),dot(c1,n),dot(c2,n))*select(1.0,-1.0,dot(r0,c0)<0.0),vec3f(0.0,1.0,0.0));}
fn xTan(i:RenderInstanceGpu,t:vec4f)->vec4f{let w=vec3f(dot(i.m0.xyz,t.xyz),dot(i.m1.xyz,t.xyz),dot(i.m2.xyz,t.xyz));let l=dot(w,w);let ds=select(1.0,-1.0,dot(i.m0.xyz,cross(i.m1.xyz,i.m2.xyz))<0.0);return vec4f(select(vec3f(0.0),w*inverseSqrt(l),l>1e-8),t.w*ds);}
fn wSway(p:vec3f,wf:f32,am:f32,fq:f32,sd:f32,f:FrameUniforms)->vec3f{let w=wf*am;if(w<=1e-5){return p;}let t=f.camPosTime.w*max(fq,0.4)*(0.65+0.055*f.waterWind.y);let d=safeNormalize(vec3f(f.waterWind.z,0.0,f.waterWind.w),vec3f(0.85,0.0,0.52));let sp=dot(p.xz,d.xz)*0.22+sd*TWO_PI;let g=sin(t*1.15+sp)*0.65+sin(t*2.45+sp*1.9+p.y*0.5)*0.35;let m=clamp(f.waterWind.y*0.11,0.15,2.5);let dp=(d*(g+0.22)+vec3f(-d.z,0.0,d.x)*(sin(t*5.7+p.x*2.3+p.z*1.7+sd*13.0)*0.18))*(w*m);return p+vec3f(dp.x,-abs(g)*w*0.12*m,dp.z);}struct DdgiCascadeDesc{anchorSpacing:vec4f,countsReloc:vec4f,scrollFlags:vec4i,biasHystMaxD:vec4f};struct DdgiCascadeUniform{cascades:array<DdgiCascadeDesc,2>,globalParams:vec4f};@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;@group(0)@binding(1)var<storage,read>materials:array<MaterialGpu>;@group(0)@binding(2)var albedoTex:texture_2d_array<f32>;@group(0)@binding(3)var normalTex:texture_2d_array<f32>;@group(0)@binding(4)var ormTex:texture_2d_array<f32>;@group(0)@binding(5)var texSampler:sampler;@group(0)@binding(6)var shadowMap:texture_depth_2d_array;@group(0)@binding(7)var shadowSampler:sampler_comparison;@group(0)@binding(8)var<storage,read>clusterLights:array<PointLightGpu>;@group(0)@binding(9)var<storage,read>clusterGrid:array<vec2u>;@group(0)@binding(10)var<storage,read>clusterIndices:array<u32>;@group(0)@binding(11)var hdriEnvTex:texture_2d<f32>;@group(0)@binding(12)var hdriIrrTex:texture_2d<f32>;@group(0)@binding(13)var hdriSampler:sampler;@group(0)@binding(14)var extAlbedoTex:texture_2d_array<f32>;@group(0)@binding(15)var extNormalTex:texture_2d_array<f32>;@group(0)@binding(16)var extOrmTex:texture_2d_array<f32>;@group(0)@binding(17)var<storage,read>matExt:array<vec4f>;@group(0)@binding(18)var<uniform>localShadowMats:array<mat4x4f,12>;@group(0)@binding(19)var localShadowMap:texture_depth_2d_array;@group(0)@binding(23)var ddgiIrrArray:texture_2d_array<f32>;@group(0)@binding(24)var ddgiDistStateArray:texture_2d_array<f32>;@group(0)@binding(25)var<uniform>u_ddgi:DdgiCascadeUniform;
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
struct DomSlot{viewProj:mat4x4f,layerDepths:vec4f,params:vec4f};
struct DomAtlasUniforms{slots:array<DomSlot,4>,lightIds:vec4i};
@group(1)@binding(0)var<uniform>u_strand:StrandUniforms;
@group(1)@binding(1)var<storage,read>curPts:array<f32>;
@group(1)@binding(2)var<storage,read>segments:array<vec4u>;
@group(1)@binding(3)var<uniform>u_dom:DomAtlasUniforms;
@group(1)@binding(4)var domOpacityTex:texture_2d_array<f32>;
@group(1)@binding(5)var domDepthTex:texture_2d_array<f32>;
@group(1)@binding(6)var domSampler:sampler;
@group(1)@binding(7)var<storage,read>pigmentBuf:array<vec4f>;
fn readCurCv(idx:u32,stride:u32,defR:f32)->vec4f{
  let b=idx*stride;
  let p=vec3f(curPts[b],curPts[b+1u],curPts[b+2u]);
  let r=select(defR,curPts[b+3u],stride>=4u);
  return vec4f(p,max(r,1e-5));
}
fn strandLogI0(xIn:f32)->f32{
  let x=abs(xIn);
  if(x<=3.75){
    let t=(x*(1.0/3.75))*(x*(1.0/3.75));
    let i0=1.0+t*(3.5156229+t*(3.0899424+t*(1.2067492+t*(0.2659732+t*(0.0360768+t*0.0045813)))));
    return log(max(i0,1.0));
  }
  let t=3.75/x;
  let sc=(0.39894228+t*(0.01328592+t*(0.00225319+t*(-0.00157565+t*(0.00916281+t*(-0.02057706+t*(0.02635537+t*(-0.01647633+t*0.00392377))))))))*inverseSqrt(x);
  return x+log(max(sc,1e-30));
}
fn strandM(vIn:f32,sinTi:f32,cosTi:f32,sinTo:f32,cosTo:f32)->f32{
  let v=max(vIn,1e-4);let invV=1.0/v;
  let a=(cosTi*cosTo)*invV;let b=(sinTi*sinTo)*invV;
  let logN=-invV-log(v)-log(max(1.0-exp(-2.0*invV),1e-12));
  let ex=strandLogI0(a)-b+logN;
  return select(exp(min(ex,40.0)),0.0,ex<-60.0);
}
fn strandTrimLog(xIn:f32,sIn:f32)->f32{
  let s=max(sIn,1e-3);
  let x=xIn-TWO_PI*round(xIn*(1.0/TWO_PI));
  let e=exp(-abs(x)/s);
  let pdf=e/(s*(1.0+e)*(1.0+e));
  let cdfPi=1.0/(1.0+exp(-PI/s));
  return pdf/max(2.0*cdfPi-1.0,1e-6);
}
fn strandFresnel(cosI:f32,eta:f32)->f32{
  let c=clamp(abs(cosI),0.0,1.0);
  let s2t=max(0.0,1.0-c*c)/(eta*eta);
  if(s2t>=1.0){return 1.0;}
  let ct=sqrt(max(0.0,1.0-s2t));
  let rs=(c-eta*ct)/max(c+eta*ct,1e-6);
  let rp=(eta*c-ct)/max(eta*c+ct,1e-6);
  return clamp(0.5*(rs*rs+rp*rp),0.0,1.0);
}
fn evalStrandBsdf(L:vec3f,V:vec3f,T:vec3f,sigmaA:vec3f,bm:f32,bn:f32,alphaRad:f32,ior:f32)->vec3f{
  let sinTi=clamp(dot(T,L),-0.99999,0.99999);let cosTi=sqrt(max(1.0-sinTi*sinTi,1e-10));
  let sinTo=clamp(dot(T,V),-0.99999,0.99999);let cosTo=sqrt(max(1.0-sinTo*sinTo,1e-10));
  let thO=asin(sinTo);
  let lp=L-T*sinTi;let vp=V-T*sinTo;
  let ll=length(lp);let vl=length(vp);
  var phi=0.0;
  if(ll>1e-5&&vl>1e-5){
    let cp=clamp(dot(lp,vp)/(ll*vl),-1.0,1.0);
    let sp=clamp(dot(cross(vp,lp),T)/(ll*vl),-1.0,1.0);
    phi=atan2(sp,cp);
  }
  let bm2=bm*bm;let bm4=bm2*bm2;let bm20=bm4*bm4*bm4*bm4*bm4;
  let v0=(0.726*bm+0.812*bm2+3.7*bm20)*(0.726*bm+0.812*bm2+3.7*bm20);
  let bn2=bn*bn;let bn4=bn2*bn2;let bn22=bn4*bn4*bn4*bn4*bn4*bn2;
  let sA=0.62665707*(0.265*bn+1.194*bn2+5.372*bn22);
  let to0=clamp(thO+2.0*alphaRad,-1.569,1.569);
  let to1=clamp(thO-alphaRad,-1.569,1.569);
  let to2=clamp(thO-4.0*alphaRad,-1.569,1.569);
  let m0=strandM(v0,sinTi,cosTi,sin(to0),cos(to0));
  let m1=strandM(0.25*v0,sinTi,cosTi,sin(to1),cos(to1));
  let m2=strandM(4.0*v0,sinTi,cosTi,sin(to2),cos(to2));
  let etaP=sqrt(max(ior*ior-sinTo*sinTo,1e-4))/max(cosTo,1e-4);
  let cosTt=sqrt(max(1.0-(sinTo*sinTo)/(ior*ior),0.01));
  var hs=array<f32,4>(-0.86113631,-0.33998104,0.33998104,0.86113631);
  var ws=array<f32,4>(0.17392742,0.32607258,0.32607258,0.17392742);
  var acc=vec3f(0.0);
  for(var q=0u;q<4u;q=q+1u){
    let h=hs[q];let wq=ws[q];
    let gi=asin(h);let cgi=sqrt(max(1.0-h*h,1e-6));
    let sgt=clamp(h/max(etaP,1.001),-0.99999,0.99999);
    let gt=asin(sgt);let cgt=sqrt(max(1.0-sgt*sgt,1e-6));
    let f=strandFresnel(cosTo*cgi,ior);
    let Tatt=exp(-sigmaA*(2.0*cgt/cosTt));
    let omf2=(1.0-f)*(1.0-f);
    let n0=strandTrimLog(phi+2.0*gi,sA)*m0*wq;
    let n1=strandTrimLog(phi-(2.0*gt-2.0*gi+PI),sA)*m1*wq;
    let n2=strandTrimLog(phi-(4.0*gt-2.0*gi+TWO_PI),sA)*m2*wq;
    acc+=vec3f(f*n0)+Tatt*(omf2*n1)+Tatt*Tatt*(omf2*f*n2);
  }
  return acc;
}
fn evalLocalDomSlotTau(slot:i32,wp:vec3f,N:vec3f)->f32{
  let s=u_dom.slots[slot];
  if(s.params.w<0.5){return 0.0;}
  let p=s.viewProj*vec4f(wp+N*s.params.y,1.0);
  if(p.w<=1e-6){return 0.0;}
  let ndc=p.xyz/p.w;
  let uv=vec2f(ndc.x*0.5+0.5,0.5-ndc.y*0.5);
  if(uv.x<=0.002||uv.x>=0.998||uv.y<=0.002||uv.y>=0.998||ndc.z<=0.0||ndc.z>=1.0){return 0.0;}
  let dims=vec2i(textureDimensions(domDepthTex));
  let px=clamp(vec2i(uv*vec2f(dims)),vec2i(0),max(dims-vec2i(1),vec2i(0)));
  let z0=textureLoad(domDepthTex,px,slot,0).r;
  if(z0>=0.9999||ndc.z<=z0){return 0.0;}
  let slabs=textureSampleLevel(domOpacityTex,domSampler,clamp(uv,vec2f(0.001),vec2f(0.999)),slot,0.0);
  let dz=ndc.z-z0;
  let ld=s.layerDepths;
  let f0=clamp(dz/max(ld.x,1e-5),0.0,1.0);
  let f1=clamp((dz-ld.x)/max(ld.y-ld.x,1e-5),0.0,1.0);
  let f2=clamp((dz-ld.y)/max(ld.z-ld.y,1e-5),0.0,1.0);
  let f3=clamp((dz-ld.z)/max(ld.w-ld.z,1e-5),0.0,1.0);
  return max(slabs.x*f0+slabs.y*f1+slabs.z*f2+slabs.w*f3,0.0)*s.params.x;
}
fn findLocalDomSlot(lightIdx:i32)->i32{
  if(lightIdx<0){return select(-1,0,u_dom.lightIds.x==-1&&u_dom.slots[0].params.w>=0.5);}
  if(u_dom.lightIds.y==lightIdx){return 1;}
  if(u_dom.lightIds.z==lightIdx){return 2;}
  if(u_dom.lightIds.w==lightIdx){return 3;}
  return -1;
}
fn evalLocalDomTau(wp:vec3f,N:vec3f)->f32{return evalLocalDomSlotTau(0,wp,N);}
fn evalLocalLightVis(lightIdx:i32,wp:vec3f,N:vec3f)->f32{
  let sl=findLocalDomSlot(lightIdx);
  if(sl<0){return 1.0;}
  return exp(-evalLocalDomSlotTau(sl,wp,N));
}
struct StrandVsOut{
  @builtin(position)clip:vec4f,
  @location(0)worldPos:vec3f,
  @location(1)tangent:vec3f,
  @location(2)cylNorm:vec3f,
  @location(3)uvCov:vec4f, // x=u[-1..1], y=v[0..1], z=coverage, w=strandSeed
  @location(4)@interpolate(flat)strandId:u32,
  @location(5)pigment:vec4f, // rgb=cvColor linear tint, w=melanin(<0 unset, >=0 override)
  @location(6)pigMeta:vec2f, // x=redness, y=cvAlpha
};
fn strandHash(v:u32)->u32{
  var x=v*747796405u+2891336453u;
  x=((x>>((x>>28u)+4u))^x)*277803737u;
  return (x>>22u)^x;
}
fn strandIgn(p:vec2f,f:u32,sid:u32)->f32{
  let h=strandHash(sid);
  let o=vec2f(f32(h&63u)*5.588238,f32((h>>6u)&63u)*1.718281);
  let sOff=f32((h>>12u)&65535u)*(1.0/65536.0);
  let base=fract(52.9829189*fract(dot(p+o,vec2f(0.06711056,0.00583715)))+sOff);
  return fract(base+f32(f&255u)*0.61803399);
}
fn strandEnv(d:vec3f,lod:f32)->vec3f{
  if(u_frame.hdriParams.w>0.25){return textureSampleLevel(hdriEnvTex,hdriSampler,hdriUv(d,u_frame.hdriParams.y),clamp(lod,0.0,u_frame.hdriParams.z)).rgb*u_frame.hdriParams.x;}
  return evalSkyRadiance(d,u_frame,false);
}
fn strandSunSh(wp:vec3f,N:vec3f)->f32{
  let st=u_frame.shadowParams.w;if(st<=0.001){return 1.0;}
  let p=vec4f(wp+N*u_frame.shadowParams.y,1.0);
  let c0=u_frame.shadowViewProj0*p;let s0=c0.xyz/max(c0.w,1e-6);let u0=vec2f(s0.x*0.5+0.5,0.5-s0.y*0.5);
  if(u0.x>0.01&&u0.x<0.99&&u0.y>0.01&&u0.y<0.99&&s0.z>0.0&&s0.z<1.0){
    return mix(1.0,textureSampleCompareLevel(shadowMap,shadowSampler,u0,0,clamp(s0.z-u_frame.shadowParams.z,0.0,1.0)),st);
  }
  let c1=u_frame.shadowViewProj1*p;let s1=c1.xyz/max(c1.w,1e-6);let u1=vec2f(s1.x*0.5+0.5,0.5-s1.y*0.5);
  let i1=u1.x>0.005&&u1.x<0.995&&u1.y>0.005&&u1.y<0.995&&s1.z>0.0&&s1.z<1.0;
  return select(1.0,mix(1.0,textureSampleCompareLevel(shadowMap,shadowSampler,clamp(u1,vec2f(0.001),vec2f(0.999)),1,clamp(s1.z-u_frame.shadowCascade.z,0.0,1.0)),st),i1);
}
@vertex fn vs_strand(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->StrandVsOut{
  let seg=segments[ii];
  let st=u_strand.flags.x;let defR=u_strand.radii.x;
  let c0=readCurCv(seg.x,st,defR);let c1=readCurCv(seg.y,st,defR);
  let w0=(u_strand.rootMat*vec4f(c0.xyz,1.0)).xyz;
  let w1=(u_strand.rootMat*vec4f(c1.xyz,1.0)).xyz;
  let T=safeNormalize(w1-w0,vec3f(0.0,1.0,0.0));
  let endB=vi==1u||vi==2u||vi==4u;
  let sideS=select(-1.0,1.0,vi==2u||vi==4u||vi==5u);
  let wp=select(w0,w1,endB);
  let r=select(c0.w,c1.w,endB);
  let vp=unpack2x16unorm(seg.z);
  let vParam=select(vp.x,vp.y,endB);
  let V=safeNormalize(u_frame.camPosTime.xyz-wp,vec3f(0.0,0.0,1.0));
  let side=safeNormalize(cross(V,T),safeNormalize(cross(vec3f(0.0,1.0,0.0),T),vec3f(1.0,0.0,0.0)));
  let cMid=u_frame.viewProj*vec4f(wp,1.0);
  let cEdg=u_frame.viewProj*vec4f(wp+side*r,1.0);
  let nMid=cMid.xy/max(abs(cMid.w),1e-5);
  let nEdg=cEdg.xy/max(abs(cEdg.w),1e-5);
  let trueW=length((nEdg-nMid)*u_frame.viewport.xy);
  let minW=max(u_strand.radii.z,2.0);
  let clampW=max(trueW,minW);
  let effR=r*(clampW/max(trueW,1e-4));
  let cov=clamp(trueW/clampW,0.002,1.0);
  let wpExp=wp+side*(sideS*effR);
  let cExp=u_frame.viewProj*vec4f(wpExp,1.0);
  let clipPos=select(cExp,vec4f((cExp.xy/cExp.w)*cMid.w,cMid.z,cMid.w),cMid.w>1e-5&&cExp.w>1e-5);
  let wpPhys=wp+side*(sideS*r);
  let front=safeNormalize(cross(T,side),V);
  let cylN=safeNormalize(side*sideS+front*0.65,V);
  let cvIdx=select(seg.x,seg.y,endB);
  let pf=u_strand.pigment.x;
  let pLen=arrayLength(&pigmentBuf);
  var strandKey=(seg.w+1u)^(u_strand.flags.w*2654435761u);
  var sid=f32(strandKey&1023u)*(1.0/1023.0);
  var melOut=-1.0;
  var redOut=u_strand.pigExtra.x;
  if((pf&7u)!=0u&&seg.w<u_strand.pigment.y&&seg.w<pLen){
    let sp=pigmentBuf[seg.w];
    if((pf&1u)!=0u){melOut=clamp(sp.x,0.0,1.0);}
    if((pf&2u)!=0u){redOut=clamp(sp.y,0.0,1.0);}
    if((pf&4u)!=0u){sid=clamp(sp.z,0.0,1.0);strandKey=bitcast<u32>(sp.w)^(u_strand.flags.w*2654435761u);}
  }
  var cvRgb=vec3f(1.0);
  var cvA=1.0;
  if((pf&8u)!=0u){
    let ci=u_strand.pigment.z+cvIdx;
    if(ci<pLen){let cc=pigmentBuf[ci];cvRgb=max(cc.rgb,vec3f(0.0));if((pf&32u)!=0u){cvA=clamp(cc.a,0.0,1.0);}}
  }
  if((pf&16u)!=0u){
    let mi=u_strand.pigment.w+(cvIdx>>2u);
    if(mi<pLen){melOut=clamp(pigmentBuf[mi][cvIdx&3u],0.0,1.0);}
  }
  return StrandVsOut(clipPos,wpPhys,T,cylN,vec4f(sideS,vParam,cov,sid),strandKey,vec4f(cvRgb,melOut),vec2f(redOut,cvA));
}
fn shadeStrand(i:StrandVsOut)->vec3f{
  let wp=i.worldPos;
  let T=safeNormalize(i.tangent,vec3f(0.0,1.0,0.0));
  let N=safeNormalize(i.cylNorm,vec3f(0.0,1.0,0.0));
  let V=safeNormalize(u_frame.camPosTime.xyz-wp,vec3f(0.0,0.0,1.0));
  let vVar=(i.uvCov.w-0.5)*2.0*u_strand.baseColor.w;
  let bn=clamp(u_strand.bsdfParams.y,0.05,1.0);
  let pf=u_strand.pigment.x;
  var baseSig=u_strand.absorption.rgb;
  let hasMel=i.pigment.w>=0.0;
  if(hasMel){
    let pm=clamp(i.pigment.w,0.0,1.0);
    let pr=clamp(i.pigMeta.x,0.0,1.0);
    baseSig=(pm*pm*8.0)*mix(vec3f(0.419,0.697,1.37),vec3f(0.187,0.4,1.05),pr);
  }
  if((pf&8u)!=0u){
    let c=clamp(i.pigment.rgb,vec3f(1e-4),vec3f(1.0));
    let bn2=bn*bn;let bn3=bn2*bn;let bn4=bn2*bn2;
    let dn=max(5.969-0.215*bn+2.532*bn2-10.73*bn3+5.574*bn4+0.245*bn4*bn,0.5);
    let k=log(c)/dn;
    let dyeSig=k*k;
    baseSig=select(dyeSig,baseSig+dyeSig,hasMel);
  }
  let sigA=max(baseSig*exp(vVar*1.5),vec3f(0.0));
  let bm=clamp(u_strand.bsdfParams.x+vVar*0.08,0.05,1.0);
  let tilt=u_strand.bsdfParams.z;
  let ior=max(u_strand.absorption.w,1.01);
  let dualK=clamp(u_strand.bsdfParams.w,0.0,1.0);
  let sd=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));
  let recSh=u_strand.flags.z!=0u;
  let shMap=select(1.0,strandSunSh(wp,N),recSh);
  let tau=select(0.0,evalLocalDomTau(wp,N),recSh);
  let visDom=exp(-tau);
  let sunIrr=u_frame.sunColorAmb.rgb*u_frame.sunDirPower.w;
  // Direct 3-lobe d'Eon/Chiang single scattering
  var col=evalStrandBsdf(sd,V,T,sigA,bm,bn,tilt,ior)*(sunIrr*(shMap*visDom));
  // Zinke (2008) dual scattering driven by 4-layer DOM optical depth tau
  if(dualK>0.001&&tau>0.001){
    let bodyAlb=clamp(exp(-sigA*1.35),vec3f(0.02),vec3f(0.95));
    let tf=exp(-vec3f(tau)*(vec3f(1.0)-bodyAlb));
    let msVis=max(tf-vec3f(visDom),vec3f(0.0));
    let sinTi=clamp(dot(T,sd),-1.0,1.0);let cosTi=sqrt(max(1.0-sinTi*sinTi,0.05));
    col+=msVis*(bodyAlb*bodyAlb)*(dualK*INV_PI*(0.35+0.65*cosTi))*sunIrr*shMap;
  }
  // Local point/spot/directional lights (direct uniform array <= 8 + clustered > 8)
  let tl=min(u_frame.modeParams.z,256u);
  if(tl<=8u){
    for(var li=0u;li<tl;li=li+1u){
      let lt=u_frame.lights[li];if(lt.spotExtra.w<0.5){continue;}
      var L:vec3f;var at=lt.colorPower.w;
      if(lt.spotExtra.w>1.5){L=safeNormalize(-lt.dirCos.xyz,vec3f(0.0,1.0,0.0));}
      else{
        let dl=lt.posRange.xyz-wp;let d2=dot(dl,dl);let rn=max(lt.posRange.w,0.25);
        if(d2>=rn*rn){continue;}
        L=dl*inverseSqrt(max(d2,1e-4));
        let rr=d2/(rn*rn);let wn=max(1.0-rr*rr,0.0);
        at=(at*wn*wn)/(d2+max(lt.spotExtra.y*lt.spotExtra.y,0.08));
        if(lt.dirCos.w>-1.5){at*=smoothstep(lt.dirCos.w,max(lt.spotExtra.x,lt.dirCos.w+0.001),dot(-L,safeNormalize(lt.dirCos.xyz,vec3f(0.0,-1.0,0.0))));}
      }
      if(recSh){at*=evalLocalLightVis(i32(li),wp,N);}
      if(at>1e-4){col+=evalStrandBsdf(L,V,T,sigA,bm,bn,tilt,ior)*(lt.colorPower.rgb*at);}
    }
  }else{
    let uv=clamp(i.clip.xy*u_frame.viewport.zw,vec2f(0.0),vec2f(0.999999));
    let zn=max(u_frame.camRightNear.w,0.01);let zf0=max(u_frame.camUpFar.w,zn+1.0);
    let lz=rzLin(i.clip.z,zn,zf0);let m0=clusterGrid[4608u];let m1=clusterGrid[4609u];
    let z0=bitcast<f32>(m0.x);let z1=bitcast<f32>(m0.y);let uM=z1>z0&&z0>=0.005;
    let zb=select(zn,z0,uM);let zf=select(zf0,z1,uM);
    let zs=select(31.0/log(max(zf/max(zb,0.01),1.001)),bitcast<f32>(m1.x),uM);
    if(!uM||m1.y!=0u||lz<=zf){
      let cz=select(min(1u+u32(max(log(max(lz/max(zb,0.01),1.0))*zs,0.0)),31u),0u,lz<zb);
      let cl=clusterGrid[min(u32(uv.x*16.0),15u)+min(u32(uv.y*9.0),8u)*16u+cz*144u];
      let cn=min(cl.y,64u);
      for(var ci=0u;ci<cn;ci=ci+1u){
        let lIdx=clusterIndices[cl.x+ci];
        let lt=clusterLights[lIdx];if(lt.spotExtra.w<0.5){continue;}
        var L:vec3f;var at=lt.colorPower.w;
        if(lt.spotExtra.w>1.5){L=safeNormalize(-lt.dirCos.xyz,vec3f(0.0,1.0,0.0));}
        else{
          let dl=lt.posRange.xyz-wp;let d2=dot(dl,dl);let rn=max(lt.posRange.w,0.25);
          if(d2>=rn*rn){continue;}
          L=dl*inverseSqrt(max(d2,1e-4));
          let rr=d2/(rn*rn);let wn=max(1.0-rr*rr,0.0);
          at=(at*wn*wn)/(d2+max(lt.spotExtra.y*lt.spotExtra.y,0.08));
          if(lt.dirCos.w>-1.5){at*=smoothstep(lt.dirCos.w,max(lt.spotExtra.x,lt.dirCos.w+0.001),dot(-L,safeNormalize(lt.dirCos.xyz,vec3f(0.0,-1.0,0.0))));}
        }
        if(recSh){at*=evalLocalLightVis(i32(lIdx),wp,N);}
        if(at>1e-4){col+=evalStrandBsdf(L,V,T,sigA,bm,bn,tilt,ior)*(lt.colorPower.rgb*at);}
      }
    }
  }
  // Energy-conserving ambient IBL reflection + body scatter (modulated gently by root AO & DOM depth)
  let bodyCol=clamp(exp(-sigA*1.6),vec3f(0.01),vec3f(0.95));
  let R=reflect(-V,N);
  let envD=strandEnv(N,max(u_frame.hdriParams.z-1.0,2.0));
  let envS=strandEnv(R,bm*u_frame.hdriParams.z);
  let ambVis=mix(1.0,0.45+0.55*visDom,0.6)*mix(0.65,1.0,smoothstep(0.0,0.25,i.uvCov.y));
  col+=(envD*bodyCol*0.45+envS*0.08)*(u_frame.sunColorAmb.w*ambVis);
  return max(col,vec3f(0.0));
}
@fragment fn fs_strand_opaque(i:StrandVsOut)->@location(0)vec4f{
  let tipStart=clamp(u_strand.extra.z,0.05,0.99);
  let soft=u_strand.flags.y!=0u;
  if(soft&&i.uvCov.y>=tipStart){discard;}
  let a=clamp(i.uvCov.z*u_strand.radii.y*i.pigMeta.y*2.0*max(1.0-abs(i.uvCov.x),0.0),0.0,1.0);
  let temporal=u_strand.extra.w>0.5||u_frame.postParams.y>0.001;
  let th=strandIgn(i.clip.xy,select(0u,u_frame.modeParams.w&255u,temporal),i.strandId);
  if(a<=0.002||a<th){discard;}
  return vec4f(shadeStrand(i),160.0);
}
@fragment fn fs_strand_opaque_a2c(i:StrandVsOut)->@location(0)vec4f{
  let tipStart=clamp(u_strand.extra.z,0.05,0.99);
  if(u_strand.flags.y!=0u&&i.uvCov.y>=tipStart){discard;}
  let a=clamp(i.uvCov.z*u_strand.radii.y*i.pigMeta.y*2.0*max(1.0-abs(i.uvCov.x),0.0),0.0,1.0);
  if(a<=0.002){discard;}
  let temporal=u_strand.extra.w>0.5||u_frame.postParams.y>0.001;
  let d=(strandIgn(i.clip.xy,select(0u,u_frame.modeParams.w&255u,temporal),i.strandId)-0.5)*0.25;
  return vec4f(shadeStrand(i),clamp(a+d,0.0,1.0));
}
@fragment fn fs_strand_blend(i:StrandVsOut)->@location(0)vec4f{
  let tipStart=clamp(u_strand.extra.z,0.05,0.99);
  if(u_strand.flags.y!=0u&&i.uvCov.y>=tipStart){discard;}
  let a=clamp(i.uvCov.z*u_strand.radii.y*i.pigMeta.y*2.0*max(1.0-abs(i.uvCov.x),0.0),0.0,1.0);
  if(a<=0.002){discard;}
  return vec4f(shadeStrand(i),a);
}
struct WboitOut{@location(0)accum:vec4f,@location(1)reveal:vec4f};
@fragment fn fs_strand_wboit(i:StrandVsOut)->WboitOut{
  let tipStart=clamp(u_strand.extra.z,0.05,0.99);
  if(i.uvCov.y<tipStart){discard;}
  let tipFade=1.0-smoothstep(tipStart,1.0,i.uvCov.y);
  let edgeFade=1.0-smoothstep(0.55,1.0,abs(i.uvCov.x));
  let a=clamp(i.uvCov.z*u_strand.radii.y*i.pigMeta.y*tipFade*edgeFade,0.0,1.0);
  if(a<=0.002){discard;}
  let col=shadeStrand(i);
  let lz=rzLin(i.clip.z,u_frame.camRightNear.w,u_frame.camUpFar.w);
  let w=clamp(pow(a,1.2)*max(1e-2,min(512.0,0.03/(1e-5+pow(lz/200.0,4.0)))),1e-2,512.0);
  return WboitOut(vec4f(col*a,a)*w,vec4f(a));
}