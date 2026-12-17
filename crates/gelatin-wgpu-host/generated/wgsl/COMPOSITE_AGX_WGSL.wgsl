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
fn wSway(p:vec3f,wf:f32,am:f32,fq:f32,sd:f32,f:FrameUniforms)->vec3f{let w=wf*am;if(w<=1e-5){return p;}let t=f.camPosTime.w*max(fq,0.4)*(0.65+0.055*f.waterWind.y);let d=safeNormalize(vec3f(f.waterWind.z,0.0,f.waterWind.w),vec3f(0.85,0.0,0.52));let sp=dot(p.xz,d.xz)*0.22+sd*TWO_PI;let g=sin(t*1.15+sp)*0.65+sin(t*2.45+sp*1.9+p.y*0.5)*0.35;let m=clamp(f.waterWind.y*0.11,0.15,2.5);let dp=(d*(g+0.22)+vec3f(-d.z,0.0,d.x)*(sin(t*5.7+p.x*2.3+p.z*1.7+sd*13.0)*0.18))*(w*m);return p+vec3f(dp.x,-abs(g)*w*0.12*m,dp.z);}@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;
struct WaterUniforms{cascadeLengths:vec4f,waterLevel:vec4f,absorption:vec4f,scatter:vec4f,foamParams:vec4f,foamTint:vec4f,optics:vec4f,shoreBox:vec4f,swellDir:vec4f,flags:vec4u,rteUv01:vec4f,rteUv2C:vec4f,gerstPhase0:vec4f,gerstPhase1:vec4f};
@group(0)@binding(1)var hT:texture_2d<f32>;@group(0)@binding(2)var bT:texture_2d<f32>;@group(0)@binding(3)var sL:sampler;@group(0)@binding(4)var aT:texture_2d<f32>;@group(0)@binding(5)var ssrT:texture_2d<f32>;@group(0)@binding(6)var csT:texture_2d<f32>;@group(0)@binding(7)var dT:texture_depth_2d;@group(0)@binding(8)var causticT:texture_2d<f32>;@group(0)@binding(9)var<uniform>u_water:WaterUniforms;@group(0)@binding(10)var<storage,read>u_autoExp:vec4f;struct PostOut{@builtin(position)clip:vec4f,@location(0)uv:vec2f};@vertex fn vs_post(@builtin(vertex_index)v:u32)->PostOut{let p=vec2f(f32((v<<1u)&2u),f32(v&2u))*2.0-1.0;return PostOut(vec4f(p,0.0,1.0),vec2f(p.x*0.5+0.5,0.5-p.y*0.5));}
@fragment fn fs_composite(i:PostOut)->@location(0)vec4f{let taauUp=u_frame.postParams.y<-0.5;let dSc=max(u_frame.timeInfo.zw,vec2f(0.5));let dUv=i.uv*dSc;let hUv=select(dUv,i.uv,taauUp);let raw=textureSampleLevel(hT,sL,hUv,0.0);var h=max(raw.rgb,vec3f(0.0));let a=u_frame.modeParams.y;
if(a!=0u){if(a==8u||a==9u){return vec4f(tonemap(h*max(u_frame.renderParams.x,0.05),(u_frame.modeParams.w>>24u)&3u,i.clip.xy),1.0);}return vec4f(select(clamp(h,vec3f(0.0),vec3f(1.0)),linToSrgb(h),a==1u),1.0);}
let isUnlit=raw.a<-0.5;
let isStrand=raw.a>=31.5;
let indShare=select(select(clamp(raw.a,0.0,1.0),clamp(floor(raw.a*0.5)/15.0,0.0,1.0),u_frame.postParams.x>0.001),0.35,isStrand);
if(!isUnlit){
if((u_frame.modeParams.w&(1u<<26u))!=0u){let cs=clamp(textureSampleLevel(csT,sL,dUv,0.0).r,0.0,1.0);h*=mix(cs,1.0,indShare);}
if(u_frame.ssaoParams.x>0.5){let sa=textureSampleLevel(aT,sL,dUv,0.0);let hasGi=u_frame.ssaoParams.z>0.001;let aoF=mix(1.0,clamp(select(sa.r,sa.a,u_frame.ssaoParams.x>1.5),0.0,1.0),u_frame.ssaoParams.y);h*=mix(1.0,aoF,indShare);if(hasGi){h+=max(sa.rgb,vec3f(0.0))*u_frame.ssaoParams.z;}}
if(!isStrand&&u_frame.postParams.x>0.001&&u_frame.postParams.y<=0.001){let sr=textureSampleLevel(ssrT,sL,dUv,0.0);let sw=clamp(sr.a*u_frame.postParams.x,0.0,0.92);h=max(h*(1.0-sw*indShare*0.55)+sr.rgb*sw,vec3f(0.0));}
}
if(u_water.flags.x!=0u&&u_frame.camPosTime.y<u_water.waterLevel.x+0.12){
  let camSub=u_water.waterLevel.x-u_frame.camPosTime.y;
  let uwMask=smoothstep(-0.08,0.12,camSub);
  let vp=u_frame.viewport.xy;let mx=vec2i(vp)-vec2i(1);let fp=clamp(vec2i(i.uv*vp),vec2i(0),mx);
  let d0=textureLoad(dT,fp,0);let np=u_frame.camRightNear.w;let fpl=u_frame.camUpFar.w;
  let ndc=vec2f(i.uv.x*2.0-1.0,1.0-i.uv.y*2.0);
  let rd=safeNormalize(u_frame.camFwdFov.xyz+ndc.x*u_frame.camRightNear.xyz+ndc.y*u_frame.camUpFar.xyz,vec3f(0.0,0.0,1.0));
  let fwd=safeNormalize(u_frame.camFwdFov.xyz,vec3f(0.0,0.0,-1.0));
  let sceneZ=select(fpl,rzLin(d0,np,fpl),d0>1e-6);
  var rayDist=sceneZ/max(dot(rd,fwd),0.1);
  if(rd.y>0.004){rayDist=min(rayDist,max(camSub,0.04)/rd.y);}
  rayDist=min(rayDist,95.0);
  let sn=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.6,0.7));
  let refrSn=refract(-sn,vec3f(0.0,1.0,0.0),0.75);
  let cSc=max(u_water.foamTint.w,0.1);let invL2=1.0/(max(u_water.cascadeLengths.z,0.5)*cSc);
  var hBase=h;
  if(d0>1e-6&&rayDist<40.0&&u_water.foamParams.w>0.001){
    let wpH=u_frame.invViewProj*vec4f(ndc,d0,1.0);let wp=wpH.xyz/max(wpH.w,1e-6);
    let subY=u_water.waterLevel.x-wp.y;
    if(subY>0.04){
      let eXZ=wp.xz-refrSn.xz*(subY/max(-refrSn.y,0.15));
      let cu=eXZ*invL2+u_water.rteUv2C.zw;let cLod=clamp(subY*0.16,0.0,4.5);
      let dOff=normalize(vec2f(sn.x+0.001,sn.z+0.001))*clamp(subY*0.0014,0.0008,0.0055);
      let cR=textureSampleLevel(causticT,sL,fract(cu+dOff),cLod);
      let cG=textureSampleLevel(causticT,sL,fract(cu),cLod);
      let cB=textureSampleLevel(causticT,sL,fract(cu-dOff),cLod);
      let tM=smoothstep(1.2,4.8,subY);
      let rawC=vec3f(mix(cR.r,cR.g,tM),mix(cG.r,cG.g,tM),mix(cB.r,cB.g,tM));
      let cRgb=max(mix(vec3f(rawC.g),rawC,0.32)-vec3f(0.54),vec3f(0.0));
      hBase+=max(hBase,vec3f(0.07,0.10,0.11))*(cRgb*u_water.foamParams.w*exp(-subY*0.09)*max(sn.y,0.08)*1.45);
    }
  }
  let sigma=u_water.absorption.rgb*max(u_water.absorption.w,0.12);
  let fogDist=select(rayDist,rayDist*0.38,rd.y>0.25&&d0>1e-6&&rayDist<12.0);
  let T_uw=exp(-sigma*fogDist);
  let depthAtten=exp(-sigma*max(camSub*0.45,0.0));
  let deepMarine=mix(u_water.scatter.rgb*vec3f(0.55,1.25,1.85),vec3f(0.006,0.115,0.245),0.60);
  let sunlitAqua=mix(u_water.scatter.rgb*vec3f(0.65,1.85,2.55),vec3f(0.015,0.265,0.425),0.65);
  let uwBase=mix(deepMarine,sunlitAqua,smoothstep(-0.35,0.45,rd.y));
  let uwFog=uwBase*(0.24+0.55*max(sn.y,0.10))*depthAtten*max(u_frame.sunColorAmb.rgb,vec3f(0.45))*clamp(u_frame.sunDirPower.w*0.24,0.45,1.15);
  var hUw=hBase*T_uw+uwFog*(vec3f(1.0)-T_uw);
  if(u_water.optics.z>0.001&&sn.y>0.04){
    let g=0.76;let g2=g*g;let ct=dot(rd,sn);
    let hg=(1.0-g2)/(4.0*PI*pow(max(1.0+g2-2.0*g*ct,0.04),1.5));
    let phase=mix(0.32,min(hg,3.4),0.76);
    let maxMarch=min(rayDist,26.0);let stepL=maxMarch*(1.0/12.0);
    let jit=fract(52.982919*fract(dot(i.clip.xy,vec2f(0.06711056,0.00583715))+f32(u_frame.modeParams.w&31u)*0.61803399));
    let jitOff=0.35+0.30*jit;
    var shaft=vec3f(0.0);
    for(var st=0u;st<12u;st++){
      let ts=(f32(st)+jitOff)*stepL;
      let sp=u_frame.camPosTime.xyz+rd*ts;
      let dp=max(u_water.waterLevel.x-sp.y,0.02);
      let sXZ=sp.xz-refrSn.xz*(dp/max(-refrSn.y,0.15));
      let cv=textureSampleLevel(causticT,sL,fract(sXZ*invL2+u_water.rteUv2C.zw),clamp(dp*0.26+2.1,2.0,5.2));
      let beam=pow(max(mix(cv.r,cv.g,smoothstep(1.5,5.0,dp))-0.32,0.0),1.3);
      shaft+=exp(-sigma*(ts*0.85+dp*0.75))*(beam*stepL);
    }
    let shaftTint=mix(u_frame.sunColorAmb.rgb,vec3f(0.55,0.95,1.0),0.42);
    hUw+=shaft*shaftTint*(phase*u_water.optics.z*0.095*max(u_frame.sunDirPower.w*0.32,0.40));
  }
  h=mix(h,hUw,uwMask);
}
if(u_frame.renderParams.y>0.001){h+=max(textureSampleLevel(bT,sL,hUv,0.0).rgb,vec3f(0.0))*u_frame.renderParams.y;}
let v=i.uv*2.0-1.0;let tm=(u_frame.modeParams.w>>24u)&3u;let expS=select(select(max(u_frame.renderParams.x,0.05),max(u_autoExp.x,0.05),u_autoExp.w>0.5),1.0,isUnlit);let vg=select(clamp(1.0-dot(v,v)*u_frame.renderParams.w,0.72,1.0),1.0,isUnlit);return vec4f(tonemap(h*expS*vg,tm,i.clip.xy),1.0);}