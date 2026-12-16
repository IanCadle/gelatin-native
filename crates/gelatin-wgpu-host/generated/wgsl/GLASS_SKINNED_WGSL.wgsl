override G4_STUDIO:bool=true;override G4_SKY:bool=true;override G4_BOXES:bool=true;override G4_HDRI:bool=true;override G4_CLOUDS:bool=true;override G4_FOG:bool=true;override G4_SHADOW:bool=true;override G4_LAMPS:bool=true;override G4_MANY_LAMPS:bool=true;override G4_LAMP_SHADOWS:bool=true;override G4_VIEWS:bool=true;override G4_ANISO:bool=true;override G4_COAT:bool=true;override G4_SSS:bool=true;override G4_PICTURES:bool=true;override G4_TRIPLANAR:bool=true;override G4_KHR_EXT:bool=true;override G4_DDGI:bool=false;
const PI:f32=3.14159265;const INV_PI:f32=0.31830989;const TWO_PI:f32=6.28318531;
struct PointLightGpu{posRange:vec4f,colorPower:vec4f,dirCos:vec4f,spotExtra:vec4f};
struct FrameUniforms{viewProj:mat4x4f,invViewProj:mat4x4f,shadowViewProj:mat4x4f,camPosTime:vec4f,camRightNear:vec4f,camUpFar:vec4f,camFwdFov:vec4f,viewport:vec4f,sunDirPower:vec4f,sunColorAmb:vec4f,skyZenith:vec4f,skyHorizon:vec4f,groundFog:vec4f,waterWind:vec4f,renderParams:vec4f,modeParams:vec4u,studioBox0Pos:vec4f,studioBox0Col:vec4f,studioBox1Pos:vec4f,studioBox1Col:vec4f,studioBox2Pos:vec4f,studioBox2Col:vec4f,shadowParams:vec4f,lights:array<PointLightGpu,8>,shadowViewProj0:mat4x4f,shadowViewProj1:mat4x4f,shadowCascade:vec4f,ssaoParams:vec4f,prevViewProj:mat4x4f,hdriParams:vec4f,postParams:vec4f,timeInfo:vec4f};
fn safeNormalize(v:vec3f,fb:vec3f)->vec3f{let d=dot(v,v);return select(fb,v*inverseSqrt(d),d>1e-30);}
struct RenderInstanceGpu{m0:vec4f,m1:vec4f,m2:vec4f,ids:vec4u};
struct MaterialGpu{baseColorRough:vec4f,metalClearcoat:vec4f,emissiveStrength:vec4f,texMapping:vec4f,wearCavity:vec4f,wearColorAniso:vec4f,anisoParams:vec4f,optics:vec4f,absorptionSss:vec4f,windFlags:vec4f};
struct CompactScatterRecord{posScale:vec4f,packed:vec4u};
struct VertexIn{@location(0)position:vec3f,@location(1)normal:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f};
fn xPos(i:RenderInstanceGpu,p:vec3f)->vec3f{let q=vec4f(p,1.0);return vec3f(dot(i.m0,q),dot(i.m1,q),dot(i.m2,q));}
fn xNrm(i:RenderInstanceGpu,n:vec3f)->vec3f{let r0=i.m0.xyz;let r1=i.m1.xyz;let r2=i.m2.xyz;let c0=cross(r1,r2);let c1=cross(r2,r0);let c2=cross(r0,r1);return safeNormalize(vec3f(dot(c0,n),dot(c1,n),dot(c2,n))*select(1.0,-1.0,dot(r0,c0)<0.0),vec3f(0.0,1.0,0.0));}
fn xTan(i:RenderInstanceGpu,t:vec4f)->vec4f{let w=vec3f(dot(i.m0.xyz,t.xyz),dot(i.m1.xyz,t.xyz),dot(i.m2.xyz,t.xyz));let l=dot(w,w);let ds=select(1.0,-1.0,dot(i.m0.xyz,cross(i.m1.xyz,i.m2.xyz))<0.0);return vec4f(select(vec3f(0.0),w*inverseSqrt(l),l>1e-8),t.w*ds);}
fn wSway(p:vec3f,wf:f32,am:f32,fq:f32,sd:f32,f:FrameUniforms)->vec3f{let w=wf*am;if(w<=1e-5){return p;}let t=f.camPosTime.w*max(fq,0.4)*(0.65+0.055*f.waterWind.y);let d=safeNormalize(vec3f(f.waterWind.z,0.0,f.waterWind.w),vec3f(0.85,0.0,0.52));let pr=vec3f(-d.z,0.0,d.x);let sp=dot(p.xz,d.xz)*0.22+sd*TWO_PI;let g=sin(t*1.15+sp)*0.65+sin(t*2.45+sp*1.9+p.y*0.5)*0.35;let fl=sin(t*5.7+p.x*2.3+p.z*1.7+sd*13.0)*0.18;let m=clamp(f.waterWind.y*0.11,0.15,2.5);let dp=(d*(g+0.22)+pr*fl)*(w*m);return p+vec3f(dp.x,-abs(g)*w*0.12*m,dp.z);}
fn qRot(q:vec4f,v:vec3f)->vec3f{let t=2.0*cross(q.xyz,v);return v+q.w*t+cross(q.xyz,t);}
fn uScQ(r:CompactScatterRecord)->vec4f{let a=unpack2x16snorm(r.packed.x);let b=unpack2x16snorm(r.packed.y);let q=vec4f(a,b);let l=dot(q,q);return select(vec4f(0.0,0.0,0.0,1.0),q*inverseSqrt(l),l>1e-8);}
fn scWp(r:CompactScatterRecord,q:vec4f,p:vec3f,az:f32,m:MaterialGpu,f:FrameUniforms)->vec3f{let sd=f32(r.packed.w&65535u)/65535.0;let bd=select(f32(r.packed.w>>16u)*(1.0/32767.0),0.0,(r.packed.w&0x80000000u)!=0u);let wp=r.posScale.xyz+qRot(q,p*r.posScale.w);return wSway(wp,max(az,bd*clamp(p.y*0.25,0.0,1.0)),max(m.windFlags.x,0.14*bd),m.windFlags.y,sd,f);}
fn rzLin(d:f32,n:f32,fa:f32)->f32{return(fa*n)/max(n+d*(fa-n),1e-6);}
fn recN(xy:vec2f)->vec3f{let n=xy*2.0-1.0;return vec3f(n,sqrt(max(1.0-dot(n,n),0.0025)));}
fn pidC(id:u32)->vec3f{if(id==0u){return vec3f(0.04,0.05,0.07);}let s=(id*2654435761u+17u)*747796405u+2891336453u;let w=((s>>((s>>28u)+4u))^s)*277803737u;let h=(w>>22u)^w;return 0.18+0.82*vec3f(f32(h&255u),f32((h>>8u)&255u),f32((h>>16u)&255u))/255.0;}
fn evalAov(a:u32,al:vec3f,N:vec3f,rg:f32,cv:f32,ao:f32,cz:f32,pid:u32,f:FrameUniforms)->vec4f{
if(a==1u){return vec4f(al,1.0);}if(a==2u){return vec4f(N*0.5+0.5,1.0);}if(a==3u){return vec4f(vec3f(rg),1.0);}
if(a==4u){return vec4f(mix(mix(vec3f(0.18,0.2,0.24),vec3f(1.0,0.62,0.14),clamp(cv*2.2,0.0,1.0)),vec3f(0.12,0.48,0.95),clamp(-cv*2.2,0.0,1.0)),1.0);}
if(a==5u){return vec4f(vec3f(ao),1.0);}if(a==6u){return vec4f(vec3f(clamp(1.0-log2(1.0+rzLin(cz,f.camRightNear.w,f.camUpFar.w)*0.18)*0.14,0.0,1.0)),1.0);}
return vec4f(pidC(pid),1.0);}
fn hdriUv(d:vec3f,rot:f32)->vec2f{let s=safeNormalize(d,vec3f(0.0,1.0,0.0));return vec2f(fract((atan2(s.z,s.x)+rot)*(1.0/TWO_PI)+0.5),acos(clamp(s.y,-1.0,1.0))*INV_PI);}
fn h12(p:vec2f)->f32{var q=fract(vec3f(p.xyx)*0.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
fn h13(a:vec3f)->f32{var q=fract(a*0.1031);q+=dot(q,q.zyx+31.32);return fract((q.x+q.y)*q.z);}
fn vn2(p:vec2f)->f32{let i=floor(p);let f=p-i;let u=f*f*(3.0-2.0*f);return mix(mix(h12(i),h12(i+vec2f(1.0,0.0)),u.x),mix(h12(i+vec2f(0.0,1.0)),h12(i+vec2f(1.0,1.0)),u.x),u.y);}
fn fbm2(a:vec2f)->f32{var p=a;var s=0.0;var am=0.5;for(var i=0u;i<5u;i++){s+=vn2(p)*am;p=mat2x2f(0.8,-0.6,0.6,0.8)*p*2.04+vec2f(13.7,9.2);am*=0.5;}return s;}
fn fbm3c(a:vec2f)->f32{var p=a;var s=vn2(p)*0.54;p=mat2x2f(0.8,-0.6,0.6,0.8)*p*2.07+vec2f(13.7,9.2);s+=vn2(p)*0.29;p=mat2x2f(0.8,-0.6,0.6,0.8)*p*2.11+vec2f(7.3,19.1);return s+vn2(p)*0.17;}
fn evalStudio(d:vec3f,f:FrameUniforms,cards:bool)->vec3f{let y=clamp(d.y,-1.0,1.0);var c=mix(vec3f(0.045,0.052,0.068),vec3f(0.018,0.022,0.03),pow(max(y,0.0),0.55));c=mix(c,vec3f(0.014,0.016,0.021),smoothstep(0.04,-0.35,y))+vec3f(0.028,0.034,0.046)*pow(max(1.0-abs(y-0.06)*2.1,0.0),3.0);if((f.modeParams.w&(1u<<23u))!=0u){c=f.skyZenith.rgb;}if(G4_BOXES&&cards){var bp=array<vec4f,3>(f.studioBox0Pos,f.studioBox1Pos,f.studioBox2Pos);var bc=array<vec4f,3>(f.studioBox0Col,f.studioBox1Col,f.studioBox2Col);for(var i=0u;i<3u;i++){let bd=safeNormalize(bp[i].xyz,vec3f(0.0,1.0,0.0));let pw=bp[i].w;if(pw<=0.001){continue;}let bx=normalize(cross(select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(bd.y)>0.94),bd));let by=cross(bd,bx);let ca=dot(d,bd);if(ca>0.05){let pr=d/ca-bd;let hw=max(bc[i].w,0.08);let hh=hw*0.55;let re=smoothstep(0.06,-0.02,max(abs(dot(pr,bx))-hw,abs(dot(pr,by))-hh));c+=bc[i].rgb*(pw*0.85*re*(1.0-0.25*clamp(length(vec2f(dot(pr,bx)/hw,dot(pr,by)/hh)),0.0,1.0)));}}}return c;}
fn evalAtmosphereBase(d:vec3f,f:FrameUniforms)->vec3f{let sd=safeNormalize(f.sunDirPower.xyz,vec3f(0.4,0.5,0.7));let ct=clamp(dot(d,sd),-1.0,1.0);let h=1.0-max(d.y,0.0);let h2=h*h;let h4=h2*h2;let su=ct*0.5+0.5;var sk=mix(f.skyZenith.rgb,f.skyHorizon.rgb,h2*h*sqrt(sqrt(h)))+f.sunColorAmb.rgb*(0.55*smoothstep(0.42,-0.05,clamp(sd.y,-0.2,1.0))*h4*h2*su*su*su+0.14*h4);
let dn=max(1.6084-1.56*ct,0.008);sk+=f.sunColorAmb.rgb*((0.3916/(4.0*PI*dn*sqrt(dn)))*select(0.055,0.015,f.modeParams.x==3u)*max(f.sunDirPower.w*0.32,0.25));
if(d.y<0.0){sk=mix(sk,f.groundFog.rgb*max(f.sunColorAmb.w,0.2),smoothstep(0.0,-0.35,d.y));}return max(sk,vec3f(0.0));}
fn evalSkyRadiance(di:vec3f,f:FrameUniforms,cl:bool)->vec3f{let d=safeNormalize(di,vec3f(0.0,1.0,0.0));if((!G4_SKY||(G4_STUDIO&&f.modeParams.x==5u))){return evalStudio(d,f,cl);}var c=evalAtmosphereBase(d,f);let sd=safeNormalize(f.sunDirPower.xyz,vec3f(0.4,0.5,0.7));let ct=clamp(dot(d,sd),-1.0,1.0);
if(cl){if(f.modeParams.x==3u){if(d.y>0.01){let h=h13(floor(d*260.0));if(h>0.9965){let sb=pow((h-0.9965)/0.0035,2.0)*2.6*(0.65+0.35*sin(f.camPosTime.w*2.5+h*400.0))*smoothstep(0.02,0.22,d.y);c+=mix(vec3f(0.75,0.85,1.0),vec3f(1.0,0.92,0.8),fract(h*97.0))*sb;}}c+=vec3f(0.78,0.86,1.0)*(smoothstep(0.9991,0.99965,ct)*4.5+pow(max(ct,0.0),48.0)*0.28);}
else{c+=f.sunColorAmb.rgb*(smoothstep(0.99935,0.99982,ct)*28.0+pow(max(ct,0.0),220.0)*2.2)*max(f.sunDirPower.w*0.35,0.4);}
let cv=f.skyZenith.w;if(G4_CLOUDS&&cv>0.01&&d.y>0.015){let uv=d.xz/(d.y+0.13)*0.44+vec2f(f.waterWind.z,f.waterWind.w)*(f.camPosTime.w*0.014*max(f.waterWind.y*0.12,0.25));let bn=fbm3c(uv);let det=vn2(uv*4.2+vec2f(bn*1.1,-bn*0.8));let th=mix(0.66,0.34,cv);let rawD=bn*0.78+det*0.22;let dn=smoothstep(th,th+0.28,rawD);
if(dn>0.005){let uvL=uv+sd.xz*0.14;let occ=smoothstep(th,th+0.32,vn2(uvL)*0.62+vn2(uvL*2.15+vec2f(9.1,4.7))*0.38);let lt=exp(-occ*2.4);let storm=smoothstep(0.55,0.88,cv);let baseC=mix(mix(f.skyZenith.rgb*0.55,f.skyHorizon.rgb*0.72,0.5),vec3f(0.09,0.115,0.145),storm*0.65);let topC=f.sunColorAmb.rgb*(max(f.sunDirPower.w*0.34,0.16)*(0.30+0.95*lt+pow(max(ct,0.0),6.0)*1.45*(1.0-dn*0.42)));let litC=mix(baseC*(0.42+0.58*lt),baseC*0.55+topC,mix(0.65,0.32,storm)+0.35*lt);c=mix(c,litC,dn*smoothstep(0.015,0.19,d.y)*mix(0.86,0.94,storm));}}}return c;}
fn skyMirror(R:vec3f,rg:f32,blur:f32,f:FrameUniforms)->vec3f{var dim=vec3f(0.16,0.18,0.22);if(!(!G4_SKY||(G4_STUDIO&&f.modeParams.x==5u))){dim=evalAtmosphereBase(vec3f(R.x*0.4,max(R.y*0.4+0.25,0.05),R.z*0.4),f);}
if(rg>=0.72){return dim;}let crisp=select(evalAtmosphereBase(R,f),evalStudio(R,f,rg<0.36),(!G4_SKY||(G4_STUDIO&&f.modeParams.x==5u)));return mix(crisp,dim,blur);}
fn applyAerialFog(c:vec3f,wp:vec3f,f:FrameUniforms)->vec3f{if(!G4_FOG||f.modeParams.x==5u||f.skyHorizon.w<=1e-5){return c;}let tf=wp-f.camPosTime.xyz;let ds=length(tf);let rd=tf/max(ds,1e-4);let hf=exp(-max(wp.y-f.waterWind.x,0.0)*max(f.groundFog.w,0.002));return mix(c,evalSkyRadiance(vec3f(rd.x,max(rd.y,0.005),rd.z),f,false),clamp(1.0-exp(-ds*f.skyHorizon.w*(0.35+0.65*hf)),0.0,0.96));}
fn fSch(c:f32,F:vec3f)->vec3f{let x=clamp(1.0-c,0.0,1.0);let x2=x*x;return F+(vec3f(1.0)-F)*(x2*x2*x);}
fn dGgx(nh:f32,a:f32)->f32{let a2=a*a;let d=nh*nh*(a2-1.0)+1.0;return a2/max(PI*d*d,1e-7);}
fn vGgx(nv:f32,nl:f32,a:f32)->f32{let a2=a*a;return 0.5/max(nl*sqrt(nv*nv*(1.0-a2)+a2)+nv*sqrt(nl*nl*(1.0-a2)+a2),1e-5);}
fn envBrdfAB(rg:f32,nv:f32)->vec2f{let r=rg*vec4f(-1.0,-0.0275,-0.572,0.022)+vec4f(1.0,0.0425,1.04,-0.04);let a=min(r.x*r.x,exp2(-9.28*nv))*r.x+r.y;return vec2f(-1.04,1.04)*a+r.zw;}
fn fDiel(ci:f32,ir:f32)->f32{let c=clamp(ci,0.0,1.0);let g2=ir*ir-1.0+c*c;if(g2<=0.0){return 1.0;}let g=sqrt(g2);let a=(g-c)/(g+c);let b=(c*(g+c)-1.0)/max(c*(g-c)+1.0,1e-5);return clamp(0.5*a*a*(1.0+b*b),0.0,1.0);}
fn evalSens(opd:f32,sh:vec3f)->vec3f{let ph=TWO_PI*opd*1e-9;let p2=ph*ph;let vr=vec3f(4.3278e9,9.3046e9,6.6121e9);var x=vec3f(5.4856e-13,4.4201e-13,5.2481e-13)*sqrt(TWO_PI*vr)*cos(vec3f(1.681e6,1.7953e6,2.2084e6)*ph+sh)*exp(-p2*vr);x.x+=9.747e-14*sqrt(TWO_PI*4.5282e9)*cos(2.2399e6*ph+sh.x)*exp(-4.5282e9*p2);x/=1.0685e-7;return mat3x3f(3.2404542,-0.969266,0.0556434,-1.5371385,1.8760108,-0.2040259,-0.4985314,0.041556,1.0572252)*x;}
fn evalIrid(n1:f32,n2:f32,c1:f32,th:f32,f0:vec3f)->vec3f{let i2=mix(n1,n2,smoothstep(0.0,0.03,th));let s2=(n1/i2)*(n1/i2)*(1.0-c1*c1);let c2s=1.0-s2;if(c2s<0.0){return vec3f(1.0);}let c2=sqrt(c2s);let r0=(i2-n1)/(i2+n1);let r12=fSch(c1,vec3f(r0*r0)).x;let t121=1.0-r12;let p21=PI-select(0.0,PI,i2<n1);let sf=sqrt(clamp(f0,vec3f(0.0),vec3f(0.9999)));let bI=(vec3f(1.0)+sf)/max(vec3f(1.0)-sf,vec3f(1e-4));let r1=(bI-vec3f(i2))/(bI+vec3f(i2));let r23=fSch(c2,r1*r1);let ph=vec3f(p21)+select(vec3f(0.0),vec3f(PI),bI<vec3f(i2));let opd=2.0*i2*th*c2;let r123=clamp(r12*r23,vec3f(1e-5),vec3f(0.9999));let q=sqrt(r123);let rS=t121*t121*r23/(vec3f(1.0)-r123);var I=vec3f(r12)+rS;var cm=(rS-vec3f(t121))*q;I+=cm*2.0*evalSens(opd,ph);cm*=q;I+=cm*2.0*evalSens(2.0*opd,2.0*ph);return max(I,vec3f(0.0));}
fn dCh(r:f32,nh:f32)->f32{let a=max(r*r,0.0049);let ir=1.0/a;return(2.0+ir)*pow(max(1.0-nh*nh,0.0078125),ir*0.5)/TWO_PI;}
fn vSh(nv:f32,nl:f32)->f32{return 1.0/max(4.0*(nl+nv-nl*nv),1e-4);}
fn eSh(x:f32,r:f32)->f32{return clamp(0.157*r+(0.92-0.5*r)*pow(1.0-clamp(x,0.0,1.0),2.5+2.5*(1.0-r)),0.0,1.0);}
fn dAn(th:f32,bh:f32,nh:f32,ax:f32,ay:f32)->f32{let a2=ax*ay;let v=vec3f(ay*th,ax*bh,a2*nh);let w2=a2/max(dot(v,v),1e-7);return a2*w2*w2*INV_PI;}
fn vAn(tv:f32,bv:f32,nv:f32,tl:f32,bl:f32,nl:f32,ax:f32,ay:f32)->f32{return 0.5/max(nl*length(vec3f(ax*tv,ay*bv,nv))+nv*length(vec3f(ax*tl,ay*bl,nl)),1e-5);}
fn envBrdf(F:vec3f,rg:f32,nv:f32)->vec3f{let ab=envBrdfAB(rg,nv);let E=max(ab.x+ab.y,0.05);let ms=vec3f(1.0)+F*(1.0/E-1.0);return(F*ab.x+vec3f(ab.y))*ms;}
fn evalDirectBRDFEx(N:vec3f,T:vec3f,B:vec3f,V:vec3f,L:vec3f,al:vec3f,rg:f32,mt:f32,an:f32,cc:f32,cr:f32,ss:f32,F0:vec3f,shn:f32)->vec3f{
let nl=max(dot(N,L),0.0);let nv=max(dot(N,V),1e-4);var o=vec3f(0.0);
if(nl>0.0){let H=safeNormalize(V+L,N);let nh=max(dot(N,H),0.0);let vh=max(dot(V,H),0.0);let F=fSch(vh,F0);let a=max(rg*rg,0.0025);
let ab=envBrdfAB(rg,nv);let ms=vec3f(1.0)+F0*(1.0/max(ab.x+ab.y,0.05)-1.0);var sp=vec3f(0.0);
if(G4_ANISO&&abs(an)>0.02){let ax=clamp(a*(1.0+an),0.003,1.0);let ay=clamp(a*(1.0-an),0.003,1.0);sp=F*(dAn(dot(T,H),dot(B,H),nh,ax,ay)*vAn(dot(T,V),dot(B,V),nv,dot(T,L),dot(B,L),nl,ax,ay))*ms;}else{sp=F*(dGgx(nh,a)*vGgx(nv,nl,a))*ms;}
var ly=((vec3f(1.0)-F)*(1.0-mt)*al*INV_PI+sp)*nl;
if(shn>0.005){let shF=pow(clamp(1.0-nh,0.0,1.0),3.0)*shn;ly=ly*(1.0-shF*0.35)+vec3f(shF*0.42*nl*INV_PI);}
if(G4_COAT&&cc>0.005){let ca=max(cr*cr,0.0025);let fc=fSch(vh,vec3f(0.04)).r*cc;ly=ly*(1.0-fc)+vec3f(fc*dGgx(nh,ca)*vGgx(nv,nl,ca)*nl);}o+=ly;}
if(G4_SSS&&ss>0.005){o+=al*(ss*(max((dot(N,L)+0.55)/1.55,0.0)*0.25+pow(max(dot(V,-L),0.0),3.0)*0.65)*INV_PI*(1.0-mt));}return o;}
fn evalDirectBRDF(N:vec3f,T:vec3f,B:vec3f,V:vec3f,L:vec3f,al:vec3f,rg:f32,mt:f32,an:f32,cc:f32,cr:f32,ss:f32)->vec3f{return evalDirectBRDFEx(N,T,B,V,L,al,rg,mt,an,cc,cr,ss,mix(vec3f(0.04),al,mt),0.0);}
fn evalBoxes(N:vec3f,T:vec3f,B:vec3f,V:vec3f,al:vec3f,rg:f32,mt:f32,an:f32,cc:f32,cr:f32,irK:f32,irF:vec3f,shC:vec3f,shR:f32,shM:f32,f:FrameUniforms)->vec3f{
var bp=array<vec4f,3>(f.studioBox0Pos,f.studioBox1Pos,f.studioBox2Pos);var bc=array<vec4f,3>(f.studioBox0Col,f.studioBox1Col,f.studioBox2Col);let R=reflect(-V,N);var sm=vec3f(0.0);
let a0=max(rg*rg,0.0025);let c0=max(cr*cr,0.0025);let F0=mix(vec3f(0.04),al,mt);let nv=max(dot(N,V),1e-4);
for(var i=0u;i<3u;i++){let L0=safeNormalize(bp[i].xyz,vec3f(0.0,1.0,0.0));let pw=bp[i].w;if(pw<=0.001){continue;}let aw=clamp(bc[i].w,0.06,0.85);let c2r=dot(L0,R)*R-L0;let Lr=safeNormalize(L0+c2r*clamp(aw/max(length(c2r),1e-4),0.0,1.0),L0);
let sw=aw*0.45;let sw2=sw*sw;let a1=min(sqrt(a0*a0+sw2),1.0);let nl0=max(dot(N,L0),0.0);let df=(1.0-mt)*al*INV_PI*(0.18+0.82*nl0);
let nlr=max(dot(N,Lr),0.0);var sp=vec3f(0.0);var fc=0.0;var cSp=0.0;
if(nlr>0.0){let H=safeNormalize(V+Lr,N);let nh=max(dot(N,H),0.0);let vh=max(dot(V,H),0.0);var F=fSch(vh,F0);if(G4_KHR_EXT&&irK>0.001){F=mix(F,irF,irK);}
if(G4_ANISO&&abs(an)>0.02){let ax=clamp(a1*(1.0+an),0.004,1.0);let ay=clamp(a1*(1.0-an),0.004,1.0);let aFill=min(sw2/max(ax*ay,1e-5),1.0);sp=F*(dAn(dot(T,H),dot(B,H),nh,ax,ay)*(PI*ax*ay)*clamp(4.0*nv*nlr*vAn(dot(T,V),dot(B,V),nv,dot(T,Lr),dot(B,Lr),nlr,ax,ay),0.0,1.0)*aFill);}else{let fill=sw2/max(a1*a1,1e-5);sp=F*(dGgx(nh,a1)*(PI*a1*a1)*clamp(4.0*nv*nlr*vGgx(nv,nlr,a1),0.0,1.0)*fill);}
if(G4_COAT&&cc>0.005){let c1=min(sqrt(c0*c0+sw2),1.0);let cFill=sw2/max(c1*c1,1e-5);fc=fSch(vh,vec3f(0.04)).r*cc;cSp=fc*(dGgx(nh,c1)*(PI*c1*c1)*clamp(4.0*nv*nlr*vGgx(nv,nlr,c1),0.0,1.0)*cFill);}}
var bs=df+sp;if(G4_KHR_EXT&&shM>0.001){let H0=safeNormalize(V+L0,N);bs=bs*(1.0-shM*max(eSh(nv,shR),eSh(nl0,shR)))+shC*(dCh(shR,max(dot(N,H0),0.0))*vSh(nv,max(nl0,0.01))*nl0);}
sm+=(bs*(1.0-fc)+vec3f(cSp))*bc[i].rgb*pw;}return sm;}
fn agx(ci:vec3f)->vec3f{let c=max(ci,vec3f(0.0));var v=vec3f(dot(vec3f(0.84248,0.07843,0.07922),c),dot(vec3f(0.04233,0.87847,0.07917),c),dot(vec3f(0.04238,0.07843,0.87914),c));
v=(clamp(log2(max(v,vec3f(1e-6))),vec3f(-12.47393),vec3f(4.026069))+12.47393)/16.5;let v2=v*v;let v4=v2*v2;v=15.5*v4*v2-40.14*v4*v+31.96*v4-6.868*v2*v+0.4298*v2+0.1191*v-0.00232;
return clamp(vec3f(dot(vec3f(1.19688,-0.09802,-0.09903),v),dot(vec3f(-0.0529,1.1519,-0.09896),v),dot(vec3f(-0.05297,-0.09804,1.15107),v)),vec3f(0.0),vec3f(1.0));}
fn triDither(fc:vec2f)->f32{let r1=fract(52.982919*fract(dot(fc,vec2f(0.06711056,0.00583715))));let r2=fract(52.982919*fract(dot(fc+vec2f(17.0,31.0),vec2f(0.06711056,0.00583715))));return(r1+r2-1.0)*(0.5/255.0);}
fn pbrNeutral(ci:vec3f)->vec3f{var c=max(ci,vec3f(0.0));let x=min(c.r,min(c.g,c.b));let ofs=select(0.04,x-6.25*x*x,x<0.08);c-=vec3f(ofs);let pk=max(c.r,max(c.g,c.b));if(pk<0.76){return clamp(c,vec3f(0.0),vec3f(1.0));}let d=0.24;let np=1.0-d*d/(pk+d-0.76);c*=np/pk;return clamp(mix(c,vec3f(np),1.0-1.0/(0.15*(pk-np)+1.0)),vec3f(0.0),vec3f(1.0));}
fn tonemap(c:vec3f,tm:u32,fc:vec2f)->vec3f{if(tm==2u){return max(c,vec3f(0.0));}var m:vec3f;if(tm==1u){m=pbrNeutral(c);}else{m=agx(c);}return clamp(m+vec3f(triDither(fc)),vec3f(0.0),vec3f(1.0));}
fn directTm(c:vec3f,fc:vec2f,iv:vec2f,ex:f32,vg:f32,tm:u32)->vec3f{let v=fc*iv*2.0-1.0;return tonemap(c*max(ex,0.05)*clamp(1.0-dot(v,v)*vg,0.72,1.0),tm,fc);}@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;@group(0)@binding(1)var<storage,read>materials:array<MaterialGpu>;@group(0)@binding(2)var opqTex:texture_2d<f32>;@group(0)@binding(3)var opqDep:texture_depth_2d;@group(0)@binding(4)var linS:sampler;@group(0)@binding(5)var shadowMap:texture_depth_2d_array;@group(0)@binding(6)var shadowSampler:sampler_comparison;@group(0)@binding(7)var hdriEnvTex:texture_2d<f32>;@group(0)@binding(8)var hdriSampler:sampler;@group(0)@binding(9)var<storage,read>clusterLights:array<PointLightGpu>;@group(0)@binding(10)var<storage,read>clusterGrid:array<vec2u>;@group(0)@binding(11)var<storage,read>clusterIndices:array<u32>;@group(0)@binding(12)var albedoTex:texture_2d_array<f32>;@group(0)@binding(13)var ormTex:texture_2d_array<f32>;@group(0)@binding(14)var texSampler:sampler;@group(0)@binding(15)var extAlbedoTex:texture_2d_array<f32>;@group(0)@binding(16)var extOrmTex:texture_2d_array<f32>;@group(0)@binding(17)var<storage,read>matExt:array<vec4f>;@group(0)@binding(18)var<uniform>localShadowMats:array<mat4x4f,12>;@group(0)@binding(19)var localShadowMap:texture_depth_2d_array;
// Indoor-probed environment reflection: samples bound local parallax probe / HDRI / baked sky cubemap before analytic fallback.
fn trEnv(d:vec3f,lod:f32)->vec3f{if(u_frame.hdriParams.w>0.25){return textureSampleLevel(hdriEnvTex,hdriSampler,hdriUv(d,u_frame.hdriParams.y),clamp(lod,0.0,u_frame.hdriParams.z)).rgb*u_frame.hdriParams.x;}return evalSkyRadiance(d,u_frame,false);}
fn trEnvZenith(lod:f32)->vec3f{if(u_frame.hdriParams.w>0.25){return textureSampleLevel(hdriEnvTex,hdriSampler,vec2f(0.5,0.02),clamp(lod,0.0,u_frame.hdriParams.z)).rgb*u_frame.hdriParams.x;}return evalSkyRadiance(vec3f(0.0,1.0,0.0),u_frame,false);}
// Calm still-water planar reflection sampling screen-space mirror with floor-depth masking to avoid bleeding below water floor.
fn calmPlanarRefl(uv:vec2f,N:vec3f,sd0:f32,np:f32,fp:f32,mx:vec2i)->vec4f{
  let calm=1.0-smoothstep(0.4,2.2,u_frame.waterWind.y);if(calm<=0.01){return vec4f(0.0);}
  let ruv=vec2f(uv.x+N.x*0.035,clamp(1.0-uv.y+N.z*0.035,0.004,0.996));
  if(ruv.x<=0.004||ruv.x>=0.996){return vec4f(0.0);}
  let rd=textureLoad(opqDep,clamp(vec2i(ruv*u_frame.viewport.xy),vec2i(0),mx),0);
  let rz=select(fp,rzLin(rd,np,fp),rd>1e-6);
  let floorMask=smoothstep(sd0*0.85,sd0*1.05,rz);
  let edge=smoothstep(0.0,0.1,min(min(ruv.x,1.0-ruv.x),min(ruv.y,1.0-ruv.y)));
  return vec4f(textureSampleLevel(opqTex,linS,ruv,0.0).rgb,calm*edge*floorMask*0.75);
}
// Shared 32-slice tight Z-bounds cluster lookup matching CLUSTER_LIGHTS_WGSL & shadePbrSurface.
fn trCluster(cuv:vec2f,lz:f32,zn:f32,zf:f32)->vec2u{
  let m0=clusterGrid[4608u];let m1=clusterGrid[4609u];
  let zBiasRaw=bitcast<f32>(m0.x);let zFarRaw=bitcast<f32>(m0.y);let useM=zFarRaw>zBiasRaw&&zBiasRaw>=0.005;
  let zBias=select(zn,zBiasRaw,useM);let zFar=select(zf,zFarRaw,useM);
  if(useM&&m1.y==0u&&lz>zFar){return vec2u(0u,0u);}
  let zScale=select(31.0/log(max(zFar/max(zBias,0.01),1.001)),bitcast<f32>(m1.x),useM);
  let cz=select(min(1u+u32(max(log(max(lz/max(zBias,0.01),1.0))*zScale,0.0)),31u),0u,lz<zBias);
  return clusterGrid[min(u32(cuv.x*16.0),15u)+min(u32(cuv.y*9.0),8u)*16u+cz*144u];
}
fn uvMask(mid:u32)->u32{let b=mid*14u;if(b+13u>=arrayLength(&matExt)){return 0u;}return u32(round(matExt[b+1u].w));}
fn slotPick(uv:vec2f,uv1:vec2f,mid:u32,slot:u32)->vec2f{return select(uv,uv1,((uvMask(mid)>>slot)&1u)!=0u);}
fn matSlotUvD(d:vec2f,us:f32,mid:u32,slot:u32)->vec2f{let b=mid*14u;if(b+13u>=arrayLength(&matExt)){return d*us;}let k=b+min(slot,5u)*2u;let s=matExt[k].zw;let r=matExt[k+1u].xy;let p=d*s;return vec2f(p.x*r.x+p.y*r.y,p.y*r.x-p.x*r.y);}
fn wrap1(v:f32,md:u32,edge:f32)->f32{let h=clamp(edge,0.001,0.5);if(md==1u){return clamp(v,h,1.0-h);}if(md==2u){return clamp(1.0-abs(v-2.0*floor(v*0.5)-1.0),h,1.0-h);}return v;}
fn matSlotUv(uv:vec2f,us:f32,mid:u32,slot:u32,edge:f32)->vec2f{let p=matSlotUvD(uv,us,mid,slot);let b=mid*14u;if(b+13u>=arrayLength(&matExt)){return p;}let k=b+min(slot,5u)*2u;let q=p+matExt[k].xy;let wm=u32(round(max(matExt[b+1u].z,0.0)));return vec2f(wrap1(q.x,wm&3u,edge),wrap1(q.y,(wm>>2u)&3u,edge));}
fn matUvD(d:vec2f,us:f32,mid:u32)->vec2f{return matSlotUvD(d,us,mid,0u);}
fn matUv(uv:vec2f,us:f32,mid:u32,edge:f32)->vec2f{return matSlotUv(uv,us,mid,0u,edge);}@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;@group(1)@binding(1)var<storage,read>jointMatrices:array<mat4x4f>;@group(1)@binding(2)var<storage,read>morphDeltas:array<vec4f>;@group(1)@binding(3)var<uniform>u_skinMeta:SkinMetaGpu;struct VertexInSkinned{@location(0)position:vec3f,@location(1)normal:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f,@location(4)joints:vec4u,@location(5)weights:vec4f,@location(6)vCol:vec4f,@location(7)uv1:vec2f,@location(8)tangent:vec4f};struct SkinMetaGpu{morphWeights0:vec4f,morphWeights1:vec4f,morphIndices0:vec4u,morphIndices1:vec4u,params:vec4u};struct SkG{pos:vec3f,norm:vec3f,tan:vec4f};
fn evSkCore(pos:vec3f,nrm:vec3f,tan:vec4f,jts:vec4u,wts:vec4f,vi:u32)->SkG{var lp=pos;var ln=nrm;var lt=tan;let mc=min(u_skinMeta.params.x,8u);
if(mc>0u){let lv=select(0u,vi-u_skinMeta.params.y,vi>=u_skinMeta.params.y);let vs=u_skinMeta.params.z;let mb=u_skinMeta.params.w;
for(var k=0u;k<8u;k++){if(k>=mc){break;}var w=0.0;var t=0u;if(k<4u){w=u_skinMeta.morphWeights0[k];t=u_skinMeta.morphIndices0[k];}else{w=u_skinMeta.morphWeights1[k-4u];t=u_skinMeta.morphIndices1[k-4u];}
if(abs(w)>1e-5){let ix=mb+(t*vs+lv)*2u;lp+=morphDeltas[ix].xyz*w;ln+=morphDeltas[ix+1u].xyz*w;}}}
let ws=wts.x+wts.y+wts.z+wts.w;if(ws>1e-5){let iw=1.0/ws;let mj=max(arrayLength(&jointMatrices),1u)-1u;
let sm=jointMatrices[min(jts.x,mj)]*(wts.x*iw)+jointMatrices[min(jts.y,mj)]*(wts.y*iw)+jointMatrices[min(jts.z,mj)]*(wts.z*iw)+jointMatrices[min(jts.w,mj)]*(wts.w*iw);
lp=(sm*vec4f(lp,1.0)).xyz;let c0=cross(sm[1].xyz,sm[2].xyz);let c1=cross(sm[2].xyz,sm[0].xyz);let c2=cross(sm[0].xyz,sm[1].xyz);let ds=select(1.0,-1.0,dot(sm[0].xyz,c0)<0.0);ln=safeNormalize((c0*ln.x+c1*ln.y+c2*ln.z)*ds,ln);let tv=(sm*vec4f(lt.xyz,0.0)).xyz;lt=vec4f(select(vec3f(0.0),safeNormalize(tv,vec3f(0.0)),dot(tv,tv)>1e-8),lt.w*ds);}return SkG(lp,ln,lt);}
fn evSk(v:VertexInSkinned,vi:u32)->SkG{return evSkCore(v.position,v.normal,v.tangent,v.joints,v.weights,vi);}struct GO{@builtin(position)clip:vec4f,@location(0)wp:vec3f,@location(1)wn:vec3f,@location(2)at:vec4f,@location(3)@interpolate(flat)mid:u32,@location(4)@interpolate(flat)pid:u32,@location(5)uv:vec2f,@location(6)vCol:vec4f,@location(7)uv1:vec2f,@location(8)@interpolate(flat)wScale:f32};
struct GTex{c:vec3f,tr:f32,th:f32};
fn gLt(lt:PointLightGpu,N:vec3f,V:vec3f,nv:f32,a:f32,ir:f32,Fv:vec3f,wp:vec3f)->vec3f{if(lt.spotExtra.w<0.5){return vec3f(0.0);}
if(lt.spotExtra.w>1.5){let L=safeNormalize(-lt.dirCos.xyz,vec3f(0.0,1.0,0.0));let Hl=safeNormalize(V+L,N);let nll=max(dot(N,L),0.0);return lt.colorPower.rgb*(Fv*dGgx(max(dot(N,Hl),0.0),a)*vGgx(nv,nll,a)*nll*lt.colorPower.w);}
let tl=lt.posRange.xyz-wp;let d2=dot(tl,tl);let rn=max(lt.posRange.w,0.5);if(d2>=rn*rn){return vec3f(0.0);}
let L=tl/sqrt(max(d2,1e-4));let rr=d2/(rn*rn);let wn=clamp(1.0-rr*rr,0.0,1.0);var at=(lt.colorPower.w*wn*wn)/(d2+0.12);
if(lt.dirCos.w>-1.5){at*=smoothstep(lt.dirCos.w,max(lt.spotExtra.x,lt.dirCos.w+0.001),dot(-L,safeNormalize(lt.dirCos.xyz,vec3f(0.0,-1.0,0.0))));}
let Hl=safeNormalize(V+L,N);let nll=max(dot(N,L),0.0);return lt.colorPower.rgb*(Fv*dGgx(max(dot(N,Hl),0.0),a)*vGgx(nv,nll,a)*nll*at);}
fn gEnv(N:vec3f,V:vec3f,rg:f32,ir:f32,Fv:vec3f,wp:vec3f,clip:vec4f)->vec3f{let nv=max(dot(N,V),1e-4);let R=reflect(-V,N);var rf=trEnv(R,rg*u_frame.hdriParams.z)*Fv;
let sn=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));let H=safeNormalize(V+sn,N);let nl=max(dot(N,sn),0.0);let a=max(rg*rg,0.002);
rf+=u_frame.sunColorAmb.rgb*(Fv*dGgx(max(dot(N,H),0.0),a)*vGgx(nv,nl,a)*nl*u_frame.sunDirPower.w);
if(u_frame.modeParams.x==5u&&u_frame.hdriParams.w<=0.75){var bp=array<vec4f,3>(u_frame.studioBox0Pos,u_frame.studioBox1Pos,u_frame.studioBox2Pos);var bc=array<vec4f,3>(u_frame.studioBox0Col,u_frame.studioBox1Col,u_frame.studioBox2Col);
for(var i=0u;i<3u;i++){let L0=safeNormalize(bp[i].xyz,vec3f(0.0,1.0,0.0));let pw=bp[i].w;if(pw<=0.001){continue;}let aw=clamp(bc[i].w,0.06,0.85);let c2r=dot(L0,R)*R-L0;let Lr=safeNormalize(L0+c2r*clamp(aw/max(length(c2r),1e-4),0.0,1.0),L0);let nlr=max(dot(N,Lr),0.0);
if(nlr>0.0){let Hb=safeNormalize(V+Lr,N);let sw=aw*0.45;let a1=min(sqrt(a*a+sw*sw),1.0);let fill=(sw*sw)/max(a1*a1,1e-5);rf+=bc[i].rgb*(Fv*dGgx(max(dot(N,Hb),0.0),a1)*(PI*a1*a1)*clamp(4.0*nv*nlr*vGgx(nv,nlr,a1),0.0,1.0)*fill*pw);}}}
let tl=min(u_frame.modeParams.z,256u);
if(tl<=8u){for(var li=0u;li<tl;li++){rf+=gLt(u_frame.lights[li],N,V,nv,a,ir,Fv,wp);}}
else{let cuv=clamp(clip.xy*u_frame.viewport.zw,vec2f(0.0),vec2f(0.999999));let zn=max(u_frame.camRightNear.w,0.01);let zf=max(u_frame.camUpFar.w,zn+1.0);let lz=rzLin(clip.z,zn,zf);
let cl=trCluster(cuv,lz,zn,zf);
let cn=min(cl.y,64u);for(var ci=0u;ci<cn;ci++){rf+=gLt(clusterLights[clusterIndices[cl.x+ci]],N,V,nv,a,ir,Fv,wp);}}
return rf;}
fn gSampleTex(m:MaterialGpu,uv:vec2f,uv1:vec2f,mid:u32)->GTex{let li=i32(round(m.texMapping.x));if(li<0){return GTex(vec3f(1.0),1.0,-1.0);}let mf=u32(round(max(m.windFlags.w,0.0)));let us=max(m.texMapping.y,0.001);var tu=matUv(uv,us,mid,0.0);var tt=tu;var tTh=tu;if(G4_KHR_EXT){tu=matSlotUv(slotPick(uv,uv1,mid,0u),us,mid,0u,0.0);tt=matSlotUv(slotPick(uv,uv1,mid,5u),us,mid,5u,0.0);tTh=matSlotUv(slotPick(uv,uv1,mid,7u),us,mid,5u,0.0);}var ta=vec4f(1.0);var trm=1.0;var thm=-1.0;
if((mf&16u)!=0u){ta=textureSampleLevel(extAlbedoTex,texSampler,tu,li,0.0);if((mf&32u)!=0u){trm=textureSampleLevel(extOrmTex,texSampler,tt,li,0.0).a;}if(G4_KHR_EXT&&(mf&2097152u)!=0u){thm=textureSampleLevel(extOrmTex,texSampler,tTh,li+1,0.0).a;}}
else{ta=textureSampleLevel(albedoTex,texSampler,tu,li,0.0);if((mf&32u)!=0u){trm=textureSampleLevel(ormTex,texSampler,tt,li,0.0).a;}if(G4_KHR_EXT&&(mf&2097152u)!=0u){thm=textureSampleLevel(ormTex,texSampler,tTh,li+1,0.0).a;}}
return GTex(ta.rgb,trm,thm);}
fn gFresnel(m:MaterialGpu,mid:u32,nv:f32,ir:f32)->vec3f{var Fv=vec3f(fDiel(nv,ir));if(G4_KHR_EXT){let irK=m.anisoParams.z;if(irK>0.001&&mid*14u+13u<arrayLength(&matExt)){let ie=matExt[mid*14u+13u];let f0s=(ir-1.0)/(ir+1.0);Fv=mix(Fv,evalIrid(1.0,ie.y,nv,ie.w,vec3f(f0s*f0s)),irK);}}return Fv;}
fn gDepOk(u:vec2f,sd0:f32,np:f32,fp:f32,mx:vec2i)->bool{let dz=textureLoad(opqDep,clamp(vec2i(u*u_frame.viewport.xy),vec2i(0),mx),0);return select(fp,rzLin(dz,np,fp),dz>1e-6)>=sd0+0.005;}
@fragment fn fs_glass_back(i:GO)->@location(0)vec4f{if(u_frame.modeParams.y!=0u){discard;return vec4f(0.0);}let m=materials[i.mid];let txS=gSampleTex(m,i.uv,i.uv1,i.mid);let tr=clamp(m.optics.x*txS.tr,0.0,1.0);if(tr<0.01){discard;return vec4f(0.0);}let bc=m.baseColorRough.rgb*txS.c*i.vCol.rgb;let V=safeNormalize(u_frame.camPosTime.xyz-i.wp,vec3f(0.0,0.0,1.0));let N=-safeNormalize(i.wn,vec3f(0.0,1.0,0.0));let nv=max(dot(N,V),1e-4);let ir=max(m.metalClearcoat.w,1.05);let rg=clamp(m.baseColorRough.w,0.02,0.65);let thM=select(max(i.at.w,0.25),txS.th,txS.th>=0.0);let Fv=gFresnel(m,i.mid,nv,ir);return vec4f(trEnv(reflect(-V,N),rg*u_frame.hdriParams.z)*(Fv*0.22*tr)*exp(-max(m.absorptionSss.rgb,vec3f(0.0))*max(m.optics.y*max(i.wScale,1e-4)*thM,0.005))*bc,1.0);}
@fragment fn fs_glass_front(i:GO)->@location(0)vec4f{let m=materials[i.mid];let txS=gSampleTex(m,i.uv,i.uv1,i.mid);let bc=m.baseColorRough.rgb*txS.c*i.vCol.rgb;let N=safeNormalize(i.wn,vec3f(0.0,1.0,0.0));let V=safeNormalize(u_frame.camPosTime.xyz-i.wp,vec3f(0.0,0.0,1.0));
if(u_frame.modeParams.y!=0u){return evalAov(u_frame.modeParams.y,bc,N,m.baseColorRough.w,i.at.x,i.at.y,i.clip.z,i.pid,u_frame);}
let ir=max(m.metalClearcoat.w,1.05);let rg=clamp(m.baseColorRough.w,0.02,0.85);let tr=clamp(m.optics.x*txS.tr,0.0,1.0);let thM=select(max(i.at.w,0.25),txS.th,txS.th>=0.0);let th=max(m.optics.y*max(i.wScale,1e-4)*thM,0.004);let dp=clamp(m.optics.z,0.0,0.18);
let nv=max(dot(N,V),1e-4);let Fv=gFresnel(m,i.mid,nv,ir);let uv=i.clip.xy*u_frame.viewport.zw;
let np=u_frame.camRightNear.w;let fp=u_frame.camUpFar.w;let sd0=rzLin(i.clip.z,np,fp);let mx=vec2i(u_frame.viewport.xy)-vec2i(1);
let distAtten=clamp(3.0/max(sd0,0.5),0.12,1.0);
let boRaw=vec2f(dot(N,safeNormalize(u_frame.camRightNear.xyz,vec3f(1.0,0.0,0.0))),-dot(N,safeNormalize(u_frame.camUpFar.xyz,vec3f(0.0,1.0,0.0))))*((ir-1.0)*clamp(th*0.35+0.025,0.01,0.12)*(1.0-nv*0.55)*distAtten);
// Guard refracted ray (1/3, 2/3, 1.0) strictly behind glass (sd0+0.005); skip extra depth/chroma taps on sub-pixel offsets.
let boPx=abs(boRaw)*u_frame.viewport.xy;let hasBo=boPx.x>=0.75||boPx.y>=0.75;
var okG=false;var ruG=uv;
if(hasBo){ruG=clamp(uv-boRaw,vec2f(0.002),vec2f(0.998));okG=gDepOk(ruG,sd0,np,fp,mx)&&gDepOk(clamp(uv-boRaw*0.67,vec2f(0.002),vec2f(0.998)),sd0,np,fp,mx)&&gDepOk(clamp(uv-boRaw*0.33,vec2f(0.002),vec2f(0.998)),sd0,np,fp,mx);}
var bg:vec3f;
if(okG&&dp>0.001){
  let ruR=clamp(uv-boRaw*(1.0-dp*1.4),vec2f(0.002),vec2f(0.998));let ruB=clamp(uv-boRaw*(1.0+dp*1.4),vec2f(0.002),vec2f(0.998));
  let okR=gDepOk(ruR,sd0,np,fp,mx);let okB=gDepOk(ruB,sd0,np,fp,mx);
  bg=vec3f(textureSampleLevel(opqTex,linS,select(uv,ruR,okR),0.0).r,textureSampleLevel(opqTex,linS,ruG,0.0).g,textureSampleLevel(opqTex,linS,select(uv,ruB,okB),0.0).b);
}else{bg=textureSampleLevel(opqTex,linS,select(uv,ruG,okG),0.0).rgb;}
let ct=sqrt(max(1.0-(1.0-nv*nv)/(ir*ir),0.02));let tx=bg*exp(-max(m.absorptionSss.rgb,vec3f(0.0))*(th/max(ct,0.15)))*mix(vec3f(1.0),bc,0.55)*((vec3f(1.0)-Fv)*tr);
let sn=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));let opDiff=bc*INV_PI*(max(dot(N,sn),0.0)*u_frame.sunColorAmb.rgb*u_frame.sunDirPower.w+vec3f(max(u_frame.sunColorAmb.w,0.15)*0.8))*((vec3f(1.0)-Fv)*(1.0-tr));
return vec4f(max(applyAerialFog(tx+opDiff+gEnv(N,V,rg,ir,Fv,i.wp,i.clip)+m.emissiveStrength.rgb*m.emissiveStrength.w,i.wp,u_frame),vec3f(0.0)),0.0);}
@vertex fn vs_glass_skinned(v:VertexInSkinned,@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->GO{let n=instances[ii];if((n.ids.z&1u)==0u){return GO(vec4f(2.0,2.0,2.0,1.0),vec3f(0.0),vec3f(0.0,1.0,0.0),v.attr,0u,0u,v.uv,v.vCol,v.uv1,1.0);}let sg=evSk(v,vi);let wp=xPos(n,sg.pos);let ws=(length(vec3f(n.m0.x,n.m1.x,n.m2.x))+length(vec3f(n.m0.y,n.m1.y,n.m2.y))+length(vec3f(n.m0.z,n.m1.z,n.m2.z)))*(1.0/3.0);return GO(u_frame.viewProj*vec4f(wp,1.0),wp,xNrm(n,sg.norm),v.attr,n.ids.y,n.ids.w,v.uv,v.vCol,v.uv1,ws);}