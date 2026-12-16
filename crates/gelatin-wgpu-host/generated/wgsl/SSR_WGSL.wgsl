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
fn directTm(c:vec3f,fc:vec2f,iv:vec2f,ex:f32,vg:f32,tm:u32)->vec3f{let v=fc*iv*2.0-1.0;return tonemap(c*max(ex,0.05)*clamp(1.0-dot(v,v)*vg,0.72,1.0),tm,fc);}@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;@group(0)@binding(1)var cT:texture_2d<f32>;@group(0)@binding(2)var dT:texture_depth_2d;@group(0)@binding(3)var sL:sampler;struct PostOut{@builtin(position)clip:vec4f,@location(0)uv:vec2f};@vertex fn vs_post(@builtin(vertex_index)v:u32)->PostOut{let p=vec2f(f32((v<<1u)&2u),f32(v&2u))*2.0-1.0;return PostOut(vec4f(p,0.0,1.0),vec2f(p.x*0.5+0.5,0.5-p.y*0.5));}
fn unpW(uv:vec2f,dz:f32)->vec3f{let h=u_frame.invViewProj*vec4f(uv.x*2.0-1.0,1.0-uv.y*2.0,dz,1.0);return h.xyz/max(h.w,1e-6);}
fn prjS(wp:vec3f)->vec3f{let h=u_frame.viewProj*vec4f(wp,1.0);let iw=1.0/max(h.w,1e-6);return vec3f(h.x*iw*0.5+0.5,0.5-h.y*iw*0.5,h.z*iw);}
@fragment fn fs_ssr(i:PostOut)->@location(0)vec4f{let vp=u_frame.viewport.xy;let mx=vec2i(vp)-vec2i(1);let fp=clamp(vec2i(i.uv*vp),vec2i(0),mx);
let d0=textureLoad(dT,fp,0);if(d0<=1e-6){return vec4f(0.0);}
let c0=textureLoad(cT,fp,0);let ssrW=clamp(c0.a-floor(c0.a*0.5)*2.0,0.0,1.0);if(ssrW<0.02){return vec4f(0.0);}
let np=u_frame.camRightNear.w;let fpl=u_frame.camUpFar.w;let z0=rzLin(d0,np,fpl);
let iv=u_frame.viewport.zw;let u0=(vec2f(fp)+0.5)*iv;let wp0=unpW(u0,d0);
let dL=textureLoad(dT,max(fp-vec2i(1,0),vec2i(0)),0);let dR=textureLoad(dT,min(fp+vec2i(1,0),mx),0);let dU=textureLoad(dT,max(fp-vec2i(0,1),vec2i(0)),0);let dD=textureLoad(dT,min(fp+vec2i(0,1),mx),0);
let zL=select(fpl,rzLin(dL,np,fpl),dL>1e-6);let zR=select(fpl,rzLin(dR,np,fpl),dR>1e-6);let zU=select(fpl,rzLin(dU,np,fpl),dU>1e-6);let zD=select(fpl,rzLin(dD,np,fpl),dD>1e-6);
// Guard thin silhouette edges AND non-planar curved-mesh facets using world-space dihedral normal coherence over +-3px!
// Flat/planar glossy floors, walls, mirrors & water have coplanarity == 1.000 at any angle; curved sculptures transition smoothly to IBL.
let dZx=min(abs(zR-z0),abs(zL-z0));let dZy=min(abs(zD-z0),abs(zU-z0));
let edgeGuard=1.0-smoothstep(max(z0*0.015,0.012),max(z0*0.055,0.05),max(dZx,dZy));if(edgeGuard<0.02){return vec4f(0.0);}
let wpL=unpW(u0-vec2f(iv.x,0.0),dL);let wpR=unpW(u0+vec2f(iv.x,0.0),dR);let wpU=unpW(u0-vec2f(0.0,iv.y),dU);let wpD=unpW(u0+vec2f(0.0,iv.y),dD);
let dx=select(wp0-wpL,wpR-wp0,abs(zR-z0)<abs(zL-z0));
let dy=select(wp0-wpU,wpD-wp0,abs(zD-z0)<abs(zU-z0));
let V=safeNormalize(u_frame.camPosTime.xyz-wp0,vec3f(0.0,0.0,1.0));var N=safeNormalize(cross(dy,dx),V);if(dot(N,V)<0.0){N=-N;}
let dL3=textureLoad(dT,max(fp-vec2i(3,0),vec2i(0)),0);let dR3=textureLoad(dT,min(fp+vec2i(3,0),mx),0);let dU3=textureLoad(dT,max(fp-vec2i(0,3),vec2i(0)),0);let dD3=textureLoad(dT,min(fp+vec2i(0,3),mx),0);
let wpL3=unpW(u0-vec2f(iv.x*3.0,0.0),dL3);let wpR3=unpW(u0+vec2f(iv.x*3.0,0.0),dR3);let wpU3=unpW(u0-vec2f(0.0,iv.y*3.0),dU3);let wpD3=unpW(u0+vec2f(0.0,iv.y*3.0),dD3);
let stepX=max(length(dx),1e-4)*3.0;let stepY=max(length(dy),1e-4)*3.0;
let devX=min(abs(dot(wpR3-wp0,N)),abs(dot(wpL3-wp0,N)))/stepX;
let devY=min(abs(dot(wpD3-wp0,N)),abs(dot(wpU3-wp0,N)))/stepY;
let curvGuard=1.0-smoothstep(0.025,0.095,max(devX,devY));if(curvGuard<0.02){return vec4f(0.0);}
let R=reflect(-V,N);let awayFade=1.0-smoothstep(0.55,0.92,dot(R,V));if(awayFade<0.02){return vec4f(0.0);}
let camD=length(u_frame.camPosTime.xyz-wp0);let rLen=clamp(camD*2.2,6.0,64.0);
let pStart=wp0+N*max(camD*0.008,0.025);
let tMin=max(camD*0.032,0.14);let rSpan=max(rLen-tMin,1.0);
let tJit=select(0.0,f32(u_frame.modeParams.w&15u)*0.61803399,u_frame.postParams.y>0.001);
let j0=fract(52.982919*fract(dot(i.clip.xy,vec2f(0.06711056,0.00583715)))+tJit);
let jAmp=select(0.28,0.60,u_frame.postParams.y>0.001);
var hit=false;var hitUv=vec2f(0.0);var tPrev=tMin;var tCur=tMin;
for(var st=0u;st<32u;st++){let f=(f32(st)+0.38+jAmp*j0)*(1.0/32.0);let t=tMin+(f*0.35+f*f*0.65)*rSpan;let sp=prjS(pStart+R*t);
if(sp.x<=0.002||sp.x>=0.998||sp.y<=0.002||sp.y>=0.998||sp.z<=1e-5||sp.z>=0.9999){break;}
let sz=textureLoad(dT,clamp(vec2i(sp.xy*vp),vec2i(0),mx),0);
if(sz>1e-6){let rz=rzLin(sp.z,np,fpl);let gz=rzLin(sz,np,fpl);let diff=rz-gz;let thk=max(0.22,gz*0.055+t*0.03);
if(diff>0.0&&diff<thk){tCur=t;hit=true;hitUv=sp.xy;break;}}
tPrev=t;}
if(!hit){return vec4f(0.0);}
var lo=tPrev;var hi=tCur;
for(var bi=0u;bi<5u;bi++){let md=0.5*(lo+hi);let sp=prjS(pStart+R*md);let sz=textureLoad(dT,clamp(vec2i(sp.xy*vp),vec2i(0),mx),0);
let rz=rzLin(sp.z,np,fpl);let gz=select(fpl,rzLin(sz,np,fpl),sz>1e-6);
if(rz>=gz){hi=md;hitUv=sp.xy;}else{lo=md;}}
let edge=smoothstep(0.0,0.12,min(min(hitUv.x,1.0-hitUv.x),min(hitUv.y,1.0-hitUv.y)));
let distFade=1.0-smoothstep(0.75,1.0,tCur/max(rLen,1e-4));
let fres=0.18+0.82*pow(clamp(1.0-max(dot(N,V),0.0),0.0,1.0),4.0);
// Preserve dielectric neutral Fresnel while tinting metallic reflections by surface chromaticity (prevents chalky gray blotches on bronze/gold).
let cPeak=max(c0.r,max(c0.g,c0.b));
let cTint=select(vec3f(1.0),clamp(c0.rgb/max(cPeak,0.05),vec3f(0.32),vec3f(1.0)),cPeak>0.015);
let metalTint=mix(vec3f(1.0),cTint,smoothstep(0.34,0.72,ssrW));
let col=clamp(textureSampleLevel(cT,sL,hitUv*max(u_frame.timeInfo.zw,vec2f(0.5)),0.0).rgb,vec3f(0.0),vec3f(14.0))*metalTint;
return vec4f(col,clamp(edge*distFade*awayFade*edgeGuard*curvGuard*fres*ssrW,0.0,1.0));}