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
fn directTm(c:vec3f,fc:vec2f,iv:vec2f,ex:f32,vg:f32,tm:u32)->vec3f{let v=fc*iv*2.0-1.0;return tonemap(c*max(ex,0.05)*clamp(1.0-dot(v,v)*vg,0.72,1.0),tm,fc);}struct DdgiCascadeDesc{anchorSpacing:vec4f,countsReloc:vec4f,scrollFlags:vec4i,biasHystMaxD:vec4f};struct DdgiCascadeUniform{cascades:array<DdgiCascadeDesc,2>,globalParams:vec4f};@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;@group(0)@binding(1)var<storage,read>materials:array<MaterialGpu>;@group(0)@binding(2)var albedoTex:texture_2d_array<f32>;@group(0)@binding(3)var normalTex:texture_2d_array<f32>;@group(0)@binding(4)var ormTex:texture_2d_array<f32>;@group(0)@binding(5)var texSampler:sampler;@group(0)@binding(6)var shadowMap:texture_depth_2d_array;@group(0)@binding(7)var shadowSampler:sampler_comparison;@group(0)@binding(8)var<storage,read>clusterLights:array<PointLightGpu>;@group(0)@binding(9)var<storage,read>clusterGrid:array<vec2u>;@group(0)@binding(10)var<storage,read>clusterIndices:array<u32>;@group(0)@binding(11)var hdriEnvTex:texture_2d<f32>;@group(0)@binding(12)var hdriIrrTex:texture_2d<f32>;@group(0)@binding(13)var hdriSampler:sampler;@group(0)@binding(14)var extAlbedoTex:texture_2d_array<f32>;@group(0)@binding(15)var extNormalTex:texture_2d_array<f32>;@group(0)@binding(16)var extOrmTex:texture_2d_array<f32>;@group(0)@binding(17)var<storage,read>matExt:array<vec4f>;@group(0)@binding(18)var<uniform>localShadowMats:array<mat4x4f,12>;@group(0)@binding(19)var localShadowMap:texture_depth_2d_array;@group(0)@binding(23)var ddgiIrrArray:texture_2d_array<f32>;@group(0)@binding(24)var ddgiDistStateArray:texture_2d_array<f32>;@group(0)@binding(25)var<uniform>u_ddgi:DdgiCascadeUniform;struct PbrVsOut{@builtin(position)clip:vec4f,@location(0)worldPos:vec3f,@location(1)worldNorm:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f,@location(4)worldRad:vec3f,@location(5)@interpolate(flat)materialId:u32,@location(6)@interpolate(flat)pickId:u32,@location(7)@interpolate(flat)instSeed:f32};
const VOGEL8=array<vec2f,8>(vec2f(0.25,0.0),vec2f(-0.319290,0.292496),vec2f(0.048872,-0.556877),vec2f(0.402446,0.524916),vec2f(-0.738513,-0.130759),vec2f(0.699605,-0.445031),vec2f(-0.234119,0.870453),vec2f(-0.446008,-0.859405));
fn sPcf(wp:vec3f,N:vec3f,fc:vec2f,dx:vec3f,dy:vec3f,sv:mat4x4f,ly:i32,nb:f32,db:f32,fs:f32)->vec2f{
let nl=clamp(dot(N,u_frame.sunDirPower.xyz),0.0,1.0);let sc=sv*vec4f(wp+N*(nb*(1.0+1.5*(1.0-nl))),1.0);let sp=sc.xyz/max(sc.w,1e-6);let su=vec2f(sp.x*0.5+0.5,0.5-sp.y*0.5);
let mg=min(min(su.x,1.0-su.x),min(su.y,1.0-su.y));if(mg<=0.004||sp.z<=0.0||sp.z>=1.0){return vec2f(1.0,0.0);}
let sz=max(u_frame.shadowParams.x,256.0);let texel=1.0/sz;
let rd=clamp(sp.z-db*(1.0+1.2*(1.0-nl)),0.0,1.0);let ra=fract(52.982919*fract(dot(fc,vec2f(0.06711056,0.00583715))))*TWO_PI;
let c0=cos(ra);let s0=sin(ra);
// Far cascade (ly > 0): fast 4-tap IGN-rotated Vogel disk PCF (skips blocker search & receiver-plane mat4!).
if(ly>0){let fr=fs*texel;let ca=c0*fr;let sa=s0*fr;var vs=0.0;for(var i=0u;i<4u;i++){let o=VOGEL8[i*2u];let d=vec2f(o.x*ca-o.y*sa,o.x*sa+o.y*ca);vs+=textureSampleCompareLevel(shadowMap,shadowSampler,clamp(su+d,vec2f(0.001),vec2f(0.999)),ly,rd);}return vec2f(vs*0.25,smoothstep(0.004,0.08,mg));}
var blk=0.0;var bCnt=0.0;let sr=fs*1.5*texel;let szi=i32(sz)-1;
for(var b=0u;b<4u;b++){let bo=VOGEL8[b*2u+1u];let bu=clamp(su+vec2f(bo.x*c0-bo.y*s0,bo.x*s0+bo.y*c0)*sr,vec2f(0.001),vec2f(0.999));
let bd=textureLoad(shadowMap,clamp(vec2i(bu*sz),vec2i(0),vec2i(szi)),ly,0);if(bd<rd){blk+=bd;bCnt+=1.0;}}
// Uniformly lit or deeply occluded interior: 4-tap rotated Vogel PCF without receiver-plane mat4 overhead; full 8-tap PCSS on penumbra edges!
if(bCnt<0.5||bCnt>3.5){let fr=fs*texel;let ca=c0*fr;let sa=s0*fr;var vs=0.0;for(var i=0u;i<4u;i++){let o=VOGEL8[i*2u];let d=vec2f(o.x*ca-o.y*sa,o.x*sa+o.y*ca);vs+=textureSampleCompareLevel(shadowMap,shadowSampler,clamp(su+d,vec2f(0.001),vec2f(0.999)),ly,rd);}return vec2f(vs*0.25,smoothstep(0.004,0.08,mg));}
let dsx=(sv*vec4f(dx,0.0)).xyz;let dsy=(sv*vec4f(dy,0.0)).xyz;let det=dsx.x*dsy.y-dsx.y*dsy.x;
var rpB=vec2f(0.0);if(abs(det)>1e-9){rpB=clamp(vec2f(dsy.y*dsx.z-dsx.y*dsy.z,dsx.x*dsy.z-dsy.x*dsx.z)/det,vec2f(-8.0),vec2f(8.0));}
let pen=clamp(((rd-blk/bCnt)/max(blk/bCnt,0.02))*18.0,0.35,2.2);
let fr=fs*pen*texel;let ca=c0*fr;let sa=s0*fr;var vs=0.0;
for(var i=0u;i<8u;i++){let o=VOGEL8[i];let d=vec2f(o.x*ca-o.y*sa,o.x*sa+o.y*ca);let rdi=clamp(rd+clamp(dot(d,rpB),-0.004,0.004),0.0,1.0);
vs+=textureSampleCompareLevel(shadowMap,shadowSampler,clamp(su+d,vec2f(0.001),vec2f(0.999)),ly,rdi);}
return vec2f(vs*0.125,smoothstep(0.004,0.08,mg));}
fn evSh(wp:vec3f,N:vec3f,fc:vec2f,dx:vec3f,dy:vec3f)->f32{let st=u_frame.shadowParams.w;if(!G4_SHADOW||st<=0.001){return 1.0;}let sd=u_frame.shadowCascade.x;if(sd>=1e8){let c0=sPcf(wp,N,fc,dx,dy,u_frame.shadowViewProj0,0,u_frame.shadowParams.y,u_frame.shadowParams.z,2.4);return mix(1.0,mix(1.0,c0.x,c0.y),st);}let vd=dot(wp-u_frame.camPosTime.xyz,u_frame.camFwdFov.xyz);let cw=1.0-smoothstep(sd-max(u_frame.shadowCascade.w,0.01),sd,vd);
var c0=vec2f(1.0,0.0);if(cw>0.001){c0=sPcf(wp,N,fc,dx,dy,u_frame.shadowViewProj0,0,u_frame.shadowParams.y,u_frame.shadowParams.z,2.4);}let w0=c0.y*cw;if(w0>=0.999){return mix(1.0,c0.x,st);}
let c1=sPcf(wp,N,fc,dx,dy,u_frame.shadowViewProj1,1,u_frame.shadowCascade.y,u_frame.shadowCascade.z,2.6);return mix(1.0,mix(mix(1.0,c1.x,c1.y),c0.x,w0),st);}
fn evLocSh(wp:vec3f,N:vec3f,shC:f32,lp:vec3f)->f32{
if(abs(shC)<0.5){return 1.0;}
var idx:u32=0u;
if(shC>0.5){idx=min(u32(round(shC))-1u,11u);}
else{let bs=u32(round(-shC))-1u;let dv=wp-lp;let av=abs(dv);var fc:u32=4u;
if(av.x>=av.y&&av.x>=av.z){fc=select(1u,0u,dv.x>=0.0);}else if(av.y>=av.x&&av.y>=av.z){fc=select(3u,2u,dv.y>=0.0);}else{fc=select(5u,4u,dv.z>=0.0);}
idx=min(bs+fc,11u);}
let sc=localShadowMats[idx]*vec4f(wp+N*0.035,1.0);if(sc.w<=1e-4){return 1.0;}
let sp=sc.xyz/sc.w;let su=vec2f(sp.x*0.5+0.5,0.5-sp.y*0.5);
if(su.x<=0.002||su.x>=0.998||su.y<=0.002||su.y>=0.998||sp.z<=0.0||sp.z>=1.0){return 1.0;}
let rd=clamp(sp.z-0.0018,0.0,1.0);let o=1.5/512.0;
let s0=textureSampleCompareLevel(localShadowMap,shadowSampler,clamp(su+vec2f(-o,-o),vec2f(0.001),vec2f(0.999)),i32(idx),rd);
let s1=textureSampleCompareLevel(localShadowMap,shadowSampler,clamp(su+vec2f(o,-o),vec2f(0.001),vec2f(0.999)),i32(idx),rd);
let s2=textureSampleCompareLevel(localShadowMap,shadowSampler,clamp(su+vec2f(-o,o),vec2f(0.001),vec2f(0.999)),i32(idx),rd);
let s3=textureSampleCompareLevel(localShadowMap,shadowSampler,clamp(su+vec2f(o,o),vec2f(0.001),vec2f(0.999)),i32(idx),rd);
return(s0+s1+s2+s3)*0.25;}
fn cotF(N:vec3f,dx:vec3f,dy:vec3f,ux:vec2f,uy:vec2f)->mat3x3f{let p2=cross(dy,N);let p1=cross(N,dx);let T=-(p2*ux.x+p1*uy.x);let B=p2*ux.y+p1*uy.y;let im=inverseSqrt(max(max(dot(T,T),dot(B,B)),1e-30));return mat3x3f(T*im,B*im,N);}
struct BrdfPrep{diffAlb:vec3f,F0:vec3f,ms:vec3f,a:f32,a2:f32,nv:f32,nvGgx:f32,ab:vec2f,ca2:f32,nvCoat:f32,shC:vec3f,shR:f32,shM:f32,irK:f32,irF:vec3f};
fn prepBrdf(al:vec3f,rg:f32,mt:f32,F0:vec3f,nv:f32,cr:f32,shC:vec3f,shR:f32,shM:f32,irK:f32,irF:vec3f)->BrdfPrep{let a=max(rg*rg,0.0025);let a2=a*a;let ab=envBrdfAB(rg,nv);let ms=vec3f(1.0)+F0*(1.0/max(ab.x+ab.y,0.05)-1.0);let ca=max(cr*cr,0.0025);let ca2=ca*ca;return BrdfPrep((1.0-mt)*al*INV_PI,F0,ms,a,a2,nv,sqrt(nv*nv*(1.0-a2)+a2),ab,ca2,sqrt(nv*nv*(1.0-ca2)+ca2),shC,shR,shM,irK,irF);}
fn evalBrdfFast(N:vec3f,T:vec3f,B:vec3f,V:vec3f,L:vec3f,nlRaw:f32,bp:BrdfPrep,al:vec3f,mt:f32,an:f32,cc:f32,ss:f32,shn:f32)->vec3f{
var o=vec3f(0.0);let nl=max(nlRaw,0.0);
if(nl>0.0){let H=safeNormalize(V+L,N);let nh=max(dot(N,H),0.0);let vh=max(dot(V,H),0.0);let x=1.0-vh;let x2=x*x;let x5=x2*x2*x;var F=bp.F0+(vec3f(1.0)-bp.F0)*x5;if(G4_KHR_EXT&&bp.irK>0.001){F=mix(F,bp.irF,bp.irK);}var sp:vec3f;
if(G4_ANISO&&abs(an)>0.02){let ax=clamp(bp.a*(1.0+an),0.003,1.0);let ay=clamp(bp.a*(1.0-an),0.003,1.0);sp=F*(dAn(dot(T,H),dot(B,H),nh,ax,ay)*vAn(dot(T,V),dot(B,V),bp.nv,dot(T,L),dot(B,L),nl,ax,ay))*bp.ms;}
else{let dd=nh*nh*(bp.a2-1.0)+1.0;let D=bp.a2/max(PI*dd*dd,1e-7);let Vg=0.5/max(nl*bp.nvGgx+bp.nv*sqrt(nl*nl*(1.0-bp.a2)+bp.a2),1e-5);sp=F*(D*Vg)*bp.ms;}
var ly=((vec3f(1.0)-F)*bp.diffAlb+sp)*nl;
if(G4_KHR_EXT&&bp.shM>0.001){ly=ly*(1.0-bp.shM*max(eSh(bp.nv,bp.shR),eSh(nl,bp.shR)))+bp.shC*(dCh(bp.shR,nh)*vSh(bp.nv,nl)*nl);}
else if(shn>0.005){let shF=pow(1.0-nh,3.0)*shn;ly=ly*(1.0-shF*0.35)+vec3f(shF*0.42*nl*INV_PI);}
if(G4_COAT&&cc>0.005){let fc=(0.04+0.96*x5)*cc;let cd=nh*nh*(bp.ca2-1.0)+1.0;let Dc=bp.ca2/max(PI*cd*cd,1e-7);let Vc=0.5/max(nl*bp.nvCoat+bp.nv*sqrt(nl*nl*(1.0-bp.ca2)+bp.ca2),1e-5);ly=ly*(1.0-fc)+vec3f(fc*(Dc*Vc)*nl);}o+=ly;}
if(G4_SSS&&ss>0.005){o+=al*(ss*(max((nlRaw+0.55)/1.55,0.0)*0.25+pow(max(dot(V,-L),0.0),3.0)*0.65)*INV_PI*(1.0-mt));}return o;}
fn evPt(lt:PointLightGpu,wp:vec3f,Ng:vec3f,N:vec3f,T:vec3f,B:vec3f,V:vec3f,al:vec3f,rg:f32,mt:f32,an:f32,cc:f32,cr:f32,ss:f32,recSh:bool,F0:vec3f,shn:f32)->vec3f{
return evPtFast(lt,wp,Ng,N,T,B,V,prepBrdf(al,rg,mt,F0,max(dot(N,V),1e-4),cr,vec3f(0.0),0.5,0.0,0.0,F0),al,mt,an,cc,ss,recSh,shn);}
fn evPtFast(lt:PointLightGpu,wp:vec3f,Ng:vec3f,N:vec3f,T:vec3f,B:vec3f,V:vec3f,bp:BrdfPrep,al:vec3f,mt:f32,an:f32,cc:f32,ss:f32,recSh:bool,shn:f32)->vec3f{
if(lt.spotExtra.w<0.5){return vec3f(0.0);}
if(lt.spotExtra.w>1.5){let Ld=safeNormalize(-lt.dirCos.xyz,vec3f(0.0,1.0,0.0));return evalBrdfFast(N,T,B,V,Ld,dot(N,Ld),bp,al,mt,an,cc,ss,shn)*(lt.colorPower.rgb*lt.colorPower.w);}
let tl=lt.posRange.xyz-wp;let d2=dot(tl,tl);let rn=max(lt.posRange.w,0.25);let rn2=rn*rn;if(d2>=rn2){return vec3f(0.0);}
let L=tl*inverseSqrt(max(d2,1e-4));if(dot(N,L)<=0.0&&!(G4_SSS&&ss>0.005)){return vec3f(0.0);}
let rr=d2/rn2;let wn=max(1.0-rr*rr,0.0);var at=(lt.colorPower.w*wn*wn)/(d2+max(lt.spotExtra.y*lt.spotExtra.y,0.08));
if(lt.dirCos.w>-1.5){at*=smoothstep(lt.dirCos.w,max(lt.spotExtra.x,lt.dirCos.w+0.001),dot(-L,safeNormalize(lt.dirCos.xyz,vec3f(0.0,-1.0,0.0))));}
if(at<=1e-4){return vec3f(0.0);}
if(G4_LAMP_SHADOWS&&recSh&&abs(lt.spotExtra.z)>0.5){at*=evLocSh(wp,Ng,lt.spotExtra.z,lt.posRange.xyz);}
return evalBrdfFast(N,T,B,V,L,dot(N,L),bp,al,mt,an,cc,ss,shn)*(lt.colorPower.rgb*at);}
fn uvMask(mid:u32)->u32{let b=mid*14u;if(b+13u>=arrayLength(&matExt)){return 0u;}return u32(round(matExt[b+1u].w));}
fn slotPick(uv:vec2f,uv1:vec2f,mid:u32,slot:u32)->vec2f{return select(uv,uv1,((uvMask(mid)>>slot)&1u)!=0u);}
fn matSlotUvD(d:vec2f,us:f32,mid:u32,slot:u32)->vec2f{let b=mid*14u;if(b+13u>=arrayLength(&matExt)){return d*us;}let k=b+min(slot,5u)*2u;let s=matExt[k].zw;let r=matExt[k+1u].xy;let p=d*s;return vec2f(p.x*r.x+p.y*r.y,p.y*r.x-p.x*r.y);}
fn wrap1(v:f32,md:u32,edge:f32)->f32{let h=clamp(edge,0.001,0.5);if(md==1u){return clamp(v,h,1.0-h);}if(md==2u){return clamp(1.0-abs(v-2.0*floor(v*0.5)-1.0),h,1.0-h);}return v;}
fn matSlotUv(uv:vec2f,us:f32,mid:u32,slot:u32,edge:f32)->vec2f{let p=matSlotUvD(uv,us,mid,slot);let b=mid*14u;if(b+13u>=arrayLength(&matExt)){return p;}let k=b+min(slot,5u)*2u;let q=p+matExt[k].xy;let wm=u32(round(max(matExt[b+1u].z,0.0)));return vec2f(wrap1(q.x,wm&3u,edge),wrap1(q.y,(wm>>2u)&3u,edge));}
fn matUvD(d:vec2f,us:f32,mid:u32)->vec2f{return matSlotUvD(d,us,mid,0u);}
fn matUv(uv:vec2f,us:f32,mid:u32,edge:f32)->vec2f{return matSlotUv(uv,us,mid,0u,edge);}
fn ddgiSample2(wp:vec3f,N:vec3f,V:vec3f,fb:vec3f)->vec3f{/*G4_DDGI_FN*/return fb;}
fn shadePbrSurfaceEx(i:PbrVsOut,m:MaterialGpu,Ng:vec3f,N:vec3f,dx:vec3f,dy:vec3f,ux:vec2f,uy:vec2f,alIn:vec3f,rgIn:f32,mt:f32,ccIn:f32,crIn:f32,ao:f32,em:vec3f,vT:vec3f,vB:vec3f,hasVT:bool,anMap:vec3f)->vec4f{
var al=alIn;var rg=clamp(rgIn,0.03,0.98);var cc=ccIn;var cr=crIn;
let wetOn=(u_frame.modeParams.w&(1u<<27u))!=0u;
if(wetOn){let wl=u_frame.waterWind.x;let relY=i.worldPos.y-wl;let bandH=max(f32((u_frame.modeParams.w>>28u)&15u)*0.2,0.35);
let swash=bandH*(0.65+0.35*vn2(i.worldPos.xz*0.14)+0.16*sin(u_frame.camPosTime.w*1.15+i.worldPos.x*0.11+i.worldPos.z*0.08));
let wet=1.0-smoothstep(0.02,swash,relY);
if(wet>0.001){let diel=1.0-mt;let subB=smoothstep(0.0,-0.85,relY);
al*=mix(vec3f(1.0),mix(vec3f(0.36,0.37,0.39),vec3f(0.55,0.58,0.61),subB),wet*diel);
let film=wet*smoothstep(-0.12,0.06,relY)*diel;
rg=mix(rg,min(rg,0.07),film*0.88);rg=mix(rg,min(rg,0.36),wet*subB*diel*0.45);
cc=max(cc,film*0.65);cr=mix(cr,0.05,film);}}
if(G4_VIEWS&&u_frame.modeParams.y!=0u){return evalAov(u_frame.modeParams.y,al,N,rg,i.attr.x,ao,i.clip.z,i.pickId,u_frame);}
let mf0=u32(round(max(m.windFlags.w,0.0)));
if((mf0&4u)!=0u){return vec4f(max(al+em,vec3f(0.0)),0.0);}
let ior=max(m.metalClearcoat.w,1.0);let dF0=pow((ior-1.0)/(ior+1.0),2.0);let F0=mix(vec3f(dF0),al,mt);let shn=f32((u32(round(max(m.windFlags.z,0.0)))>>8u)&255u)*(1.0/255.0);
var an=clamp(m.wearColorAniso.w,-0.95,0.95);var T=vec3f(1.0,0.0,0.0);var B=vec3f(0.0,0.0,1.0);
if(G4_ANISO&&abs(an)>0.02){let ag=m.anisoParams.y;var aD=vec2f(cos(ag),sin(ag));
if(G4_KHR_EXT&&(mf0&1048576u)!=0u){let ad=anMap.xy*2.0-1.0;aD=vec2f(aD.x*ad.x-aD.y*ad.y,aD.y*ad.x+aD.x*ad.y);an=clamp(an*anMap.b,-0.95,0.95);}
let am=u32(round(max(m.anisoParams.x,0.0)));var rt=vec3f(1.0,0.0,0.0);
if(am==1u||am==2u){let rc=i.worldRad-N*dot(i.worldRad,N);let px2=max(dot(dx,dx)+dot(dy,dy),1e-10);an*=smoothstep(0.25,4.0,dot(rc,rc)/px2);rt=select(rc,cross(N,rc),am==1u);}
else if(G4_KHR_EXT&&hasVT){rt=vT;}else{rt=cotF(Ng,dx,dy,ux,uy)[0];}
T=safeNormalize(rt-N*dot(rt,N),safeNormalize(cross(select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(N.y)>0.9),N),vec3f(1.0,0.0,0.0)));
B=select(cross(N,T),safeNormalize(vB-N*dot(vB,N),cross(N,T)),G4_KHR_EXT&&hasVT&&am==0u);
let t2=safeNormalize(T*aD.x+B*aD.y,T);B=cross(N,t2);T=t2;}
let V=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,vec3f(0.0,0.0,1.0));let nv=max(dot(N,V),1e-4);let sd=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));let ss=m.absorptionSss.w;
var shC=vec3f(0.0);var shR=0.5;var shM=0.0;var irK=0.0;var irF=F0;
if(G4_KHR_EXT){let extB=i.materialId*14u;if(extB+13u<arrayLength(&matExt)){let se=matExt[extB+12u];shC=se.rgb;shR=clamp(se.w,0.07,1.0);shM=max(shC.r,max(shC.g,shC.b));let ie=matExt[extB+13u];irK=ie.x;if(irK>0.001){irF=evalIrid(1.0,ie.y,nv,ie.w,F0);}}}
let recSh=i.instSeed>=-0.0005;
var sh=1.0;if(recSh&&(dot(N,sd)>0.0||(G4_SSS&&ss>0.005))){sh=evSh(i.worldPos,Ng,i.clip.xy,dx,dy);}
sh*=mix(1.0,smoothstep(0.12,0.68,ao),0.35*(1.0-max(dot(N,sd),0.0)));
let bp=prepBrdf(al,rg,mt,F0,nv,cr,shC,shR,shM,irK,irF);
var dirRd=evalBrdfFast(N,T,B,V,sd,dot(N,sd),bp,al,mt,an,cc,ss,shn)*(u_frame.sunColorAmb.rgb*(u_frame.sunDirPower.w*sh));
if(G4_BOXES&&u_frame.modeParams.x==5u&&u_frame.hdriParams.w<=0.75){dirRd+=evalBoxes(N,T,B,V,al,rg,mt,an,cc,cr,irK,irF,shC,shR,shM,u_frame);}
let tl=min(u_frame.modeParams.z,256u);
if(!G4_LAMPS){}else if(!G4_MANY_LAMPS||tl<=8u){for(var li=0u;li<tl;li++){dirRd+=evPtFast(u_frame.lights[li],i.worldPos,Ng,N,T,B,V,bp,al,mt,an,cc,ss,recSh,shn);}}
else{let uv=clamp(i.clip.xy*u_frame.viewport.zw,vec2f(0.0),vec2f(0.999999));let zn=max(u_frame.camRightNear.w,0.01);let zf=max(u_frame.camUpFar.w,zn+1.0);
let lz=rzLin(i.clip.z,zn,zf);let m0=clusterGrid[4608u];let m1=clusterGrid[4609u];
let zBiasRaw=bitcast<f32>(m0.x);let zFarRaw=bitcast<f32>(m0.y);let useM=zFarRaw>zBiasRaw&&zBiasRaw>=0.005;
let zBias=select(zn,zBiasRaw,useM);let zFar=select(zf,zFarRaw,useM);
let zScale=select(31.0/log(max(zFar/max(zBias,0.01),1.001)),bitcast<f32>(m1.x),useM);
if(!useM||m1.y!=0u||lz<=zFar){let cz=select(min(1u+u32(max(log(max(lz/max(zBias,0.01),1.0))*zScale,0.0)),31u),0u,lz<zBias);
let cl=clusterGrid[min(u32(uv.x*16.0),15u)+min(u32(uv.y*9.0),8u)*16u+cz*144u];
let cn=min(cl.y,64u);for(var ci=0u;ci<cn;ci++){dirRd+=evPtFast(clusterLights[clusterIndices[cl.x+ci]],i.worldPos,Ng,N,T,B,V,bp,al,mt,an,cc,ss,recSh,shn);}}}
let ap=max(u_frame.sunColorAmb.w,0.05);let hInt=u_frame.hdriParams.x;let hRot=u_frame.hdriParams.y;let hMip=u_frame.hdriParams.z;
let hAct=u_frame.hdriParams.w>0.75;let skyBaked=!hAct&&G4_SKY&&u_frame.hdriParams.w>0.25;let useEnvTex=hAct||skyBaked;
var di=vec3f(0.0);if(useEnvTex){di=textureSampleLevel(hdriIrrTex,hdriSampler,hdriUv(N,hRot),0.0).rgb*hInt;}
else if((!G4_SKY||(G4_STUDIO&&u_frame.modeParams.x==5u))){di=mix(vec3f(0.07,0.08,0.1),vec3f(0.28,0.3,0.34),clamp(N.y*0.5+0.5,0.0,1.0));}
else{let su=evalAtmosphereBase(vec3f(N.x*0.5,max(N.y*0.7+0.3,0.08),N.z*0.5),u_frame);di=mix(u_frame.groundFog.rgb*(0.28+0.35*max(sd.y,0.05)),mix(u_frame.skyHorizon.rgb*0.72,su,0.55),smoothstep(-0.35,0.85,N.y));}
if(G4_DDGI&&u_ddgi.globalParams.x>0.5){di=ddgiSample2(i.worldPos,N,V,di);}
let ambScale=select(ap,1.0,hAct);
let FssEss=(F0*bp.ab.x+vec3f(bp.ab.y))*bp.ms;let FssE=select(FssEss,mix(FssEss,irF*clamp(1.0-0.55*rg,0.25,1.0),irK),G4_KHR_EXT&&irK>0.001);
var indRd=max(vec3f(1.0)-FssE,vec3f(0.0))*(1.0-mt)*al*di*(ambScale*ao);
var R=reflect(-V,N);if(G4_ANISO&&abs(an)>0.02){let bd=select(T,B,an>0.0);R=reflect(-V,safeNormalize(mix(N,safeNormalize(cross(cross(V,bd),bd),N),abs(an)*0.45),N));}
let so=clamp(pow(nv+ao,exp2(-16.0*rg-1.0))-1.0+ao,0.05,1.0);
var spEnv=vec3f(0.0);
if(useEnvTex){spEnv=textureSampleLevel(hdriEnvTex,hdriSampler,hdriUv(R,hRot),clamp(rg*hMip,0.0,hMip)).rgb*hInt;}
else{spEnv=skyMirror(R,rg,clamp(rg*rg*1.15,0.0,1.0),u_frame);}
indRd+=spEnv*FssE*(ambScale*so);
if(G4_KHR_EXT&&shM>0.001){let ev=eSh(nv,shR);let srE=max(shR,0.5);var shEnv=vec3f(0.0);if(useEnvTex){shEnv=textureSampleLevel(hdriEnvTex,hdriSampler,hdriUv(R,hRot),clamp(srE*hMip,0.0,hMip)).rgb*hInt;}else{shEnv=skyMirror(R,srE,0.85,u_frame);}indRd=indRd*(1.0-shM*ev)+shC*ev*shEnv*(ambScale*so);}
if(G4_COAT&&cc>0.005){let ccF=fSch(nv,vec3f(0.04)).r*cc;indRd*=(1.0-ccF);let Rcc=reflect(-V,N);var ccEnv=vec3f(0.0);if(useEnvTex){ccEnv=textureSampleLevel(hdriEnvTex,hdriSampler,hdriUv(Rcc,hRot),clamp(cr*hMip,0.0,hMip)).rgb*hInt;}else{ccEnv=skyMirror(Rcc,cr,cr*cr,u_frame);}indRd+=ccEnv*envBrdf(vec3f(0.04),cr,nv)*(cc*ambScale*so);}
let totPreFog=max(dirRd+indRd+em,vec3f(0.0));
let indLum=dot(max(indRd,vec3f(0.0)),vec3f(0.2126,0.7152,0.0722));
let totLum=dot(totPreFog,vec3f(0.2126,0.7152,0.0722));
let indShare=clamp(indLum/max(totLum,1e-5),0.0,1.0);
var rd=applyAerialFog(totPreFog,i.worldPos,u_frame);
if(G4_FOG&&u_frame.modeParams.x!=5u&&u_frame.skyHorizon.w>1e-5){let tf=i.worldPos-u_frame.camPosTime.xyz;let ds=length(tf);let hRef=clamp(0.85/max(u_frame.skyHorizon.w,1e-4),180.0,u_frame.camUpFar.w*0.92);let hLo=select(min(u_frame.camUpFar.w*0.42,hRef*0.45),min(u_frame.camUpFar.w*0.45,1800.0),wetOn);let hHi=select(min(u_frame.camUpFar.w*0.92,hRef),min(u_frame.camUpFar.w*0.92,7600.0),wetOn);let ht=smoothstep(hLo,hHi,ds);if(ht>1e-4){rd=mix(rd,evalSkyRadiance(tf/max(ds,1e-4),u_frame,false),ht);}}
let ssrW=clamp((1.0-smoothstep(0.04,0.48,rg))*max(mix(0.32,1.0,mt),cc*0.85),0.0,1.0);
let outA=select(indShare,floor(indShare*15.0+0.5)*2.0+ssrW,u_frame.postParams.x>0.001);
return vec4f(max(rd,vec3f(0.0)),outA);}
fn shadePbrSurface(i:PbrVsOut,m:MaterialGpu,Ng:vec3f,N:vec3f,dx:vec3f,dy:vec3f,ux:vec2f,uy:vec2f,alIn:vec3f,rgIn:f32,mt:f32,ccIn:f32,crIn:f32,ao:f32,em:vec3f)->vec4f{return shadePbrSurfaceEx(i,m,Ng,N,dx,dy,ux,uy,alIn,rgIn,mt,ccIn,crIn,ao,em,vec3f(1.0,0.0,0.0),vec3f(0.0,0.0,1.0),false,vec3f(1.0,0.5,1.0));}

struct VisUniforms {
  geomOff: vec4u,   // x=qVertWordOff, y=mVertWordOff, z=mTriWordOff, w=descWordOff
  dynOff: vec4u,    // x=instWordOff, y=prevInstWordOff, z=infoWordOff, w=matWordOff
  screen: vec4f,    // x=width, y=height, z=1/width, w=1/height
  cfg: vec4u,       // x=vizMode, y=useOwnMat, z=hasOwnTex, w=targetMatId
  pass2Base: vec4u, // x=clusterBaseOffset (0 for Pass 1, pass1Count for Pass 2)
};

@group(1)@binding(0) var<uniform> u_vis: VisUniforms;
@group(1)@binding(1) var<storage,read> geomSlab: array<u32>;
@group(1)@binding(2) var<storage,read> dynSlab: array<u32>;
@group(1)@binding(3) var<storage,read> visList: array<vec2u>;
@group(1)@binding(4) var visTex: texture_2d<u32>;
@group(1)@binding(5) var ownAlbedoTex: texture_2d_array<f32>;
@group(1)@binding(6) var ownNormalTex: texture_2d_array<f32>;
@group(1)@binding(7) var ownOrmTex: texture_2d_array<f32>;

fn qOctDecode(packed: u32) -> vec3f {
  let e = unpack2x16snorm(packed);
  var v = vec3f(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
  if (v.z < 0.0) {
    let sx = select(-1.0, 1.0, v.x >= 0.0);
    let sy = select(-1.0, 1.0, v.y >= 0.0);
    v = vec3f((1.0 - abs(v.y)) * sx, (1.0 - abs(v.x)) * sy, v.z);
  }
  return safeNormalize(v, vec3f(0.0, 1.0, 0.0));
}
struct UnpackedVert {
  pos: vec3f,
  norm: vec3f,
  uv: vec2f,
  attr: vec4f,
};
fn readQuantPos(baseWord: u32, vIdx: u32, bMin: vec3f, bExt: f32) -> vec3f {
  let o = baseWord + vIdx * 4u;
  let w0 = geomSlab[o];
  let w1 = geomSlab[o + 1u];
  let sc = bExt * (1.0 / 65535.0);
  return bMin + vec3f(f32(w0 & 0xffffu), f32(w0 >> 16u), f32(w1 & 0xffffu)) * sc;
}
fn readQuantVert(baseWord: u32, vIdx: u32, bMin: vec3f, bExt: f32) -> UnpackedVert {
  let o = baseWord + vIdx * 4u;
  let w0 = geomSlab[o];
  let w1 = geomSlab[o + 1u];
  let w2 = geomSlab[o + 2u];
  let w3 = geomSlab[o + 3u];
  let sc = bExt * (1.0 / 65535.0);
  let pos = bMin + vec3f(f32(w0 & 0xffffu), f32(w0 >> 16u), f32(w1 & 0xffffu)) * sc;
  let ex = unpack4x8unorm(w1);
  let norm = qOctDecode(w2);
  let uv = unpack2x16float(w3);
  return UnpackedVert(pos, norm, uv, vec4f(ex.z, ex.w, 0.0, 1.0));
}
fn readMat4x3Pos(baseWord: u32, p: vec3f) -> vec3f {
  let q = vec4f(p, 1.0);
  let r0 = vec4f(bitcast<f32>(dynSlab[baseWord]), bitcast<f32>(dynSlab[baseWord + 1u]), bitcast<f32>(dynSlab[baseWord + 2u]), bitcast<f32>(dynSlab[baseWord + 3u]));
  let r1 = vec4f(bitcast<f32>(dynSlab[baseWord + 4u]), bitcast<f32>(dynSlab[baseWord + 5u]), bitcast<f32>(dynSlab[baseWord + 6u]), bitcast<f32>(dynSlab[baseWord + 7u]));
  let r2 = vec4f(bitcast<f32>(dynSlab[baseWord + 8u]), bitcast<f32>(dynSlab[baseWord + 9u]), bitcast<f32>(dynSlab[baseWord + 10u]), bitcast<f32>(dynSlab[baseWord + 11u]));
  return vec3f(dot(r0, q), dot(r1, q), dot(r2, q));
}
fn readMat4x3Norm(baseWord: u32, n: vec3f) -> vec3f {
  let a = vec3f(bitcast<f32>(dynSlab[baseWord]), bitcast<f32>(dynSlab[baseWord + 1u]), bitcast<f32>(dynSlab[baseWord + 2u]));
  let b = vec3f(bitcast<f32>(dynSlab[baseWord + 4u]), bitcast<f32>(dynSlab[baseWord + 5u]), bitcast<f32>(dynSlab[baseWord + 6u]));
  let c = vec3f(bitcast<f32>(dynSlab[baseWord + 8u]), bitcast<f32>(dynSlab[baseWord + 9u]), bitcast<f32>(dynSlab[baseWord + 10u]));
  let x = cross(b, c);
  let y = cross(c, a);
  let z = cross(a, b);
  return safeNormalize(vec3f(dot(x, n), dot(y, n), dot(z, n)) * select(1.0, -1.0, dot(a, x) < 0.0), vec3f(0.0, 1.0, 0.0));
}
fn readAssetQuantBounds(infoOff: u32, aIdx: u32) -> vec4f {
  let bo = infoOff + aIdx * 48u + 8u;
  return vec4f(bitcast<f32>(dynSlab[bo]), bitcast<f32>(dynSlab[bo + 1u]), bitcast<f32>(dynSlab[bo + 2u]), bitcast<f32>(dynSlab[bo + 3u]));
}


struct VisBary {
  lambda: vec3f,
  ddx: vec3f,
  ddy: vec3f,
  depth: f32,
  ff: bool,
};

// Homogeneous 3x3 cofactor perspective-correct barycentrics + exact analytic d/dx & d/dy
// (near-plane clipping proof — zero 1/w singularities even when a vertex has w <= 0!).
fn computePerspBary(c0: vec4f, c1: vec4f, c2: vec4f, ndcPos: vec2f, invScreen: vec2f) -> VisBary {
  let k0 = cross(c1.xyw, c2.xyw);
  let k1 = cross(c2.xyw, c0.xyw);
  let k2 = cross(c0.xyw, c1.xyw);
  let q = vec3f(ndcPos, 1.0);
  let wL = vec3f(dot(k0, q), dot(k1, q), dot(k2, q));
  let sumW = wL.x + wL.y + wL.z;
  let safeSum = select(sumW, 1e-12, abs(sumW) < 1e-12);
  let invSum = 1.0 / safeSum;
  let lam = wL * invSum;

  let ndcDx = 2.0 * invScreen.x;
  let ndcDy = -2.0 * invScreen.y;
  let dwDx = vec3f(k0.x, k1.x, k2.x) * ndcDx;
  let dwDy = vec3f(k0.y, k1.y, k2.y) * ndcDy;
  let dSumDx = dwDx.x + dwDx.y + dwDx.z;
  let dSumDy = dwDy.x + dwDy.y + dwDy.z;
  let ddx = (dwDx - lam * dSumDx) * invSum;
  let ddy = (dwDy - lam * dSumDy) * invSum;
  let clipZ = lam.x * c0.z + lam.y * c1.z + lam.z * c2.z;
  let clipW = lam.x * c0.w + lam.y * c1.w + lam.z * c2.w;
  let depth = clipZ / select(clipW, 1e-6, abs(clipW) < 1e-6);
  let ff = dot(k0, c0.xyw) >= 0.0;
  return VisBary(lam, ddx, ddy, depth, ff);
}

fn readMaterialPacked(baseWord: u32, idx: u32) -> MaterialGpu {
  let o = baseWord + idx * 40u;
  return MaterialGpu(
    vec4f(bitcast<f32>(dynSlab[o]), bitcast<f32>(dynSlab[o + 1u]), bitcast<f32>(dynSlab[o + 2u]), bitcast<f32>(dynSlab[o + 3u])),
    vec4f(bitcast<f32>(dynSlab[o + 4u]), bitcast<f32>(dynSlab[o + 5u]), bitcast<f32>(dynSlab[o + 6u]), bitcast<f32>(dynSlab[o + 7u])),
    vec4f(bitcast<f32>(dynSlab[o + 8u]), bitcast<f32>(dynSlab[o + 9u]), bitcast<f32>(dynSlab[o + 10u]), bitcast<f32>(dynSlab[o + 11u])),
    vec4f(bitcast<f32>(dynSlab[o + 12u]), bitcast<f32>(dynSlab[o + 13u]), bitcast<f32>(dynSlab[o + 14u]), bitcast<f32>(dynSlab[o + 15u])),
    vec4f(bitcast<f32>(dynSlab[o + 16u]), bitcast<f32>(dynSlab[o + 17u]), bitcast<f32>(dynSlab[o + 18u]), bitcast<f32>(dynSlab[o + 19u])),
    vec4f(bitcast<f32>(dynSlab[o + 20u]), bitcast<f32>(dynSlab[o + 21u]), bitcast<f32>(dynSlab[o + 22u]), bitcast<f32>(dynSlab[o + 23u])),
    vec4f(bitcast<f32>(dynSlab[o + 24u]), bitcast<f32>(dynSlab[o + 25u]), bitcast<f32>(dynSlab[o + 26u]), bitcast<f32>(dynSlab[o + 27u])),
    vec4f(bitcast<f32>(dynSlab[o + 28u]), bitcast<f32>(dynSlab[o + 29u]), bitcast<f32>(dynSlab[o + 30u]), bitcast<f32>(dynSlab[o + 31u])),
    vec4f(bitcast<f32>(dynSlab[o + 32u]), bitcast<f32>(dynSlab[o + 33u]), bitcast<f32>(dynSlab[o + 34u]), bitcast<f32>(dynSlab[o + 35u])),
    vec4f(bitcast<f32>(dynSlab[o + 36u]), bitcast<f32>(dynSlab[o + 37u]), bitcast<f32>(dynSlab[o + 38u]), bitcast<f32>(dynSlab[o + 39u])),
  );
}

fn vPcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn vClusterCol(id: u32) -> vec3f {
  let h = vPcg(id * 2654435761u + 1013904223u);
  let p = abs(fract(vec3f(f32(h & 1023u) / 1024.0) + vec3f(5.0, 3.0, 1.0) / 6.0) * 6.0 - 3.0);
  let c = (0.62 + 0.34 * f32((h >> 18u) & 255u) / 255.0) * mix(vec3f(1.0), clamp(p - 1.0, vec3f(0.0), vec3f(1.0)), 0.58 + 0.34 * f32((h >> 10u) & 255u) / 255.0);
  return c * c;
}
fn vAlb(uv: vec2f, ly: u32, gx: vec2f, gy: vec2f, mf: u32) -> vec4f {
  if (u_vis.cfg.z != 0u) { return textureSampleGrad(ownAlbedoTex, texSampler, uv, ly, gx, gy); }
  if ((mf & 16u) != 0u) { return textureSampleGrad(extAlbedoTex, texSampler, uv, ly, gx, gy); }
  return textureSampleGrad(albedoTex, texSampler, uv, ly, gx, gy);
}
fn vNrm(uv: vec2f, ly: u32, gx: vec2f, gy: vec2f, mf: u32) -> vec4f {
  if ((mf & 64u) != 0u) { return vec4f(0.5, 0.5, 1.0, 1.0); }
  if (u_vis.cfg.z != 0u) { return textureSampleGrad(ownNormalTex, texSampler, uv, ly, gx, gy); }
  if ((mf & 16u) != 0u) { return textureSampleGrad(extNormalTex, texSampler, uv, ly, gx, gy); }
  return textureSampleGrad(normalTex, texSampler, uv, ly, gx, gy);
}
fn vOrm(uv: vec2f, ly: u32, gx: vec2f, gy: vec2f, mf: u32) -> vec4f {
  if ((mf & 128u) != 0u) { return vec4f(1.0); }
  if (u_vis.cfg.z != 0u) { return textureSampleGrad(ownOrmTex, texSampler, uv, ly, gx, gy); }
  if ((mf & 16u) != 0u) { return textureSampleGrad(extOrmTex, texSampler, uv, ly, gx, gy); }
  return textureSampleGrad(ormTex, texSampler, uv, ly, gx, gy);
}

@vertex fn vs_visbuf_resolve(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  let x = f32((vi & 1u) * 4u) - 1.0;
  let y = f32((vi & 2u) * 2u) - 1.0;
  let zKey = select(clamp(f32(min(u_vis.cfg.w, 65533u) + 1u) * (1.0 / 65535.0), 1e-5, 0.9999), 0.0, u_vis.cfg.w == 0xffffffffu);
  return vec4f(x, y, zKey, 1.0);
}

struct VisResolveMrt {
  @location(0) color: vec4f,
  @location(1) normal: vec4f,
  @location(2) motion: vec2f,
};

@fragment fn fs_visbuf_resolve(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  
  let vis = textureLoad(visTex, vec2i(pos.xy), 0).x;
  if (vis == 0u) {
    let sAov = u_frame.modeParams.y;
    if (sAov != 0u) {
      if (sAov == 6u) { return vec4f(0.0, 0.0, 0.0, 1.0); }
      if (sAov == 7u) { return vec4f(0.03, 0.04, 0.06, 1.0); }
      return vec4f(0.02, 0.025, 0.035, 1.0);
    }
    let sNdc = vec2f(pos.x * u_vis.screen.z * 2.0 - 1.0, 1.0 - pos.y * u_vis.screen.w * 2.0);
    let sDir = safeNormalize(u_frame.camFwdFov.xyz + sNdc.x * u_frame.camRightNear.xyz + sNdc.y * u_frame.camUpFar.xyz, vec3f(0.0, 1.0, 0.0));
    var sRgb = evalSkyRadiance(sDir, u_frame, true);
    if (G4_HDRI && u_frame.hdriParams.w > 1.5) {
      sRgb = max(textureSampleLevel(hdriEnvTex, hdriSampler, hdriUv(sDir, u_frame.hdriParams.y), 0.0).rgb * u_frame.hdriParams.x, vec3f(0.0));
    }
    return vec4f(directTm(sRgb, pos.xy, u_frame.viewport.zw, u_frame.renderParams.x, u_frame.renderParams.w, (u_frame.modeParams.w >> 24u) & 3u), 1.0);
  }
  
  let safeVis = max(vis, 128u);
  let cSlot = min((safeVis >> 7u) - 1u, max(arrayLength(&visList), 1u) - 1u);
  let triId = safeVis & 0x7fu;
  let pair = visList[cSlot];
  let instW = u_vis.dynOff.x + pair.x * 24u;
  let descW = u_vis.geomOff.w + pair.y * 20u;
  let vOff = geomSlab[descW + 14u];
  let tOff = geomSlab[descW + 15u];
  let packedCnt = geomSlab[descW + 16u];
  let lodLevel = (packedCnt >> 16u) & 0xffu;
  let clusterId = geomSlab[descW + 19u];
  let packedTri = geomSlab[u_vis.geomOff.z + tOff + triId];
  let instFlags = dynSlab[instW + 22u];
  let flipW = (instFlags & 32u) != 0u;
  let lv0 = extractBits(packedTri, 0u, 8u);
  let lv1 = extractBits(packedTri, select(8u, 16u, flipW), 8u);
  let lv2 = extractBits(packedTri, select(16u, 8u, flipW), 8u);
  let gv0 = geomSlab[u_vis.geomOff.y + vOff + lv0];
  let gv1 = geomSlab[u_vis.geomOff.y + vOff + lv1];
  let gv2 = geomSlab[u_vis.geomOff.y + vOff + lv2];
  let aIdx = dynSlab[instW + 23u];
  let qb = readAssetQuantBounds(u_vis.dynOff.z, aIdx);
  let v0 = readQuantVert(u_vis.geomOff.x, gv0, qb.xyz, qb.w);
  let v1 = readQuantVert(u_vis.geomOff.x, gv1, qb.xyz, qb.w);
  let v2 = readQuantVert(u_vis.geomOff.x, gv2, qb.xyz, qb.w);
  let wp0 = readMat4x3Pos(instW, v0.pos);
  let wp1 = readMat4x3Pos(instW, v1.pos);
  let wp2 = readMat4x3Pos(instW, v2.pos);
  let c0 = u_frame.viewProj * vec4f(wp0, 1.0);
  let c1 = u_frame.viewProj * vec4f(wp1, 1.0);
  let c2 = u_frame.viewProj * vec4f(wp2, 1.0);
  let ndc = vec2f(pos.x * u_vis.screen.z * 2.0 - 1.0, 1.0 - pos.y * u_vis.screen.w * 2.0);
  let bary = computePerspBary(c0, c1, c2, ndc, u_vis.screen.zw);
  let wp = wp0 * bary.lambda.x + wp1 * bary.lambda.y + wp2 * bary.lambda.z;
  let dx = wp0 * bary.ddx.x + wp1 * bary.ddx.y + wp2 * bary.ddx.z;
  let dy = wp0 * bary.ddy.x + wp1 * bary.ddy.y + wp2 * bary.ddy.z;
  let ln = safeNormalize(v0.norm * bary.lambda.x + v1.norm * bary.lambda.y + v2.norm * bary.lambda.z, vec3f(0.0, 1.0, 0.0));
  let Ng0 = readMat4x3Norm(instW, ln);
  let uv = v0.uv * bary.lambda.x + v1.uv * bary.lambda.y + v2.uv * bary.lambda.z;
  let ux = v0.uv * bary.ddx.x + v1.uv * bary.ddx.y + v2.uv * bary.ddx.z;
  let uy = v0.uv * bary.ddy.x + v1.uv * bary.ddy.y + v2.uv * bary.ddy.z;
  let attr = v0.attr * bary.lambda.x + v1.attr * bary.lambda.y + v2.attr * bary.lambda.z;
  let matId = dynSlab[instW + 18u];
  let pickId = dynSlab[instW + 19u];
  let ipX = dynSlab[instW + 20u];
  let ipY = dynSlab[instW + 21u];


  
  let vz = u_vis.cfg.x;
  var outCol: vec4f;
  var N = Ng0;
  if (vz != 0u) {
    let Vv = safeNormalize(u_frame.camPosTime.xyz - wp, vec3f(0.0, 0.0, 1.0));
    let sd = safeNormalize(u_frame.sunDirPower.xyz, vec3f(0.4, 0.5, 0.7));
    var c = vClusterCol(clusterId);
    if (vz == 2u) {
      var pal = array<vec3f, 8>(vec3f(0.03,0.74,0.22), vec3f(0.02,0.56,0.92), vec3f(0.95,0.44,0.02), vec3f(0.82,0.05,0.58), vec3f(0.96,0.84,0.05), vec3f(0.55,0.18,0.95), vec3f(0.95,0.22,0.22), vec3f(0.92,0.92,0.92));
      c = pal[min(lodLevel, 7u)] * (0.9 + 0.2 * f32(vPcg(clusterId) & 255u) / 255.0);
    }
    outCol = vec4f(c * (0.28 + 0.72 * max(dot(Ng0, sd), 0.0) + 0.22 * (Ng0.y * 0.5 + 0.5)) * (0.46 + 0.54 * clamp(attr.y, 0.08, 1.0)) + c * (pow(1.0 - max(dot(Ng0, Vv), 0.0), 3.0) * 0.16), 1.0);
  } else {
    var m: MaterialGpu;
    if (u_vis.cfg.y != 0u) { m = readMaterialPacked(u_vis.dynOff.w, matId); }
    else { m = materials[min(matId, max(arrayLength(&materials), 1u) - 1u)]; }
    let Ng = select(Ng0, -Ng0, !bary.ff && m.windFlags.z > 0.5);
    N = Ng;
    let mf = u32(round(max(m.windFlags.w, 0.0)));
    let ex = (mf & 1u) != 0u;
    let us = max(m.texMapping.y, 0.001);
    let li = i32(round(m.texMapping.x));
    let ht = G4_PICTURES && ((instFlags & 16u) == 0u) && li >= 0;
    let lu = u32(max(li, 0));
    let ns = m.texMapping.w;
    var ta = vec4f(1.0);
    var to = vec4f(1.0, 1.0, 1.0, 0.5);
    if (ht) {
      let gx = select(matUvD(ux, us, matId), ux * us, u_vis.cfg.y != 0u);
      let gy = select(matUvD(uy, us, matId), uy * us, u_vis.cfg.y != 0u);
      let muv = select(matUv(uv, us, matId, max(max(abs(gx.x), abs(gx.y)), max(abs(gy.x), abs(gy.y)))), uv * us, u_vis.cfg.y != 0u);
      ta = vAlb(muv, lu, gx, gy, mf);
      let tn = recN(vNrm(muv, lu, gx, gy, mf).xy);
      to = vOrm(muv, lu, gx, gy, mf);
      N = safeNormalize(cotF(Ng, dx, dy, gx, gy) * vec3f(tn.xy * ns, max(tn.z, 0.05)), Ng);
    }
    let icr = unpack4x8unorm(ipX);
    let imt = unpack4x8unorm(ipY);
    var al = select(m.baseColorRough.rgb, icr.rgb, (instFlags & 2u) != 0u) * ta.rgb;
    let rB = select(m.baseColorRough.w, icr.a, (instFlags & 4u) != 0u);
    let mB = select(m.metalClearcoat.x, imt.x, (instFlags & 8u) != 0u);
    var rg = clamp(rB * select(select(1.0, mix(0.65, 1.35, to.g), ht), to.g, ex && ht), 0.03, 0.98);
    var mt = clamp(mB * select(select(1.0, mix(0.88, 1.06, to.b), ht && mB > 0.5), to.b, ex && ht), 0.0, 1.0);
    let cv = clamp(attr.y, 0.05, 1.0);
    let ao = clamp(mix(1.0, to.r, clamp(m.wearCavity.w, 0.0, 1.0)) * mix(1.0, cv, clamp(m.wearCavity.y, 0.0, 1.0)), 0.1, 1.0);
    let em = m.emissiveStrength.rgb * m.emissiveStrength.w;
    let clipOut = vec4f(pos.xy, bary.depth, 1.0);
    outCol = shadePbrSurface(PbrVsOut(clipOut, wp, Ng, uv, attr, vec3f(0.0), matId, pickId, 0.0), m, Ng, N, dx, dy, ux, uy, al, rg, mt, m.metalClearcoat.y, clamp(m.metalClearcoat.z, 0.03, 0.95), ao, em);
  }

  return vec4f(directTm(outCol.rgb, pos.xy, u_frame.viewport.zw, u_frame.renderParams.x, u_frame.renderParams.w, (u_frame.modeParams.w >> 24u) & 3u), 1.0);
}
