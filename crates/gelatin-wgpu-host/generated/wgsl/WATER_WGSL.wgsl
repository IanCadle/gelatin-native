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
fn matUv(uv:vec2f,us:f32,mid:u32,edge:f32)->vec2f{return matSlotUv(uv,us,mid,0u,edge);}@group(1)@binding(0)var<storage,read>instances:array<RenderInstanceGpu>;
struct WaterUniforms{cascadeLengths:vec4f,waterLevel:vec4f,absorption:vec4f,scatter:vec4f,foamParams:vec4f,foamTint:vec4f,optics:vec4f,shoreBox:vec4f,swellDir:vec4f,flags:vec4u};
@group(2)@binding(0)var<uniform>u_water:WaterUniforms;
@group(2)@binding(1)var waterLinSmp:sampler;
@group(2)@binding(2)var waterAnisoSmp:sampler;
@group(2)@binding(3)var oceanDispArray:texture_2d_array<f32>;
@group(2)@binding(4)var oceanSlopeArray:texture_2d_array<f32>;
@group(2)@binding(5)var oceanFoamTex:texture_2d<f32>;
@group(2)@binding(6)var oceanShoreTex:texture_2d<f32>;
@group(2)@binding(7)var oceanCausticTex:texture_2d<f32>;
struct WO{@builtin(position)clip:vec4f,@location(0)wp:vec3f,@location(1)wn:vec3f,@location(2)cr:f32,@location(3)@interpolate(flat)mid:u32,@location(4)@interpolate(flat)pid:u32,@location(5)xz:vec2f,@location(6)wInfo:vec4f};
var<private>WX=array<f32,6>(0.86,0.34,-0.58,0.96,-0.25,0.707);var<private>WZ=array<f32,6>(0.51,0.94,0.815,-0.28,-0.968,-0.707);
var<private>WA=array<f32,6>(0.22,0.14,0.09,0.055,0.032,0.018);var<private>WL=array<f32,6>(26.0,15.5,9.2,5.4,3.1,1.85);
var<private>WT=array<f32,6>(0.36,0.32,0.26,0.22,0.18,0.14);var<private>WS=array<f32,6>(1.0,1.08,1.15,1.22,1.3,1.4);
fn sstep(e0:f32,e1:f32,x:f32)->f32{let t=clamp((x-e0)/(e1-e0),0.0,1.0);return t*t*(3.0-2.0*t);}
fn wShoreSample(xz:vec2f)->vec4f{if(u_water.shoreBox.w<0.5){return vec4f(-40.0,200.0,0.0,0.0);}
let suv=(xz-u_water.shoreBox.xy)*u_water.shoreBox.z+vec2f(0.5);
if(any(suv<=vec2f(0.0))||any(suv>=vec2f(1.0))){return vec4f(-40.0,200.0,0.0,0.0);}
let raw=textureSampleLevel(oceanShoreTex,waterLinSmp,clamp(suv,vec2f(0.001),vec2f(0.999)),0.0);
let bEdge=smoothstep(0.0,0.06,min(min(suv.x,1.0-suv.x),min(suv.y,1.0-suv.y)));
return vec4f(mix(-40.0,raw.x,bEdge),mix(200.0,raw.y,bEdge),raw.zw*bEdge);}
fn wCascadeDamp(depthBelow:f32)->vec3f{return vec3f(sstep(0.6,14.0,depthBelow),sstep(-0.35,3.2,depthBelow),sstep(-0.2,1.2,depthBelow));}
@vertex fn vs_water(v:VertexIn,@builtin(instance_index)ii:u32)->WO{let n=instances[ii];if((n.ids.z&1u)==0u){return WO(vec4f(2.0,2.0,2.0,1.0),vec3f(0.0),vec3f(0.0,1.0,0.0),0.0,0u,0u,vec2f(0.0),vec4f(0.0));}
let base=xPos(n,v.position);
if(u_water.flags.x!=0u){
  let xz=select(base.xz,u_frame.camPosTime.xz+base.xz,u_water.optics.w>0.5);
  let sh=wShoreSample(xz);let depthBelow=-sh.x;let sdfShore=sh.y;
  let damp=wCascadeDamp(depthBelow);
  let distXZ=length(xz-u_frame.camPosTime.xz);
  let cell=max(distXZ*0.025,0.08);
  let L=max(u_water.cascadeLengths.xyz,vec3f(0.5));
  let lods=max(log2(vec3f(cell*u_water.cascadeLengths.w)/L)+vec3f(0.5),vec3f(0.0));
  var d=textureSampleLevel(oceanDispArray,waterLinSmp,xz/L.x,0,lods.x).xyz*damp.x;
  if(u_water.flags.y>1u){d+=textureSampleLevel(oceanDispArray,waterLinSmp,xz/L.y,1,lods.y).xyz*damp.y;}
  if(u_water.flags.y>2u){d+=textureSampleLevel(oceanDispArray,waterLinSmp,xz/L.z,2,lods.z).xyz*damp.z;}
  // Smooth far-horizon displacement & choppiness attenuation prevents polar clipmap triangle folding at storm wind speeds.
  let farDamp=1.0-0.80*sstep(90.0,950.0,distXZ);
  let chopAtten=1.0/(1.0+distXZ*0.012);
  d=vec3f(d.x*chopAtten*farDamp,clamp(d.y*farDamp,-4.5,4.5),d.z*chopAtten*farDamp);
  if(u_water.shoreBox.w>0.5&&sdfShore>-2.0&&sdfShore<65.0&&u_water.waterLevel.z>0.001){
    let gl=length(sh.zw);let shEnv=sstep(65.0,14.0,sdfShore)*sstep(-1.5,0.6,depthBelow)*sstep(0.25,0.7,gl);
    let swPh=sdfShore*0.42+u_frame.camPosTime.w*2.15*u_water.swellDir.w+vn2(xz*0.04)*3.5;
    let swH=sin(swPh)*u_water.waterLevel.z*shEnv*sstep(0.0,1.6,depthBelow);
    d.y+=swH;let sDir=-sh.zw/max(gl,1e-3);d.x+=sDir.x*swH*0.55;d.z+=sDir.y*swH*0.55;
  }
  let topMip=f32(u_water.flags.z);
  let m0=textureSampleLevel(oceanSlopeArray,waterLinSmp,vec2f(0.5),0,topMip);
  var m1=vec4f(0.0);if(u_water.flags.y>1u){m1=textureSampleLevel(oceanSlopeArray,waterLinSmp,vec2f(0.5),1,topMip);}
  var m2=vec4f(0.0);if(u_water.flags.y>2u){m2=textureSampleLevel(oceanSlopeArray,waterLinSmp,vec2f(0.5),2,topMip);}
  let unresolved=max(0.003+0.0042*u_water.swellDir.z-(m0.z+m0.w+m1.z+m1.w+m2.z+m2.w),0.0);
  var wp=vec3f(xz.x+d.x,u_water.waterLevel.x+d.y,xz.y+d.z);
  if(u_water.shoreBox.w>0.5&&sh.x>0.22){wp.y=min(wp.y,u_water.waterLevel.x-0.08*sstep(0.22,0.95,sh.x));}
  else if(u_water.shoreBox.w>0.5&&wp.y<u_water.waterLevel.x){wp.y=max(wp.y,min(u_water.waterLevel.x+sh.x+0.03,u_water.waterLevel.x));}
  let slick=sstep(0.28,0.72,vn2(xz*0.008+vec2f(u_frame.camPosTime.w*0.012)));
  return WO(u_frame.viewProj*vec4f(wp,1.0),wp,vec3f(0.0,1.0,0.0),max(d.y,0.0),n.ids.y,n.ids.w,xz,vec4f(depthBelow,sdfShore,slick,unresolved));
}
let wp=base;let ws=clamp(u_frame.waterWind.y/8.0,0.15,2.2);let aS=pow(ws,0.85)*(1.0-smoothstep(140.0,420.0,length(wp.xz-u_frame.camPosTime.xz))*0.72);let ss=0.7+0.3*ws;
var dp=vec3f(0.0);var hx=0.0;var hz=0.0;var cr=0.0;
for(var i=0u;i<6u;i++){let dx=WX[i];let dz=WZ[i];let k=TWO_PI/WL[i];let a=WA[i]*aS;let ph=k*(dx*wp.x+dz*wp.z)-sqrt(9.81*k)*WS[i]*ss*u_frame.camPosTime.w;let s=sin(ph);let c=cos(ph);dp+=vec3f(WT[i]*a*dx*c,a*s,WT[i]*a*dz*c);hx+=k*a*dx*c;hz+=k*a*dz*c;cr+=max(s,0.0)*WT[i];}
let fp=wp+dp;return WO(u_frame.viewProj*vec4f(fp,1.0),fp,safeNormalize(vec3f(-hx,1.0,-hz),vec3f(0.0,1.0,0.0)),cr,n.ids.y,n.ids.w,wp.xz,vec4f(60.0,1e4,1.0,0.0));}
fn capN(p:vec2f,t:f32,wd:vec2f,fd:f32)->vec3f{let e=0.06;let p1=p*0.65+wd*(t*0.42);let p2=p*1.45-vec2f(-wd.y,wd.x)*(t*0.68)+vec2f(7.3,11.1);let p3=p*3.2+wd*(t*1.05)+vec2f(-4.2,19.7);
let h0=vn2(p1)*0.5+vn2(p2)*0.32+vn2(p3)*0.18;let hx=vn2(p1+vec2f(e,0.0))*0.5+vn2(p2+vec2f(e*2.2,0.0))*0.32+vn2(p3+vec2f(e*4.5,0.0))*0.18;let hz=vn2(p1+vec2f(0.0,e))*0.5+vn2(p2+vec2f(0.0,e*2.2))*0.32+vn2(p3+vec2f(0.0,e*4.5))*0.18;
let s=0.48*fd/e;return safeNormalize(vec3f(-(hx-h0)*s,1.0,-(hz-h0)*s),vec3f(0.0,1.0,0.0));}
fn wSh(wp:vec3f)->f32{let p=vec4f(wp+vec3f(0.0,0.08,0.0),1.0);let c0=u_frame.shadowViewProj0*p;let s0=c0.xyz/max(c0.w,1e-6);let u0=vec2f(s0.x*0.5+0.5,0.5-s0.y*0.5);
if(u0.x>0.01&&u0.x<0.99&&u0.y>0.01&&u0.y<0.99&&s0.z>0.0&&s0.z<1.0){return mix(1.0,textureSampleCompareLevel(shadowMap,shadowSampler,u0,0,clamp(s0.z-0.001,0.0,1.0)),u_frame.shadowParams.w);}
let c1=u_frame.shadowViewProj1*p;let s1=c1.xyz/max(c1.w,1e-6);let u1=vec2f(s1.x*0.5+0.5,0.5-s1.y*0.5);let i1=u1.x>0.005&&u1.x<0.995&&u1.y>0.005&&u1.y<0.995&&s1.z>0.0&&s1.z<1.0;
return select(1.0,mix(1.0,textureSampleCompareLevel(shadowMap,shadowSampler,clamp(u1,vec2f(0.001),vec2f(0.999)),1,clamp(s1.z-0.0012,0.0,1.0)),u_frame.shadowParams.w),i1);}
fn wSpecLt(lt:PointLightGpu,wp:vec3f,N:vec3f,V:vec3f,a:f32)->vec3f{if(lt.spotExtra.w<0.5){return vec3f(0.0);}
if(lt.spotExtra.w>1.5){let L=safeNormalize(-lt.dirCos.xyz,vec3f(0.0,1.0,0.0));return lt.colorPower.rgb*(dGgx(max(dot(N,safeNormalize(V+L,N)),0.0),a)*0.045*max(dot(N,L),0.0)*lt.colorPower.w);}
let tl=lt.posRange.xyz-wp;let d2=dot(tl,tl);let rn=max(lt.posRange.w,1.0);if(d2>=rn*rn){return vec3f(0.0);}
let L=tl/sqrt(max(d2,1e-4));let rr=d2/(rn*rn);let wn=clamp(1.0-rr*rr,0.0,1.0);var at=(lt.colorPower.w*wn*wn)/(d2+0.4);
if(lt.dirCos.w>-1.5){at*=smoothstep(lt.dirCos.w,max(lt.spotExtra.x,lt.dirCos.w+0.001),dot(-L,safeNormalize(lt.dirCos.xyz,vec3f(0.0,-1.0,0.0))));}
return lt.colorPower.rgb*(dGgx(max(dot(N,safeNormalize(V+L,N)),0.0),a)*0.045*max(dot(N,L),0.0)*at);}
fn wCausticRGB(entryXZ:vec2f,subY:f32,sn:vec3f,cd:f32)->vec3f{
let sc=max(u_water.foamTint.w,0.1);let invL2=1.0/(max(u_water.cascadeLengths.z,0.5)*sc);let invL1=1.0/(max(u_water.cascadeLengths.y,1.0)*sc);
let uvF=entryXZ*invL2;let uvM=entryXZ*invL1;
let lodF=clamp(log2(max(cd*0.08,1.0))+subY*0.18,0.0,4.0);let lodM=clamp(log2(max(cd*0.025,1.0)),0.0,4.0);
let dOff=normalize(vec2f(sn.x+0.001,sn.z+0.001))*clamp(subY*0.0014,0.0008,0.0055);
let cR=textureSampleLevel(oceanCausticTex,waterLinSmp,uvF+dOff,lodF);
let cG=textureSampleLevel(oceanCausticTex,waterLinSmp,uvF,lodF);
let cB=textureSampleLevel(oceanCausticTex,waterLinSmp,uvF-dOff,lodF);
let cMac=textureSampleLevel(oceanCausticTex,waterLinSmp,uvM,lodM).b;
let tMid=sstep(1.2,4.8,subY);
let rawRgb=vec3f(mix(cR.r,cR.g,tMid),mix(cG.r,cG.g,tMid),mix(cB.r,cB.g,tMid));
let fine=mix(vec3f(rawRgb.g),rawRgb,0.34);
return max(fine*(0.62+0.48*cMac)-vec3f(0.55),vec3f(0.0));}
@fragment fn fs_water(i:WO,@builtin(front_facing)ff:bool)->@location(0)vec4f{
let dXZdx=dpdx(i.xz);let dXZdy=dpdy(i.xz);
let t=u_frame.camPosTime.w;let tf=i.wp-u_frame.camPosTime.xyz;let cd=length(tf);let vd=tf/max(cd,1e-4);let V=-vd;
let uv=i.clip.xy*u_frame.viewport.zw;let mx=vec2i(u_frame.viewport.xy)-vec2i(1);let np=u_frame.camRightNear.w;let fp=u_frame.camUpFar.w;
let sn=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));
if(u_water.flags.x!=0u){
  var depthBelow=i.wInfo.x;var sdfShore=i.wInfo.y;var shGrad=vec2f(0.0);
  if(u_water.shoreBox.w>0.5){
    let shP=wShoreSample(i.xz);depthBelow=-shP.x;sdfShore=shP.y;shGrad=shP.zw;
  }
  let damp=wCascadeDamp(depthBelow);
  let slick=i.wInfo.z;let unresolved=i.wInfo.w;
  let invL=vec3f(1.0)/max(u_water.cascadeLengths.xyz,vec3f(0.5));
  var s0=vec4f(0.0);var t0=1.0;
  if(damp.x>0.001){s0=textureSampleGrad(oceanSlopeArray,waterLinSmp,i.xz*invL.x,0,dXZdx*invL.x,dXZdy*invL.x)*damp.x;s0.z*=damp.x;s0.w*=damp.x;t0=textureSampleGrad(oceanDispArray,waterLinSmp,i.xz*invL.x,0,dXZdx*invL.x,dXZdy*invL.x).w;}
  var s1=vec4f(0.0);var t1=1.0;
  if(u_water.flags.y>1u&&damp.y>0.001){s1=textureSampleGrad(oceanSlopeArray,waterLinSmp,i.xz*invL.y,1,dXZdx*invL.y,dXZdy*invL.y)*damp.y;s1.z*=damp.y;s1.w*=damp.y;t1=textureSampleGrad(oceanDispArray,waterLinSmp,i.xz*invL.y,1,dXZdx*invL.y,dXZdy*invL.y).w;}
  var s2=vec4f(0.0);var t2=1.0;
  let sl2=mix(0.68,1.0,slick);
  let w2=damp.z*sl2*(1.0-smoothstep(95.0,165.0,cd));
  if(u_water.flags.y>2u&&w2>0.004){s2=textureSampleGrad(oceanSlopeArray,waterAnisoSmp,i.xz*invL.z,2,dXZdx*invL.z,dXZdy*invL.z)*w2;s2.z*=w2;s2.w*=w2;t2=textureSampleGrad(oceanDispArray,waterLinSmp,i.xz*invL.z,2,dXZdx*invL.z,dXZdy*invL.z).w;}
  var shoreSlope=vec2f(0.0);var shoreSurf=0.0;
  if(u_water.shoreBox.w>0.5&&sdfShore>-2.0&&sdfShore<55.0&&u_water.waterLevel.z>0.001){
    let gl=length(shGrad);let shEnv=sstep(55.0,10.0,sdfShore)*sstep(-1.0,0.4,depthBelow)*sstep(0.25,0.7,gl);
    let swPh=sdfShore*0.42+t*2.15*u_water.swellDir.w+vn2(i.xz*0.04)*3.5;
    let sDir=-shGrad/max(gl,1e-3);
    shoreSlope=sDir*(cos(swPh)*0.42*u_water.waterLevel.z*shEnv*sstep(0.0,1.4,depthBelow));
    let surfD=clamp(0.55+u_water.waterLevel.z*3.2,0.65,2.4);
    shoreSurf=sstep(surfD,0.08,depthBelow)*(0.40+0.60*(sin(swPh*1.45+vn2(i.xz*0.18)*2.8)*0.5+0.5))*sstep(22.0,2.0,sdfShore)*clamp(0.45+u_water.waterLevel.z*1.1,0.45,1.0);
  }
  let slope=s0.xy+s1.xy+s2.xy+shoreSlope;
  let variance=max(s0.zw-s0.xy*s0.xy,vec2f(0.0))+max(s1.zw-s1.xy*s1.xy,vec2f(0.0))+max(s2.zw-s2.xy*s2.xy,vec2f(0.0));
  var N=safeNormalize(vec3f(-slope.x,1.0,-slope.y),vec3f(0.0,1.0,0.0));
  let dndx=dpdx(N);let dndy=dpdy(N);let geoVar=min(0.25*(dot(dndx,dndx)+dot(dndy,dndy)),0.18);
  let alpha2=u_water.optics.x*u_water.optics.x+unresolved*damp.z*damp.z+variance.x+variance.y+geoVar;
  let alpha=sqrt(clamp(alpha2,0.000225,0.85));
  if(u_frame.modeParams.y!=0u){return evalAov(u_frame.modeParams.y,u_water.scatter.rgb,N,alpha,0.0,1.0,i.clip.z,i.pid,u_frame);}
  // Weighted multi-cascade Jacobian + wind-sheared gale wave-crest whitecaps.
  let jac=min(mix(1.0,t0,damp.x),min(mix(1.0,t1,damp.y)*0.84+0.16,mix(1.0,t2,w2)*0.72+0.28));
  let foamDist=1.0-0.60*sstep(75.0,460.0,cd);
  let crestRaw=clamp(i.wp.y-u_water.waterLevel.x,0.0,1.8);
  let galeWind=smoothstep(9.0,18.5,u_water.swellDir.z);
  var galeCrest=0.0;
  if(galeWind>0.01&&crestRaw>0.46){
    let gPat=smoothstep(0.30,0.76,vn2(i.xz*0.24+vec2f(t*0.28,-t*0.22))*0.65+vn2(i.xz*0.62-vec2f(t*0.42,t*0.31))*0.35);
    galeCrest=smoothstep(0.46,1.45,crestRaw)*galeWind*gPat*0.56*foamDist;
  }
  var foamAmt=clamp(max((u_water.foamParams.x-jac)*u_water.foamParams.y*0.62*foamDist,galeCrest),0.0,0.92);
  let sv=wSh(i.wp);
  // Seamless Underwater Wave Underside: 48.6-deg Snell's Window + Crisp Prismatic Rim + Luminous Marine Sapphire TIR!
  if(!ff&&u_frame.camPosTime.y<u_water.waterLevel.x+0.35){
    let Nu=-N;let cosI=max(dot(V,Nu),0.0);let Rd=reflect(-V,Nu);
    let envTop=trEnvZenith(max(u_frame.hdriParams.z-1.0,1.0));
    let tirTint=mix(max(u_water.scatter.rgb*vec3f(0.6,1.35,2.05),vec3f(0.008,0.135,0.265)),vec3f(0.009,0.155,0.295),0.60);
    let deepU=tirTint*(envTop*0.36+u_frame.sunColorAmb.rgb*max(sn.y,0.12)*0.42)*mix(0.42,1.12,clamp(Rd.y*0.5+0.5,0.0,1.0));
    let COS_CRIT=0.6614;let edge=clamp(alpha*1.05,0.012,0.048);
    let winR=sstep(COS_CRIT-edge-0.0055,COS_CRIT+edge-0.0055,cosI);
    let winG=sstep(COS_CRIT-edge,COS_CRIT+edge,cosI);
    let winB=sstep(COS_CRIT-edge+0.0055,COS_CRIT+edge+0.0055,cosI);
    let win=vec3f(winR,winG,winB);
    var colU=deepU;
    if(winR>0.001){
      var Tdir=refract(-V,Nu,1.333);
      if(dot(Tdir,Tdir)<1e-5){Tdir=safeNormalize(-V-Nu*dot(-V,Nu),vec3f(0.0,1.0,0.0));}
      let cosT=max(dot(Tdir,N),0.0);
      let Fu=0.02+0.98*pow(1.0-cosT,5.0);
      let rC=safeNormalize(u_frame.camRightNear.xyz,vec3f(1.0,0.0,0.0));
      let uC=safeNormalize(u_frame.camUpFar.xyz,vec3f(0.0,1.0,0.0));
      let nTiltU=vec2f(dot(N,rC),-dot(N,uC));
      let wuv=clamp(uv+nTiltU*0.036,vec2f(0.002),vec2f(0.998));
      let rawDU=textureLoad(opqDep,clamp(vec2i(wuv*u_frame.viewport.xy),vec2i(0),mx),0);
      let uSurfZ=rzLin(i.clip.z,np,fp);
      let uObjZ=select(fp,rzLin(rawDU,np,fp),rawDU>1e-6);
      let aboveSky=select(evalSkyRadiance(vec3f(Tdir.x,max(Tdir.y,0.01),Tdir.z),u_frame,true),trEnv(vec3f(Tdir.x,max(Tdir.y,0.01),Tdir.z),clamp(alpha*u_frame.hdriParams.z*1.1,0.0,u_frame.hdriParams.z)),u_frame.hdriParams.w>1.5);
      let above=select(aboveSky,textureSampleLevel(opqTex,linS,wuv,0.0).rgb,rawDU>1e-6&&uObjZ>uSurfZ+0.25);
      let aT=max(alpha*1.25,0.028);let mu=max(dot(Tdir,sn),0.0);let dT=mu*mu*(aT*aT-1.0)+1.0;
      let sunLobe=(aT*aT/(PI*max(dT*dT,1e-6)))*0.36*max(u_frame.sunDirPower.w*0.35,0.4)*sv;
      let skyWin=above*1.32+u_frame.sunColorAmb.rgb*sunLobe;
      colU=mix(deepU,mix(skyWin,deepU,Fu*0.76),win);
    }
    colU*=1.0-0.55*max(foamAmt,shoreSurf);
    return vec4f(max(colU,vec3f(0.0)),1.0);
  }
  if(!ff){N=safeNormalize(vec3f(-slope.x*0.45,1.0,-slope.y*0.45),vec3f(0.0,1.0,0.0));}
  // Above-Water Foreground-Guarded Refraction & True Beer-Lambert Optics (early-out skips 7 fetches on opaque deep water!)
  let sd0=rzLin(i.clip.z,np,fp);
  let bd0=textureLoad(opqDep,clamp(vec2i(i.clip.xy),vec2i(0),mx),0);
  let bD=select(fp,rzLin(bd0,np,fp),bd0>1e-6);
  let viewCos=max(dot(-V,safeNormalize(u_frame.camFwdFov.xyz,vec3f(0.0,0.0,-1.0))),0.08);
  let rawThick=max(bD-sd0,0.0)/viewCos;
  let rawTrans=exp(-u_water.absorption.rgb*min(rawThick,65.0));
  var optDepth=rawThick;var sb=vec3f(0.0);var trans=rawTrans;
  if(bd0>1e-6&&max(rawTrans.r,max(rawTrans.g,rawTrans.b))>0.012){
    let rCam=safeNormalize(u_frame.camRightNear.xyz,vec3f(1.0,0.0,0.0));
    let uCam=safeNormalize(u_frame.camUpFar.xyz,vec3f(0.0,1.0,0.0));
    let nTilt=vec2f(dot(vec3f(N.x,0.0,N.z),rCam),-dot(vec3f(N.x,0.0,N.z),uCam));
    let ruv=clamp(uv+nTilt*(u_water.optics.y*clamp(rawThick*0.28,0.0,1.0)/max(sd0*0.025,1.0)),vec2f(0.002),vec2f(0.998));
    let rdz=textureLoad(opqDep,clamp(vec2i(ruv*u_frame.viewport.xy),vec2i(0),mx),0);
    let rbd=select(fp,rzLin(rdz,np,fp),rdz>1e-6);
    let ok=rdz>1e-6&&(rbd>sd0+0.02);
    let finalUv=select(uv,ruv,ok);let finalRawD=select(bd0,rdz,ok);
    optDepth=select(rawThick,max(rbd-sd0,0.0)/viewCos,ok);
    trans=exp(-u_water.absorption.rgb*min(optDepth,65.0));
    sb=textureSampleLevel(opqTex,linS,finalUv,0.0).rgb;
    // Refracted Dual-Layer 3D RGB Seabed Caustics (coats terrain + VisBuffer CLOD boulders!)
    if(optDepth>0.015&&optDepth<32.0&&u_water.foamParams.w>0.001){
      let ndcB=vec2f(finalUv.x*2.0-1.0,1.0-finalUv.y*2.0);
      let wpBH=u_frame.invViewProj*vec4f(ndcB,finalRawD,1.0);
      let wpB=wpBH.xyz/max(wpBH.w,1e-6);
      let subY=max(u_water.waterLevel.x-wpB.y,0.0);
      let refrSn=refract(-sn,vec3f(0.0,1.0,0.0),0.75);
      let entryXZ=wpB.xz-refrSn.xz*(subY/max(-refrSn.y,0.15));
      let cRgb=wCausticRGB(entryXZ,subY,sn,cd);
      let cEnv=smoothstep(0.03,0.34,subY)*exp(-subY*0.14)*(1.0-smoothstep(48.0,170.0,cd));
      let cSh=wSh(wpB);
      let cBoost=u_water.foamParams.w*cEnv*cSh*max(sn.y,0.08)*min(max(u_frame.sunDirPower.w*0.32,0.35),2.6);
      sb+=max(sb,vec3f(0.06,0.08,0.09))*cRgb*cBoost;
    }
  }
  let envAmb=trEnvZenith(max(u_frame.hdriParams.z-1.0,1.0));
  let sunLit=u_frame.sunColorAmb.rgb*max(u_frame.sunDirPower.w*0.32,0.28);
  let litTerm=envAmb*0.48+sunLit*(0.30+0.70*sv)*max(sn.y,0.06);
  var inscatter=u_water.scatter.rgb*litTerm;
  if(depthBelow<22.0){
    let clarityW=exp(-u_water.absorption.g*5.2);
    let shallowW=exp(-0.22*max(depthBelow,0.0))*sstep(22.0,2.5,depthBelow)*clarityW;
    inscatter+=vec3f(0.008,0.145,0.160)*shallowW*litTerm;
  }
  // Backlit Sea-Glass Emerald/Turquoise Wave-Crest Subsurface Scattering (SSS)
  let nv=max(dot(N,V),1e-4);let nlRaw=dot(N,sn);let nl=max(nlRaw,0.0);
  let crestH=clamp(i.wp.y-u_water.waterLevel.x,0.0,1.4);
  let sunBack=clamp(dot(sn,-V),0.0,1.0);let sb2=sunBack*sunBack;
  let k1=u_water.scatter.w*crestH*0.95*(sb2*sb2)*pow(max(0.55-0.45*nlRaw,0.0),2.4);
  let k2=u_water.scatter.w*0.20*(nv*nv)*max(crestH+0.10,0.10);
  let sssTint=mix(u_water.scatter.rgb*vec3f(0.45,1.55,1.25),vec3f(0.016,0.185,0.145),0.45);
  let sss=sssTint*sunLit*(k1+k2)*sv;
  let body=sb*trans+(inscatter+sss)*(vec3f(1.0)-trans);
  // Roughness-Aware Fresnel + Sky/HDRI Reflection + LEAN GGX Sun Glints
  let F0=0.02;let F90=max(1.0-0.65*sqrt(alpha),F0);let F=F0+(F90-F0)*pow(1.0-nv,5.0);
  let R=reflect(-V,N);let reflDir=vec3f(R.x,max(R.y,0.012),R.z);
  let reflLod=clamp(alpha*u_frame.hdriParams.z*1.55,0.0,u_frame.hdriParams.z);
  let envRefl=trEnv(reflDir,reflLod);
  let plRefl=calmPlanarRefl(uv,N,sd0,np,fp,mx);
  let reflCol=mix(envRefl,plRefl.rgb,plRefl.a*0.65);
  let H=safeNormalize(V+sn,N);let nh=max(dot(N,H),0.0);let vh=max(dot(V,H),0.0);
  let aS=max(alpha,0.014);
  let fSpec=F0+(1.0-F0)*pow(1.0-vh,5.0);
  var spec=u_frame.sunColorAmb.rgb*(dGgx(nh,aS)*vGgx(nv,nl,aS)*fSpec*nl*u_frame.sunDirPower.w*sv*(1.0+u_water.foamParams.z*0.45));
  if(u_water.foamParams.z>0.01&&nl>0.0&&nh>0.84){
    let glintA=max(alpha*0.42,0.008);
    let gNoise=vn2(i.xz*4.5+vec2f(t*0.7,-t*0.5))*vn2(i.xz*11.3-vec2f(t*1.1,t*0.8));
    spec+=u_frame.sunColorAmb.rgb*(dGgx(nh,glintA)*vGgx(nv,nl,glintA)*fSpec*nl*u_frame.sunDirPower.w*sv*u_water.foamParams.z*smoothstep(0.28,0.68,gNoise)*0.55);
  }
  let tl=min(u_frame.modeParams.z,256u);
  if(tl<=8u){for(var li=0u;li<tl;li++){spec+=wSpecLt(u_frame.lights[li],i.wp,N,V,max(aS,0.06));}}
  else{let cl=trCluster(clamp(uv,vec2f(0.0),vec2f(0.999999)),sd0,max(np,0.01),max(fp,max(np,0.01)+1.0));
  let cn=min(cl.y,64u);for(var ci=0u;ci<cn;ci++){spec+=wSpecLt(clusterLights[clusterIndices[cl.x+ci]],i.wp,N,V,max(aS,0.06));}}
  let vth=optDepth*max(V.y,0.05);
  var wc=mix(body,reflCol,F*mix(0.45,1.0,smoothstep(0.05,0.65,vth)))+spec;
  // Vanishing waterline meniscus cleanly blends into wet beach sand/rock
  let edgeFade=smoothstep(0.0,0.11+cd*5e-4,vth);
  wc=mix(sb,wc,select(1.0,edgeFade,bd0>1e-6));
  // Lacy Voronoi Jacobian Whitecaps + Shoreline Surf Rings + Rock Contact Foam
  let contactBand=max(u_water.waterLevel.w,0.2);
  let rockContact=select(0.0,sstep(contactBand,0.02,vth)*smoothstep(0.01,0.12,vth)*(0.52+0.48*vn2(i.xz*1.6+vec2f(t*0.35,-t*0.25)))*clamp(0.46+u_water.waterLevel.z*1.15,0.46,0.95),bd0>1e-6&&vth<contactBand);
  let totalFoam=clamp(max(foamAmt,max(shoreSurf*0.85,rockContact*0.82)),0.0,1.0);
  var cover=0.0;
  if(totalFoam>0.03){
    // Domain-warped + rotated 3-octave frothy sea-foam (macro wind streaks + organic warped lace + fine bubble froth -> zero geometric honeycomb!)
    let fWarp=vec2f(vn2(i.xz*0.24+vec2f(t*0.18,-t*0.14)),vn2(i.xz*0.24+vec2f(17.3-t*0.15,9.1+t*0.19)))-vec2f(0.5);
    let wXZ=i.xz+fWarp*1.55-slope*0.55;
    let r1XZ=vec2f(wXZ.x*0.7986-wXZ.y*0.6018,wXZ.x*0.6018+wXZ.y*0.7986);
    let r2XZ=vec2f(wXZ.x*0.4848+wXZ.y*0.8746,-wXZ.x*0.8746+wXZ.y*0.4848);
    let r1dx=vec2f(dXZdx.x*0.7986-dXZdx.y*0.6018,dXZdx.x*0.6018+dXZdx.y*0.7986);
    let r1dy=vec2f(dXZdy.x*0.7986-dXZdy.y*0.6018,dXZdy.x*0.6018+dXZdy.y*0.7986);
    let r2dx=vec2f(dXZdx.x*0.4848+dXZdx.y*0.8746,-dXZdx.x*0.8746+dXZdx.y*0.4848);
    let r2dy=vec2f(dXZdy.x*0.4848+dXZdy.y*0.8746,-dXZdy.x*0.8746+dXZdy.y*0.4848);
    let f0=textureSampleGrad(oceanFoamTex,waterLinSmp,r1XZ*0.145,r1dx*0.145,r1dy*0.145);
    let f1=textureSampleGrad(oceanFoamTex,waterLinSmp,wXZ*0.041+vec2f(0.37,0.61),dXZdx*0.041,dXZdy*0.041);
    let f2=textureSampleGrad(oceanFoamTex,waterLinSmp,r2XZ*0.43+vec2f(t*0.035,-t*0.028),r2dx*0.43,r2dy*0.43);
    let lace=f0.r*0.56+f1.r*0.44;
    let froth=f2.r*0.52+f2.g*0.48;
    let pat=mix(lace*0.64+froth*0.36,froth*0.58+f0.g*0.42,smoothstep(0.32,0.84,totalFoam));
    let billow=f0.g*0.62+f2.g*0.38;
    cover=sstep(0.98-totalFoam*0.86,1.26-totalFoam*0.86,pat)*sqrt(totalFoam);
    cover=max(cover,rockContact*sstep(0.24,0.64,pat)*0.85);
    cover*=select(1.0,smoothstep(0.0,0.05+cd*3e-4,vth),bd0>1e-6);
    if(cover>0.001){
      let fg=((f0.ba-vec2f(0.5))*0.65+(f2.ba-vec2f(0.5))*0.35)*8.0;
      let fN=safeNormalize(N-vec3f(fg.x,0.0,fg.y)*(0.06+0.12*totalFoam),N);
      let fAo=mix(0.55,1.0,smoothstep(0.15,0.75,billow));
      let solidF=smoothstep(0.25,0.88,totalFoam*(0.55+0.65*billow));
      let fAlb=mix(u_water.foamTint.rgb,vec3f(0.96,0.97,0.98),solidF*0.6);
      var fLit=u_frame.sunColorAmb.rgb*(max(u_frame.sunDirPower.w*0.26,0.22)*(0.18+0.82*clamp(dot(fN,sn)*0.8+0.2,0.0,1.0))*sv)*mix(fAo,1.0,0.4)+envAmb*(0.65*fAo);
      fLit+=sunLit*(sb2*sb2)*0.32*(1.0-solidF)*sv;
      wc=mix(wc,fAlb*fLit,clamp(cover*mix(0.82,1.0,solidF),0.0,0.96));
    }
  }
  // Seamless Physical Rayleigh/Mie Horizon Aerial Perspective out to 8 km (single fused sky evaluation!)
  if(u_frame.modeParams.x!=5u){
    let fogOn=G4_FOG&&u_frame.skyHorizon.w>1e-5;
    let hf=select(0.0,exp(-max(i.wp.y-u_frame.waterWind.x,0.0)*max(u_frame.groundFog.w,0.002)),fogOn);
    let fogF=select(0.0,clamp(1.0-exp(-cd*u_frame.skyHorizon.w*(0.35+0.65*hf)),0.0,0.96),fogOn);
    let hLo=min(fp*0.16,360.0);let hHi=min(fp*0.85,3200.0);
    let hDist=smoothstep(hLo,max(hHi,hLo+200.0),cd);
    let hGraz=pow(smoothstep(0.085,0.0,max(vd.y,0.0)),2.1)*smoothstep(140.0,1600.0,cd)*0.88;
    let hFade=max(hDist,hGraz);
    let totFade=1.0-(1.0-fogF)*(1.0-hFade);
    if(totFade>0.001){
      let hDir=vec3f(vd.x,max(vd.y,0.006),vd.z);
      let skyH=select(evalSkyRadiance(hDir,u_frame,false),trEnv(hDir,0.0),u_frame.hdriParams.w>1.5);
      wc=mix(wc,skyH,totFade);
    }
  }
  let ssrW=clamp(F*(1.0-cover)*(1.0-smoothstep(0.08,0.42,alpha))*0.92,0.0,0.95);
  let outA=select(1.0,floor(0.35*15.0+0.5)*2.0+ssrW,u_frame.postParams.x>0.001);
  return vec4f(max(wc,vec3f(0.0)),outA);
}
// Legacy 6-wave Gerstner fallback (when oceanIfft is OFF — 100% compatible with non-iFFT water scenes!)
let wd=safeNormalize(vec3f(u_frame.waterWind.z,0.0,u_frame.waterWind.w),vec3f(0.85,0.0,0.52)).xz;let cN=capN(i.wp.xz,t,wd,1.0-smoothstep(35.0,240.0,cd)*0.78);
let N=safeNormalize(vec3f(i.wn.x+cN.x*0.55,i.wn.y*cN.y,i.wn.z+cN.z*0.55),vec3f(0.0,1.0,0.0));
if(u_frame.modeParams.y!=0u){return evalAov(u_frame.modeParams.y,vec3f(0.03,0.24,0.34),N,0.06,0.0,1.0,i.clip.z,i.pid,u_frame);}
let sd0=rzLin(i.clip.z,np,fp);let bd0=textureLoad(opqDep,clamp(vec2i(i.clip.xy),vec2i(0),mx),0);let bD=select(fp,rzLin(bd0,np,fp),bd0>1e-6);let rw=max(bD-sd0,0.0);
let ru=clamp(uv+N.xz*(clamp(rw*0.22,0.0,0.038)*(1.0-smoothstep(80.0,260.0,cd)*0.6)),vec2f(0.002),vec2f(0.998));
let rdz=textureLoad(opqDep,clamp(vec2i(ru*u_frame.viewport.xy),vec2i(0),mx),0);let rbd=select(fp,rzLin(rdz,np,fp),rdz>1e-6);let ok=rbd>=sd0-0.05;
let wdpt=select(rw,max(rbd-sd0,0.0),ok);var sb=textureSampleLevel(opqTex,linS,select(uv,ru,ok),0.0).rgb;
let sv=wSh(i.wp);
let cp=i.wp.xz+N.xz*0.4;let c1=abs(vn2(cp*1.35+vec2f(t*0.35,-t*0.25))*2.0-1.0);let c2=abs(vn2(cp*1.72+vec2f(-t*0.28,t*0.41)+vec2f(11.4,3.7))*2.0-1.0);
sb+=u_frame.sunColorAmb.rgb*(clamp(pow(1.0-min(c1,c2),4.0)*1.65,0.0,2.0)*exp(-wdpt*0.34)*smoothstep(0.02,0.28,wdpt)*max(sn.y,0.1)*sv*0.147*u_frame.sunDirPower.w);
let mt=materials[i.mid];let sa=select(vec3f(0.42,0.135,0.058),mt.absorptionSss.rgb,dot(mt.absorptionSss.rgb,mt.absorptionSss.rgb)>0.001);let tr=exp(-sa*min(wdpt,35.0));
var vc=mix(vec3f(0.022,0.175,0.205)*(0.35+0.65*max(sn.y,0.1)),vec3f(0.008,0.042,0.078)*max(u_frame.sunColorAmb.w*0.7+0.3,0.25),clamp(1.0-exp(-wdpt*0.22),0.0,1.0));
vc+=vec3f(0.04,0.36,0.34)*u_frame.sunColorAmb.rgb*(pow(max(dot(V,-sn+N*0.45),0.0),4.0)*clamp(i.cr*0.9,0.0,1.0)*0.85*sv);
let nv=max(dot(N,V),1e-4);let R=reflect(-V,N);let H=safeNormalize(V+sn,N);let nh=max(dot(N,H),0.0);let nl=max(dot(N,sn),0.0);
var sp=u_frame.sunColorAmb.rgb*((dGgx(nh,0.028)*vGgx(nv,nl,0.028)*0.06+dGgx(nh,0.14)*vGgx(nv,nl,0.14)*0.025)*nl*u_frame.sunDirPower.w*sv);
let tl=min(u_frame.modeParams.z,256u);
if(tl<=8u){for(var li=0u;li<tl;li++){sp+=wSpecLt(u_frame.lights[li],i.wp,N,V,0.085);}}
else{let cl=trCluster(clamp(uv,vec2f(0.0),vec2f(0.999999)),sd0,max(np,0.01),max(fp,max(np,0.01)+1.0));
let cn=min(cl.y,64u);for(var ci=0u;ci<cn;ci++){sp+=wSpecLt(clusterLights[clusterIndices[cl.x+ci]],i.wp,N,V,0.085);}}
let envRefl=trEnv(vec3f(R.x,max(R.y,0.015),R.z),0.25);
let plRefl=calmPlanarRefl(uv,N,sd0,np,fp,mx);
let reflCol=mix(envRefl,plRefl.rgb,plRefl.a);
var wc=mix(sb*tr+vc*(vec3f(1.0)-tr),reflCol,fSch(nv,vec3f(0.02)).r)+sp;
let f1=fbm2(i.wp.xz*1.65+wd*(t*0.35));let fm=clamp(max(max(smoothstep(0.18,0.62,(1.0-smoothstep(0.02,0.92,wdpt))*(0.65+0.55*(sin(wdpt*9.5-t*2.8+f1*4.5)*0.5+0.5))*(0.55+0.65*f1)),(1.0-smoothstep(0.0,0.16,wdpt))*(0.6+0.4*vn2(i.wp.xz*4.8-wd*(t*0.6)))),smoothstep(0.74,1.15,i.cr+f1*0.35)*clamp((u_frame.waterWind.y-4.0)*0.08,0.0,0.65)),0.0,0.95);
wc=mix(wc,vec3f(0.92,0.95,0.98)*(u_frame.sunColorAmb.rgb*(max(nl,0.1)*u_frame.sunDirPower.w*0.24*sv)+mix(u_frame.skyHorizon.rgb,u_frame.skyZenith.rgb,0.4)*(0.45*max(u_frame.sunColorAmb.w,0.3))),fm);
wc=applyAerialFog(mix(sb,wc,clamp(max(smoothstep(0.0,0.06,rw),fm),0.0,1.0)),i.wp,u_frame);
if(u_frame.modeParams.x!=5u){let hLo=min(fp*0.42,1800.0);let hHi=min(fp*0.94,7600.0);let dH=smoothstep(hLo,max(hHi,hLo+200.0),cd);if(dH>0.001){wc=mix(wc,evalSkyRadiance(vd,u_frame,false),dH);}}
return vec4f(max(wc,vec3f(0.0)),1.0);}