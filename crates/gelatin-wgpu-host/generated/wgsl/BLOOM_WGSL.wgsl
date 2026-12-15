struct BU{td:vec4f,pm:vec4f};
@group(0)@binding(0)var<uniform>u:BU;
@group(0)@binding(1)var sT:texture_2d<f32>;
@group(0)@binding(2)var sL:sampler;
@group(0)@binding(3)var dst0:texture_storage_2d<rgba16float,write>;
@group(0)@binding(4)var dst1:texture_storage_2d<rgba16float,write>;
@group(0)@binding(5)var dst2:texture_storage_2d<rgba16float,write>;
var<workgroup>sh0:array<vec3f,256>;
var<workgroup>sh1:array<vec3f,64>;
fn lm(c:vec3f)->f32{return dot(c,vec3f(0.2126,0.7152,0.0722));}
@compute @workgroup_size(16,16,1)
fn cs_bloom_down(@builtin(local_invocation_id)lid:vec3u,@builtin(workgroup_id)wid:vec3u){
  let d0=textureDimensions(dst0);let coord0=wid.xy*16u+lid.xy;let lx=lid.x;let ly=lid.y;
  var v0=vec3f(0.0);
  if(coord0.x<d0.x&&coord0.y<d0.y){
    let uv=(vec2f(coord0)+vec2f(0.5))/vec2f(d0);let d=u.td.xy*0.75;
    let c0=max(textureSampleLevel(sT,sL,uv+vec2f(-d.x,-d.y),0.0).rgb,vec3f(0.0));
    let c1=max(textureSampleLevel(sT,sL,uv+vec2f(d.x,-d.y),0.0).rgb,vec3f(0.0));
    let c2=max(textureSampleLevel(sT,sL,uv+vec2f(-d.x,d.y),0.0).rgb,vec3f(0.0));
    let c3=max(textureSampleLevel(sT,sL,uv+vec2f(d.x,d.y),0.0).rgb,vec3f(0.0));
    let w0=1.0/(1.0+lm(c0));let w1=1.0/(1.0+lm(c1));let w2=1.0/(1.0+lm(c2));let w3=1.0/(1.0+lm(c3));
    let c=(c0*w0+c1*w1+c2*w2+c3*w3)/max(w0+w1+w2+w3,1e-4);
    let br=max(c.r,max(c.g,c.b));let k=max(u.pm.x*u.pm.y,1e-4);let sf=clamp(br-u.pm.x+k,0.0,2.0*k);
    v0=min(c*clamp(max((sf*sf)/(4.0*k),br-u.pm.x)/max(br,1e-4),0.0,1.0),vec3f(18.0));
    textureStore(dst0,coord0,vec4f(v0,1.0));
  }
  sh0[ly*16u+lx]=v0;workgroupBarrier();
  if(lx<8u&&ly<8u){
    let c1=wid.xy*8u+vec2u(lx,ly);let d1=textureDimensions(dst1);let i0=(ly*2u)*16u+lx*2u;
    let v1=0.25*(sh0[i0]+sh0[i0+1u]+sh0[i0+16u]+sh0[i0+17u]);
    if(c1.x<d1.x&&c1.y<d1.y){textureStore(dst1,c1,vec4f(v1,1.0));}
    sh1[ly*8u+lx]=v1;
  }
  workgroupBarrier();
  if(lx<4u&&ly<4u){
    let c2=wid.xy*4u+vec2u(lx,ly);let d2=textureDimensions(dst2);let i0=(ly*2u)*8u+lx*2u;
    let v2=0.25*(sh1[i0]+sh1[i0+1u]+sh1[i0+8u]+sh1[i0+9u]);
    if(c2.x<d2.x&&c2.y<d2.y){textureStore(dst2,c2,vec4f(v2,1.0));}
  }
}