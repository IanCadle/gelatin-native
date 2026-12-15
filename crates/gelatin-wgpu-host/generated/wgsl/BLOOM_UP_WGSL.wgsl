struct BU{td:vec4f,pm:vec4f};
@group(0)@binding(0)var<uniform>u:BU;
@group(0)@binding(1)var b0T:texture_2d<f32>;
@group(0)@binding(2)var b1T:texture_2d<f32>;
@group(0)@binding(3)var b2T:texture_2d<f32>;
@group(0)@binding(4)var sLU:sampler;
@group(0)@binding(5)var dstOut:texture_storage_2d<rgba16float,write>;
fn tent5(t:texture_2d<f32>,uv:vec2f,o:vec2f)->vec3f{
  let lo=vec2f(0.001);let hi=vec2f(0.999);
  return(textureSampleLevel(t,sLU,uv,0.0).rgb*4.0+textureSampleLevel(t,sLU,clamp(uv+vec2f(-o.x,-o.y),lo,hi),0.0).rgb+textureSampleLevel(t,sLU,clamp(uv+vec2f(o.x,-o.y),lo,hi),0.0).rgb+textureSampleLevel(t,sLU,clamp(uv+vec2f(-o.x,o.y),lo,hi),0.0).rgb+textureSampleLevel(t,sLU,clamp(uv+vec2f(o.x,o.y),lo,hi),0.0).rgb)*0.125;
}
@compute @workgroup_size(16,16,1)
fn cs_bloom_up(@builtin(global_invocation_id)gid:vec3u){
  let dOut=textureDimensions(dstOut);
  if(gid.x>=dOut.x||gid.y>=dOut.y){return;}
  let uv=(vec2f(gid.xy)+vec2f(0.5))/vec2f(dOut);
  let c0=tent5(b0T,uv,u.td.xy*1.25);
  let c1=tent5(b1T,uv,u.td.zw*1.35);
  let c2=tent5(b2T,uv,u.pm.xy*1.45);
  textureStore(dstOut,gid.xy,vec4f(max(c0*0.24+c1*0.42+c2*0.34,vec3f(0.0)),1.0));
}