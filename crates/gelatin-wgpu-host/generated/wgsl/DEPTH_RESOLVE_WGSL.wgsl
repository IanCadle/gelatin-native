@group(0)@binding(0)var dM:texture_depth_multisampled_2d;
struct DMinMax{@builtin(frag_depth)dMin:f32,@location(0)minMax:vec2f};
@vertex fn vs_resolve_depth(@builtin(vertex_index)v:u32)->@builtin(position)vec4f{return vec4f(vec2f(f32((v<<1u)&2u),f32(v&2u))*2.0-1.0,0.0,1.0);}
fn resolveMinMax(p:vec4f)->vec2f{let c=vec2i(p.xy);let n=textureNumSamples(dM);var dMin=1.0;var dMax=0.0;for(var s=0u;s<n;s++){let d=textureLoad(dM,c,i32(s));dMin=min(dMin,d);dMax=max(dMax,d);}return vec2f(dMin,dMax);}
@fragment fn fs_resolve_depth(@builtin(position)p:vec4f)->@builtin(frag_depth)f32{return resolveMinMax(p).x;}
@fragment fn fs_resolve_depth_minmax(@builtin(position)p:vec4f)->DMinMax{let mm=resolveMinMax(p);return DMinMax(mm.x,mm);}