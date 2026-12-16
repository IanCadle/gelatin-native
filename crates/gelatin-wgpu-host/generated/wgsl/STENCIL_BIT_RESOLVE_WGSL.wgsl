override STENCIL_BIT:u32=1u;
@group(0)@binding(0)var srcStencil:texture_multisampled_2d<u32>;
@vertex fn vs_stencil_bit(@builtin(vertex_index)v:u32)->@builtin(position)vec4f{let p=vec2f(f32((v<<1u)&2u),f32(v&2u))*2.0-1.0;return vec4f(p,0.0,1.0);}
@fragment fn fs_stencil_bit(@builtin(position)p:vec4f){let sz=vec2i(textureDimensions(srcStencil));let s=textureLoad(srcStencil,clamp(vec2i(p.xy),vec2i(0),sz-vec2i(1)),0).x;if((s&STENCIL_BIT)==0u){discard;}}