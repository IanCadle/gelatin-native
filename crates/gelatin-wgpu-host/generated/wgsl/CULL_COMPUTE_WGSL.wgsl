struct CompactScatterRecord{posScale:vec4f,packed:vec4u};struct CU{planes:array<vec4f,6>,params:vec4u,cam:vec4f,bnd:vec4f};
@group(0)@binding(0)var<uniform>u:CU;@group(0)@binding(1)var<storage,read>sr:array<CompactScatterRecord>;@group(0)@binding(2)var<storage,read_write>vi:array<u32>;@group(0)@binding(3)var<storage,read_write>da:array<atomic<u32>>;
@compute @workgroup_size(64,1,1)fn cs_cull_scatter(@builtin(global_invocation_id)g:vec3u){let ix=g.x;if(ix>=u.params.x){return;}let r=sr[ix];let sc=abs(r.posScale.w);if(sc<=1e-5){return;}
let q0=vec4f(unpack2x16snorm(r.packed.x),unpack2x16snorm(r.packed.y));let ql=dot(q0,q0);let q=select(vec4f(0.0,0.0,0.0,1.0),q0*inverseSqrt(ql),ql>1e-8);
let bv=u.bnd.xyz*sc;let qt=2.0*cross(q.xyz,bv);let wc=r.posScale.xyz+bv+q.w*qt+cross(q.xyz,qt);let wr=max(u.bnd.w*sc,0.25);
if(u.cam.w>0.0){let df=wc-u.cam.xyz;if(dot(df,df)>(u.cam.w+wr)*(u.cam.w+wr)){return;}}
for(var p=0u;p<6u;p++){if(dot(u.planes[p].xyz,wc)+u.planes[p].w<-wr){return;}}vi[atomicAdd(&da[1],1u)]=ix;}