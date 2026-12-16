//! Real native `wgpu 31.0.1` render & compute pipelines wired directly to Gelatin's
//! canonical extracted WGSL shaders (`SKY_WGSL`, `PBR_DIRECT_MESH_WGSL`, `PBR_MESH_SKINNED_WGSL`,
//! `CLUSTER_LIGHTS_WGSL`, `VISBUF_RASTER_WGSL`, `VISBUF_RESOLVE_DIRECT_SKY_WGSL`, `COMPOSITE_AGX_WGSL`)
//! for all 4 benchmark scenes (`furnace`, `lights256`, `clod`, `anim36`).

use std::path::Path;
use std::time::Instant;

use bytemuck::Zeroable;

use crate::host::{write_rgba8_png, GpuTimestampPool, NativeHost, OffscreenTarget};
use crate::scenes::{
    build_bench_scene_with_size, build_scene_frame_uniforms, measure_furnace_energy_diff,
    Anim36Simulation, BenchScene, BuiltSceneData, LightGpu, RenderInstanceGpu, SkinMetaGpu,
    VertexInCol, VertexInSkinned, VisUniformsGpu,
};
use crate::shaders::{
    CLUSTER_COUNT, CLUSTER_LIGHTS_WGSL, CLUSTER_MAX_LIGHTS, COMPOSITE_AGX_WGSL,
    MOTION_VECTORS_WGSL, PBR_DIRECT_MESH_WGSL, PBR_MESH_SKINNED_WGSL, PRE_SKIN_CSR_WGSL,
    PRE_SKIN_WGSL, SKY_WGSL, SSSS_BLUR_WGSL, VISBUF_RASTER_WGSL, VISBUF_RESOLVE_DIRECT_SKY_WGSL,
};

/// Exact frame-timing percentiles (`median`, `p95`, `p99`, `mean`).
#[derive(Clone, Copy, Debug, Default)]
pub struct PercentileStats {
    pub samples: usize,
    pub mean_ms: f64,
    pub median_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
}

impl PercentileStats {
    pub fn compute(values: &[f64]) -> Self {
        if values.is_empty() {
            return Self::default();
        }
        let mut sorted = values.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let n = sorted.len();
        let mean_ms = sorted.iter().sum::<f64>() / (n as f64);
        let pct = |p: f64| -> f64 {
            let idx = ((n - 1) as f64 * p).round() as usize;
            sorted[idx.min(n - 1)]
        };
        Self {
            samples: n,
            mean_ms,
            median_ms: pct(0.50),
            p95_ms: pct(0.95),
            p99_ms: pct(0.99),
        }
    }
}

/// Output metrics of running a native `wgpu` benchmark scene.
#[derive(Clone, Debug, Default)]
pub struct BenchRunReport {
    pub scene: String,
    pub frames: u32,
    pub cpu_encode: PercentileStats,
    pub gpu_pass: Option<PercentileStats>,
    pub furnace_diff: Option<f32>,
    pub virtual_triangles: u64,
    pub rapier_contacts: usize,
}

/// Shared Gelatin placeholder texture & sampler bundle matching `PBR_GROUP0_BINDINGS_WGSL` (`g0b0..g0b25`)
/// and `COMPOSITE_AGX_WGSL` (`g0b10` `u_autoExp`).
pub struct DefaultPbrResources {
    pub albedo_arr_view: wgpu::TextureView,
    pub normal_arr_view: wgpu::TextureView,
    pub orm_arr_view: wgpu::TextureView,
    pub shadow_arr_view: wgpu::TextureView,
    pub hdri_view: wgpu::TextureView,
    pub tex_sampler: wgpu::Sampler,
    pub shadow_sampler: wgpu::Sampler,
    pub hdri_sampler: wgpu::Sampler,
    pub mat_ext_buf: wgpu::Buffer,
    pub local_shadow_mats_buf: wgpu::Buffer,
    pub ddgi_uniform_buf: wgpu::Buffer,
    pub auto_exp_buf: wgpu::Buffer,
}

fn create_buffer_with_bytes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    bytes: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let size = (bytes.len().max(16) as u64 + 3) & !3;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !bytes.is_empty() {
        queue.write_buffer(&buf, 0, bytes);
    }
    buf
}

impl DefaultPbrResources {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let mk_2d_array = |label, format, layers, bytes: &[u8]| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: layers },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
            });
            if !bytes.is_empty() {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(bytes.len() as u32),
                        rows_per_image: Some(1),
                    },
                    wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                );
            }
            tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        };

        let albedo_arr_view = mk_2d_array("g4_def_albedo", wgpu::TextureFormat::Rgba8UnormSrgb, 2, &[255, 255, 255, 255]);
        let normal_arr_view = mk_2d_array("g4_def_normal", wgpu::TextureFormat::Rg8Unorm, 2, &[128, 128]);
        let orm_arr_view = mk_2d_array("g4_def_orm", wgpu::TextureFormat::Rgba8Unorm, 2, &[255, 255, 0, 255]);
        let shadow_arr_view = {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("g4_def_shadow"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 2 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
            });
            tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        };
        let hdri_view = {
            // Exact uniform [0.5, 0.5, 0.5, 1.0] IEEE-754 f16 (0x3800 = 0.5, 0x3c00 = 1.0) in baseline WebGPU 1.0 Rgba16Float.
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("g4_def_hdri_f16"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let f16_half_white: [u16; 4] = [0x3800, 0x3800, 0x3800, 0x3c00];
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&f16_half_white),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(8),
                    rows_per_image: Some(1),
                },
                wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            );
            tex.create_view(&wgpu::TextureViewDescriptor::default())
        };

        let tex_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("g4_tex_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("g4_shadow_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::GreaterEqual),
            ..Default::default()
        });
        let hdri_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("g4_hdri_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let mat_ext_buf = create_buffer_with_bytes(device, queue, "g4_mat_ext", &[0u8; 64], wgpu::BufferUsages::STORAGE);
        let local_shadow_mats_buf = create_buffer_with_bytes(
            device,
            queue,
            "g4_local_shadow_mats",
            &vec![0u8; 12 * 64],
            wgpu::BufferUsages::UNIFORM,
        );
        // DdgiCascadeUniform = 2 x DdgiCascadeDesc (4 x vec4 = 64 B) + globalParams (16 B) = 144 B (zeroed = DDGI disabled)
        let ddgi_uniform_buf = create_buffer_with_bytes(
            device,
            queue,
            "g4_ddgi_u",
            &[0u8; 144],
            wgpu::BufferUsages::UNIFORM,
        );
        // u_autoExp: vec4f = [1.0, 0.0, 0.0, 0.0] (.w == 0.0 => manual exposure)
        let auto_exp_init: [f32; 4] = [1.0, 0.0, 0.0, 0.0];
        let auto_exp_buf = create_buffer_with_bytes(
            device,
            queue,
            "g4_auto_exp",
            bytemuck::cast_slice(&auto_exp_init),
            wgpu::BufferUsages::STORAGE,
        );

        Self {
            albedo_arr_view,
            normal_arr_view,
            orm_arr_view,
            shadow_arr_view,
            hdri_view,
            tex_sampler,
            shadow_sampler,
            hdri_sampler,
            mat_ext_buf,
            local_shadow_mats_buf,
            ddgi_uniform_buf,
            auto_exp_buf,
        }
    }
}

fn vertex_in_col_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: &[wgpu::VertexAttribute] = &wgpu::vertex_attr_array![
        0 => Float32x3, // position
        1 => Float32x3, // normal
        2 => Float32x2, // uv
        3 => Float32x4, // attr
        4 => Float32x4, // vCol
        5 => Float32x2, // uv1
        6 => Float32x4, // tangent
    ];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<VertexInCol>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: ATTRS,
    }
}

fn vertex_in_skinned_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: &[wgpu::VertexAttribute] = &wgpu::vertex_attr_array![
        0 => Float32x3, // position
        1 => Float32x3, // normal
        2 => Float32x2, // uv
        3 => Float32x4, // attr
        4 => Uint32x4,  // joints
        5 => Float32x4, // weights
        6 => Float32x4, // vCol
        7 => Float32x2, // uv1
        8 => Float32x4, // tangent
    ];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<VertexInSkinned>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: ATTRS,
    }
}

fn create_pbr_group0_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    frame_buf: &wgpu::Buffer,
    mat_buf: &wgpu::Buffer,
    lights_buf: &wgpu::Buffer,
    cluster_grid_buf: &wgpu::Buffer,
    cluster_indices_buf: &wgpu::Buffer,
    def: &DefaultPbrResources,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("g4_pbr_g0"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: mat_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&def.albedo_arr_view) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&def.normal_arr_view) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&def.orm_arr_view) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&def.tex_sampler) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&def.shadow_arr_view) },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&def.shadow_sampler) },
            wgpu::BindGroupEntry { binding: 8, resource: lights_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 9, resource: cluster_grid_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 10, resource: cluster_indices_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(&def.hdri_view) },
            wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(&def.hdri_view) },
            wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::Sampler(&def.hdri_sampler) },
            wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::TextureView(&def.albedo_arr_view) },
            wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::TextureView(&def.normal_arr_view) },
            wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::TextureView(&def.orm_arr_view) },
            wgpu::BindGroupEntry { binding: 17, resource: def.mat_ext_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 18, resource: def.local_shadow_mats_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 19, resource: wgpu::BindingResource::TextureView(&def.shadow_arr_view) },
            wgpu::BindGroupEntry { binding: 25, resource: def.ddgi_uniform_buf.as_entire_binding() },
        ],
    })
}

/// Complete runnable native `wgpu 31.0.1` scene executor backing `--scene furnace | lights256 | clod | anim36`.
pub fn run_headless_scene_bench(
    host: &NativeHost,
    built: &mut BuiltSceneData,
    width: u32,
    height: u32,
    frames: u32,
    out_png: Option<&Path>,
) -> Result<BenchRunReport, String> {
    let target = OffscreenTarget::new(&host.device, width, height, wgpu::TextureFormat::Rgba8UnormSrgb);
    let def = DefaultPbrResources::new(&host.device, &host.queue);

    let frame_buf = host.create_buffer_with_bytes("g4_frame", &built.frame_uniforms, wgpu::BufferUsages::UNIFORM);
    let mat_buf = host.create_buffer_with_bytes(
        "g4_materials",
        bytemuck::cast_slice(&built.materials),
        wgpu::BufferUsages::STORAGE,
    );
    let dummy_light = [LightGpu::zeroed()];
    let lights_slice: &[LightGpu] = if built.lights.is_empty() { &dummy_light } else { &built.lights };
    let lights_buf = host.create_buffer_with_bytes(
        "g4_cluster_lights",
        bytemuck::cast_slice(lights_slice),
        wgpu::BufferUsages::STORAGE,
    );
    // 4610 x vec2u (4608 clusters + 2 metadata slots read at clusterGrid[4608u] & clusterGrid[4609u])
    let cluster_grid_buf = host.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("g4_cluster_grid"),
        size: ((CLUSTER_COUNT + 2) * 8) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let cluster_indices_buf = host.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("g4_cluster_indices"),
        size: (CLUSTER_COUNT * CLUSTER_MAX_LIGHTS * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    // Optional clustered lighting compute pipeline (`lights256`)
    let cluster_compute = if built.scene == BenchScene::Lights256 {
        let sm = host.create_shader_module("g4_cluster_lights_wgsl", CLUSTER_LIGHTS_WGSL);
        let pipe = host.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("g4_cluster_lights_pipe"),
            layout: None,
            module: &sm,
            entry_point: Some("cs_cluster_lights"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bg = host.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("g4_cluster_lights_bg"),
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: lights_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cluster_grid_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: cluster_indices_buf.as_entire_binding() },
            ],
        });
        Some((pipe, bg))
    } else {
        None
    };

    // Sky pipeline (`SKY_WGSL::vs_sky` / `fs_sky_direct`)
    let sky_sm = host.create_shader_module("g4_sky_wgsl", SKY_WGSL);
    let sky_pipe = host.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("g4_sky_direct_pipe"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &sky_sm,
            entry_point: Some("vs_sky"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &sky_sm,
            entry_point: Some("fs_sky_direct"),
            compilation_options: Default::default(),
            targets: &[Some(target.format.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    let sky_bg = host.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("g4_sky_bg"),
        layout: &sky_pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&def.hdri_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&def.hdri_sampler) },
        ],
    });

    let mut cpu_times = Vec::with_capacity(frames.max(1) as usize);
    let mut gpu_times = Vec::with_capacity(frames.max(1) as usize);
    let mut virtual_triangles = (built.indices.len() / 3) as u64 * (built.instances.len() as u64);
    let mut rapier_contacts = 0usize;

    match built.scene {
        BenchScene::Furnace | BenchScene::Lights256 => {
            let pbr_sm = host.create_shader_module("g4_pbr_direct_wgsl", PBR_DIRECT_MESH_WGSL);
            let pbr_pipe = host.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("g4_pbr_direct_pipe"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &pbr_sm,
                    entry_point: Some("vs_pbr_mesh"),
                    compilation_options: Default::default(),
                    buffers: &[Some(vertex_in_col_layout())],
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual), // Reversed-Z!
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &pbr_sm,
                    entry_point: Some("fs_pbr_direct"),
                    compilation_options: Default::default(),
                    targets: &[Some(target.format.into())],
                }),
                multiview_mask: None,
                cache: None,
            });
            let g0_bg = create_pbr_group0_bind_group(
                &host.device,
                &pbr_pipe.get_bind_group_layout(0),
                &frame_buf,
                &mat_buf,
                &lights_buf,
                &cluster_grid_buf,
                &cluster_indices_buf,
                &def,
            );
            let inst_buf = host.create_buffer_with_bytes(
                "g4_instances",
                bytemuck::cast_slice(&built.instances),
                wgpu::BufferUsages::STORAGE,
            );
            let g1_bg = host.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("g4_pbr_g1"),
                layout: &pbr_pipe.get_bind_group_layout(1),
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: inst_buf.as_entire_binding() }],
            });
            let vb = host.create_buffer_with_bytes("g4_vb", bytemuck::cast_slice(&built.vertices), wgpu::BufferUsages::VERTEX);
            let ib = host.create_buffer_with_bytes("g4_ib", bytemuck::cast_slice(&built.indices), wgpu::BufferUsages::INDEX);

            // Pre-record sky + instanced PBR spheres into a zero-overhead `GPURenderBundle`!
            let bundle = {
                let mut rbe = host.create_render_bundle_encoder("g4_pbr_bundle", target.format, Some(wgpu::TextureFormat::Depth32Float));
                rbe.set_pipeline(&sky_pipe);
                rbe.set_bind_group(0, &sky_bg, &[]);
                rbe.draw(0..3, 0..1);
                rbe.set_pipeline(&pbr_pipe);
                rbe.set_bind_group(0, &g0_bg, &[]);
                rbe.set_bind_group(1, &g1_bg, &[]);
                rbe.set_vertex_buffer(0, vb.slice(..));
                rbe.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                rbe.draw_indexed(0..(built.indices.len() as u32), 0, 0..(built.instances.len() as u32));
                rbe.finish(&wgpu::RenderBundleDescriptor { label: Some("g4_pbr_bundle") })
            };

            for f in 0..frames.max(1) {
                let t0 = Instant::now();
                let mut enc = host.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("g4_enc") });
                if let Some((ref cpipe, ref cbg)) = cluster_compute {
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("g4_cluster_pass"),
                        timestamp_writes: None,
                    });
                    cp.set_pipeline(cpipe);
                    cp.set_bind_group(0, cbg, &[]);
                    cp.dispatch_workgroups((CLUSTER_COUNT as u32 + 63) / 64, 1, 1);
                }
                {
                    let ts = host.timestamps.as_ref().map(|tp| tp.pass_writes(0, 1));
                    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("g4_pbr_pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &target.color_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &target.depth_view,
                            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: ts,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    rp.execute_bundles(std::iter::once(&bundle));
                }
                if let Some(tp) = &host.timestamps {
                    tp.resolve(&mut enc, 2);
                }
                let want_readback = (f + 1 == frames.max(1)) && (out_png.is_some() || built.scene == BenchScene::Furnace);
                if want_readback {
                    target.encode_copy_to_readback(&mut enc);
                }
                cpu_times.push(t0.elapsed().as_secs_f64() * 1000.0);
                host.queue.submit(std::iter::once(enc.finish()));
                if let Some(ms) = host.timestamps.as_ref().and_then(|tp| tp.read_pass_ms(&host.device, 0, 1)) {
                    gpu_times.push(ms);
                }
            }
        }
        BenchScene::Clod => {
            let slab = built
                .clod_slab
                .as_ref()
                .ok_or("clod scene requires built gelatin_native_meshlet.dll slab")?;
            virtual_triangles = slab.virtual_triangle_count;

            let vis_tex = host.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("g4_vis_tex"),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Uint,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let vis_view = vis_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let vis_u_buf = host.create_buffer_with_bytes("g4_vis_u", bytemuck::bytes_of(&slab.vis_uniforms), wgpu::BufferUsages::UNIFORM);
            let geom_buf = host.create_buffer_with_bytes("g4_geom_slab", bytemuck::cast_slice(&slab.geom_slab), wgpu::BufferUsages::STORAGE);
            let dyn_buf = host.create_buffer_with_bytes("g4_dyn_slab", bytemuck::cast_slice(&slab.dyn_slab), wgpu::BufferUsages::STORAGE);
            let list_buf = host.create_buffer_with_bytes("g4_vis_list", bytemuck::cast_slice(&slab.vis_list), wgpu::BufferUsages::STORAGE);

            let raster_sm = host.create_shader_module("g4_visbuf_raster_wgsl", VISBUF_RASTER_WGSL);
            let raster_pipe = host.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("g4_visbuf_raster_pipe"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &raster_sm,
                    entry_point: Some("vs_visbuf_raster"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &raster_sm,
                    entry_point: Some("fs_visbuf_raster"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::TextureFormat::R32Uint.into())],
                }),
                multiview_mask: None,
                cache: None,
            });
            let raster_g0 = host.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("g4_vis_raster_g0"),
                layout: &raster_pipe.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() }],
            });
            let raster_g1 = host.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("g4_vis_raster_g1"),
                layout: &raster_pipe.get_bind_group_layout(1),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: vis_u_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: geom_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: dyn_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: list_buf.as_entire_binding() },
                ],
            });

            let resolve_sm = host.create_shader_module("g4_visbuf_resolve_wgsl", VISBUF_RESOLVE_DIRECT_SKY_WGSL);
            let resolve_pipe = host.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("g4_visbuf_resolve_pipe"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &resolve_sm,
                    entry_point: Some("vs_visbuf_resolve"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &resolve_sm,
                    entry_point: Some("fs_visbuf_resolve"),
                    compilation_options: Default::default(),
                    targets: &[Some(target.format.into())],
                }),
                multiview_mask: None,
                cache: None,
            });
            let resolve_g0 = create_pbr_group0_bind_group(
                &host.device,
                &resolve_pipe.get_bind_group_layout(0),
                &frame_buf,
                &mat_buf,
                &lights_buf,
                &cluster_grid_buf,
                &cluster_indices_buf,
                &def,
            );
            let resolve_g1 = host.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("g4_vis_resolve_g1"),
                layout: &resolve_pipe.get_bind_group_layout(1),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: vis_u_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: geom_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: dyn_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: list_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&vis_view) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&def.albedo_arr_view) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&def.normal_arr_view) },
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&def.orm_arr_view) },
                ],
            });

            let raster_bundle = {
                let mut rbe = host.create_render_bundle_encoder("g4_clod_raster_bundle", wgpu::TextureFormat::R32Uint, Some(wgpu::TextureFormat::Depth32Float));
                rbe.set_pipeline(&raster_pipe);
                rbe.set_bind_group(0, &raster_g0, &[]);
                rbe.set_bind_group(1, &raster_g1, &[]);
                // 372 verts = 124 max triangles per meshlet (VISBUF_RASTER_WGSL early-outs `triId >= triCnt`).
                rbe.draw(0..372, 0..(slab.vis_list.len() as u32));
                rbe.finish(&wgpu::RenderBundleDescriptor { label: Some("g4_clod_raster_bundle") })
            };

            for f in 0..frames.max(1) {
                let t0 = Instant::now();
                let mut enc = host.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("g4_clod_enc") });
                {
                    let ts = host.timestamps.as_ref().map(|tp| tp.pass_writes(0, 1));
                    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("g4_vis_raster_pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &vis_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &target.depth_view,
                            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: ts,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    rp.execute_bundles(std::iter::once(&raster_bundle));
                }
                {
                    let ts_res = host.timestamps.as_ref().map(|tp| tp.pass_writes(2, 3));
                    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("g4_vis_resolve_pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &target.color_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: ts_res,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    rp.set_pipeline(&resolve_pipe);
                    rp.set_bind_group(0, &resolve_g0, &[]);
                    rp.set_bind_group(1, &resolve_g1, &[]);
                    rp.draw(0..3, 0..1);
                }
                if let Some(tp) = &host.timestamps {
                    tp.resolve(&mut enc, 4);
                }
                if f + 1 == frames.max(1) && out_png.is_some() {
                    target.encode_copy_to_readback(&mut enc);
                }
                cpu_times.push(t0.elapsed().as_secs_f64() * 1000.0);
                host.queue.submit(std::iter::once(enc.finish()));
                if let Some(ms) = host.timestamps.as_ref().and_then(|tp| tp.read_passes_ms(&host.device, &[(0, 1), (2, 3)])) {
                    gpu_times.push(ms);
                }
            }
        }
        BenchScene::Anim36 => {
            // Skinned PBR characters (`PBR_MESH_SKINNED_WGSL`) + `rapier3d` dynamic crates (`PBR_DIRECT_MESH_WGSL`)
            let hdr_tex = host.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("g4_anim_hdr"),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let skin_sm = host.create_shader_module("g4_pbr_skinned_wgsl", PBR_MESH_SKINNED_WGSL);
            let skin_pipe = host.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("g4_pbr_skinned_pipe"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &skin_sm,
                    entry_point: Some("vs_pbr_mesh_skinned"),
                    compilation_options: Default::default(),
                    buffers: &[Some(vertex_in_skinned_layout())],
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &skin_sm,
                    entry_point: Some("fs_pbr"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::TextureFormat::Rgba16Float.into())],
                }),
                multiview_mask: None,
                cache: None,
            });
            let skin_g0 = create_pbr_group0_bind_group(
                &host.device,
                &skin_pipe.get_bind_group_layout(0),
                &frame_buf,
                &mat_buf,
                &lights_buf,
                &cluster_grid_buf,
                &cluster_indices_buf,
                &def,
            );
            let char_inst_buf = host.create_buffer_with_bytes("g4_char_inst", bytemuck::cast_slice(&built.instances), wgpu::BufferUsages::STORAGE);
            let joint_buf = host.create_buffer_with_bytes("g4_joints", bytemuck::cast_slice(&built.joint_matrices), wgpu::BufferUsages::STORAGE);
            let morph_buf = host.create_buffer_with_bytes("g4_morphs", &[0u8; 64], wgpu::BufferUsages::STORAGE);
            let skin_meta = SkinMetaGpu {
                morph_weights0: [0.0; 4],
                morph_weights1: [0.0; 4],
                morph_indices0: [0; 4],
                morph_indices1: [0; 4],
                params: [65, 0, built.skinned_vertices.len() as u32, 0],
            };
            let skin_meta_buf = host.create_buffer_with_bytes("g4_skin_meta", bytemuck::bytes_of(&skin_meta), wgpu::BufferUsages::UNIFORM);
            let skin_g1 = host.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("g4_skin_g1"),
                layout: &skin_pipe.get_bind_group_layout(1),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: char_inst_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: joint_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: morph_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: skin_meta_buf.as_entire_binding() },
                ],
            });
            let skin_vb = host.create_buffer_with_bytes("g4_skin_vb", bytemuck::cast_slice(&built.skinned_vertices), wgpu::BufferUsages::VERTEX);
            let skin_ib = host.create_buffer_with_bytes("g4_skin_ib", bytemuck::cast_slice(&built.indices), wgpu::BufferUsages::INDEX);

            // Rigid-body crates pipeline (`PBR_DIRECT_MESH_WGSL` drawn directly on top after composite)
            let crate_sm = host.create_shader_module("g4_pbr_crates_wgsl", PBR_DIRECT_MESH_WGSL);
            let crate_pipe = host.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("g4_pbr_crates_pipe"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &crate_sm,
                    entry_point: Some("vs_pbr_mesh"),
                    compilation_options: Default::default(),
                    buffers: &[Some(vertex_in_col_layout())],
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &crate_sm,
                    entry_point: Some("fs_pbr_direct"),
                    compilation_options: Default::default(),
                    targets: &[Some(target.format.into())],
                }),
                multiview_mask: None,
                cache: None,
            });
            let crate_g0 = create_pbr_group0_bind_group(
                &host.device,
                &crate_pipe.get_bind_group_layout(0),
                &frame_buf,
                &mat_buf,
                &lights_buf,
                &cluster_grid_buf,
                &cluster_indices_buf,
                &def,
            );
            let crate_inst_buf = host.create_buffer_with_bytes(
                "g4_crate_inst",
                bytemuck::cast_slice(&built.crate_instances),
                wgpu::BufferUsages::STORAGE,
            );
            let crate_g1 = host.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("g4_crate_g1"),
                layout: &crate_pipe.get_bind_group_layout(1),
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: crate_inst_buf.as_entire_binding() }],
            });
            let crate_vb = host.create_buffer_with_bytes("g4_crate_vb", bytemuck::cast_slice(&built.crate_vertices), wgpu::BufferUsages::VERTEX);
            let crate_ib = host.create_buffer_with_bytes("g4_crate_ib", bytemuck::cast_slice(&built.crate_indices), wgpu::BufferUsages::INDEX);

            // Composite AgX tonemap (`COMPOSITE_AGX_WGSL`) from HDR -> sRGB output
            let comp_sm = host.create_shader_module("g4_comp_wgsl", COMPOSITE_AGX_WGSL);
            let comp_pipe = host.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("g4_comp_pipe"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &comp_sm,
                    entry_point: Some("vs_post"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &comp_sm,
                    entry_point: Some("fs_composite"),
                    compilation_options: Default::default(),
                    targets: &[Some(target.format.into())],
                }),
                multiview_mask: None,
                cache: None,
            });
            let water_u_buf = host.create_buffer_with_bytes("g4_water_u", &[0u8; 160], wgpu::BufferUsages::UNIFORM);
            let comp_depth_view = target.depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let comp_bg = host.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("g4_comp_bg"),
                layout: &comp_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&def.hdri_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&def.tex_sampler) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&def.hdri_view) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&def.hdri_view) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&def.hdri_view) },
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&comp_depth_view) },
                    wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&def.hdri_view) },
                    wgpu::BindGroupEntry { binding: 9, resource: water_u_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 10, resource: def.auto_exp_buf.as_entire_binding() },
                ],
            });

            for f in 0..frames.max(1) {
                let t0 = Instant::now();
                // Step 36x65-bone SIMD animation + real rapier3d 60 Hz physics every frame!
                if let Some(sim) = built.anim_sim.as_mut() {
                    let (_, contacts) = sim.step_frame((f as f32) / 60.0, 1.0 / 60.0);
                    rapier_contacts = contacts;
                    host.queue.write_buffer(&joint_buf, 0, bytemuck::cast_slice(&sim.joint_matrices));
                    let fresh_crates: Vec<RenderInstanceGpu> = sim.crate_instances(100, 1);
                    host.queue.write_buffer(&crate_inst_buf, 0, bytemuck::cast_slice(&fresh_crates));
                }

                let mut enc = host.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("g4_anim_enc") });
                {
                    let ts = host.timestamps.as_ref().map(|tp| tp.pass_writes(0, 1));
                    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("g4_anim_hdr_pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &hdr_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.08, g: 0.14, b: 0.24, a: 1.0 }), store: wgpu::StoreOp::Store },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &target.depth_view,
                            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: ts,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    rp.set_pipeline(&skin_pipe);
                    rp.set_bind_group(0, &skin_g0, &[]);
                    rp.set_bind_group(1, &skin_g1, &[]);
                    rp.set_vertex_buffer(0, skin_vb.slice(..));
                    rp.set_index_buffer(skin_ib.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..(built.indices.len() as u32), 0, 0..(built.instances.len() as u32));
                }
                {
                    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("g4_anim_composite_and_crates"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &target.color_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    rp.set_pipeline(&comp_pipe);
                    rp.set_bind_group(0, &comp_bg, &[]);
                    rp.draw(0..3, 0..1);
                }
                {
                    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("g4_anim_crates_pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &target.color_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &target.depth_view,
                            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    rp.set_pipeline(&crate_pipe);
                    rp.set_bind_group(0, &crate_g0, &[]);
                    rp.set_bind_group(1, &crate_g1, &[]);
                    rp.set_vertex_buffer(0, crate_vb.slice(..));
                    rp.set_index_buffer(crate_ib.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..(built.crate_indices.len() as u32), 0, 0..(built.crate_instances.len() as u32));
                }
                if let Some(tp) = &host.timestamps {
                    tp.resolve(&mut enc, 2);
                }
                if f + 1 == frames.max(1) && out_png.is_some() {
                    target.encode_copy_to_readback(&mut enc);
                }
                cpu_times.push(t0.elapsed().as_secs_f64() * 1000.0);
                host.queue.submit(std::iter::once(enc.finish()));
                if let Some(ms) = host.timestamps.as_ref().and_then(|tp| tp.read_pass_ms(&host.device, 0, 1)) {
                    gpu_times.push(ms);
                }
            }
        }
    }

    let mut furnace_diff = None;
    if out_png.is_some() || built.scene == BenchScene::Furnace {
        let rgba = target.readback_rgba8(&host.device)?;
        if built.scene == BenchScene::Furnace {
            furnace_diff = Some(measure_furnace_energy_diff(&rgba, width, height));
        }
        if let Some(p) = out_png {
            write_rgba8_png(p, width, height, &rgba)?;
        }
    }

    Ok(BenchRunReport {
        scene: built.scene.name().to_string(),
        frames: frames.max(1),
        cpu_encode: PercentileStats::compute(&cpu_times),
        gpu_pass: if gpu_times.is_empty() { None } else { Some(PercentileStats::compute(&gpu_times)) },
        furnace_diff,
        virtual_triangles,
        rapier_contacts,
    })
}

/// Pure-CPU `naga 31.0.1` contract check verifying every entry point & bind group slot referenced
/// by `pipelines.rs` exists in the canonical extracted Gelatin WGSL ASTs (0 GPU touches!).
pub fn verify_pipeline_shader_contracts_cpu() -> Result<usize, String> {
    let contracts: &[(&str, &str, &[&str], &[(u32, u32)])] = &[
        ("SKY_WGSL", SKY_WGSL, &["vs_sky", "fs_sky_direct"], &[(0, 0), (0, 1), (0, 2)]),
        (
            "PBR_DIRECT_MESH_WGSL",
            PBR_DIRECT_MESH_WGSL,
            &["vs_pbr_mesh", "fs_pbr_direct"],
            &[(0, 0), (0, 1), (0, 8), (0, 9), (0, 10), (0, 19), (0, 25), (1, 0)],
        ),
        (
            "PBR_MESH_SKINNED_WGSL",
            PBR_MESH_SKINNED_WGSL,
            &["vs_pbr_mesh_skinned", "fs_pbr"],
            &[(0, 0), (0, 1), (0, 25), (1, 0), (1, 1), (1, 2), (1, 3)],
        ),
        (
            "CLUSTER_LIGHTS_WGSL",
            CLUSTER_LIGHTS_WGSL,
            &["cs_cluster_lights"],
            &[(0, 0), (0, 1), (0, 2), (0, 3)],
        ),
        (
            "VISBUF_RASTER_WGSL",
            VISBUF_RASTER_WGSL,
            &["vs_visbuf_raster", "fs_visbuf_raster"],
            &[(0, 0), (1, 0), (1, 1), (1, 2), (1, 3)],
        ),
        (
            "VISBUF_RESOLVE_DIRECT_SKY_WGSL",
            VISBUF_RESOLVE_DIRECT_SKY_WGSL,
            &["vs_visbuf_resolve", "fs_visbuf_resolve"],
            &[(0, 0), (0, 1), (0, 25), (1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7)],
        ),
        (
            "COMPOSITE_AGX_WGSL",
            COMPOSITE_AGX_WGSL,
            &["vs_post", "fs_composite"],
            &[(0, 0), (0, 1), (0, 7), (0, 9), (0, 10)],
        ),
        (
            "PRE_SKIN_WGSL",
            PRE_SKIN_WGSL,
            &["cs_pre_skin"],
            &[(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6)],
        ),
        (
            "PRE_SKIN_CSR_WGSL",
            PRE_SKIN_CSR_WGSL,
            &["cs_pre_skin_csr"],
            &[(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7)],
        ),
        (
            "MOTION_VECTORS_WGSL",
            MOTION_VECTORS_WGSL,
            &["vs_motion_rigid", "vs_motion_dynamic", "fs_motion_vec"],
            &[(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)],
        ),
        (
            "SSSS_BLUR_WGSL",
            SSSS_BLUR_WGSL,
            &["vs_ssss", "fs_ssss_blur_h", "fs_ssss_blur_v_comp"],
            &[(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)],
        ),
    ];

    for &(label, src, req_entries, req_bindings) in contracts {
        let module = naga::front::wgsl::parse_str(src)
            .map_err(|e| format!("{label} parse error: {}", e.emit_to_string(src)))?;
        // Verify WGSL `struct FrameUniforms` fits inside Rust `FrameUniformsGpu` (`1280..=1408 B`, zero UBO underflow!)
        if let Some((_, ty)) = module.types.iter().find(|(_, t)| t.name.as_deref() == Some("FrameUniforms")) {
            if let naga::TypeInner::Struct { span, .. } = ty.inner {
                let rust_size = std::mem::size_of::<crate::scenes::FrameUniformsGpu>() as u32;
                let base_size = crate::shaders::FRAME_UNIFORM_BYTES as u32;
                if span < base_size || span > rust_size {
                    return Err(format!(
                        "{label}: WGSL FrameUniforms span ({span} B) outside [{base_size}, {rust_size}] B"
                    ));
                }
            }
        }
        // Verify WGSL `struct VisUniforms` exact byte span matches Rust `VisUniformsGpu` (`80 B`, zero UBO drift!)
        if let Some((_, ty)) = module.types.iter().find(|(_, t)| t.name.as_deref() == Some("VisUniforms")) {
            if let naga::TypeInner::Struct { span, .. } = ty.inner {
                let rust_size = std::mem::size_of::<crate::scenes::VisUniformsGpu>() as u32;
                if span != rust_size {
                    return Err(format!(
                        "{label}: WGSL VisUniforms span ({span} B) != Rust VisUniformsGpu ({rust_size} B)"
                    ));
                }
            }
        }
        for &ep in req_entries {
            if !module.entry_points.iter().any(|e| e.name == ep) {
                return Err(format!("{label}: missing entry point '{ep}'"));
            }
        }
        for &(g, b) in req_bindings {
            let found = module.global_variables.iter().any(|(_, gv)| {
                matches!(gv.binding, Some(rb) if rb.group == g && rb.binding == b)
            });
            if !found {
                return Err(format!("{label}: missing @group({g}) @binding({b})"));
            }
        }
    }
    Ok(contracts.len())
}

// ============================================================================
// Reusable Live Scene Render Session (Desktop Swapchain, iOS Metal, Headless)
// ============================================================================

enum SessionPassMode {
    DirectPbr {
        pbr_pipe: wgpu::RenderPipeline,
        g0_bg: wgpu::BindGroup,
        g1_bg: wgpu::BindGroup,
        vb: wgpu::Buffer,
        ib: wgpu::Buffer,
        index_count: u32,
        instance_count: u32,
        bundle: wgpu::RenderBundle,
    },
    ClodVisBuffer {
        raster_pipe: wgpu::RenderPipeline,
        raster_g0: wgpu::BindGroup,
        raster_g1: wgpu::BindGroup,
        resolve_pipe: wgpu::RenderPipeline,
        resolve_g0: wgpu::BindGroup,
        resolve_g1: wgpu::BindGroup,
        vis_u_buf: wgpu::Buffer,
        vis_uniforms: VisUniformsGpu,
        geom_buf: wgpu::Buffer,
        dyn_buf: wgpu::Buffer,
        list_buf: wgpu::Buffer,
        vis_tex: wgpu::Texture,
        vis_view: wgpu::TextureView,
        vis_list_len: u32,
    },
    Anim36Skinned {
        hdr_tex: wgpu::Texture,
        hdr_view: wgpu::TextureView,
        skin_pipe: wgpu::RenderPipeline,
        skin_g0: wgpu::BindGroup,
        skin_g1: wgpu::BindGroup,
        skin_vb: wgpu::Buffer,
        skin_ib: wgpu::Buffer,
        skin_index_count: u32,
        skin_instance_count: u32,
        joint_buf: wgpu::Buffer,
        crate_pipe: wgpu::RenderPipeline,
        crate_g0: wgpu::BindGroup,
        crate_g1: wgpu::BindGroup,
        crate_vb: wgpu::Buffer,
        crate_ib: wgpu::Buffer,
        crate_index_count: u32,
        crate_instance_count: u32,
        crate_inst_buf: wgpu::Buffer,
        comp_pipe: wgpu::RenderPipeline,
        comp_bg: wgpu::BindGroup,
        water_u_buf: wgpu::Buffer,
        anim_sim: Option<Anim36Simulation>,
        rapier_contacts: usize,
    },
}

/// Reusable live Gelatin `wgpu 31.0.1` scene renderer supporting Metal surfaces, desktop swapchains,
/// and headless offscreen targets with zero shader/pipeline duplication.
pub struct SceneRenderSession {
    scene: BenchScene,
    width: u32,
    height: u32,
    color_format: wgpu::TextureFormat,
    def: DefaultPbrResources,
    frame_buf: wgpu::Buffer,
    _mat_buf: wgpu::Buffer,
    _lights_buf: wgpu::Buffer,
    _cluster_grid_buf: wgpu::Buffer,
    _cluster_indices_buf: wgpu::Buffer,
    cluster_compute: Option<(wgpu::ComputePipeline, wgpu::BindGroup)>,
    sky_pipe: wgpu::RenderPipeline,
    sky_bg: wgpu::BindGroup,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    mode: SessionPassMode,
    vertex_count: usize,
    triangle_count: usize,
    virtual_triangles: u64,
    base_buffer_bytes: u64,
    elapsed_sec: f32,
    frame_index: u64,
}

fn create_depth_texture(device: &wgpu::Device, width: u32, height: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("g4_session_depth_rz"),
        size: wgpu::Extent3d { width: width.max(1), height: height.max(1), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn create_hdr_texture(device: &wgpu::Device, width: u32, height: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("g4_session_hdr"),
        size: wgpu::Extent3d { width: width.max(1), height: height.max(1), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn create_vis_texture(device: &wgpu::Device, width: u32, height: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("g4_session_vis"),
        size: wgpu::Extent3d { width: width.max(1), height: height.max(1), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Uint,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

impl SceneRenderSession {
    /// Build canonical Gelatin WGSL pipelines and upload scene geometry/uniforms for `scene`.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: BenchScene,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) -> Result<Self, String> {
        let w = width.max(1);
        let h = height.max(1);
        let mut built = build_bench_scene_with_size(scene, w, h);
        let def = DefaultPbrResources::new(device, queue);

        let frame_buf = create_buffer_with_bytes(device, queue, "g4_session_frame", &built.frame_uniforms, wgpu::BufferUsages::UNIFORM);
        let mat_buf = create_buffer_with_bytes(
            device,
            queue,
            "g4_session_materials",
            bytemuck::cast_slice(&built.materials),
            wgpu::BufferUsages::STORAGE,
        );
        let dummy_light = [LightGpu::zeroed()];
        let lights_slice: &[LightGpu] = if built.lights.is_empty() { &dummy_light } else { &built.lights };
        let lights_buf = create_buffer_with_bytes(
            device,
            queue,
            "g4_session_lights",
            bytemuck::cast_slice(lights_slice),
            wgpu::BufferUsages::STORAGE,
        );
        let cluster_grid_size = ((CLUSTER_COUNT + 2) * 8) as u64;
        let cluster_grid_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("g4_session_cluster_grid"),
            size: cluster_grid_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cluster_indices_size = (CLUSTER_COUNT * CLUSTER_MAX_LIGHTS * 4) as u64;
        let cluster_indices_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("g4_session_cluster_indices"),
            size: cluster_indices_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut base_buffer_bytes = frame_buf.size()
            + mat_buf.size()
            + lights_buf.size()
            + cluster_grid_size
            + cluster_indices_size;

        let cluster_compute = if scene == BenchScene::Lights256 {
            let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("g4_session_cluster_wgsl"),
                source: wgpu::ShaderSource::Wgsl(CLUSTER_LIGHTS_WGSL.into()),
            });
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("g4_session_cluster_pipe"),
                layout: None,
                module: &sm,
                entry_point: Some("cs_cluster_lights"),
                compilation_options: Default::default(),
                cache: None,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("g4_session_cluster_bg"),
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: lights_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: cluster_grid_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: cluster_indices_buf.as_entire_binding() },
                ],
            });
            Some((pipe, bg))
        } else {
            None
        };

        let sky_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("g4_session_sky_wgsl"),
            source: wgpu::ShaderSource::Wgsl(SKY_WGSL.into()),
        });
        let sky_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("g4_session_sky_pipe"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &sky_sm,
                entry_point: Some("vs_sky"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &sky_sm,
                entry_point: Some("fs_sky_direct"),
                compilation_options: Default::default(),
                targets: &[Some(color_format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let sky_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("g4_session_sky_bg"),
            layout: &sky_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&def.hdri_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&def.hdri_sampler) },
            ],
        });

        let (depth_tex, depth_view) = create_depth_texture(device, w, h);
        let vertex_count = built.vertices.len();
        let triangle_count = built.indices.len() / 3;
        let mut virtual_triangles = (triangle_count as u64) * (built.instances.len().max(1) as u64);

        let mode = match scene {
            BenchScene::Clod if built.clod_slab.is_some() => {
                let slab = built.clod_slab.take().unwrap();
                virtual_triangles = slab.virtual_triangle_count;
                let (vis_tex, vis_view) = create_vis_texture(device, w, h);
                let vis_u_buf = create_buffer_with_bytes(device, queue, "g4_s_vis_u", bytemuck::bytes_of(&slab.vis_uniforms), wgpu::BufferUsages::UNIFORM);
                let geom_buf = create_buffer_with_bytes(device, queue, "g4_s_geom", bytemuck::cast_slice(&slab.geom_slab), wgpu::BufferUsages::STORAGE);
                let dyn_buf = create_buffer_with_bytes(device, queue, "g4_s_dyn", bytemuck::cast_slice(&slab.dyn_slab), wgpu::BufferUsages::STORAGE);
                let list_buf = create_buffer_with_bytes(device, queue, "g4_s_list", bytemuck::cast_slice(&slab.vis_list), wgpu::BufferUsages::STORAGE);
                base_buffer_bytes += vis_u_buf.size() + geom_buf.size() + dyn_buf.size() + list_buf.size();

                let raster_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("g4_s_vis_raster_wgsl"),
                    source: wgpu::ShaderSource::Wgsl(VISBUF_RASTER_WGSL.into()),
                });
                let raster_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("g4_s_vis_raster_pipe"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &raster_sm,
                        entry_point: Some("vs_visbuf_raster"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Back), ..Default::default() },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &raster_sm,
                        entry_point: Some("fs_visbuf_raster"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::TextureFormat::R32Uint.into())],
                    }),
                    multiview_mask: None,
                    cache: None,
                });
                let raster_g0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("g4_s_vis_raster_g0"),
                    layout: &raster_pipe.get_bind_group_layout(0),
                    entries: &[wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() }],
                });
                let raster_g1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("g4_s_vis_raster_g1"),
                    layout: &raster_pipe.get_bind_group_layout(1),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: vis_u_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: geom_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: dyn_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: list_buf.as_entire_binding() },
                    ],
                });

                let resolve_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("g4_s_vis_resolve_wgsl"),
                    source: wgpu::ShaderSource::Wgsl(VISBUF_RESOLVE_DIRECT_SKY_WGSL.into()),
                });
                let resolve_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("g4_s_vis_resolve_pipe"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &resolve_sm,
                        entry_point: Some("vs_visbuf_resolve"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &resolve_sm,
                        entry_point: Some("fs_visbuf_resolve"),
                        compilation_options: Default::default(),
                        targets: &[Some(color_format.into())],
                    }),
                    multiview_mask: None,
                    cache: None,
                });
                let resolve_g0 = create_pbr_group0_bind_group(
                    device,
                    &resolve_pipe.get_bind_group_layout(0),
                    &frame_buf,
                    &mat_buf,
                    &lights_buf,
                    &cluster_grid_buf,
                    &cluster_indices_buf,
                    &def,
                );
                let resolve_g1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("g4_s_vis_resolve_g1"),
                    layout: &resolve_pipe.get_bind_group_layout(1),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: vis_u_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: geom_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: dyn_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: list_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&vis_view) },
                        wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&def.albedo_arr_view) },
                        wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&def.normal_arr_view) },
                        wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&def.orm_arr_view) },
                    ],
                });

                SessionPassMode::ClodVisBuffer {
                    raster_pipe,
                    raster_g0,
                    raster_g1,
                    resolve_pipe,
                    resolve_g0,
                    resolve_g1,
                    vis_u_buf,
                    vis_uniforms: slab.vis_uniforms,
                    geom_buf,
                    dyn_buf,
                    list_buf,
                    vis_tex,
                    vis_view,
                    vis_list_len: slab.vis_list.len() as u32,
                }
            }
            BenchScene::Anim36 => {
                let (hdr_tex, hdr_view) = create_hdr_texture(device, w, h);

                let skin_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("g4_s_skin_wgsl"),
                    source: wgpu::ShaderSource::Wgsl(PBR_MESH_SKINNED_WGSL.into()),
                });
                let skin_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("g4_s_skin_pipe"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &skin_sm,
                        entry_point: Some("vs_pbr_mesh_skinned"),
                        compilation_options: Default::default(),
                        buffers: &[Some(vertex_in_skinned_layout())],
                    },
                    primitive: wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Back), ..Default::default() },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &skin_sm,
                        entry_point: Some("fs_pbr"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::TextureFormat::Rgba16Float.into())],
                    }),
                    multiview_mask: None,
                    cache: None,
                });
                let skin_g0 = create_pbr_group0_bind_group(
                    device,
                    &skin_pipe.get_bind_group_layout(0),
                    &frame_buf,
                    &mat_buf,
                    &lights_buf,
                    &cluster_grid_buf,
                    &cluster_indices_buf,
                    &def,
                );
                let char_inst_buf = create_buffer_with_bytes(device, queue, "g4_s_char_inst", bytemuck::cast_slice(&built.instances), wgpu::BufferUsages::STORAGE);
                let joint_buf = create_buffer_with_bytes(device, queue, "g4_s_joints", bytemuck::cast_slice(&built.joint_matrices), wgpu::BufferUsages::STORAGE);
                let morph_buf = create_buffer_with_bytes(device, queue, "g4_s_morphs", &[0u8; 64], wgpu::BufferUsages::STORAGE);
                let skin_meta = SkinMetaGpu {
                    morph_weights0: [0.0; 4],
                    morph_weights1: [0.0; 4],
                    morph_indices0: [0; 4],
                    morph_indices1: [0; 4],
                    params: [65, 0, built.skinned_vertices.len() as u32, 0],
                };
                let skin_meta_buf = create_buffer_with_bytes(device, queue, "g4_s_skin_meta", bytemuck::bytes_of(&skin_meta), wgpu::BufferUsages::UNIFORM);
                let skin_g1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("g4_s_skin_g1"),
                    layout: &skin_pipe.get_bind_group_layout(1),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: char_inst_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: joint_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: morph_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: skin_meta_buf.as_entire_binding() },
                    ],
                });
                let skin_vb = create_buffer_with_bytes(device, queue, "g4_s_skin_vb", bytemuck::cast_slice(&built.skinned_vertices), wgpu::BufferUsages::VERTEX);
                let skin_ib = create_buffer_with_bytes(device, queue, "g4_s_skin_ib", bytemuck::cast_slice(&built.indices), wgpu::BufferUsages::INDEX);

                let crate_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("g4_s_crate_wgsl"),
                    source: wgpu::ShaderSource::Wgsl(PBR_DIRECT_MESH_WGSL.into()),
                });
                let crate_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("g4_s_crate_pipe"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &crate_sm,
                        entry_point: Some("vs_pbr_mesh"),
                        compilation_options: Default::default(),
                        buffers: &[Some(vertex_in_col_layout())],
                    },
                    primitive: wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Back), ..Default::default() },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &crate_sm,
                        entry_point: Some("fs_pbr_direct"),
                        compilation_options: Default::default(),
                        targets: &[Some(color_format.into())],
                    }),
                    multiview_mask: None,
                    cache: None,
                });
                let crate_g0 = create_pbr_group0_bind_group(
                    device,
                    &crate_pipe.get_bind_group_layout(0),
                    &frame_buf,
                    &mat_buf,
                    &lights_buf,
                    &cluster_grid_buf,
                    &cluster_indices_buf,
                    &def,
                );
                let crate_inst_buf = create_buffer_with_bytes(device, queue, "g4_s_crate_inst", bytemuck::cast_slice(&built.crate_instances), wgpu::BufferUsages::STORAGE);
                let crate_g1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("g4_s_crate_g1"),
                    layout: &crate_pipe.get_bind_group_layout(1),
                    entries: &[wgpu::BindGroupEntry { binding: 0, resource: crate_inst_buf.as_entire_binding() }],
                });
                let crate_vb = create_buffer_with_bytes(device, queue, "g4_s_crate_vb", bytemuck::cast_slice(&built.crate_vertices), wgpu::BufferUsages::VERTEX);
                let crate_ib = create_buffer_with_bytes(device, queue, "g4_s_crate_ib", bytemuck::cast_slice(&built.crate_indices), wgpu::BufferUsages::INDEX);

                let comp_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("g4_s_comp_wgsl"),
                    source: wgpu::ShaderSource::Wgsl(COMPOSITE_AGX_WGSL.into()),
                });
                let comp_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("g4_s_comp_pipe"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &comp_sm,
                        entry_point: Some("vs_post"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &comp_sm,
                        entry_point: Some("fs_composite"),
                        compilation_options: Default::default(),
                        targets: &[Some(color_format.into())],
                    }),
                    multiview_mask: None,
                    cache: None,
                });
                let water_u_buf = create_buffer_with_bytes(device, queue, "g4_s_water_u", &[0u8; 160], wgpu::BufferUsages::UNIFORM);
                let comp_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("g4_s_comp_bg"),
                    layout: &comp_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&def.hdri_view) },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&def.tex_sampler) },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&def.hdri_view) },
                        wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&def.hdri_view) },
                        wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&def.hdri_view) },
                        wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&depth_view) },
                        wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&def.hdri_view) },
                        wgpu::BindGroupEntry { binding: 9, resource: water_u_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 10, resource: def.auto_exp_buf.as_entire_binding() },
                    ],
                });
                base_buffer_bytes += char_inst_buf.size()
                    + joint_buf.size()
                    + skin_vb.size()
                    + skin_ib.size()
                    + crate_inst_buf.size()
                    + crate_vb.size()
                    + crate_ib.size();

                SessionPassMode::Anim36Skinned {
                    hdr_tex,
                    hdr_view,
                    skin_pipe,
                    skin_g0,
                    skin_g1,
                    skin_vb,
                    skin_ib,
                    skin_index_count: built.indices.len() as u32,
                    skin_instance_count: built.instances.len() as u32,
                    joint_buf,
                    crate_pipe,
                    crate_g0,
                    crate_g1,
                    crate_vb,
                    crate_ib,
                    crate_index_count: built.crate_indices.len() as u32,
                    crate_instance_count: built.crate_instances.len() as u32,
                    crate_inst_buf,
                    comp_pipe,
                    comp_bg,
                    water_u_buf,
                    anim_sim: built.anim_sim.take(),
                    rapier_contacts: 0,
                }
            }
            // Furnace, Lights256, and mobile Clod (when optional desktop native meshlet cdylib is absent)
            _ => {
                let pbr_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("g4_s_pbr_direct_wgsl"),
                    source: wgpu::ShaderSource::Wgsl(PBR_DIRECT_MESH_WGSL.into()),
                });
                let pbr_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("g4_s_pbr_direct_pipe"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &pbr_sm,
                        entry_point: Some("vs_pbr_mesh"),
                        compilation_options: Default::default(),
                        buffers: &[Some(vertex_in_col_layout())],
                    },
                    primitive: wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Back), ..Default::default() },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &pbr_sm,
                        entry_point: Some("fs_pbr_direct"),
                        compilation_options: Default::default(),
                        targets: &[Some(color_format.into())],
                    }),
                    multiview_mask: None,
                    cache: None,
                });
                let g0_bg = create_pbr_group0_bind_group(
                    device,
                    &pbr_pipe.get_bind_group_layout(0),
                    &frame_buf,
                    &mat_buf,
                    &lights_buf,
                    &cluster_grid_buf,
                    &cluster_indices_buf,
                    &def,
                );
                let inst_buf = create_buffer_with_bytes(
                    device,
                    queue,
                    "g4_s_instances",
                    bytemuck::cast_slice(&built.instances),
                    wgpu::BufferUsages::STORAGE,
                );
                let g1_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("g4_s_pbr_g1"),
                    layout: &pbr_pipe.get_bind_group_layout(1),
                    entries: &[wgpu::BindGroupEntry { binding: 0, resource: inst_buf.as_entire_binding() }],
                });
                let vb = create_buffer_with_bytes(device, queue, "g4_s_vb", bytemuck::cast_slice(&built.vertices), wgpu::BufferUsages::VERTEX);
                let ib = create_buffer_with_bytes(device, queue, "g4_s_ib", bytemuck::cast_slice(&built.indices), wgpu::BufferUsages::INDEX);
                base_buffer_bytes += inst_buf.size() + vb.size() + ib.size();

                let index_count = built.indices.len() as u32;
                let instance_count = built.instances.len() as u32;
                let color_formats = [Some(color_format)];
                let mut rbe = device.create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                    label: Some("g4_s_pbr_bundle"),
                    color_formats: &color_formats,
                    depth_stencil: Some(wgpu::RenderBundleDepthStencil {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_read_only: false,
                        stencil_read_only: false,
                    }),
                    sample_count: 1,
                    multiview: None,
                });
                rbe.set_pipeline(&sky_pipe);
                rbe.set_bind_group(0, &sky_bg, &[]);
                rbe.draw(0..3, 0..1);
                rbe.set_pipeline(&pbr_pipe);
                rbe.set_bind_group(0, &g0_bg, &[]);
                rbe.set_bind_group(1, &g1_bg, &[]);
                rbe.set_vertex_buffer(0, vb.slice(..));
                rbe.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                rbe.draw_indexed(0..index_count, 0, 0..instance_count);
                let bundle = rbe.finish(&wgpu::RenderBundleDescriptor { label: Some("g4_s_pbr_bundle") });

                SessionPassMode::DirectPbr {
                    pbr_pipe,
                    g0_bg,
                    g1_bg,
                    vb,
                    ib,
                    index_count,
                    instance_count,
                    bundle,
                }
            }
        };

        Ok(Self {
            scene,
            width: w,
            height: h,
            color_format,
            def,
            frame_buf,
            _mat_buf: mat_buf,
            _lights_buf: lights_buf,
            _cluster_grid_buf: cluster_grid_buf,
            _cluster_indices_buf: cluster_indices_buf,
            cluster_compute,
            sky_pipe,
            sky_bg,
            depth_tex,
            depth_view,
            mode,
            vertex_count,
            triangle_count,
            virtual_triangles,
            base_buffer_bytes,
            elapsed_sec: 0.0,
            frame_index: 0,
        })
    }

    pub fn scene(&self) -> BenchScene {
        self.scene
    }

    pub fn color_format(&self) -> wgpu::TextureFormat {
        self.color_format
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn vertex_count(&self) -> usize {
        self.vertex_count
    }

    pub fn triangle_count(&self) -> usize {
        self.triangle_count
    }

    pub fn virtual_triangles(&self) -> u64 {
        self.virtual_triangles
    }

    pub fn rapier_contacts(&self) -> usize {
        match &self.mode {
            SessionPassMode::Anim36Skinned { rapier_contacts, .. } => *rapier_contacts,
            _ => 0,
        }
    }

    /// Approximate GPU memory footprint in bytes (buffers + active render targets + depth).
    pub fn estimated_vram_bytes(&self) -> u64 {
        let px = (self.width as u64) * (self.height as u64);
        let depth_bytes = px * 4;
        let extra_tex_bytes = match &self.mode {
            SessionPassMode::DirectPbr { .. } => 0,
            SessionPassMode::ClodVisBuffer { .. } => px * 4,
            SessionPassMode::Anim36Skinned { .. } => px * 8,
        };
        self.base_buffer_bytes + depth_bytes + extra_tex_bytes
    }

    /// Resize internal depth + intermediate targets and rebind dependent bind groups.
    pub fn resize(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if w == self.width && h == self.height {
            return;
        }
        self.width = w;
        self.height = h;
        let (depth_tex, depth_view) = create_depth_texture(device, w, h);
        self.depth_tex = depth_tex;
        self.depth_view = depth_view;

        match &mut self.mode {
            SessionPassMode::DirectPbr { .. } => {}
            SessionPassMode::ClodVisBuffer {
                resolve_pipe,
                resolve_g1,
                vis_u_buf,
                vis_uniforms,
                geom_buf,
                dyn_buf,
                list_buf,
                vis_tex,
                vis_view,
                ..
            } => {
                let (nt, nv) = create_vis_texture(device, w, h);
                *vis_tex = nt;
                *vis_view = nv;
                vis_uniforms.screen = [w as f32, h as f32, 1.0 / (w as f32), 1.0 / (h as f32)];
                queue.write_buffer(vis_u_buf, 0, bytemuck::bytes_of(vis_uniforms));
                *resolve_g1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("g4_s_vis_resolve_g1"),
                    layout: &resolve_pipe.get_bind_group_layout(1),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: vis_u_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: geom_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: dyn_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: list_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(vis_view) },
                        wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&self.def.albedo_arr_view) },
                        wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&self.def.normal_arr_view) },
                        wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&self.def.orm_arr_view) },
                    ],
                });
            }
            SessionPassMode::Anim36Skinned {
                hdr_tex,
                hdr_view,
                comp_pipe,
                comp_bg,
                water_u_buf,
                ..
            } => {
                let (nt, nv) = create_hdr_texture(device, w, h);
                *hdr_tex = nt;
                *hdr_view = nv;
                *comp_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("g4_s_comp_bg"),
                    layout: &comp_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: self.frame_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(hdr_view) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.def.hdri_view) },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.def.tex_sampler) },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&self.def.hdri_view) },
                        wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&self.def.hdri_view) },
                        wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&self.def.hdri_view) },
                        wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&self.depth_view) },
                        wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&self.def.hdri_view) },
                        wgpu::BindGroupEntry { binding: 9, resource: water_u_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 10, resource: self.def.auto_exp_buf.as_entire_binding() },
                    ],
                });
            }
        }
    }

    /// Advance animation clock, update animated camera/time `FrameUniforms`, and step `Anim36` physics/skinning.
    pub fn update_frame(&mut self, queue: &wgpu::Queue, dt_sec: f32) {
        let dt = if dt_sec.is_finite() { dt_sec.clamp(0.0, 0.5) } else { 1.0 / 60.0 };
        if self.frame_index > 0 {
            self.elapsed_sec += dt;
        }
        // Frame 0 uses canonical pose (angle=0) so white-furnace probes align exactly; subsequent frames orbit smoothly.
        let orbit_rad = self.elapsed_sec * 0.65;
        let frame = build_scene_frame_uniforms(self.scene, self.width, self.height, self.elapsed_sec, dt, orbit_rad);
        queue.write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&frame));

        if let SessionPassMode::Anim36Skinned {
            anim_sim,
            joint_buf,
            crate_inst_buf,
            rapier_contacts,
            ..
        } = &mut self.mode
        {
            if let Some(sim) = anim_sim.as_mut() {
                let (_, contacts) = sim.step_frame(self.elapsed_sec, dt.max(1.0 / 120.0));
                *rapier_contacts = contacts;
                queue.write_buffer(joint_buf, 0, bytemuck::cast_slice(&sim.joint_matrices));
                let fresh_crates = sim.crate_instances(100, 1);
                queue.write_buffer(crate_inst_buf, 0, bytemuck::cast_slice(&fresh_crates));
            }
        }
        self.frame_index = self.frame_index.saturating_add(1);
    }

    /// Encode real GPU compute + render passes into `color_view`. Returns number of timestamp slots written (`0`, `2`, or `4`).
    pub fn encode_frame(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        timestamps: Option<&GpuTimestampPool>,
    ) -> u32 {
        if let Some((ref cpipe, ref cbg)) = self.cluster_compute {
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("g4_session_cluster_pass"),
                timestamp_writes: None,
            });
            cp.set_pipeline(cpipe);
            cp.set_bind_group(0, cbg, &[]);
            cp.dispatch_workgroups((CLUSTER_COUNT as u32 + 63) / 64, 1, 1);
        }

        match &self.mode {
            SessionPassMode::DirectPbr {
                pbr_pipe,
                g0_bg,
                g1_bg,
                vb,
                ib,
                index_count,
                instance_count,
                bundle,
            } => {
                let ts = timestamps.map(|tp| tp.pass_writes(0, 1));
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("g4_session_pbr_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: color_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.depth_view,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: ts,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                if *index_count > 0 && *instance_count > 0 {
                    rp.execute_bundles(std::iter::once(bundle));
                } else {
                    let _ = (pbr_pipe, g0_bg, g1_bg, vb, ib);
                    rp.set_pipeline(&self.sky_pipe);
                    rp.set_bind_group(0, &self.sky_bg, &[]);
                    rp.draw(0..3, 0..1);
                }
                if timestamps.is_some() { 2 } else { 0 }
            }
            SessionPassMode::ClodVisBuffer {
                raster_pipe,
                raster_g0,
                raster_g1,
                resolve_pipe,
                resolve_g0,
                resolve_g1,
                vis_view,
                vis_list_len,
                ..
            } => {
                {
                    let ts = timestamps.map(|tp| tp.pass_writes(0, 1));
                    let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("g4_session_vis_raster"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: vis_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &self.depth_view,
                            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: ts,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    rp.set_pipeline(raster_pipe);
                    rp.set_bind_group(0, raster_g0, &[]);
                    rp.set_bind_group(1, raster_g1, &[]);
                    rp.draw(0..372, 0..*vis_list_len);
                }
                {
                    let ts_res = timestamps.map(|tp| tp.pass_writes(2, 3));
                    let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("g4_session_vis_resolve"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: color_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: ts_res,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    rp.set_pipeline(resolve_pipe);
                    rp.set_bind_group(0, resolve_g0, &[]);
                    rp.set_bind_group(1, resolve_g1, &[]);
                    rp.draw(0..3, 0..1);
                }
                if timestamps.is_some() { 4 } else { 0 }
            }
            SessionPassMode::Anim36Skinned {
                hdr_view,
                skin_pipe,
                skin_g0,
                skin_g1,
                skin_vb,
                skin_ib,
                skin_index_count,
                skin_instance_count,
                crate_pipe,
                crate_g0,
                crate_g1,
                crate_vb,
                crate_ib,
                crate_index_count,
                crate_instance_count,
                comp_pipe,
                comp_bg,
                ..
            } => {
                {
                    let ts = timestamps.map(|tp| tp.pass_writes(0, 1));
                    let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("g4_session_anim_hdr"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: hdr_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.08, g: 0.14, b: 0.24, a: 1.0 }),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &self.depth_view,
                            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: ts,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    rp.set_pipeline(skin_pipe);
                    rp.set_bind_group(0, skin_g0, &[]);
                    rp.set_bind_group(1, skin_g1, &[]);
                    rp.set_vertex_buffer(0, skin_vb.slice(..));
                    rp.set_index_buffer(skin_ib.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..*skin_index_count, 0, 0..*skin_instance_count);
                }
                {
                    let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("g4_session_anim_comp"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: color_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    rp.set_pipeline(comp_pipe);
                    rp.set_bind_group(0, comp_bg, &[]);
                    rp.draw(0..3, 0..1);
                }
                {
                    let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("g4_session_anim_crates"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: color_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &self.depth_view,
                            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    rp.set_pipeline(crate_pipe);
                    rp.set_bind_group(0, crate_g0, &[]);
                    rp.set_bind_group(1, crate_g1, &[]);
                    rp.set_vertex_buffer(0, crate_vb.slice(..));
                    rp.set_index_buffer(crate_ib.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..*crate_index_count, 0, 0..*crate_instance_count);
                }
                if timestamps.is_some() { 2 } else { 0 }
            }
        }
    }
}
