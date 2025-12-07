#![cfg_attr(target_arch = "wasm32", no_main)]

use web_time::Instant;
use std::borrow::Cow;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use egui::{Context as EguiContext};
use wgpu::{self, util::DeviceExt, TexelCopyBufferInfo, TexelCopyBufferLayout, TexelCopyTextureInfo};
use egui_wgpu::Renderer as EguiRenderer;
use egui_winit::State as EguiWinitState;
use glam::{Mat4, Vec2, Vec3};
use egui_winit::winit as winit;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, Event, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::EventLoop;
use winit::event_loop::ControlFlow;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
#[cfg(not(target_arch = "wasm32"))]
use std::thread;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicBool, Ordering};
use winit::window::Window;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;
#[cfg(target_arch = "wasm32")]
use winit::platform::web::{WindowExtWebSys, WindowAttributesExtWebSys};

// Reuse shared types and shader from the library crate to avoid duplication
use gcode_mesh::{Camera, Spline, SHADER_WGSL, GcodeSettings, GcodeFlavor, FDMPath};
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use base64::Engine as _;
use uom::si::f32::{Length, Velocity};
use uom::si::length::millimeter;
use uom::si::velocity::meter_per_second;
use gcode_mesh::generators::{
    GyroidOptions,
    HollowCubeOptions,
    RandomLinesOptions,
    WavyPoissonOptions,
    WavySamplingMode,
    GeneratorOptions,
    generate_gyroid_cube_with,
    generate_hollow_cube_with,
    generate_random_lines_cube_with,
    generate_wavy_poisson_cube_with,
};

// Result sent back from the background generator thread
#[derive(Debug)]
struct RegenResult {
    id: u64,
    path: FDMPath,
    gen_options: GeneratorOptions,
    // On native, we do GPU upload off the main thread and return GPU buffers.
    // On wasm (no threads), we return CPU splines and upload on the main thread.
    #[cfg(not(target_arch = "wasm32"))]
    gpu_splines: Vec<GpuSpline>,
    #[cfg(not(target_arch = "wasm32"))]
    layer_max_available: u32,
    #[cfg(target_arch = "wasm32")]
    splines: Vec<Spline>,
}

// Note: The renderer and app logic live in this binary; math/data and shader live in the lib.

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum GeneratorKind {
    Gyroid,
    HollowCube,
    RandomLines,
    WavyPoisson,
}

impl GeneratorKind {
    fn display_name(&self) -> &'static str {
        match self {
            GeneratorKind::Gyroid => "Gyroid",
            GeneratorKind::HollowCube => "Hollow cube",
            GeneratorKind::RandomLines => "Random lines (Poisson)",
            GeneratorKind::WavyPoisson => "Wavy edges (Poisson)",
        }
    }
}

// Vertex for the unit quad used for billboarding tubes (4 corners)
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct QuadVertex {
    corner: [f32; 2], // -1..1 in screen-facing quad space
}

// Instance per spline segment
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SegmentInstance {
    p0: [f32; 3],
    p1: [f32; 3],
    radius: f32,
    color: [f32; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    eye: [f32; 3],
    _pad0: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct ShadingUniform {
    light_dir: [f32; 3],
    ambient: f32,
    edge_boost: f32,
    edge_power: f32,
    orient_strength: f32,
    aa_scale: f32,
    // Halo controls
    halo_scale: f32,
    halo_opacity: f32,
    // Align next vec4 to 16-byte boundary like WGSL std140
    _pad_align0: [f32; 2],
    halo_color: [f32; 4],
}

struct DepthTexture {
    view: wgpu::TextureView,
    format: wgpu::TextureFormat,
}

impl DepthTexture {
    fn create(device: &wgpu::Device, size: PhysicalSize<u32>) -> Self {
        let format = wgpu::TextureFormat::Depth32Float;
        let desc = wgpu::TextureDescriptor {
            label: Some("depth_texture"),
            size: wgpu::Extent3d { width: size.width, height: size.height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        };
        let tex = device.create_texture(&desc);
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        Self { view, format }
    }
}

#[derive(Debug)]
struct GpuSpline {
    instance_buffer: wgpu::Buffer,
    instance_count: u32,
    layer_index: u32,
}

struct Renderer3D {
    quad_vb: wgpu::Buffer,
    quad_ib: wgpu::Buffer,
    quad_index_count: u32,

    camera_buffer: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,
    camera_bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    shading_buffer: wgpu::Buffer,
    // Halo pass resources
    camera_bind_group_halo: wgpu::BindGroup,
    pipeline_halo: wgpu::RenderPipeline,
    shading_buffer_halo: wgpu::Buffer,

    depth: DepthTexture,

    splines: Vec<GpuSpline>,
}

impl Renderer3D {
    fn new(device: &wgpu::Device, config: &wgpu::SurfaceConfiguration) -> Self {
        // Quad geometry (two triangles forming a unit quad with corners -1..1)
        let quad_vertices = [
            QuadVertex { corner: [-1.0, -1.0] },
            QuadVertex { corner: [1.0, -1.0] },
            QuadVertex { corner: [1.0, 1.0] },
            QuadVertex { corner: [-1.0, 1.0] },
        ];
        let quad_indices: [u16; 6] = [0, 1, 2, 0, 2, 3];

        let quad_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("quad_vb"),
            contents: bytemuck::cast_slice(&quad_vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let quad_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("quad_ib"),
            contents: bytemuck::cast_slice(&quad_indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        // Camera uniform + bind group
        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera_buffer"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Shading uniform (lighting/edges/aa)
        let shading_defaults = ShadingUniform {
            light_dir: Vec3::new(0.4, 0.6, 1.0).normalize().to_array(),
            ambient: 0.35,
            edge_boost: 0.35,
            edge_power: 2.0,
            orient_strength: 0.0, // keep base color authoritative by default
            aa_scale: 1.5,
            halo_scale: 1.0,
            halo_opacity: 0.0,
            _pad_align0: [0.0, 0.0],
            halo_color: [1.0, 1.0, 1.0, 1.0],
        };
        let shading_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shading_buffer"),
            contents: bytemuck::bytes_of(&shading_defaults),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // Halo shading uniform (rendered in a separate pass)
        let shading_halo = ShadingUniform {
            halo_scale: 1.5,
            halo_opacity: 0.5,
            halo_color: [1.0, 1.0, 1.0, 1.0],
            ..shading_defaults
        };
        let shading_buffer_halo = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shading_buffer_halo"),
            contents: bytemuck::bytes_of(&shading_halo),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let camera_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        // CameraUniform: mat4x4 (64 bytes) + vec3 eye (12) + pad (4) = 80 bytes
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<CameraUniform>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        // Shading uniform expected by WGSL is 64 bytes
                        min_binding_size: wgpu::BufferSize::new(64),
                    },
                    count: None,
                },
            ],
        });
        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera_bg"),
            layout: &camera_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: camera_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: shading_buffer.as_entire_binding() },
            ],
        });
        let camera_bind_group_halo = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera_bg_halo"),
            layout: &camera_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: camera_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: shading_buffer_halo.as_entire_binding() },
            ],
        });

        // Shader
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("spline_shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(SHADER_WGSL)),
        });

        // Pipeline
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pipeline_layout"),
            bind_group_layouts: &[&camera_bgl],
            push_constant_ranges: &[],
        });

        let vertex_buffers = [
            // Quad vertices
            wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<QuadVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x2],
            },
            // Instance buffer
            wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<SegmentInstance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &wgpu::vertex_attr_array![1 => Float32x3, 2 => Float32x3, 3 => Float32, 4 => Float32x3],
            },
        ];

        let depth = DepthTexture::create(device, PhysicalSize::new(config.width, config.height));

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("spline_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &vertex_buffers,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth.format,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // Halo pipeline: depth-biased and rendered first, to sit behind the main lines
        let pipeline_halo = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("spline_pipeline_halo"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &vertex_buffers,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth.format,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: wgpu::DepthBiasState { constant: 1, slope_scale: 1.5, clamp: 0.0 },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Self {
            quad_vb,
            quad_ib,
            quad_index_count: quad_indices.len() as u32,
            camera_buffer,
            camera_bind_group,
            camera_bgl,
            pipeline,
            shading_buffer,
            // Halo
            shading_buffer_halo,
            camera_bind_group_halo,
            pipeline_halo,
            depth,
            splines: Vec::new(),
        }
    }

    fn resize(&mut self, device: &wgpu::Device, new_size: PhysicalSize<u32>) {
        self.depth = DepthTexture::create(device, new_size);
    }

    fn upload_splines(&mut self, device: &wgpu::Device, splines: &[Spline]) {
        self.splines.clear();
        for s in splines {
            if s.points.len() < 2 { continue; }
            let mut instances: Vec<SegmentInstance> = Vec::with_capacity(s.points.len());
            for i in 0..(s.points.len() - 1) {
                let p0 = s.points[i];
                let p1 = s.points[i + 1];
                instances.push(SegmentInstance { p0: p0.to_array(), p1: p1.to_array(), radius: s.radius, color: [0.1, 0.8, 1.0] });
            }
            // Heuristic: close the loop if endpoints are near relative to radius (useful for circles)
            if (s.points[0] - *s.points.last().unwrap()).length() < s.radius * 10.0 {
                let p0 = *s.points.last().unwrap();
                let p1 = s.points[0];
                instances.push(SegmentInstance { p0: p0.to_array(), p1: p1.to_array(), radius: s.radius, color: [0.1, 0.8, 1.0] });
            }
            let instance_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("instances"),
                contents: bytemuck::cast_slice(&instances),
                usage: wgpu::BufferUsages::VERTEX,
            });
            self.splines.push(GpuSpline { instance_buffer, instance_count: instances.len() as u32, layer_index: s.layer_index });
        }
    }

    fn update_camera(&self, queue: &wgpu::Queue, view_proj: Mat4, eye: Vec3) {
        let cam_u = CameraUniform { view_proj: view_proj.to_cols_array_2d(), eye: eye.to_array(), _pad0: 0.0 };
        queue.write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&cam_u));
    }

    fn render(&self, encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, halos_enabled: bool, layer_min: u32, layer_max: u32) {
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("3d_render_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.02, g: 0.02, b: 0.03, a: 1.0 }), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth.view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        rp.set_vertex_buffer(0, self.quad_vb.slice(..));
        rp.set_index_buffer(self.quad_ib.slice(..), wgpu::IndexFormat::Uint16);

        if halos_enabled {
            rp.set_pipeline(&self.pipeline_halo);
            rp.set_bind_group(0, &self.camera_bind_group_halo, &[]);
            for s in &self.splines {
                if s.layer_index < layer_min || s.layer_index > layer_max { continue; }
                rp.set_vertex_buffer(1, s.instance_buffer.slice(..));
                rp.draw_indexed(0..self.quad_index_count, 0, 0..s.instance_count);
            }
        }

        rp.set_pipeline(&self.pipeline);
        rp.set_bind_group(0, &self.camera_bind_group, &[]);
        for s in &self.splines {
            if s.layer_index < layer_min || s.layer_index > layer_max { continue; }
            rp.set_vertex_buffer(1, s.instance_buffer.slice(..));
            rp.draw_indexed(0..self.quad_index_count, 0, 0..s.instance_count);
        }
    }

    // Render the scene into an offscreen RGBA8UnormSrgb texture and return tightly-packed RGBA bytes.
    fn render_offscreen_rgba(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        view_proj: Mat4,
        eye: Vec3,
        clear: [f32; 4],
        layer_min: u32,
        layer_max: u32,
    ) -> anyhow::Result<Vec<u8>> {
        println!("thumb: begin render_offscreen_rgba {}x{} layers[{},{}]", width, height, layer_min, layer_max);
        // Update camera
        self.update_camera(queue, view_proj, eye);

        let color_format = wgpu::TextureFormat::Rgba8UnormSrgb;
        // Offscreen color target
        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("thumb_color"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Depth for this target
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("thumb_depth"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.depth.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Local pipeline compatible with RGBA8UnormSrgb
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("spline_shader_thumb"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(SHADER_WGSL)),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pipeline_layout_thumb"),
            bind_group_layouts: &[&self.camera_bgl],
            push_constant_ranges: &[],
        });
        let vertex_buffers = [
            wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<QuadVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x2],
            },
            wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<SegmentInstance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &wgpu::vertex_attr_array![1 => Float32x3, 2 => Float32x3, 3 => Float32, 4 => Float32x3],
            },
        ];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("spline_pipeline_thumb"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &vertex_buffers,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: self.depth.format,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("thumb_encoder") });
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("thumb_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: clear[0] as f64, g: clear[1] as f64, b: clear[2] as f64, a: clear[3] as f64 }), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_vertex_buffer(0, self.quad_vb.slice(..));
            rp.set_index_buffer(self.quad_ib.slice(..), wgpu::IndexFormat::Uint16);
            rp.set_pipeline(&pipeline);
            rp.set_bind_group(0, &self.camera_bind_group, &[]);
            for s in &self.splines {
                if s.layer_index < layer_min || s.layer_index > layer_max { continue; }
                rp.set_vertex_buffer(1, s.instance_buffer.slice(..));
                rp.draw_indexed(0..self.quad_index_count, 0, 0..s.instance_count);
            }
        }
        // Submit draw work
        println!("thumb: submitting draw work");
        queue.submit(std::iter::once(encoder.finish()));

        // Copy texture to a read-mappable buffer (wgpu requires 256-byte aligned row pitch)
        let bytes_per_pixel: u32 = 4; // RGBA8
        let unpadded_bytes_per_row = width * bytes_per_pixel;
        let align: u32 = 256;
        let padded_bytes_per_row = ((unpadded_bytes_per_row + align - 1) / align) * align;
        let output_buffer_size = padded_bytes_per_row as u64 * height as u64;

        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("thumb_readback"),
            size: output_buffer_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        println!("thumb: starting copy to buffer (padded_bpr={} unpadded_bpr={})", padded_bytes_per_row, unpadded_bytes_per_row);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("thumb_copy_encoder") });
        encoder.copy_texture_to_buffer(
            TexelCopyTextureInfo {
                texture: &color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            TexelCopyBufferInfo {
                buffer: &readback,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        let submission_index = queue.submit(std::iter::once(encoder.finish()));
        println!("thumb: copy submitted (submission_index={:?})", submission_index);

        // Wait for GPU to finish so we can map the buffer
        println!("thumb: device.poll(Wait) for draw+copy submission");
        device.poll(wgpu::PollType::Wait{
            submission_index: Some(submission_index),
            timeout: None,
        })?;
        println!("thumb: device.poll returned (submission complete)");

        // Map and read back
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        println!("thumb: map_async(Read) begin");
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        // Ensure mapping is ready — important: we must poll after starting map_async
        println!("thumb: device.poll(Wait) for map completion");
        device.poll(wgpu::PollType::Wait{ submission_index: None, timeout: None })?;
        println!("thumb: waiting on map_async channel");
        match rx.recv_timeout(std::time::Duration::from_secs(5)) {
            Ok(Ok(_)) => { println!("thumb: map_async completed OK"); }
            Ok(Err(e)) => { println!("thumb: map_async error: {:?}", e); return Err(anyhow::anyhow!("map_async error: {:?}", e)); }
            Err(_timeout) => { println!("thumb: ERROR - map_async recv timed out"); return Err(anyhow::anyhow!("map_async recv timeout")); }
        }

        let view = slice.get_mapped_range();
        // Strip row padding into a tightly-packed RGBA buffer
        let mut out = vec![0u8; (width as usize) * (height as usize) * (bytes_per_pixel as usize)];
        let row_src_stride = padded_bytes_per_row as usize;
        let row_dst_stride = unpadded_bytes_per_row as usize;
        for y in 0..(height as usize) {
            let src_offset = y * row_src_stride;
            let dst_offset = y * row_dst_stride;
            out[dst_offset..dst_offset + row_dst_stride]
                .copy_from_slice(&view[src_offset..src_offset + row_dst_stride]);
        }
        drop(view);
        readback.unmap();

        println!("thumb: readback complete -> {} bytes", out.len());

        Ok(out)
    }
}

struct App {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    config: wgpu::SurfaceConfiguration,

    egui_ctx: EguiContext,
    egui_winit: EguiWinitState,
    egui_renderer: EguiRenderer,

    renderer3d: Renderer3D,
    camera: Camera,
    // UI toggles/params
    halos_enabled: bool,
    halo_scale: f32,
    halo_opacity: f32,
    halo_color: [f32; 3],
    // Layer filtering
    layer_min: u32,
    layer_max: u32,
    layer_max_available: u32,
    last_cursor_pos: Option<Vec2>,
    mouse_down: bool,

    // Generator state
    generator: GeneratorKind,
    gyroid_opts: GyroidOptions,
    hollow_opts: HollowCubeOptions,
    random_opts: RandomLinesOptions,
    wavy_opts: WavyPoissonOptions,

    // G-code export settings/state
    gcode_settings: GcodeSettings,
    last_export_info: Option<String>,
    last_path_info: Option<String>,
    last_settings_info: Option<String>,
    #[cfg(target_arch = "wasm32")]
    export_gcode_open: bool,
    #[cfg(target_arch = "wasm32")]
    last_gcode_text: String,
    // Confirmation modal before exporting when DRC has issues
    confirm_export_open: bool,
    // WASM path import/export modals
    #[cfg(target_arch = "wasm32")]
    export_path_open: bool,
    #[cfg(target_arch = "wasm32")]
    last_path_json: String,
    #[cfg(target_arch = "wasm32")]
    import_path_open: bool,
    #[cfg(target_arch = "wasm32")]
    import_path_text: String,

    // Background generation plumbing
    auto_regen: bool,
    pending_change: bool,
    regen_busy: bool,
    next_job_id: u64,
    active_job_id: Option<u64>,
    regen_tx: Sender<RegenResult>,
    regen_rx: Receiver<RegenResult>,
    #[cfg(not(target_arch = "wasm32"))]
    cancel_flag: Option<Arc<AtomicBool>>,

    #[cfg(target_arch = "wasm32")]
    dbg_last_log: Instant,
    #[cfg(target_arch = "wasm32")]
    dbg_about_to_wait: u32,
    #[cfg(target_arch = "wasm32")]
    dbg_redraw: u32,
    #[cfg(target_arch = "wasm32")]
    dbg_input: u32,

    // Cached FDM path (drives both preview and export)
    current_path: Option<FDMPath>,
    // The generator options used to produce current_path
    current_gen_options: Option<GeneratorOptions>,
    // DRC / path checks
    drc_messages: Vec<String>,
    drc_error_count: usize,
    drc_warn_count: usize,
}

impl App {
    fn recompute_drc(&mut self) {
        if let Some(ref path) = self.current_path {
            let msgs = path.check(&self.gcode_settings);
            let mut e = 0usize;
            let mut w = 0usize;
            for m in &msgs {
                if m.starts_with("ERROR:") { e += 1; }
                else if m.starts_with("WARN:") { w += 1; }
            }
            self.drc_messages = msgs;
            self.drc_error_count = e;
            self.drc_warn_count = w;
        } else {
            self.drc_messages.clear();
            self.drc_error_count = 0;
            self.drc_warn_count = 0;
        }
    }
    async fn new(event_loop: &EventLoop<()>) -> Result<Self> {
        #[cfg(target_arch = "wasm32")]
        let window: Arc<Window> = {
            let attrs = winit::window::Window::default_attributes()
                .with_title("gcode-mesh")
                .with_inner_size(PhysicalSize::new(900, 600))
                // On web, don’t prevent the browser’s default handling of keys like F12.
                // This also avoids blocking other browser-level shortcuts.
                .with_prevent_default(false);
            let w = Arc::new(event_loop.create_window(attrs)?);

            let canvas = w.canvas().unwrap();
            let window = web_sys::window().unwrap();
            let document = window.document().unwrap();
            let body = document.body().unwrap();
            body.append_child(&canvas).unwrap();
            w
        };

        #[cfg(not(target_arch = "wasm32"))]
        let window: Arc<Window> = {
            let attrs = winit::window::Window::default_attributes()
                .with_title("gcode-mesh")
                .with_inner_size(PhysicalSize::new(1280, 800));
            Arc::new(event_loop.create_window(attrs)?)
        };

        // WGPU instance + surface
        let instance = {
            #[cfg(target_arch = "wasm32")]
            {
                wgpu::Instance::new(&wgpu::InstanceDescriptor {
                    // Prefer WebGPU in the browser, but allow GL(WebGL) fallback if present
                    backends: wgpu::Backends::BROWSER_WEBGPU | wgpu::Backends::GL,
                    ..Default::default()
                })
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                wgpu::Instance::new(&wgpu::InstanceDescriptor::default())
            }
        };
        #[cfg(target_arch = "wasm32")]
        {
            //let info = instance.enabled_backend_features();
            //web_sys::console::log_1(&format!("wgpu enabled_backend_features: {:?}", info).into());
        }

        let surface = instance.create_surface(window.clone())?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await?;
        #[cfg(target_arch = "wasm32")]
        {
            let ai = adapter.get_info();
            web_sys::console::log_1(&format!(
                "adapter info: name='{}' backend={:?} device={:?}",
                ai.name, ai.backend, ai.device
            ).into());
        }
        // Use conservative limits on Web so we don't send unknown/unsupported fields to the
        // browser's GPUDeviceDescriptor. Resolve against the adapter's limits.
        let required_limits = {
            #[cfg(target_arch = "wasm32")]
            {
                wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits())
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                wgpu::Limits::default()
            }
        };

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: wgpu::Features::empty(),
                required_limits,
                label: None,
                memory_hints: wgpu::MemoryHints::Performance,
                experimental_features: Default::default(),
                trace: wgpu::Trace::default(),
            })
            .await?;

        let caps = surface.get_capabilities(&adapter);
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let size = window.inner_size();
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
            wgpu::PresentMode::Fifo
        } else {
            // Fallback to the first supported mode
            caps.present_modes[0]
        };
        let alpha_mode = if caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::Auto) {
            wgpu::CompositeAlphaMode::Auto
        } else if caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::Opaque) {
            wgpu::CompositeAlphaMode::Opaque
        } else {
            caps.alpha_modes[0]
        };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width,
            height: size.height,
            present_mode,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        // egui setup
        let egui_ctx = EguiContext::default();
        let egui_winit = EguiWinitState::new(egui_ctx.clone(), egui::ViewportId::ROOT, &window, None, None, None);
        let mut egui_renderer = EguiRenderer::new(&device, surface_format, egui_wgpu::RendererOptions::default());

        // 3D renderer
        let mut renderer3d = Renderer3D::new(&device, &config);

        // Default to Gyroid generator with previous constants
        let generator = GeneratorKind::Gyroid;
        let mut gyroid_opts = GyroidOptions::default();
        let hollow_opts = HollowCubeOptions::default();
        let random_opts = RandomLinesOptions::default();
        let mut wavy_opts = WavyPoissonOptions::default();

        // Channel for regeneration results
        let (regen_tx, regen_rx) = mpsc::channel::<RegenResult>();

        // No initial synchronous generation; start with an empty scene.
        let layer_max_available = 0u32;

        let camera = Camera {
            target: Vec3::ZERO,
            distance: 50.0,
            yaw: 0.6,
            pitch: 0.4,
            aspect: size.width as f32 / size.height as f32,
            fov_y: 45f32.to_radians(),
            znear: 0.01,
            zfar: 100.0,
        };

        let mut app = Self {
            window,
            surface,
            device: Arc::new(device),
            queue: Arc::new(queue),
            config,
            egui_ctx,
            egui_winit,
            egui_renderer,
            renderer3d,
            camera,
            halos_enabled: true,
            halo_scale: 1.5,
            halo_opacity: 0.5,
            halo_color: [1.0, 1.0, 1.0],
            layer_min: 0,
            layer_max: layer_max_available,
            layer_max_available,
            last_cursor_pos: None,
            mouse_down: false,
            generator,
            gyroid_opts,
            hollow_opts,
            random_opts,
            wavy_opts,
            // G-code
            gcode_settings: GcodeSettings::default(),
            last_export_info: None,
            last_path_info: None,
            last_settings_info: None,
            #[cfg(target_arch = "wasm32")]
            export_gcode_open: false,
            #[cfg(target_arch = "wasm32")]
            last_gcode_text: String::new(),
            confirm_export_open: false,
            #[cfg(target_arch = "wasm32")]
            export_path_open: false,
            #[cfg(target_arch = "wasm32")]
            last_path_json: String::new(),
            #[cfg(target_arch = "wasm32")]
            import_path_open: false,
            #[cfg(target_arch = "wasm32")]
            import_path_text: String::new(),
            // Background job state
            auto_regen: true,
            pending_change: true,
            regen_busy: false,
            next_job_id: 1,
            active_job_id: None,
            regen_tx,
            regen_rx,
            #[cfg(not(target_arch = "wasm32"))]
            cancel_flag: None,
            #[cfg(target_arch = "wasm32")]
            dbg_last_log: Instant::now(),
            #[cfg(target_arch = "wasm32")]
            dbg_about_to_wait: 0,
            #[cfg(target_arch = "wasm32")]
            dbg_redraw: 0,
            #[cfg(target_arch = "wasm32")]
            dbg_input: 0,
            current_path: None,
            current_gen_options: None,
            drc_messages: Vec::new(),
            drc_error_count: 0,
            drc_warn_count: 0,
        };

        // Try to auto-load saved G-code settings
        if let Err(msg) = app.load_gcode_settings() {
            app.last_settings_info = Some(format!("Settings load skipped: {}", msg));
        } else {
            app.last_settings_info = Some("Settings loaded".to_string());
            app.pending_change = true;
        }

        Ok(app)
    }

    fn export_gcode_now(&mut self) {
        // Export from cached path
        if let Some(ref path) = self.current_path {
            let mut g = path.to_gcode(&self.gcode_settings);

            // Always embed generator options (if known) as a JSON comment block near the header
            let mut meta_blocks: Vec<String> = Vec::new();
            if let Some(ref gen_opts) = self.current_gen_options {
                if let Ok(json) = serde_json::to_string_pretty(gen_opts) {
                    let commented: String = json
                        .lines()
                        .map(|line| format!("; {}\n", line))
                        .collect();
                    let blk = format!(
                        ";\n; generator_options begin json\n{}; generator_options end\n;\n",
                        commented
                    );
                    meta_blocks.push(blk);
                }
            }

            // Embed current G-code generation settings as a JSON comment block
            if let Ok(json) = serde_json::to_string_pretty(&self.gcode_settings) {
                let commented: String = json
                    .lines()
                    .map(|line| format!("; {}\n", line))
                    .collect();
                let blk = format!(
                    ";\n; gcode_settings begin json\n{}; gcode_settings end\n;\n",
                    commented
                );
                meta_blocks.push(blk);
            }

            let mut injected_meta = false;
            // Embed thumbnails (native only for now)
            #[cfg(not(target_arch = "wasm32"))]
            if self.gcode_settings.emit_thumbnails && !self.renderer3d.splines.is_empty() {
                println!("export: thumbnails requested");
                if let Some((vp, eye)) = self.compute_thumbnail_view(&path, 200, 200) {
                    println!("export: have camera for thumbs");
                    let sizes = if self.gcode_settings.thumbnail_sizes.is_empty() { vec![(32u32,32u32),(200u32,200u32)] } else { self.gcode_settings.thumbnail_sizes.clone() };
                    // Append thumbnail blocks to meta_blocks (generator options, if any)
                    for (w,h) in sizes {
                        println!("export: rendering thumb {}x{}", w, h);
                        if let Ok(rgba) = self.renderer3d.render_offscreen_rgba(&self.device, &self.queue, w, h, vp, eye, [0.06,0.06,0.07,1.0], self.layer_min, self.layer_max) {
                            println!("export: got RGBA {} bytes", rgba.len());
                            if let Ok(png_bytes) = Self::encode_png_rgba(w, h, &rgba) {
                                println!("export: encoded PNG ({} bytes) for {}x{}", png_bytes.len(), w, h);
                                let b64 = BASE64_STD.encode(&png_bytes);
                                let wrapped = Self::wrap_base64_lines(&b64, 78);
                                // Prefix each base64 line with '; ' so printers treat it as a comment.
                                let commented: String = wrapped
                                    .lines()
                                    .map(|line| format!("; {}\n", line))
                                    .collect();
                                // Surround the block with ';' lines to match common slicer format.
                                let blk = format!(
                                    ";\n; thumbnail begin {}x{} {}\n{}; thumbnail end\n;\n",
                                    w,
                                    h,
                                    b64.len(),
                                    commented
                                );
                                meta_blocks.push(blk);
                            } else {
                                println!("export: PNG encode failed for {}x{}", w, h);
                            }
                        } else {
                            println!("export: render_offscreen_rgba failed for {}x{}", w, h);
                        }
                    }
                    if !meta_blocks.is_empty() {
                        println!("export: injecting {} metadata blocks (opts + thumbnails)", meta_blocks.len());
                        g = Self::inject_thumbnails_after_header(&g, &meta_blocks.join(""));
                        injected_meta = true;
                    } else {
                        println!("export: no thumbnail blocks produced");
                    }
                }
            }

            // On non-native targets (or when thumbnails disabled), still inject generator options block if any
            #[cfg(target_arch = "wasm32")]
            {
                if !meta_blocks.is_empty() {
                    g = Self::inject_thumbnails_after_header(&g, &meta_blocks.join(""));
                    injected_meta = true;
                }
            }

            // Native path: if we didn't inject above (e.g., thumbnails disabled), still inject options block
            #[cfg(not(target_arch = "wasm32"))]
            {
                if !injected_meta && !meta_blocks.is_empty() {
                    g = Self::inject_thumbnails_after_header(&g, &meta_blocks.join(""));
                    injected_meta = true;
                }
            }

            #[cfg(not(target_arch = "wasm32"))]
            {
                use std::fs;
                use std::path::PathBuf;
                let mut p = PathBuf::from("dist");
                let _ = fs::create_dir_all(&p);
                p.push("preview.gcode");
                match fs::write(&p, g.as_bytes()) {
                    Ok(_) => {
                        self.last_export_info = Some(format!("Saved: {}", p.display()));
                    }
                    Err(e) => {
                        self.last_export_info = Some(format!("Failed to save: {}", e));
                    }
                }
            }
            #[cfg(target_arch = "wasm32")]
            {
                self.last_gcode_text = g;
                self.export_gcode_open = true;
                self.last_export_info = Some("Generated (copy from modal)".to_string());
            }
        } else {
            self.last_export_info = Some("No generated path. Click Generate first.".to_string());
        }
    }

    // Compute a pleasing isometric thumbnail camera matrices for WxH.
    fn compute_thumbnail_view(&self, path: &FDMPath, w: u32, h: u32) -> Option<(Mat4, Vec3)> {
        let aabb = path.aabb_mm()?;
        let min = glam::Vec3::new(aabb.0[0], aabb.0[1], aabb.0[2]);
        let max = glam::Vec3::new(aabb.1[0], aabb.1[1], aabb.1[2]);
        let center = 0.5 * (min + max);
        let ext = (max - min).abs();
        let aspect = (w as f32 / h as f32).max(1e-3);
        let fov_y = self.camera.fov_y;

        // Fit using a bounding-sphere heuristic (more conservative than axis-only);
        // ensures the entire model fits even after yaw/pitch rotation.
        let radius = 0.5 * ext.length().max(1e-6);
        let half_v = fov_y * 0.5;
        let hfov = 2.0 * ((half_v.tan() * aspect).atan());
        let half_h = hfov * 0.5;

        // Required distance so that the sphere fits fully within the vertical and horizontal FOVs.
        let need_v = (radius / half_v.sin()).max(1.0);
        let need_h = (radius / half_h.sin()).max(1.0);
        let mut dist = need_v.max(need_h);

        // Add generous margin so thumbnails aren't too tight.
        dist *= 1.05;

        // Classic isometric-ish view
        let yaw: f32 = std::f32::consts::FRAC_PI_4; // 45°
        let pitch: f32 = -0.5235988; // 30° in rad
        let dir = glam::Vec3::new(yaw.cos()*pitch.cos(), yaw.sin()*pitch.cos(), pitch.sin());
        let eye = center - dir * dist;

        // Near/far planes based on the bounding sphere
        let mut znear = (dist - radius * 1.1).max(0.01);
        // Avoid pathological near values too close to zero
        if znear < 0.01 { znear = 0.01; }
        let zfar = (dist + radius * 2.2).max(znear + 1.0);

        let view = Mat4::look_at_rh(eye, center, Vec3::Z);
        let proj = Mat4::perspective_rh_gl(fov_y, aspect, znear, zfar);
        Some((proj * view, eye))
    }

    fn encode_png_rgba(width: u32, height: u32, rgba: &[u8]) -> anyhow::Result<Vec<u8>> {
        let mut buf = Vec::new();
        let mut encoder = png::Encoder::new(&mut buf, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header()?;
        writer.write_image_data(rgba)?;
        writer.finish()?;
        Ok(buf)
    }

    fn wrap_base64_lines(s: &str, width: usize) -> String {
        let mut out = String::with_capacity(s.len() + s.len()/width + 8);
        let mut i = 0;
        while i < s.len() {
            let end = (i + width).min(s.len());
            out.push_str(&s[i..end]);
            out.push('\n');
            i = end;
        }
        out
    }

    fn inject_thumbnails_after_header(g: &str, block: &str) -> String {
        let anchor = "\n; volume_bounds:";
        if let Some(idx) = g.find(anchor) {
            if let Some(line_end) = g[idx..].find('\n') {
                let insert_pos = idx + line_end + 1;
                let mut out = String::with_capacity(g.len() + block.len());
                out.push_str(&g[..insert_pos]);
                out.push_str(block);
                out.push_str(&g[insert_pos..]);
                return out;
            }
        }
        // Fallback: prepend
        let mut out = String::with_capacity(g.len() + block.len());
        out.push_str(block);
        out.push_str(g);
        out
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn save_thumbnails_pngs(&mut self) {
        use std::fs;
        use std::path::PathBuf;
        println!("thumb-save: begin");
        if self.renderer3d.splines.is_empty() {
            self.last_export_info = Some("No geometry to render".to_string());
            println!("thumb-save: no geometry");
            return;
        }
        let Some(ref path) = self.current_path else {
            self.last_export_info = Some("No generated path. Click Generate first.".to_string());
            println!("thumb-save: no generated path");
            return;
        };
        let sizes = if self.gcode_settings.thumbnail_sizes.is_empty() { vec![(32u32,32u32),(200u32,200u32)] } else { self.gcode_settings.thumbnail_sizes.clone() };
        let Some((vp, eye)) = self.compute_thumbnail_view(&path, 200, 200) else {
            self.last_export_info = Some("Could not compute thumbnail camera".to_string());
            println!("thumb-save: failed to compute camera");
            return;
        };
        let mut saved_any = false;
        let mut p = PathBuf::from("dist");
        let _ = fs::create_dir_all(&p);
        let mut msgs: Vec<String> = Vec::new();
        for (w,h) in sizes {
            println!("thumb-save: rendering {}x{}", w, h);
            match self.renderer3d.render_offscreen_rgba(&self.device, &self.queue, w, h, vp, eye, [0.06,0.06,0.07,1.0], self.layer_min, self.layer_max) {
                Ok(rgba) => {
                    println!("thumb-save: got RGBA {} bytes", rgba.len());
                    match Self::encode_png_rgba(w, h, &rgba) {
                        Ok(bytes) => {
                            let mut file = p.clone();
                            file.push(format!("thumb_{}x{}.png", w, h));
                            match fs::write(&file, &bytes) {
                                Ok(_) => { saved_any = true; msgs.push(format!("{}x{} -> {}", w, h, file.display())); }
                                Err(e) => { msgs.push(format!("{}x{} save failed: {}", w, h, e)); }
                            }
                        }
                        Err(e) => { msgs.push(format!("{}x{} encode failed: {}", w, h, e)); }
                    }
                }
                Err(e) => { msgs.push(format!("{}x{} render failed: {}", w, h, e)); }
            }
        }
        if saved_any {
            self.last_export_info = Some(format!("Saved thumbnails: {}", msgs.join(", ")));
        } else {
            self.last_export_info = Some(format!("No thumbnails saved: {}", msgs.join(", ")));
        }
        println!("thumb-save: done");
    }

    // ---------- Settings persistence ----------
    #[cfg(not(target_arch = "wasm32"))]
    fn settings_path() -> std::path::PathBuf {
        use std::path::PathBuf;
        let mut p = PathBuf::from("dist");
        p.push("gcode_settings.json");
        p
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn save_gcode_settings(&self) -> Result<(), String> {
        use std::fs;
        let path = Self::settings_path();
        if let Some(parent) = path.parent() { let _ = fs::create_dir_all(parent); }
        let json = serde_json::to_string_pretty(&self.gcode_settings).map_err(|e| e.to_string())?;
        fs::write(&path, json.as_bytes()).map_err(|e| e.to_string())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn load_gcode_settings(&mut self) -> Result<(), String> {
        use std::fs;
        let path = Self::settings_path();
        let data = fs::read_to_string(&path).map_err(|e| e.to_string())?;
        let s: GcodeSettings = serde_json::from_str(&data).map_err(|e| e.to_string())?;
        self.gcode_settings = s;
        Ok(())
    }

    #[cfg(target_arch = "wasm32")]
    fn save_gcode_settings(&self) -> Result<(), String> {
        let win = web_sys::window().ok_or("no window")?;
        let storage = win.local_storage().map_err(|_| "localStorage error")?.ok_or("localStorage unavailable")?;
        let json = serde_json::to_string_pretty(&self.gcode_settings).map_err(|e| e.to_string())?;
        storage.set_item("gcode_settings", &json).map_err(|_| "set_item failed".to_string())
    }

    #[cfg(target_arch = "wasm32")]
    fn load_gcode_settings(&mut self) -> Result<(), String> {
        let win = web_sys::window().ok_or("no window")?;
        let storage = win.local_storage().map_err(|_| "localStorage error")?.ok_or("localStorage unavailable")?;
        let Some(json) = storage.get_item("gcode_settings").map_err(|_| "get_item failed")? else { return Err("no saved settings".to_string()); };
        let s: GcodeSettings = serde_json::from_str(&json).map_err(|e| e.to_string())?;
        self.gcode_settings = s;
        Ok(())
    }

    #[cfg(target_arch = "wasm32")]
    fn dbg_log_if_needed(&mut self) {
        let now = Instant::now();
        if now.duration_since(self.dbg_last_log).as_millis() >= 1000 {
            web_sys::console::log_1(
                &format!(
                    "wasm dbg: AboutToWait={} Redraw={} WindowEvents={}",
                    self.dbg_about_to_wait, self.dbg_redraw, self.dbg_input
                )
                .into(),
            );
            self.dbg_last_log = now;
            self.dbg_about_to_wait = 0;
            self.dbg_redraw = 0;
            self.dbg_input = 0;
        }
    }

    fn input(&mut self, event: &WindowEvent) -> bool {
        match event {
            WindowEvent::MouseInput { state, button: MouseButton::Right, .. } => {
                #[cfg(target_arch = "wasm32")]
                { self.dbg_input = self.dbg_input.saturating_add(1); }
                self.mouse_down = *state == ElementState::Pressed;
                true
            }
            WindowEvent::CursorMoved { position, .. } => {
                #[cfg(target_arch = "wasm32")]
                { self.dbg_input = self.dbg_input.saturating_add(1); }
                let pos = Vec2::new(position.x as f32, position.y as f32);
                if self.mouse_down {
                    if let Some(prev) = self.last_cursor_pos {
                        let delta = pos - prev;
                        self.camera.yaw -= delta.x * 0.002;
                        self.camera.pitch = (self.camera.pitch - delta.y * 0.002).clamp(-1.54, 1.54);
                    }
                }
                self.last_cursor_pos = Some(pos);
                true
            }
            WindowEvent::MouseWheel { delta, .. } => {
                #[cfg(target_arch = "wasm32")]
                { self.dbg_input = self.dbg_input.saturating_add(1); }
                let scroll = match delta { MouseScrollDelta::LineDelta(_, y) => *y, MouseScrollDelta::PixelDelta(p) => p.y as f32 };
                self.camera.distance = (self.camera.distance * (1.0 - scroll * 0.1)).clamp(0.5, 200.0);
                true
            }
            WindowEvent::Resized(size) => {
                #[cfg(target_arch = "wasm32")]
                { self.dbg_input = self.dbg_input.saturating_add(1); }
                if size.width > 0 && size.height > 0 {
                    self.config.width = size.width;
                    self.config.height = size.height;
                    self.surface.configure(&self.device, &self.config);
                    self.renderer3d.resize(&self.device, *size);
                    self.camera.aspect = size.width as f32 / size.height as f32;
                }
                true
            }
            _ => false,
        }
    }

    fn ui(&mut self) {
        let top_ctx = self.egui_ctx.clone();
        egui::TopBottomPanel::top("top").show(&top_ctx, |ui| {
            ui.heading("gcode-mesh: 3D Spline Demo");
        });
        let side_ctx = self.egui_ctx.clone();
        egui::SidePanel::left("left").show(&side_ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
            ui.label("Camera");
            ui.add(egui::Slider::new(&mut self.camera.distance, 0.5..=200.0).text("distance"));
            ui.add(egui::Slider::new(&mut self.camera.yaw, -std::f32::consts::PI..=std::f32::consts::PI).text("yaw"));
            ui.add(egui::Slider::new(&mut self.camera.pitch, -1.54..=1.54).text("pitch"));

            ui.separator();
            ui.label("Rendering");
            let mut changed = false;
            changed |= ui.checkbox(&mut self.halos_enabled, "Depth halos").changed();
            ui.add(egui::Slider::new(&mut self.halo_scale, 1.0..=3.0).text("halo scale"));
            ui.add(egui::Slider::new(&mut self.halo_opacity, 0.0..=1.0).text("halo opacity"));
            ui.label("halo color (RGB)");
            changed |= ui.add(egui::Slider::new(&mut self.halo_color[0], 0.0..=1.0).text("R")).changed();
            changed |= ui.add(egui::Slider::new(&mut self.halo_color[1], 0.0..=1.0).text("G")).changed();
            changed |= ui.add(egui::Slider::new(&mut self.halo_color[2], 0.0..=1.0).text("B")).changed();

            // Push updated halo uniform to GPU if any parameter changed this frame
            if changed {
                let light_dir = Vec3::new(0.4, 0.6, 1.0).normalize().to_array();
                let halo_col4 = [self.halo_color[0], self.halo_color[1], self.halo_color[2], 1.0];
                let u = ShadingUniform {
                    light_dir,
                    ambient: 0.35,
                    edge_boost: 0.35,
                    edge_power: 2.0,
                    orient_strength: 0.0,
                    aa_scale: 1.5,
                    halo_scale: self.halo_scale.max(1.0),
                    halo_opacity: self.halo_opacity.clamp(0.0, 1.0),
                    _pad_align0: [0.0, 0.0],
                    halo_color: halo_col4,
                };
                self.queue.write_buffer(&self.renderer3d.shading_buffer_halo, 0, bytemuck::bytes_of(&u));
            }

            ui.separator();
            ui.label("Generator");
            let mut regen_needed = false;

            ui.horizontal(|ui| {
                ui.checkbox(&mut self.auto_regen, "Auto-regenerate");
                let btn_label = if self.regen_busy { "Generate (restart)" } else { "Generate" };
                let btn_enabled = self.pending_change || self.regen_busy;
                let clicked = ui.add_enabled(btn_enabled, egui::Button::new(btn_label)).clicked();
                if clicked {
                    if self.regen_busy { self.cancel_job(); }
                    self.start_job();
                }
            });

            let prev_gen = self.generator;
            egui::ComboBox::from_label("type")
                .selected_text(self.generator.display_name())
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.generator, GeneratorKind::Gyroid, "Gyroid");
                    ui.selectable_value(&mut self.generator, GeneratorKind::HollowCube, "Hollow cube");
                    ui.selectable_value(&mut self.generator, GeneratorKind::RandomLines, "Random lines (Poisson)");
                    ui.selectable_value(&mut self.generator, GeneratorKind::WavyPoisson, "Wavy edges (Poisson)");
                });
            if self.generator != prev_gen { regen_needed = true; }

            match self.generator {
                GeneratorKind::Gyroid => {
                    ui.label("Gyroid options");
                    // side (mm)
                    {
                        let mut v = self.gyroid_opts.side.get::<millimeter>();
                        if ui.add(egui::Slider::new(&mut v, 0.2..=50.0).text("side (mm)")).changed() {
                            self.gyroid_opts.side = Length::new::<millimeter>(v);
                            regen_needed = true;
                        }
                    }
                    // layer height (mm)
                    {
                        let mut v = self.gyroid_opts.layer_height.get::<millimeter>();
                        if ui.add(egui::Slider::new(&mut v, 0.01..=0.3).text("layer height (mm)")).changed() {
                            self.gyroid_opts.layer_height = Length::new::<millimeter>(v);
                            regen_needed = true;
                        }
                    }
                    // line width (mm)
                    {
                        let mut v = self.gyroid_opts.line_width.get::<millimeter>();
                        if ui.add(egui::Slider::new(&mut v, 0.01..=2.0).logarithmic(true).text("line width (mm)")).changed() {
                            self.gyroid_opts.line_width = Length::new::<millimeter>(v);
                            regen_needed = true;
                        }
                    }
                    regen_needed |= ui.add(egui::Slider::new(&mut self.gyroid_opts.density, 0.5..=6.0).text("density")).changed();
                    regen_needed |= ui.add(egui::Slider::new(&mut self.gyroid_opts.iso_level, -1.0..=1.0).text("iso level")).changed();
                    // Optional: resolution for the marching squares grid
                    let mut res = self.gyroid_opts.grid_resolution as u32;
                    if ui.add(egui::Slider::new(&mut res, 16..=256).text("grid res")).changed() { self.gyroid_opts.grid_resolution = res as usize; regen_needed = true; }

                    ui.separator();
                    ui.collapsing("Exterior cube perimeter", |ui| {
                        ui.label("Enable per-face perimeter");
                        let mut any_changed = false;
                        ui.horizontal(|ui| {
                            any_changed |= ui.checkbox(&mut self.gyroid_opts.perimeter_bottom, "Bottom (-Z)").changed();
                            any_changed |= ui.checkbox(&mut self.gyroid_opts.perimeter_top, "Top (+Z)").changed();
                        });
                        ui.horizontal(|ui| {
                            any_changed |= ui.checkbox(&mut self.gyroid_opts.perimeter_neg_x, "-X face").changed();
                            any_changed |= ui.checkbox(&mut self.gyroid_opts.perimeter_pos_x, "+X face").changed();
                        });
                        ui.horizontal(|ui| {
                            any_changed |= ui.checkbox(&mut self.gyroid_opts.perimeter_neg_y, "-Y face").changed();
                            any_changed |= ui.checkbox(&mut self.gyroid_opts.perimeter_pos_y, "+Y face").changed();
                        });
                        if any_changed { regen_needed = true; }

                        ui.separator();
                        ui.label("Top/Bottom face fill");
                        ui.label("When Bottom/Top are enabled, generate parallel lines. Overlap extends lines to intersect side faces.");
                        let mut changed = false;
                        // spacing (mm), clamp to a practical range
                        let max_spacing = self.gyroid_opts.side.get::<millimeter>().max(0.001);
                        let mut spacing = self.gyroid_opts.face_fill_spacing.get::<millimeter>();
                        changed |= ui.add(egui::Slider::new(&mut spacing, 0.001..=max_spacing).logarithmic(true).text("face fill spacing (mm)")).changed();
                        if changed { self.gyroid_opts.face_fill_spacing = Length::new::<millimeter>(spacing); }
                        // overlap (mm), max at 25% of side
                        let mut overlap = self.gyroid_opts.face_overlap.get::<millimeter>();
                        let max_ol = 0.25 * self.gyroid_opts.side.get::<millimeter>();
                        changed |= ui.add(egui::Slider::new(&mut overlap, 0.0..=max_ol).text("face overlap (mm)")).changed();
                        if changed { self.gyroid_opts.face_overlap = Length::new::<millimeter>(overlap); }
                        if changed { regen_needed = true; }
                    });

                    ui.separator();
                    ui.collapsing("Travel/Retraction", |ui| {
                        let mut any = false;
                        any |= ui.checkbox(&mut self.gyroid_opts.enable_retractions, "Enable retractions on travels").changed();
                        let mut r_mm = self.gyroid_opts.retract_length.get::<millimeter>();
                        any |= ui.add(egui::Slider::new(&mut r_mm, 0.0..=5.0).text("retract length (mm)")).changed();
                        if any { self.gyroid_opts.retract_length = Length::new::<millimeter>(r_mm); }
                        let mut ue_mm = self.gyroid_opts.unretract_extra.get::<millimeter>();
                        any |= ui.add(egui::Slider::new(&mut ue_mm, 0.0..=1.0).text("unretract extra (mm)")).changed();
                        if any { self.gyroid_opts.unretract_extra = Length::new::<millimeter>(ue_mm); }
                        if any { regen_needed = true; }
                    });
                }
                GeneratorKind::HollowCube => {
                    ui.label("Hollow cube options");
                    {
                        let mut v = self.hollow_opts.side.get::<millimeter>();
                        if ui.add(egui::Slider::new(&mut v, 0.2..=5.0).text("side (mm)")).changed() {
                            self.hollow_opts.side = Length::new::<millimeter>(v);
                            regen_needed = true;
                        }
                    }
                    {
                        let mut v = self.hollow_opts.layer_height.get::<millimeter>();
                        if ui.add(egui::Slider::new(&mut v, 0.01..=0.3).text("layer height (mm)")).changed() {
                            self.hollow_opts.layer_height = Length::new::<millimeter>(v);
                            regen_needed = true;
                        }
                    }
                    {
                        let mut v = self.hollow_opts.line_width.get::<millimeter>();
                        if ui.add(egui::Slider::new(&mut v, 0.01..=2.0).logarithmic(true).text("line width (mm)")).changed() {
                            self.hollow_opts.line_width = Length::new::<millimeter>(v);
                            regen_needed = true;
                        }
                    }

                    ui.separator();
                    ui.collapsing("Travel/Retraction", |ui| {
                        let mut any = false;
                        any |= ui.checkbox(&mut self.hollow_opts.enable_retractions, "Enable retractions on travels").changed();
                        let mut r_mm = self.hollow_opts.retract_length.get::<millimeter>();
                        any |= ui.add(egui::Slider::new(&mut r_mm, 0.0..=5.0).text("retract length (mm)")).changed();
                        if any { self.hollow_opts.retract_length = Length::new::<millimeter>(r_mm); }
                        let mut ue_mm = self.hollow_opts.unretract_extra.get::<millimeter>();
                        any |= ui.add(egui::Slider::new(&mut ue_mm, 0.0..=1.0).text("unretract extra (mm)")).changed();
                        if any { self.hollow_opts.unretract_extra = Length::new::<millimeter>(ue_mm); }
                        if any { regen_needed = true; }
                    });
                }
                GeneratorKind::RandomLines => {
                    ui.label("Random lines (Poisson) options");
                    ui.label("Rectangular prism size");
                    {
                        let mut v = self.random_opts.side_x.get::<millimeter>();
                        if ui.add(egui::Slider::new(&mut v, 0.2..=50.0).text("size X (mm)")).changed() {
                            self.random_opts.side_x = Length::new::<millimeter>(v);
                            regen_needed = true;
                        }
                    }
                    {
                        let mut v = self.random_opts.side_y.get::<millimeter>();
                        if ui.add(egui::Slider::new(&mut v, 0.2..=50.0).text("size Y (mm)")).changed() {
                            self.random_opts.side_y = Length::new::<millimeter>(v);
                            regen_needed = true;
                        }
                    }
                    {
                        let mut v = self.random_opts.side_z.get::<millimeter>();
                        if ui.add(egui::Slider::new(&mut v, 0.05..=50.0).text("size Z (mm)")).changed() {
                            self.random_opts.side_z = Length::new::<millimeter>(v);
                            regen_needed = true;
                        }
                    }
                    ui.separator();
                    {
                        let mut v = self.random_opts.layer_height.get::<millimeter>();
                        if ui.add(egui::Slider::new(&mut v, 0.01..=0.3).text("layer height (mm)")).changed() {
                            self.random_opts.layer_height = Length::new::<millimeter>(v);
                            regen_needed = true;
                        }
                    }
                    {
                        let mut v = self.random_opts.line_width.get::<millimeter>();
                        if ui.add(egui::Slider::new(&mut v, 0.01..=2.0).logarithmic(true).text("line width (mm)")).changed() {
                            self.random_opts.line_width = Length::new::<millimeter>(v);
                            regen_needed = true;
                        }
                    }
                    // Density: expected lines per mm along the injected axis
                    let mut dens = self.random_opts.density;
                    if ui.add(egui::Slider::new(&mut dens, 0.1..=400.0).logarithmic(true).text("density (lines/mm)")).changed() {
                        self.random_opts.density = dens;
                        regen_needed = true;
                    }
                    // Seed (u64)
                    let mut seed_u64 = self.random_opts.seed;
                    if ui.add(egui::DragValue::new(&mut seed_u64).clamp_range(0..=u64::MAX).speed(1.0).prefix("seed ")).changed() {
                        self.random_opts.seed = seed_u64;
                        regen_needed = true;
                    }

                    ui.separator();
                    ui.collapsing("Exterior cube perimeter", |ui| {
                        ui.label("Enable per-face perimeter");
                        let mut any_changed = false;
                        ui.horizontal(|ui| {
                            any_changed |= ui.checkbox(&mut self.random_opts.perimeter_bottom, "Bottom (-Z)").changed();
                            any_changed |= ui.checkbox(&mut self.random_opts.perimeter_top, "Top (+Z)").changed();
                        });
                        ui.horizontal(|ui| {
                            any_changed |= ui.checkbox(&mut self.random_opts.perimeter_neg_x, "-X face").changed();
                            any_changed |= ui.checkbox(&mut self.random_opts.perimeter_pos_x, "+X face").changed();
                        });
                        ui.horizontal(|ui| {
                            any_changed |= ui.checkbox(&mut self.random_opts.perimeter_neg_y, "-Y face").changed();
                            any_changed |= ui.checkbox(&mut self.random_opts.perimeter_pos_y, "+Y face").changed();
                        });
                        any_changed |= ui.checkbox(&mut self.random_opts.alternate_omit_side_walls, "Alternate omit side walls").changed();
                        if self.random_opts.alternate_omit_side_walls {
                            ui.small("On X-line layers omit ±X walls; on Y-line layers omit ±Y walls. Infill extends into the omitted region.");
                        }
                        if any_changed { regen_needed = true; }

                        ui.separator();
                        ui.label("Top/Bottom face fill");
                        ui.label("When Bottom/Top are enabled, generate parallel lines. Overlap extends lines to intersect side faces.");
                        let mut changed = false;
                        // spacing (mm)
                        let max_spacing = self.random_opts.side_x.get::<millimeter>().max(self.random_opts.side_y.get::<millimeter>()).max(0.001);
                        let mut spacing = self.random_opts.face_fill_spacing.get::<millimeter>();
                        changed |= ui.add(egui::Slider::new(&mut spacing, 0.001..=max_spacing).logarithmic(true).text("face fill spacing (mm)")).changed();
                        if changed { self.random_opts.face_fill_spacing = Length::new::<millimeter>(spacing); }
                        // overlap (mm)
                        let mut overlap = self.random_opts.face_overlap.get::<millimeter>();
                        let max_ol = 0.25 * self.random_opts.side_x.get::<millimeter>().max(self.random_opts.side_y.get::<millimeter>());
                        changed |= ui.add(egui::Slider::new(&mut overlap, 0.0..=max_ol).text("face overlap (mm)")).changed();
                        if changed { self.random_opts.face_overlap = Length::new::<millimeter>(overlap); }
                        if changed { regen_needed = true; }
                    });

                    ui.separator();
                    ui.collapsing("Travel/Retraction", |ui| {
                        let mut any = false;
                        any |= ui.checkbox(&mut self.random_opts.enable_retractions, "Enable retractions on travels").changed();
                        let mut r_mm = self.random_opts.retract_length.get::<millimeter>();
                        any |= ui.add(egui::Slider::new(&mut r_mm, 0.0..=5.0).text("retract length (mm)")).changed();
                        if any { self.random_opts.retract_length = Length::new::<millimeter>(r_mm); }
                        let mut ue_mm = self.random_opts.unretract_extra.get::<millimeter>();
                        any |= ui.add(egui::Slider::new(&mut ue_mm, 0.0..=1.0).text("unretract extra (mm)")).changed();
                        if any { self.random_opts.unretract_extra = Length::new::<millimeter>(ue_mm); }
                        if any { regen_needed = true; }
                    });
                }
                GeneratorKind::WavyPoisson => {
                    ui.label("Wavy edges (Poisson) options");
                    // Size and basic geometry (mm)
                    {
                        let mut v = self.wavy_opts.side_x.get::<millimeter>();
                        if ui.add(egui::Slider::new(&mut v, 0.2..=50.0).text("size X (mm)")).changed() {
                            self.wavy_opts.side_x = Length::new::<millimeter>(v);
                            regen_needed = true;
                        }
                    }
                    {
                        let mut v = self.wavy_opts.side_y.get::<millimeter>();
                        if ui.add(egui::Slider::new(&mut v, 0.2..=50.0).text("size Y (mm)")).changed() {
                            self.wavy_opts.side_y = Length::new::<millimeter>(v);
                            regen_needed = true;
                        }
                    }
                    {
                        let mut v = self.wavy_opts.side_z.get::<millimeter>();
                        if ui.add(egui::Slider::new(&mut v, 0.05..=50.0).text("size Z (mm)")).changed() {
                            self.wavy_opts.side_z = Length::new::<millimeter>(v);
                            regen_needed = true;
                        }
                    }
                    {
                        let mut v = self.wavy_opts.layer_height.get::<millimeter>();
                        if ui.add(egui::Slider::new(&mut v, 0.01..=0.3).text("layer height (mm)")).changed() {
                            self.wavy_opts.layer_height = Length::new::<millimeter>(v);
                            regen_needed = true;
                        }
                    }
                    {
                        let mut v = self.wavy_opts.line_width.get::<millimeter>();
                        if ui.add(egui::Slider::new(&mut v, 0.01..=2.0).logarithmic(true).text("line width (mm)")).changed() {
                            self.wavy_opts.line_width = Length::new::<millimeter>(v);
                            regen_needed = true;
                        }
                    }

                    // Sampling mode and parameters
                    ui.horizontal(|ui| {
                        ui.label("Sampling mode");
                        egui::ComboBox::from_id_source("wavy_sampling_mode")
                            .selected_text(match &self.wavy_opts.sampling_mode { 
                                WavySamplingMode::Poisson { .. } => "Poisson",
                                WavySamplingMode::FixedCountPerMm { .. } => "Fixed count per mm",
                                WavySamplingMode::Rotation { .. } => "Rotation",
                            })
                            .show_ui(ui, |ui| {
                                if ui.selectable_label(matches!(self.wavy_opts.sampling_mode, WavySamplingMode::Poisson { .. }), "Poisson").clicked() {
                                    self.wavy_opts.sampling_mode = WavySamplingMode::Poisson { density: 0.02, seed: 1 }; regen_needed = true;
                                }
                                if ui.selectable_label(matches!(self.wavy_opts.sampling_mode, WavySamplingMode::FixedCountPerMm { .. }), "Fixed count per mm").clicked() {
                                    self.wavy_opts.sampling_mode = WavySamplingMode::FixedCountPerMm { members_per_mm: 0.5, seed: 1 }; regen_needed = true;
                                }
                                if ui.selectable_label(matches!(self.wavy_opts.sampling_mode, WavySamplingMode::Rotation { .. }), "Rotation").clicked() {
                                    self.wavy_opts.sampling_mode = WavySamplingMode::Rotation { 
                                        period: Length::new::<millimeter>(5.0),
                                        offset_step: Length::new::<millimeter>(1.0),
                                        base_offset: Length::new::<millimeter>(0.0),
                                    }; 
                                    regen_needed = true;
                                }
                            });
                    });
                    match &mut self.wavy_opts.sampling_mode {
                        WavySamplingMode::Poisson { density, seed } => {
                            let mut dens = *density;
                            if ui.add(egui::Slider::new(&mut dens, 0.01..=400.0).logarithmic(true).text("density (lines/mm)")).changed() {
                                *density = dens; regen_needed = true;
                            }
                            let mut seed_u64 = *seed;
                            if ui.add(egui::DragValue::new(&mut seed_u64).speed(1.0).clamp_range(0..=u64::MAX).prefix("seed ")).changed() {
                                *seed = seed_u64; regen_needed = true;
                            }
                        }
                        WavySamplingMode::FixedCountPerMm { members_per_mm, seed } => {
                            let mut nmm = *members_per_mm;
                            if ui.add(egui::Slider::new(&mut nmm, 0.0..=200.0).logarithmic(true).text("members per mm (per layer)")).changed() {
                                *members_per_mm = nmm; regen_needed = true;
                            }
                            let mut seed_u64 = *seed;
                            if ui.add(egui::DragValue::new(&mut seed_u64).speed(1.0).clamp_range(0..=u64::MAX).prefix("seed ")).changed() {
                                *seed = seed_u64; regen_needed = true;
                            }
                            ui.small("Places round(n/mm × window length) members uniformly at random in the layer's allowed window.");
                        }
                        WavySamplingMode::Rotation { period, offset_step, base_offset } => {
                            let max_span = self.wavy_opts.side_x.get::<millimeter>().max(self.wavy_opts.side_y.get::<millimeter>()).max(0.001);
                            let mut p = period.get::<millimeter>();
                            if ui.add(egui::Slider::new(&mut p, 0.001..=max_span).logarithmic(true).text("period (mm)"))
                                .changed() { *period = Length::new::<millimeter>(p); regen_needed = true; }
                            let mut os = offset_step.get::<millimeter>();
                            if ui.add(egui::Slider::new(&mut os, -max_span..=max_span).text("offset step per layer (mm)"))
                                .changed() { *offset_step = Length::new::<millimeter>(os); regen_needed = true; }
                            let mut bo = base_offset.get::<millimeter>();
                            if ui.add(egui::Slider::new(&mut bo, -max_span..=max_span).text("base offset (mm)"))
                                .changed() { *base_offset = Length::new::<millimeter>(bo); regen_needed = true; }
                            ui.small("Lines are placed every `period` mm. Each layer shifts by `offset step`, with an initial `base offset`. Straight/wavy behavior follows the ‘Wavy lines (inner)’ toggle and keepout logic.");
                        }
                    }

                    // Perimeter toggle
                    ui.separator();
                    let mut perims_changed = false;
                    perims_changed |= ui.checkbox(&mut self.wavy_opts.enable_sinusoidal_perimeters, "Sinusoidal perimeters (side faces)").changed();
                    if !self.wavy_opts.enable_sinusoidal_perimeters {
                        ui.small("Disables the wavy outer side edges. Solid top/bottom stripes and optional wavy inner lines still use the edge parameters.");
                    }
                    if perims_changed { regen_needed = true; }

                    ui.separator();
                    ui.label("Sinusoidal edge parameters");
                    {
                        let mut v = self.wavy_opts.amplitude.get::<millimeter>();
                        if ui.add(egui::Slider::new(&mut v, 0.0..=50.0).text("amplitude (mm)")).changed() {
                            self.wavy_opts.amplitude = Length::new::<millimeter>(v);
                            regen_needed = true;
                        }
                    }
                    // frequencies in cycles per mm along X and Y
                    regen_needed |= ui.add(egui::Slider::new(&mut self.wavy_opts.freq_x_cyc_per_unit, 0.0..=50.0).logarithmic(true).text("freq X (cycles/mm)")).changed();
                    regen_needed |= ui.add(egui::Slider::new(&mut self.wavy_opts.freq_y_cyc_per_unit, 0.0..=50.0).logarithmic(true).text("freq Y (cycles/mm)")).changed();
                    regen_needed |= ui.add(egui::Slider::new(&mut self.wavy_opts.vert_phase_cyc_per_unit, -2.0..=2.0).text("vertical phase (turns/mm)")).changed();
                    let mut spp = self.wavy_opts.samples_per_cycle;
                    if ui.add(egui::Slider::new(&mut spp, 8.0..=128.0).text("samples per cycle")).changed() { self.wavy_opts.samples_per_cycle = spp; regen_needed = true; }

                    ui.separator();
                    let mut any_wave = false;
                    any_wave |= ui.checkbox(&mut self.wavy_opts.wavy_inner_lines, "Wavy lines (inner)").changed();
                    if self.wavy_opts.wavy_inner_lines {
                        ui.small("Inner Poisson lines become sinusoidal with the same frequency and per-layer phase as the perimeters. Keepout is disabled.");
                    } else {
                        ui.small("Straight inner lines keep a keepout margin equal to amplitude to avoid intersecting wavy borders.");
                    }
                    if any_wave { regen_needed = true; }

                    ui.separator();
                    ui.collapsing("Top/Bottom face fill", |ui| {
                        let mut any_changed = false;
                        ui.horizontal(|ui| {
                            any_changed |= ui.checkbox(&mut self.wavy_opts.perimeter_bottom, "Bottom (-Z)").changed();
                            any_changed |= ui.checkbox(&mut self.wavy_opts.perimeter_top, "Top (+Z)").changed();
                        });
                        ui.label("Solid layers are filled with sinusoidal stripes matching edge params.");
                        let max_spacing = self.wavy_opts.side_x.get::<millimeter>().max(self.wavy_opts.side_y.get::<millimeter>()).max(0.001);
                        let mut spacing = self.wavy_opts.face_fill_spacing.get::<millimeter>();
                        let ch = ui.add(egui::Slider::new(&mut spacing, 0.001..=max_spacing).logarithmic(true).text("stripe spacing (mm)")).changed();
                        if ch { self.wavy_opts.face_fill_spacing = Length::new::<millimeter>(spacing); any_changed = true; }
                        let mut overlap = self.wavy_opts.face_overlap.get::<millimeter>();
                        let max_ol = 0.25 * self.wavy_opts.side_x.get::<millimeter>().max(self.wavy_opts.side_y.get::<millimeter>());
                        let ch2 = ui.add(egui::Slider::new(&mut overlap, 0.0..=max_ol).text("overlap (mm)")).changed();
                        if ch2 { self.wavy_opts.face_overlap = Length::new::<millimeter>(overlap); any_changed = true; }
                        if any_changed { regen_needed = true; }
                    });

                    ui.separator();
                    ui.small("Perimeter waves share a unified phase per layer so crests align around the object. Side faces alternate automatically. Straight inner infill clips to previous layer edges ±overlap and uses a keepout = amplitude unless ‘Wavy lines (inner)’ is enabled.");

                    ui.separator();
                    ui.collapsing("Flow multipliers", |ui| {
                        let mut any_flow = false;
                        any_flow |= ui.add(egui::Slider::new(&mut self.wavy_opts.perimeter_flow_mult, 0.1..=10.0).logarithmic(true).text("perimeter flow ×")).changed();
                        any_flow |= ui.add(egui::Slider::new(&mut self.wavy_opts.infill_flow_mult, 0.1..=10.0).logarithmic(true).text("infill flow ×")).changed();
                        any_flow |= ui.add(egui::Slider::new(&mut self.wavy_opts.top_bottom_flow_mult, 0.1..=10.0).logarithmic(true).text("top/bottom flow ×")).changed();
                        if any_flow { regen_needed = true; }
                    });

                    ui.separator();
                    ui.collapsing("Span bracing (infill, based on previous layer)", |ui| {
                        let mut any = false;
                        any |= ui.checkbox(&mut self.wavy_opts.enable_span_bracing, "Enable span bracing for straight inner lines").changed();
                        if self.wavy_opts.wavy_inner_lines {
                            ui.small("Span bracing applies only to straight inner lines; disable ‘Wavy lines (inner)’ to use bracing.");
                        }
                        ui.horizontal(|ui| {
                            any |= ui.checkbox(&mut self.wavy_opts.include_prev_infill_as_support, "Use previous infill as support").changed();
                            any |= ui.checkbox(&mut self.wavy_opts.include_prev_perimeters_as_support, "Use previous perimeters as support").changed();
                        });
                        ui.horizontal(|ui| {
                            let mut on_c = self.wavy_opts.brace_on_count as i32;
                            let mut off_c = self.wavy_opts.brace_off_count as i32;
                            any |= ui.add(egui::DragValue::new(&mut on_c).clamp_range(0..=100).speed(0.2).prefix("on spans: ")).changed();
                            any |= ui.add(egui::DragValue::new(&mut off_c).clamp_range(0..=100).speed(0.2).prefix("off spans: ")).changed();
                            on_c = on_c.max(0); off_c = off_c.max(0);
                            self.wavy_opts.brace_on_count = on_c as u32;
                            self.wavy_opts.brace_off_count = off_c as u32;
                        });
                        any |= ui.checkbox(&mut self.wavy_opts.brace_start_present_first, "Start with present span at first boundary").changed();
                        any |= ui.checkbox(&mut self.wavy_opts.brace_alternate_parity_between_lines, "Alternate start parity between adjacent lines").changed();
                        let mut min_span = self.wavy_opts.brace_min_span.get::<millimeter>();
                        let mut tol = self.wavy_opts.brace_merge_tolerance.get::<millimeter>();
                        let mut ext = self.wavy_opts.brace_span_extension.get::<millimeter>();
                        any |= ui.add(egui::Slider::new(&mut min_span, 0.0..=5.0).text("minimum span (mm)")).changed();
                        any |= ui.add(egui::Slider::new(&mut tol, 0.0..=1.0).text("brace merge tolerance (mm)")).changed();
                        any |= ui.add(egui::Slider::new(&mut ext, 0.0..=5.0).text("span extension beyond braces (mm)")).changed();
                        if any {
                            self.wavy_opts.brace_min_span = Length::new::<millimeter>(min_span.max(0.0));
                            self.wavy_opts.brace_merge_tolerance = Length::new::<millimeter>(tol.max(0.0));
                            self.wavy_opts.brace_span_extension = Length::new::<millimeter>(ext.max(0.0));
                            regen_needed = true;
                        }
                    });

                    ui.separator();
                    ui.collapsing("Travel/Retraction & Z-hop (generator-level)", |ui| {
                        let mut any = false;
                        any |= ui.checkbox(&mut self.wavy_opts.enable_retractions, "Enable retractions on travels").changed();
                        let mut r_mm = self.wavy_opts.retract_length.get::<millimeter>();
                        any |= ui.add(egui::Slider::new(&mut r_mm, 0.0..=5.0).text("retract length (mm)")).changed();
                        if any { self.wavy_opts.retract_length = Length::new::<millimeter>(r_mm); }
                        let mut ue_mm = self.wavy_opts.unretract_extra.get::<millimeter>();
                        any |= ui.add(egui::Slider::new(&mut ue_mm, 0.0..=1.0).text("unretract extra (mm)")).changed();
                        if any { self.wavy_opts.unretract_extra = Length::new::<millimeter>(ue_mm); }
                        ui.separator();
                        ui.small("For this generator, sequencing, retractions, and z-hops are inserted inline per stroke; no post-processing reordering is used.");
                        any |= ui.checkbox(&mut self.wavy_opts.enable_zhop_in, "Enable z-hop into stroke").changed();
                        let mut zh_in = self.wavy_opts.zhop_in.get::<millimeter>();
                        any |= ui.add(egui::Slider::new(&mut zh_in, 0.0..=2.0).text("z-hop in height (mm)")).changed();
                        if any { self.wavy_opts.zhop_in = Length::new::<millimeter>(zh_in); }
                        any |= ui.checkbox(&mut self.wavy_opts.enable_zhop_out, "Enable z-hop out of stroke").changed();
                        let mut zh_out = self.wavy_opts.zhop_out.get::<millimeter>();
                        any |= ui.add(egui::Slider::new(&mut zh_out, 0.0..=2.0).text("z-hop out height (mm)")).changed();
                        if any { self.wavy_opts.zhop_out = Length::new::<millimeter>(zh_out); }
                        if any { regen_needed = true; }
                    });
                }
            }

            if regen_needed {
                if self.auto_regen {
                    // Debounce: if a job is in flight, just mark pending and let the
                    // frame loop kick off a fresh job once the current one finishes.
                    if self.regen_busy {
                        self.pending_change = true;
                    } else {
                        self.start_job();
                    }
                } else {
                    self.pending_change = true;
                }
            }

            // Regenerating status area
            if self.regen_busy {
                ui.separator();
                egui::ScrollArea::vertical().max_height(100.0).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.add(egui::Spinner::new());
                        ui.label("Regenerating…");
                    });
                });
                if ui.button("Cancel").clicked() {
                    self.cancel_job();
                }
            }

            ui.separator();
            ui.label("Layers");
            // Ensure range is valid when max available changed externally
            if self.layer_max > self.layer_max_available { self.layer_max = self.layer_max_available; }
            if self.layer_min > self.layer_max { self.layer_min = self.layer_max; }
            ui.add(egui::Slider::new(&mut self.layer_min, 0..=self.layer_max_available).text("min layer"));
            ui.add(egui::Slider::new(&mut self.layer_max, 0..=self.layer_max_available).text("max layer"));
            if self.layer_min > self.layer_max { std::mem::swap(&mut self.layer_min, &mut self.layer_max); }

            ui.separator();
            ui.collapsing("G-code Settings", |ui| {
                let s = &mut self.gcode_settings;
                let mut settings_changed = false;
                ui.horizontal(|ui| {
                    ui.label("G-code flavor");
                    egui::ComboBox::from_id_source("gcode_flavor_combo")
                        .selected_text(match s.flavor { GcodeFlavor::Klipper => "Klipper", GcodeFlavor::Marlin => "Marlin" })
                        .show_ui(ui, |ui| {
                            settings_changed |= ui.selectable_value(&mut s.flavor, GcodeFlavor::Klipper, "Klipper").clicked();
                            settings_changed |= ui.selectable_value(&mut s.flavor, GcodeFlavor::Marlin, "Marlin").clicked();
                        });
                });
                // Units are now explicit (mm) via uom in the generation path; scene scaling removed.
                ui.horizontal(|ui| {
                    ui.label("X offset (mm)");
                    let mut x_mm = s.x_offset.get::<millimeter>();
                    let changed = ui.add(egui::DragValue::new(&mut x_mm).speed(1.0).clamp_range(-1000.0..=1000.0)).changed();
                    if changed { s.x_offset = Length::new::<millimeter>(x_mm); }
                    settings_changed |= changed;
                });
                ui.horizontal(|ui| {
                    ui.label("Y offset (mm)");
                    let mut y_mm = s.y_offset.get::<millimeter>();
                    let changed = ui.add(egui::DragValue::new(&mut y_mm).speed(1.0).clamp_range(-1000.0..=1000.0)).changed();
                    if changed { s.y_offset = Length::new::<millimeter>(y_mm); }
                    settings_changed |= changed;
                });
                ui.horizontal(|ui| {
                    ui.label("Z offset (mm)");
                    let mut z_mm = s.z_offset.get::<millimeter>();
                    let changed = ui.add(egui::DragValue::new(&mut z_mm).speed(0.1).clamp_range(-100.0..=100.0)).changed();
                    if changed { s.z_offset = Length::new::<millimeter>(z_mm); }
                    settings_changed |= changed;
                });
                // Volumetric extrusion is determined in FDMPath operations; legacy line width/height removed.
                ui.horizontal(|ui| {
                    ui.label("Filament diameter (mm)");
                    settings_changed |= ui.add(egui::DragValue::new(&mut s.filament_diameter_mm).speed(0.01).clamp_range(0.5..=3.0)).changed();
                });
                // Flow multiplier removed in favor of explicit volumes per operation.
                ui.horizontal(|ui| {
                    ui.label("Travel speed (mm/s)");
                    let mut v_mm_s = s.travel_speed.get::<meter_per_second>() * 1000.0;
                    let changed = ui.add(egui::DragValue::new(&mut v_mm_s).speed(1.0).clamp_range(1.0..=500.0)).changed();
                    if changed {
                        s.travel_speed = Velocity::new::<meter_per_second>(v_mm_s / 1000.0);
                    }
                    settings_changed |= changed;
                });
                ui.horizontal(|ui| {
                    ui.label("Print speed (mm/s)");
                    let mut v_mm_s = s.print_speed.get::<meter_per_second>() * 1000.0;
                    let changed = ui.add(egui::DragValue::new(&mut v_mm_s).speed(1.0).clamp_range(1.0..=300.0)).changed();
                    if changed {
                        s.print_speed = Velocity::new::<meter_per_second>(v_mm_s / 1000.0);
                    }
                    settings_changed |= changed;
                });

                ui.separator();
                ui.horizontal(|ui| {
                    ui.label("Nozzle temp (°C)");
                    settings_changed |= ui.add(egui::DragValue::new(&mut s.nozzle_temp_c).speed(1.0).clamp_range(0.0..=320.0)).changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Bed temp (°C)");
                    settings_changed |= ui.add(egui::DragValue::new(&mut s.bed_temp_c).speed(1.0).clamp_range(0.0..=130.0)).changed();
                });
                ui.horizontal(|ui| {
                    settings_changed |= ui.checkbox(&mut s.wait_for_temp, "Wait for temps (M190/M109)").changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Fan after first layer (%)");
                    settings_changed |= ui.add(egui::Slider::new(&mut s.fan_percent, 0.0..=100.0)).changed();
                });
                ui.horizontal(|ui| {
                    settings_changed |= ui.checkbox(&mut s.reset_e_each_layer, "Reset E at each layer (G92)").changed();
                });

                ui.separator();
                if s.flavor == GcodeFlavor::Klipper {
                    settings_changed |= ui.checkbox(&mut s.klipper_use_macros, "Use Klipper macros (start/end)").changed();
                    if s.klipper_use_macros {
                        ui.horizontal(|ui| {
                            ui.label("Start macro");
                            settings_changed |= ui.add(egui::TextEdit::singleline(&mut s.klipper_start_macro).desired_width(140.0)).changed();
                        });
                        ui.horizontal(|ui| {
                            ui.label("End macro");
                            settings_changed |= ui.add(egui::TextEdit::singleline(&mut s.klipper_end_macro).desired_width(140.0)).changed();
                        });
                        ui.horizontal(|ui| {
                            ui.label("Bed param key");
                            settings_changed |= ui.add(egui::TextEdit::singleline(&mut s.klipper_bed_param).desired_width(120.0)).changed();
                        });
                        ui.horizontal(|ui| {
                            ui.label("Hotend param key");
                            settings_changed |= ui.add(egui::TextEdit::singleline(&mut s.klipper_hotend_param).desired_width(120.0)).changed();
                        });
                        ui.small("Example: PRINT_START BED=85 HOTEND0=250 — make sure names match your macros.");
                    }
                } else {
                    ui.small("Marlin: start/end are emitted inline (no firmware macros).");
                }
                ui.horizontal(|ui| {
                    settings_changed |= ui.checkbox(&mut s.use_firmware_retract, "Use firmware retract (G10/G11)").changed();
                });
                if s.use_firmware_retract && s.flavor == GcodeFlavor::Marlin {
                    ui.small("Requires Marlin FWRETRACT to be enabled; otherwise disable and use E-based retract.");
                }

                ui.separator();
                let mut request_save_thumbs = false;
                ui.collapsing("Preview thumbnails", |ui| {
                    let mut local_changed = false;
                    local_changed |= ui.checkbox(&mut s.emit_thumbnails, "Embed PNG thumbnails in G-code header").changed();
                    ui.small("Thumbnails are widely supported by Klipper (Mainsail/Fluidd) and by many viewers.");
                    #[cfg(target_arch = "wasm32")]
                    {
                        ui.small("Note: Browser build cannot capture images. Exported G-code will not include thumbnails.");
                    }
                    if s.emit_thumbnails {
                        ui.separator();
                        ui.label("Thumbnail sizes (pixels)");
                        // Ensure we have at least one slot visible
                        let mut to_remove: Option<usize> = None;
                        for (i, wh) in s.thumbnail_sizes.iter_mut().enumerate() {
                            ui.horizontal(|ui| {
                                ui.label(format!("{}:", i + 1));
                                let mut w = wh.0 as i32;
                                let mut h = wh.1 as i32;
                                let ch_w = ui.add(egui::DragValue::new(&mut w).speed(1).clamp_range(16..=1024)).changed();
                                ui.label("x");
                                let ch_h = ui.add(egui::DragValue::new(&mut h).speed(1).clamp_range(16..=1024)).changed();
                                if ch_w || ch_h {
                                    wh.0 = w.max(16).min(4096) as u32;
                                    wh.1 = h.max(16).min(4096) as u32;
                                    local_changed = true;
                                }
                                if ui.button("✕").on_hover_text("Remove this size").clicked() {
                                    to_remove = Some(i);
                                }
                            });
                        }
                        if let Some(idx) = to_remove {
                            if idx < s.thumbnail_sizes.len() { s.thumbnail_sizes.remove(idx); local_changed = true; }
                        }
                        ui.horizontal(|ui| {
                            if ui.button("Add size").clicked() {
                                let next = if let Some(last) = s.thumbnail_sizes.last().cloned() { last } else { (200, 200) };
                                s.thumbnail_sizes.push(next);
                                local_changed = true;
                            }
                            if ui.button("Reset default sizes").clicked() {
                                s.thumbnail_sizes = vec![(32,32), (200,200)];
                                local_changed = true;
                            }
                            #[cfg(not(target_arch = "wasm32"))]
                            {
                                if ui.button("Save PNGs to dist/").on_hover_text("Renders thumbnails off-screen and saves PNGs next to preview.gcode").clicked() {
                                    request_save_thumbs = true;
                                }
                            }
                        });
                        ui.small("Tip: Common combos include 32x32 and 200x200.");
                    }
                    settings_changed |= local_changed;
                });
                #[cfg(not(target_arch = "wasm32"))]
                if request_save_thumbs { self.save_thumbnails_pngs(); }

                // If any G-code setting changed this frame, recompute DRC
                if settings_changed { self.recompute_drc(); }


                ui.separator();
                // Per-generator retraction settings are now configured within each generator panel.

                ui.separator();
                ui.horizontal(|ui| {
                    if ui.button("Save settings").clicked() {
                        match self.save_gcode_settings() {
                            Ok(()) => { self.last_settings_info = Some("Settings saved".to_string()); }
                            Err(e) => { self.last_settings_info = Some(format!("Save failed: {}", e)); }
                        }
                    }
                    if ui.button("Load settings").clicked() {
                        match self.load_gcode_settings() {
                            Ok(()) => { self.last_settings_info = Some("Settings loaded".to_string()); self.pending_change = true; self.recompute_drc(); }
                            Err(e) => { self.last_settings_info = Some(format!("Load failed: {}", e)); }
                        }
                    }
                    if ui.button("Reset defaults").clicked() {
                        self.gcode_settings = GcodeSettings::default();
                        self.last_settings_info = Some("Settings reset to defaults".to_string());
                        self.pending_change = true;
                        self.recompute_drc();
                    }
                });
                if let Some(msg) = &self.last_settings_info { ui.small(msg); }

                ui.separator();
                if ui.button("Export G-code").clicked() {
                    if self.drc_error_count > 0 || self.drc_warn_count > 0 {
                        // Ask for confirmation when DRC has issues
                        self.confirm_export_open = true;
                    } else {
                        self.export_gcode_now();
                    }
                }
                if let Some(info) = &self.last_export_info {
                    ui.label(info);
                }

                ui.separator();
                ui.horizontal(|ui| {
                    if ui.button("Export Path (.json)").clicked() {
                        if let Some(ref path) = self.current_path {
                            let json = path.to_json_pretty();
                            #[cfg(not(target_arch = "wasm32"))]
                            {
                                use std::fs;
                                use std::path::PathBuf;
                                let mut p = PathBuf::from("dist");
                                let _ = fs::create_dir_all(&p);
                                p.push("path.json");
                                match fs::write(&p, json.as_bytes()) {
                                    Ok(_) => { self.last_path_info = Some(format!("Saved path: {}", p.display())); }
                                    Err(e) => { self.last_path_info = Some(format!("Failed to save path: {}", e)); }
                                }
                            }
                            #[cfg(target_arch = "wasm32")]
                            {
                                self.last_path_json = json;
                                self.export_path_open = true;
                                self.last_path_info = Some("Path JSON ready (copy from modal)".to_string());
                            }
                        } else {
                            self.last_path_info = Some("No generated path to export".to_string());
                        }
                    }
                    if ui.button("Import Path (.json)").clicked() {
                        #[cfg(not(target_arch = "wasm32"))]
                        {
                            use std::fs;
                            use std::path::PathBuf;
                            let mut p = PathBuf::from("dist");
                            p.push("path.json");
                            match fs::read_to_string(&p) {
                                Ok(s) => match FDMPath::from_json_str(&s) {
                                    Ok(path) => {
                                        let splines = path.generate_splines();
                                        self.current_path = Some(path);
                                        self.recompute_drc();
                                        self.apply_splines(splines);
                                        self.last_path_info = Some(format!("Loaded path: {}", p.display()));
                                    }
                                    Err(e) => { self.last_path_info = Some(format!("Failed to parse: {}", e)); }
                                },
                                Err(e) => { self.last_path_info = Some(format!("Failed to read: {}", e)); }
                            }
                        }
                        #[cfg(target_arch = "wasm32")]
                        {
                            self.import_path_open = true;
                            self.import_path_text.clear();
                        }
                    }
                });
                if let Some(info) = &self.last_path_info { ui.label(info); }
            }); // end G-code Settings collapsing

            ui.separator();
            ui.collapsing("Path Check (DRC)", |ui| {
                let summary = format!("Errors: {}  Warnings: {}", self.drc_error_count, self.drc_warn_count);
                ui.label(summary);
                egui::ScrollArea::vertical().max_height(140.0).show(ui, |ui| {
                    if self.current_path.is_none() {
                        ui.small("No geometry.");
                    } else if self.drc_messages.is_empty() {
                        ui.small("No issues found.");
                    } else {
                        for m in &self.drc_messages {
                            if m.starts_with("ERROR:") {
                                ui.colored_label(egui::Color32::from_rgb(220, 64, 64), m);
                            } else if m.starts_with("WARN:") {
                                ui.colored_label(egui::Color32::from_rgb(220, 180, 64), m);
                            } else {
                                ui.label(m);
                            }
                        }
                    }
                });
            });
            }); // end ScrollArea
        }); // end SidePanel

        // Overlay: axis compass in the bottom-right corner
        self.draw_axis_compass();

        // Confirmation modal (all targets): warn about DRC issues before exporting
        if self.confirm_export_open {
            let mut open = self.confirm_export_open;
            let err_cnt = self.drc_error_count;
            let warn_cnt = self.drc_warn_count;
            let has_geom = self.current_path.is_some();
            let msgs = self.drc_messages.clone();
            let mut proceed_anyway = false;
            let mut cancel_clicked = false;
            egui::Window::new("DRC issues detected")
                .open(&mut open)
                .collapsible(false)
                .resizable(true)
                .default_size(egui::vec2(520.0, 340.0))
                .show(&self.egui_ctx, |ui| {
                    ui.label(format!(
                        "There are {} error(s) and {} warning(s) in the Path Check (DRC).",
                        err_cnt, warn_cnt
                    ));
                    ui.label("Exporting G-code with these issues may result in unusable or unsafe toolpaths.");
                    ui.separator();
                    egui::ScrollArea::vertical().max_height(220.0).show(ui, |ui| {
                        if !has_geom {
                            ui.small("No geometry.");
                        } else if msgs.is_empty() {
                            ui.small("No issues found.");
                        } else {
                            for m in &msgs {
                                if m.starts_with("ERROR:") {
                                    ui.colored_label(egui::Color32::from_rgb(220, 64, 64), m);
                                } else if m.starts_with("WARN:") {
                                    ui.colored_label(egui::Color32::from_rgb(220, 180, 64), m);
                                } else {
                                    ui.label(m);
                                }
                            }
                        }
                    });
                    ui.separator();
                    ui.horizontal(|ui| {
                        if ui.button("Proceed anyway").clicked() { proceed_anyway = true; }
                        if ui.button("Cancel").clicked() { cancel_clicked = true; }
                    });
                });
            // Apply actions after the UI borrow ends
            if proceed_anyway {
                self.export_gcode_now();
                self.confirm_export_open = false;
            } else if cancel_clicked {
                self.confirm_export_open = false;
            } else {
                self.confirm_export_open = open;
            }
        }

        // Web-only: modal with generated G-code for copy/save
        #[cfg(target_arch = "wasm32")]
        if self.export_gcode_open {
            let mut open = self.export_gcode_open;
            egui::Window::new("Generated G-code")
                .open(&mut open)
                .default_size(egui::vec2(600.0, 400.0))
                .show(&self.egui_ctx, |ui| {
                    ui.label("Copy the text below and save as .gcode");
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        let editor = egui::TextEdit::multiline(&mut self.last_gcode_text)
                            .code_editor()
                            .desired_rows(20)
                            .lock_focus(true)
                            .desired_width(f32::INFINITY);
                        ui.add(editor);
                    });
                    if ui.button("Copy to clipboard").clicked() {
                        ui.output_mut(|o| o.copied_text = self.last_gcode_text.clone());
                    }
                });
            self.export_gcode_open = open;
        }

        // Web-only: modal with Path JSON
        #[cfg(target_arch = "wasm32")]
        if self.export_path_open {
            let mut open = self.export_path_open;
            egui::Window::new("Exported Path JSON")
                .open(&mut open)
                .default_size(egui::vec2(600.0, 400.0))
                .show(&self.egui_ctx, |ui| {
                    ui.label("Copy the JSON below and save as path.json");
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        let editor = egui::TextEdit::multiline(&mut self.last_path_json)
                            .code_editor()
                            .desired_rows(20)
                            .lock_focus(true)
                            .desired_width(f32::INFINITY);
                        ui.add(editor);
                    });
                    if ui.button("Copy to clipboard").clicked() {
                        ui.output_mut(|o| o.copied_text = self.last_path_json.clone());
                    }
                });
            self.export_path_open = open;
        }

        // Web-only: modal to import Path JSON
        #[cfg(target_arch = "wasm32")]
        if self.import_path_open {
            let mut open = self.import_path_open;
            egui::Window::new("Import Path JSON")
                .open(&mut open)
                .default_size(egui::vec2(600.0, 400.0))
                .show(&self.egui_ctx, |ui| {
                    ui.label("Paste JSON and click Load");
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        let editor = egui::TextEdit::multiline(&mut self.import_path_text)
                            .code_editor()
                            .desired_rows(20)
                            .lock_focus(true)
                            .desired_width(f32::INFINITY);
                        ui.add(editor);
                    });
                    if ui.button("Load").clicked() {
                        match FDMPath::from_json_str(&self.import_path_text) {
                            Ok(path) => {
                                let splines = path.generate_splines();
                                self.current_path = Some(path);
                                self.recompute_drc();
                                self.apply_splines(splines);
                                self.last_path_info = Some("Path loaded".to_string());
                                self.import_path_open = false;
                            }
                            Err(e) => {
                                self.last_path_info = Some(format!("Failed to parse: {}", e));
                            }
                        }
                    }
                });
            self.import_path_open = open;
        }
    }

    fn apply_splines(&mut self, splines: Vec<Spline>) {
        // Preserve user intent: if sliders were at extremes, keep them at new extremes
        let was_min_at_low = self.layer_min == 0;
        let was_max_at_high = self.layer_max == self.layer_max_available;

        self.renderer3d.upload_splines(&self.device, &splines);
        self.layer_max_available = splines.iter().map(|s| s.layer_index).max().unwrap_or(0);

        if was_min_at_low { self.layer_min = 0; }
        if was_max_at_high { self.layer_max = self.layer_max_available; }

        // Final clamping to ensure a valid range
        if self.layer_max > self.layer_max_available { self.layer_max = self.layer_max_available; }
        if self.layer_min > self.layer_max { self.layer_min = self.layer_max; }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn apply_gpu_splines(&mut self, gpu_splines: Vec<GpuSpline>, layer_max_available: u32) {
        // Preserve user intent: if sliders were at extremes, keep them at new extremes
        let was_min_at_low = self.layer_min == 0;
        let was_max_at_high = self.layer_max == self.layer_max_available;

        self.renderer3d.splines = gpu_splines;
        self.layer_max_available = layer_max_available;

        if was_min_at_low { self.layer_min = 0; }
        if was_max_at_high { self.layer_max = self.layer_max_available; }

        // Final clamping to ensure a valid range
        if self.layer_max > self.layer_max_available { self.layer_max = self.layer_max_available; }
        if self.layer_min > self.layer_max { self.layer_min = self.layer_max; }
    }

    fn start_job(&mut self) {
        let id = self.next_job_id;
        self.next_job_id = self.next_job_id.wrapping_add(1);
        self.active_job_id = Some(id);
        self.pending_change = false;
        self.regen_busy = true;

        // Snapshot inputs
        let generator = self.generator;
        let gyroid_opts = self.gyroid_opts.clone();
        let hollow_opts = self.hollow_opts.clone();
        let random_opts = self.random_opts.clone();
        let wavy_opts = self.wavy_opts.clone();
        let tx = self.regen_tx.clone();

        #[cfg(not(target_arch = "wasm32"))]
        {
            let flag = Arc::new(AtomicBool::new(false));
            self.cancel_flag = Some(flag.clone());
            let tx_upload = tx.clone();
            let device = self.device.clone();
            thread::spawn(move || {
                // 1) Generate geometry on background thread
                let (path, gen_options) = match generator {
                    GeneratorKind::Gyroid => {
                        (generate_gyroid_cube_with(&gyroid_opts), GeneratorOptions::Gyroid(gyroid_opts.clone()))
                    }
                    GeneratorKind::HollowCube => {
                        (generate_hollow_cube_with(&hollow_opts), GeneratorOptions::HollowCube(hollow_opts.clone()))
                    }
                    GeneratorKind::RandomLines => {
                        (generate_random_lines_cube_with(&random_opts), GeneratorOptions::RandomLines(random_opts.clone()))
                    }
                    GeneratorKind::WavyPoisson => {
                        (generate_wavy_poisson_cube_with(&wavy_opts), GeneratorOptions::WavyPoisson(wavy_opts.clone()))
                    }
                };
                let splines = path.generate_splines();
                if flag.load(Ordering::Relaxed) { return; }

                // 2) Convert to GPU buffers off the main thread
                //    Build per-spline instance buffers. Keep memory traffic off the UI thread.
                let mut gpu_splines: Vec<GpuSpline> = Vec::with_capacity(splines.len());
                let mut layer_max_available = 0u32;
                for s in &splines {
                    layer_max_available = layer_max_available.max(s.layer_index);
                    if s.points.len() < 2 { continue; }
                    let mut instances: Vec<SegmentInstance> = Vec::with_capacity(s.points.len());
                    // segments
                    for i in 0..(s.points.len() - 1) {
                        let p0 = s.points[i];
                        let p1 = s.points[i + 1];
                        instances.push(SegmentInstance { p0: p0.to_array(), p1: p1.to_array(), radius: s.radius, color: [0.1, 0.8, 1.0] });
                    }
                    // Optional loop closure for near-circular paths
                    if (s.points[0] - *s.points.last().unwrap()).length() < s.radius * 10.0 {
                        let p0 = *s.points.last().unwrap();
                        let p1 = s.points[0];
                        instances.push(SegmentInstance { p0: p0.to_array(), p1: p1.to_array(), radius: s.radius, color: [0.1, 0.8, 1.0] });
                    }
                    if instances.is_empty() { continue; }
                    if flag.load(Ordering::Relaxed) { return; }

                    let instance_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("instances"),
                        contents: bytemuck::cast_slice(&instances),
                        usage: wgpu::BufferUsages::VERTEX,
                    });
                    gpu_splines.push(GpuSpline { instance_buffer, instance_count: instances.len() as u32, layer_index: s.layer_index });
                }

                if flag.load(Ordering::Relaxed) { return; }
                let _ = tx_upload.send(RegenResult { id, path, gen_options, gpu_splines, layer_max_available });
            });
        }

        #[cfg(target_arch = "wasm32")]
        {
            // Synchronous fallback on web: send CPU splines, upload on main thread
            let (path, gen_options) = match generator {
                GeneratorKind::Gyroid => (generate_gyroid_cube_with(&gyroid_opts), GeneratorOptions::Gyroid(gyroid_opts.clone())),
                GeneratorKind::HollowCube => (generate_hollow_cube_with(&hollow_opts), GeneratorOptions::HollowCube(hollow_opts.clone())),
                GeneratorKind::RandomLines => (generate_random_lines_cube_with(&random_opts), GeneratorOptions::RandomLines(random_opts.clone())),
                GeneratorKind::WavyPoisson => (generate_wavy_poisson_cube_with(&wavy_opts), GeneratorOptions::WavyPoisson(wavy_opts.clone())),
            };
            let splines = path.generate_splines();
            let _ = tx.send(RegenResult { id, path, gen_options, splines });
        }
    }

    fn cancel_job(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(flag) = &self.cancel_flag { flag.store(true, Ordering::Relaxed); }
        self.active_job_id = None;
        self.regen_busy = false;
        self.pending_change = false;
    }

    fn regenerate_and_upload(&mut self) {
        // Legacy synchronous path (avoid using in normal flow)
        let (path, gen_options) = match self.generator {
            GeneratorKind::Gyroid => (generate_gyroid_cube_with(&self.gyroid_opts), GeneratorOptions::Gyroid(self.gyroid_opts.clone())),
            GeneratorKind::HollowCube => (generate_hollow_cube_with(&self.hollow_opts), GeneratorOptions::HollowCube(self.hollow_opts.clone())),
            GeneratorKind::RandomLines => (generate_random_lines_cube_with(&self.random_opts), GeneratorOptions::RandomLines(self.random_opts.clone())),
            GeneratorKind::WavyPoisson => (generate_wavy_poisson_cube_with(&self.wavy_opts), GeneratorOptions::WavyPoisson(self.wavy_opts.clone())),
        };
        let splines = path.generate_splines();
        self.current_path = Some(path);
        self.current_gen_options = Some(gen_options);
        self.recompute_drc();
        self.apply_splines(splines);
    }

    fn draw_axis_compass(&self) {
        // Painter on the foreground layer so it appears above other widgets
        let painter = self
            .egui_ctx
            .layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("axis_compass")));

        let screen = self.egui_ctx.screen_rect();
        let margin = 10.0f32;
        let size = 80.0f32; // box size for the compass
        let radius = 26.0f32; // arrow length

        // Center position in pixels (bottom-right corner area)
        let center = egui::pos2(screen.right() - margin - 0.5 * size, screen.bottom() - margin - 0.5 * size);

        // Background circle for readability
        let bg_color = egui::Color32::from_rgba_unmultiplied(0, 0, 0, 64);
        painter.circle_filled(center, 0.6 * size, bg_color);

        // Compute camera basis from yaw/pitch with Z-up (match Camera::view_matrix)
        let forward = Vec3::new(
            self.camera.yaw.cos() * self.camera.pitch.cos(), // x
            self.camera.yaw.sin() * self.camera.pitch.cos(), // y
            self.camera.pitch.sin(),                         // z
        )
        .normalize();

        // Derive a right-handed basis consistent with look_at_rh (R = F x Up) using Up=Z
        let mut right = forward.cross(Vec3::Z);
        if right.length() < 1e-4 {
            // Fallback if forward ~ parallel to Z
            right = forward.cross(Vec3::X);
        }
        right = right.normalize();
        let up = right.cross(forward).normalize();

        // Helper to draw a single axis given its world direction and style
        let mut draw_axis = |w: Vec3, color: egui::Color32, label: &str| {
            // Components of the world axis in the camera basis
            let x_cam = w.dot(right);
            let y_cam = w.dot(up);
            let z_cam = w.dot(forward);

            // Toward camera if axis points roughly opposite to camera forward
            let toward = w.dot(-forward) > 0.0;

            // 2D vector in screen space (y down in egui)
            let v2 = egui::Vec2::new(x_cam, -y_cam);
            let len = v2.length();

            // Scale line length by the true projected magnitude (no normalization),
            // so it shrinks when the axis points toward the camera.
            let tip = center + if len > 1e-6 { v2 * radius } else { egui::Vec2::new(radius, 0.0) };
            let base = center;

            // Visual cues: thicker and more opaque when pointing toward camera
            let thickness = if toward { 3.0 } else { 2.0 };
            let alpha = if toward { 255 } else { 170 };
            let color = egui::Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), alpha);

            painter.line_segment([base, tip], egui::Stroke::new(thickness, color));

            // Arrowhead orientation needs a unit direction; compute safely
            let dir2 = if len > 1e-6 { v2 / len } else { egui::Vec2::new(1.0, 0.0) };
            let ortho = egui::Vec2::new(-dir2.y, dir2.x);
            let ah = 6.0;
            painter.line_segment([tip, tip - dir2 * ah + ortho * (0.6 * ah)], egui::Stroke::new(thickness, color));
            painter.line_segment([tip, tip - dir2 * ah - ortho * (0.6 * ah)], egui::Stroke::new(thickness, color));

            // Label near the tip, offset along the arrow direction
            painter.text(
                tip + dir2 * 6.0,
                egui::Align2::LEFT_CENTER,
                label,
                egui::FontId::proportional(11.0),
                color,
            );
            let _ = z_cam; // keep for potential future styling based on depth
        };

        draw_axis(Vec3::X, egui::Color32::from_rgb(220, 64, 64), "X");
        draw_axis(Vec3::Y, egui::Color32::from_rgb(64, 200, 64), "Y");
        draw_axis(Vec3::Z, egui::Color32::from_rgb(64, 128, 240), "Z");
    }

    fn frame(&mut self, start_time: Instant) -> Result<()> {
        #[cfg(target_arch = "wasm32")]
        {
            self.dbg_redraw = self.dbg_redraw.saturating_add(1);
        }
        // Begin egui frame
        let raw_input = self.egui_winit.take_egui_input(&self.window);
        self.egui_ctx.begin_frame(raw_input);
        self.ui();
        // Drain background generation results non-blocking
        while let Ok(msg) = self.regen_rx.try_recv() {
            if let Some(active_id) = self.active_job_id {
                println!("Received regen result for job {}", active_id);
                if msg.id == active_id {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        let path = msg.path;
                        // Recentering: pivot camera around scene bounds center when new geometry arrives
                        if let Some(center) = path.center_mm() { self.camera.target = center; }
                        self.current_path = Some(path);
                        self.current_gen_options = Some(msg.gen_options);
                        self.recompute_drc();
                        self.apply_gpu_splines(msg.gpu_splines, msg.layer_max_available);
                    }
                    #[cfg(target_arch = "wasm32")]
                    {
                        let path = msg.path;
                        if let Some(center) = path.center_mm() { self.camera.target = center; }
                        self.current_path = Some(path);
                        self.current_gen_options = Some(msg.gen_options);
                        self.recompute_drc();
                        self.apply_splines(msg.splines);
                    }
                    self.active_job_id = None;
                    self.regen_busy = false;
                    // Do NOT clear pending_change here; if parameters changed during the job
                    // and auto_regen is enabled, we'll kick a fresh job below.
                    #[cfg(not(target_arch = "wasm32"))]
                    { self.cancel_flag = None; }
                } else {
                    // Stale result, drop
                }
            }
        }
        // If auto-regeneration is enabled and a change was queued while a job was
        // running, start a fresh job now that we're idle.
        if self.auto_regen && self.pending_change && !self.regen_busy {
            self.start_job();
        }
        let full_output = self.egui_ctx.end_frame();
        let paint_jobs = self.egui_ctx.tessellate(full_output.shapes, self.egui_ctx.pixels_per_point());

        // Upload camera
        let view = self.camera.view_matrix();
        let proj = self.camera.proj_matrix();
        let view_proj = proj * view;
        // Match Camera::view_matrix Z-up convention
        let dir = Vec3::new(
            self.camera.yaw.cos() * self.camera.pitch.cos(), // x
            self.camera.yaw.sin() * self.camera.pitch.cos(), // y
            self.camera.pitch.sin(),                         // z
        );
        let eye = self.camera.target - dir * self.camera.distance;
        self.renderer3d.update_camera(&self.queue, view_proj, eye);

        // Egui textures
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: self.egui_ctx.pixels_per_point(),
        };
        let output = match self.surface.get_current_texture() {
            Ok(tex) => tex,
            Err(err) => {
                match err {
                    wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated => {
                        // Reconfigure the surface if lost or outdated
                        self.surface.configure(&self.device, &self.config);
                        return Ok(());
                    }
                    wgpu::SurfaceError::Other => {
                        // Unknown error; skip this frame
                        return Ok(());
                    }
                    wgpu::SurfaceError::OutOfMemory => {
                        // Fatal; on web we can't recover. Log and return.
                        #[cfg(target_arch = "wasm32")]
                        {
                            web_sys::console::error_1(&"Surface OutOfMemory".into());
                        }
                        return Ok(());
                    }
                    wgpu::SurfaceError::Timeout => {
                        // Just try again next frame
                        return Ok(());
                    }
                }
            }
        };
        let view = output.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("encoder") });
        for (id, image) in &full_output.textures_delta.set {
            self.egui_renderer.update_texture(&self.device, &self.queue, *id, image);
        }
        self.egui_renderer.update_buffers(&self.device, &self.queue, &mut encoder, &paint_jobs, &screen_desc);

        // 3D pass
        self.renderer3d.render(&mut encoder, &view, self.halos_enabled, self.layer_min, self.layer_max);

        // egui pass
        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui_render"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            // egui-wgpu currently expects a 'static render pass. Coerce safely within this scope.
            let mut rpass_static: wgpu::RenderPass<'static> = unsafe { std::mem::transmute(rpass) };
            self.egui_renderer.render(&mut rpass_static, &paint_jobs, &screen_desc);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        output.present();

        // Handle egui output
        self.egui_winit.handle_platform_output(&self.window, full_output.platform_output);
        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }

        #[cfg(target_arch = "wasm32")]
        {
            self.dbg_log_if_needed();
        }

        // Request redraw continuously (simple animation loop)
        // On web, avoid double-pumping redraws; rely on AboutToWait loop.
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.window.request_redraw();
        }

        Ok(())
    }
}

// end WGSL helper removal

async fn run_async() -> Result<()> {
    // Initialize logger/panic hooks on web
    #[cfg(target_arch = "wasm32")]
    console_error_panic_hook::set_once();

    let event_loop = EventLoop::new().unwrap();
    let mut app = App::new(&event_loop).await?;
    let start_time = Instant::now();
    // Kick a first draw so the canvas paints once without entering a tight loop on web
    app.window.request_redraw();

    event_loop.run(move |event, elwt| {
        match event {
            Event::WindowEvent { event, window_id } if window_id == app.window.id() => {
                // First give input to egui
                if !app.egui_winit.on_window_event(&app.window, &event).consumed {
                    // If egui didn't consume it, handle for 3D camera
                    let _ = app.input(&event);
                }
                match &event {
                    WindowEvent::CloseRequested => elwt.exit(),
                    WindowEvent::RedrawRequested => {
                        if let Err(e) = app.frame(start_time) {
                            eprintln!("frame error: {e:?}");
                        }
                    }
                    _ => {}
                }
            }
            Event::AboutToWait => {
                // Configure control flow per platform to avoid busy loops on web.
                #[cfg(target_arch = "wasm32")]
                {
                    // Use Wait on web so winit ties wakeups to requestAnimationFrame and input.
                    elwt.set_control_flow(ControlFlow::Wait);
                    // Drive one frame per RAF tick. This ensures redraw happens at display rate
                    // without spinning the event loop and starving the browser.
                    app.window.request_redraw();
                    app.dbg_about_to_wait = app.dbg_about_to_wait.saturating_add(1);
                    app.dbg_log_if_needed();
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    // Continuously redraw on native platforms.
                    elwt.set_control_flow(ControlFlow::Poll);
                    app.window.request_redraw();
                }
            }
            _ => {}
        }
    })?;

    Ok(())
}

// Separate entry points for native and wasm to avoid duplicate `main` symbol on wasm
#[cfg(not(target_arch = "wasm32"))]
pub fn main() {
    if let Err(e) = pollster::block_on(run_async()) {
        eprintln!("error: {e:?}");
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(start)]
pub fn wasm_start() {
    wasm_bindgen_futures::spawn_local(async move {
        if let Err(e) = run_async().await {
            web_sys::console::error_1(&format!("error: {e:?}").into());
        }
    });
}
