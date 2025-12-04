#![cfg_attr(target_arch = "wasm32", no_main)]

use web_time::Instant;
use std::borrow::Cow;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use egui::{Context as EguiContext};
use wgpu::{self, util::DeviceExt};
use egui_wgpu::Renderer as EguiRenderer;
use egui_winit::State as EguiWinitState;
use glam::{Mat4, Vec2, Vec3};
use egui_winit::winit as winit;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, Event, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::EventLoop;
use winit::event_loop::ControlFlow;
use std::sync::Arc;
use winit::window::Window;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;
#[cfg(target_arch = "wasm32")]
use winit::platform::web::{WindowExtWebSys, WindowAttributesExtWebSys};

// Reuse shared types and shader from the library crate to avoid duplication
use gcode_mesh::{Camera, Spline, SHADER_WGSL};
use gcode_mesh::FDMPath;

// Note: The renderer and app logic live in this binary; math/data and shader live in the lib.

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
}

struct App {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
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

    #[cfg(target_arch = "wasm32")]
    dbg_last_log: Instant,
    #[cfg(target_arch = "wasm32")]
    dbg_about_to_wait: u32,
    #[cfg(target_arch = "wasm32")]
    dbg_redraw: u32,
    #[cfg(target_arch = "wasm32")]
    dbg_input: u32,
}

impl App {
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

        // Build layered FDM-style demo geometry: hollow cube
        let side = 1.0;
        let layer_height = 0.05;
        let line_radius = 0.006;
        let density = 2.0;    // try 1.5–3.0 to tune appearance
        let iso_level = 0.0;

        let path = FDMPath::generate_gyroid_cube(
            side,
            layer_height,
            line_radius,
            density,
            iso_level,
        );
        let splines = path.generate_splines();
        renderer3d.upload_splines(&device, &splines);
        let layer_max_available = splines.iter().map(|s| s.layer_index).max().unwrap_or(0);

        let camera = Camera {
            target: Vec3::ZERO,
            distance: 3.0,
            yaw: 0.6,
            pitch: 0.4,
            aspect: size.width as f32 / size.height as f32,
            fov_y: 45f32.to_radians(),
            znear: 0.01,
            zfar: 100.0,
        };

        Ok(Self {
            window,
            surface,
            device,
            queue,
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
            #[cfg(target_arch = "wasm32")]
            dbg_last_log: Instant::now(),
            #[cfg(target_arch = "wasm32")]
            dbg_about_to_wait: 0,
            #[cfg(target_arch = "wasm32")]
            dbg_redraw: 0,
            #[cfg(target_arch = "wasm32")]
            dbg_input: 0,
        })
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
                self.camera.distance = (self.camera.distance * (1.0 - scroll * 0.1)).clamp(0.5, 50.0);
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
        egui::TopBottomPanel::top("top").show(&self.egui_ctx, |ui| {
            ui.heading("gcode-mesh: 3D Spline Demo");
        });
        egui::SidePanel::left("left").show(&self.egui_ctx, |ui| {
            ui.label("Camera");
            ui.add(egui::Slider::new(&mut self.camera.distance, 0.5..=50.0).text("distance"));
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
            ui.label("Layers");
            // Ensure range is valid when max available changed externally
            if self.layer_max > self.layer_max_available { self.layer_max = self.layer_max_available; }
            if self.layer_min > self.layer_max { self.layer_min = self.layer_max; }
            ui.add(egui::Slider::new(&mut self.layer_min, 0..=self.layer_max_available).text("min layer"));
            ui.add(egui::Slider::new(&mut self.layer_max, 0..=self.layer_max_available).text("max layer"));
            if self.layer_min > self.layer_max { std::mem::swap(&mut self.layer_min, &mut self.layer_max); }
        });

        // Overlay: axis compass in the bottom-left corner
        self.draw_axis_compass();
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

        // Center position in pixels (bottom-left corner area)
        let center = egui::pos2(screen.left() + margin + 0.5 * size, screen.bottom() - margin - 0.5 * size);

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
