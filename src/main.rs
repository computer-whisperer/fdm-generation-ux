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

// WGSL shader code
const SHADER_WGSL: &str = r#"
struct Camera {
    view_proj: mat4x4<f32>,
    eye: vec3<f32>,
    _pad0: f32,
};

@group(0) @binding(0) var<uniform> u_camera: Camera;

struct VsIn {
    @location(0) corner: vec2<f32>,     // from quad vertex [-1,1]
    @location(1) position: vec3<f32>,   // instance
    @location(2) radius: f32,           // instance
    @location(3) color: vec3<f32>,      // instance
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    // Build camera-facing basis (approx) using world up.
    let to_eye = normalize(u_camera.eye - in.position);
    var up = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(dot(up, to_eye)) > 0.99) { up = vec3<f32>(0.0, 0.0, 1.0); }
    let right = normalize(cross(up, to_eye));
    let true_up = normalize(cross(to_eye, right));

    let half_size = in.radius;
    let world_pos = in.position + right * (in.corner.x * half_size) + true_up * (in.corner.y * half_size);
    var out: VsOut;
    out.pos = u_camera.view_proj * vec4<f32>(world_pos, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}
"#;

// Simple spline representation: list of 3D points with a radius.
#[derive(Clone, Debug)]
struct Spline {
    points: Vec<Vec3>,
    radius: f32,
}

impl Spline {
    fn circle(center: Vec3, normal: Vec3, radius: f32, segments: usize, tube_radius: f32) -> Self {
        // Build an orthonormal basis around normal
        let n = normal.normalize();
        let tangent = if n.x.abs() < 0.9 { n.cross(Vec3::X).normalize() } else { n.cross(Vec3::Y).normalize() };
        let bitangent = n.cross(tangent);
        let mut points = Vec::with_capacity(segments);
        for i in 0..segments {
            let t = i as f32 / segments as f32 * std::f32::consts::TAU;
            let p = center + radius * (t.cos() * tangent + t.sin() * bitangent);
            points.push(p);
        }
        Spline { points, radius: tube_radius }
    }
}

// Orbit camera
struct Camera {
    target: Vec3,
    distance: f32,
    yaw: f32,
    pitch: f32,
    aspect: f32,
    fov_y: f32,
    znear: f32,
    zfar: f32,
}

impl Camera {
    fn view_matrix(&self) -> Mat4 {
        let dir = Vec3::new(
            self.yaw.cos() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.sin() * self.pitch.cos(),
        );
        let eye = self.target - dir * self.distance;
        Mat4::look_at_rh(eye, self.target, Vec3::Y)
    }

    fn proj_matrix(&self) -> Mat4 {
        Mat4::perspective_rh_gl(self.fov_y, self.aspect, self.znear, self.zfar)
    }

    fn view_proj(&self) -> Mat4 {
        self.proj_matrix() * self.view_matrix()
    }
}

// Vertex for the unit quad used for billboarding tubes (4 corners)
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct QuadVertex {
    corner: [f32; 2], // -1..1 in screen-facing quad space
}

// Instance per spline point
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct PointInstance {
    position: [f32; 3],
    radius: f32,
    color: [f32; 3],
    _pad: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    eye: [f32; 3],
    _pad0: f32,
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
}

struct Renderer3D {
    quad_vb: wgpu::Buffer,
    quad_ib: wgpu::Buffer,
    quad_index_count: u32,

    camera_buffer: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,
    pipeline: wgpu::RenderPipeline,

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

        let camera_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera_bg"),
            layout: &camera_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: camera_buffer.as_entire_binding() }],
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
                array_stride: std::mem::size_of::<PointInstance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &wgpu::vertex_attr_array![1 => Float32x3, 2 => Float32, 3 => Float32x3],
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
            primitive: wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Back), ..Default::default() },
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

        Self {
            quad_vb,
            quad_ib,
            quad_index_count: quad_indices.len() as u32,
            camera_buffer,
            camera_bind_group,
            pipeline,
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
            let mut instances = Vec::with_capacity(s.points.len());
            for p in &s.points {
                instances.push(PointInstance { position: p.to_array(), radius: s.radius, color: [0.1, 0.8, 1.0], _pad: 0.0 });
            }
            let instance_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("instances"),
                contents: bytemuck::cast_slice(&instances),
                usage: wgpu::BufferUsages::VERTEX,
            });
            self.splines.push(GpuSpline { instance_buffer, instance_count: instances.len() as u32 });
        }
    }

    fn update_camera(&self, queue: &wgpu::Queue, view_proj: Mat4, eye: Vec3) {
        let cam_u = CameraUniform { view_proj: view_proj.to_cols_array_2d(), eye: eye.to_array(), _pad0: 0.0 };
        queue.write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&cam_u));
    }

    fn render(&self, encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView) {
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
        rp.set_pipeline(&self.pipeline);
        rp.set_bind_group(0, &self.camera_bind_group, &[]);
        rp.set_vertex_buffer(0, self.quad_vb.slice(..));
        rp.set_index_buffer(self.quad_ib.slice(..), wgpu::IndexFormat::Uint16);
        for s in &self.splines {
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

        // Build a sample spline (circle)
        let spline = Spline::circle(Vec3::new(0.0, 0.0, 0.0), Vec3::Y, 1.0, 256, 0.02);
        renderer3d.upload_splines(&device, &[spline]);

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
                        self.camera.yaw -= delta.x * 0.005;
                        self.camera.pitch = (self.camera.pitch - delta.y * 0.005).clamp(-1.54, 1.54);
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
        });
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
        let dir = Vec3::new(
            self.camera.yaw.cos() * self.camera.pitch.cos(),
            self.camera.pitch.sin(),
            self.camera.yaw.sin() * self.camera.pitch.cos(),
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
        self.renderer3d.render(&mut encoder, &view);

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
