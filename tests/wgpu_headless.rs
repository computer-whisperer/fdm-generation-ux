use std::borrow::Cow;

// Use the library exports for data-only pieces
use gcode_mesh::{Camera, Spline, SHADER_WGSL};

#[test]
fn shader_compiles_headless_and_pipeline_links() {
    // Create instance/adapter/device without a surface
    let (device, _queue) = pollster::block_on(async {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .expect("No adapter available");

        adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                label: Some("test_device"),
                memory_hints: wgpu::MemoryHints::Performance,
                experimental_features: Default::default(),
                trace: wgpu::Trace::default(),
            })
            .await
            .expect("request_device failed")
    });

    // Create shader module
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("test_shader"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(SHADER_WGSL)),
    });

    // Bind group layout for Camera + Shading uniforms
    let camera_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("camera_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    // Camera uniform is 80 bytes (mat4x4 + vec3 + padding)
                    min_binding_size: wgpu::BufferSize::new(80),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    // Shading uniform is 64 bytes per WGSL struct layout
                    min_binding_size: wgpu::BufferSize::new(64),
                },
                count: None,
            },
        ],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pipeline_layout"),
        bind_group_layouts: &[&camera_bgl],
        push_constant_ranges: &[],
    });

    // Vertex buffer layouts matching the shader interface
    const QUAD_VERTEX_STRIDE: u64 = 8; // vec2<f32>
    const INSTANCE_STRIDE: u64 = 40; // p0(vec3) + p1(vec3) + radius(f32) + color(vec3)

    let vertex_buffers = [
        wgpu::VertexBufferLayout {
            array_stride: QUAD_VERTEX_STRIDE,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x2],
        },
        wgpu::VertexBufferLayout {
            array_stride: INSTANCE_STRIDE,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![1 => Float32x3, 2 => Float32x3, 3 => Float32, 4 => Float32x3],
        },
    ];

    // Create a minimal render pipeline; color target can be any valid format
    let color_format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let _pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("test_pipeline"),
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
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });

    // Create actual uniform buffers matching the declared minimum sizes and build a bind group.
    // This will fail validation if sizes don't match the shader's expectation.
    let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test_camera_buffer"),
        size: 80,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });
    let shading_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test_shading_buffer"),
        size: 64,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });

    let _camera_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("test_camera_bg"),
        layout: &camera_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: camera_buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: shading_buffer.as_entire_binding() },
        ],
    });
}

#[test]
fn render_pass_2d_color_attachment_without_depth_slice() {
    // Create instance/adapter/device without a surface
    let (device, queue) = pollster::block_on(async {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .expect("No adapter available");

        adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                label: Some("test_device"),
                memory_hints: wgpu::MemoryHints::Performance,
                experimental_features: Default::default(),
                trace: wgpu::Trace::default(),
            })
            .await
            .expect("request_device failed")
    });

    // Create a simple 2D color attachment texture and view
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test_color_tex"),
        size: wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());

    // Begin a render pass where the color attachment is 2D: depth_slice must be None
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("test_encoder") });
    {
        let _rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("test_rp_2d"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
    }
    let cmd = encoder.finish();
    queue.submit(std::iter::once(cmd));
}

#[test]
fn spline_circle_properties() {
    let center = glam::Vec3::ZERO;
    let normal = glam::Vec3::Y;
    let radius = 2.0;
    let segments = 64;
    let tube_radius = 0.1;
    let s = Spline::circle(center, normal, radius, segments, tube_radius);
    assert_eq!(s.points.len(), segments);
    assert!((s.radius - tube_radius).abs() < 1e-6);

    // Check points lie on plane with given normal and are near the expected radius
    let tangent = glam::Vec3::X; // arbitrary reference in plane
    for p in &s.points {
        // Dot with normal should be ~0 offset from center
        let v = *p - center;
        assert!(v.dot(normal).abs() < 1e-3);
        let r = v.length();
        assert!((r - radius).abs() < 1e-2, "radius mismatch: {} vs {}", r, radius);
    }
}

#[test]
fn camera_matrices_are_finite() {
    let cam = Camera {
        target: glam::Vec3::ZERO,
        distance: 3.0,
        yaw: 0.6,
        pitch: 0.4,
        aspect: 16.0 / 9.0,
        fov_y: 45f32.to_radians(),
        znear: 0.01,
        zfar: 100.0,
    };
    let view = cam.view_matrix();
    let proj = cam.proj_matrix();
    let vp = cam.view_proj();
    for m in [view, proj, vp] {
        for f in m.to_cols_array() { assert!(f.is_finite()); }
    }
}
