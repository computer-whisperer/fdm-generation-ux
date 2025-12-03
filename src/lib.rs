use glam::{Mat4, Vec3};

// Public WGSL used by the renderer. Tests can validate it headlessly.
pub const SHADER_WGSL: &str = r#"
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
pub struct Spline {
    pub points: Vec<Vec3>,
    pub radius: f32,
}

impl Spline {
    pub fn circle(center: Vec3, normal: Vec3, radius: f32, segments: usize, tube_radius: f32) -> Self {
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

// Orbit camera (math helpers only, UI/IO lives in the bin)
pub struct Camera {
    pub target: Vec3,
    pub distance: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub aspect: f32,
    pub fov_y: f32,
    pub znear: f32,
    pub zfar: f32,
}

impl Camera {
    pub fn view_matrix(&self) -> Mat4 {
        let dir = Vec3::new(
            self.yaw.cos() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.sin() * self.pitch.cos(),
        );
        let eye = self.target - dir * self.distance;
        Mat4::look_at_rh(eye, self.target, Vec3::Y)
    }

    pub fn proj_matrix(&self) -> Mat4 {
        Mat4::perspective_rh_gl(self.fov_y, self.aspect, self.znear, self.zfar)
    }

    pub fn view_proj(&self) -> Mat4 { self.proj_matrix() * self.view_matrix() }
}
