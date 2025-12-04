use glam::{Mat4, Vec3};

// Public WGSL used by the renderer. Tests can validate it headlessly.
pub const SHADER_WGSL: &str = r#"
struct Camera {
    view_proj: mat4x4<f32>,
    eye: vec3<f32>,
    _pad0: f32,
};

@group(0) @binding(0) var<uniform> u_camera: Camera;

// Shading controls (light, edges, AA, orientation tint, halo)
struct Shading {
    light_dir: vec3<f32>,
    ambient: f32,
    edge_boost: f32,
    edge_power: f32,
    orient_strength: f32,
    aa_scale: f32,
    // Halo controls. When halo_scale > 1.0 the pass is considered a halo pass
    // and the shader renders with enlarged radius and halo color/opacity.
    halo_scale: f32,
    halo_opacity: f32,
    _pad0: f32,
    halo_color: vec4<f32>,
};
@group(0) @binding(1) var<uniform> u_shading: Shading;

// Thick line segment impostor (capsule) rendered from a unit quad per instance.
// Instance attributes describe a segment [p0,p1] in world space and a world-space radius.
struct VsIn {
    @location(0) corner: vec2<f32>,     // from quad vertex in [-1,1]^2 (x=thickness axis, y=segment axis)
    @location(1) p0: vec3<f32>,         // instance
    @location(2) p1: vec3<f32>,         // instance
    @location(3) radius: f32,           // instance (world units)
    @location(4) color: vec3<f32>,      // instance
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) v_local: vec2<f32>,    // (t, s) = (perp, along) in world units
    @location(2) @interpolate(flat) half_len: f32,
    @location(3) @interpolate(flat) radius: f32,
    @location(4) @interpolate(flat) axis: vec3<f32>,
    @location(5) @interpolate(flat) right: vec3<f32>,
    @location(6) world_pos: vec3<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let center = 0.5 * (in.p0 + in.p1);
    var axis = in.p1 - in.p0;
    let seg_len = max(length(axis), 1e-6);
    axis = axis / seg_len; // normalize

    // Camera-facing right vector for billboard thickness
    let to_eye = normalize(u_camera.eye - center);
    var right = cross(axis, to_eye);
    let rl = length(right);
    // Fallback when view is parallel to axis
    if (rl < 1e-4) {
        // Prefer Z-up for fallback in a Z-up world; then try X
        right = normalize(cross(axis, vec3<f32>(0.0, 0.0, 1.0)));
        if (length(right) < 1e-4) {
            right = normalize(cross(axis, vec3<f32>(1.0, 0.0, 0.0)));
        }
    } else {
        right = right / rl;
    }

    let half_len = 0.5 * seg_len;
    // Local coordinates in segment frame
    // For halo pass, enlarge radius by halo_scale; main pass sets halo_scale = 1.0
    let r = in.radius * max(u_shading.halo_scale, 1.0);
    let t = in.corner.x * r;              // perpendicular (thickness)
    let s = in.corner.y * half_len;      // along segment

    let world_pos = center + right * t + axis * s;

    var out: VsOut;
    out.pos = u_camera.view_proj * vec4<f32>(world_pos, 1.0);
    out.color = in.color;
    out.v_local = vec2<f32>(t, s);
    out.half_len = half_len;
    out.radius = r;
    out.axis = axis;
    out.right = right;
    out.world_pos = world_pos;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Capsule SDF in the (t,s) 2D space where s is along the segment and t is perpendicular.
    let q = vec2<f32>(abs(in.v_local.y) - in.half_len, in.v_local.x);
    let outside = length(max(q, vec2<f32>(0.0, 0.0)));
    // Distance from edge (negative inside)
    let dist = outside - in.radius;
    // Analytical AA using screen-space derivatives
    let fw = fwidth(dist) + 1e-6;
    let coverage = clamp(0.5 - dist / (fw * max(u_shading.aa_scale, 1e-3)), 0.0, 1.0);
    if (coverage <= 0.0) { discard; }

    // Orientation tint (optional, blends with base color)
    let dir = normalize(in.axis);
    let triad = normalize(max(abs(dir), vec3<f32>(1e-3)));
    let orient = triad / max(triad.x + triad.y + triad.z, 1e-3);
    let base = mix(in.color, orient, clamp(u_shading.orient_strength, 0.0, 1.0));

    // Fake cylinder normal for simple hemispheric lighting
    let u = clamp(in.v_local.x / max(in.radius, 1e-6), -1.0, 1.0);
    let binormal = normalize(cross(in.axis, in.right));
    let n = normalize(in.right * u + binormal * sqrt(max(0.0, 1.0 - u*u)));
    let l = normalize(u_shading.light_dir);
    let lambert = max(dot(n, l), 0.0);
    let shade = mix(u_shading.ambient, 1.0, lambert);
    var rgb = base * shade;
    var alpha = coverage;

    // Silhouette/edge boost based on view alignment (main pass only)
    let to_eye = normalize(u_camera.eye - in.world_pos);
    let sil = pow(1.0 - abs(dot(dir, to_eye)), u_shading.edge_power);
    rgb *= mix(1.0, 1.0 + u_shading.edge_boost, clamp(sil, 0.0, 1.0));

    // Halo override: if halo_scale > 1 -> use halo color/opacity and skip boosts/lighting
    if (u_shading.halo_scale > 1.01) {
        rgb = u_shading.halo_color.xyz;
        alpha = coverage * clamp(u_shading.halo_opacity, 0.0, 1.0);
    }

    return vec4<f32>(rgb, alpha);
}
"#;

// Simple spline representation: list of 3D points with a radius.
#[derive(Clone, Debug)]
pub struct Spline {
    pub points: Vec<Vec3>,
    pub radius: f32,
    // Metadata: which FDM layer this spline belongs to (0-based)
    pub layer_index: u32,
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
        Spline { points, radius: tube_radius, layer_index: 0 }
    }
}

// ----- FDM-style layered path data -----

#[derive(Clone, Debug)]
pub struct Polyline {
    pub points: Vec<Vec3>,
    pub radius: f32,
}

#[derive(Clone, Debug)]
pub struct FDMLayer {
    pub z: f32,
    pub polylines: Vec<Polyline>,
}

#[derive(Clone, Debug, Default)]
pub struct FDMPath {
    pub layers: Vec<FDMLayer>,
}

impl FDMPath {
    pub fn generate_splines(&self) -> Vec<Spline> {
        let mut out = Vec::new();
        for (li, layer) in self.layers.iter().enumerate() {
            for pl in &layer.polylines {
                out.push(Spline { points: pl.points.clone(), radius: pl.radius, layer_index: li as u32 });
            }
        }
        out
    }

    /// Build a simple hollow cube demo:
    /// - Bottom layer: dense parallel lines (solid infill)
    /// - Inner layers: single square perimeters (hollow walls)
    /// - Top layer: dense parallel lines (solid infill, orthogonal direction)
    pub fn generate_cube() -> Self {
        // Cube parameters (world units)
        let side: f32 = 1.0;
        let half: f32 = 0.5 * side;
        let min_xy = -half;
        let max_xy = half;

        let layer_height: f32 = 0.05;
        let total_height: f32 = side;
        let num_layers: usize = (total_height / layer_height).round().max(2.0) as usize;

        // Rendered tube radius for toolpath lines
        let line_radius: f32 = 0.006;
        // Infill spacing (slightly overlapping vs. visual thickness)
        let spacing: f32 = 2.5 * line_radius;
        let edge_margin: f32 = 1.5 * line_radius; // keep a tiny margin from the outer boundary

        let mut layers = Vec::with_capacity(num_layers);

        // Bottom layer: solid infill with lines along Y (sweeping X)
        let z0 = 0.0f32;
        let mut bottom = FDMLayer { z: z0, polylines: Vec::new() };
        let mut x = min_xy + edge_margin;
        while x <= max_xy - edge_margin + 1e-6 {
            bottom.polylines.push(Polyline {
                points: vec![Vec3::new(x, min_xy + edge_margin, z0), Vec3::new(x, max_xy - edge_margin, z0)],
                radius: line_radius,
            });
            x += spacing;
        }
        layers.push(bottom);

        // Inner layers: square perimeters (one loop per layer)
        for li in 1..(num_layers.saturating_sub(1)) {
            let z = li as f32 * layer_height;
            let mut layer = FDMLayer { z, polylines: Vec::new() };

            let v0 = Vec3::new(min_xy, min_xy, z);
            let v1 = Vec3::new(max_xy, min_xy, z);
            let v2 = Vec3::new(max_xy, max_xy, z);
            let v3 = Vec3::new(min_xy, max_xy, z);
            // Explicitly close the loop by repeating the first vertex
            layer.polylines.push(Polyline { points: vec![v0, v1, v2, v3, v0], radius: line_radius });
            layers.push(layer);
        }

        // Top layer: solid infill with lines along X (sweeping Y)
        let z_top = (num_layers.saturating_sub(1)) as f32 * layer_height;
        let mut top = FDMLayer { z: z_top, polylines: Vec::new() };
        let mut y = min_xy + edge_margin;
        while y <= max_xy - edge_margin + 1e-6 {
            top.polylines.push(Polyline {
                points: vec![Vec3::new(min_xy + edge_margin, y, z_top), Vec3::new(max_xy - edge_margin, y, z_top)],
                radius: line_radius,
            });
            y += spacing;
        }
        layers.push(top);

        FDMPath { layers }
    }

    /// Generate a gyroid-style infill inside a cube centered at the origin.
    ///
    /// The cube spans [-side/2, side/2] in X and Y, and [0, side] in Z.
    /// `density` roughly controls the number of gyroid cells across the cube.
    /// `iso_level` is the scalar value to contour (0.0 gives a symmetric gyroid).
    pub fn generate_gyroid_cube(
        side: f32,
        layer_height: f32,
        line_radius: f32,
        density: f32,
        iso_level: f32,
    ) -> Self {
        let half = 0.5 * side;
        let min_xy = -half;
        let max_xy = half;

        let total_height = side;
        let num_layers = (total_height / layer_height)
            .round()
            .max(1.0) as usize;

        // Spatial frequency: density ≈ number of cells per side.
        // k = 2π * density / side gives that many periods across the cube.
        let k = std::f32::consts::TAU * density / side.max(1e-6);

        // 2D grid resolution for marching squares. Increase for smoother curves.
        let grid_resolution: usize = 64; // 64×64 per layer is a good starting point
        let nx = grid_resolution;
        let ny = grid_resolution;

        let dx = (max_xy - min_xy) / nx as f32;
        let dy = (max_xy - min_xy) / ny as f32;

        let mut layers = Vec::with_capacity(num_layers);

        for li in 0..num_layers {
            let z = li as f32 * layer_height;

            // Sample gyroid scalar field on a 2D grid at this z.
            // We lay samples at grid node positions.
            let mut field = vec![0.0f32; (nx + 1) * (ny + 1)];

            for j in 0..=ny {
                let y = min_xy + j as f32 * dy;
                for i in 0..=nx {
                    let x = min_xy + i as f32 * dx;
                    let gx = (k * x).sin() * (k * y).cos()
                        + (k * y).sin() * (k * z).cos()
                        + (k * z).sin() * (k * x).cos();
                    field[j * (nx + 1) + i] = gx;
                }
            }

            // Extract iso-contours at iso_level using marching squares.
            let contours = marching_squares_iso_contours(
                min_xy,
                max_xy,
                min_xy,
                max_xy,
                nx,
                ny,
                &field,
                iso_level,
            );

            let mut polylines = Vec::new();

            for contour in contours {
                if contour.len() < 2 {
                    continue;
                }
                let mut points = Vec::with_capacity(contour.len());
                for (x, y) in contour {
                    points.push(Vec3::new(x, y, z));
                }
                // Skip nearly degenerate polylines
                if points.first() != points.last() && points.len() >= 2 {
                    polylines.push(Polyline { points, radius: line_radius });
                }
            }

            layers.push(FDMLayer { z, polylines });
        }

        FDMPath { layers }
    }
}

// Simple marching-squares implementation for a rectangular grid of samples.
//
// The grid is (nx+1) by (ny+1) samples over [min_x,max_x]×[min_y,max_y].
// `field` length must be (nx+1)*(ny+1).
// Returns a list of open contour polylines; each polyline is Vec<(x, y)>.
fn marching_squares_iso_contours(
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
    nx: usize,
    ny: usize,
    field: &[f32],
    iso: f32,
) -> Vec<Vec<(f32, f32)>> {
    fn idx(i: usize, j: usize, nx: usize) -> usize {
        j * (nx + 1) + i
    }

    let dx = (max_x - min_x) / nx as f32;
    let dy = (max_y - min_y) / ny as f32;

    // Linear interpolation along an edge between (x0,y0,v0) and (x1,y1,v1) at iso.
    fn interp(x0: f32, y0: f32, v0: f32, x1: f32, y1: f32, v1: f32, iso: f32) -> (f32, f32) {
        let denom = v1 - v0;
        if denom.abs() < 1e-6 {
            return ((x0 + x1) * 0.5, (y0 + y1) * 0.5);
        }
        let t = (iso - v0) / denom;
        (x0 + t * (x1 - x0), y0 + t * (y1 - y0))
    }

    // Collect all small segments first
    let mut segments: Vec<((f32, f32), (f32, f32))> = Vec::new();

    for j in 0..ny {
        let y0 = min_y + j as f32 * dy;
        let y1 = y0 + dy;
        for i in 0..nx {
            let x0 = min_x + i as f32 * dx;
            let x1 = x0 + dx;

            // Corner scalar values:
            // v0 -- v1
            // |     |
            // v3 -- v2
            let v0 = field[idx(i, j, nx)];
            let v1 = field[idx(i + 1, j, nx)];
            let v2 = field[idx(i + 1, j + 1, nx)];
            let v3 = field[idx(i, j + 1, nx)];

            let s0 = v0 > iso;
            let s1 = v1 > iso;
            let s2 = v2 > iso;
            let s3 = v3 > iso;

            let case_index =
                (s0 as u8) | ((s1 as u8) << 1) | ((s2 as u8) << 2) | ((s3 as u8) << 3);

            if case_index == 0 || case_index == 0b1111 {
                continue; // no crossings in this cell
            }

            // For each of the 4 edges, check if the iso-level is crossed.
            // Edge numbering:
            //  e0: v0-v1 (bottom)
            //  e1: v1-v2 (right)
            //  e2: v2-v3 (top)
            //  e3: v3-v0 (left)
            let mut edge_points: [(f32, f32); 4] = [(0.0, 0.0); 4];
            let mut edge_used = [false; 4];

            // e0: bottom
            if (v0 > iso) != (v1 > iso) {
                edge_points[0] = interp(x0, y0, v0, x1, y0, v1, iso);
                edge_used[0] = true;
            }
            // e1: right
            if (v1 > iso) != (v2 > iso) {
                edge_points[1] = interp(x1, y0, v1, x1, y1, v2, iso);
                edge_used[1] = true;
            }
            // e2: top
            if (v2 > iso) != (v3 > iso) {
                edge_points[2] = interp(x1, y1, v2, x0, y1, v3, iso);
                edge_used[2] = true;
            }
            // e3: left
            if (v3 > iso) != (v0 > iso) {
                edge_points[3] = interp(x0, y1, v3, x0, y0, v0, iso);
                edge_used[3] = true;
            }

            // Collect the indices of intersected edges
            let mut active_edges = Vec::new();
            for e in 0..4 {
                if edge_used[e] {
                    active_edges.push(e);
                }
            }

            match active_edges.len() {
                0 | 1 => {
                    // Nothing or degenerate; ignore
                }
                2 => {
                    // Simple case: one segment between the two intersection points
                    let p0 = edge_points[active_edges[0]];
                    let p1 = edge_points[active_edges[1]];
                    segments.push((p0, p1));
                }
                4 => {
                    // Ambiguous saddle case (like 0b0101 or 0b1010).
                    // Use average value at the cell center to choose connectivity.
                    let xc = 0.5 * (x0 + x1);
                    let yc = 0.5 * (y0 + y1);
                    let vc = {
                        let gx = xc;
                        let gy = yc;
                        // Bilinear interpolate from corners (approximate center scalar)
                        0.25 * (v0 + v1 + v2 + v3) // sufficient heuristic
                    };
                    let center_sign = vc > iso;

                    // Standard heuristic:
                    // If center is inside the same region as v0, connect (e0,e3) and (e1,e2),
                    // otherwise connect (e0,e1) and (e2,e3).
                    if center_sign == (v0 > iso) {
                        segments.push((edge_points[0], edge_points[3]));
                        segments.push((edge_points[1], edge_points[2]));
                    } else {
                        segments.push((edge_points[0], edge_points[1]));
                        segments.push((edge_points[2], edge_points[3]));
                    }
                }
                _ => {
                    // Rare/degenerate patterns (numerical issues); ignore.
                }
            }
        }
    }

    // Stitch segments into polylines by endpoint matching (simple O(n^2) heuristic).
    // Good enough for visualization; optimize if needed.
    let mut polylines: Vec<Vec<(f32, f32)>> = Vec::new();
    let mut used = vec![false; segments.len()];

    for i in 0..segments.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let (mut a, mut b) = segments[i];
        let mut line = vec![a, b];

        let mut extended = true;
        while extended {
            extended = false;
            for j in 0..segments.len() {
                if used[j] {
                    continue;
                }
                let (s0, s1) = segments[j];
                let eps = 1e-4;

                if dist2(b, s0) < eps * eps {
                    line.push(s1);
                    b = s1;
                    used[j] = true;
                    extended = true;
                } else if dist2(b, s1) < eps * eps {
                    line.push(s0);
                    b = s0;
                    used[j] = true;
                    extended = true;
                } else if dist2(a, s0) < eps * eps {
                    line.insert(0, s1);
                    a = s1;
                    used[j] = true;
                    extended = true;
                } else if dist2(a, s1) < eps * eps {
                    line.insert(0, s0);
                    a = s0;
                    used[j] = true;
                    extended = true;
                }
            }
        }

        polylines.push(line);
    }

    polylines
}

fn dist2(p: (f32, f32), q: (f32, f32)) -> f32 {
    let dx = p.0 - q.0;
    let dy = p.1 - q.1;
    dx * dx + dy * dy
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
        // Z-up convention: yaw rotates around +Z, pitch elevates from XY-plane
        let dir = Vec3::new(
            self.yaw.cos() * self.pitch.cos(), // x
            self.yaw.sin() * self.pitch.cos(), // y
            self.pitch.sin(),                  // z (up)
        );
        let eye = self.target - dir * self.distance;
        Mat4::look_at_rh(eye, self.target, Vec3::Z)
    }

    pub fn proj_matrix(&self) -> Mat4 {
        Mat4::perspective_rh_gl(self.fov_y, self.aspect, self.znear, self.zfar)
    }

    pub fn view_proj(&self) -> Mat4 { self.proj_matrix() * self.view_matrix() }
}
