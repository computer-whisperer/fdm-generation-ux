use glam::{Mat4, Vec3};
use std::f32::consts::PI;
// Units of measure (SI, f32 backend)
use uom::si::f32::{Length, Time, Volume, Velocity};
use uom::si::length::millimeter;
use uom::si::time::{millisecond, second};
use uom::si::volume::cubic_millimeter;
use uom::si::velocity::meter_per_second;

// Expose generator system to downstream (binary) crate
pub mod generators;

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

// ----- FDM-style layered path data (UOM-based) -----

/// 3D point with unit-typed coordinates.
#[derive(Clone, Copy, Debug)]
pub struct Point3 {
    pub x: Length,
    pub y: Length,
    pub z: Length,
}

impl Point3 {
    pub fn new_mm(x: f32, y: f32, z: f32) -> Self {
        Self { x: Length::new::<millimeter>(x), y: Length::new::<millimeter>(y), z: Length::new::<millimeter>(z) }
    }
    pub fn to_vec3_mm(&self) -> Vec3 { Vec3::new(self.x.get::<millimeter>(), self.y.get::<millimeter>(), self.z.get::<millimeter>()) }
}

#[derive(Clone, Debug)]
pub enum FDMOperation {
    /// Non-extruding move to a 3D point (absolute coordinates).
    Travel { to: Point3 },
    /// Linear extrusion between two 3D points, with total deposited volume.
    ExtrudeLinear { from: Point3, to: Point3, volume: Volume },
    /// Timed dwell.
    Dwell { duration: Time },
    /// Retract filament by a length along filament axis.
    Retract { length: Length },
    /// Unretract (prime) filament by a length along filament axis.
    Unretract { length: Length },
}

#[derive(Clone, Debug, Default)]
pub struct FDMLayer {
    /// Sequence of printing operations assigned to this layer index.
    pub operations: Vec<FDMOperation>,
}

#[derive(Clone, Debug, Default)]
pub struct FDMPath {
    pub layers: Vec<FDMLayer>,
}

impl FDMPath {
    /// Convert this path into a minimal, slicer-readable G-code string.
    ///
    /// Notes/assumptions:
    /// - Absolute positioning (G90) and absolute extrusion (M82).
    /// - Units in millimeters (G21).
    /// - Basic temperature control (bed/nozzle) with optional waiting;
    ///   fan off at start and optional fan on after first layer.
    /// - Emits absolute coordinates (G90) and absolute extrusion (M82).
    /// - Consumes FDMOperations directly; ExtrudeLinear provides total deposited Volume,
    ///   which is converted to filament length using `filament_diameter_mm` at G-code time.
    pub fn to_gcode(&self, settings: &GcodeSettings) -> String {
        let mut out = String::new();

        // Header
        out.push_str("; gcode-mesh preview G-code\n");
        out.push_str("; Units: mm, Abs pos (G90), Abs extrude (M82)\n");
        out.push_str(&format!(
            "; filament_diam: {:.2} mm\n",
            settings.filament_diameter_mm
        ));
        out.push_str(&format!(
            "; xy_offset: X={:.3} mm, Y={:.3} mm\n",
            settings.x_offset.get::<millimeter>(),
            settings.y_offset.get::<millimeter>()
        ));

        // Precompute offsets for header-time calculations
        let x_off = settings.x_offset.get::<millimeter>();
        let y_off = settings.y_offset.get::<millimeter>();

        // Emit EXCLUDE_OBJECT_DEFINE with a padded bounding box if geometry exists (Klipper only)
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for layer in &self.layers {
            for op in &layer.operations {
                match op {
                    FDMOperation::Travel { to } => {
                        let x = to.x.get::<millimeter>() + x_off;
                        let y = to.y.get::<millimeter>() + y_off;
                        if x < min_x { min_x = x; }
                        if y < min_y { min_y = y; }
                        if x > max_x { max_x = x; }
                        if y > max_y { max_y = y; }
                    }
                    FDMOperation::ExtrudeLinear { from, to, .. } => {
                        for p in [from, to] {
                            let x = p.x.get::<millimeter>() + x_off;
                            let y = p.y.get::<millimeter>() + y_off;
                            if x < min_x { min_x = x; }
                            if y < min_y { min_y = y; }
                            if x > max_x { max_x = x; }
                            if y > max_y { max_y = y; }
                        }
                    }
                    _ => {}
                }
            }
        }
        let is_klipper = settings.flavor == GcodeFlavor::Klipper;
        if is_klipper && min_x.is_finite() && min_y.is_finite() && max_x.is_finite() && max_y.is_finite() {
            let padding = 2.0; // safety padding in mm
            let x0 = (min_x - padding) as f64;
            let y0 = (min_y - padding) as f64;
            let x1 = (max_x + padding) as f64;
            let y1 = (max_y + padding) as f64;
            let cx = 0.5 * (x0 + x1);
            let cy = 0.5 * (y0 + y1);
            out.push_str(&format!(
                "EXCLUDE_OBJECT_DEFINE NAME=gcode_mesh_object CENTER={:.6},{:.6} POLYGON=[[{:.2},{:.2}],[{:.2},{:.2}],[{:.2},{:.2}],[{:.2},{:.2}],[{:.2},{:.2}]]\n",
                cx, cy,
                x0, y0, x1, y0, x1, y1, x0, y1, x0, y0
            ));
        }
        // Start sequence
        if is_klipper && settings.klipper_use_macros {
            // Fan off to start
            out.push_str("M107\n");
            // Invoke Klipper start macro with temps as parameters if provided
            let start_name = settings.klipper_start_macro.trim();
            if !start_name.is_empty() {
                let mut line = String::new();
                line.push_str(start_name);
                // BED parameter
                if settings.bed_temp_c > 0.0 {
                    let key = settings.klipper_bed_param.trim();
                    if !key.is_empty() {
                        line.push(' ');
                        line.push_str(key);
                        line.push('=');
                        line.push_str(&format!("{:.0}", settings.bed_temp_c));
                    }
                }
                // HOTEND parameter
                if settings.nozzle_temp_c > 0.0 {
                    let key = settings.klipper_hotend_param.trim();
                    if !key.is_empty() {
                        line.push(' ');
                        line.push_str(key);
                        line.push('=');
                        line.push_str(&format!("{:.0}", settings.nozzle_temp_c));
                    }
                }
                line.push('\n');
                out.push_str(&line);
            }

            // Basic modes after macro (harmless if macro already set them)
            out.push_str("G21 ; set units to mm\n");
            out.push_str("G90 ; absolute positioning\n");
            out.push_str("M82 ; absolute extrusion\n");
            out.push_str("G92 E0 ; zero extruder\n");
        } else {
            // Fan off to start (common across firmware)
            out.push_str("M107\n");
            // Temperature setup (firmware-agnostic)
            if settings.bed_temp_c > 0.0 {
                out.push_str(&format!("M140 S{:.0} ; set bed temp\n", settings.bed_temp_c));
                if settings.wait_for_temp { out.push_str(&format!("M190 S{:.0} ; wait for bed\n", settings.bed_temp_c)); }
            }
            if settings.nozzle_temp_c > 0.0 {
                out.push_str(&format!("M104 S{:.0} ; set nozzle temp\n", settings.nozzle_temp_c));
                if settings.wait_for_temp { out.push_str(&format!("M109 S{:.0} ; wait for nozzle\n", settings.nozzle_temp_c)); }
            }
            out.push_str("G21 ; set units to mm\n");
            out.push_str("G90 ; absolute positioning\n");
            out.push_str("M82 ; absolute extrusion\n");
            out.push_str("G92 E0 ; zero extruder\n");
            out.push_str("G28 ; home all axes (optional for preview)\n");
        }

        // Convert configured velocities (stored as SI m/s) into mm/min for F words
        let travel_f = (settings.travel_speed.get::<meter_per_second>() * 1000.0).max(1.0) * 60.0; // mm/min
        let print_f = (settings.print_speed.get::<meter_per_second>() * 1000.0).max(1.0) * 60.0; // mm/min

        let a_fil = PI * 0.25 * settings.filament_diameter_mm * settings.filament_diameter_mm; // mm^2

        let mut e_abs: f32 = 0.0;

        // Precompute fan value (0-255) from percent
        let fan_s = ((settings.fan_percent.clamp(0.0, 100.0) / 100.0) * 255.0).round() as i32;

        // Track Klipper object-exclude start/end around printed geometry
        let exclude_name = "gcode_mesh_object";
        let mut exclude_started = false;

        // Track last XYZ (in mm) for absolute emissions
        let mut last_xyz_mm: Option<(f32, f32, f32)> = None;
        // Retraction state
        let mut is_retracted = false;
        // Precompute speeds
        let retract_f = (settings.retract_speed.get::<meter_per_second>() * 1000.0).max(1.0) * 60.0;
        let unretract_f = (settings.unretract_speed.get::<meter_per_second>() * 1000.0).max(1.0) * 60.0;
        let use_retracts = settings.enable_retractions;
        for (li, layer) in self.layers.iter().enumerate() {
            // Slicer-style layer change annotations
            out.push_str("\n;LAYER_CHANGE\n");
            out.push_str(&format!(";LAYER:{}\n", li));
            out.push_str(";BEFORE_LAYER_CHANGE\n");
            out.push_str(";AFTER_LAYER_CHANGE\n");

            // Optional reset extruder at each layer
            if settings.reset_e_each_layer {
                out.push_str("G92 E0\n");
                e_abs = 0.0;
            }

            // Turn fan on after first layer if configured
            if li >= 1 {
                if fan_s <= 0 { out.push_str("M107\n"); }
                else { out.push_str(&format!("M106 S{}\n", fan_s)); }
            }

            let mut layer_had_extrusion = false;
            for op in &layer.operations {
                match op {
                    FDMOperation::Travel { to } => {
                        let x = to.x.get::<millimeter>() + x_off;
                        let y = to.y.get::<millimeter>() + y_off;
                        let z = to.z.get::<millimeter>();
                        // If we have extruded previously and retractions are enabled, retract before travel
                        if use_retracts && layer_had_extrusion && !is_retracted {
                            if settings.use_firmware_retract { out.push_str("G10 ; retract\n"); }
                            else {
                                let new_e = e_abs - settings.retract_length.get::<millimeter>().max(0.0);
                                out.push_str(&format!("G1 F{:.0} E{:.5}\n", retract_f, new_e));
                                e_abs = new_e;
                            }
                            is_retracted = true;
                        }
                        out.push_str(&format!("G0 F{:.0} X{:.3} Y{:.3} Z{:.3}\n", travel_f, x, y, z));
                        last_xyz_mm = Some((x, y, z));
                    }
                    FDMOperation::ExtrudeLinear { from, to, volume } => {
                        // Ensure at start position and unretracted
                        let sx = from.x.get::<millimeter>() + x_off;
                        let sy = from.y.get::<millimeter>() + y_off;
                        let sz = from.z.get::<millimeter>();
                        match last_xyz_mm {
                            Some((lx, ly, lz)) => {
                                if (lx - sx).abs() > 1e-6 || (ly - sy).abs() > 1e-6 || (lz - sz).abs() > 1e-6 {
                                    out.push_str(&format!("G0 F{:.0} X{:.3} Y{:.3} Z{:.3}\n", travel_f, sx, sy, sz));
                                }
                            }
                            None => {
                                out.push_str(&format!("G0 F{:.0} X{:.3} Y{:.3} Z{:.3}\n", travel_f, sx, sy, sz));
                            }
                        }
                        if use_retracts && is_retracted {
                            if settings.use_firmware_retract { out.push_str("G11 ; unretract\n"); }
                            else {
                                let new_e = e_abs
                                    + settings.retract_length.get::<millimeter>().max(0.0)
                                    + settings.unretract_extra.get::<millimeter>().max(0.0);
                                out.push_str(&format!("G1 F{:.0} E{:.5}\n", unretract_f, new_e));
                                e_abs = new_e;
                            }
                            is_retracted = false;
                        }
                        let tx = to.x.get::<millimeter>() + x_off;
                        let ty = to.y.get::<millimeter>() + y_off;
                        let tz = to.z.get::<millimeter>();
                        // Convert deposited volume to filament length (absolute E)
                        let v = volume.get::<cubic_millimeter>(); // mm^3
                        let e_inc = if a_fil > 0.0 { v / a_fil } else { 0.0 };
                        e_abs += e_inc;
                        out.push_str(&format!("G1 F{:.0} X{:.3} Y{:.3} Z{:.3} E{:.5}\n", print_f, tx, ty, tz, e_abs));
                        last_xyz_mm = Some((tx, ty, tz));
                        layer_had_extrusion = true;
                    }
                    FDMOperation::Dwell { duration } => {
                        let secs = duration.get::<second>();
                        if secs >= 1.0 {
                            out.push_str(&format!("G4 S{:.3}\n", secs));
                        } else {
                            let ms = duration.get::<millisecond>();
                            out.push_str(&format!("G4 P{:.0}\n", ms));
                        }
                    }
                    FDMOperation::Retract { length } => {
                        if settings.use_firmware_retract { out.push_str("G10 ; retract\n"); }
                        else {
                            let new_e = e_abs - length.get::<millimeter>().max(0.0);
                            out.push_str(&format!("G1 F{:.0} E{:.5}\n", retract_f, new_e));
                            e_abs = new_e;
                        }
                        is_retracted = true;
                    }
                    FDMOperation::Unretract { length } => {
                        if settings.use_firmware_retract { out.push_str("G11 ; unretract\n"); }
                        else {
                            let new_e = e_abs + length.get::<millimeter>().max(0.0) + settings.unretract_extra.get::<millimeter>().max(0.0);
                            out.push_str(&format!("G1 F{:.0} E{:.5}\n", unretract_f, new_e));
                            e_abs = new_e;
                        }
                        is_retracted = false;
                    }
                }
            }
        }

        // Footer
        if is_klipper && exclude_started {
            out.push_str(&format!("EXCLUDE_OBJECT_END NAME={}\n", exclude_name));
        }
        out.push_str("\n; End of print\n");
        if is_klipper && settings.klipper_use_macros {
            out.push_str("M107 ; fan off\n");
            let end_name = settings.klipper_end_macro.trim();
            if !end_name.is_empty() {
                out.push_str(end_name);
                out.push('\n');
            }
        } else {
            if !settings.enable_retractions {
                out.push_str("G1 F1800 E0 ; retract to zero (preview)\n");
            }
            out.push_str("M107 ; fan off\n");
            out.push_str("M104 S0 ; turn off hotend\n");
            out.push_str("M140 S0 ; turn off bed\n");
            out.push_str("M84 ; disable motors\n");
        }

        out
    }
    pub fn generate_splines(&self) -> Vec<Spline> {
        // Convert volumetric linear extrusions to simple capsules for preview.
        // Radius per segment is inferred assuming a round bead: V = pi * r^2 * L.
        let mut out = Vec::new();
        for (li, layer) in self.layers.iter().enumerate() {
            for op in &layer.operations {
                if let FDMOperation::ExtrudeLinear { from, to, volume } = op {
                    let a = from.to_vec3_mm();
                    let b = to.to_vec3_mm();
                    let l = (b - a).length().max(1e-6);
                    let v = volume.get::<cubic_millimeter>();
                    let r = (v / (PI * l)).sqrt().max(1e-4);
                    out.push(Spline { points: vec![a, b], radius: r, layer_index: li as u32 });
                }
            }
        }
        out
    }

    /// Build a simple hollow cube demo:
    /// - Bottom layer: dense parallel lines (solid infill)
    /// - Inner layers: single square perimeters (hollow walls)
    /// - Top layer: dense parallel lines (solid infill, orthogonal direction)
    pub fn generate_cube() -> Self {
        // Delegate to the generator module with default parameters equivalent to the old demo
        generators::generate_hollow_cube(1.0, 0.05, 0.006)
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
        // Delegate to the generator module
        generators::generate_gyroid_cube(side, layer_height, line_radius, density, iso_level)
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

// ---------- G-code settings (UX-exposed) ----------

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub enum GcodeFlavor {
    #[serde(rename = "klipper")] Klipper,
    #[serde(rename = "marlin")] Marlin,
}

impl Default for GcodeFlavor { fn default() -> Self { GcodeFlavor::Klipper } }

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct GcodeSettings {
    pub flavor: GcodeFlavor,
    pub filament_diameter_mm: f32, // input filament diameter
    pub travel_speed: Velocity,    // non-extruding move speed (SI m/s)
    pub print_speed: Velocity,     // extruding move speed (SI m/s)
    // XY offset applied to all emitted coordinates (in mm)
    pub x_offset: Length,
    pub y_offset: Length,
    pub nozzle_temp_c: f32,        // nozzle temperature in Celsius (0 to skip)
    pub bed_temp_c: f32,           // bed temperature in Celsius (0 to skip)
    pub wait_for_temp: bool,       // use M109/M190 to wait for temps
    pub fan_percent: f32,          // part cooling fan after first layer (0..=100)
    pub reset_e_each_layer: bool,  // G92 E0 at each layer change
    // Klipper macro integration
    pub klipper_use_macros: bool,  // if true, call start/end macros instead of raw temp/home
    pub klipper_start_macro: String, // e.g., "PRINT_START"
    pub klipper_end_macro: String,   // e.g., "PRINT_END"
    pub klipper_bed_param: String,   // e.g., "BED"
    pub klipper_hotend_param: String,// e.g., "HOTEND0"
    // Travel/retraction and ordering
    pub enable_retractions: bool,     // gate for retraction and z-hop on travels
    pub use_firmware_retract: bool,   // if true, emit G10/G11; else use E-based absolute retractions
    pub retract_length: Length,       // retract distance (filament axis)
    pub unretract_extra: Length,      // extra prime on unretract
    pub retract_speed: Velocity,      // retract speed (m/s)
    pub unretract_speed: Velocity,    // unretract speed (m/s)
    pub z_hop: Length,                // lift amount during travels
    pub z_hop_speed: Velocity,        // z-hop speed (m/s)
    pub nearest_neighbor_ordering: bool, // greedily order paths by nearest start, allowing reversal
}

impl Default for GcodeSettings {
    fn default() -> Self {
        Self {
            flavor: GcodeFlavor::Klipper,
            filament_diameter_mm: 1.75,
            travel_speed: Velocity::new::<meter_per_second>(0.150), // 150 mm/s
            print_speed: Velocity::new::<meter_per_second>(0.060),  // 60 mm/s
            x_offset: Length::new::<millimeter>(110.0),
            y_offset: Length::new::<millimeter>(110.0),
            nozzle_temp_c: 200.0,
            bed_temp_c: 60.0,
            wait_for_temp: true,
            fan_percent: 0.0,
            reset_e_each_layer: false,
            klipper_use_macros: false,
            klipper_start_macro: "PRINT_START".to_string(),
            klipper_end_macro: "PRINT_END".to_string(),
            klipper_bed_param: "BED".to_string(),
            klipper_hotend_param: "HOTEND0".to_string(),
            enable_retractions: false,
            use_firmware_retract: false,
            retract_length: Length::new::<millimeter>(0.6),
            unretract_extra: Length::new::<millimeter>(0.0),
            retract_speed: Velocity::new::<meter_per_second>(0.035),
            unretract_speed: Velocity::new::<meter_per_second>(0.030),
            z_hop: Length::new::<millimeter>(0.0),
            z_hop_speed: Velocity::new::<meter_per_second>(0.015),
            nearest_neighbor_ordering: false,
        }
    }
}
