use glam::{Mat4, Vec3};
use std::f32::consts::PI;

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
    /// Convert this path into a minimal, slicer-readable G-code string.
    ///
    /// Notes/assumptions:
    /// - Absolute positioning (G90) and absolute extrusion (M82).
    /// - Units in millimeters (G21).
    /// - Basic temperature control (bed/nozzle) with optional waiting;
    ///   fan off at start and optional fan on after first layer.
    /// - Simple per-polyline travel to start, then linear extrusion along segments.
    /// - Z is taken directly from each FDMLayer; XY are scaled by `settings.mm_per_unit`.
    /// - Extrusion is computed volumetrically from segment length, `line_width_mm`,
    ///   and `layer_height_mm`, converted to filament length using `filament_diameter_mm`.
    pub fn to_gcode(&self, settings: &GcodeSettings) -> String {
        let mut out = String::new();

        // Header
        out.push_str("; gcode-mesh preview G-code\n");
        out.push_str("; Units: mm, Abs pos (G90), Abs extrude (M82)\n");
        out.push_str(&format!(
            "; mm_per_unit: {:.6}, line_width: {:.3} mm, layer_height: {:.3} mm, filament_diam: {:.2} mm, flow: {:.3}\n",
            settings.mm_per_unit, settings.line_width_mm, settings.layer_height_mm, settings.filament_diameter_mm, settings.flow
        ));
        out.push_str(&format!("; first_layer_height: {:.3} mm\n", settings.first_layer_height_mm));
        out.push_str(&format!("; xy_offset: X={:.3} mm, Y={:.3} mm\n", settings.x_offset_mm, settings.y_offset_mm));

        // Precompute offsets for header-time calculations
        let scale = settings.mm_per_unit;
        let x_off = settings.x_offset_mm;
        let y_off = settings.y_offset_mm;

        // Emit EXCLUDE_OBJECT_DEFINE with a padded bounding box if geometry exists (Klipper only)
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for layer in &self.layers {
            for pl in &layer.polylines {
                for p in &pl.points {
                    let x = p.x * scale + x_off;
                    let y = p.y * scale + y_off;
                    if x < min_x { min_x = x; }
                    if y < min_y { min_y = y; }
                    if x > max_x { max_x = x; }
                    if y > max_y { max_y = y; }
                }
            }
        }
        let is_klipper = settings.flavor == GcodeFlavor::Klipper;
        if is_klipper && min_x.is_finite() && min_y.is_finite() && max_x.is_finite() && max_y.is_finite() {
            let padding = 0.5 * settings.line_width_mm + 2.0; // bead half-width + safety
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

        let travel_f = (settings.travel_speed_mm_s.max(1.0)) * 60.0; // mm/min
        let print_f = (settings.print_speed_mm_s.max(1.0)) * 60.0; // mm/min

        let a_fil = PI * 0.25 * settings.filament_diameter_mm * settings.filament_diameter_mm;

        let mut e_abs: f32 = 0.0;
        let mut current_z: f32 = f32::NAN;
        let s = settings.mm_per_unit;

        // Precompute fan value (0-255) from percent
        let fan_s = ((settings.fan_percent.clamp(0.0, 100.0) / 100.0) * 255.0).round() as i32;

        // Track Klipper object-exclude start/end around printed geometry
        let exclude_name = "gcode_mesh_object";
        let mut exclude_started = false;

        // Track last XY (in mm) for exact travel comparisons/emission
        let mut last_xy_mm: Option<(f32, f32)> = None;
        // Track last XY in world units for nearest-neighbor ordering math
        let mut last_xy_world: Option<(f32, f32)> = None;
        // Retraction state
        let mut is_retracted = false;
        // Precompute speeds
        let retract_f = (settings.retract_speed_mm_s.max(1.0)) * 60.0;
        let unretract_f = (settings.unretract_speed_mm_s.max(1.0)) * 60.0;
        let zhop = settings.z_hop_mm.max(0.0);
        let zhop_f = (settings.z_hop_speed_mm_s.max(1.0)) * 60.0;
        let use_retracts = settings.enable_retractions;

        for (li, layer) in self.layers.iter().enumerate() {
            // Per-layer Z output: first layer uses configured first_layer_height, subsequent
            // layers increment by regular layer_height from there.
            let z_mm = if li == 0 {
                settings.first_layer_height_mm
            } else {
                settings.first_layer_height_mm + (li as f32) * settings.layer_height_mm
            };
            if z_mm != current_z {
                // Slicer-style layer change annotations
                out.push_str("\n;LAYER_CHANGE\n");
                out.push_str(&format!(";Z:{:.3}\n", z_mm));
                let this_layer_h = if li == 0 { settings.first_layer_height_mm } else { settings.layer_height_mm };
                out.push_str(&format!(";HEIGHT:{:.3}\n", this_layer_h));
                out.push_str(";BEFORE_LAYER_CHANGE\n");
                // Move to this layer's Z
                out.push_str(&format!("G0 F{:.0} Z{:.3}\n", travel_f, z_mm));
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

                // Friendly comment for readability
                out.push_str(&format!("; --- Layer {} at Z={:.3} mm ---\n", li, z_mm));
                current_z = z_mm;
            }

            // Extrusion scale for this layer depends on its height
            let this_layer_h = if li == 0 { settings.first_layer_height_mm } else { settings.layer_height_mm };
            let a_bead = settings.line_width_mm * this_layer_h;
            let k = if a_fil > 0.0 { (a_bead / a_fil) * settings.flow } else { 0.0 };

            // Build path ordering (optionally nearest-neighbor with reversal)
            let n_paths = layer.polylines.len();
            if n_paths == 0 { continue; }
            let mut used = vec![false; n_paths];
            let mut order: Vec<(usize, bool)> = Vec::with_capacity(n_paths); // (index, reversed)
            let mut cur_pos_world = last_xy_world; // seed with last endpoint from previous layer if available
            if settings.nearest_neighbor_ordering {
                for _ in 0..n_paths {
                    // pick next unused by nearest endpoint to cur_pos (or the first unused if cur_pos is None)
                    let mut best: Option<(usize, bool, f32)> = None; // (idx, rev, dist)
                    for (i, pl) in layer.polylines.iter().enumerate() {
                        if used[i] || pl.points.len() < 2 { continue; }
                        let start = pl.points.first().unwrap();
                        let end = pl.points.last().unwrap();
                        if let Some((cx, cy)) = cur_pos_world {
                            let d_start = ((start.x - cx)*(start.x - cx) + (start.y - cy)*(start.y - cy)).sqrt();
                            let d_end = ((end.x - cx)*(end.x - cx) + (end.y - cy)*(end.y - cy)).sqrt();
                            // choose closer end; rev=true means we will enter from end and go backwards
                            let (rev, d) = if d_end < d_start { (true, d_end) } else { (false, d_start) };
                            match best {
                                None => best = Some((i, rev, d)),
                                Some((_, _, bd)) => if d < bd { best = Some((i, rev, d)); },
                            }
                        } else {
                            // No current position: prefer lower index to keep determinism
                            match best {
                                None => best = Some((i, false, 0.0)),
                                Some(_) => {}
                            }
                        }
                    }
                    if let Some((bi, rev, _)) = best {
                        used[bi] = true;
                        // Update cur_pos to the exit point of this path
                        let pl = &layer.polylines[bi];
                        let (ex, ey) = if rev {
                            let ept = pl.points.first().unwrap();
                            (ept.x, ept.y)
                        } else {
                            let ept = pl.points.last().unwrap();
                            (ept.x, ept.y)
                        };
                        order.push((bi, rev));
                        cur_pos_world = Some((ex, ey));
                    } else {
                        break; // no more usable
                    }
                }
            } else {
                for i in 0..n_paths { order.push((i, false)); }
            }

            let mut layer_had_extrusion = false;

            for (ord_idx, (pi, rev)) in order.into_iter().enumerate() {
                let pl = &layer.polylines[pi];
                if pl.points.len() < 2 { continue; }
                // Emit EXCLUDE_OBJECT_START once, before the first toolpath of the object (Klipper only)
                if is_klipper && !exclude_started {
                    out.push_str(&format!("EXCLUDE_OBJECT_START NAME={}\n", exclude_name));
                    exclude_started = true;
                }

                // Determine start and end points considering reversal
                let (start_pt, end_pt) = if rev {
                    (*pl.points.last().unwrap(), *pl.points.first().unwrap())
                } else {
                    (pl.points[0], *pl.points.last().unwrap())
                };

                // Travel to start (with optional retract and Z-hop)
                let start_x = start_pt.x * s + x_off;
                let start_y = start_pt.y * s + y_off;
                let need_travel = match last_xy_mm { Some((lx, ly)) => ((start_x - lx).abs() + (start_y - ly).abs()) > 1e-6, None => true };
                out.push_str(&format!(
                    "; polyline {} (ord #{}) points={} radius={:.4}{}\n",
                    pi, ord_idx, pl.points.len(), pl.radius, if rev { " (reversed)" } else { "" }
                ));
                if need_travel {
                    if use_retracts && layer_had_extrusion && !is_retracted {
                        if settings.use_firmware_retract { out.push_str("G10 ; retract\n"); }
                        else {
                            let new_e = e_abs - settings.retract_mm.max(0.0);
                            out.push_str(&format!("G1 F{:.0} E{:.5}\n", retract_f, new_e));
                            e_abs = new_e;
                        }
                        is_retracted = true;
                    }
                    if zhop > 0.0 {
                        out.push_str(&format!("G0 F{:.0} Z{:.3}\n", zhop_f, current_z + zhop));
                    }
                    out.push_str(&format!("G0 F{:.0} X{:.3} Y{:.3}\n", travel_f, start_x, start_y));
                    if zhop > 0.0 {
                        out.push_str(&format!("G0 F{:.0} Z{:.3}\n", zhop_f, current_z));
                    }
                } else {
                    // Ensure we are exactly at start XY
                    out.push_str(&format!("G0 F{:.0} X{:.3} Y{:.3}\n", travel_f, start_x, start_y));
                }

                // Unretract just before printing
                if use_retracts && is_retracted {
                    if settings.use_firmware_retract { out.push_str("G11 ; unretract\n"); }
                    else {
                        let new_e = e_abs + settings.retract_mm.max(0.0) + settings.unretract_extra_mm.max(0.0);
                        out.push_str(&format!("G1 F{:.0} E{:.5}\n", unretract_f, new_e));
                        e_abs = new_e;
                    }
                    is_retracted = false;
                }

                // Extrude along subsequent segments
                out.push_str(&format!("G1 F{:.0}\n", print_f));
                if rev {
                    for w in pl.points.iter().rev().collect::<Vec<_>>().windows(2) {
                        let a = *w[0];
                        let b = *w[1];
                        let dx = (b.x - a.x) * s;
                        let dy = (b.y - a.y) * s;
                        let seg_len = (dx * dx + dy * dy).sqrt();
                        let e_inc = k * seg_len;
                        e_abs += e_inc;
                        out.push_str(&format!("G1 X{:.3} Y{:.3} E{:.5}\n", b.x * s + x_off, b.y * s + y_off, e_abs));
                    }
                } else {
                    for w in pl.points.windows(2) {
                        let a = w[0];
                        let b = w[1];
                        let dx = (b.x - a.x) * s;
                        let dy = (b.y - a.y) * s;
                        let seg_len = (dx * dx + dy * dy).sqrt();
                        let e_inc = k * seg_len;
                        e_abs += e_inc;
                        out.push_str(&format!("G1 X{:.3} Y{:.3} E{:.5}\n", b.x * s + x_off, b.y * s + y_off, e_abs));
                    }
                }

                // Update last XY to end point
                last_xy_mm = Some((end_pt.x * s + x_off, end_pt.y * s + y_off));
                last_xy_world = Some((end_pt.x, end_pt.y));
                layer_had_extrusion = true;
            }

            // Retract at end of layer before Z move (if any next layer)
            if use_retracts && layer_had_extrusion && !is_retracted {
                if settings.use_firmware_retract { out.push_str("G10 ; retract\n"); }
                else {
                    let new_e = e_abs - settings.retract_mm.max(0.0);
                    out.push_str(&format!("G1 F{:.0} E{:.5}\n", retract_f, new_e));
                    e_abs = new_e;
                }
                is_retracted = true;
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
    pub mm_per_unit: f32,          // world-space unit to millimeters scale
    pub line_width_mm: f32,        // extrusion line width used for volumetric calc
    pub layer_height_mm: f32,      // layer height used for volumetric calc
    pub first_layer_height_mm: f32, // first layer height (mm), used for Z0 and extrusion
    pub filament_diameter_mm: f32, // input filament diameter
    pub flow: f32,                 // multiplier (1.0 = 100%)
    pub travel_speed_mm_s: f32,    // non-extruding move speed
    pub print_speed_mm_s: f32,     // extruding move speed
    // XY offset applied to all emitted coordinates (in mm)
    pub x_offset_mm: f32,
    pub y_offset_mm: f32,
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
    pub retract_mm: f32,              // retract distance (mm of filament)
    pub unretract_extra_mm: f32,      // extra prime on unretract (mm)
    pub retract_speed_mm_s: f32,      // retract speed (mm/s)
    pub unretract_speed_mm_s: f32,    // unretract speed (mm/s)
    pub z_hop_mm: f32,                // lift move amount during travels (mm)
    pub z_hop_speed_mm_s: f32,        // z-hop speed (mm/s)
    pub nearest_neighbor_ordering: bool, // greedily order paths by nearest start, allowing reversal
}

impl Default for GcodeSettings {
    fn default() -> Self {
        Self {
            flavor: GcodeFlavor::Klipper,
            mm_per_unit: 100.0,      // 1.0 scene unit = 100 mm
            line_width_mm: 0.42,
            layer_height_mm: 0.20,
            first_layer_height_mm: 0.24,
            filament_diameter_mm: 1.75,
            flow: 1.0,
            travel_speed_mm_s: 150.0,
            print_speed_mm_s: 60.0,
            x_offset_mm: 110.0,
            y_offset_mm: 110.0,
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
            retract_mm: 0.6,
            unretract_extra_mm: 0.0,
            retract_speed_mm_s: 35.0,
            unretract_speed_mm_s: 30.0,
            z_hop_mm: 0.0,
            z_hop_speed_mm_s: 15.0,
            nearest_neighbor_ordering: false,
        }
    }
}
