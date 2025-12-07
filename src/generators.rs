use glam::Vec3;
use crate::{FDMPath, FDMLayer, FDMOperation, Point3};
use uom::si::f32::{Volume, Length};
use uom::si::volume::cubic_millimeter;
use uom::si::length::millimeter;

// Local lightweight polyline used internally by generators; converted to operations at the end.
#[derive(Clone, Debug)]
struct Polyline {
    points: Vec<Vec3>,
    radius: f32, // preview radius in mm (for visualization only)
}

fn polylines_to_ops(polys: &[Polyline], line_width_mm: f32, layer_height_mm: f32) -> Vec<FDMOperation> {
    let mut ops = Vec::new();
    // Default nozzle clearance: run the nozzle at the top of the intended layer thickness
    // while the deposition path is the layer centerline.
    let over = 0.5 * layer_height_mm.max(0.0);
    for pl in polys {
        if pl.points.len() < 2 { continue; }
        let a0 = pl.points[0];
        // Travel is in nozzle-space: go to above the start point at deposition_z + over
        ops.push(FDMOperation::Travel { to: Point3::new_mm(a0.x, a0.y, a0.z + over) });
        for w in pl.points.windows(2) {
            let a = w[0];
            let b = w[1];
            let len = (b - a).length();
            // Volumetric deposition: rectangular bead approximation V = L * W * H
            let v_mm3 = len * line_width_mm.max(0.0) * layer_height_mm.max(0.0);
            let vol = Volume::new::<cubic_millimeter>(v_mm3);
            ops.push(FDMOperation::ExtrudeLinear {
                from: Point3::new_mm(a.x, a.y, a.z),
                to: Point3::new_mm(b.x, b.y, b.z),
                volume: vol,
                nozzle_z_over_deposition: Length::new::<millimeter>(over),
            });
        }
    }
    ops
}

// A lightweight trait for future extension. Current UI can switch by enum.
pub trait Generator {
    type Options: Default + Clone;
    fn name() -> &'static str;
    fn generate(opts: &Self::Options) -> FDMPath;
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct HollowCubeOptions {
    pub side: Length,
    pub layer_height: Length,
    pub line_width: Length,
    // Sequencing controls
    pub enable_retractions: bool,
    pub retract_length: Length,
    pub unretract_extra: Length,
}

impl Default for HollowCubeOptions {
    fn default() -> Self {
        Self {
            side: Length::new::<millimeter>(20.0),
            layer_height: Length::new::<millimeter>(0.2),
            line_width: Length::new::<millimeter>(0.2),
            enable_retractions: false,
            retract_length: Length::new::<millimeter>(0.8),
            unretract_extra: Length::new::<millimeter>(0.0),
        }
    }
}

pub fn generate_hollow_cube_with(o: &HollowCubeOptions) -> FDMPath {
    let side = o.side.get::<millimeter>();
    let half: f32 = 0.5 * side;
    let min_xy = -half;
    let max_xy = half;

    let layer_height: f32 = o.layer_height.get::<millimeter>();
    let total_height: f32 = side;
    let num_layers: usize = (total_height / layer_height).round().max(2.0) as usize;

    // Bead width and preview radius
    let line_width_mm: f32 = o.line_width.get::<millimeter>();
    let preview_radius: f32 = 0.5 * line_width_mm;
    // Infill spacing (slightly overlapping vs. thickness)
    let spacing: f32 = 2.5 * line_width_mm;
    let edge_margin: f32 = 1.5 * line_width_mm; // keep a tiny margin from the outer boundary

    let mut layers: Vec<FDMLayer> = Vec::with_capacity(num_layers);

    // Bottom layer: solid infill with lines along Y (sweeping X)
    // Bottom layer deposition centerline at 0.5 * layer height above the build plate
    let z0 = 0.5 * layer_height;
    let mut bottom_polys: Vec<Polyline> = Vec::new();
    let mut x = min_xy + edge_margin;
    while x <= max_xy - edge_margin + 1e-6 {
        bottom_polys.push(Polyline {
            points: vec![Vec3::new(x, min_xy + edge_margin, z0), Vec3::new(x, max_xy - edge_margin, z0)],
            radius: preview_radius,
        });
        x += spacing;
    }
    layers.push(FDMLayer { operations: polylines_to_ops(&bottom_polys, line_width_mm, layer_height) });

    // Inner layers: square perimeters (one loop per layer)
    for li in 1..(num_layers.saturating_sub(1)) {
        // Deposition centerline at (li + 0.5) * h
        let z = (li as f32 + 0.5) * layer_height;
        let v0 = Vec3::new(min_xy, min_xy, z);
        let v1 = Vec3::new(max_xy, min_xy, z);
        let v2 = Vec3::new(max_xy, max_xy, z);
        let v3 = Vec3::new(min_xy, max_xy, z);
        let polys = vec![Polyline { points: vec![v0, v1, v2, v3, v0], radius: preview_radius }];
        layers.push(FDMLayer { operations: polylines_to_ops(&polys, line_width_mm, layer_height) });
    }

    // Top layer: solid infill with lines along X (sweeping Y)
    // Top layer deposition centerline at (last + 0.5) * h
    let z_top = (num_layers.saturating_sub(1)) as f32 * layer_height + 0.5 * layer_height;
    let mut top_polys: Vec<Polyline> = Vec::new();
    let mut y = min_xy + edge_margin;
    while y <= max_xy - edge_margin + 1e-6 {
        top_polys.push(Polyline {
            points: vec![Vec3::new(min_xy + edge_margin, y, z_top), Vec3::new(max_xy - edge_margin, y, z_top)],
            radius: preview_radius,
        });
        y += spacing;
    }
    layers.push(FDMLayer { operations: polylines_to_ops(&top_polys, line_width_mm, layer_height) });

    let mut path = FDMPath { layers };
    let _ = path.nearest_neighbor_order(true);
    if o.enable_retractions { path.insert_simple_retractions(o.retract_length, o.unretract_extra); }
    path
}

pub fn generate_hollow_cube(side: f32, layer_height: f32, line_radius: f32) -> FDMPath {
    generate_hollow_cube_with(&HollowCubeOptions {
        side: Length::new::<millimeter>(side),
        layer_height: Length::new::<millimeter>(layer_height),
        line_width: Length::new::<millimeter>(line_radius * 2.0),
        ..Default::default()
    })
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GyroidOptions {
    pub side: Length,
    pub layer_height: Length,
    pub line_width: Length,
    pub density: f32,
    pub iso_level: f32,
    pub grid_resolution: usize,
    // Exterior cube perimeter toggles (per face)
    // XY faces
    pub perimeter_bottom: bool, // -Z
    pub perimeter_top: bool,    // +Z
    // Side faces (edges per layer)
    pub perimeter_neg_x: bool,  // x = min
    pub perimeter_pos_x: bool,  // x = max
    pub perimeter_neg_y: bool,  // y = min
    pub perimeter_pos_y: bool,  // y = max
    // Top/Bottom face infill parameters
    /// Spacing between parallel line segments on top/bottom faces.
    /// Distance in mm for top/bottom infill spacing.
    pub face_fill_spacing: Length,
    /// How far the top/bottom infill lines extend beyond the cube boundary
    /// to overlap/intersect with exterior side edges.
    pub face_overlap: Length,
    // Sequencing controls
    pub enable_retractions: bool,
    pub retract_length: Length,
    pub unretract_extra: Length,
}

impl Default for GyroidOptions {
    fn default() -> Self {
        Self {
            side: Length::new::<millimeter>(20.0),
            layer_height: Length::new::<millimeter>(0.20),
            line_width: Length::new::<millimeter>(0.2),
            density: 2.0,
            iso_level: 0.0,
            grid_resolution: 64,
            perimeter_bottom: false,
            perimeter_top: false,
            perimeter_neg_x: false,
            perimeter_pos_x: false,
            perimeter_neg_y: false,
            perimeter_pos_y: false,
            // Defaults derived from the default line_width (0.012):
            // spacing ≈ 2.5 * width, overlap ≈ 0.5 * width
            face_fill_spacing: Length::new::<millimeter>(0.2 * 2.5),
            face_overlap: Length::new::<millimeter>(0.2 * 0.5),
            enable_retractions: false,
            retract_length: Length::new::<millimeter>(0.8),
            unretract_extra: Length::new::<millimeter>(0.0),
        }
    }
}

pub fn generate_gyroid_cube_with(o: &GyroidOptions) -> FDMPath {
    let side = o.side.get::<millimeter>();
    let half = 0.5 * side;
    let min_xy = -half;
    let max_xy = half;

    let total_height = side;
    let num_layers = (total_height / o.layer_height.get::<millimeter>())
        .round()
        .max(1.0) as usize;

    // Spatial frequency: density ≈ number of cells per side.
    // k = 2π * density / side gives that many periods across the cube.
    let k = std::f32::consts::TAU * o.density / side.max(1e-6);

    // 2D grid resolution for marching squares. Increase for smoother curves.
    let nx = o.grid_resolution;
    let ny = o.grid_resolution;

    let dx = (max_xy - min_xy) / nx as f32;
    let dy = (max_xy - min_xy) / ny as f32;

    let mut layers = Vec::with_capacity(num_layers);

    let line_width_mm = o.line_width.get::<millimeter>();
    let layer_height_mm = o.layer_height.get::<millimeter>();

    for li in 0..num_layers {
        // Deposition centerline Z for this layer
        let z = (li as f32 + 0.5) * layer_height_mm;
        let is_bottom_layer = li == 0;
        let is_top_layer = li + 1 == num_layers;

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
            o.iso_level,
        );

        // We'll collect different classes of polylines separately so we can
        // control ordering (e.g., perimeter first on first layer).
        let mut infill_polys: Vec<Polyline> = Vec::new();
        let mut side_perimeter_polys: Vec<Polyline> = Vec::new();
        let mut face_fill_polys: Vec<Polyline> = Vec::new();

        // Optionally suppress gyroid infill on the very bottom/top layers when
        // solid faces are enabled. This prevents double coverage where solid
        // face fill is already generated.
        let skip_gyroid_here = (is_bottom_layer && o.perimeter_bottom) || (is_top_layer && o.perimeter_top);
        if !skip_gyroid_here {
            for contour in contours {
                if contour.len() < 2 { continue; }
                let mut points = Vec::with_capacity(contour.len());
                for (x, y) in contour {
                    points.push(Vec3::new(x, y, z));
                }
                // Accept both open and closed polylines; drop trivial ones
                if points.len() >= 2 {
                    infill_polys.push(Polyline { points, radius: 0.5 * line_width_mm });
                }
            }
        }

        // Add exterior cube perimeter per face
        // Side faces are represented as single edges per layer along the boundary.
        // Bottom/top faces are represented as parallel line segments a configurable spacing apart.
        let v_min_x = min_xy;
        let v_max_x = max_xy;
        let v_min_y = min_xy;
        let v_max_y = max_xy;

        // Side edges: stitch enabled edges contiguously around the rectangle
        // in clockwise order so corners are routed without breaks.
        // Vertices clockwise: v0 (min_x,min_y), v1 (max_x,min_y),
        // v2 (max_x,max_y), v3 (min_x,max_y)
        let v0 = Vec3::new(v_min_x, v_min_y, z);
        let v1 = Vec3::new(v_max_x, v_min_y, z);
        let v2 = Vec3::new(v_max_x, v_max_y, z);
        let v3 = Vec3::new(v_min_x, v_max_y, z);
        // Edge enable flags in clockwise sequence: bottom, right, top, left
        let edges_enabled = [o.perimeter_neg_y, o.perimeter_pos_x, o.perimeter_pos_y, o.perimeter_neg_x];
        // Precompute start and end vertices for edges 0..3 (clockwise)
        let start_vs = [v0, v1, v2, v3];
        let end_vs =   [v1, v2, v3, v0];
        let all_false = !edges_enabled.iter().any(|&b| b);
        if !all_false {
            // If all four are enabled, emit a single closed loop
            if edges_enabled.iter().all(|&b| b) {
                let mut pts = Vec::with_capacity(5);
                pts.push(start_vs[0]);
                for e in 0..4 { pts.push(end_vs[e]); }
                side_perimeter_polys.push(Polyline { points: pts, radius: 0.5 * line_width_mm });
            } else {
                // Find groups of consecutive enabled edges in circular array
                for i in 0..4 {
                    let prev = (i + 3) % 4;
                    if edges_enabled[i] && !edges_enabled[prev] {
                        // Start of a run
                        let mut len = 0usize;
                        while edges_enabled[(i + len) % 4] { len += 1; if len == 4 { break; } }
                        let mut pts = Vec::with_capacity(len + 1);
                        pts.push(start_vs[i]);
                        for m in 0..len {
                            let e = (i + m) % 4;
                            pts.push(end_vs[e]);
                        }
                        if pts.len() >= 2 {
                            side_perimeter_polys.push(Polyline { points: pts, radius: 0.5 * line_width_mm });
                        }
                    }
                }
            }
        }

        // Top/Bottom face fill as parallel lines with overlap
        // is_bottom_layer / is_top_layer already computed above
        let mut spacing = o.face_fill_spacing.get::<millimeter>().max(0.0);
        if spacing <= 1e-6 { spacing = 1e-3; }
        let mut overlap = o.face_overlap.get::<millimeter>().max(0.0);
        // Avoid absurdly large overhangs
        let max_ol = 0.25 * side;
        if overlap > max_ol { overlap = max_ol; }

        // Bottom: lines parallel to Y, sweeping along X
        if is_bottom_layer && o.perimeter_bottom {
            let width_x = v_max_x - v_min_x;
            if spacing >= width_x {
                // Ensure at least one centered line when spacing exceeds side
                let x = 0.5 * (v_min_x + v_max_x);
                face_fill_polys.push(Polyline {
                    points: vec![
                        Vec3::new(x, v_min_y - overlap, z),
                        Vec3::new(x, v_max_y + overlap, z),
                    ],
                    radius: 0.5 * line_width_mm,
                });
            } else {
                let mut x = v_min_x;
                while x <= v_max_x + 1e-6 {
                    face_fill_polys.push(Polyline {
                        points: vec![
                            Vec3::new(x, v_min_y - overlap, z),
                            Vec3::new(x, v_max_y + overlap, z),
                        ],
                        radius: 0.5 * line_width_mm,
                    });
                    x += spacing;
                }
            }
        }
        // Top: lines parallel to X, sweeping along Y
        if is_top_layer && o.perimeter_top {
            let width_y = v_max_y - v_min_y;
            if spacing >= width_y {
                // Ensure at least one centered line when spacing exceeds side
                let y = 0.5 * (v_min_y + v_max_y);
                face_fill_polys.push(Polyline {
                    points: vec![
                        Vec3::new(v_min_x - overlap, y, z),
                        Vec3::new(v_max_x + overlap, y, z),
                    ],
                    radius: 0.5 * line_width_mm,
                });
            } else {
                let mut y = v_min_y;
                while y <= v_max_y + 1e-6 {
                    face_fill_polys.push(Polyline {
                        points: vec![
                            Vec3::new(v_min_x - overlap, y, z),
                            Vec3::new(v_max_x + overlap, y, z),
                        ],
                        radius: 0.5 * line_width_mm,
                    });
                    y += spacing;
                }
            }
        }

        // Order polylines for this layer:
        // - On the bottom layer, emit side perimeters first so infill sticks to them.
        // - Otherwise, preserve previous ordering: infill, then side perimeters, then face fills.
        let mut polylines: Vec<Polyline> = Vec::new();
        if is_bottom_layer {
            polylines.extend(side_perimeter_polys);
            polylines.extend(infill_polys);
            polylines.extend(face_fill_polys);
        } else {
            polylines.extend(infill_polys);
            polylines.extend(side_perimeter_polys);
            polylines.extend(face_fill_polys);
        }

        layers.push(FDMLayer { operations: polylines_to_ops(&polylines, line_width_mm, layer_height_mm) });
    }

    let mut path = FDMPath { layers };
    let _ = path.nearest_neighbor_order(true);
    if o.enable_retractions { path.insert_simple_retractions(o.retract_length, o.unretract_extra); }
    path
}

pub fn generate_gyroid_cube(
    side: f32,
    layer_height: f32,
    line_radius: f32,
    density: f32,
    iso_level: f32,
) -> FDMPath {
    let opts = GyroidOptions {
        side: Length::new::<millimeter>(side),
        layer_height: Length::new::<millimeter>(layer_height),
        line_width: Length::new::<millimeter>(line_radius * 2.0),
        density,
        iso_level,
        ..Default::default()
    };
    generate_gyroid_cube_with(&opts)
}

// ---------------------- Random Lines (Poisson) Cube ----------------------

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct RandomLinesOptions {
    pub side_x: Length,
    pub side_y: Length,
    pub side_z: Length,
    pub layer_height: Length,
    pub line_width: Length,
    /// Poisson rate (expected lines per 1.0 unit) along the injection axis.
    pub density: f32,
    /// Deterministic seed for RNG.
    pub seed: u64,

    // Exterior cube perimeter toggles (per face), same semantics as GyroidOptions
    pub perimeter_bottom: bool, // -Z
    pub perimeter_top: bool,    // +Z
    pub perimeter_neg_x: bool,  // x = min
    pub perimeter_pos_x: bool,  // x = max
    pub perimeter_neg_y: bool,  // y = min
    pub perimeter_pos_y: bool,  // y = max

    /// When enabled, alternately omit side walls based on infill orientation:
    /// - On layers with X-spanning infill lines, omit the Y-spanning walls (±X faces).
    /// - On layers with Y-spanning infill lines, omit the X-spanning walls (±Y faces).
    /// In those layers, infill lines will extend slightly into the omitted wall region
    /// to adhere to the perimeter below.
    pub alternate_omit_side_walls: bool,

    // Top/Bottom face infill parameters (parallel line fill)
    pub face_fill_spacing: Length,
    pub face_overlap: Length,
    // Sequencing controls
    pub enable_retractions: bool,
    pub retract_length: Length,
    pub unretract_extra: Length,
}

impl Default for RandomLinesOptions {
    fn default() -> Self {
        Self {
            side_x: Length::new::<millimeter>(20.0),
            side_y: Length::new::<millimeter>(20.0),
            side_z: Length::new::<millimeter>(20.0),
            layer_height: Length::new::<millimeter>(0.20),
            line_width: Length::new::<millimeter>(0.20),
            density: 0.02, // lines per mm (approx.)
            seed: 1,
            perimeter_bottom: false,
            perimeter_top: false,
            perimeter_neg_x: false,
            perimeter_pos_x: false,
            perimeter_neg_y: false,
            perimeter_pos_y: false,
            alternate_omit_side_walls: false,
            // defaults related to line_width above
            face_fill_spacing: Length::new::<millimeter>(0.2),
            face_overlap: Length::new::<millimeter>(0.03),
            enable_retractions: false,
            retract_length: Length::new::<millimeter>(0.8),
            unretract_extra: Length::new::<millimeter>(0.0),
        }
    }
}

// Small deterministic RNG (SplitMix64) for WASM-compat and no external deps
#[derive(Clone, Debug)]
struct SplitMix64 { state: u64 }
impl SplitMix64 {
    fn new(seed: u64) -> Self { Self { state: seed } }
    fn next_u64(&mut self) -> u64 {
        let mut z = { self.state = self.state.wrapping_add(0x9E3779B97F4A7C15); self.state };
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn next_f32(&mut self) -> f32 {
        // Map to (0,1). Use 24 bits mantissa for f32
        let v = (self.next_u64() >> 40) as u32; // 24 bits
        ((v as f32) + 0.5) / ((1u32 << 24) as f32)
    }
}

/// Generate a rectangular prism with alternating layers of straight-line infill
/// placed via a 1D Poisson process along the orthogonal axis.
/// Layer 0: lines span X at random Y positions; Layer 1: span Y at random X; and so on.
/// Perimeter/face-fill/ordering logic mirrors the gyroid generator.
pub fn generate_random_lines_cube_with(o: &RandomLinesOptions) -> FDMPath {
    let side_x = o.side_x.get::<millimeter>();
    let side_y = o.side_y.get::<millimeter>();
    let side_z = o.side_z.get::<millimeter>();
    let layer_h = o.layer_height.get::<millimeter>();
    let line_width_mm = o.line_width.get::<millimeter>();
    let preview_r = 0.5 * line_width_mm;
    let face_spacing = o.face_fill_spacing.get::<millimeter>();
    let face_overlap = o.face_overlap.get::<millimeter>();

    let half_x = 0.5 * side_x;
    let half_y = 0.5 * side_y;
    let min_x = -half_x;
    let max_x = half_x;
    let min_y = -half_y;
    let max_y = half_y;

    let total_height = side_z.max(0.0);
    let num_layers = (total_height / layer_h).round().max(1.0) as usize;

    let mut layers = Vec::with_capacity(num_layers);

    for li in 0..num_layers {
        // Deposition centerline for this layer
        let z = (li as f32 + 0.5) * layer_h;
        let is_bottom_layer = li == 0;
        let is_top_layer = li + 1 == num_layers;

        // Collect different classes to control ordering
        let mut infill_polys: Vec<Polyline> = Vec::new();
        let mut side_perimeter_polys: Vec<Polyline> = Vec::new();
        let mut face_fill_polys: Vec<Polyline> = Vec::new();

        // Orientation this layer and side-wall omission logic
        let is_x_line_layer = (li % 2) == 0; // even: X-spanning infill; odd: Y-spanning infill
        // Local copy of enabled side edges in clockwise order: bottom(-Y), right(+X), top(+Y), left(-X)
        let mut edges_enabled = [
            o.perimeter_neg_y,
            o.perimeter_pos_x,
            o.perimeter_pos_y,
            o.perimeter_neg_x,
        ];
        // Side-overlap distance for extending infill into the perimeter region when omitted
        let mut side_overlap = face_overlap.max(0.0);
        let side_max_ol = 0.25 * side_x.max(side_y);
        if side_overlap > side_max_ol { side_overlap = side_max_ol; }

        // When enabled, omit opposing walls for the current orientation
        let mut extend_x = false;
        let mut extend_y = false;
        if o.alternate_omit_side_walls {
            if is_x_line_layer {
                // Omit Y-spanning walls: ±X faces (indices 1 and 3)
                edges_enabled[1] = false; // +X
                edges_enabled[3] = false; // -X
                extend_x = true; // extend X-spanning infill into the omitted region
            } else {
                // Omit X-spanning walls: ±Y faces (indices 0 and 2)
                edges_enabled[0] = false; // -Y (bottom edge)
                edges_enabled[2] = false; // +Y (top edge)
                extend_y = true; // extend Y-spanning infill into the omitted region
            }
        }

        // Infill: alternate orientation by layer index
        let skip_infill_here = (is_bottom_layer && o.perimeter_bottom) || (is_top_layer && o.perimeter_top);
        if !skip_infill_here {
            let lambda = o.density.max(0.0);
            if lambda > 0.0 {
                // Mix seed with layer index and orientation
                let orient_flag = (li as u64) & 1;
                let seed = o.seed ^ (li as u64).wrapping_mul(0xA0761D6478BD642F) ^ (orient_flag.wrapping_mul(0xE7037ED1A0B428DB));
                let mut rng = SplitMix64::new(seed);
                // Exponential inter-arrival gaps: gap ~ Exp(lambda)
                let exp_gap = |rng: &mut SplitMix64, rate: f32| -> f32 {
                    let mut u = rng.next_f32();
                    if u <= 0.0 { u = 1e-7; }
                    if u >= 1.0 { u = 1.0 - 1e-7; }
                    -u.ln() / rate
                };

                if is_x_line_layer {
                    // Even layers: span X, random Y injection
                    let mut y = min_y;
                    // Start at random offset from min
                    y += exp_gap(&mut rng, lambda);
                    while y <= max_y + 1e-6 {
                        let x0 = if extend_x { min_x - side_overlap } else { min_x };
                        let x1 = if extend_x { max_x + side_overlap } else { max_x };
                        infill_polys.push(Polyline {
                            points: vec![Vec3::new(x0, y, z), Vec3::new(x1, y, z)],
                            radius: preview_r,
                        });
                        y += exp_gap(&mut rng, lambda);
                    }
                } else {
                    // Odd layers: span Y, random X injection
                    let mut x = min_x;
                    x += exp_gap(&mut rng, lambda);
                    while x <= max_x + 1e-6 {
                        let y0 = if extend_y { min_y - side_overlap } else { min_y };
                        let y1 = if extend_y { max_y + side_overlap } else { max_y };
                        infill_polys.push(Polyline {
                            points: vec![Vec3::new(x, y0, z), Vec3::new(x, y1, z)],
                            radius: preview_r,
                        });
                        x += exp_gap(&mut rng, lambda);
                    }
                }
            }
        }

        // Side perimeters (clockwise contiguous stitching) — same as gyroid path
        let v0 = Vec3::new(min_x, min_y, z);
        let v1 = Vec3::new(max_x, min_y, z);
        let v2 = Vec3::new(max_x, max_y, z);
        let v3 = Vec3::new(min_x, max_y, z);
        let start_vs = [v0, v1, v2, v3];
        let end_vs = [v1, v2, v3, v0];
        let all_false = !edges_enabled.iter().any(|&b| b);
        if !all_false {
            if edges_enabled.iter().all(|&b| b) {
                let mut pts = Vec::with_capacity(5);
                pts.push(start_vs[0]);
                for e in 0..4 { pts.push(end_vs[e]); }
                side_perimeter_polys.push(Polyline { points: pts, radius: preview_r });
            } else {
                for i in 0..4 {
                    let prev = (i + 3) % 4;
                    if edges_enabled[i] && !edges_enabled[prev] {
                        let mut len = 0usize;
                        while edges_enabled[(i + len) % 4] { len += 1; if len == 4 { break; } }
                        let mut pts = Vec::with_capacity(len + 1);
                        pts.push(start_vs[i]);
                        for m in 0..len {
                            let e = (i + m) % 4;
                            pts.push(end_vs[e]);
                        }
                        if pts.len() >= 2 { side_perimeter_polys.push(Polyline { points: pts, radius: preview_r }); }
                    }
                }
            }
        }

        // If we're omitting side walls this layer, extend the remaining
        // perimeter runs by a small amount along their span axis so they
        // intersect the (now-missing) wall below for adhesion.
        if o.alternate_omit_side_walls && (extend_x || extend_y) {
            for poly in &mut side_perimeter_polys {
                if poly.points.len() < 2 { continue; }
                let n = poly.points.len();
                // Skip closed loops
                let first = poly.points[0];
                let last = poly.points[n - 1];
                if (last - first).length() < 1e-6 { continue; }

                // Extend the first endpoint opposite to the first segment direction
                let d0 = poly.points[1] - poly.points[0];
                if extend_x && d0.x.abs() >= d0.y.abs() && d0.x.abs() > 1e-9 {
                    poly.points[0].x -= d0.x.signum() * side_overlap;
                } else if extend_y && d0.y.abs() >= d0.x.abs() && d0.y.abs() > 1e-9 {
                    poly.points[0].y -= d0.y.signum() * side_overlap;
                }

                // Extend the last endpoint along the last segment direction
                let dn = poly.points[n - 1] - poly.points[n - 2];
                if extend_x && dn.x.abs() >= dn.y.abs() && dn.x.abs() > 1e-9 {
                    poly.points[n - 1].x += dn.x.signum() * side_overlap;
                } else if extend_y && dn.y.abs() >= dn.x.abs() && dn.y.abs() > 1e-9 {
                    poly.points[n - 1].y += dn.y.signum() * side_overlap;
                }
            }
        }

        // Top/Bottom face fill (parallel lines) — same as gyroid, adapted to rect extents
        let mut spacing = face_spacing.max(0.0);
        if spacing <= 1e-6 { spacing = 1e-3; }
        let mut overlap = face_overlap.max(0.0);
        let max_ol = 0.25 * side_x.max(side_y);
        if overlap > max_ol { overlap = max_ol; }

        if is_bottom_layer && o.perimeter_bottom {
            // Lines parallel to Y, sweeping along X
            let width_x = max_x - min_x;
            if spacing >= width_x {
                let x = 0.5 * (min_x + max_x);
                face_fill_polys.push(Polyline {
                    points: vec![Vec3::new(x, min_y - overlap, z), Vec3::new(x, max_y + overlap, z)],
                    radius: preview_r,
                });
            } else {
                let mut x = min_x;
                while x <= max_x + 1e-6 {
                    face_fill_polys.push(Polyline {
                        points: vec![Vec3::new(x, min_y - overlap, z), Vec3::new(x, max_y + overlap, z)],
                        radius: preview_r,
                    });
                    x += spacing;
                }
            }
        }
        if is_top_layer && o.perimeter_top {
            // Lines parallel to X, sweeping along Y
            let width_y = max_y - min_y;
            if spacing >= width_y {
                let y = 0.5 * (min_y + max_y);
                face_fill_polys.push(Polyline {
                    points: vec![Vec3::new(min_x - overlap, y, z), Vec3::new(max_x + overlap, y, z)],
                    radius: preview_r,
                });
            } else {
                let mut y = min_y;
                while y <= max_y + 1e-6 {
                    face_fill_polys.push(Polyline {
                        points: vec![Vec3::new(min_x - overlap, y, z), Vec3::new(max_x + overlap, y, z)],
                        radius: preview_r,
                    });
                    y += spacing;
                }
            }
        }

        // Ordering: bottom layer => side perimeters first, then infill, then face fills.
        // Otherwise: infill, side perimeters, face fills (same as gyroid).
        let mut polylines: Vec<Polyline> = Vec::new();
        if is_bottom_layer {
            polylines.extend(side_perimeter_polys);
            polylines.extend(infill_polys);
            polylines.extend(face_fill_polys);
        } else {
            polylines.extend(infill_polys);
            polylines.extend(side_perimeter_polys);
            polylines.extend(face_fill_polys);
        }

        layers.push(FDMLayer { operations: polylines_to_ops(&polylines, line_width_mm, layer_h) });
    }

    let mut path = FDMPath { layers };
    let _ = path.nearest_neighbor_order(true);
    if o.enable_retractions { path.insert_simple_retractions(o.retract_length, o.unretract_extra); }
    path
}

pub fn generate_random_lines_cube(
    side_x: f32,
    side_y: f32,
    side_z: f32,
    layer_height: f32,
    line_radius: f32,
    density: f32,
    seed: u64,
) -> FDMPath {
    let opts = RandomLinesOptions {
        side_x: Length::new::<millimeter>(side_x),
        side_y: Length::new::<millimeter>(side_y),
        side_z: Length::new::<millimeter>(side_z),
        layer_height: Length::new::<millimeter>(layer_height),
        line_width: Length::new::<millimeter>(line_radius * 2.0),
        density,
        seed,
        ..Default::default()
    };
    generate_random_lines_cube_with(&opts)
}

// ---------------------- Wavy Edges (Poisson) Cube ----------------------

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub enum WavySamplingMode {
    /// Classic Poisson process along the injection axis using exponential gaps.
    Poisson { density: f32, seed: u64 },
    /// Fixed number of members per mm in the injection window. For a window of
    /// length L, places round(n_per_mm * L) members uniformly at random.
    FixedCountPerMm { members_per_mm: f32, seed: u64 },
    /// New rotation-based sampling: lines placed on a regular grid with period P,
    /// offset each layer by `offset_step`, with a base phase `base_offset`.
    /// All three are distances (mm).
    Rotation {
        period: Length,
        offset_step: Length,
        base_offset: Length,
    },
}

impl Default for WavySamplingMode {
    fn default() -> Self {
        WavySamplingMode::Poisson { density: 0.02, seed: 1 }
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct WavyPoissonOptions {
    pub side_x: Length,
    pub side_y: Length,
    pub side_z: Length,
    pub layer_height: Length,
    pub line_width: Length,
    /// When false, do not generate sinusoidal side perimeters; infill will still be
    /// generated (straight or wavy inner depending on `wavy_inner_lines`).
    pub enable_sinusoidal_perimeters: bool,
    /// Infill sampling mode: Poisson (rate) or FixedCountPerMm (budget).
    pub sampling_mode: WavySamplingMode,

    /// Sinusoid amplitude (mm) orthogonal to each edge.
    pub amplitude: Length,
    /// Horizontal spatial frequencies (cycles per mm) for X- and Y-spanning edges.
    pub freq_x_cyc_per_unit: f32,
    pub freq_y_cyc_per_unit: f32,
    /// Vertical phase advance: cycles per mm of Z (turns/mm).
    pub vert_phase_cyc_per_unit: f32,
    /// Sampling density: samples per full sine cycle when discretizing curves.
    pub samples_per_cycle: f32,

    // Top/Bottom face toggles and fill parameters
    pub perimeter_bottom: bool,
    pub perimeter_top: bool,
    pub face_fill_spacing: Length,
    pub face_overlap: Length,
    /// Flow multipliers
    /// Applies to exterior side perimeters
    pub perimeter_flow_mult: f32,
    /// Applies to interior infill (Poisson or wavy inner)
    pub infill_flow_mult: f32,
    /// Applies to top/bottom solid face stripes
    pub top_bottom_flow_mult: f32,
    /// When true, inner infill lines are sinusoidal with the same frequency
    /// and phase as the perimeters in that layer; keepout is ignored.
    pub wavy_inner_lines: bool,

    // Infill span bracing (based on previous layer supports)
    /// When enabled, straight infill lines are broken into present/absent spans
    /// using brace points from intersections with the previous layer's supports.
    #[serde(default)]
    pub enable_span_bracing: bool,
    /// Include previous layer's infill lines as supports when computing braces.
    #[serde(default)]
    pub include_prev_infill_as_support: bool,
    /// Include previous layer's side perimeters as supports when computing braces.
    #[serde(default)]
    pub include_prev_perimeters_as_support: bool,
    /// Number of consecutive spans to keep (print) before turning off, in the on/off pattern.
    #[serde(default)]
    pub brace_on_count: u32,
    /// Number of consecutive spans to skip (not print) after an on run.
    #[serde(default)]
    pub brace_off_count: u32,
    /// If true, the first span starts as present; otherwise absent. Adjacent lines may flip.
    #[serde(default)]
    pub brace_start_present_first: bool,
    /// If true, adjacent parallel lines on the same layer alternate the starting parity.
    #[serde(default)]
    pub brace_alternate_parity_between_lines: bool,
    /// Minimum printable span length (mm); shorter present spans are dropped.
    #[serde(default)]
    pub brace_min_span: Length,
    /// Merge brace points closer than this tolerance (mm) when building spans.
    #[serde(default)]
    pub brace_merge_tolerance: Length,
    /// Extend each kept span by this amount (mm) on both sides, clamped to bounds.
    #[serde(default)]
    pub brace_span_extension: Length,
    // Sequencing controls
    pub enable_retractions: bool,
    pub retract_length: Length,
    pub unretract_extra: Length,
    // Z-hop controls (generator-inserted moves)
    /// If true, insert a travel to a height above the start of each stroke before printing it.
    pub enable_zhop_in: bool,
    /// Z height delta in mm for the in-hop (added to the layer Z).
    pub zhop_in: Length,
    /// If true, insert a travel to a height above the end of each stroke after printing it.
    pub enable_zhop_out: bool,
    /// Z height delta in mm for the out-hop (added to the layer Z).
    pub zhop_out: Length,
}

/// Wrapper over all generator option types so we can persist/serialize which
/// generator produced the current path and with what parameters.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(tag = "generator", content = "options")]
pub enum GeneratorOptions {
    Gyroid(GyroidOptions),
    HollowCube(HollowCubeOptions),
    RandomLines(RandomLinesOptions),
    WavyPoisson(WavyPoissonOptions),
}

impl Default for WavyPoissonOptions {
    fn default() -> Self {
        Self {
            side_x: Length::new::<millimeter>(20.0),
            side_y: Length::new::<millimeter>(20.0),
            side_z: Length::new::<millimeter>(20.0),
            layer_height: Length::new::<millimeter>(0.20),
            line_width: Length::new::<millimeter>(0.20),
            enable_sinusoidal_perimeters: true,
            sampling_mode: WavySamplingMode::Poisson { density: 0.02, seed: 1 },
            amplitude: Length::new::<millimeter>(0.3),
            freq_x_cyc_per_unit: 0.5, // cycles per unit along X edges
            freq_y_cyc_per_unit: 0.5, // cycles per unit along Y edges
            vert_phase_cyc_per_unit: 0.5, // quarter turn per unit Z by default
            samples_per_cycle: 24.0,
            perimeter_bottom: false,
            perimeter_top: false,
            face_fill_spacing: Length::new::<millimeter>(0.2),
            face_overlap: Length::new::<millimeter>(0.03),
            perimeter_flow_mult: 1.0,
            infill_flow_mult: 1.0,
            top_bottom_flow_mult: 1.0,
            wavy_inner_lines: false,
            enable_span_bracing: true,
            include_prev_infill_as_support: true,
            include_prev_perimeters_as_support: true,
            brace_on_count: 1,
            brace_off_count: 1,
            brace_start_present_first: true,
            brace_alternate_parity_between_lines: true,
            brace_min_span: Length::new::<millimeter>(0.40),
            brace_merge_tolerance: Length::new::<millimeter>(0.05),
            brace_span_extension: Length::new::<millimeter>(0.20),
            enable_retractions: false,
            retract_length: Length::new::<millimeter>(0.8),
            unretract_extra: Length::new::<millimeter>(0.0),
            enable_zhop_in: false,
            zhop_in: Length::new::<millimeter>(0.4),
            enable_zhop_out: false,
            zhop_out: Length::new::<millimeter>(0.4),
        }
    }
}

/// Generate a rectangular prism whose exterior side edges are sinusoidal and
/// alternate which pair is present each layer, while infill lines are placed
/// via a 1D Poisson process and clipped to the previous layer's edge positions.
pub fn generate_wavy_poisson_cube_with(o: &WavyPoissonOptions) -> FDMPath {
    let side_x = o.side_x.get::<millimeter>();
    let side_y = o.side_y.get::<millimeter>();
    let side_z = o.side_z.get::<millimeter>();
    let layer_h = o.layer_height.get::<millimeter>();
    let line_width_mm = o.line_width.get::<millimeter>();
    let line_r = 0.5 * line_width_mm;
    let amplitude = o.amplitude.get::<millimeter>();
    let face_spacing = o.face_fill_spacing.get::<millimeter>();
    let face_overlap = o.face_overlap.get::<millimeter>();

    let half_x = 0.5 * side_x;
    let half_y = 0.5 * side_y;
    let min_x = -half_x;
    let max_x = half_x;
    let min_y = -half_y;
    let max_y = half_y;

    let total_height = side_z.max(0.0);
    let num_layers = (total_height / layer_h).round().max(1.0) as usize;

    // Helper: we now use a unified phase per layer for all edges/stripes so
    // crests line up around the perimeter (no per-edge phase offsets).
    let two_pi: f32 = std::f32::consts::TAU;

    // Sampling counts per edge based on cycles across that edge.
    let samples_for_cycles = |cycles: f32, spp: f32| -> usize {
        let c = cycles.max(0.0);
        let n = (spp.max(4.0) * c).ceil() as usize;
        n.max(16)
    };

    let mut layers = Vec::with_capacity(num_layers);

    // Cache previous layer supports for span bracing
    let mut prev_infill_supports: Vec<Polyline> = Vec::new();
    let mut prev_perimeter_supports: Vec<Polyline> = Vec::new();

    for li in 0..num_layers {
        let z = li as f32 * layer_h + 0.5 * layer_h;
        let is_bottom_layer = li == 0;
        let is_top_layer = li + 1 == num_layers;

        // Phase accumulated with Z in turns, then converted to radians where needed
        let phase_turns_z = o.vert_phase_cyc_per_unit * z;
        // Amplitude shorthand used by side borders and face-fill stripes
        let amp = amplitude;

        // Orientation this layer
        let is_x_line_layer = (li % 2) == 0; // even: X-spanning infill; odd: Y-spanning

        // Side-overlap distance for extending into omitted region when applicable
        let mut side_overlap = face_overlap.max(0.0);
        let side_max_ol = 0.25 * side_x.max(side_y);
        if side_overlap > side_max_ol { side_overlap = side_max_ol; }

        // We always alternate side-wall omission.
        let extend_x = is_x_line_layer;
        let extend_y = !is_x_line_layer;

        // Collect polylines by category for ordering
        let mut infill_polys: Vec<Polyline> = Vec::new();
        let mut side_perimeter_polys: Vec<Polyline> = Vec::new();
        let mut face_fill_polys: Vec<Polyline> = Vec::new();

        // ---------- Infill, sampling mode selectable; straight lines clip to previous layer edges ----------
        let skip_infill_here = (is_bottom_layer && o.perimeter_bottom) || (is_top_layer && o.perimeter_top);
        if !skip_infill_here {
            // Helper to compute injection window and previous-layer clipping
            let z_prev = if li > 0 { (li as f32 - 1.0) * layer_h } else { z };
            let phase_turns_prev = o.vert_phase_cyc_per_unit * z_prev;
            let orient_flag = (li as u64) & 1;

            // Helpers for span bracing (only for straight inner lines)
            let tol = o.brace_merge_tolerance.get::<millimeter>().abs();
            let min_span = o.brace_min_span.get::<millimeter>().max(0.0);
            let ext = o.brace_span_extension.get::<millimeter>().max(0.0);

            // Intersection helpers
            let mut intersections_with_y = |yq: f32| -> Vec<f32> {
                let mut xs: Vec<f32> = Vec::new();
                let select_poly_sets: [&Vec<Polyline>; 2] = [&prev_infill_supports, &prev_perimeter_supports];
                for (ix_set, set) in select_poly_sets.iter().enumerate() {
                    if (ix_set == 0 && !o.include_prev_infill_as_support) || (ix_set == 1 && !o.include_prev_perimeters_as_support) { continue; }
                    for pl in set.iter() {
                        for w in pl.points.windows(2) {
                            let p0 = w[0];
                            let p1 = w[1];
                            let y0 = p0.y; let y1 = p1.y;
                            let ymin = y0.min(y1); let ymax = y0.max(y1);
                            if yq < ymin - 1e-6 || yq > ymax + 1e-6 { continue; }
                            let dy = y1 - y0;
                            if dy.abs() < 1e-9 { continue; }
                            let t = (yq - y0) / dy;
                            if t < -1e-6 || t > 1.0 + 1e-6 { continue; }
                            let x = p0.x + t * (p1.x - p0.x);
                            xs.push(x);
                        }
                    }
                }
                xs
            };
            let mut intersections_with_x = |xq: f32| -> Vec<f32> {
                let mut ys: Vec<f32> = Vec::new();
                let select_poly_sets: [&Vec<Polyline>; 2] = [&prev_infill_supports, &prev_perimeter_supports];
                for (ix_set, set) in select_poly_sets.iter().enumerate() {
                    if (ix_set == 0 && !o.include_prev_infill_as_support) || (ix_set == 1 && !o.include_prev_perimeters_as_support) { continue; }
                    for pl in set.iter() {
                        for w in pl.points.windows(2) {
                            let p0 = w[0];
                            let p1 = w[1];
                            let x0 = p0.x; let x1 = p1.x;
                            let xmin = x0.min(x1); let xmax = x0.max(x1);
                            if xq < xmin - 1e-6 || xq > xmax + 1e-6 { continue; }
                            let dx = x1 - x0;
                            if dx.abs() < 1e-9 { continue; }
                            let t = (xq - x0) / dx;
                            if t < -1e-6 || t > 1.0 + 1e-6 { continue; }
                            let y = p0.y + t * (p1.y - p0.y);
                            ys.push(y);
                        }
                    }
                }
                ys
            };

            // Build on/off span pattern iterator
            let build_spans_from_braces = |mut bounds0: f32, mut bounds1: f32, mut braces: Vec<f32>, start_present: bool, on_count: u32, off_count: u32| -> Vec<(f32, f32)> {
                if bounds0 > bounds1 { std::mem::swap(&mut bounds0, &mut bounds1); }
                // include bounds and brace points within bounds
                braces.retain(|&v| v.is_finite() && v >= bounds0 - 1e-6 && v <= bounds1 + 1e-6);
                // merge tolerance
                braces.sort_by(|a,b| a.partial_cmp(b).unwrap());
                let mut merged: Vec<f32> = Vec::new();
                for v in braces { if merged.last().map_or(true, |last| (v - *last).abs() > tol) { merged.push(v); } }
                let mut pts: Vec<f32> = Vec::with_capacity(merged.len()+2);
                pts.push(bounds0);
                pts.extend(merged.into_iter());
                pts.push(bounds1);
                // produce spans between consecutive points
                let mut out: Vec<(f32,f32)> = Vec::new();
                if pts.len() < 2 { return out; }
                let mut present = start_present;
                let mut on_left = if on_count == 0 { u32::MAX } else { on_count };
                let mut off_left = if off_count == 0 { u32::MAX } else { off_count };
                for w in pts.windows(2) {
                    let a = w[0]; let b = w[1];
                    if present { out.push((a,b)); }
                    // consume one span
                    if present {
                        if on_left > 0 { on_left -= 1; }
                        if on_left == 0 { present = off_count == 0; on_left = if on_count == 0 { u32::MAX } else { on_count }; if off_count != 0 { off_left = off_count; } }
                    } else {
                        if off_left > 0 { off_left -= 1; }
                        if off_left == 0 { present = on_count != 0; off_left = if off_count == 0 { u32::MAX } else { off_count }; if on_count != 0 { on_left = on_count; } }
                    }
                }
                out
            };

            // Extend and filter spans
            let extend_and_filter = |mut spans: Vec<(f32,f32)>, b0: f32, b1: f32| -> Vec<(f32,f32)> {
                if spans.is_empty() { return spans; }
                let mut out: Vec<(f32,f32)> = Vec::new();
                let (lo, hi) = if b0 <= b1 { (b0,b1) } else { (b1,b0) };
                // sort
                spans.sort_by(|a,b| a.0.partial_cmp(&b.0).unwrap());
                let mut cur = (spans[0].0 - ext, spans[0].1 + ext);
                cur.0 = cur.0.max(lo); cur.1 = cur.1.min(hi);
                for s in spans.into_iter().skip(1) {
                    let mut a = s.0 - ext; let mut b = s.1 + ext;
                    if a < lo { a = lo; } if b > hi { b = hi; }
                    if a <= cur.1 + tol { cur.1 = cur.1.max(b); } else { if cur.1 - cur.0 >= min_span { out.push(cur); } cur = (a,b); }
                }
                if cur.1 - cur.0 >= min_span { out.push(cur); }
                out
            };

            // Track parity alternation per layer
            let mut produced_line_count: usize = 0;

            if is_x_line_layer {
                // X-spanning lines; sample Y positions
                let mut keepout = if o.wavy_inner_lines { 0.0 } else { if o.enable_sinusoidal_perimeters { amplitude.abs() } else { 0.0 } };
                let half_extent = 0.5 * (max_y - min_y).max(0.0);
                if keepout > half_extent { keepout = half_extent; }
                let inj_min = (min_y + keepout).min(max_y);
                let inj_max = (max_y - keepout).max(min_y);
                if inj_min + 1e-6 <= inj_max {
                    match &o.sampling_mode {
                        WavySamplingMode::Poisson { density, seed } => {
                            let lambda = (*density).max(0.0);
                            if lambda > 0.0 {
                                let base_seed = (*seed)
                                    ^ (li as u64).wrapping_mul(0xA0761D6478BD642F)
                                    ^ (orient_flag.wrapping_mul(0xE7037ED1A0B428DB));
                                let mut rng = SplitMix64::new(base_seed);
                                let exp_gap = |rng: &mut SplitMix64, rate: f32| -> f32 {
                                    let mut u = rng.next_f32();
                                    if u <= 0.0 { u = 1e-7; }
                                    if u >= 1.0 { u = 1.0 - 1e-7; }
                                    -u.ln() / rate
                                };
                                let mut y = inj_min + exp_gap(&mut rng, lambda);
                                while y <= inj_max + 1e-6 {
                                    if o.wavy_inner_lines {
                                        let cycles_x = o.freq_x_cyc_per_unit * (max_x - min_x);
                                        let n = samples_for_cycles(cycles_x, o.samples_per_cycle);
                                        let x0 = min_x - if extend_x { side_overlap } else { 0.0 };
                                        let x1 = max_x + if extend_x { side_overlap } else { 0.0 };
                                        let mut pts = Vec::with_capacity(n);
                                        for i in 0..n {
                                            let t = i as f32 / (n - 1).max(1) as f32;
                                            let x = x0 + t * (x1 - x0);
                                            let arg = two_pi * (o.freq_x_cyc_per_unit * x + phase_turns_z);
                                            let yw = y + amp * arg.sin();
                                            pts.push(Vec3::new(x, yw, z));
                                        }
                                        infill_polys.push(Polyline { points: pts, radius: line_r });
                                    } else {
                                        // Previous bounds: wavy if perimeters enabled, else straight edges
                                        let (mut x0, mut x1) = if o.enable_sinusoidal_perimeters && li > 0 {
                                            let arg = two_pi * (o.freq_y_cyc_per_unit * y + phase_turns_prev);
                                            let x_left = min_x + amplitude * (arg).sin();
                                            let x_right = max_x + amplitude * (arg).sin();
                                            (x_left - side_overlap, x_right + side_overlap)
                                        } else {
                                            (if extend_x { min_x - side_overlap } else { min_x },
                                             if extend_x { max_x + side_overlap } else { max_x })
                                        };
                                        if o.enable_span_bracing && !o.wavy_inner_lines && li > 0 {
                                            // Build braces from previous layer supports
                                            let mut braces = intersections_with_y(y);
                                            let line_flip = o.brace_alternate_parity_between_lines && (produced_line_count % 2 == 1);
                                            let layer_pair_flip = ((li / 2) & 1) == 1;
                                            let mut start_present = o.brace_start_present_first;
                                            if line_flip { start_present = !start_present; }
                                            if layer_pair_flip { start_present = !start_present; }
                                            let spans = build_spans_from_braces(x0, x1, braces, start_present, o.brace_on_count, o.brace_off_count);
                                            let spans = extend_and_filter(spans, x0, x1);
                                            for (a,b) in spans { infill_polys.push(Polyline { points: vec![Vec3::new(a,y,z), Vec3::new(b,y,z)], radius: line_r }); }
                                        } else {
                                            // li==0 already covered by straight bounds above or bracing disabled
                                            infill_polys.push(Polyline { points: vec![Vec3::new(x0, y, z), Vec3::new(x1, y, z)], radius: line_r });
                                        }
                                        produced_line_count += 1;
                                    }
                                    // Next
                                    let mut rng2 = SplitMix64::new(rng.next_u64());
                                    let gap = {
                                        let mut u = rng2.next_f32();
                                        if u <= 0.0 { u = 1e-7; }
                                        if u >= 1.0 { u = 1.0 - 1e-7; }
                                        -u.ln() / lambda
                                    };
                                    y += gap;
                                }
                            }
                        }
                        WavySamplingMode::FixedCountPerMm { members_per_mm, seed } => {
                            let n_per_mm = (*members_per_mm).max(0.0);
                            let len = (inj_max - inj_min).max(0.0);
                            let k = (n_per_mm * len).round() as usize;
                            if k > 0 {
                                let base_seed = (*seed)
                                    ^ (li as u64).wrapping_mul(0xA0761D6478BD642F)
                                    ^ (orient_flag.wrapping_mul(0xE7037ED1A0B428DB));
                                let mut rng = SplitMix64::new(base_seed ^ 0x9E3779B97F4A7C15);
                                let mut ys: Vec<f32> = (0..k).map(|_| inj_min + rng.next_f32() * (inj_max - inj_min)).collect();
                                ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
                                for &y in &ys {
                                    if o.wavy_inner_lines {
                                        let cycles_x = o.freq_x_cyc_per_unit * (max_x - min_x);
                                        let n = samples_for_cycles(cycles_x, o.samples_per_cycle);
                                        let x0 = min_x - if extend_x { side_overlap } else { 0.0 };
                                        let x1 = max_x + if extend_x { side_overlap } else { 0.0 };
                                        let mut pts = Vec::with_capacity(n);
                                        for i in 0..n {
                                            let t = i as f32 / (n - 1).max(1) as f32;
                                            let x = x0 + t * (x1 - x0);
                                            let arg = two_pi * (o.freq_x_cyc_per_unit * x + phase_turns_z);
                                            let yw = y + amp * arg.sin();
                                            pts.push(Vec3::new(x, yw, z));
                                        }
                                        infill_polys.push(Polyline { points: pts, radius: line_r });
                                    } else {
                                        let (x0, x1) = if o.enable_sinusoidal_perimeters && li > 0 {
                                            let arg = two_pi * (o.freq_y_cyc_per_unit * y + phase_turns_prev);
                                            let x_left = min_x + amplitude * (arg).sin();
                                            let x_right = max_x + amplitude * (arg).sin();
                                            (x_left - side_overlap, x_right + side_overlap)
                                        } else {
                                            (if extend_x { min_x - side_overlap } else { min_x },
                                             if extend_x { max_x + side_overlap } else { max_x })
                                        };
                                        if o.enable_span_bracing && !o.wavy_inner_lines && li > 0 {
                                            let mut braces = intersections_with_y(y);
                                            let line_flip = o.brace_alternate_parity_between_lines && (produced_line_count % 2 == 1);
                                            let layer_pair_flip = ((li / 2) & 1) == 1;
                                            let mut start_present = o.brace_start_present_first;
                                            if line_flip { start_present = !start_present; }
                                            if layer_pair_flip { start_present = !start_present; }
                                            let spans = build_spans_from_braces(x0, x1, braces, start_present, o.brace_on_count, o.brace_off_count);
                                            let spans = extend_and_filter(spans, x0, x1);
                                            for (a,b) in spans { infill_polys.push(Polyline { points: vec![Vec3::new(a,y,z), Vec3::new(b,y,z)], radius: line_r }); }
                                        } else {
                                            infill_polys.push(Polyline { points: vec![Vec3::new(x0, y, z), Vec3::new(x1, y, z)], radius: line_r });
                                        }
                                        produced_line_count += 1;
                                    }
                                }
                            }
                        }
                        WavySamplingMode::Rotation { period, offset_step, base_offset } => {
                            let period = period.get::<millimeter>().abs();
                            if period > 1e-6 {
                                let step = offset_step.get::<millimeter>();
                                let base = base_offset.get::<millimeter>();
                                // shift = base + li*step (phase advance), wrapped to [0, period)
                                let mut shift = base + (li as f32) * step;
                                // wrap shift into [0, period)
                                if period.is_finite() {
                                    shift = shift.rem_euclid(period);
                                }
                                // positions y such that (y + shift) % period == 0 → y = k*period - shift
                                let k_start = ((inj_min + shift) / period).ceil() as i32;
                                let k_end = ((inj_max + shift) / period).floor() as i32;
                                for k in k_start..=k_end {
                                    let y = (k as f32) * period - shift;
                                    if y + 1e-6 < inj_min || y - 1e-6 > inj_max { continue; }
                                    if o.wavy_inner_lines {
                                        let cycles_x = o.freq_x_cyc_per_unit * (max_x - min_x);
                                        let n = samples_for_cycles(cycles_x, o.samples_per_cycle);
                                        let x0 = min_x - if extend_x { side_overlap } else { 0.0 };
                                        let x1 = max_x + if extend_x { side_overlap } else { 0.0 };
                                        let mut pts = Vec::with_capacity(n);
                                        for i in 0..n {
                                            let t = i as f32 / (n - 1).max(1) as f32;
                                            let x = x0 + t * (x1 - x0);
                                            let arg = two_pi * (o.freq_x_cyc_per_unit * x + phase_turns_z);
                                            let yw = y + amp * arg.sin();
                                            pts.push(Vec3::new(x, yw, z));
                                        }
                                        infill_polys.push(Polyline { points: pts, radius: line_r });
                                    } else {
                                        let (x0, x1) = if o.enable_sinusoidal_perimeters && li > 0 {
                                            let arg = two_pi * (o.freq_y_cyc_per_unit * y + phase_turns_prev);
                                            let x_left = min_x + amplitude * (arg).sin();
                                            let x_right = max_x + amplitude * (arg).sin();
                                            (x_left - side_overlap, x_right + side_overlap)
                                        } else {
                                            (if extend_x { min_x - side_overlap } else { min_x },
                                             if extend_x { max_x + side_overlap } else { max_x })
                                        };
                                        if o.enable_span_bracing && !o.wavy_inner_lines && li > 0 {
                                            let mut braces = intersections_with_y(y);
                                            let line_flip = o.brace_alternate_parity_between_lines && (produced_line_count % 2 == 1);
                                            let layer_pair_flip = ((li / 2) & 1) == 1;
                                            let mut start_present = o.brace_start_present_first;
                                            if line_flip { start_present = !start_present; }
                                            if layer_pair_flip { start_present = !start_present; }
                                            let spans = build_spans_from_braces(x0, x1, braces, start_present, o.brace_on_count, o.brace_off_count);
                                            let spans = extend_and_filter(spans, x0, x1);
                                            for (a,b) in spans { infill_polys.push(Polyline { points: vec![Vec3::new(a,y,z), Vec3::new(b,y,z)], radius: line_r }); }
                                        } else {
                                            infill_polys.push(Polyline { points: vec![Vec3::new(x0, y, z), Vec3::new(x1, y, z)], radius: line_r });
                                        }
                                        produced_line_count += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                // Y-spanning lines; sample X positions
                let mut keepout = if o.wavy_inner_lines { 0.0 } else { if o.enable_sinusoidal_perimeters { amplitude.abs() } else { 0.0 } };
                let half_extent = 0.5 * (max_x - min_x).max(0.0);
                if keepout > half_extent { keepout = half_extent; }
                let inj_min = (min_x + keepout).min(max_x);
                let inj_max = (max_x - keepout).max(min_x);
                if inj_min + 1e-6 <= inj_max {
                    match &o.sampling_mode {
                        WavySamplingMode::Poisson { density, seed } => {
                            let lambda = (*density).max(0.0);
                            if lambda > 0.0 {
                                let base_seed = (*seed)
                                    ^ (li as u64).wrapping_mul(0xA0761D6478BD642F)
                                    ^ (orient_flag.wrapping_mul(0xE7037ED1A0B428DB));
                                let mut rng = SplitMix64::new(base_seed);
                                let exp_gap = |rng: &mut SplitMix64, rate: f32| -> f32 {
                                    let mut u = rng.next_f32();
                                    if u <= 0.0 { u = 1e-7; }
                                    if u >= 1.0 { u = 1.0 - 1e-7; }
                                    -u.ln() / rate
                                };
                                let mut x = inj_min + exp_gap(&mut rng, lambda);
                                while x <= inj_max + 1e-6 {
                                    if o.wavy_inner_lines {
                                        let cycles_y = o.freq_y_cyc_per_unit * (max_y - min_y);
                                        let n = samples_for_cycles(cycles_y, o.samples_per_cycle);
                                        let y0 = min_y - if extend_y { side_overlap } else { 0.0 };
                                        let y1 = max_y + if extend_y { side_overlap } else { 0.0 };
                                        let mut pts = Vec::with_capacity(n);
                                        for i in 0..n {
                                            let t = i as f32 / (n - 1).max(1) as f32;
                                            let y = y0 + t * (y1 - y0);
                                            let arg = two_pi * (o.freq_y_cyc_per_unit * y + phase_turns_z);
                                            let xw = x + amp * arg.sin();
                                            pts.push(Vec3::new(xw, y, z));
                                        }
                                        infill_polys.push(Polyline { points: pts, radius: line_r });
                                    } else {
                                        let (mut y0, mut y1) = if o.enable_sinusoidal_perimeters && li > 0 {
                                            let arg = two_pi * (o.freq_x_cyc_per_unit * x + phase_turns_prev);
                                            let y_bottom = min_y + amplitude * (arg).sin();
                                            let y_top = max_y + amplitude * (arg).sin();
                                            (y_bottom - side_overlap, y_top + side_overlap)
                                        } else {
                                            (if extend_y { min_y - side_overlap } else { min_y },
                                             if extend_y { max_y + side_overlap } else { max_y })
                                        };
                                        if o.enable_span_bracing && !o.wavy_inner_lines && li > 0 {
                                            let mut braces = intersections_with_x(x);
                                            let line_flip = o.brace_alternate_parity_between_lines && (produced_line_count % 2 == 1);
                                            let layer_pair_flip = ((li / 2) & 1) == 1;
                                            let mut start_present = o.brace_start_present_first;
                                            if line_flip { start_present = !start_present; }
                                            if layer_pair_flip { start_present = !start_present; }
                                            let spans = build_spans_from_braces(y0, y1, braces, start_present, o.brace_on_count, o.brace_off_count);
                                            let spans = extend_and_filter(spans, y0, y1);
                                            for (a,b) in spans { infill_polys.push(Polyline { points: vec![Vec3::new(x,a,z), Vec3::new(x,b,z)], radius: line_r }); }
                                        } else {
                                            infill_polys.push(Polyline { points: vec![Vec3::new(x, y0, z), Vec3::new(x, y1, z)], radius: line_r });
                                        }
                                        produced_line_count += 1;
                                    }
                                    // Next
                                    let mut rng2 = SplitMix64::new(rng.next_u64());
                                    let gap = {
                                        let mut u = rng2.next_f32();
                                        if u <= 0.0 { u = 1e-7; }
                                        if u >= 1.0 { u = 1.0 - 1e-7; }
                                        -u.ln() / lambda
                                    };
                                    x += gap;
                                }
                            }
                        }
                        WavySamplingMode::FixedCountPerMm { members_per_mm, seed } => {
                            let n_per_mm = (*members_per_mm).max(0.0);
                            let len = (inj_max - inj_min).max(0.0);
                            let k = (n_per_mm * len).round() as usize;
                            if k > 0 {
                                let base_seed = (*seed)
                                    ^ (li as u64).wrapping_mul(0xA0761D6478BD642F)
                                    ^ (orient_flag.wrapping_mul(0xE7037ED1A0B428DB));
                                let mut rng = SplitMix64::new(base_seed ^ 0xD1B54A32D192ED03);
                                let mut xs: Vec<f32> = (0..k).map(|_| inj_min + rng.next_f32() * (inj_max - inj_min)).collect();
                                xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                                for &x in &xs {
                                    if o.wavy_inner_lines {
                                        let cycles_y = o.freq_y_cyc_per_unit * (max_y - min_y);
                                        let n = samples_for_cycles(cycles_y, o.samples_per_cycle);
                                        let y0 = min_y - if extend_y { side_overlap } else { 0.0 };
                                        let y1 = max_y + if extend_y { side_overlap } else { 0.0 };
                                        let mut pts = Vec::with_capacity(n);
                                        for i in 0..n {
                                            let t = i as f32 / (n - 1).max(1) as f32;
                                            let y = y0 + t * (y1 - y0);
                                            let arg = two_pi * (o.freq_y_cyc_per_unit * y + phase_turns_z);
                                            let xw = x + amp * arg.sin();
                                            pts.push(Vec3::new(xw, y, z));
                                        }
                                        infill_polys.push(Polyline { points: pts, radius: line_r });
                                    } else {
                                        let (y0, y1) = if o.enable_sinusoidal_perimeters && li > 0 {
                                            let arg = two_pi * (o.freq_x_cyc_per_unit * x + phase_turns_prev);
                                            let y_bottom = min_y + amplitude * (arg).sin();
                                            let y_top = max_y + amplitude * (arg).sin();
                                            (y_bottom - side_overlap, y_top + side_overlap)
                                        } else {
                                            (if extend_y { min_y - side_overlap } else { min_y },
                                             if extend_y { max_y + side_overlap } else { max_y })
                                        };
                                        if o.enable_span_bracing && !o.wavy_inner_lines && li > 0 {
                                            let mut braces = intersections_with_x(x);
                                            let line_flip = o.brace_alternate_parity_between_lines && (produced_line_count % 2 == 1);
                                            let layer_pair_flip = ((li / 2) & 1) == 1;
                                            let mut start_present = o.brace_start_present_first;
                                            if line_flip { start_present = !start_present; }
                                            if layer_pair_flip { start_present = !start_present; }
                                            let spans = build_spans_from_braces(y0, y1, braces, start_present, o.brace_on_count, o.brace_off_count);
                                            let spans = extend_and_filter(spans, y0, y1);
                                            for (a,b) in spans { infill_polys.push(Polyline { points: vec![Vec3::new(x,a,z), Vec3::new(x,b,z)], radius: line_r }); }
                                        } else {
                                            infill_polys.push(Polyline { points: vec![Vec3::new(x, y0, z), Vec3::new(x, y1, z)], radius: line_r });
                                        }
                                        produced_line_count += 1;
                                    }
                                }
                            }
                        }
                        WavySamplingMode::Rotation { period, offset_step, base_offset } => {
                            let period = period.get::<millimeter>().abs();
                            if period > 1e-6 {
                                let step = offset_step.get::<millimeter>();
                                let base = base_offset.get::<millimeter>();
                                let mut shift = base + (li as f32) * step;
                                if period.is_finite() {
                                    shift = shift.rem_euclid(period);
                                }
                                // positions x such that (x + shift) % period == 0 → x = k*period - shift
                                let k_start = ((inj_min + shift) / period).ceil() as i32;
                                let k_end = ((inj_max + shift) / period).floor() as i32;
                                for k in k_start..=k_end {
                                    let x = (k as f32) * period - shift;
                                    if x + 1e-6 < inj_min || x - 1e-6 > inj_max { continue; }
                                    if o.wavy_inner_lines {
                                        let cycles_y = o.freq_y_cyc_per_unit * (max_y - min_y);
                                        let n = samples_for_cycles(cycles_y, o.samples_per_cycle);
                                        let y0 = min_y - if extend_y { side_overlap } else { 0.0 };
                                        let y1 = max_y + if extend_y { side_overlap } else { 0.0 };
                                        let mut pts = Vec::with_capacity(n);
                                        for i in 0..n {
                                            let t = i as f32 / (n - 1).max(1) as f32;
                                            let y = y0 + t * (y1 - y0);
                                            let arg = two_pi * (o.freq_y_cyc_per_unit * y + phase_turns_z);
                                            let xw = x + amp * arg.sin();
                                            pts.push(Vec3::new(xw, y, z));
                                        }
                                        infill_polys.push(Polyline { points: pts, radius: line_r });
                                    } else {
                                        let (y0, y1) = if o.enable_sinusoidal_perimeters && li > 0 {
                                            let arg = two_pi * (o.freq_x_cyc_per_unit * x + phase_turns_prev);
                                            let y_bottom = min_y + amplitude * (arg).sin();
                                            let y_top = max_y + amplitude * (arg).sin();
                                            (y_bottom - side_overlap, y_top + side_overlap)
                                        } else {
                                            (if extend_y { min_y - side_overlap } else { min_y },
                                             if extend_y { max_y + side_overlap } else { max_y })
                                        };
                                        if o.enable_span_bracing && !o.wavy_inner_lines && li > 0 {
                                            let mut braces = intersections_with_x(x);
                                            let line_flip = o.brace_alternate_parity_between_lines && (produced_line_count % 2 == 1);
                                            let layer_pair_flip = ((li / 2) & 1) == 1;
                                            let mut start_present = o.brace_start_present_first;
                                            if line_flip { start_present = !start_present; }
                                            if layer_pair_flip { start_present = !start_present; }
                                            let spans = build_spans_from_braces(y0, y1, braces, start_present, o.brace_on_count, o.brace_off_count);
                                            let spans = extend_and_filter(spans, y0, y1);
                                            for (a,b) in spans { infill_polys.push(Polyline { points: vec![Vec3::new(x,a,z), Vec3::new(x,b,z)], radius: line_r }); }
                                        } else {
                                            infill_polys.push(Polyline { points: vec![Vec3::new(x, y0, z), Vec3::new(x, y1, z)], radius: line_r });
                                        }
                                        produced_line_count += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // ---------- Side perimeters: sinusoidal edges with alternating omission ----------
        // On solid bottom/top layers, omit orthogonal borders entirely to avoid
        // any crossings within that layer; these layers should consist only of
        // the sinusoidal stripes of the solid face fill.
        let omit_side_borders_this_layer = (is_bottom_layer && o.perimeter_bottom) || (is_top_layer && o.perimeter_top);
        if o.enable_sinusoidal_perimeters && !omit_side_borders_this_layer {
            // bottom/top edges (vary x)
            if is_x_line_layer {
                // Include bottom and top; omit left/right
                // Bottom edge
                let cycles_x = o.freq_x_cyc_per_unit * (max_x - min_x);
                let n = samples_for_cycles(cycles_x, o.samples_per_cycle);
                let mut pts = Vec::with_capacity(n);
                let x0 = min_x - if extend_x { side_overlap } else { 0.0 };
                let x1 = max_x + if extend_x { side_overlap } else { 0.0 };
                for i in 0..n {
                    let t = i as f32 / (n - 1).max(1) as f32;
                    let x = x0 + t * (x1 - x0);
                    let arg = two_pi * (o.freq_x_cyc_per_unit * x + phase_turns_z);
                    let y = min_y + amp * arg.sin();
                    pts.push(Vec3::new(x, y, z));
                }
                side_perimeter_polys.push(Polyline { points: pts, radius: line_r });

                // Top edge
                let mut pts2 = Vec::with_capacity(n);
                for i in 0..n {
                    let t = i as f32 / (n - 1).max(1) as f32;
                    let x = x0 + t * (x1 - x0);
                    let arg = two_pi * (o.freq_x_cyc_per_unit * x + phase_turns_z);
                    let y = max_y + amp * arg.sin();
                    pts2.push(Vec3::new(x, y, z));
                }
                side_perimeter_polys.push(Polyline { points: pts2, radius: line_r });
            } else {
                // Include left and right; omit bottom/top
                let cycles_y = o.freq_y_cyc_per_unit * (max_y - min_y);
                let n = samples_for_cycles(cycles_y, o.samples_per_cycle);
                let y0 = min_y - if extend_y { side_overlap } else { 0.0 };
                let y1 = max_y + if extend_y { side_overlap } else { 0.0 };

                // Right edge
                let mut pts = Vec::with_capacity(n);
                for i in 0..n {
                    let t = i as f32 / (n - 1).max(1) as f32;
                    let y = y0 + t * (y1 - y0);
                    let arg = two_pi * (o.freq_y_cyc_per_unit * y + phase_turns_z);
                    let x = max_x + amp * arg.sin();
                    pts.push(Vec3::new(x, y, z));
                }
                side_perimeter_polys.push(Polyline { points: pts, radius: line_r });

                // Left edge
                let mut pts2 = Vec::with_capacity(n);
                for i in 0..n {
                    let t = i as f32 / (n - 1).max(1) as f32;
                    let y = y0 + t * (y1 - y0);
                    let arg = two_pi * (o.freq_y_cyc_per_unit * y + phase_turns_z);
                    let x = min_x + amp * arg.sin();
                    pts2.push(Vec3::new(x, y, z));
                }
                side_perimeter_polys.push(Polyline { points: pts2, radius: line_r });
            }
        }

        // ---------- Solid top/bottom layers: sinusoidal stripes ----------
        let mut spacing = face_spacing.max(0.0);
        if spacing <= 1e-6 { spacing = 1e-3; }
        let mut overlap = face_overlap.max(0.0);
        let max_ol = 0.25 * side_x.max(side_y);
        if overlap > max_ol { overlap = max_ol; }

        if is_bottom_layer && o.perimeter_bottom {
            // Vertical sinusoidal stripes: x(y) modulated like the left/right edges (phase = bottom)
            let cycles_y = o.freq_y_cyc_per_unit * (max_y - min_y);
            let n = samples_for_cycles(cycles_y, o.samples_per_cycle);
            let y0 = min_y - overlap;
            let y1 = max_y + overlap;
            let mut x = min_x;
            while x <= max_x + 1e-6 {
                let mut pts = Vec::with_capacity(n);
                for i in 0..n {
                    let t = i as f32 / (n - 1).max(1) as f32;
                    let y = y0 + t * (y1 - y0);
                    let arg = two_pi * (o.freq_y_cyc_per_unit * y + phase_turns_z);
                    let xw = x + amp * arg.sin();
                    pts.push(Vec3::new(xw, y, z));
                }
                face_fill_polys.push(Polyline { points: pts, radius: line_r });
                x += spacing;
            }
        }
        if is_top_layer && o.perimeter_top {
            // Horizontal sinusoidal stripes: y(x) modulated like the top edge (phase = top)
            let cycles_x = o.freq_x_cyc_per_unit * (max_x - min_x);
            let n = samples_for_cycles(cycles_x, o.samples_per_cycle);
            let x0 = min_x - overlap;
            let x1 = max_x + overlap;
            let mut y = min_y;
            while y <= max_y + 1e-6 {
                let mut pts = Vec::with_capacity(n);
                for i in 0..n {
                    let t = i as f32 / (n - 1).max(1) as f32;
                    let x = x0 + t * (x1 - x0);
                    let arg = two_pi * (o.freq_x_cyc_per_unit * x + phase_turns_z);
                    let yw = y + amp * arg.sin();
                    pts.push(Vec3::new(x, yw, z));
                }
                face_fill_polys.push(Polyline { points: pts, radius: line_r });
                y += spacing;
            }
        }

        // Save current layer supports for next layer's bracing
        prev_infill_supports = infill_polys.clone();
        prev_perimeter_supports = side_perimeter_polys.clone();

        // ---------- Ordering and in-generator sequencing ----------
        // We build an alternating up/down (snake) order within each category and
        // inject optional retractions and z-hops at stroke boundaries.
        let lw_perim = (line_width_mm * o.perimeter_flow_mult.max(0.0)).max(0.0);
        let lw_infill = (line_width_mm * o.infill_flow_mult.max(0.0)).max(0.0);
        let lw_topbot = (line_width_mm * o.top_bottom_flow_mult.max(0.0)).max(0.0);

        let mut ops: Vec<FDMOperation> = Vec::new();

        // Helper: emit one stroke (polyline) with given flow width and direction.
        let over = 0.5 * layer_h.max(0.0);
        let mut emit_stroke = |ops: &mut Vec<FDMOperation>, pts: &Vec<Vec3>, forward: bool, lw_mm: f32| {
            if pts.len() < 2 || lw_mm <= 0.0 { return; }
            let (first, last) = if forward { (0usize, pts.len() - 1) } else { (pts.len() - 1, 0usize) };
            let s = pts[first];
            let e = pts[last];
            let z_layer = s.z; // deposition centerline Z (constant for this layer)
            let z_base = z_layer + over; // nozzle-space base Z (no hop)
            let z_in = if o.enable_zhop_in { z_base + o.zhop_in.get::<millimeter>() } else { z_base };
            let z_out = if o.enable_zhop_out { z_base + o.zhop_out.get::<millimeter>() } else { z_base };

            // Travel to above-start
            ops.push(FDMOperation::Travel { to: Point3::new_mm(s.x, s.y, z_in) });
            // Unretract at stroke start (priming)
            if o.enable_retractions {
                let len = o.retract_length.get::<millimeter>() + o.unretract_extra.get::<millimeter>();
                ops.push(FDMOperation::Unretract { length: Length::new::<millimeter>(len) });
            }
            // Drop to base nozzle Z at start if needed
            if (z_in - z_base).abs() > 1e-6 { ops.push(FDMOperation::Travel { to: Point3::new_mm(s.x, s.y, z_base) }); }

            // Extrude along the stroke
            let seg_iter: Box<dyn Iterator<Item=(Vec3,Vec3)>> = if forward {
                Box::new(pts.windows(2).map(|w| (w[0], w[1])))
            } else {
                Box::new(pts.windows(2).rev().map(|w| (w[1], w[0])))
            };
            for (a, b) in seg_iter {
                let len = (b - a).length();
                let v_mm3 = len * lw_mm.max(0.0) * layer_h.max(0.0);
                let vol = Volume::new::<cubic_millimeter>(v_mm3);
                ops.push(FDMOperation::ExtrudeLinear {
                    from: Point3::new_mm(a.x, a.y, a.z),
                    to: Point3::new_mm(b.x, b.y, b.z),
                    volume: vol,
                    nozzle_z_over_deposition: Length::new::<millimeter>(over),
                });
            }

            // Retract at stroke end
            if o.enable_retractions {
                ops.push(FDMOperation::Retract { length: o.retract_length });
            }
            // Lift to above-end
            if z_out != z_layer { ops.push(FDMOperation::Travel { to: Point3::new_mm(e.x, e.y, z_out) }); }
        };

        // Emit categories in chosen order
        let mut emit_category = |polys: &Vec<Polyline>, lw_mm: f32| {
            for (i, pl) in polys.iter().enumerate() {
                let forward = (i % 2) == 0; // alternate
                emit_stroke(&mut ops, &pl.points, forward, lw_mm);
                // Between strokes, if z-hop out is enabled we are already above end; travel to next start happens at next stroke's Travel to above-start.
            }
        };

        if is_bottom_layer {
            emit_category(&side_perimeter_polys, lw_perim);
            emit_category(&infill_polys, lw_infill);
            emit_category(&face_fill_polys, lw_topbot);
        } else {
            emit_category(&infill_polys, lw_infill);
            emit_category(&side_perimeter_polys, lw_perim);
            emit_category(&face_fill_polys, lw_topbot);
        }

        layers.push(FDMLayer { operations: ops });
    }

    // Sequencing is fully handled in-generator; no NN ordering or post retraction pass.
    FDMPath { layers }
}

// Simple marching-squares implementation for a rectangular grid of samples.
// The grid is (nx+1) by (ny+1) samples over [min_x,max_x]×[min_y,max_y].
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
    fn idx(i: usize, j: usize, nx: usize) -> usize { j * (nx + 1) + i }

    let dx = (max_x - min_x) / nx as f32;
    let dy = (max_y - min_y) / ny as f32;

    fn interp(x0: f32, y0: f32, v0: f32, x1: f32, y1: f32, v1: f32, iso: f32) -> (f32, f32) {
        let t = if (v1 - v0).abs() > 1e-6 { (iso - v0) / (v1 - v0) } else { 0.5 };
        (x0 + t * (x1 - x0), y0 + t * (y1 - y0))
    }

    // Collect raw line segments for this slice
    let mut raw_segments: Vec<((f32, f32), (f32, f32))> = Vec::new();

    for j in 0..ny {
        for i in 0..nx {
            let x0 = min_x + i as f32 * dx;
            let y0 = min_y + j as f32 * dy;
            let x1 = x0 + dx;
            let y1 = y0 + dy;

            // Values at cell corners (i,j)
            let v00 = field[idx(i, j, nx)];
            let v10 = field[idx(i + 1, j, nx)];
            let v01 = field[idx(i, j + 1, nx)];
            let v11 = field[idx(i + 1, j + 1, nx)];

            // Bitmask of corners above iso
            let mut mask = 0u8;
            if v00 >= iso { mask |= 1; }
            if v10 >= iso { mask |= 2; }
            if v11 >= iso { mask |= 4; }
            if v01 >= iso { mask |= 8; }

            // Early out if all inside or all outside
            if mask == 0 || mask == 0b1111 { continue; }

            let mut segs: Vec<((f32, f32), (f32, f32))> = Vec::new();
            match mask {
                1 | 14 => {
                    // between (00-10) and (00-01)
                    let p0 = interp(x0, y0, v00, x1, y0, v10, iso);
                    let p1 = interp(x0, y0, v00, x0, y1, v01, iso);
                    segs.push((p0, p1));
                }
                2 | 13 => {
                    let p0 = interp(x1, y0, v10, x1, y1, v11, iso);
                    let p1 = interp(x0, y0, v00, x1, y0, v10, iso);
                    segs.push((p0, p1));
                }
                3 | 12 => {
                    let p0 = interp(x0, y0, v00, x0, y1, v01, iso);
                    let p1 = interp(x1, y0, v10, x1, y1, v11, iso);
                    segs.push((p0, p1));
                }
                4 | 11 => {
                    let p0 = interp(x1, y0, v10, x1, y1, v11, iso);
                    let p1 = interp(x0, y1, v01, x1, y1, v11, iso);
                    segs.push((p0, p1));
                }
                5 => {
                    // Ambiguous: two segments
                    let p0 = interp(x0, y0, v00, x1, y0, v10, iso);
                    let p1 = interp(x0, y0, v00, x0, y1, v01, iso);
                    let p2 = interp(x0, y1, v01, x1, y1, v11, iso);
                    let p3 = interp(x1, y0, v10, x1, y1, v11, iso);
                    segs.push((p0, p1));
                    segs.push((p2, p3));
                }
                6 | 9 => {
                    let p0 = interp(x0, y0, v00, x1, y0, v10, iso);
                    let p1 = interp(x0, y1, v01, x1, y1, v11, iso);
                    segs.push((p0, p1));
                }
                7 | 8 => {
                    let p0 = interp(x0, y1, v01, x1, y1, v11, iso);
                    let p1 = interp(x0, y0, v00, x0, y1, v01, iso);
                    segs.push((p0, p1));
                }
                10 => {
                    // Two segments (ambiguous)
                    let p0 = interp(x0, y0, v00, x0, y1, v01, iso);
                    let p1 = interp(x1, y0, v10, x1, y1, v11, iso);
                    let p2 = interp(x0, y0, v00, x1, y0, v10, iso);
                    let p3 = interp(x0, y1, v01, x1, y1, v11, iso);
                    segs.push((p0, p1));
                    segs.push((p2, p3));
                }
                _ => {}
            }

            // Accumulate all cell segments; stitching happens globally after the grid scan
            for (a, b) in segs { raw_segments.push((a, b)); }
        }
    }

    // Global stitching: connect segments into ordered polylines (open or closed)
    use std::collections::HashMap;

    // Quantization tolerance for hashing vertices (protects against fp noise)
    let eps = (dx.min(dy)).max(1e-6) * 0.25;
    let inv = 1.0 / eps;
    let key = |p: (f32, f32)| -> (i64, i64) {
        (((p.0 * inv).round() as i64), ((p.1 * inv).round() as i64))
    };

    // Map unique quantized vertex to node index and store canonical coords
    let mut node_index: HashMap<(i64, i64), usize> = HashMap::new();
    let mut nodes: Vec<(f32, f32)> = Vec::new();
    let mut segs_ix: Vec<(usize, usize)> = Vec::with_capacity(raw_segments.len());

    for (a, b) in raw_segments.iter().copied() {
        let ka = key(a);
        let kb = key(b);
        let ia = *node_index.entry(ka).or_insert_with(|| { let idx = nodes.len(); nodes.push(a); idx });
        let ib = *node_index.entry(kb).or_insert_with(|| { let idx = nodes.len(); nodes.push(b); idx });
        if ia != ib {
            segs_ix.push((ia, ib));
        }
    }

    // Build adjacency: for each node, list of incident segments with the other node
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nodes.len()];
    for (si, (a, b)) in segs_ix.iter().enumerate() {
        adj[*a].push((si, *b));
        adj[*b].push((si, *a));
    }

    let mut used = vec![false; segs_ix.len()];
    let mut polylines: Vec<Vec<(f32, f32)>> = Vec::new();

    // Helper fn: trace a chain starting from a node using an initial segment (optional)
    fn trace_chain(
        start_node: usize,
        start_seg: Option<usize>,
        adj: &Vec<Vec<(usize, usize)>>,
        segs_ix: &Vec<(usize, usize)>,
        used: &mut [bool],
    ) -> Vec<usize> {
        let mut chain: Vec<usize> = Vec::new(); // sequence of node indices
        let mut curr = start_node;
        let mut prev: Option<usize> = None;
        if let Some(si) = start_seg {
            used[si] = true;
            let (a, b) = segs_ix[si];
            let next = if a == curr { b } else { a };
            chain.push(curr);
            chain.push(next);
            prev = Some(curr);
            curr = next;
        } else {
            chain.push(curr);
        }
        loop {
            // find an unused edge out of curr
            let mut next_opt: Option<(usize, usize)> = None; // (seg_idx, next_node)
            for (seg_idx, other) in &adj[curr] {
                if used[*seg_idx] { continue; }
                if let Some(pv) = prev { if *other == pv { continue; } }
                next_opt = Some((*seg_idx, *other));
                break;
            }
            if next_opt.is_none() {
                // if nothing found, allow going back if an unused edge exists (dead-end case)
                for (seg_idx, other) in &adj[curr] {
                    if used[*seg_idx] { continue; }
                    next_opt = Some((*seg_idx, *other));
                    break;
                }
            }
            if let Some((seg_idx, next_node)) = next_opt {
                used[seg_idx] = true;
                prev = Some(curr);
                curr = next_node;
                if curr == chain[0] {
                    chain.push(curr);
                    break;
                }
                chain.push(curr);
            } else {
                break;
            }
        }
        chain
    }

    // First, trace all open chains (nodes with degree==1) for stability
    for start in 0..nodes.len() {
        if adj[start].len() == 1 {
            // pick the single incident unused edge if any
            let mut start_seg: Option<usize> = None;
            for (si, _other) in &adj[start] { if !used[*si] { start_seg = Some(*si); break; } }
            if start_seg.is_none() { continue; }
            let chain_nodes = trace_chain(start, start_seg, &adj, &segs_ix, &mut used);
            if chain_nodes.len() >= 2 {
                let mut poly: Vec<(f32, f32)> = Vec::with_capacity(chain_nodes.len());
                for ni in chain_nodes { poly.push(nodes[ni]); }
                polylines.push(poly);
            }
        }
    }

    // Then, trace remaining cycles
    for (si, (a, _b)) in segs_ix.iter().enumerate() {
        if used[si] { continue; }
        let chain_nodes = trace_chain(*a, Some(si), &adj, &segs_ix, &mut used);
        if chain_nodes.len() >= 2 {
            let mut poly: Vec<(f32, f32)> = Vec::with_capacity(chain_nodes.len());
            for ni in chain_nodes { poly.push(nodes[ni]); }
            polylines.push(poly);
        }
    }

    // Optional cleanup: drop very short polylines and dedup near-identical successive points
    let mut cleaned: Vec<Vec<(f32, f32)>> = Vec::new();
    let tol2 = (eps * eps) as f32;
    for mut p in polylines {
        if p.len() < 2 { continue; }
        // remove successive duplicates
        let mut q: Vec<(f32, f32)> = Vec::with_capacity(p.len());
        let mut last: Option<(f32, f32)> = None;
        for pt in p.into_iter() {
            if let Some(lp) = last {
                let dx = pt.0 - lp.0; let dy = pt.1 - lp.1;
                if dx*dx + dy*dy <= tol2 { continue; }
            }
            last = Some(pt);
            q.push(pt);
        }
        if q.len() >= 2 { cleaned.push(q); }
    }

    cleaned
}
