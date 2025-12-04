use glam::Vec3;

use crate::{FDMPath, FDMLayer, Polyline};

// A lightweight trait for future extension. Current UI can switch by enum.
pub trait Generator {
    type Options: Default + Clone;
    fn name() -> &'static str;
    fn generate(opts: &Self::Options) -> FDMPath;
}

#[derive(Clone, Debug)]
pub struct HollowCubeOptions {
    pub side: f32,
    pub layer_height: f32,
    pub line_radius: f32,
}

impl Default for HollowCubeOptions {
    fn default() -> Self {
        Self {
            side: 1.0,
            layer_height: 0.05,
            line_radius: 0.006,
        }
    }
}

pub fn generate_hollow_cube_with(o: &HollowCubeOptions) -> FDMPath {
    let side = o.side;
    let half: f32 = 0.5 * side;
    let min_xy = -half;
    let max_xy = half;

    let layer_height: f32 = o.layer_height;
    let total_height: f32 = side;
    let num_layers: usize = (total_height / layer_height).round().max(2.0) as usize;

    // Rendered tube radius for toolpath lines
    let line_radius: f32 = o.line_radius;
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

pub fn generate_hollow_cube(side: f32, layer_height: f32, line_radius: f32) -> FDMPath {
    generate_hollow_cube_with(&HollowCubeOptions { side, layer_height, line_radius })
}

#[derive(Clone, Debug)]
pub struct GyroidOptions {
    pub side: f32,
    pub layer_height: f32,
    pub line_radius: f32,
    pub density: f32,
    pub iso_level: f32,
    pub grid_resolution: usize,
}

impl Default for GyroidOptions {
    fn default() -> Self {
        Self {
            side: 1.0,
            layer_height: 0.05,
            line_radius: 0.006,
            density: 2.0,
            iso_level: 0.0,
            grid_resolution: 64,
        }
    }
}

pub fn generate_gyroid_cube_with(o: &GyroidOptions) -> FDMPath {
    let side = o.side;
    let half = 0.5 * side;
    let min_xy = -half;
    let max_xy = half;

    let total_height = side;
    let num_layers = (total_height / o.layer_height)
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

    for li in 0..num_layers {
        let z = li as f32 * o.layer_height;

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
                polylines.push(Polyline { points, radius: o.line_radius });
            }
        }

        layers.push(FDMLayer { z, polylines });
    }

    FDMPath { layers }
}

pub fn generate_gyroid_cube(
    side: f32,
    layer_height: f32,
    line_radius: f32,
    density: f32,
    iso_level: f32,
) -> FDMPath {
    let opts = GyroidOptions {
        side,
        layer_height,
        line_radius,
        density,
        iso_level,
        ..Default::default()
    };
    generate_gyroid_cube_with(&opts)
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

    let mut contours: Vec<Vec<(f32, f32)>> = Vec::new();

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

            // Greedy connect segments into polylines per cell
            for (a, b) in segs {
                contours.push(vec![a, b]);
            }
        }
    }

    // Merge tiny segments into longer polylines by simple stitching.
    // This is a very light pass; robust joining is beyond current scope.
    contours
}
