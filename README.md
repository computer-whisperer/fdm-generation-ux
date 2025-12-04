gcode-mesh
===========

A minimal cross‑platform 3D rendering base for experimenting with mesh infill strategies for FDM 3D printing. It uses `wgpu` for rendering and `egui` for UI, runs on desktop (native) and WebAssembly (browser).

What’s included
- Orbit camera (RMB drag to yaw/pitch, wheel to zoom)
- CPU‑side spline data structure and a simple GPU pipeline that draws camera‑facing quads along a circle spline
- `egui` side panel co‑existing with the 3D pass
- Headless tests that compile the WGSL and validate basic math

Prerequisites
- Rust toolchain (stable)
- A supported graphics backend (Vulkan/Metal/DX12/OpenGL depending on platform) for `wgpu`
- For web: a recent browser with WebGPU support (Chrome/Edge/Firefox Nightly/Safari TP) and the `trunk` tool

Run (native desktop)
1. Build and run:
   ```bash
   cargo run
   ```
2. Controls:
   - Right mouse drag: orbit yaw/pitch
   - Mouse wheel: zoom
   - Left panel sliders: tweak camera

Run (WebAssembly via Trunk)
1. Install trunk (one‑time):
   ```bash
   cargo install trunk
   ```
2. Serve the app:
   ```bash
   trunk serve --release
   ```
   Trunk will build the wasm, start a dev server, and open the app in your browser.

Alternative: manual wasm build (no trunk)
1. Add the wasm target and build:
   ```bash
   rustup target add wasm32-unknown-unknown
   cargo build --release --target wasm32-unknown-unknown
   ```
2. Use `wasm-bindgen` to generate the JS glue:
   ```bash
   cargo install wasm-bindgen-cli
   wasm-bindgen --target web --no-typescript \
     --out-dir webdist \
     target/wasm32-unknown-unknown/release/gcode-mesh.wasm
   ```
3. Create a simple `webdist/index.html` that loads the generated JS and `gcode-mesh_bg.wasm`, and serve that folder with any static server.

Run tests (headless)
```bash
cargo test
```
This validates shader compilation and CPU‑side logic without opening a window.

Notes
- The web version attaches the winit canvas to `document.body` at startup. The provided `index.html` is minimal; Trunk handles bundling and serving.
- If you see validation errors from `wgpu` on some platforms, ensure your graphics drivers are up to date and that your browser has WebGPU enabled/allowed.

### Gyroid generator notes

- Exterior cube perimeter can be enabled per face (Bottom/Top/±X/±Y) in the Gyroid options panel.
- Bottom and Top faces generate parallel line segments with configurable spacing (`face fill spacing`).
- These lines extend beyond the cube boundary by a configurable `face overlap` so they intersect the side faces when those are enabled.
- Spacing and overlap are specified in scene units (affected by the global mm-per-unit scale only when exporting G-code).
- Edge case handling: when spacing is greater than or equal to the cube side, at least one centered line is emitted for that face.
