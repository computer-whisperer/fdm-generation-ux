AGENTS — Project Log and Index
================================

Purpose
 - Single place for LLM agents and human contributors to:
   - Record what changed and why (Agent Log)
   - See a quick, high‑signal map of the codebase (Project Index)
   - Share open questions, decisions, and a short backlog

Usage (for every agent/editing session)
 - Before starting: skim this file and the Project Index below.
 - When you finish: add a new entry to the “Agent Log” section at the top:
   - Include date/time with timezone, your name/model, goals, changes, and next suggestions.
   - Keep it concise; link to files/lines when specific.
 - Keep this document tidy; prefer appending to the log vs. rewriting history.

Current snapshot
 - Date: 2025‑12‑03 22:10 (local)
 - Repo: gcode-mesh
 - Summary: Minimal cross‑platform Rust app for experimenting with FDM 3D printing infill/paths. Renders spline “tube” segments via wgpu; UI is egui. Runs native and in the browser (WASM via Trunk).

Quick commands
 - Native run: `cargo run`
 - Web (Trunk): `cargo install trunk` (once), then `trunk serve --release`
 - Tests (headless): `cargo test`

Project Index (what lives where)
 - Cargo.toml — crate config; desktop + wasm. Key deps: wgpu, winit, egui, egui_wgpu, egui_winit, glam, web_time, anyhow, bytemuck.
 - README.md — run instructions (native + wasm), brief overview.
 - index.html — minimal page used by Trunk to mount the canvas/app.
 - Trunk.toml — Trunk configuration for building/serving the WASM target.

Source
 - src/main.rs — application entry and rendering/UI orchestration (desktop + wasm):
   - Renderer3D: manages wgpu pipelines, buffers, depth texture, and rendering of spline segments as camera‑facing quads. Uses `SHADER_WGSL` provided by the library crate.
   - App: window + egui integration, camera updates, layer range filtering, axis compass overlay, and regeneration workflow. Notable methods: `start_job`, `cancel_job`, `regenerate_and_upload`, `apply_splines`/`apply_gpu_splines`, `frame`.
   - Generator controls: UI exposes two generators — Gyroid and HollowCube — wired to functions from `src/generators.rs`.
   - wasm_start/main: dual entry points for web and native.

 - src/lib.rs — shared types and logic used by the binary:
   - Geometry/data: `Spline`, `Polyline`, `FDMLayer`, `FDMPath`.
   - FDMPath helpers: `generate_cube`, `generate_gyroid_cube`, and `generate_splines` that turn paths into draw‑ready splines.
   - Marching squares (2D iso‑contours) utility used in infill generation.
   - Camera: `view_matrix`, `proj_matrix`, `view_proj` utilities.
   - Shader source: `SHADER_WGSL` is referenced from here (constant string included in the lib crate).

 - src/generators.rs — parameterized path generators for UI‑driven regeneration:
   - Options: `HollowCubeOptions`, `GyroidOptions` (with `Default`).
   - Entry points: `generate_hollow_cube_with`, `generate_gyroid_cube_with` and convenience wrappers.
   - Implementation details: grid sampling + marching squares to produce 2D contours per Z layer, then converted to `FDMPath`.

Tests
 - tests/wgpu_headless.rs — headless creation of the wgpu pipeline and basic validation of shader/WGSL compilation.
 - tests/time_backend.rs — time/backends sanity checks for deterministic behavior in headless contexts.

Runtime/Rendering overview
 - CPU builds a list of `Spline`s (circle‑tube segments along polylines), then uploads them to GPU instance buffers.
 - Renderer draws camera‑facing quads per segment with optional halo/outline, depth testing enabled via a managed depth texture.
 - UI (egui) lives in a side panel; changes to generator parameters trigger a background regeneration job. Debounce/pending flags prevent over‑spawning work.
 - Layer range sliders filter which spline layers render.

Web/WASM specifics
 - Built with `wasm32-unknown-unknown`; Trunk handles bundling and serving. The winit canvas attaches to `document.body` (see README notes).

Conventions for future changes
 - Code style: match existing formatting and module patterns; keep comments minimal and in the same tone.
 - Tests: prefer headless tests for shader/logic validation; avoid flaky GPU timing assertions.
 - Duplications: there are marching‑squares utilities in both `lib.rs` and `generators.rs`; consider unifying if APIs converge.

Backlog (lightweight, non‑binding)
 - Unify marching‑squares implementation across lib/generators.
 - Add unit tests for `generate_hollow_cube_with` and `generate_gyroid_cube_with` to validate layer counts and contour continuity.
 - Consider a GPU path for contouring or compute‑accelerated field sampling for denser grids.
 - Expand generators: honeycomb, Voronoi, Hilbert, etc.
 - Web: verify performance on mobile Safari; add feature flags to reduce grid resolution on constrained devices.
 - Robust cancellation & progress reporting for long regenerations.

Agent Log (append new entries below this line)

2025‑12‑03 22:10 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: establish AGENTS.md for coordination; capture a current snapshot and index of key files.
 - Changes: added this AGENTS.md with project overview, index, backlog, and usage guidelines for future agents.
 - Notes: UI currently exposes Gyroid/HollowCube with debounce + background regen. Renderer3D draws spline quads using shared WGSL from lib.
 - Suggested next steps: add small tests around generator options; document shader stages and push constants in Renderer3D if evolving the pipeline.
