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

Agent Log (append new entries below this line, cull/summarize old entries when it gets lengthy)

2025‑12‑06 00:33 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Add a new rotation‑based infill sampling mode to WavyPoisson and move per‑mode configs inside `WavySamplingMode`, showing only relevant UI per mode.
 - Changes:
   - src/generators.rs:
     - Refactored `WavySamplingMode` to carry configs:
       - `Poisson { density, seed }`, `FixedCountPerMm { members_per_mm, seed }`, and new `Rotation { period: Length, offset_step: Length, base_offset: Length }`.
     - Removed top‑level `density`, `seed`, and `fixed_members_per_mm` from `WavyPoissonOptions`; defaults now set `sampling_mode = Poisson { density: 0.02, seed: 1 }`.
     - Implemented Rotation sampling in `generate_wavy_poisson_cube_with`: regular grid with per‑layer phase `shift = base_offset + li*offset_step`, positions where `(pos + shift) % period == 0`; honors keepout when straight and supports wavy inner lines.
   - src/main.rs:
     - Updated WavyPoisson UI: ComboBox now includes Rotation; each mode shows only its own fields (Poisson: density+seed; FixedCount: members_per_mm+seed; Rotation: period, offset_step, base_offset as mm sliders). Removed obsolete global seed/density/fixed‑members controls.
 - Notes: `cargo test` passes (headless wgpu + shader). Rotation defaults: period 5.0 mm, offset step 1.0 mm, base offset 0.0 mm. Behavior matches alternating layer orientation and keepout/wavy options.
 - Next suggestions: Add a small unit test to verify rotation positions per layer; expose a “snap offset_step to period/N” helper for common rotations; consider persisting per‑mode last‑used params when switching modes.

2025‑12‑06 00:25 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Embed current G‑code generation settings (GcodeSettings) as a human‑readable JSON comment block in exported G‑code alongside generator options.
 - Changes:
   - src/main.rs: In export path, after the `generator_options` block, pretty‑print `self.gcode_settings` to JSON and inject a `; gcode_settings begin/end` comment block near the header (same anchor as thumbnails). Included in both native and WASM flows; coexists with thumbnails.
 - Notes: Uses existing serde derives on `GcodeSettings`. Order of injected metadata: generator options → gcode settings → thumbnails. Consider adding a small test to assert presence/JSON validity of both blocks.
 - Next suggestions: Add a UI “Copy G‑code settings JSON” button and an import path to apply settings from a pasted JSON block; optionally gate block emission with a checkbox.

2025‑12‑05 23:58 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Embed generator settings used for the model into G‑code as a human‑readable JSON comment block.
 - Changes:
   - src/generators.rs:
     - Derived `serde::Serialize`/`Deserialize` for `HollowCubeOptions`, `GyroidOptions`, `RandomLinesOptions`, `WavyPoissonOptions`, and `WavySamplingMode`.
     - Added `pub enum GeneratorOptions` (externally tagged) wrapping all option types, with serde derives.
   - src/main.rs:
     - Plumbed `GeneratorOptions` through regeneration: `RegenResult { gen_options }`, stored in `App.current_gen_options`.
     - On export, pretty‑prints `current_gen_options` to JSON and injects it near the header as a `; generator_options begin/end` comment block. Coexists with thumbnail blocks.
     - Legacy sync path (`regenerate_and_upload`) also sets `current_gen_options`.
 - Notes: `cargo test` passes (headless wgpu + shader). JSON block is injected even when thumbnails are disabled and on WASM (shown in modal).
 - Next suggestions: Add a small unit test that ensures the block is present and valid JSON; expose a “Copy settings JSON” button in the UI; optional import path to load options from a pasted JSON block.

2025‑12‑05 23:25 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Add controls to WavyPoisson generator — perimeter toggle, sampling‑mode dropdown, and a new fixed‑count‑per‑mm infill method that guarantees the same number of infill members per layer.
 - Changes:
   - src/generators.rs:
     - Added `WavySamplingMode` enum with variants `Poisson` and `FixedCountPerMm`.
     - Extended `WavyPoissonOptions` with `enable_sinusoidal_perimeters` (default true), `sampling_mode` (default Poisson), and `fixed_members_per_mm`.
     - Updated `generate_wavy_poisson_cube_with`:
       - Infill sampling now branches on `sampling_mode`:
         - Poisson: preserves prior exponential‑gap sampling.
         - FixedCountPerMm: computes k = round(n/mm × window length) and places k uniform random members; deterministic per layer/seed.
       - When sinusoidal perimeters are disabled, straight inner lines clip to straight bounds instead of previous wavy edges; keepout is zeroed in that case.
       - Side perimeters are gated by `enable_sinusoidal_perimeters` while keeping bottom/top omission behavior.
       - Kept wavy inner line option intact.
   - src/main.rs (WavyPoisson UI):
     - Added ComboBox “Sampling mode” (Poisson | Fixed count per mm) with context‑specific parameter sliders.
     - Added checkbox “Sinusoidal perimeters (side faces)”.
     - Retained seed control; added brief help text.
 - Notes: `cargo test` passes (wgpu headless + shader). Defaults preserve previous behavior (Poisson + perimeters enabled). Deterministic seeding: per‑layer/axis salt applied.
 - Next suggestions: Add a unit test to verify fixed‑count mode returns the expected count per layer for simple sizes; expose a toggle to force straight inner lines when perimeters are disabled; consider visual indicators in UI for sampling window length and expected count.

2025‑12‑05 22:00 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Fix G‑code thumbnail embedding format so printers parse files correctly.
 - Changes:
   - src/main.rs: In export path, changed thumbnail block emission to match common slicer format:
     - Each Base64 line is prefixed with `; ` (comment).
     - Added surrounding comment lines: leading `;` line, `; thumbnail begin WxH <bytes>` header, `; thumbnail end`, and trailing `;` line.
     - Keeps 78‑char wrapping of Base64 for readability.
 - Notes: This mirrors examples accepted by Klipper/Mainsail and other viewers. `cargo test` passes.
 - Next suggestions: Add a small unit test that validates the emitted block header/footers; optionally make wrap width configurable and gate verbose logging behind a debug toggle.

2025‑12‑05 19:45 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Off‑screen thumbnail rendering and embedding into G‑code; fix deadlock; improve auto‑framing; add UI and docs.
 - Changes:
   - src/main.rs:
     - Implemented robust GPU→CPU readback for off‑screen renders, with padded row handling, blocking/polling, and map_async completion handling. Added diagnostic printlns with timeouts to avoid deadlocks and to pinpoint stalls.
     - Added UI section “Preview thumbnails” under G‑code Settings: toggle for embedding, editable sizes list, and native‑only “Save PNGs to dist/” button.
     - Improved `compute_thumbnail_view` using a bounding‑sphere fit and larger margin for less “zoomed‑in” thumbnails; adjusted near/far.
     - Export path now logs progress during thumbnail generation and injects blocks after header; helper to save standalone PNGs for inspection.
   - README.md: Documented embedded thumbnail feature, usage, limitations, and example block format.
 - Notes:
   - Lockup root cause: blocking `device.poll(Wait)`/`map_async` on UI thread. Added diagnostics and timeouts; recommend moving capture to a background worker in the future.
   - Browser/WASM build shows a note; embedding disabled.
 - Next suggestions:
   - Gate verbose printlns behind a debug flag and trim before release.
   - Optional: background worker for capture to avoid any UI stalls; expose margin/yaw/pitch presets in UI; multi‑angle thumbnails.

2025‑12‑05 12:15 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Move the on‑screen axis compass to the bottom‑right corner.
 - Changes:
   - src/main.rs: In `draw_axis_compass`, changed anchor from bottom‑left to bottom‑right by computing the center as `screen.right() - margin - 0.5*size` in X. Updated overlay comment accordingly.
 - Notes: Pure UI overlay change; no shader or GPU path changes. No behavioral impact beyond compass position.
 - Next suggestions: Add a small UI toggle for compass visibility and size; consider placing it inside an egui `Ui` so it respects panel margins.

2025‑12‑05 12:12 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Auto-compute scene bounding box and center the camera target on it so orbit pivots around geometry.
 - Changes:
   - src/lib.rs:
     - Added `FDMPath::aabb_mm()` and `FDMPath::center_mm()` to compute path AABB and its center in mm.
   - src/main.rs:
     - On regeneration result (both native and WASM branches), set `self.camera.target = path.center_mm()` when available before uploading splines.
 - Notes: `cargo test` passes (headless wgpu + shader compile). Distance/yaw/pitch untouched; recenters only when new geometry arrives. No UI changes.
 - Next suggestions: Expose optional toggle “Auto-center camera on regen”; also compute and store the AABB to draw a faint bbox helper; consider adjusting initial `distance` based on bbox size to frame content.

2025‑12‑05 10:20 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Move sequencing, retractions, and z‑hops into the WavyPoisson generator; drop NN reordering and post retraction pass for it. Emit per‑layer strokes in alternating up/down order.
 - Changes:
   - src/generators.rs:
     - WavyPoissonOptions: added z‑hop controls `enable_zhop_in`, `zhop_in`, `enable_zhop_out`, `zhop_out` with defaults.
     - `generate_wavy_poisson_cube_with`: replaced polylines_to_ops + NN/retract post passes with inline stroke emission:
       - Alternates stroke directions (snake) per category; injects `Travel` to above‑start, optional `Unretract`, descent to layer Z, `ExtrudeLinear` segments, optional `Retract`, and optional lift to above‑end per stroke. Flow multipliers still applied per category.
       - Removed `nearest_neighbor_order(true)` and `insert_simple_retractions(...)` for this generator.
   - src/main.rs:
     - WavyPoisson UI: renamed section to “Travel/Retraction & Z‑hop (generator‑level)”; added toggles/sliders for z‑hop in/out heights; hint that sequencing/retractions/z‑hops are inserted inline by the generator.
 - Notes: `cargo test` passes. Default behavior unchanged when z‑hop disabled and retractions disabled. Export path for other generators unaffected.
 - Next suggestions: Consider a per‑category start‑side toggle (start from near previous end) and optional bridge to avoid z‑hop when next stroke is adjacent; visualize z‑hop heights in preview.

2025‑12‑05 08:59 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Add flow multipliers and wavy inner lines to WavyPoisson; align perimeter phases per layer.
 - Changes:
   - src/generators.rs:
     - WavyPoissonOptions: added `perimeter_flow_mult`, `infill_flow_mult`, `top_bottom_flow_mult`, and `wavy_inner_lines` with defaults.
     - Unified per-layer sine phase so all side perimeters align in each layer; kept same frequency/phase for top/bottom stripes.
     - Infill: when `wavy_inner_lines` is true, generate sinusoidal inner lines using same frequency/phase and remove amplitude keepout; otherwise keep prior straight-line logic. 
     - Applied separate flow multipliers by converting polyline categories independently with scaled line width.
   - src/main.rs:
     - UI for WavyPoisson: added checkbox “Wavy lines (inner)”; added “Flow multipliers” group with sliders for perimeter/infill/top-bottom (0.1–10×); updated help text about unified phase.
 - Notes: `cargo test` passes. Existing sequencing, retractions, and ordering unchanged. 
 - Next suggestions: Consider exposing a per-layer phase offset control; optionally preview flow multipliers in renderer by scaling preview radius; clamp multipliers >0 to avoid zero-volume paths.

2025‑12‑05 01:02 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Restore firmware retract option and make `to_gcode` honor it while keeping per‑generator retract decisions.
 - Changes:
   - src/lib.rs:
     - `GcodeSettings`: reintroduced `use_firmware_retract` with serde default; fixed `Default` impl.
     - `FDMPath::to_gcode`: when `use_firmware_retract` is true, emit `G10`/`G11` for `Retract`/`Unretract` ops without modifying absolute `E`; otherwise emit E‑based moves at print feed.
 - Notes: UI checkbox already present under G‑code Settings. Generators still insert `Retract`/`Unretract` ops; emission now adapts to firmware. `cargo test` passes.
 - Next suggestions: Optionally gate `G10/G11` behind flavor‑specific hints (e.g., Klipper [firmware_retract] and Marlin FWRETRACT); add a small smoke test that toggles the setting and checks emitted lines.

2025‑12‑05 00:58 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Sync generator settings panels with underlying option structs; keep per‑generator retraction controls and remove global retraction settings.
 - Changes:
   - src/lib.rs:
     - Removed global travel/retraction/order fields from `GcodeSettings` (use_firmware_retract, retract/unretract speeds, retract lengths, z‑hop, nearest‑neighbor flag).
     - Updated `FDMPath::to_gcode` to emit E‑based retract/unretract using print feed (no firmware‑retract branch anymore).
   - src/main.rs:
     - Removed “Retraction emission” section from G‑code Settings panel.
     - Added per‑generator UI controls for `enable_retractions`, `retract_length`, `unretract_extra` in Gyroid, HollowCube, RandomLines, and WavyPoisson panels.
   - src/generators.rs:
     - Confirmed per‑generator fields already present and used; no code changes needed beyond UI wiring.
 - Notes: `cargo test` passes. Generators still call `insert_simple_retractions` based on per‑generator flags; export path no longer has a separate global retract path to avoid conflicts.
 - Next suggestions: Expose a per‑generator nearest‑neighbor toggle if desired for preview/export parity; consider showing a brief hint near retraction controls about firmware expectations (E‑based only now).

2025‑12‑04 22:58 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Move nearest‑neighbor path optimizer onto `FDMPath` and make `to_gcode` a faithful emitter (no implicit reordering, retracts, or lifts). Prepare for generators to control sequencing and travel policies.
 - Changes:
   - src/lib.rs:
     - Added `FDMPath::nearest_neighbor_order(allow_reverse: bool)` — greedy per‑layer ordering over groups defined as `Travel` + contiguous `ExtrudeLinear`s; supports group reversal. Injects synthetic `Travel` if needed.
     - Added `FDMPath::insert_simple_retractions(&GcodeSettings)` — materializes `Retract`/`Unretract` ops around `Travel` using settings (includes `unretract_extra`).
     - Refactored `FDMPath::to_gcode` to stop inserting implicit retractions/unretractions and start‑position `G0`; it now emits operations exactly as provided, only converting volumes to absolute `E`. Keeps header/footer and flavor handling intact.
   - src/main.rs:
     - Export path now optionally calls `path.nearest_neighbor_order(true)` when the UI flag “Nearest‑neighbor path ordering” is enabled, and `path.insert_simple_retractions(&gcode_settings)` when retractions are enabled, before calling `to_gcode`.
 - Notes: Builds and tests pass (`cargo test`). Preview ordering is unchanged for now (background regen does not apply NN ordering yet) to keep the change minimal.
 - Next suggestions: Let generators invoke the new helpers when compatible; optionally apply NN ordering in preview/regeneration so visualization matches export ordering; later, move Z‑hop/lift to explicit ops with a helper similar to retractions.

2025‑12‑04 22:26 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Expose line width in generator option panels and remove now‑unused line radius fields per UOM refactor.
 - Changes:
   - src/generators.rs: Removed `line_radius` from `HollowCubeOptions`, `GyroidOptions`, `RandomLinesOptions`, `WavyPoissonOptions`. All volumetric calculations now use `line_width` exclusively; preview radii set to `0.5 * line_width` where needed. Legacy convenience fns map `line_radius` args → `line_width = 2*radius` for compatibility.
   - src/main.rs: UI panels updated to show “line width (mm)” sliders for Gyroid, HollowCube, RandomLines, and WavyPoisson; removed “line radius” controls. Initialization updated to default `line_width = 0.012 mm`.
 - Notes: Build and tests pass (`cargo test`). No behavioral change to volumes; visualization continues to infer cylindrical radius from per‑segment volume for preview.
 - Next suggestions: Add input hints explaining that width/height are used to compute volume at generation time; consider linking face fill spacing/overlap defaults to `line_width` dynamically.

2025‑12‑04 14:49 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Ensure bottom/top solid layers contain only sinusoidal stripes with no orthogonal borders crossing them in the WavyPoisson generator.
 - Changes:
   - src/generators.rs: In `generate_wavy_poisson_cube_with`, when `perimeter_bottom` (on bottom layer) or `perimeter_top` (on top layer) is enabled, omit generation of side‑perimeter wavy borders for that layer. Infill was already skipped for solid layers, so the layer now consists solely of sinusoidal stripes.
   - src/main.rs: Updated the WavyPoisson UI hint to note that solid bottom/top layers omit orthogonal borders and contain only sinusoidal stripes.
 - Notes: Behavior matches request to avoid within‑layer crossings on solid faces. Build/tests pass (`cargo test`).
 - Next suggestions: Consider optional per‑layer ordering that prints solid face stripes before adjacent side borders on neighboring layers for adhesion, and expose a toggle to visualize which layers are “solid faces”.

2025‑12‑04 14:46 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Add a keepout margin equal to the sinusoid amplitude so straight Poisson infill does not intersect the wavy border in the WavyPoisson generator.
 - Changes:
   - src/generators.rs: In `generate_wavy_poisson_cube_with`, restricted the Poisson injection domain by `±amplitude` along the orthogonal axis:
     - X‑spanning layers: inject Y in `[min_y + A, max_y − A]`.
     - Y‑spanning layers: inject X in `[min_x + A, max_x − A]`.
     - Clamps keepout to half the edge extent; if domain collapses, infill is skipped for that layer. Existing span‑axis clipping to previous layer edges ±`face_overlap` is unchanged.
   - src/main.rs: UI hint updated to mention the amplitude‑based keepout for straight infill.
 - Notes: Keepout uses scene units; UI amplitude (mm) is already converted when spawning the generator. No API changes.
 - Next suggestions: Consider exposing a separate keepout parameter (defaulting to amplitude) and visualizing keepout bands in the UI overlay.

2025‑12‑04 12:58 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Implement a new generation scheme based on Poisson cube with sinusoidal exterior edges, alternating side faces per layer, infill clipped to previous layer edges, and sinusoidal solid top/bottom layers.
 - Changes:
   - src/generators.rs:
     - Added `WavyPoissonOptions` with parameters: side_x/y/z, layer_height, line_radius, density, seed, amplitude, `freq_x_cyc_per_unit`, `freq_y_cyc_per_unit`, `vert_phase_cyc_per_unit`, `samples_per_cycle`, `perimeter_bottom/top`, `face_fill_spacing`, `face_overlap`.
     - Implemented `generate_wavy_poisson_cube_with`:
       - Sinusoidal edges centered on cube bounds using cycles/mm (cycles per unit) and vertical phase advance; crest rotates around perimeter via per‑edge phase offsets (0, 0.25, 0.5, 0.75 turns).
       - Alternating side walls: on X‑line layers include bottom/top; on Y‑line layers include left/right. Remaining edges extended by overlap when omitted.
       - Infill via 1D Poisson process, with start/stop taken from previous layer’s corresponding edges ± `face_overlap`.
       - Solid bottom/top layers filled with sinusoidal stripes matching amplitude/frequency/phase.
   - src/main.rs:
     - Added `GeneratorKind::WavyPoisson` with display name and full wiring in generation paths (export, background thread, wasm path, legacy sync).
     - UI: new section “Wavy edges (Poisson)” with controls for size, layer height, line radius, density/seed, amplitude, X/Y cycles per unit, vertical phase cycles per unit, samples per cycle, and top/bottom toggles with spacing/overlap. Side face alternation is automatic.
 - Notes: Kept existing Random Lines generator intact. Tests pass (`cargo test`). Sampling density is configurable; defaults aim for smooth curves without excess vertices.
 - Next suggestions: Add clamp to avoid self‑intersection at very large amplitude; expose per‑edge phase offsets; allow per‑layer orientation override and phase locks; add unit tests for infill clipping against previous layer edges.

2025‑12‑04 11:44 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Add Marlin support alongside Klipper with a clean flavor switch, variant‑specific behavior, and UI dropdown.
 - Changes:
   - src/lib.rs:
     - Introduced `pub enum GcodeFlavor { Klipper, Marlin }` with serde and default.
     - `GcodeSettings`: added `flavor: GcodeFlavor` (serde default) to persist selection.
     - `FDMPath::to_gcode`: gated Klipper‑specific features (`EXCLUDE_OBJECT_DEFINE`, `EXCLUDE_OBJECT_START/END`, macros) behind `flavor == Klipper`; Marlin flavor uses explicit header/footer (G21/G90/M82/G92, temps, optional G28), no Klipper commands. Retraction/Z‑hop logic remains shared; firmware retract G10/G11 available for both flavors if enabled in firmware.
   - src/main.rs:
     - UI: added “G‑code flavor” ComboBox (Klipper/Marlin) in G‑code Settings.
     - Klipper macro fields now only show when flavor is Klipper; added hint for Marlin FWRETRACT requirement when selected.
 - Notes: Backward‑compatible settings load via serde defaults; default flavor is Klipper to preserve prior behavior. `cargo test` passes.
 - Next suggestions: Persist and expose per‑flavor presets; allow disabling homing in Marlin header; optionally support relative extrusion (M83) profiles; consider conditional emission of `EXCLUDE_OBJECT_DEFINE` polygon padding.

2025‑12‑04 11:19 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Add retractions, un‑retractions, lift (Z‑hop) moves on travels, and nearest‑neighbor sequencing with path reversal to the G‑code generator.
 - Changes:
   - src/lib.rs:
     - GcodeSettings: added travel/retraction/order fields (enable_retractions, use_firmware_retract, retract_mm, unretract_extra_mm, retract/unretract speeds, z_hop_mm, z_hop_speed_mm_s, nearest_neighbor_ordering) with defaults.
     - FDMPath::to_gcode: optional greedy nearest‑neighbor ordering per layer that may reverse paths; emits G10/G11 (or absolute‑E based) retract/unretract and optional Z‑hop around non‑extruding travels; keeps E accounting consistent with absolute mode and per‑layer G92.
   - src/main.rs:
     - UI: new “Travel & Retraction” collapsing section (controls for retraction/zhop), and a checkbox for “Nearest‑neighbor path ordering (allow path reversal)”.
 - Notes: All new features are gated off by default to preserve prior output; firmware retracts (G10/G11) optional. Tests pass (`cargo test`).
 - Next suggestions: Add keep‑alive minimum travel distance threshold for retracts; support coast/wipe; expose ordering scope (within feature groups only); optional combing to avoid crossing perimeters.

2025‑12‑04 10:25 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: When alternating side walls are omitted on Random lines generator, also extend the remaining perimeter lines by the same overlap so they bond to the wall beneath.
 - Changes:
   - src/generators.rs:
     - After side-perimeter stitching, when `alternate_omit_side_walls` is active, extend the endpoints of non-closed perimeter runs along their span axis by `face_overlap` (clamped). Skips closed loops; respects per-layer orientation (extend along X on X-line layers, along Y on Y-line layers).
 - Notes: Uses the existing `face_overlap` distance (with 25% side clamp). Build and tests pass (`cargo test`).
 - Next suggestions: Separate control for side-perimeter overlap vs. top/bottom face overlap; visualize extended endpoints in UI hints.

2025‑12‑04 10:17 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Add option to alternately omit side perimeter walls on the Random lines (Poisson) generator and extend infill into the omitted region.
 - Changes:
   - src/generators.rs:
     - RandomLinesOptions: added `alternate_omit_side_walls` (bool, default false).
     - In `generate_random_lines_cube_with`: per-layer orientation computed; when enabled, disables ±X edges on X-line layers and ±Y edges on Y-line layers. In those layers, infill segments are extended past the cube bounds by `face_overlap` along their span axis for adhesion to the perimeter below.
   - src/main.rs:
     - UI: added checkbox under Random lines → Exterior cube perimeter: “Alternate omit side walls” with a brief hint.
 - Notes: Uses existing `face_overlap` as the extension distance (clamped); build and tests pass (`cargo test`).
 - Next suggestions: Separate control for side-wall overlap vs. face fill overlap; allow choosing which orientation (or period N) to omit rather than strictly alternating.

2025‑12‑04 09:53 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: New generator — rectangular cube with alternating random straight-line infill using a Poisson process; keep gyroid face/perimeter ordering; independent X/Y/Z sizes; configurable density and seed.
 - Changes:
   - src/generators.rs:
     - Added `RandomLinesOptions` (side_x/side_y/side_z, layer_height, line_radius, density, seed, per‑face perimeter toggles, face fill spacing/overlap).
     - Implemented `generate_random_lines_cube_with` using a deterministic SplitMix64 RNG and exponential inter‑arrival gaps to sample line positions; alternates orientation per layer (even: X‑span at random Y; odd: Y‑span at random X). Mirrors gyroid’s side‑perimeter stitching and top/bottom face‑fill logic; preserves bottom‑layer ordering (side perimeters → infill → face fills). Added convenience wrapper.
   - src/main.rs:
     - Added `GeneratorKind::RandomLines`, state `random_opts`, UI controls (size X/Y/Z, layer height, line radius, density, seed, perimeters, face‑fill spacing/overlap), and generation/export wiring.
 - Notes: No external RNG deps; SplitMix64 ensures deterministic seeding and WASM compatibility. `cargo test` passes.
 - Next suggestions: Add min spacing or clip probability to avoid over‑dense layers; optional jitter to avoid exact alignment with face fill; expose multiple perimeter loops and spacing like slicers.

2025‑12‑04 09:28 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Route side perimeters contiguously and emit the bottom‑layer perimeter first for better adhesion.
 - Changes:
   - src/generators.rs:
     - Side perimeters: stitch enabled edges in clockwise order into contiguous polylines; when all four sides are enabled, emit a single closed loop to cover corners cleanly.
     - Ordering: collect per‑layer paths into groups (infill, side perimeters, face fills) and on layer 0 output side perimeters first, then infill, then face‑fill lines. Other layers keep previous ordering.
 - Notes: Corners are now connected (no breaks between side edges). Bottom‑layer infill prints after the perimeter for improved first‑layer stick.
 - Next suggestions: Support multiple perimeter loops (outer walls) with configurable count/spacing; allow choosing bottom/top face fill orientation per layer.

2025‑12‑04 00:42 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Add configurable first‑layer height for G‑code output and prevent gyroid infill on solid top/bottom layers when enabled.
 - Changes:
   - src/lib.rs:
     - GcodeSettings: added `first_layer_height_mm` (default 0.24) with serde default.
     - `FDMPath::to_gcode`: layer 0 uses `first_layer_height_mm` for Z and `;HEIGHT`; subsequent layers increment from there using `layer_height_mm`. Extrusion area `line_width * layer_height` now uses the per‑layer height (first vs others).
     - Header prints `; first_layer_height: …` alongside existing fields.
   - src/main.rs:
     - G‑code Settings UI: added “First layer height (mm)” control next to “Layer height (mm)”. Persistence works via existing serde/localStorage.
   - src/generators.rs:
     - In `generate_gyroid_cube_with`, skip adding gyroid iso‑contours for the bottom layer when `perimeter_bottom` is enabled, and for the top layer when `perimeter_top` is enabled. Top/bottom face fills (parallel lines) remain.
 - Notes: This avoids double coverage on solid faces and aligns first‑layer Z/flow with real slicer behavior.
 - Next suggestions: Expose number of solid top/bottom layers (not just booleans), and add first‑layer overrides for speed/fan/temps.

2025‑12‑04 00:33 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Fix gyroid generator producing many tiny, position‑sorted segments; ensure continuous, ordered polylines for G‑code and rendering.
 - Changes:
   - src/generators.rs:
     - Rewrote `marching_squares_iso_contours` to collect all cell segments, quantize endpoints, build adjacency, and stitch globally into long polylines (open chains and closed loops). Dedups successive points and drops degenerate paths. See function end (~lines 442–578).
     - In `generate_gyroid_cube_with`, accept closed loops from contours and avoid filtering that dropped them.
 - Notes: G‑code emission (`FDMPath::to_gcode`) already preserves polyline order; no sorting occurs there. With stitched contours, emitted toolpaths become long continuous sweeps instead of tiny segments.
 - Next suggestions: Add unit tests asserting contour continuity (e.g., average vertices per polyline above a threshold) for default gyroid settings; optionally add curve resampling/smoothing to reduce vertices while preserving shape.

2025‑12‑04 00:18 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Add Klipper EXCLUDE_OBJECT_START/EXCLUDE_OBJECT_END markers alongside existing EXCLUDE_OBJECT_DEFINE.
 - Changes:
   - lib.rs: In `FDMPath::to_gcode`, emit `EXCLUDE_OBJECT_START NAME=gcode_mesh_object` before the first printed polyline and `EXCLUDE_OBJECT_END NAME=gcode_mesh_object` after all toolpaths. Name matches the earlier `EXCLUDE_OBJECT_DEFINE` for consistency. Logic only emits when geometry exists.
 - Notes: This wraps the entire object’s print section, enabling Klipper’s object exclusion and region handling together with the DEFINE polygon.
 - Next suggestions: Option to emit START/END per layer segment for finer exclusion granularity; configurable object name.

2025‑12‑04 00:05 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Add XY offset to G-code and emit EXCLUDE_OBJECT_DEFINE with a padded bounding box at file start for Klipper object exclusion/purge/bed-level regions.
 - Changes:
   - lib.rs:
     - GcodeSettings: added `x_offset_mm` and `y_offset_mm` (default 110.0 each); added `#[serde(default)]` for backward‑compatible settings loads.
     - FDMPath::to_gcode: now prints `; xy_offset: ...` in header; computes global XY bounding box in mm after scale+offset and emits `EXCLUDE_OBJECT_DEFINE NAME=gcode_mesh_object CENTER=.. POLYGON=[[x0,y0],[x1,y0],[x1,y1],[x0,y1],[x0,y0]]` with padding = `0.5*line_width_mm + 2.0` mm; applies XY offsets to all emitted `G0/G1` XY coordinates.
   - main.rs: G‑code Settings UI exposes “X offset (mm)” and “Y offset (mm)” fields under Scene scale. Persistence works via existing serde.
 - Notes: Offsets default to 110/110 to place the object near the bed center. The EXCLUDE_OBJECT_DEFINE polygon is axis‑aligned and padded for safety.
 - Next suggestions: make bbox padding configurable; optionally emit EXCLUDE_OBJECT_START/END around object regions per layer; consider preset offsets per bed size.

2025‑12‑03 23:46 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Add a scrollbar to the left UI panel and implement saving/loading of G‑code settings.
 - Changes:
   - Cargo.toml: added serde + serde_json, enabled web-sys Storage for WASM.
   - lib.rs: derive Serialize/Deserialize for `GcodeSettings`.
   - main.rs:
     - Wrapped left `egui::SidePanel` content in a vertical `egui::ScrollArea` so it scrolls when tall.
     - Added persistence: native writes `dist/gcode_settings.json`; web stores in `localStorage` under key `gcode_settings`.
     - Auto-load settings on startup; added UI buttons under G-code Settings: Save, Load, Reset to Defaults; small status line shows result.
 - Notes: Build/tests pass (`cargo test`). Web path compiles; localStorage used for persistence on WASM.
 - Next suggestions: add auto-save on change toggle; include generator options in the saved profile; allow multiple named presets.

2025‑12‑03 23:38 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Add Klipper start/end macros behind an enable switch for real‑printer testing.
 - Changes:
   - lib.rs: extended `GcodeSettings` with Klipper options: `klipper_use_macros` (bool), `klipper_start_macro`, `klipper_end_macro`, `klipper_bed_param`, `klipper_hotend_param` (with sensible defaults). Updated `FDMPath::to_gcode` to branch: when enabled, emit `<START_MACRO> <BED>=<temp> <HOTEND>=<temp>` at header and `<END_MACRO>` at footer; skip raw M140/M190/M104/M109/G28 in macro mode; still emit G21/G90/M82/G92 for safety. See src/lib.rs (header/footer blocks).
   - main.rs UI: added controls under G‑code Settings — checkbox to enable macros and text fields for macro names/param keys; includes an example hint. See src/main.rs around the G-code panel.
 - Notes: Example matches snippet: `PRINT_START BED=85 HOTEND0=250` and `PRINT_END`. With macros off, legacy temp/home and shutdown codes remain.
 - Suggested next steps: allow templated start/end gcode with placeholders; add first‑layer overrides (speed/fan/temps).

2025‑12‑03 23:32 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: Align generated G-code with real printer needs based on demo_snippet.gcode; add temperature control, layer declarations, and minor quality-of-life commands.
 - Changes:
   - lib.rs: enhanced `FDMPath::to_gcode` to emit M107, M140/M190 (bed), M104/M109 (nozzle), slicer-style `;LAYER_CHANGE` + `;Z:`/`;HEIGHT:`/`BEFORE/AFTER_LAYER_CHANGE`, optional per-layer `G92 E0`, and fan control after first layer; improved footer with M104 S0/M140 S0. See src/lib.rs:186–301.
   - lib.rs: extended `GcodeSettings` with `nozzle_temp_c`, `bed_temp_c`, `wait_for_temp`, `fan_percent`, `reset_e_each_layer` and defaults. See src/lib.rs:532–605.
   - main.rs UI: exposed new G-code settings (temps, wait, fan %, per-layer E reset). See src/main.rs:971–989.
 - Notes: Defaults are conservative (200°C nozzle, 60°C bed, wait enabled, fan 0% after first layer, no per-layer E reset). The output now mirrors key structure from slicers (layer markers) while staying firmware-agnostic.
 - Suggested next steps: optionally add configurable start/end gcode templates; support first-layer overrides (speed/fan/temps); consider Klipper macros (PRINT_START/END) as optional toggle.

2025‑12‑03 22:10 local — Junie (gpt‑5‑2025‑08‑07)
 - Goal: establish AGENTS.md for coordination; capture a current snapshot and index of key files.
 - Changes: added this AGENTS.md with project overview, index, backlog, and usage guidelines for future agents.
 - Notes: UI currently exposes Gyroid/HollowCube with debounce + background regen. Renderer3D draws spline quads using shared WGSL from lib.
 - Suggested next steps: add small tests around generator options; document shader stages and push constants in Renderer3D if evolving the pipeline.
