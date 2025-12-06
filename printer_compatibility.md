# Guide: Generating Printer-Specific G‑code (Klipper, Marlin, Bambu Lab)

This document is meant to be ingested by other LLMs.  
It focuses on:

- What’s safe / expected for each firmware family
- Required / recommended opening and closing stanzas
- Feature support / non‑support (temps, retraction, object exclusion, macros, etc.)
- Quirks that affect G‑code generation

Assumptions:

- Cartesian or CoreXY FDM printers with a single extruder
- Standard metric, absolute coordinate workflow (G21, G90, M82)
- The generator already knows how to emit the actual toolpaths (G0/G1 moves, E extrusion)


---

## 1. Common Baseline Across Firmwares

Most modern firmwares (Klipper, Marlin, Bambu, RepRapFirmware) understand this “safe baseline”:
```
gcode
; --- Common safe header ---
; comment lines start with ';'
G21        ; units in mm
G90        ; absolute XYZ
M82        ; absolute extrusion distances
M107       ; fan off

; optional temperatures (all firmwares generally accept these)
M140 S60   ; set bed temp (no wait)
M104 S200  ; set hotend temp (no wait)
M190 S60   ; wait for bed
M109 S200  ; wait for hotend

G28        ; home all axes
G92 E0     ; zero extruder
```
Footers often look like:
```
gcode
; --- Common safe footer ---
M107           ; fan off
G1 X0 Y0 F6000 ; move head away (optional)
M104 S0        ; turn off hotend
M140 S0        ; turn off bed
M84            ; disable motors
```
These commands are **widely supported** by Klipper, Marlin, and Bambu printers (via their slicers), so a generator can treat them as “baseline” unless a profile explicitly overrides with macros or OEM sequences.

### 1.1. Embedded Thumbnails in G-code (PNG-in-comment blocks)

Some hosts/viewers (notably Klipper UIs like Mainsail/Fluidd) recognize preview images embedded in the G-code header. The image is typically a small PNG (e.g., 32×32 and 200×200) encoded as Base64 and wrapped in comment lines. This project emits blocks like:

```
gcode
; thumbnail begin 200x200 12345
<base64-encoded PNG bytes wrapped to 78 chars>
; thumbnail end
```

Notes:
- This is safe for all firmwares: it’s just comments, ignored by the motion planner.
- Klipper UIs will display these thumbnails; other viewers may also parse them.
- Our native app captures and embeds thumbnails automatically when the setting is enabled. WASM/browser builds do not embed thumbnails due to WebGPU readback limitations.
- The camera framing uses a bounding-sphere fit for consistent framing and a small margin, so the entire model is visible.

---

## 2. Klipper

Klipper is feature‑rich and more forgiving about text commands and macros than traditional firmwares. It’s typically driven via a host (Moonraker/Fluidd/Mainsail).

### 2.1. Start / End via Macros vs Raw G‑code

Typical Klipper configurations define macros like:
```
ini
[gcode_macro PRINT_START]
gcode:
; user-defined sequence
G28
BED_MESH_CALIBRATE
...

[gcode_macro PRINT_END]
gcode:
; user-defined end sequence
M107
M104 S0
M140 S0
M84
```
**Pattern 1: Macro‑driven start/end (preferred for real installs)**

Generator emits:
```
gcode
; --- Klipper header (macro-based) ---
M107                             ; fan off

; pass temps as macro parameters if configured
PRINT_START BED=60 HOTEND0=200

; it is harmless if PRINT_START also calls G21/G90/M82/G92:
G21
G90
M82
G92 E0
; (optionally skip these if you know the macro handles them)
```
And at the end:
```
gcode
; --- Klipper footer (macro-based) ---
M107
PRINT_END
```
**Notes:**

- Macro names and parameter keys are **config-dependent**:
  - Common pattern: `PRINT_START BED=<temp> HOTEND=<temp>`
  - But some setups might use `HOTEND0`, `EXTRUDER`, etc.
- Emitting basic mode‑setting commands (`G21`, `G90`, `M82`, `G92 E0`) after the macro is safe—Klipper will just reapply them.

**Pattern 2: Raw G‑code start/end (macro-less)**

If no macros are configured, a standard, Marlin‑style header is valid Klipper G‑code:
```
gcode
; --- Klipper header (raw) ---
M107
M140 S60
M104 S200
M190 S60
M109 S200
G21
G90
M82
G92 E0
G28
```
Footer:
```
gcode
; --- Klipper footer (raw) ---
M107
M104 S0
M140 S0
M84
```
### 2.2. Object Exclusion (Klipper‑specific)

Klipper supports an **object exclusion** feature to cancel individual objects mid‑print [[1]](https://www.klipper3d.org/Exclude_Object.html).

Key commands:

- `EXCLUDE_OBJECT_DEFINE`
- `EXCLUDE_OBJECT_START`
- `EXCLUDE_OBJECT_END`

**Typical usage pattern:**
```
gcode
; define one logical object, with bounding polygon and center
EXCLUDE_OBJECT_DEFINE NAME=object_0 CENTER=110.000,110.000 \
POLYGON=[[100.0,100.0],[120.0,100.0],[120.0,120.0],[100.0,120.0],[100.0,100.0]]

; ... later, before any toolpath that belongs to object_0:
EXCLUDE_OBJECT_START NAME=object_0

; all G0/G1/E moves for this object
G1 X... Y... E...

; after final moves for this object:
EXCLUDE_OBJECT_END NAME=object_0
```
**Generation guidance:**

- **Supported only by Klipper**; most other firmwares will treat these as unknown commands (Marlin: error or ignore; Bambu: ignored).  
  - If targeting multiple firmware families with the same file, consider **omitting** these commands or making them configurable.
- `EXCLUDE_OBJECT_DEFINE` is usually emitted **once** at the begin of file.
- Wrap **all toolpaths belonging to a single “object”** between one `EXCLUDE_OBJECT_START` and one `EXCLUDE_OBJECT_END`.

### 2.3. Motion & Retraction

- Klipper supports:
  - `G0` / `G1` with `X`, `Y`, `Z`, `E`, `F`.
  - Absolute (`M82`) or relative (`M83`) extrusion.
- Retraction options:
  - Pure E‑based retraction:
    ```gcode
    ; absolute extrusion:
    G1 F2100 E-0.60000   ; retract
    ...
    G1 F1800 E0.60000    ; unretract (with extra prime if desired)
    ```
  - `G10` / `G11` firmware retract (supported if configured):
    ```gcode
    G10 ; retract
    ...
    G11 ; unretract
    ```
- Klipper can be configured for firmware retract, but you **cannot assume** it’s enabled on every printer. Use `G10/G11` only if profile indicates support; otherwise emit explicit `E` moves.

### 2.4. Feature Support / Quirks

- **EXCLUDE_OBJECT***: **Supported (Klipper‑only)**, see above.
- **Temperatures**: `M104/M109/M140/M190` fully supported.
- **Fan**: `M106 S0..255`, `M107` supported.
- **Units/positioning**: `G21`, `G90`, `G91`, `M82`, `M83` supported.
- **Comments**: Semicolon `;` comments are safe.
- **Unknown commands**: Typically generate an error message but **do not crash** the firmware. Avoid spamming unknown commands for portability.


---

## 3. Marlin

Marlin is extremely common on consumer printers (Ender, Anycubic, etc.). It’s often driven from SD/USB, sometimes from OctoPrint.

### 3.1. Typical Marlin Start/End Sequences

**Representative start G‑code:**
```
gcode
; --- Marlin-style header ---
G21          ; mm
G90          ; absolute XYZ
M82          ; absolute E
M107         ; fan off

M140 S60     ; set bed temp
M104 S200    ; set hotend temp
M190 S60     ; wait for bed
M109 S200    ; wait for hotend

G28          ; home all axes
G92 E0       ; reset extrusion
; optionally do a priming line:
G1 Z0.28 F2400
G1 X0.1 Y20 F5000
G1 X0.2 Y200 E15 F1500
G92 E0
```
**Representative end G‑code:**
```
gcode
; --- Marlin-style footer ---
M107          ; fan off
G1 X0 Y220 F3000   ; move bed/head away, printer-dependent
M104 S0       ; hotend off
M140 S0       ; bed off
M84           ; disable steppers
```
For a **generic generator**, you can usually:

- Emit a minimal, safe header (G21, G90, M82, M107, optional temps, G28, G92 E0).
- Leave priming / wiping to user configuration, or provide parametric toggles.

### 3.2. Motion & Retraction

- Marlin supports:
  - `G0/G1` with `X/Y/Z/E/F`
  - `M82/M83` for absolute/relative extrusion
- For retraction:
  - **E‑based retraction** is always available:
    ```gcode
    ; absolute extrusion example:
    G1 F2100 E-0.60000  ; retract
    ...
    G1 F1800 E0.00000   ; unretract to a higher E (or reset with G92 E0)
    ```
  - `G10/G11` firmware retract **only if** `FWRETRACT` is enabled in the firmware build.  
    You cannot assume this on random Marlin printers.
- Recommended strategy:
  - If you don’t control firmware configuration → **use E‑based retractions**, not `G10/G11`.
  - Only use `G10/G11` if a “firmware retract enabled” flag is set in the target profile.

### 3.3. Object Exclusion & Klipper‑style Commands

- Marlin does **not** support Klipper’s `EXCLUDE_OBJECT_*` commands.
- Behavior of unknown commands:
  - Newer Marlin: logs an error, ignores the line.
  - This is usually harmless, but spamming unsupported commands can clutter the console or confuse users.
- For a **Marlin‑only** target profile:
  - Do **not** generate `EXCLUDE_OBJECT_DEFINE`, `EXCLUDE_OBJECT_START`, `EXCLUDE_OBJECT_END`.
- If you must share one G‑code file between Marlin and Klipper:
  - Best to **omit** object exclusion commands entirely.
  - Alternatively, you may conditionally include them only when in a Klipper‑profile mode.

### 3.4. Feature Support / Quirks

- **Temperatures**: `M104`, `M109`, `M140`, `M190` supported.
- **Fans**: `M106/M107` supported.
- **Units & coordinates**: `G20/G21`, `G90/G91`, `M82/M83` supported.
- **Macro‑style commands**: Marlin does have basic `M810–M819 macro` features, but they are **not widely used**; you generally do **not** rely on macro invocation like `PRINT_START` at the firmware level.
- **Flow control**: Supported (`M221` etc.), but not necessary for basic generators.


---

## 4. Bambu Lab (Bambu Studio / X1 / P1 Series)

Bambu Lab printers use a proprietary stack but consume a **G‑code‑like format** primarily produced by **Bambu Studio** or OrcaSlicer.

### 4.1. Recommended Approach

For production use, the safest approach is:

- Let **Bambu Studio / OrcaSlicer** handle:
  - Printer‑specific start/end code,
  - AMS integration,
  - bed leveling, timelapse, etc.
- Use your generator either:
  - As a **post‑processor** on Bambu Studio G‑code, or
  - To generate G‑code that Bambu Studio imports as “custom gcode” / “external toolpaths.”

If you must generate stand‑alone G‑code for Bambu printers, treat them broadly like a Marlin‑style flavor and **do not depend on undocumented Bambu‑specific codes** unless you have a fixed, known target profile.

### 4.2. G‑code Flavor and Header

- Bambu printers **accept standard G‑code commands** (`G0/G1`, `M104`, etc.) but the slicer usually wraps them with:
  - Special structured comments describing job metadata.
  - Printer/filament profiles, etc.
- Without the slicer’s metadata, you may lose some advanced features (automatic metadata in previews, AMS info, etc.), but simple prints can still work if uploaded correctly.

A **minimal Bambu‑compatible header** looks very similar to a Marlin one:
```
gcode
; --- Basic Bambu-compatible header ---
G21       ; mm
G90       ; absolute XYZ
M82       ; absolute E
M107      ; fan off

M140 S60
M104 S200
M190 S60
M109 S200

G28       ; home
G92 E0
```
Advanced Bambu headers (e.g., generated by Bambu Studio) include `;`-prefixed JSON‑like blocks and other metadata — these are **not strictly needed** for a simple command stream but are required for full integration.

### 4.3. Motion, Retraction, and Unsupported Features

- Motion and retraction:
  - Standard `G0/G1 X/Y/Z/E/F`.
  - `M82/M83` for absolute/relative E.
  - E‑based retraction is universally safe:
    ```gcode
    G1 F2100 E-0.60000  ; retract
    ...
    G1 F1800 E0.00000   ; unretract to baseline
    ```
  - `G10/G11` support is **not guaranteed**; prefer explicit `E` moves.
- Object exclusion:
  - No documented support for `EXCLUDE_OBJECT_*`.  
    Assume these commands are **ignored or unknown**, so **do not use them** in Bambu‑targeted profiles.
- Macros:
  - Unlike Klipper, Bambu printers do **not** rely on user‑defined macros like `PRINT_START` at the firmware level for typical workflows.  
  - All logic is usually **expanded** in the slicer‑generated G‑code.

### 4.4. Start/End Quirks

- Many Bambu start codes include:
  - Automatic bed leveling,
  - Flow calibration,
  - Camera / timelapse triggers,
  - AMS operations.
- If you bypass the slicer, you will **not** automatically get these behaviors. Your generator would need to:
  - Explicitly emit any required leveling/calibration G‑codes,
  - Or accept that prints run with the printer’s last known calibration state.

A **conservative, minimal end code** (similar to Marlin) is usually fine:
```
gcode
; --- Basic Bambu-compatible footer ---
M107
G1 X0 Y0 F6000
M104 S0
M140 S0
M84
```
---

## 5. Cross‑Firmware Feature Matrix

### 5.1. High‑Level Capabilities

| Feature / Command                 | Klipper                            | Marlin                               | Bambu (stand‑alone G‑code)          |
|----------------------------------|------------------------------------|--------------------------------------|-------------------------------------|
| `G21` / `G20` units               | Yes                                | Yes                                  | Yes (via standard G‑code)          |
| `G90` / `G91` positioning         | Yes                                | Yes                                  | Yes                                |
| `M82` / `M83` extrusion mode      | Yes                                | Yes                                  | Yes                                |
| `G0/G1` XYZEF moves               | Yes                                | Yes                                  | Yes                                |
| `M104/M109` hotend temp           | Yes                                | Yes                                  | Yes                                |
| `M140/M190` bed temp              | Yes                                | Yes                                  | Yes                                |
| `M106/M107` fan                   | Yes                                | Yes                                  | Yes                                |
| Firmware retract `G10/G11`        | Supported if configured            | Supported if `FWRETRACT` enabled     | Not guaranteed; avoid by default   |
| User macros (`PRINT_START`)       | Central feature                    | Limited, rare in community configs   | Not typical at firmware level      |
| Object exclusion (`EXCLUDE_*`)    | **Fully supported** [[1]](https://www.klipper3d.org/Exclude_Object.html) | **Not supported** (unknown cmd)      | Not documented; treat as unsupported |
| Ignoring unknown commands         | Generally tolerates, logs error    | Generally tolerates, logs error      | Behavior proprietary; avoid         |

### 5.2. Recommended Per‑Firmware Start/End Strategies

**Klipper:**

- Prefer macro‑based:
  - Start: `M107`, `PRINT_START ...`, then (optionally) `G21/G90/M82/G92 E0`.
  - End:  `M107`, `PRINT_END`.
- If macros not used:
  - Use Marlin‑style header/footer.

**Marlin:**

- Use explicit mode setup and temp control:
  - Start: `G21`, `G90`, `M82`, `M107`, `M140/M104/M190/M109`, `G28`, `G92 E0`.
  - End: `M107`, move away, `M104 S0`, `M140 S0`, `M84`.

**Bambu:**

- Ideal: Use Bambu Studio and treat your generator as a tool inside that environment.
- If generating raw G‑code:
  - Use Marlin‑like minimal header/footer.
  - Avoid Klipper‑specific constructs and firmware macros.


---

## 6. Generator Behavior Recommendations

For an LLM designing or modifying a G‑code generator:

1. **Parameterize firmware flavor** (e.g., `"klipper"`, `"marlin"`, `"bambu"`).
2. **Switch on flavor** for:
   - Whether to use macros (`PRINT_START`/`PRINT_END`) or raw G‑code.
   - Whether to emit `EXCLUDE_OBJECT_*`.
   - Whether to use firmware retract (`G10/G11`) vs plain E‑retract.
3. **Always set**:
   - Units: `G21`
   - Absolute axes: `G90`
   - Absolute extrusion: `M82` (unless a relative‑E profile is explicitly requested)
   - Initial extruder zero: `G92 E0`
4. **Temperatures**:
   - If target profile has **0** temps → **skip** all temp commands (assume user pre‑heats or uses macros).
   - Otherwise, emit `M140`, `M104`, followed by `M190`, `M109` if “wait” is enabled.
5. **Fan behavior**:
   - Start with `M107`.
   - Enable fan with `M106 Snnn` after the first layer (commonly used slicer behavior).
6. **End sequences**:
   - If macros available (Klipper): delegate to macro.
   - Else: turn off fan/heaters, optionally move to park position, disable motors.

This separation ensures that the inner toolpath generation stays **firmware‑agnostic**, while a thin, configurable wrapper layer provides firmware‑specific start/end and feature toggles.
