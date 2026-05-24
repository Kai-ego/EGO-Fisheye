# Generative Fisheye — Lens/FX UI + Blur range + Lens presets

**Status:** approved 2026-05-24 (verbal)
**Base:** v2.1.0 (master). Independent of the parked `feat/ca-ghost` (CA refinement + ghost). Branch `feat/lens-fx-ui`.

## Goal

Three user-requested usability changes on top of v2.1.0:

1. **Stronger Edge Blur** — raise the cap so the rim blur can go meaningfully softer, and densify the blur disk so it stays smooth at large radii.
2. **Two parameter tabs** — group the controls into **Lens** (projection/quality) and **FX** (optical effects).
3. **More Source Lens presets** — add full-frame 16mm / 18mm, and merge full-frame 24mm with the existing iPhone Main (both ≈84°).

Explicitly **NOT** doing (considered and dropped during brainstorm): the Blur/Vignette range+strength parameter split. Vignette stays a single param unchanged.

## Change A — Edge Blur cap + denser disk

Current: `Edge Blur` param range 0–1, default 0.10. Blur radius (px) = `fx_ramp(rho, edgeBlur, 0.01*minWH) = edgeBlur * rho² * 0.01 * minWH`. At max (1.0) the rim blur is only ~1% of the short side. The blur uses `gauss_disk` — a fixed **9-tap single ring** (centre w=1 + 8 taps at radius r, w=0.5, ÷5), which shows octagonal/ring sampling artifacts once r exceeds ~10px.

Changes:
- **Raise the Edge Blur slider max from 1.0 to 3.0** (`setRange`/`setDisplayRange` upper bound). Default stays 0.10, increment 0.01. Existing values keep their exact meaning — this only adds headroom (max rim blur ≈ 3% of the short side).
- **Densify `gauss_disk` from 9-tap (1 ring) to 17-tap (2 rings)** so strong blur stays smooth:
  - centre, w = 1.0
  - inner ring: 8 taps at radius 0.5·r, w = 0.6 each
  - outer ring: 8 taps at radius 1.0·r, w = 0.3 each
  - normalise by Σw = 1 + 8·0.6 + 8·0.3 = 8.2
  - keep the early-out `if (r <= 0.01) return centre sample` (sharp/no-blur path).
  - This is a pure quality improvement to a shared helper; it also slightly improves the CA `gauss_disk` users (Simple CA / nothing else changes behaviorally at small r).

`gauss_disk` lives in `shared_math.h` (used by CUDA + CPU) and is hand-copied as an inline twin in the `OpenCLKernel.cpp` kernel string — both must be updated identically.

## Change B — Lens / FX tabs

Replace the current 4 pages (Lens / Quality / Optics / Halo) with **2 pages**:

- **Lens** (everything "above CA" — projection + render quality):
  Source Lens, Custom Source FOV, Link Output to Source FOV, Output FOV, Circle Scale, Circle Edge Softness, Sampling Mode, Supersampling.
- **FX** (CA and below — optical effects):
  Chromatic Aberration, CA Mode, Edge Blur, Vignette, Halo Strength, Halo Threshold, Halo Spectral.

Param ids, labels, hints, defaults, ranges are unchanged (except Edge Blur's max from Change A). Only the page grouping and the order (params added to the page in the order listed above) change. Param ids unchanged ⇒ saved-project values preserved.

## Change C — Source Lens presets

Current ChoiceParam options: `iPhone Ultra Wide (120°)` (0), `iPhone Main (84°)` (1), `Custom` (2). `presetFovDeg(idx, customFov)` returns 120 / 84 / customFov.

New option list (FOV descending; full-frame diagonal = √(36²+24²) = 43.27mm, FOV = 2·atan(diag/2f)):

| idx | label | diagonal FOV |
|---|---|---|
| 0 | iPhone Ultra Wide (120°) | 120 |
| 1 | Full-frame 16mm (107°) | 107 |
| 2 | Full-frame 18mm (100°) | 100 |
| 3 | iPhone Main / FF 24mm (84°) | 84 |
| 4 | Custom | customFov |

`presetFovDeg` returns: 0→120, 1→107, 2→100, 3→84, else→customFov. (24mm full-frame ≈ iPhone Main ≈ 84°, merged into one option per user.)

Note: the Custom index moves from 2 to 4. Acceptable for in-development use; saved projects that stored "Custom" (was 2) would now read as "Full-frame 18mm" — not a concern at this stage.

## Architecture / testing

- Single plugin file `src/GenerativeFisheyePlugin.cpp` for B + C and the Edge Blur max (A's param) + `presetFovDeg`.
- `gauss_disk` densify: `src/kernels/shared_math.h` (CUDA+CPU) + the inline twin in `src/kernels/OpenCLKernel.cpp`. CUDA `CudaKernel.cu` picks it up via the header; no CUDA kernel edit needed.
- Three backends must stay identical (the `gauss_disk` twin is the only cross-backend math here).
- `math_check`: add a constant-image check for the densified `gauss_disk` (a flat image must return the constant — verifies the new weights normalise). Rebuild math_check separately (not in main .sln).
- **Build verification**: after building, confirm the bundle `.ofx` is fresh + contains the new strings (e.g. `Full-frame 16mm`) — the PostBuildEvent copy has silently skipped on incremental builds before; do not trust "Build succeeded" alone.
- No OFX version bump.

## Out of scope

Blur/Vignette range+strength split; any CA/ghost work (that's `feat/ca-ghost`); README/tag (separate close-out).
