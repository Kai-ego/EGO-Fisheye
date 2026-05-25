# Generative Fisheye — more presets + Edge Fill + Quality preset

**Status:** approved 2026-05-24 (verbal)
**Base:** continues `feat/lens-fx-ui` (on top of the Lens/FX groups + blur cap + 17-tap disk + decoupled blur already on that branch).

## Goal

Three additions, all driven by user requests:

1. **More Source Lens presets** — add full-frame 10 / 12 / 20 / 28 mm.
2. **Edge Fill dropdown** — let the user choose how the synthetic outer ring is generated: **Mirror** (current) or **Edge Stretch** (new).
3. **Quality preset** — replace the two separate Sampling Mode + Supersampling dropdowns with a single **Quality** dropdown (Low / Medium / High / Best).

## Change 1 — Source Lens presets

`presetFovDeg` + the Source Lens ChoiceParam grow to 9 options (FOV descending, full-frame diagonal 43.27mm):

| idx | label | FOV |
|---|---|---|
| 0 | Full-frame 10mm (130°) | 130 |
| 1 | Full-frame 12mm (122°) | 122 |
| 2 | iPhone Ultra Wide (120°) | 120 |
| 3 | Full-frame 16mm (107°) | 107 |
| 4 | Full-frame 18mm (100°) | 100 |
| 5 | Full-frame 20mm (94°) | 94 |
| 6 | iPhone Main / FF 24mm (84°) | 84 |
| 7 | Full-frame 28mm (75°) | 75 |
| 8 | Custom | customFov |

Default = **2 (iPhone Ultra Wide)** — the project baseline. 10/12mm are rectilinear ultra-wides (valid rectilinear sources, not fisheye), so reprojection is fine; FOV 130 max stays well under the tan blow-up clamp (89.5°).

## Change 2 — Edge Fill (outer-ring synthesis mode)

New ChoiceParam **Edge Fill** (Lens group): `Mirror` (0, default) / `Edge Stretch` (1). Black is NOT exposed.

The main kernel already carries a `ringStyle` int (currently 0 hardcoded = mirror; the old `==1` branch was a black fill). **Reinterpret that slot as the edge-fill mode** (no signature change): 0 = mirror (existing reflection), 1 = edge stretch. Replace the black branch with edge stretch; document the reinterpretation. The dead `ringFalloff` arg stays passed as 0 (untouched, out of scope).

- **Mirror** (`else` branch, unchanged): reflect rho across the barrel boundary, sample inward content.
- **Edge Stretch** (`== 1` branch, new): along the azimuth (cosp,sinp), sample the source pixel AT the rect boundary (radius `r_bnd = ring_boundary(...)`, point `r_bnd·(cosp,sinp)` mapped to source px) for ALL periphery pixels → radial streaks (the edge pixel "stretched" outward). `br = 1`.

Applies to all three backends (CUDA `GenFisheyeKernel`, OpenCL twin, CPU `cpuMainPass`), identical.

The UI Edge Fill value is read in `setupAndProcess` and passed into the existing `ringStyle` argument of `setParams` (replacing the current hardcoded `0`).

## Change 3 — Quality preset (replaces Sampling Mode + Supersampling)

Remove the two ChoiceParams `kParamSamplingMode` and `kParamSuperSample` from the UI (and their `GenFisheyePlugin` members/fetches). Add one **Quality** ChoiceParam (Lens group):

| Quality | Sampling Mode | Supersampling |
|---|---|---|
| Low (0) | Bilinear | Off |
| Medium (1) | Bicubic | Off |
| **High (2, default)** | Lanczos4 | 2× |
| Best (3) | Lanczos4 | 4× |

Default High = exactly today's default behavior (Lanczos4 + 2×), so nothing changes unless the user picks another level. `setupAndProcess` maps Quality → (samplingMode, superSample) and passes those to `setParams`. **The Processor and all kernels are unchanged** — they still take `samplingMode` + `superSample` ints; only the UI consolidates.

## UI grouping (unchanged mechanism — collapsible Groups)

- **Lens group**: Source Lens, Custom Source FOV, Link Output to Source FOV, Output FOV, Circle Scale, Circle Edge Softness, **Edge Fill** (new), **Quality** (new, replacing the two old quality params).
- **FX group**: Chromatic Aberration, CA Mode, Edge Blur, Vignette, Halo Strength, Halo Threshold, Halo Spectral. (Unchanged.)

## Architecture / testing

- Change 2 = kernel math in 3 backends (the only cross-backend change); the edge-stretch branch is pure projection sampling, no new shared_math helper needed (`ring_boundary` already exists).
- Changes 1 & 3 = `GenerativeFisheyePlugin.cpp` only (presets + param plumbing). No kernel change for 1 or 3.
- Three backends identical. No OFX version bump.
- **Build verification**: after build confirm the bundle `.ofx` is fresh + contains a new string (e.g. `Edge Stretch`, `Full-frame 10mm`) — PostBuildEvent has silently skipped before; don't trust "Build succeeded" alone.
- math_check: no new pure-math helper, so no new check required (edge-stretch uses existing `ring_boundary`, already tested).

## Out of scope
Black edge-fill, removing the dead `ringFalloff`, any CA/ghost work (that's `feat/ca-ghost`).
