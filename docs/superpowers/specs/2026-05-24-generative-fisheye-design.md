# Generative Fisheye — Design Spec

**Date:** 2026-05-24
**Status:** Approved (brainstorm), pending implementation plan
**Supersedes:** DomeLens OFX Fisheye (pow) + Sphere (Taylor) effects — both removed in this version.

## Goal

A single DaVinci Resolve OFX effect that takes ordinary wide-angle footage (baseline: iPhone 17 Pro Ultra Wide, 13mm / 120° diagonal) and reprojects it into a physically-faithful 180° circular fisheye — **synthesising the peripheral ring that the source lens never captured** (radial mirror + darken/soften), so the result reads like a real circular-fisheye capture rather than a cropped frame.

## Why this exists (the core problem)

A post-process warp can only redistribute the pixels already in the source; it cannot add field of view. A real circular fisheye (the reference, `bug_imgs/Screenshot - 2026-05-24 11.34.45.png`) optically captures ~180° — far more than a phone wide lens. The honest gap:

| Source lens | Diagonal FOV | Synth ring (equisolid, % of radius) |
|---|---|---|
| iPhone 17 Pro Ultra Wide | ~120° | outer ~13% |
| iPhone 17 Pro Main (Wide) | ~84° | outer ~33% |
| 10–18mm @ 10mm (≈16mm equiv) | ~100° | outer ~23% |
| Real 180° fisheye | 180° | 0% |

We deliberately **add content** to fill that ring. Because a real fisheye's extreme periphery is naturally dark and soft, a mirrored + darkened + blurred synthetic ring is physically plausible, not an obvious fake. The iPhone Ultra Wide is the baseline because its ring is the smallest tractable gap (~13%) that lands exactly in the natural-vignette zone.

## Scope

**In (v1 / v2.0.0):** geometric reprojection + circular framing + outer-ring synthesis. This is the complete "Approach C" geometry.

**Out:** all post-FX — glow / halo / bloom / glass thickness / chromatic aberration / edge highlights. (These were the old DomeLens edge/glow chain; explicitly excluded here.)

## Locked decisions (from brainstorm)

1. **v1 scope:** warp + circular crop + outer-ring synthesis (full C geometry). Outside circle = black/transparent.
2. **Projection:** equisolid only (`r = 2f·sin(θ/2)`). No selectable projection set.
3. **FOV control:** lens-preset dropdown + **output fixed at 180°**.
4. **Circle framing:** a `Circle Scale` screen-size slider, **fully decoupled** from the projection math (see decoupling lesson below). Default 0.86 ≈ reference image.
5. **Outer ring:** radial mirror (reflect source edge outward) + darken/soften falloff toward the rim.
6. **Packaging:** replace both old factories; single-effect bundle; reuse the scaffolding (Processor skeleton, sampling, multi-backend, math_check), drop the pow + Taylor math.
7. **Geometry model:** A — physical reprojection (rectilinear source → equisolid output). Preset FOV has real physical meaning.

### Decoupling invariant (hard-won, do not violate)

Per memory `sphere-math-decoupling`: **`Circle Scale` controls only the on-screen size of the circle. It must never enter the projection math.** The projection always maps 180° → the unit circle; `Circle Scale` only changes how the unit circle maps to screen pixels (plus the short-side-square handling). Violating this re-creates the v1.2.x "resize changes the distortion" bug cycle.

## Architecture — per-pixel pipeline (inverse map, output → source)

GPU per-pixel, inverse sampling. Single pass (no multi-pass chain).

**Constants (from params + source clip):**
- Output FOV = 180° → max ray angle `θ_max = 90°`.
- Source diagonal half-FOV `θ_s = sourceFOV / 2` (e.g., 120° → 60°).
- Rectilinear diagonal scale `K = tan(θ_s)`.
- Source rect half-extents from **actual source aspect** `a = W/H` (PAR-corrected, read at render time), half-diagonal normalised to 1:
  - `halfW = a / sqrt(a² + 1)`
  - `halfH = 1 / sqrt(a² + 1)`
  - (16:9 → 0.872/0.490; 3:2 → 0.832/0.555; 4:3 → 0.800/0.600; 1:1 → 0.707/0.707; 2.39:1 → 0.922/0.386)

**Per pixel (x, y):**

1. Convert to circle-centred coords, applying `Circle Scale`, `Center X/Y`, and short-side-square handling (the `W` factor reused from prior work). Get normalised radius `ρ` and azimuth `φ`.
   - `ρ > 1` → outside circle → `α = 0` (with `soft_alpha(ρ, CircleEdgeSoftness)` AA at the rim).
2. **equisolid inverse:** `θ_out = 2·asin(ρ · sin(45°))` (ρ=1 → 90°, ρ=0 → 0°).
3. **rectilinear reproject:** source-plane radius `r_src = tan(θ_out) / K`; split `u = r_src·cosφ`, `v = r_src·sinφ`.
4. **hit test:** `|u| ≤ halfW AND |v| ≤ halfH AND θ_out < 90°` → inside source → sample real content (quality mode below).
5. **else → outer ring** (synthesis below).
6. Output premultiplied (existing convention).

### Outer-ring synthesis

When `(u,v)` is outside the source rect (or `θ_out ≥ 90°`):

1. **boundary radius** along azimuth φ: `r_bnd(φ) = min( halfW/|cosφ|, halfH/|sinφ| )` (handle `cosφ`/`sinφ → 0`).
2. **radial mirror:** `r_mir = clamp(2·r_bnd − r_src, 0, r_bnd)`; mirrored sample at `(r_mir·cosφ, r_mir·sinφ)`. C0-continuous at the boundary (value matches; derivative flips → natural "fold").
3. **falloff** (one knob, `Ring Falloff`, drives both):
   - ring progress `p = clamp( (ρ − ρ_bnd)/(1 − ρ_bnd), 0, 1 )` (screen-space; 0 at source boundary, 1 at circle rim).
   - darken: `brightness = 1 − RingFalloff·p` (analytic, free).
   - soften: small radial box average, `spread ∝ RingFalloff·p` (a few taps, only in the ring; spread = 0 at the boundary so the real↔synthetic transition is smooth).
4. **Ring Style = Black:** skip steps 1–2; ring `rgb = 0`, `α = 1` (still part of the round image); keep only the circular shape.

## Parameters / UI

**📄 Lens page**
| Param | Type | Default | Range | Notes |
|---|---|---|---|---|
| Source Lens | Choice | iPhone Ultra Wide (120°) | UltraWide / Main (84°) / Custom | preset = diagonal FOV |
| Custom Source FOV | Double° | 120 | 60–180 | honoured only when Source Lens = Custom |
| Circle Scale | Double | 0.86 | 0.3–1.5 | screen size only; decoupled from projection |
| Center X | Double | 0 | −1…1 | circle centre offset |
| Center Y | Double | 0 | −1…1 | circle centre offset |
| Circle Edge Softness | Double | 0.005 | 0–0.05 | rim AA vs black; reuses `soft_alpha` |

**📄 Ring page**
| Param | Type | Default | Range | Notes |
|---|---|---|---|---|
| Ring Style | Choice | Mirror | Mirror / Black | Black = vignette only, no synthetic content |
| Ring Falloff | Double | 0.5 | 0–1 | drives darken + soften together; 0 = mirror to rim, 1 = quick fade to black |

**📄 Quality page** (reused)
| Param | Type | Default | Options | Notes |
|---|---|---|---|---|
| Sampling | Choice | Lanczos4 | Bilinear / Bicubic / Lanczos4 | reuse `shared_math` samplers |
| Supersample | Choice | 2× | Off / 2× / 4× | reuse |

Output FOV is **not exposed** (fixed 180° per decision 3).

## File structure

**New**
- `src/GenerativeFisheyePlugin.cpp` — single OFX file: Processor + Plugin + Factory + `getPluginIDs` (single factory) + full `describeInContext` + CPU `multiThreadProcessImages` path.

**Modified**
- `src/kernels/shared_math.h` — **keep** sampler family (`sample_bilinear`/`sample_bicubic`/`sample_lanczos4`, `lanczos4_weight`, `soft_alpha`); **remove** `fisheye_project` (pow), `sphere_project` (Taylor), `gaussian_weight`, `bloom_threshold_softknee`, `compute_band_gate`; **add** `equisolid_inverse(ρ)→θ`, `rectilinear_reproject`, `ring_boundary(φ, halfW, halfH)`, `ring_mirror`.
- `src/kernels/CudaKernel.cu` — rewrite main kernel to the single-pass pipeline.
- `src/kernels/OpenCLKernel.cpp` — string-mirror the same logic.
- `projects/DomeLens.vcxproj` — drop the 3 deleted `.cpp`, add the new file; bundle-copy step unchanged.

**Deleted**
- `src/DomeLensCommon.{h,cpp}`, `src/DomeLensFisheyePlugin.cpp`, `src/DomeLensSpherePlugin.cpp`.

**Multi-backend:** CPU / CUDA / OpenCL three-way kept symmetric (the new logic is simpler than the old multi-pass chain).

## Plugin identity

- Bundle name: `DomeLens.ofx.bundle` (project continuity; users keep their install path).
- Plugin identifier: `com.vibecoding.domelens.genfisheye` (single factory).
- Label: "Generative Fisheye"; grouping: "DomeLens".
- Version: **v2.0.0** (breaking — removes the old Fisheye/Sphere effects).
- Source dimensions + PAR read from `srcImg` bounds + clip PAR at render time → feeds `halfW`/`halfH`.

## Testing

- `tests/math_check/math_check.cpp` — swap projection tests:
  - `equisolid_inverse` at ρ = 0 / 0.5 / 1 (→ 0° / known / 90°).
  - `rectilinear_reproject` round-trip for a known angle.
  - `ring_boundary` for known φ and aspect (axis-aligned and diagonal directions).
  - `halfW`/`halfH` formula for 16:9, 4:3, 3:2.
  - mirror reflection identity (`r_src = r_bnd` → `r_mir = r_bnd`; symmetry about boundary).
  - keep existing sampler tests unchanged (reused).
- `tests/cross_backend/compare_backends.py` — drive the single effect (drop the Fisheye/Sphere mode argument).

## Edge cases & notes

- `cosφ` or `sinφ → 0` (axis directions) in `ring_boundary`: take the other axis term; guard divide-by-zero.
- `θ_out → 90°`: `tan` blows up → ray is always outside the source rect → ring. No special case needed beyond the `θ_out < 90°` hit-test guard.
- Source rect maps to a **barrel region** in the disk (corners reach furthest, edges fall short), so the synth region is "circle minus barrel", not a clean annulus. The boundary mirror handles this naturally per-azimuth.
- Deep ring (`r_mir < 0`) only occurs for very narrow source FOV; clamped to 0.
- Anamorphic / non-square PAR handled by PAR-correcting `a` before computing half-extents.

## Open items deferred (not in this version)

- AI-outpainted peripheral plate (ComfyUI) as a higher-quality ring tier.
- Lens-preset table expansion (GoPro / action-cam presets).
- "FOV reference" toggle (diagonal vs horizontal) if a user needs it.
