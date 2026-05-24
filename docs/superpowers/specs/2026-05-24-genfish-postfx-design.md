# Generative Fisheye — Optical Post-FX Design Spec

**Date:** 2026-05-24
**Status:** Approved (brainstorm), proceeding directly to plan + implementation (user waived the spec-review gate).
**Builds on:** Generative Fisheye v2.0.x (geometry). This adds an optical-imperfection layer → **v2.1.0**.

## Goal

Add a layer of lens-optical imperfections on top of the fisheye geometry so the result reads like real fisheye footage (reference: `bug_imgs/Screenshot - 2026-05-24 15.28.22.png` — a true fisheye with a bright spectral rim halo + rainbow chromatic fringing + edge softening + vignette).

## Scope (this round)

In: **(1) edge spectral chain** = lateral chromatic aberration (CA) + a content-driven spectral rim **halo**; **(2) radial vignette**; **(3) edge sharpness falloff**.

Out: global highlight bloom (user declined), film grain, lens flare/ghosting, geometry bypass.

## Key insight

The reference's "rainbow halo" and "purple fringe" are two faces of one physical effect: strong **lateral chromatic aberration at the rim** + bright edge content blooming. They are designed as one coordinated edge-optics chain, not unrelated modules.

## Locked decisions (from brainstorm)

1. **CA:** cheap RGB 3-channel radial offset first (upgrade to full-spectral multi-sample only if needed). Offset magnitude ∝ `CA · rho²` (zero at centre, max at rim), R sampled outward / B inward / G centre.
2. **Edge softness:** isotropic small blur, radius ∝ `EdgeSoft · rho²`; a few extra taps inline; applied to the real-content samples.
3. **Vignette:** `vig = 1 − Vignette · rho²`, multiplies straight RGB before premult (alpha/circle-edge AA untouched).
4. **Halo:** content-driven rim bloom via **separable 2D Gaussian** (multi-pass), spectral-tinted, additive composite. Rim-gated extraction. `Halo Strength = 0` skips all bloom passes (back to single pass).
5. **Radial profile:** all three inline effects use a fixed `rho²` profile (no exponent knob — strength sliders only).
6. **Architecture:** CA + edge-softness + vignette are inline additions to the existing single main kernel (no extra pass). The halo re-introduces the multi-buffer conditional dispatch (3 extra passes) that v2.0 removed, resurrected from the pre-v2.0 bloom code.

`rho` here is the normalised circle radius already computed in the kernel (0 at circle centre, 1 at rim).

## Architecture — pass structure

**Main kernel (1 pass), per pixel, appended to the existing warp:**
1. Existing: screen→circle (`rho`, `phi`), inside-rect vs ring-mirror → base sample point(s).
2. **CA:** sample R/G/B at radially-offset source positions; `offsetPx = CA · rho² · MAX_CA`, R at `+offset` along the radial direction, B at `−offset`, G unoffset. Applies to the whole circle (real + ring base sample).
3. **Edge softness:** each channel sample becomes a small isotropic average, spread `= EdgeSoft · rho² · MAX_SOFT` (a few taps); zero at centre. Applied to the inside-content sampling (the ring already carries its own mirror-blur + falloff).
4. Existing ring darkening (`br`) for ring pixels.
5. **Vignette:** straight `RGB *= (1 − Vignette · rho²)`.
6. Premult by circle alpha `A`; output base image.

**Halo (3 passes, only when `Halo Strength > 0`):** operate on the base image.
- **Extract:** `luma = luminance(base_rgb)` (premult → already circle-masked); `bright = max(luma − HaloThreshold, 0)`; `rimMask = smoothstep(0.7, 1.0, rho)` (rim band, internal constant); `halo_src_rgb = base_rgb · bright · rimMask`.
- **Blur H:** separable Gaussian horizontal, radius = `radiusPx` (from Halo Size, resolution-independent: `radiusPx = HaloSize · 0.15 · min(W,H)`), `sigma = radiusPx/3`.
- **Blur V + spectral + composite:** Gaussian vertical; spectral tint = offset the bloom's R/G/B radially by `HaloSpectral` (R outward / B inward) → rainbow rim; composite additively:
  - `out_rgb = base_rgb + halo_blurred · HaloStrength`
  - `out_A = max(base_A, halo_lum · HaloStrength)` (so glow blurred into the `rho>1` black surround becomes visible — matches the reference's slight glow spill past the circle).

Total: 1 pass (halo off) or 4 passes (halo on). Reuses the pre-v2.0 separable-bloom kernels and the multi-buffer conditional dispatch (recoverable from git commit `e00a338`).

## Parameters / UI

Existing pages (Lens / Ring / Quality) unchanged. Two new pages:

**📄 Optics page**
| Param | Type | Default | Range |
|---|---|---|---|
| Chromatic Aberration | Double | 0.15 | 0–1 |
| Edge Softness | Double | 0.10 | 0–1 |
| Vignette | Double | 0.20 | 0–1 |

**📄 Halo page**
| Param | Type | Default | Range |
|---|---|---|---|
| Halo Strength | Double | 0.5 | 0–2 (0 = off, skips bloom passes) |
| Halo Threshold | Double | 0.75 | 0–1 |
| Halo Size | Double | 0.3 | 0–1 (maps to `0.15·min(W,H)` px) |
| Halo Spectral | Double | 0.5 | 0–1 (0 = white halo, 1 = strong rainbow) |

Defaults are "subtly on" so the effect looks good out of the box without overpowering. All geometry params unchanged.

## File structure

- `src/kernels/shared_math.h` — re-add `gaussian_weight` (removed in v2.0; the halo blur needs it); add small pure helpers as useful: `vignette_factor(rho, amount)`, `ca_offset(rho, amount, maxPx)`, `halo_rim_mask(rho)`, `halo_bright(luma, threshold)`. Keep all existing helpers.
- `src/kernels/CudaKernel.cu` — extend `GenFisheyeKernel` (CA + edge softness + vignette inline); add 3 bloom kernels + `extern "C"` Run wrappers (resurrect/adapt the pre-v2.0 separable bloom).
- `src/kernels/OpenCLKernel.cpp` — mirror: extend main kernel string; add 3 bloom kernels to the string; cache them; add Run_CL wrappers.
- `src/GenerativeFisheyePlugin.cpp` — add 7 params (define/member/fetch/read/describeInContext two pages); extend `setParams`; re-introduce the multi-buffer conditional dispatch in `processImagesCUDA`/`processImagesOpenCL` (cudaMalloc / clCreateBuffer intermediate buffers when `Halo Strength > 0`); add CPU bloom functions + inline FX in `multiThreadProcessImages`.
- `tests/math_check/math_check.cpp` — checks for the new pure helpers.
- `README.md` — document the Optics + Halo params; bump to v2.1.0.

## Testing

- `math_check`: `gaussian_weight` (peak at 0, 3-sigma tail), `vignette_factor` (1 at rho=0, `1−amount` at rho=1), `ca_offset` (0 at rho=0, `amount·maxPx` at rho=1), `halo_rim_mask` (0 below 0.7, 1 at 1.0, 0.5 at 0.85), `halo_bright` (0 below threshold, `luma−threshold` above).
- Three-backend parity: every inline-FX and bloom formula identical across CUDA / OpenCL / CPU.
- `tests/cross_backend/compare_backends.py`: existing harness (CUDA/OpenCL/CPU PNG diff) applies unchanged.
- Resolve visual sign-off (user) against the reference image.

## Version

v2.1.0 (additive optical layer on top of the v2.0.0 geometry).

## Open items deferred

- Full-spectral CA (multi-wavelength) if the RGB 3-tap rainbow isn't convincing enough.
- Film grain, lens flare/ghosting.
