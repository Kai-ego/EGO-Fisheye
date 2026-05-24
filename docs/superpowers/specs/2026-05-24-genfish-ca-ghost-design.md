# Generative Fisheye — CA Refinement + Ghosting (v2.2.0)

**Status:** approved 2026-05-24
**Builds on:** v2.1.0 optical post-fx (`2026-05-24-genfish-postfx-design.md`)

## Goal

Two optical-imperfection upgrades on top of the v2.1.0 Optics/Halo layer:

1. **CA refinement** — make lateral chromatic aberration look real instead of a uniform full-frame rainbow tint. No new controls.
2. **Ghosting** — content-driven lens-flare ghosts: a chain of soft coloured discs reflected through the circle centre from bright sources. One new control.

Everything else from v2.1.0 (geometry, edge blur, vignette, halo) stays as-is. Per user, no other post-fx (no streaks/starburst, no film grain, no extra realism passes) in this round.

## Decisions (locked during brainstorm)

| Topic | Decision |
|---|---|
| CA refinement direction | Edge-aware gating **and** purple fringing |
| Purple fringing model | Emergent from spectral weighting (no dedicated control) |
| Ghost shape | Soft coloured disc chain (gaussian discs) |
| Ghost controls | **Ghost Strength only**; count/spacing/tint/dispersion/threshold all hardcoded |
| Ghost bright source | Shared bright-extraction with halo; reuse **Halo Threshold** |

## Section 1 — CA refinement (modify `GenFisheyeOpticsKernel`)

Two changes inside the existing screen-space Optics kernel. No new parameters; `Chromatic Aberration` (amount) and `CA Mode` (Simple/Spectral) are unchanged in the UI.

### 1a. Edge gating

The current kernel shifts R/B radially for **every** pixel, so flat colour areas get tinted — that is the "呆/fake" look. Real lateral CA is only visible at high-contrast edges.

- Compute a local luma gradient: sample base-image luma at the 4 neighbours (±1 px in x and y), take `gradMag = sqrt(dx*dx + dy*dy)` (or `|dx|+|dy|` — pick in plan, verify in math_check).
- `edgeMask = smoothstep(EDGE_LO, EDGE_HI, gradMag * EDGE_K)` with hardcoded constants.
- Final colour = `lerp(unshifted_sample, ca_shifted_sample, edgeMask)`.
- Applies to **both** Simple and Spectral modes (it is just a blend factor on the CA result).
- Flat regions: `edgeMask → 0` → no shift → pristine. Edges: `edgeMask → 1` → full CA.

### 1b. Purple fringing (emergent)

Re-skew the Spectral path's 9-wavelength weights so high-contrast edges fringe magenta/violet instead of a symmetric rainbow:

- Bias the spectral weights toward the **violet and red extremes**, lighter on green — magenta = R+B without G appears at the transition.
- Blue end offset slightly larger than red (short wavelengths refract more — realistic dispersion asymmetry).
- Weights must still normalise per channel (the `swR/swG/swB` normalisation in the current kernel stays; math_check verifies the new weights sum correctly).

**Cost:** ~4 extra taps/pixel in the Optics pass (only runs when CA or Edge Blur > 0). Negligible.

## Section 2 — Ghosting (new pass + 1 control)

### Shared bright extraction

- The existing `HaloExtractKernel` becomes a **shared** pass that runs when **Halo Strength > 0 OR Ghost Strength > 0**.
- It outputs a **downsampled + lightly softened** bright buffer (bright = content above `Halo Threshold`, rim-gated as today for the halo's use).
- Both halo and ghost consume this buffer. Threshold control is the existing **Halo Threshold** (shared, no new threshold control).

### Ghost gather pass (new)

For each output pixel, gather along the line through the circle centre:

- Direction toward centre: `dir = centre - uv`.
- Sample the bright buffer at **5 hardcoded mirror-scaled positions**: `pos_i = centre + dir * scale_i`, with hardcoded `scale_i` (e.g. `{-0.5, -0.25, 0.35, 0.6, 1.3}` — final values picked in plan).
- Each tap:
  - small gaussian kernel (reuse `gauss_disk`) → soft disc;
  - × a hardcoded **per-ghost colour tint** (subtle alternating warm/cool);
  - × a **chromatic separation** that grows with distance from centre (more spectral toward the rim);
  - × hardcoded falloff weight.
- Accumulate, scale by `Ghost Strength`.

### Composite

- Additive composite onto the (post-halo) result; **lift alpha** so ghosts can spill outside the circle (same pattern as the halo composite).

### Pass order

```
main (geometry + vignette)
  → optics            (if CA > 0 OR Edge Blur > 0)
  → extract           (shared; if Halo > 0 OR Ghost > 0)
  → halo H, halo V + composite   (if Halo > 0)
  → ghost gather + composite     (if Ghost > 0)
```

Ghosts sample the **extract** buffer (not the halo-blurred buffer), so ghost is independent of Halo Strength.

### Control

- New **Ghost Strength** (0–2, default e.g. 0.0 or low; **0 skips the entire ghost pass**).
- Lives on the current Halo page; rename the page **"Glow / Flare"**.
- All else hardcoded: count (5), scales, per-ghost tints, dispersion, disc kernel size.

## Architecture / testing / cost

- Three backends (CUDA / OpenCL string / CPU) kept strictly identical — old rule, reviews enforce parity.
- `tests/math_check` additions: edge-gradient gate, ghost mirror-scale position formula, re-skewed spectral weight normalisation. **math_check is NOT in the main .sln — rebuild `tests/math_check/math_check.vcxproj` separately and run it** (known silent-fail trap).
- Conditional dispatch: all features off → zero extra passes. Ghost alone → only extract + gather run.
- Execution: subagent-driven, **all subagents on Opus**, each task gets spec-compliance + cross-backend-parity review.

## Out of scope (this round)

Streaks / starburst, film grain, anamorphic flare, dedicated purple-fringe control, exposed ghost count/dispersion, Mac/Metal. (Roadmap, not now.)

## Version

Ships as **v2.2.0**.
