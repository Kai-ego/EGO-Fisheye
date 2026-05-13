# DomeLens OFX v1.2

GPU lens effects bundle for DaVinci Resolve. Two independent plugins in one bundle:

- **Dome Lens - Fisheye** — fisheye polynomial projection with edge refraction, spectral CA, bloom, and halo spread
- **Dome Lens - Sphere** — glass-ball orthographic refraction (Taylor 5th-order) with the same edge / Glow / Spread pipeline

Both effects share the same UI structure (13 parameters, 4 pages), differing only in their first parameter (FOV vs Sphere Strength) and the projection math.

## Features

- Two projection modes as independent effects (no in-effect Switch)
- Edge refraction band with adjustable width, softness, and strength
- Spectral 3-tap radial chromatic aberration
- Edge band softening (Edge Blur) inline in the main kernel
- HDR-aware bloom on highlights near the sphere rim (Edge Highlight, Bloom Threshold), with soft-knee thresholding to avoid frame-to-frame flicker
- Edge Spread halo outside the sphere via separable Gaussian (independent radius control)
- Three sampling modes: Bilinear (fast), Bicubic Mitchell-Netravali, Lanczos4 (highest quality, default)
- Optional 2x / 4x supersampling for extreme FOV / strong Sphere Strength
- Pre-multiplied alpha output
- CUDA / OpenCL / CPU backends (Windows x64)
- 5-pass GPU pipeline with skip optimisations when bloom or spread are off

## Requirements

- DaVinci Resolve 20 or newer (Studio or free)
- Windows x64
- For CUDA backend: NVIDIA GPU + driver >= 555.x

## Installation

1. Close DaVinci Resolve.
2. **If upgrading from v1.1.x:** delete the old bundle from `C:\Program Files\Common Files\OFX\Plugins\DomeLensFisheye.ofx.bundle`. The bundle was renamed in v1.2.
3. Copy `DomeLens.ofx.bundle` (from `projects/x64/Release/` after build, or from a release) to `C:\Program Files\Common Files\OFX\Plugins\` (requires administrator) — or for development, copy to `%APPDATA%\OFX\Plugins\` (no admin needed).
4. Launch DaVinci Resolve.
5. Both effects appear under **Edit / Color / Fusion page > OpenFX > DomeLens**:
   - Dome Lens - Fisheye
   - Dome Lens - Sphere

The Fisheye plugin ID is preserved across v1.1 → v1.2 (`com.vibecoding.domelens.fisheye`), so existing v1.1 project clips relink automatically.

## Parameters

Both plugins expose 13 parameters across 4 pages. Only the first Lens-page parameter differs.

| Page | Control | Range | Default | Notes |
|---|---|---|---|---|
| Lens | **FOV** (Fisheye only) | 90 - 179 degrees | 170 | Field of view |
| Lens | **Sphere Strength** (Sphere only) | 0 - 1.5 | 1.0 | Glass-ball refraction strength; 0 = no refraction, 1.0 = standard glass ball |
| Lens | View Radius | 0.5 - 1.0 | 0.85 | Sphere radius as fraction of short side |
| Edge | Edge Width | 0 - 0.2 | 0.05 | Refraction band width |
| Edge | Edge Softness | 0 - 0.5 | 0.02 | Alpha falloff width |
| Edge | Edge Refraction | 0 - 1 | 0.30 | Radial refraction strength |
| Edge | Edge Dispersion | 0 - 2 | 1.00 | Spectral CA strength |
| Edge | Edge Blur | 0 - 4 | 0.30 | Edge band softening |
| Edge | Edge Spread | 0 - 1 | 0.00 | Outer-sphere halo strength |
| Edge | Spread Radius | 0 - 50 px | 15 | Gaussian blur radius for halo |
| Glow | Edge Highlight | 0 - 2 | 0.30 | Bloom strength on bright edge pixels |
| Glow | Bloom Threshold | 0 - 1 | 0.70 | Soft-knee luma threshold |
| Quality | Sampling Mode | Bilinear / Bicubic / Lanczos4 | Lanczos4 | |
| Quality | Supersampling | Off / 2x / 4x | Off | Use for 8K + extreme FOV |

## Build from source

See `docs/superpowers/specs/` for design docs (Fisheye v1.0, Fisheye v1.1, Sphere v1.2). Build requirements:

- Visual Studio 2022 (C++ desktop workload)
- CUDA Toolkit 12.4 or newer (12.6 verified)
- Windows SDK 10.0.22xxx

Open `projects/DomeLens.sln`, set Release / x64, Build. Bundle appears at `projects/x64/Release/DomeLens.ofx.bundle`.

## v1.2 changelog

- **NEW:** Dome Lens - Sphere plugin (glass-ball orthographic refraction, Taylor 5th-order). First release.
- **CHANGED:** Bundle renamed `DomeLensFisheye.ofx.bundle` → `DomeLens.ofx.bundle`. Both plugins now ship in one bundle.
- **CHANGED:** Fisheye OFX version 1.1 → 1.2 to match release tag. Behavior unchanged from v1.1.1.
- **INTERNAL:** Source split into `DomeLensCommon.{h,cpp}` + per-plugin files for maintainability. Main kernel gains mode dispatch (zero-cost branch on uniform value).

## Upgrading from v1.1.1

Bundle filename changed but Fisheye plugin ID is preserved. After installing v1.2:
- Existing project clips with the Fisheye effect auto-relink (Resolve identifies by plugin ID, not bundle filename).
- Old bundle file `DomeLensFisheye.ofx.bundle` must be manually deleted to avoid ambiguity (Resolve may otherwise prefer one or the other unpredictably).
- All v1.1.1 parameters carry over unchanged.

## Upgrading from v1.0

v1.1 removed the "Center Compensation" control. v1.1 also added Edge Blur, Edge Spread, Spread Radius (Edge page) and Edge Highlight, Bloom Threshold (Glow page). All new params have sensible defaults.

v1.2 makes no breaking changes on top of v1.1.

## License

TBD - set by project owner before public release.

## Roadmap

- **v1.3 candidates**: bloom pyramid (Jorge Jimenez COD:AW) for wide haze radii > 40px; Sphere-only parameters (IOR, surface normal jitter, inner-ball CA)
- **v2**: Mac / Metal backend, EWA sampling, optional Lens Mist effect
