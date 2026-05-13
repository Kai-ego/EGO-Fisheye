# DomeLens OFX - Fisheye v1.1

Single-pass GPU fisheye lens distortion plugin for DaVinci Resolve, with edge refraction, spectral chromatic aberration, edge softening, HDR-aware bloom, and outside-sphere halo spread.

## Features

- Fisheye polynomial projection, FOV 90 to 179 degrees
- Edge refraction band with adjustable width, softness, and strength
- Spectral 3-tap radial chromatic aberration
- Edge band softening (Edge Blur) inline in the main kernel
- HDR-aware bloom on highlights near the sphere rim (Edge Highlight, Bloom Threshold), with soft-knee thresholding to avoid frame-to-frame flicker
- Edge Spread halo outside the sphere via separable Gaussian (independent radius control)
- Three sampling modes: Bilinear (fast), Bicubic Mitchell-Netravali, Lanczos4 (highest quality, default)
- Optional 2x / 4x supersampling for extreme FOV
- Pre-multiplied alpha output
- CUDA / OpenCL / CPU backends (Windows x64)
- 5-pass GPU pipeline with skip optimisations when bloom or spread are off

## Requirements

- DaVinci Resolve 20 or newer (Studio or free)
- Windows x64
- For CUDA backend: NVIDIA GPU + driver >= 555.x

## Installation

1. Download `DomeLensFisheye.ofx.bundle` (from `projects/x64/Release/` after build, or from a release).
2. Copy the bundle folder to `C:\Program Files\Common Files\OFX\Plugins\` (requires administrator privileges).
3. Restart DaVinci Resolve.
4. The plugin appears under **Edit / Color / Fusion page > OpenFX > DomeLens > Dome Lens - Fisheye**.

## Parameters

| Page | Control | Range | Default | Notes |
|---|---|---|---|---|
| Lens | FOV | 90 - 179 degrees | 170 | Field of view |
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

See `docs/superpowers/specs/` and `docs/superpowers/plans/` for the design and implementation plan. Build requirements:

- Visual Studio 2022 (C++ desktop workload)
- CUDA Toolkit 12.4 or newer (12.6 verified)
- Windows SDK 10.0.22xxx

Open `projects/DomeLensFisheye.sln`, set Release / x64, Build. Bundle appears at `projects/x64/Release/DomeLensFisheye.ofx.bundle`.

## Upgrading from v1.0

v1.1 removes the "Center Compensation" control (it had no practical use). Existing comps saved under v1.0 will load under v1.1 with that parameter dropped - the host (DaVinci Resolve) typically handles this silently or with a non-fatal warning. All other v1.0 params auto-migrate.

v1.1 adds Edge Blur, Edge Spread, Spread Radius (Edge page) and Edge Highlight, Bloom Threshold (Glow page). All new params have sensible defaults; effects are off by default for Edge Spread (default 0), and modest for Edge Blur / Edge Highlight (default 0.3).

## License

TBD - set by project owner before public release.

## Roadmap

- **v1.2**: bloom pyramid (Jorge Jimenez COD:AW) for wide haze radii > 40px
- **v2**: DomeLens Sphere companion plugin, Mac / Metal backend, EWA sampling, optional Lens Mist effect
