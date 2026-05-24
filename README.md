# DomeLens OFX — Generative Fisheye (v2.1.0)

GPU fisheye effect for DaVinci Resolve. A single plugin that reprojects ordinary wide footage into a physically-faithful circular fisheye and synthesises the peripheral ring the source lens never captured, then layers optical imperfections (chromatic aberration, edge blur, vignette, spectral rim halo) for a real-lens look.

**Plugin:** "Generative Fisheye" under **OpenFX > DomeLens**. Identifier `com.vibecoding.domelens.genfisheye`. Bundle `DomeLens.ofx.bundle`.

> v2.0.0 replaced the old dual **Fisheye (pow)** + **Sphere (Taylor)** effects with this single reprojecting fisheye. v2.1.0 adds the optical post-fx layer.

## How it works

1. **Geometry (1 pass):** each output pixel maps screen→circle (decoupled `Circle Scale`), inverts the equisolid projection to a world ray angle, and reprojects onto the source sensor (rectilinear). Pixels inside the reprojected source rectangle sample real content; pixels outside form a **synthetic ring** mirrored from the source edge (in screen space, so it stays anchored to the rim). `Vignette` is applied here.
2. **Optics (post pass, when CA or Edge Blur > 0):** screen-space chromatic aberration (Simple R/B split or Spectral 9-wavelength rainbow) + a gaussian-disk edge blur, both ramped by `rho²` so they're zero at centre and strongest at the rim.
3. **Halo (3 passes, when Halo Strength > 0):** rim-gated bright content is extracted, blurred with a separable Gaussian, spectrally tinted *after* the blur, and composited additively — the bright spectral rim glow.

Source FOV < output FOV means the periphery is synthesised; for a clean result keep **Link Output to Source FOV** on (the circle then shows exactly the source FOV). A true 8mm/180° fisheye source needs no synthesis.

## Requirements

- DaVinci Resolve 20 or newer (Studio or free)
- Windows x64
- For the CUDA backend: NVIDIA GPU + recent driver

## Installation

1. Close DaVinci Resolve.
2. **Upgrading from v1.x:** delete the old `DomeLens.ofx.bundle` (the effect set changed — the old Fisheye/Sphere effects are gone).
3. Copy `DomeLens.ofx.bundle` (from `projects/x64/Release/` after build) to `C:\Program Files\Common Files\OFX\Plugins\` (requires administrator).
4. Launch Resolve. The effect appears under **Edit / Color / Fusion > OpenFX > DomeLens > Generative Fisheye**.

## Parameters

### Lens
| Control | Range | Default | Notes |
|---|---|---|---|
| Source Lens | iPhone Ultra Wide (120°) / iPhone Main (84°) / Custom | Ultra Wide | Diagonal FOV of the source footage |
| Custom Source FOV | 60 – 180° | 120 | Used only when Source Lens = Custom |
| Link Output to Source FOV | on / off | on | On: circle shows exactly the source FOV (no synthetic ring). Off: set Output FOV independently |
| Output FOV | 60 – 180° | 150 | Field of view the full circle represents (only when unlinked) |
| Circle Scale | 0.3 – 1.5 | 0.86 | On-screen circle size (diameter ÷ frame width). Screen size only — decoupled from the projection |
| Circle Edge Softness | 0 – 0.05 | 0.005 | Anti-aliasing of the circle outline against black |

### Optics
| Control | Range | Default | Notes |
|---|---|---|---|
| Chromatic Aberration | 0 – 1 | 0.15 | Lateral colour fringing, zero at centre, max at rim |
| CA Mode | Simple / Spectral | Spectral | Simple = R/B split; Spectral = smooth 9-wavelength rainbow |
| Edge Blur | 0 – 1 | 0.10 | Resolution falloff toward the rim (gaussian-disk blur) |
| Vignette | 0 – 1 | 0.20 | Radial darkening toward the rim |

### Halo
| Control | Range | Default | Notes |
|---|---|---|---|
| Halo Strength | 0 – 2 | 0.5 | Spectral rim-glow brightness. **0 disables the halo passes** |
| Halo Threshold | 0 – 1 | 0.75 | Brightness above which rim content blooms |
| Halo Spectral | 0 – 1 | 0.5 | Rainbow colour separation of the halo (0 = white). Applied after the blur so it stays visible |

### Quality
| Control | Range | Default | Notes |
|---|---|---|---|
| Sampling Mode | Bilinear / Bicubic / Lanczos4 | Lanczos4 | Bilinear fastest, Lanczos4 sharpest |
| Supersampling | Off / 2x / 4x | 2x | Anti-aliasing for extreme settings |

Output is pre-multiplied RGBA; outside the circle is transparent black (the halo glow can spill slightly past the rim).

## Build from source

- Visual Studio 2022 (C++ desktop workload), MSVC v143
- CUDA Toolkit 12.6
- Windows SDK 10.0.22xxx

Open `projects/DomeLens.sln`, set Release / x64, Build. Bundle appears at `projects/x64/Release/DomeLens.ofx.bundle`. Design docs and plans in `docs/superpowers/`.

Backends: CUDA / OpenCL / CPU (Windows x64), kept logically identical. A standalone `tests/math_check` verifies the projection + optics helper math.

## Changelog

- **v2.1.0** — Optical post-fx: lateral chromatic aberration (Simple/Spectral), gaussian-disk edge blur, radial vignette, content-driven spectral rim halo (separable-gaussian multi-pass, skipped when off). Dropped the Ring Style / Ring Falloff / Halo Size controls (mirror ring + halo size are fixed).
- **v2.0.0** — Replaced the dual pow-Fisheye + Taylor-Sphere effects with a single Generative Fisheye: rectilinear→equisolid reprojection, synthetic mirror ring (screen-space, rim-anchored), Output FOV decoupled from Source FOV, FOV link toggle. Baseline source iPhone 17 Pro Ultra Wide (120°).

## License

TBD — set by project owner before public release.

## Roadmap

- Full-spectral CA refinements; optional film grain / lens flare
- Mac / Metal backend
