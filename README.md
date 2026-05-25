# egotv.Fisheye — OFX fisheye effect for DaVinci Resolve (v2.3.1)

GPU fisheye effect for DaVinci Resolve. A single plugin that reprojects ordinary wide footage into a physically-faithful circular fisheye and synthesises the peripheral ring the source lens never captured, then layers optical imperfections (chromatic aberration, edge blur, vignette, spectral rim halo) for a real-lens look.

**Plugin:** "egotv.Fisheye" under **OpenFX > egotv**. Identifier `com.egotv.fisheye`. Bundle `Fisheye.egotv.ofx.bundle`. (Internal source/project names are still "DomeLens".)

> v2.0.0 replaced the old dual **Fisheye (pow)** + **Sphere (Taylor)** effects with this single reprojecting fisheye. v2.1.0 added the optical post-fx layer. v2.2.0 reorganises the UI into Lens / FX groups, adds lens presets + an Edge Fill mode + a Quality preset, raises the Edge Blur ceiling, and makes Edge Blur achromatic. v2.3.0 adds a bilingual (Simplified Chinese / English) UI.

**Language:** the parameter UI is bilingual and auto-selected — it follows **DaVinci Resolve's** UI language (read from Resolve's own log), falling back to the **Windows** system language if that can't be determined. The effect name "egotv.Fisheye" and group "egotv" stay English. Detection happens once when the effect is described; switch Resolve's language and relaunch to change it.

## How it works

1. **Geometry (1 pass):** each output pixel maps screen→circle (decoupled `Circle Scale`), inverts the equisolid projection to a world ray angle, and reprojects onto the source sensor (rectilinear). Pixels inside the reprojected source rectangle sample real content; pixels outside form a **synthetic outer ring** (`Edge Fill`: Mirror reflects the source edge inward, or Edge Stretch smears the boundary pixel outward). `Vignette` is applied here.
2. **Optics (post pass, when CA or Edge Blur > 0):** screen-space chromatic aberration (Simple R/B split or Spectral 9-wavelength rainbow) and a 17-tap gaussian-disk edge blur, both ramped by `rho²` (zero at centre, strongest at rim). The edge blur is **achromatic** — it no longer feeds the spectral spread, so blur with CA = 0 adds no colour.
3. **Halo (3 passes, when Halo Strength > 0):** bright content is extracted (shared full-circle bright buffer), blurred with a separable Gaussian, spectrally tinted *after* the blur, rim-gated, and composited additively — the bright spectral rim glow.

Source FOV < output FOV means the periphery is synthesised; for a clean result keep **Link Output to Source FOV** on (the circle then shows exactly the source FOV). A true 8mm/180° fisheye source needs no synthesis.

**Usage note — Circle Scale & the synthetic ring:** the source is rectangular but the fisheye is round, so the parts of the circle the source can't cover (largest top/bottom for wide 16:9 footage) are always synthetic. Keep **Circle Scale large enough that the circle fills or exceeds the frame** so that synthetic top/bottom band is cropped off-screen. Shrinking Circle Scale reveals the full circle — including the synthesised periphery, which is necessarily fabricated and looks strongest where the source is shortest. This asymmetry is inherent to faking a fisheye from flat footage (a physical fisheye captures the whole circle directly and has no such band).

## Requirements

- DaVinci Resolve 20 or newer (Studio or free)
- Windows x64
- For the CUDA backend: NVIDIA GPU + recent driver

## Installation

1. Close DaVinci Resolve.
2. **Upgrading from any older build:** delete the old `DomeLens.ofx.bundle` from the plugins folder (the bundle was renamed in v2.3.1; leaving it would show a stale duplicate effect).
3. Copy `Fisheye.egotv.ofx.bundle` (from `projects/x64/Release/` after build) to `C:\Program Files\Common Files\OFX\Plugins\` (requires administrator).
4. Launch Resolve. The effect appears under **Edit / Color / Fusion > OpenFX > egotv > egotv.Fisheye**.

Parameters are organised into two collapsible groups, **Lens** and **FX**. (DaVinci renders OFX groups as collapsible sections, not tabs.)

## Parameters

### Lens
| Control | Range | Default | Notes |
|---|---|---|---|
| Source Lens | 9 presets + Custom | iPhone Ultra Wide | Diagonal FOV of the source footage. Presets: FF 10mm (130°), FF 12mm (122°), iPhone Ultra Wide (120°), FF 16mm (107°), FF 18mm (100°), FF 20mm (94°), iPhone Main / FF 24mm (84°), FF 28mm (75°), Custom |
| Custom Source FOV | 60 – 180° | 120 | Used only when Source Lens = Custom |
| Link Output to Source FOV | on / off | on | On: circle shows exactly the source FOV (no synthetic ring). Off: set Output FOV independently |
| Output FOV | 60 – 180° | 150 | Field of view the full circle represents (only when unlinked) |
| Circle Scale | 0.3 – 1.5 | 0.86 | On-screen circle size (diameter ÷ frame width). Screen size only — decoupled from the projection. See the usage note above |
| Circle Edge Softness | 0 – 0.05 | 0.005 | Anti-aliasing of the circle outline against black |
| Edge Fill | Mirror / Edge Stretch | Mirror | How the synthetic outer ring is generated. Mirror reflects the source edge inward; Edge Stretch smears the nearest edge pixel outward into radial streaks |
| Quality | Low / Medium / High / Best | High | Render preset. Low = Bilinear; Medium = Bicubic; High = Lanczos4 + 2× SS; Best = Lanczos4 + 4× SS |

### FX
| Control | Range | Default | Notes |
|---|---|---|---|
| Chromatic Aberration | 0 – 1 | 0.15 | Lateral colour fringing, zero at centre, max at rim |
| CA Mode | Simple / Spectral | Spectral | Simple = R/B split; Spectral = smooth 9-wavelength rainbow |
| Edge Blur | 0 – 3 | 0.10 | Achromatic resolution falloff toward the rim (17-tap gaussian disk). Max ≈ 3% of the short side |
| Vignette | 0 – 1 | 0.20 | Radial darkening toward the rim |
| Halo Strength | 0 – 2 | 0.5 | Spectral rim-glow brightness. **0 disables the halo passes** |
| Halo Threshold | 0 – 1 | 0.75 | Brightness above which rim content blooms |
| Halo Spectral | 0 – 1 | 0.5 | Rainbow colour separation of the halo (0 = white). Applied after the blur so it stays visible |

Output is pre-multiplied RGBA; outside the circle is transparent black (the halo glow can spill slightly past the rim).

## Build from source

- Visual Studio 2022 (C++ desktop workload), MSVC v143
- CUDA Toolkit 12.6
- Windows SDK 10.0.22xxx

Open `projects/DomeLens.sln`, set Release / x64, Build. Bundle appears at `projects/x64/Release/DomeLens.ofx.bundle`. Design docs and plans in `docs/superpowers/`.

Backends: CUDA / OpenCL / CPU (Windows x64), kept logically identical. A standalone `tests/math_check` verifies the projection + optics helper math. **Note:** the build's PostBuildEvent copy into the bundle can be silently skipped on incremental builds — after building, confirm `projects/x64/Release/DomeLens.ofx.bundle/Contents/Win64/DomeLens.ofx` is freshly timestamped (or use `/t:Rebuild`).

## Changelog

- **v2.3.1** — Rebrand: effect "egotv.Fisheye" under group "egotv", identifier `com.egotv.fisheye`, bundle `Fisheye.egotv.ofx.bundle`. No functional change. (Internal source/project names remain "DomeLens".)
- **v2.3.0** — Bilingual (Simplified Chinese / English) parameter UI, auto-selected: follows DaVinci Resolve's UI language (parsed from Resolve's log via a share-mode read), falling back to the Windows system language. Effect name / group stay English. Compiled with `/utf-8` so the Chinese labels are emitted as UTF-8.
- **v2.2.0** — UI grouped into collapsible **Lens** / **FX** sections. Added full-frame lens presets (10/12/16/18/20/24/28mm; 24mm merged with iPhone Main). New **Edge Fill** mode (Mirror / Edge Stretch). New **Quality** preset replacing the separate Sampling Mode + Supersampling controls. **Edge Blur** ceiling raised 1→3 and its disk densified to 17 taps (smooth at large radius); Edge Blur made **achromatic** (decoupled from the spectral CA spread).
- **v2.1.0** — Optical post-fx: lateral chromatic aberration (Simple/Spectral), gaussian-disk edge blur, radial vignette, content-driven spectral rim halo (separable-gaussian multi-pass, skipped when off). Dropped the Ring Style / Ring Falloff / Halo Size controls.
- **v2.0.0** — Replaced the dual pow-Fisheye + Taylor-Sphere effects with a single Generative Fisheye: rectilinear→equisolid reprojection, synthetic mirror ring (screen-space, rim-anchored), Output FOV decoupled from Source FOV, FOV link toggle. Baseline source iPhone Ultra Wide (120°).

## License

TBD — set by project owner before public release.

## Roadmap

- CA refinement (edge-aware, purple-leaning) + lens-flare ghosts — prototyped on the parked `feat/ca-ghost` branch, not yet shipped.
- Mac / Metal backend.
