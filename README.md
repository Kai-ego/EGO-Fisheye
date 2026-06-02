# EGO Fisheye — OFX fisheye effect for DaVinci Resolve (v1.0, Windows)

GPU fisheye effect for DaVinci Resolve. A single plugin that reprojects ordinary wide footage into a physically-faithful circular fisheye and synthesises the peripheral ring the source lens never captured, then layers optical imperfections (chromatic aberration, edge blur, vignette, spectral rim halo) for a real-lens look.

**Plugin:** appears as **OpenFX > EgoFX > EGO Fisheye > Fisheye**. Identifier `com.egotv.fisheye`. Bundle `EgoFX.Fisheye.ofx.bundle`. (Internal source/project names remain "DomeLens"; the OFX *internal* version is frozen at 2.0 so Resolve keeps the plugin identity — the public release version is 1.0.)

> **v1.0 is the first official public release (Windows).** Earlier v1.x / v2.x git tags were internal test/debug iterations and have been retired.

**Language:** the parameter UI is bilingual and auto-selected — it follows **DaVinci Resolve's** UI language (read from Resolve's own log), falling back to the **Windows** system language if that can't be determined. The brand text (EgoFX / EGO Fisheye / Fisheye) stays as-is. Detection happens once when the effect is described; switch Resolve's language and relaunch to change it.

## How it works

1. **Geometry (1 pass):** each output pixel maps screen→circle (decoupled `Circle Scale`), inverts the equisolid projection to a world ray angle, and reprojects onto the source sensor (rectilinear). Pixels inside the reprojected source rectangle sample real content; pixels outside form a **synthetic outer ring** (`Edge Fill`: Mirror reflects the source edge inward, or Edge Stretch smears the boundary pixel outward). `Vignette` is applied here.
2. **Optics (post pass, when CA or Edge Blur > 0):** screen-space chromatic aberration (Simple R/B split or Spectral 9-wavelength rainbow) and a 17-tap gaussian-disk edge blur, both ramped by `rho²` (zero at centre, strongest at rim). Edge blur is **achromatic**. Output is premult-clean — outside the circle is forced to transparent black via a coverage gate, while inside, HDR highlights above 1.0 pass through unclamped (safe under DaVinci Color Management + HDR).
3. **Halo (3 passes, when Halo Strength > 0):** bright rim content is extracted (a tight rim band), blurred with a separable Gaussian, spectrally tinted *after* the blur, and composited additively — the bright spectral rim glow. The composite only ever adds light.

Source FOV < output FOV means the periphery is synthesised; for a clean result keep **Link Output to Source FOV** on (the circle then shows exactly the source FOV). A true 8mm/180° fisheye source needs no synthesis.

**Usage note — Circle Scale & the synthetic ring:** the source is rectangular but the fisheye is round, so the parts of the circle the source can't cover (largest top/bottom for wide 16:9 footage) are always synthetic. Keep **Circle Scale large enough that the circle fills or exceeds the frame** so that synthetic top/bottom band is cropped off-screen. Shrinking Circle Scale reveals the full circle — including the synthesised periphery, which is necessarily fabricated and looks strongest where the source is shortest. This asymmetry is inherent to faking a fisheye from flat footage (a physical fisheye captures the whole circle directly and has no such band).

## Requirements

- **DaVinci Resolve Studio** — the free DaVinci Resolve does **not** load third-party OpenFX plugins. Tested on Resolve 20.
- Windows x64.
- **No NVIDIA card required.** Runs on NVIDIA (CUDA), AMD/Intel (OpenCL), or CPU — whichever GPU-processing mode Resolve is in. (GPU strongly recommended for real-time.)

## Installation

Use the release package `EGO_Fisheye_1.0_Windows.zip`:

1. Close DaVinci Resolve completely.
2. Extract the zip, then right-click **`install.bat` → Run as administrator** (it self-elevates and refuses to run while Resolve is open).
3. Start DaVinci Resolve Studio. The effect is under **OpenFX > EgoFX > EGO Fisheye > Fisheye**.

To uninstall, run **`uninstall.bat`** as administrator. (The installer auto-removes older builds named `DomeLens.ofx.bundle` / `Fisheye.egotv.ofx.bundle`.)

Manual install (alternative): copy `EgoFX.Fisheye.ofx.bundle` to `C:\Program Files\Common Files\OFX\Plugins\` (requires administrator). Parameters are organised into collapsible groups (**Lens** / **FX**) — DaVinci renders OFX groups as collapsible sections, not tabs.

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
| Halo Strength | 0 – 4 | 0.5 | Spectral rim-glow brightness. **0 disables the halo passes** |
| Halo Threshold | 0 – 1 | 0.75 | Brightness above which rim content blooms |
| Halo Spectral | 0 – 1 | 0.5 | Rainbow colour separation of the halo (0 = white). Applied after the blur so it stays visible |

A **Visit egotv** group with an **Open Homepage** button sits at the bottom (opens the egotv homepage in your browser). Output is pre-multiplied RGBA; outside the circle is transparent black.

## Build from source

- Visual Studio 2022 (C++ desktop workload), MSVC v143
- CUDA Toolkit 12.6
- Windows SDK 10.0.22xxx

Open `projects/DomeLens.sln`, set Release / x64, Build. The bundle appears at `projects/x64/Release/EgoFX.Fisheye.ofx.bundle`. Effect icon source is in `resources/` (copied into the bundle by the PostBuild step). Design docs/plans in `docs/superpowers/`; the cross-project OFX guide is `../docs/ofx_workflow_guide.md`.

Backends: CUDA / OpenCL / CPU (Windows x64), kept logically identical. A standalone `tests/math_check` verifies the projection + optics helper math (not in the main solution — rebuild it separately). **Note:** the PostBuildEvent copy into the bundle can be silently skipped on incremental builds — after building, confirm `projects/x64/Release/EgoFX.Fisheye.ofx.bundle/Contents/Win64/EgoFX.Fisheye.ofx` is freshly timestamped (or use `/t:Rebuild`).

## Changelog

- **v1.0 (2026-06) — first official Windows release.** Single reprojecting fisheye (rectilinear → equisolid) with a synthetic outer ring (Mirror / Edge Stretch), 9 source-lens presets, decoupled Output FOV, Quality preset, and the optical layer (chromatic aberration Simple/Spectral, achromatic 17-tap edge blur, vignette, spectral rim halo). Bilingual (Simplified Chinese / English) UI that follows Resolve's language. **HDR / YRGB Color-Managed safe:** the optical post-passes are premult-clean (coverage gate zeroes outside the circle while preserving HDR highlights inside; halo adds light only), fixing the white-block / outside-the-sphere artefacts. Runs on NVIDIA (CUDA), AMD/Intel (OpenCL), or CPU. Custom effect thumbnail and a homepage button. Shipped as a zip with a self-elevating installer.
  - *(Built on internal dev iterations previously tagged v2.0–v2.4; those test/debug tags have been retired in favour of this 1.0.)*

## License

Free to use. (Formal license text TBD by the author before wider distribution.)

## Roadmap

- **macOS (Metal) backend** — feasible without paying Apple (ad-hoc signing + quarantine strip; build via free CI). The vendored OFX SDK already exposes the Metal path; the GPU kernels are arithmetic-only and translate to MSL. Planned as a separate effort.
- CA refinement (edge-aware, purple-leaning) + lens-flare ghosts — prototyped on the parked `feat/ca-ghost` branch, not yet shipped.
