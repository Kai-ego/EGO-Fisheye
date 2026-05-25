# Presets + Edge Fill + Quality preset — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`).

**Goal:** On feat/lens-fx-ui: add an Edge Stretch ring-synthesis mode (kernel, 3 backends), add 10/12/20/28mm Source Lens presets, add an Edge Fill dropdown, and consolidate Sampling Mode + Supersampling into one Quality preset.

**Architecture:** Task 1 = kernel (3 backends): replace the dead black ring branch with Edge Stretch. Task 2 = `GenerativeFisheyePlugin.cpp` only: presets, Edge Fill param (wired into the existing `ringStyle` arg slot), Quality preset (mapped to samplingMode/superSample; Processor & kernels unchanged).

**Tech Stack:** OpenFX 1.4, DaVinci Resolve OFX SDK, CUDA 12.6, OpenCL, MSVC v143, MSBuild.

---

## Conventions
- Build (PowerShell, NOT Bash): `& 'F:\VisualStudio\VSCPP\MSBuild\Current\Bin\MSBuild.exe' 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLens.sln' /t:Build /p:Configuration=Release /p:Platform=x64 /m` → 0 Error; C4819/C4101/C4996 harmless.
- **Verify bundle after build** (PostBuildEvent silently skips on incremental builds): `$f='H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\x64\Release\DomeLens.ofx.bundle\Contents\Win64\DomeLens.ofx'; $t=[Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($f)); $t.Contains('<new string>'); (Get-Item $f).LastWriteTime` → confirm fresh; if stale `Copy-Item -Force '...DomeLens.dll' $f`.
- OpenCL kernel source is two adjacent R"CLC(...)" literals — don't merge.
- Three backends identical. No OFX version bump.

---

## Task 1: Edge Stretch ring-synthesis mode (3 backends)

The main kernel's outer-ring branch currently has `else if (ringStyle == 1) { rr=gg=bb=0; }` (a black fill, never used — ringStyle is hardcoded 0). Reinterpret `ringStyle` as the **edge-fill mode**: 0 = mirror (existing `else`), 1 = edge stretch. Replace the black branch with edge stretch (sample the source pixel at the rect boundary along the azimuth → radial streaks).

**Files:**
- Modify: `src/kernels/CudaKernel.cu` (`GenFisheyeKernel`)
- Modify: `src/kernels/OpenCLKernel.cpp` (`GenFisheyeKernel` in the string)
- Modify: `src/GenerativeFisheyePlugin.cpp` (`cpuMainPass`)

- [ ] **Step 1: CUDA** — in `GenFisheyeKernel`, replace the black branch

Find:
```c
            } else if (ringStyle == 1) {
                rr = gg = bb = 0.0f;
            } else {
```
Replace with:
```c
            } else if (ringStyle == 1) {
                // Edge fill = Edge Stretch: clamp to the nearest source-edge
                // pixel along this azimuth (radial streaks).
                float r_bnd = ring_boundary(cosp, sinp, halfW, halfH);
                float ue = r_bnd * cosp, ve = r_bnd * sinp;
                float sxe = (ue/halfW * 0.5f + 0.5f) * (float)W;
                float sye = (ve/halfH * 0.5f + 0.5f) * (float)H;
                rr = sample_channel(input, W, H, sxe, sye, 0, samplingMode);
                gg = sample_channel(input, W, H, sxe, sye, 1, samplingMode);
                bb = sample_channel(input, W, H, sxe, sye, 2, samplingMode);
            } else {
```
(The `else` mirror block stays exactly as-is. `br` remains 1.0 for the stretch branch — do not touch the `br` default.)

- [ ] **Step 2: OpenCL** — same replacement in the `GenFisheyeKernel` string

Find the OpenCL black branch `} else if (ringStyle == 1) { rr = gg = bb = 0.0f; } else {` and replace with the same logic (OpenCL syntax: `(float)W` casts fine, `ring_boundary`/`sample_channel` twins already exist):
```c
            } else if (ringStyle == 1) {
                float r_bnd = ring_boundary(cosp, sinp, halfW, halfH);
                float ue = r_bnd * cosp, ve = r_bnd * sinp;
                float sxe = (ue/halfW * 0.5f + 0.5f) * (float)W;
                float sye = (ve/halfH * 0.5f + 0.5f) * (float)H;
                rr = sample_channel(input, W, H, sxe, sye, 0, samplingMode);
                gg = sample_channel(input, W, H, sxe, sye, 1, samplingMode);
                bb = sample_channel(input, W, H, sxe, sye, 2, samplingMode);
            } else {
```

- [ ] **Step 3: CPU** — in `cpuMainPass`, same replacement (uses `_ringStyle`, `src`, `_samplingMode`)

Find:
```cpp
                    } else if (_ringStyle == 1) {
                        rr = gg = bb = 0.0f;
                    } else {
```
Replace with:
```cpp
                    } else if (_ringStyle == 1) {
                        // Edge fill = Edge Stretch: clamp to the nearest
                        // source-edge pixel along this azimuth (radial streaks).
                        float r_bnd = ring_boundary(cosp, sinp, halfW, halfH);
                        float ue = r_bnd * cosp, ve = r_bnd * sinp;
                        float sxe = (ue/halfW * 0.5f + 0.5f) * (float)W;
                        float sye = (ve/halfH * 0.5f + 0.5f) * (float)H;
                        rr = sample_channel(src, W, H, sxe, sye, 0, _samplingMode);
                        gg = sample_channel(src, W, H, sxe, sye, 1, _samplingMode);
                        bb = sample_channel(src, W, H, sxe, sye, 2, _samplingMode);
                    } else {
```

- [ ] **Step 4: Build** → 0 Error, no C2026.

- [ ] **Step 5: Commit**
```
git add src/kernels/CudaKernel.cu src/kernels/OpenCLKernel.cpp src/GenerativeFisheyePlugin.cpp
git commit -m "feat(genfish): Edge Stretch ring-synthesis mode (ringStyle==1)"
```

---

## Task 2: Lens presets + Edge Fill param + Quality preset

All in `src/GenerativeFisheyePlugin.cpp`.

**Files:**
- Modify: `src/GenerativeFisheyePlugin.cpp`

- [ ] **Step 1: Param `#define`s** — remove the two Quality param ids, add Edge Fill + Quality

In the `#define kParam...` block: DELETE `#define kParamSamplingMode "samplingMode"` and `#define kParamSuperSample "superSample"`. ADD:
```c
#define kParamEdgeFill        "edgeFill"
#define kParamQuality         "quality"
```

- [ ] **Step 2: `presetFovDeg`** — 9 cases

Replace the whole function with:
```c
// Preset diagonal FOV (degrees), FOV descending. Full-frame diag 43.27mm.
// 0=FF10mm 1=FF12mm 2=iPhone UltraWide 3=FF16 4=FF18 5=FF20 6=iPhoneMain/FF24 7=FF28 8=Custom.
static float presetFovDeg(int lensIdx, float customFov) {
    if (lensIdx == 0) return 130.0f;
    if (lensIdx == 1) return 122.0f;
    if (lensIdx == 2) return 120.0f;
    if (lensIdx == 3) return 107.0f;
    if (lensIdx == 4) return 100.0f;
    if (lensIdx == 5) return 94.0f;
    if (lensIdx == 6) return 84.0f;
    if (lensIdx == 7) return 75.0f;
    return customFov;
}
```

- [ ] **Step 3: `GenFisheyePlugin` members** — swap sampling/supersample for edgeFill/quality

In the class member list, DELETE `OFX::ChoiceParam* _samplingMode;` and `OFX::ChoiceParam* _superSample;`. ADD:
```cpp
    OFX::ChoiceParam* _edgeFill;
    OFX::ChoiceParam* _quality;
```

- [ ] **Step 4: Constructor fetches** — swap

DELETE `_samplingMode = fetchChoiceParam(kParamSamplingMode);` and `_superSample = fetchChoiceParam(kParamSuperSample);`. ADD:
```cpp
    _edgeFill = fetchChoiceParam(kParamEdgeFill);
    _quality  = fetchChoiceParam(kParamQuality);
```

- [ ] **Step 5: `setupAndProcess`** — read edgeFill + quality, map quality→sampling/supersample, pass edgeFill into the ringStyle slot

Replace the value-fetch + setParams section. Change the declarations line `int lensIdx = 0, samplingMode = 0, superSample = 0, caMode = 1;` to:
```cpp
    int lensIdx = 0, caMode = 1, edgeFill = 0, quality = 2;
```
DELETE the two lines `_samplingMode->getValueAtTime(p_Args.time, samplingMode);` and `_superSample->getValueAtTime(p_Args.time, superSample);`. ADD (after `_circleEdgeSoft->getValueAtTime(...)`):
```cpp
    _edgeFill->getValueAtTime(p_Args.time, edgeFill);
    _quality->getValueAtTime(p_Args.time, quality);
```
After the `par` lines and before the `p_Proc.setParams(...)` call, ADD the quality mapping:
```cpp
    // Quality preset -> sampling kernel + supersampling.
    int samplingMode, superSample;
    switch (quality) {
        case 0: samplingMode = 0; superSample = 0; break; // Low:    Bilinear, off
        case 1: samplingMode = 1; superSample = 0; break; // Medium: Bicubic, off
        case 3: samplingMode = 2; superSample = 2; break; // Best:   Lanczos4, 4x
        default: samplingMode = 2; superSample = 1; break; // High:   Lanczos4, 2x
    }
```
Change the `setParams` call's 5th arg from the hardcoded `0` to `edgeFill` (keep the `0.0f` falloff). The call becomes:
```cpp
    p_Proc.setParams(fovSource, fovOut, (float)cscale, (float)cedge,
                     edgeFill, 0.0f, samplingMode, superSample, par,
                     (float)ca, caMode, (float)edgeBlur, (float)vignette,
                     (float)haloStrength, (float)haloThreshold,
                     (float)haloSpectral);
```

- [ ] **Step 6: `describeInContext`** — 9 lens options; replace Sampling+Supersample blocks with Edge Fill + Quality

(a) In the Source Lens ChoiceParam block, replace the 5 `appendOption` + `setDefault(0)` with:
```cpp
        c->appendOption("Full-frame 10mm (130 deg)");      // 0
        c->appendOption("Full-frame 12mm (122 deg)");      // 1
        c->appendOption("iPhone Ultra Wide (120 deg)");    // 2
        c->appendOption("Full-frame 16mm (107 deg)");      // 3
        c->appendOption("Full-frame 18mm (100 deg)");      // 4
        c->appendOption("Full-frame 20mm (94 deg)");       // 5
        c->appendOption("iPhone Main / FF 24mm (84 deg)"); // 6
        c->appendOption("Full-frame 28mm (75 deg)");       // 7
        c->appendOption("Custom");                          // 8
        c->setDefault(2);
```

(b) DELETE the two whole blocks defining `kParamSamplingMode` ("Sampling Mode") and `kParamSuperSample` ("Supersampling"). REPLACE them (same spot, end of the Lens group, after the Circle Edge Softness block) with the Edge Fill + Quality blocks:
```cpp
    {
        OFX::ChoiceParamDescriptor* c = p_Desc.defineChoiceParam(kParamEdgeFill);
        c->setLabels("Edge Fill", "Edge Fill", "Edge Fill");
        c->setHint("How the synthetic outer ring is generated when Output FOV exceeds the source FOV. Mirror reflects the source edge inward; Edge Stretch smears the nearest edge pixel outward into radial streaks.");
        c->appendOption("Mirror");        // 0
        c->appendOption("Edge Stretch");  // 1
        c->setDefault(0);
        c->setParent(*lensGroup);
    }
    {
        OFX::ChoiceParamDescriptor* c = p_Desc.defineChoiceParam(kParamQuality);
        c->setLabels("Quality", "Quality", "Quality");
        c->setHint("Render quality preset. Low=Bilinear; Medium=Bicubic; High=Lanczos4 + 2x; Best=Lanczos4 + 4x.");
        c->appendOption("Low");     // 0  Bilinear, off
        c->appendOption("Medium");  // 1  Bicubic, off
        c->appendOption("High");    // 2  Lanczos4, 2x
        c->appendOption("Best");    // 3  Lanczos4, 4x
        c->setDefault(2);
        c->setParent(*lensGroup);
    }
```
(The FX group is unchanged.)

- [ ] **Step 7: Build** → 0 Error.

- [ ] **Step 8: Verify bundle fresh + has the new strings**
```
$f='H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\x64\Release\DomeLens.ofx.bundle\Contents\Win64\DomeLens.ofx'
$t=[Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($f))
'Edge Stretch: '+$t.Contains('Edge Stretch'); 'Full-frame 10mm: '+$t.Contains('Full-frame 10mm'); 'Quality: '+$t.Contains('Quality'); (Get-Item $f).LastWriteTime
```
Confirm all True + fresh timestamp. If stale, copy the dll over and re-check.

- [ ] **Step 9: Commit**
```
git add src/GenerativeFisheyePlugin.cpp
git commit -m "feat(genfish): 10/12/20/28mm presets, Edge Fill dropdown, Quality preset"
```

---

## Self-review

- **Spec Change 1 (presets)**: Task 2 Steps 2 + 6a — 9 options, presetFovDeg 9 cases, default 2. ✓
- **Spec Change 2 (Edge Fill)**: Task 1 (kernel stretch, 3 backends) + Task 2 Steps 1/3/4/5/6b (param, fetch, wire into ringStyle slot). ✓ Mirror=0 unchanged, Stretch=1 new. Black dropped (the `==1` branch is now stretch). ✓
- **Spec Change 3 (Quality)**: Task 2 Steps 1/3/4/5/6b — remove sampling+supersample params, add Quality, map in setupAndProcess, default High(2)=Lanczos4+2x = current default. Processor/kernels untouched. ✓
- **Type consistency**: `setParams` signature unchanged (edgeFill goes into the existing `int ringStyle` 5th slot; samplingMode/superSample still ints, now derived). presetFovDeg 9 cases match 9 ChoiceParam options. Removed `_samplingMode`/`_superSample` members + fetches + getValue all together (no orphan fetch of a removed param, no defined param left unfetched). New `_edgeFill`/`_quality` defined + fetched + read. ✓
- **Placeholder scan**: full code given. ✓
- Build-verify baked into Task 2.
