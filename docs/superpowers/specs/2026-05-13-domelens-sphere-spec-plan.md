# DomeLens OFX Sphere v1.2 — Combined Spec + Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` to implement task-by-task. Steps use checkbox (`- [ ]`) syntax.
>
> **Note:** This document combines spec + plan per user request ("plan 环节可以跳过或者 spec plan 合一"). Sections 1-3 are the design contract; Section 4 is the task breakdown.

**Goal:** Add a second OFX plugin "Dome Lens - Sphere" alongside existing "Dome Lens - Fisheye", both shipping in one `DomeLens.ofx.bundle`. Bump version to v1.2.0.

**Architecture:** Single `.ofx.bundle` with two `ImageEffectPluginFactory` entries registered via `getPluginIDs`. Two independent C++ `ImageEffect` classes share one `DomeLensProcessor`. Processor carries `int projectionMode` field; GPU/CPU main kernel dispatches `fisheye_project` vs `sphere_project` on that mode. All edge / Glow / Spread pipeline downstream is shared.

**Tech Stack:** OpenFX 1.4, CUDA 12.6, OpenCL 1.2, MSVC v143, C++17.

**Baseline:** v1.1.1 at SHA `fba9646`, bundle `DomeLensFisheye.ofx.bundle`, single plugin id `com.vibecoding.domelens.fisheye`.

---

## 1. Design — Math

New function in `src/kernels/shared_math.h`:

```c
// Glass-ball orthographic projection (Taylor 5th-order, clamped).
// strength=0 → identity (no refraction). strength=1.0 → standard glass ball.
// Range: strength in [0, 1.5]. Taylor overshoots ~1.0045 at r=1, so we clamp.
DLF_DEV_HOST float sphere_project(float radial, float strength) {
    if (radial <= 0.0f) return 0.0f;
    float r  = radial;
    float r3 = r * r * r;
    float r5 = r3 * r * r;
    float proj = r + strength * (0.5708f * r - 0.6460f * r3 + 0.0797f * r5);
    return fminf(proj, 1.0f);
}
```

Math source: v1.13 Fusion macro Sphere Custom node, derived from orthographic refraction approximation.

OpenCL kernel string mirrors with `inline` (no `DLF_DEV_HOST`).

---

## 2. Design — Architecture

### Bundle layout

```
DomeLens.ofx.bundle/
└─ Contents/Win64/DomeLens.ofx    (single DLL, 2 plugin factories)
       ├─ com.vibecoding.domelens.fisheye  (label "Dome Lens - Fisheye", v1.2)
       └─ com.vibecoding.domelens.sphere   (label "Dome Lens - Sphere",  v1.0)
```

Both effects appear in Resolve under OpenFX → **DomeLens** group (`setPluginGrouping("DomeLens")`).

### Code organization (3 .cpp files)

```
src/
├─ DomeLensCommon.h           shared types: DomeLensProcessor class decl,
│                              parameter ID macros, kernel extern "C" decls,
│                              describeCommonParams() decl
├─ DomeLensCommon.cpp         DomeLensProcessor implementation (all 3 backends),
│                              describeCommonParams() impl (12 shared params),
│                              OFX::Plugin::getPluginIDs() registering BOTH factories
├─ DomeLensFisheyePlugin.cpp  Fisheye plugin class + factory.
│                              describeInContext: FOV param + describeCommonParams()
│                              render(): mode=0, projAmount = FOV value
└─ DomeLensSpherePlugin.cpp   Sphere plugin class + factory.
                               describeInContext: SphereStrength param + describeCommonParams()
                               render(): mode=1, projAmount = SphereStrength value
```

### Processor field changes

| Old (v1.1.1) | New (v1.2) |
|---|---|
| `float _fov` | `float _projAmount` (FOV or SphereStrength, depending on mode) |
| — | `int _projectionMode` (0 = Fisheye, 1 = Sphere) |
| 12 other params | unchanged |

### Kernel signature changes

Main kernel signature gains 1 int (`projectionMode`) and renames `fov` → `projAmount`. Internal dispatch:

```c
float projR = (projectionMode == 0)
    ? fisheye_project(radial, projAmount)
    : sphere_project(radial, projAmount);
```

Bloom H, Bloom V, Spread H, Spread V kernels **unchanged** (no fisheye/sphere knowledge).

### Plugin parameters (per plugin)

Both have 13 params. First differs, other 12 identical.

**Fisheye plugin (unchanged from v1.1.1):**
- `kParamFov` "FOV", DoubleParamDescriptor, range 90-179°, default 170°
- + 12 shared (View Radius, Edge Width, Edge Softness, Edge Refraction, Edge Dispersion, Edge Blur, Edge Spread, Spread Radius, Edge Highlight, Bloom Threshold, Sampling Mode, Supersampling)

**Sphere plugin (NEW):**
- `kParamSphereStrength` "Sphere Strength", DoubleParamDescriptor, range 0.0-1.5, default 1.0
- + 12 shared (same identifiers, ranges, defaults as Fisheye)

---

## 3. Design — Migration + Testing + Risks

### Migration

| Aspect | Behavior |
|---|---|
| Fisheye plugin ID | **Preserved** (`com.vibecoding.domelens.fisheye`). Existing v1.1.1 project clips auto-relink. |
| Bundle filename | `DomeLensFisheye.ofx.bundle` → `DomeLens.ofx.bundle`. User must manually delete old bundle. |
| Fisheye version | OFX version bumps `1.1` → `1.2` to match repo tag. |
| Sphere version | First release, OFX version `1.0`. |
| Git tag | `v1.2.0`. |

### Install steps (write into README)

```
1. Close Resolve.
2. Delete C:\Program Files\Common Files\OFX\Plugins\DomeLensFisheye.ofx.bundle  (one-time)
3. Copy DomeLens.ofx.bundle to the same directory.
4. Launch Resolve. OpenFX → DomeLens shows two entries: Fisheye + Sphere.
```

### Testing

| Layer | Verification |
|---|---|
| Unit (math_check) | 4 new `sphere_project` tests; all existing 23 tests still pass |
| Cross-backend | Extend `compare_backends.py` for Sphere mode (CUDA/OpenCL/CPU pixel diff < 1e-4) |
| Build | MSBuild Release x64 clean, 0 errors, only existing UTF-8 BOM warnings |
| Regression | Fisheye output byte-identical to v1.1.1 |
| Visual | Both effects appear in Resolve; can apply to same clip on independent layers |

### Risks + mitigations

1. **Warp divergence (mode dispatch)** — `projectionMode` is kernel-uniform (one value per launch), zero divergence. Safe.
2. **Taylor overshoot at r=1** — `fminf(proj, 1.0f)` clamp (v1.13 trap #8). Math test 2 covers.
3. **Old bundle leftover** — README explicit step. Symptom if missed: Fisheye behaves like old version.
4. **Git rename history** — use `git mv` for `.sln` / `.vcxproj` / `.cpp` to preserve `git log --follow`.
5. **Param ordering** — both factories call same `describeCommonParams()` after first own param. Order matches.

---

## 4. Tasks Overview

| # | Title | Build state at end | Visible effect at end |
|---|---|---|---|
| 1 | Add `sphere_project` + 4 math_check tests | Green (27/27 tests) | None (math only) |
| 2 | Rename project files: `.sln`, `.vcxproj`, bundle output → `DomeLens.*` | Green, Fisheye still works | Bundle filename change only |
| 3 | Refactor: split `DomeLensFisheye.cpp` into `DomeLensCommon.{h,cpp}` + `DomeLensFisheyePlugin.cpp`. Extract `describeCommonParams`. | Green, Fisheye byte-identical | None |
| 4 | Processor + kernel mode dispatch: add `_projectionMode`, rename `_fov` → `_projAmount`, branch in main kernel (CUDA/OpenCL/CPU) | Green, Fisheye still works (mode=0 only) | Fisheye unchanged |
| 5 | Add `DomeLensSpherePlugin.cpp` + factory + `getPluginIDs` registers both | Green, both plugins visible in Resolve | Sphere effect appears in OpenFX panel and works |
| 6 | Extend `compare_backends.py` for Sphere | Green | Cross-backend pixel parity verified |
| 7 | README update + `git tag v1.2.0` | Green | Ready to install |

---

## Task 1: Add `sphere_project` + 4 math_check tests

**Files:**
- Modify: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\src\kernels\shared_math.h`
- Modify: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\src\kernels\OpenCLKernel.cpp` (kernel source string only — add `inline sphere_project`)
- Modify: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\tests\math_check\math_check.cpp`

- [ ] **Step 1: Write the failing tests in `math_check.cpp`**

Add 4 checks alongside existing ones (probably after the `bloom_threshold_softknee` checks):

```cpp
check("sphere_project center r=0 → 0",          sphere_project(0.0f, 1.0f), 0.0f, 1e-6f);
check("sphere_project r=1 strength=1 clamped",  sphere_project(1.0f, 1.0f), 1.0f, 1e-6f);
check("sphere_project r=0.5 strength=1",        sphere_project(0.5f, 1.0f), 0.5f + 1.0f * (0.5708f*0.5f - 0.6460f*0.125f + 0.0797f*0.03125f), 1e-5f);
check("sphere_project r=0.5 strength=0 identity", sphere_project(0.5f, 0.0f), 0.5f, 1e-6f);
```

- [ ] **Step 2: Build math_check, verify tests fail with "undefined symbol"**

Run: `nvcc tests/math_check/math_check.cpp -I src/kernels -o math_check.exe` (or whatever the existing build incantation is — check `math_check/Makefile` or the test's existing build cmd in repo).

Expected: link error "undefined reference to sphere_project".

- [ ] **Step 3: Add `sphere_project` to `shared_math.h`**

Insert after `fisheye_project` (line ~33):

```c
// Glass-ball orthographic projection (Taylor 5th-order, clamped).
// strength=0 → identity (no refraction). strength=1.0 → standard glass ball.
// Taylor overshoots ~1.0045 at r=1, so clamp to 1.
DLF_DEV_HOST float sphere_project(float radial, float strength) {
    if (radial <= 0.0f) return 0.0f;
    float r  = radial;
    float r3 = r * r * r;
    float r5 = r3 * r * r;
    float proj = r + strength * (0.5708f * r - 0.6460f * r3 + 0.0797f * r5);
    return fminf(proj, 1.0f);
}
```

- [ ] **Step 4: Mirror into OpenCL source string** (`OpenCLKernel.cpp`)

Find the existing `inline float fisheye_project(...)` block in the kernel source string literal and add immediately after:

```c
inline float sphere_project(float radial, float strength) {
    if (radial <= 0.0f) return 0.0f;
    float r  = radial;
    float r3 = r * r * r;
    float r5 = r3 * r * r;
    float proj = r + strength * (0.5708f * r - 0.6460f * r3 + 0.0797f * r5);
    return fmin(proj, 1.0f);
}
```

Note: OpenCL uses `fmin` not `fminf`.

- [ ] **Step 5: Rebuild math_check, verify all 27 tests pass**

Expected: `27/27 passed`.

- [ ] **Step 6: Commit**

```bash
git add src/kernels/shared_math.h src/kernels/OpenCLKernel.cpp tests/math_check/math_check.cpp
git commit -m "feat(math): sphere_project (Taylor 5th-order glass-ball projection)"
```

---

## Task 2: Rename project files to `DomeLens.*`

**Files:**
- Rename: `projects\DomeLensFisheye.sln` → `projects\DomeLens.sln`
- Rename: `projects\DomeLensFisheye.vcxproj` → `projects\DomeLens.vcxproj`
- Rename: `projects\DomeLensFisheye.vcxproj.filters` (if exists) → `projects\DomeLens.vcxproj.filters`
- Modify: inside `DomeLens.vcxproj` — update output bundle name + DLL output name
- Modify: inside `DomeLens.sln` — update referenced .vcxproj filename

- [ ] **Step 1: Use `git mv` for the three project files**

```bash
cd H:\VibeCoding\Davinci_Plugins\DomeLens_OFX
git mv projects/DomeLensFisheye.sln projects/DomeLens.sln
git mv projects/DomeLensFisheye.vcxproj projects/DomeLens.vcxproj
# if .filters exists:
[ -f projects/DomeLensFisheye.vcxproj.filters ] && git mv projects/DomeLensFisheye.vcxproj.filters projects/DomeLens.vcxproj.filters
```

- [ ] **Step 2: Update internal references in `DomeLens.sln`**

Open `projects\DomeLens.sln`, replace any occurrence of `DomeLensFisheye.vcxproj` with `DomeLens.vcxproj`. Preserve project GUID. The line will look like:

```
Project("{8BC9CEB8-8B4A-11D0-8D11-00A0C91BC942}") = "DomeLensFisheye", "DomeLensFisheye.vcxproj", "{...GUID...}"
```

Change the human-readable name `"DomeLensFisheye"` → `"DomeLens"` AND the file path `"DomeLensFisheye.vcxproj"` → `"DomeLens.vcxproj"`. GUID untouched.

- [ ] **Step 3: Update internal references in `DomeLens.vcxproj`**

Find:
- `<TargetName>DomeLensFisheye</TargetName>` → `<TargetName>DomeLens</TargetName>` (probably under `<PropertyGroup>` per config)
- `<ProjectName>DomeLensFisheye</ProjectName>` if present → `<ProjectName>DomeLens</ProjectName>`
- Post-Build event that creates the bundle (likely contains `DomeLensFisheye.ofx.bundle` path and `DomeLensFisheye.ofx` filename) — rewrite to `DomeLens.ofx.bundle` and `DomeLens.ofx`

- [ ] **Step 4: Clean + rebuild, verify bundle name is `DomeLens.ofx.bundle`**

```powershell
Remove-Item -Recurse -Force projects\x64 -ErrorAction SilentlyContinue
& 'F:\VisualStudio\VSCPP\MSBuild\Current\Bin\MSBuild.exe' 'projects\DomeLens.sln' /p:Configuration=Release /p:Platform=x64 /m /v:minimal
Get-ChildItem projects\x64\Release\*.bundle -Recurse
```

Expected: `projects\x64\Release\DomeLens.ofx.bundle\Contents\Win64\DomeLens.ofx` exists.

- [ ] **Step 5: Install + smoke-test in Resolve**

User must close Resolve, remove old bundle from system OFX folder, copy new `DomeLens.ofx.bundle`. Verify Fisheye still works (single plugin still, no Sphere yet).

- [ ] **Step 6: Commit**

```bash
git add -A projects/
git commit -m "build: rename project to DomeLens (bundle DomeLens.ofx.bundle)"
```

---

## Task 3: Refactor `DomeLensFisheye.cpp` into 3 files (no behavior change)

**Files:**
- Create: `src\DomeLensCommon.h`
- Create: `src\DomeLensCommon.cpp` (move processor impl from old file)
- Rename via git mv (or split): `src\DomeLensFisheye.cpp` → `src\DomeLensFisheyePlugin.cpp`
- Delete: `src\DomeLensFisheye.h` (if it only declared the old Plugin class — fold into `DomeLensCommon.h`)
- Modify: `projects\DomeLens.vcxproj` (add new cpps, remove deleted)

- [ ] **Step 1: Create `DomeLensCommon.h`**

Content:

```cpp
#pragma once

#include "ofxsImageEffect.h"
#include "ofxsProcessing.h"

// Shared parameter identifiers (used by both Fisheye and Sphere plugins).
// First-param identifiers (kParamFov, kParamSphereStrength) live in the
// per-plugin .cpp file since they are NOT shared.

#define kParamViewRadius     "viewRadius"
#define kParamEdgeWidth      "edgeWidth"
#define kParamEdgeSoftness   "edgeSoftness"
#define kParamEdgeRefraction "edgeRefraction"
#define kParamEdgeDispersion "edgeDispersion"
#define kParamEdgeBlur       "edgeBlur"
#define kParamEdgeSpread     "edgeSpread"
#define kParamSpreadRadius   "spreadRadius"
#define kParamEdgeHighlight  "edgeHighlight"
#define kParamBloomThreshold "bloomThreshold"
#define kParamSamplingMode   "samplingMode"
#define kParamSuperSample    "superSample"

// Shared processor. Handles both fisheye (mode=0) and sphere (mode=1) projections.
class DomeLensProcessor : public OFX::ImageProcessor {
public:
    explicit DomeLensProcessor(OFX::ImageEffect& p_Instance);
    virtual void processImagesCUDA() override;
    virtual void processImagesOpenCL() override;
    virtual void multiThreadProcessImages(OfxRectI p_ProcWindow) override;

    void setSrcImg(OFX::Image* p_SrcImg);
    void setParams(int projectionMode, float projAmount, float viewRadius,
                   float edgeWidth, float edgeSoft, float edgeRefr, float edgeDisp,
                   float edgeBlur, float edgeSpread, float spreadRadius,
                   float edgeHighlight, float bloomThreshold,
                   int samplingMode, int superSample);
private:
    OFX::Image* _srcImg;
    int   _projectionMode;
    float _projAmount;
    float _vrad;
    float _ew, _es, _er, _ed;
    float _eblur, _espread, _sradius, _ehl, _bthresh;
    int   _samplingMode, _superSample;

    // ... existing private CPU helper method declarations (cpuMainPass, etc.) ...
};

// Adds 12 shared param descriptors to p_Desc on the given pages.
// Caller (Fisheye/Sphere factory) is responsible for defining the first
// param + creating the "Lens" page (so the first slider sits in Lens).
void describeCommonParams(OFX::ImageEffectDescriptor& p_Desc, OFX::PageParamDescriptor* lensPage);
```

- [ ] **Step 2: Create `DomeLensCommon.cpp`**

Move from old `DomeLensFisheye.cpp` into new `DomeLensCommon.cpp`:
- All `extern "C" Run...` declarations (kernel forward decls)
- `DomeLensProcessor` impl (constructor, setSrcImg, setParams, processImagesCUDA, processImagesOpenCL, multiThreadProcessImages, all `cpuXxx` helpers) — rename class `DomeLensFisheyeProcessor` → `DomeLensProcessor`. Note `_fov` → `_projAmount` field rename throughout, BUT preserve mode=0 = fisheye behavior. The actual mode dispatch in the main kernel comes in Task 4 — for this refactor task just rename the field and pass amount in.

Implement `describeCommonParams()`:

```cpp
void describeCommonParams(OFX::ImageEffectDescriptor& p_Desc, OFX::PageParamDescriptor* lensPage) {
    // View Radius (on Lens page, alongside the per-plugin first param)
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamViewRadius);
        p->setLabels("View Radius", "View Radius", "View Radius");
        p->setHint("Sphere radius as fraction of short side. Lower = more FX headroom around the sphere.");
        p->setDefault(0.85);
        p->setRange(0.5, 1.0);
        p->setDisplayRange(0.5, 1.0);
        p->setIncrement(0.01);
        lensPage->addChild(*p);
    }

    // Edge page (8 params)
    OFX::PageParamDescriptor* edgePage = p_Desc.definePageParam("Edge");
    /* ... lift the 6 Edge* + EdgeSpread + SpreadRadius blocks from old file verbatim ... */

    // Glow page (2 params)
    OFX::PageParamDescriptor* glowPage = p_Desc.definePageParam("Glow");
    /* ... lift Edge Highlight + Bloom Threshold blocks ... */

    // Quality page (2 params)
    OFX::PageParamDescriptor* qualityPage = p_Desc.definePageParam("Quality");
    /* ... lift Sampling Mode + Supersampling Choice blocks ... */
}
```

Implement `OFX::Plugin::getPluginIDs()` registering both factories:

```cpp
// Forward declarations from per-plugin .cpp files.
class DomeLensFisheyeFactory;
class DomeLensSphereFactory;
// Actual factory class declarations live in the per-plugin .cpp files.
// (Or move them to DomeLensCommon.h if you prefer — either way works.)

void OFX::Plugin::getPluginIDs(OFX::PluginFactoryArray& p_FactoryArray) {
    static DomeLensFisheyeFactory fisheyeFactory;
    static DomeLensSphereFactory  sphereFactory;
    p_FactoryArray.push_back(&fisheyeFactory);
    p_FactoryArray.push_back(&sphereFactory);
}
```

For this Task 3, only the Fisheye factory exists yet — register only Fisheye for now. Sphere registration comes in Task 5.

- [ ] **Step 3: git mv old file → `DomeLensFisheyePlugin.cpp`**

```bash
git mv src/DomeLensFisheye.cpp src/DomeLensFisheyePlugin.cpp
```

Strip out everything that moved to `DomeLensCommon.cpp`. What remains in `DomeLensFisheyePlugin.cpp`:
- `#include "DomeLensCommon.h"`
- `#define kPluginName "Dome Lens - Fisheye"` etc. (Fisheye-specific only)
- `#define kParamFov "fov"`
- `class DomeLensFisheyePlugin : public OFX::ImageEffect` (now references `DomeLensProcessor` not `DomeLensFisheyeProcessor`). In `render()`, pass `setParams(0, _fov->getValue(...), ...)`.
- `class DomeLensFisheyeFactory : public OFX::PluginFactoryHelper<...>`
- Factory's `describeInContext`: define Lens page + FOV param, then call `describeCommonParams(p_Desc, lensPage)`.

- [ ] **Step 4: Update `DomeLens.vcxproj`**

Edit `<ItemGroup>` for `<ClCompile>`:
- Add: `<ClCompile Include="..\src\DomeLensCommon.cpp" />`
- Add: `<ClCompile Include="..\src\DomeLensFisheyePlugin.cpp" />`
- Remove: `<ClCompile Include="..\src\DomeLensFisheye.cpp" />`

Also `<ItemGroup>` for `<ClInclude>`:
- Add: `<ClInclude Include="..\src\DomeLensCommon.h" />`
- Remove: `<ClInclude Include="..\src\DomeLensFisheye.h" />` (if existed)

- [ ] **Step 5: Build, install, smoke-test Fisheye unchanged**

```powershell
& 'F:\VisualStudio\VSCPP\MSBuild\Current\Bin\MSBuild.exe' 'projects\DomeLens.sln' /p:Configuration=Release /p:Platform=x64 /m /v:minimal
```

Expected: 0 errors. Bundle still `DomeLens.ofx.bundle`. Install, open Resolve, verify Fisheye behavior IDENTICAL to before refactor (params, ranges, defaults, visual output — should be byte-identical).

- [ ] **Step 6: Commit**

```bash
git add -A src/ projects/
git commit -m "refactor: split DomeLens.cpp into Common + FisheyePlugin (prep Sphere)"
```

---

## Task 4: Processor + kernel mode dispatch (CUDA + OpenCL + CPU)

**Files:**
- Modify: `src\kernels\CudaKernel.cu` (main kernel + Run wrapper signature)
- Modify: `src\kernels\OpenCLKernel.cpp` (kernel string + Run_CL wrapper signature)
- Modify: `src\DomeLensCommon.cpp` (processor's CUDA/OpenCL/CPU paths pass mode through)
- Modify: `src\DomeLensCommon.h` (no signature change needed — `setParams` already has projectionMode from Task 3)
- Modify: `src\DomeLensFisheyePlugin.cpp` (no change — already passes mode=0)

- [ ] **Step 1: Update CUDA main kernel signature**

Edit `DomeLensFisheyeMainKernel` signature (and rename to `DomeLensMainKernel` since it now serves both):

```cuda
__global__ void DomeLensMainKernel(
    int W, int H,
    int projectionMode,      // 0 = Fisheye, 1 = Sphere
    float projAmount,        // FOV for mode=0, SphereStrength for mode=1
    float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur, float edgeHighlight, float bloomThreshold,
    int samplingMode, int superSample,
    const float* input, float* output, float* highlight_out)
{
    /* ... existing body ... */

    // Inside the per-jitter-sample loop, REPLACE:
    //     float projR = fisheye_project(radial, fov);
    // WITH:
    float projR = (projectionMode == 0)
        ? fisheye_project(radial, projAmount)
        : sphere_project(radial, projAmount);

    /* ... rest unchanged ... */
}
```

Update `RunDomeLensFisheyeMainKernel` → `RunDomeLensMainKernel`, add `int projectionMode` and rename `fov` → `projAmount`.

- [ ] **Step 2: Update OpenCL main kernel signature**

Same change in the OpenCL source string and `Run...MainKernel_CL` wrapper. Remember OpenCL signature flags `__global` pointers.

Wrapper signature:

```cpp
extern "C" void RunDomeLensMainKernel_CL(
    void* p_CmdQ, int W, int H,
    int projectionMode, float projAmount, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur, float edgeHighlight, float bloomThreshold,
    int samplingMode, int superSample,
    const float* input, float* output, float* highlight_out);
```

In `clSetKernelArg` chain: insert `projectionMode` as int arg right after W/H, shift subsequent args.

- [ ] **Step 3: Update CPU `cpuMainPass`**

In `DomeLensCommon.cpp`, the CPU helper that mirrors the CUDA main kernel. Same dispatch:

```cpp
float projR = (_projectionMode == 0)
    ? fisheye_project(radial, _projAmount)
    : sphere_project(radial, _projAmount);
```

- [ ] **Step 4: Update Run wrapper call-sites in processor**

In `DomeLensProcessor::processImagesCUDA()` and `processImagesOpenCL()`, replace every `RunDomeLensFisheyeMainKernel(...)` and `_CL` variant with `RunDomeLensMainKernel(...)` / `_CL`, passing `_projectionMode` and `_projAmount` in the new arg positions.

Note: only the **main** kernel changes signature. Bloom H/V and Spread H/V kernels do not change (they don't know about projection).

For naming consistency, optionally also rename:
- `RunDomeLensFisheyeBloomHKernel` → `RunDomeLensBloomHKernel`
- (same for BloomV, SpreadH, SpreadV, + `_CL` variants)

If renaming, must update all call-sites in `DomeLensCommon.cpp` and `extern "C"` decls. If not renaming, leave existing `Fisheye` in the bloom/spread kernel names (slightly misleading but safe).

**Recommendation: rename all 5 Run wrappers to drop `Fisheye`** — clean naming for v1.2. Update extern decls in `DomeLensCommon.cpp`.

- [ ] **Step 5: Build, install, smoke-test**

Bundle still has only Fisheye (no Sphere plugin yet). With `_projectionMode = 0`, Fisheye should be visually byte-identical to v1.1.1.

```powershell
& 'F:\VisualStudio\VSCPP\MSBuild\Current\Bin\MSBuild.exe' 'projects\DomeLens.sln' /p:Configuration=Release /p:Platform=x64 /m /v:minimal
```

Run cross-backend test to confirm Fisheye parity preserved:

```bash
python tests/cross_backend/compare_backends.py
```

- [ ] **Step 6: Commit**

```bash
git add -A src/
git commit -m "refactor: mode dispatch in main kernel (Fisheye still mode=0 only)"
```

---

## Task 5: Add Sphere plugin + factory + register both

**Files:**
- Create: `src\DomeLensSpherePlugin.cpp`
- Modify: `src\DomeLensCommon.cpp` (uncomment / add Sphere factory in `getPluginIDs`)
- Modify: `projects\DomeLens.vcxproj` (add new .cpp)

- [ ] **Step 1: Create `DomeLensSpherePlugin.cpp`**

Mirror `DomeLensFisheyePlugin.cpp`. Key differences:

```cpp
#include "DomeLensCommon.h"
#include "ofxsImageEffect.h"
#include "ofxsProcessing.h"
#include "ofxsLog.h"
#include <stdio.h>

#define kPluginName         "Dome Lens - Sphere"
#define kPluginGrouping     "DomeLens"
#define kPluginDescription  "Glass-ball orthographic refraction with edge halo, spectral CA, and Lanczos4 sampling."
#define kPluginIdentifier   "com.vibecoding.domelens.sphere"
#define kPluginVersionMajor 1
#define kPluginVersionMinor 0

#define kParamSphereStrength "sphereStrength"

class DomeLensSpherePlugin : public OFX::ImageEffect {
public:
    explicit DomeLensSpherePlugin(OfxImageEffectHandle p_Handle);
    void render(const OFX::RenderArguments& args) override;
    /* ... fetch 13 params in ctor, identical to Fisheye except first param ... */
private:
    OFX::DoubleParam* _sphereStrength;
    OFX::DoubleParam* _viewRadius;
    /* ... 12 more identical to Fisheye ... */
};

DomeLensSpherePlugin::DomeLensSpherePlugin(OfxImageEffectHandle p_Handle)
    : OFX::ImageEffect(p_Handle)
{
    _sphereStrength = fetchDoubleParam(kParamSphereStrength);
    _viewRadius     = fetchDoubleParam(kParamViewRadius);
    /* ... all 12 others, same identifiers as Fisheye plugin ... */
    _samplingMode   = fetchChoiceParam(kParamSamplingMode);
    _superSample    = fetchChoiceParam(kParamSuperSample);
}

void DomeLensSpherePlugin::render(const OFX::RenderArguments& args) {
    DomeLensProcessor proc(*this);
    proc.setParams(
        /*projectionMode=*/ 1,
        /*projAmount=*/ (float)_sphereStrength->getValueAtTime(args.time),
        (float)_viewRadius->getValueAtTime(args.time),
        /* ... 11 more, same code as Fisheye render() ... */
    );
    /* ... rest of render setup identical to Fisheye ... */
    proc.process();
}

class DomeLensSphereFactory : public OFX::PluginFactoryHelper<DomeLensSphereFactory> {
public:
    DomeLensSphereFactory()
        : OFX::PluginFactoryHelper<DomeLensSphereFactory>(kPluginIdentifier, kPluginVersionMajor, kPluginVersionMinor)
    {}
    void describe(OFX::ImageEffectDescriptor& p_Desc) override;
    void describeInContext(OFX::ImageEffectDescriptor& p_Desc, OFX::ContextEnum p_Context) override;
    OFX::ImageEffect* createInstance(OfxImageEffectHandle p_Handle, OFX::ContextEnum p_Context) override;
};

void DomeLensSphereFactory::describe(OFX::ImageEffectDescriptor& p_Desc) {
    /* identical to Fisheye factory describe, just swap kPluginName/Description */
    p_Desc.setLabels(kPluginName, kPluginName, kPluginName);
    p_Desc.setPluginGrouping(kPluginGrouping);
    p_Desc.setPluginDescription(kPluginDescription);
    p_Desc.addSupportedContext(OFX::eContextFilter);
    p_Desc.addSupportedContext(OFX::eContextGeneral);
    p_Desc.addSupportedBitDepth(OFX::eBitDepthFloat);
    p_Desc.setSingleInstance(false);
    p_Desc.setHostFrameThreading(false);
    p_Desc.setSupportsMultiResolution(false);
    p_Desc.setSupportsTiles(false);
    p_Desc.setTemporalClipAccess(false);
    p_Desc.setRenderTwiceAlways(false);
    p_Desc.setSupportsMultipleClipPARs(false);
    p_Desc.setSupportsMultipleClipDepths(false);
    p_Desc.setRenderThreadSafety(OFX::eRenderFullySafe);
    p_Desc.setSupportsOpenCLRender(true);
#ifndef __APPLE__
    p_Desc.setSupportsCudaRender(true);
    p_Desc.setSupportsCudaStream(true);
#endif
    p_Desc.setNoSpatialAwareness(false);
}

void DomeLensSphereFactory::describeInContext(OFX::ImageEffectDescriptor& p_Desc, OFX::ContextEnum /*p_Context*/) {
    OFX::ClipDescriptor* srcClip = p_Desc.defineClip(kOfxImageEffectSimpleSourceClipName);
    srcClip->addSupportedComponent(OFX::ePixelComponentRGBA);
    srcClip->setTemporalClipAccess(false);
    srcClip->setSupportsTiles(false);
    srcClip->setIsMask(false);
    OFX::ClipDescriptor* dstClip = p_Desc.defineClip(kOfxImageEffectOutputClipName);
    dstClip->addSupportedComponent(OFX::ePixelComponentRGBA);
    dstClip->setSupportsTiles(false);

    OFX::PageParamDescriptor* lensPage = p_Desc.definePageParam("Lens");
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamSphereStrength);
        p->setLabels("Sphere Strength", "Sphere Strength", "Sphere Strength");
        p->setHint("Glass-ball refraction strength. 0 = no refraction, 1.0 = standard glass ball, 1.5 = exaggerated.");
        p->setDefault(1.0);
        p->setRange(0.0, 1.5);
        p->setDisplayRange(0.0, 1.5);
        p->setIncrement(0.01);
        lensPage->addChild(*p);
    }

    describeCommonParams(p_Desc, lensPage);
}

OFX::ImageEffect* DomeLensSphereFactory::createInstance(OfxImageEffectHandle p_Handle, OFX::ContextEnum /*p_Context*/) {
    return new DomeLensSpherePlugin(p_Handle);
}
```

- [ ] **Step 2: Wire `getPluginIDs` to register both**

In `DomeLensCommon.cpp`, the `OFX::Plugin::getPluginIDs` body becomes:

```cpp
// (forward decls if needed)
class DomeLensFisheyeFactory;
class DomeLensSphereFactory;

void OFX::Plugin::getPluginIDs(OFX::PluginFactoryArray& p_FactoryArray) {
    static DomeLensFisheyeFactory fisheyeFactory;
    static DomeLensSphereFactory  sphereFactory;
    p_FactoryArray.push_back(&fisheyeFactory);
    p_FactoryArray.push_back(&sphereFactory);
}
```

If the forward-decl approach has linker grief, move both factory class decls into `DomeLensCommon.h`.

- [ ] **Step 3: Update `DomeLens.vcxproj`**

Add: `<ClCompile Include="..\src\DomeLensSpherePlugin.cpp" />`

- [ ] **Step 4: Build, install, smoke-test in Resolve**

```powershell
& 'F:\VisualStudio\VSCPP\MSBuild\Current\Bin\MSBuild.exe' 'projects\DomeLens.sln' /p:Configuration=Release /p:Platform=x64 /m /v:minimal
# Then user installs to OFX folder.
```

Expected in Resolve OpenFX panel:
```
OpenFX
└─ DomeLens
   ├─ Dome Lens - Fisheye
   └─ Dome Lens - Sphere
```

Apply Sphere to a clip; verify:
- 13 params show in 4 pages (Lens / Edge / Glow / Quality)
- Sphere Strength slider changes the projection (visible glass-ball refraction)
- Default SphereStrength=1.0 + ViewRadius=0.85 + EdgeWidth=0.05 looks like v1.13 macro Sphere mode
- Both Fisheye and Sphere can coexist on different layers of the same clip

- [ ] **Step 5: Bump Fisheye OFX version 1.1 → 1.2 in `DomeLensFisheyePlugin.cpp`**

```cpp
#define kPluginVersionMinor 2
```

Rebuild + reinstall.

- [ ] **Step 6: Commit**

```bash
git add -A src/ projects/
git commit -m "feat: add Dome Lens - Sphere plugin (glass-ball Taylor projection)"
```

---

## Task 6: Extend `compare_backends.py` for Sphere mode

**Files:**
- Modify: `tests\cross_backend\compare_backends.py`

- [ ] **Step 1: Add Sphere test case alongside existing Fisheye**

The existing script likely runs the plugin with a fixture frame + 13 params and diffs CUDA / OpenCL / CPU outputs. Add a parallel block:

- Same input frame
- Set `projectionMode=1` (Sphere) and choose `sphereStrength = 1.0`
- Diff thresholds same as Fisheye (1e-4 abs per channel)

If `compare_backends.py` invokes the plugin via Python bindings, this requires the plugin to be installed first. If it does the math directly in Python, mirror `sphere_project` in numpy.

If the test infrastructure does NOT exist for backend comparison (script not built out for v1.1.1 either), document the gap and skip — leave a comment in the script for future work.

- [ ] **Step 2: Run + verify**

```bash
python tests/cross_backend/compare_backends.py
```

Expected: Fisheye case still passes (1e-4 threshold); Sphere case passes (1e-4 threshold).

- [ ] **Step 3: Commit**

```bash
git add tests/cross_backend/compare_backends.py
git commit -m "test: cross-backend pixel parity for Sphere mode"
```

---

## Task 7: README + tag v1.2.0

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Update README**

Add a section "v1.2.0 — Sphere release":
- New plugin "Dome Lens - Sphere" (glass-ball orthographic projection)
- Bundle rename: `DomeLensFisheye.ofx.bundle` → `DomeLens.ofx.bundle`
- Migration: delete old bundle from system OFX folder, install new bundle
- Both effects coexist in OpenFX → DomeLens group
- Fisheye plugin ID preserved; existing projects auto-relink

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: README for v1.2.0 (Sphere release + bundle rename)"
```

- [ ] **Step 3: Tag**

```bash
git tag -a v1.2.0 -m "v1.2.0: add Sphere plugin; rename bundle to DomeLens.ofx.bundle"
```

---

## Done

All tasks complete → bundle has two effects, Fisheye unchanged from v1.1.1, Sphere new.
