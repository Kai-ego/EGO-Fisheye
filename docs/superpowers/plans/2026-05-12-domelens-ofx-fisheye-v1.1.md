# DomeLens OFX Fisheye v1.1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add Edge Highlight (Glow), Edge Blur, Edge Spread effects to DomeLens Fisheye OFX; remove Center Compensation; bump plugin version 1.0 → 1.1.

**Architecture:** 5-pass GPU kernel pipeline (main kernel → bloom H → bloom V → spread H → spread V) with 4 cudaMalloc/clCreateBuffer intermediate buffers per render. CPU multiThreadProcessImages mirrors via `std::vector<float>` buffers. Soft-knee bloom threshold avoids near-threshold flicker. EdgeBlur is inline in main kernel (3x3 box weighted by edge band).

**Tech Stack:** OpenFX 1.4, CUDA 12.6, OpenCL 1.2, Visual Studio 2022, MSVC v143, C++17.

**Spec:** `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\docs\superpowers\specs\2026-05-12-domelens-ofx-fisheye-v1.1-design.md`

**Baseline:** v1.0 shipped at SHA `8e299ea` (also see `e467ab5`, last cleanup). Bundle 347 KB, 0 errors / 0 warnings, Resolve-verified working.

---

## File Structure

### Files modified by this plan

```
H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\
├── src\
│   ├── DomeLensFisheye.cpp       ← Tasks 2, 3, 4, 5, 6 (UI, Processor, Plugin, dispatcher)
│   └── kernels\
│       ├── shared_math.h         ← Task 1 (gaussian_weight + bloom_threshold_softknee)
│       ├── CudaKernel.cu         ← Tasks 3, 4, 5 (main rewrite + 4 new kernels + wrappers)
│       └── OpenCLKernel.cpp      ← Tasks 3, 4, 5 (string with 5 __kernel fns + 5 wrappers)
└── tests\
    └── math_check\
        └── math_check.cpp         ← Task 1 (add 5 new checks for new math fns)
```

### Responsibility (delta from v1.0)

| File | New responsibility |
|---|---|
| `shared_math.h` | Adds `gaussian_weight(x, sigma)`, `bloom_threshold_softknee(luma, threshold, knee)` |
| `CudaKernel.cu` | Main kernel signature change (no peephole; +edgeBlur/edgeHighlight/bloomThreshold; outputs main+highlight); 4 new `__global__` kernels (`DomeLensFisheyeBloomHKernel`, `DomeLensFisheyeBloomVKernel`, `DomeLensFisheyeSpreadHKernel`, `DomeLensFisheyeSpreadVKernel`); 4 new `extern "C" Run...` wrappers |
| `OpenCLKernel.cpp` | OpenCL source string contains 5 `__kernel` functions; `KernelCache` extended to 5 cl_kernel handles; 5 `Run...` wrappers; single program holds all 5 kernels |
| `DomeLensFisheye.cpp` | Drop `kParamPeephole`, `_peephole` member; add 5 new `kParam...` + members + `fetchDoubleParam` calls; Glow page in `describeInContext`; processImagesCUDA/OpenCL allocate 4 intermediate buffers and launch 5 kernels in sequence with skip-paths; `multiThreadProcessImages` mirrors with `std::vector<float>` buffers; `setParams` signature changes; `kPluginVersionMinor` 0 → 1 |
| `math_check.cpp` | Add 5 new checks |

---

## Tasks Overview

| # | Title | Build state at end | Visual effect at end |
|---|---|---|---|
| 1 | shared_math extensions + math_check tests | Green (math_check 22/22) | None (no plugin behavior change) |
| 2 | UI delta: drop Peephole, add 5 params + Glow page, version 1.1 | Green | UI shows 13 params; sliders for new ones do nothing yet |
| 3 | EdgeBlur impl (inline in main kernel, 3 backends) | Green | Edge Blur slider softens sphere edge |
| 4 | Glow impl (Edge Highlight + Bloom Threshold) — main outputs highlight, bloom H + V + composite | Green | Edge Highlight + Bloom Threshold sliders produce visible bloom |
| 5 | Spread impl (Edge Spread + Spread Radius) — spread H + V + final composite | Green | Edge Spread slider produces visible halo outside sphere |
| 6 | Final smoke test + README delta | Green | All v1.1 features integrated |

---

## Task 1: shared_math extensions + math_check tests

**Files:**
- Modify: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\src\kernels\shared_math.h`
- Modify: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\tests\math_check\math_check.cpp`

- [ ] **Step 1.1: Write 5 new failing tests in math_check.cpp**

Open `tests/math_check/math_check.cpp`. Insert these 5 check calls BEFORE the `if (g_failures == 0)` final block (after the existing sample_lanczos4 check):
```cpp
    // gaussian_weight: peak at x=0
    check("gaussian_weight(0, 1.0)",
          gaussian_weight(0.0f, 1.0f), 1.0f);

    // gaussian_weight: 3-sigma tail
    check("gaussian_weight(3, 1.0)",
          gaussian_weight(3.0f, 1.0f), std::exp(-4.5f), 1e-4f);

    // gaussian_weight: symmetric in sign (function is even)
    check("gaussian_weight(-2, 1.5) == gaussian_weight(2, 1.5)",
          gaussian_weight(-2.0f, 1.5f), gaussian_weight(2.0f, 1.5f));

    // bloom_threshold_softknee: below threshold returns 0
    check("bloom_threshold_softknee(0.3, 0.7, 0.5) below",
          bloom_threshold_softknee(0.3f, 0.7f, 0.5f), 0.0f);

    // bloom_threshold_softknee: well above threshold returns (luma - threshold)
    check("bloom_threshold_softknee(1.0, 0.7, 0.5) above",
          bloom_threshold_softknee(1.0f, 0.7f, 0.5f), 0.3f, 1e-4f);
```

- [ ] **Step 1.2: Run math_check, expect FAIL (gaussian_weight / bloom_threshold_softknee undeclared)**

```powershell
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vsRoot  = & $vswhere -latest -property installationPath
$msbuild = "$vsRoot\MSBuild\Current\Bin\MSBuild.exe"

& $msbuild 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\tests\math_check\math_check.vcxproj' /p:Configuration=Release /p:Platform=x64
```
Expected: build FAILS with `error C3861: 'gaussian_weight': identifier not found` (similar for `bloom_threshold_softknee`).

- [ ] **Step 1.3: Add the 2 new functions to shared_math.h**

Open `src/kernels/shared_math.h`. After `lanczos4_weight` (or anywhere before `#endif`), add:
```cpp
// Gaussian kernel weight at distance x with std deviation sigma.
// Note: not normalised; caller divides by accumulated weight.
DLF_DEV_HOST float gaussian_weight(float x, float sigma) {
    float s = fmaxf(sigma, 1e-6f);
    float t = x / s;
    return expf(-0.5f * t * t);
}

// Soft-knee bloom threshold (Unity HDRP style).
// Returns 0 below `threshold - knee*threshold`, ramps quadratically through
// the knee zone, and returns (luma - threshold) above it.
DLF_DEV_HOST float bloom_threshold_softknee(float luma, float threshold, float knee) {
    float kneeWidth = threshold * knee;
    float lower = threshold - kneeWidth;
    float upper = threshold + kneeWidth;
    if (luma <= lower) return 0.0f;
    if (luma >= upper) return luma - threshold;
    float t = (luma - lower) / (2.0f * kneeWidth);
    return t * t * kneeWidth;
}
```

- [ ] **Step 1.4: Rebuild + run, expect 22/22 pass**

```powershell
& $msbuild 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\tests\math_check\math_check.vcxproj' /p:Configuration=Release /p:Platform=x64
& 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\tests\math_check\x64\Release\math_check.exe'
```
Expected: 22 `[ OK ]` lines (17 v1.0 + 5 new), `All math checks passed.`, exit 0.

If any new check fails, fix the corresponding shared_math.h function and re-run.

- [ ] **Step 1.5: Build the main plugin too — sanity check shared_math additions don't break CUDA compile**

```powershell
& $msbuild 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLensFisheye.sln' /p:Configuration=Release /p:Platform=x64 /m
```
Expected: 0 errors. Since `shared_math.h` is included by `CudaKernel.cu` and (transitively) by `DomeLensFisheye.cpp`, both must still compile. (The 2 new functions are inline, so unused-function warnings shouldn't appear; `gaussian_weight` may be flagged unused which is fine.)

- [ ] **Step 1.6: Commit**

```powershell
cd 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX'
git add src/kernels/shared_math.h tests/math_check/math_check.cpp
git commit -m "$(@'
feat(math): gaussian_weight + bloom_threshold_softknee

Extends shared_math.h with two helpers needed for v1.1 bloom and
spread passes:

- gaussian_weight(x, sigma): unnormalised Gaussian kernel weight,
  caller divides by sum-of-weights at sample time. sigma clamped
  to >= 1e-6 to avoid divide-by-zero.

- bloom_threshold_softknee(luma, threshold, knee): Unity HDRP-style
  soft knee. Avoids the frame-to-frame flicker seen on hard step
  thresholds at near-threshold luma.

math_check adds 5 reference checks (22/22 total now): gaussian
peak / 3-sigma tail / sign-symmetric, soft knee below / above.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
'@)"
git log --oneline | head -3
```

---

## Task 2: UI delta + version bump

**Files:**
- Modify: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\src\DomeLensFisheye.cpp`

This task lands all 5 new params + drops peephole + version bumps. After this, build is green; UI in Resolve shows 13 params; sliders for the new params have no visual effect yet (impl in Tasks 3, 4, 5). The main kernel signature is NOT yet changed — the new param values are stored on the Processor but the existing kernel ignores them.

- [ ] **Step 2.1: Bump plugin version**

In `src/DomeLensFisheye.cpp`, find:
```cpp
#define kPluginVersionMinor 0
```
Change to:
```cpp
#define kPluginVersionMinor 1
```

- [ ] **Step 2.2: Drop `kParamPeephole`, add 5 new param defines**

Find the `#define kParam...` block in DomeLensFisheye.cpp. Remove this line:
```cpp
#define kParamPeephole    "peephole"
```

Add 5 new lines in the same block (any order; suggested order to match UI page reading order):
```cpp
#define kParamEdgeBlur        "edgeBlur"
#define kParamEdgeSpread      "edgeSpread"
#define kParamSpreadRadius    "spreadRadius"
#define kParamEdgeHighlight   "edgeHighlight"
#define kParamBloomThreshold  "bloomThreshold"
```

- [ ] **Step 2.3: Update `describeInContext` — drop Center Compensation, add 5 controls, add Glow page**

In `DomeLensFisheyeFactory::describeInContext`, find the Center Compensation block (look for `kParamPeephole`). Delete the entire `{ ... }` scope that defines it (typically 9 lines: `OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamPeephole); ...` through `lensPage->addChild(*p);`).

In the Edge page section, after the `kParamEdgeDispersion` block but BEFORE `// ---- Page: Quality ----`, add 3 new blocks:
```cpp
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamEdgeBlur);
        p->setLabels("Edge Blur", "Edge Blur", "Edge Blur");
        p->setHint("Softens pixels in the edge band. Higher values increase the blur radius proportionally to the band gate.");
        p->setDefault(0.30);
        p->setRange(0.0, 4.0);
        p->setDisplayRange(0.0, 4.0);
        p->setIncrement(0.05);
        edgePage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamEdgeSpread);
        p->setLabels("Edge Spread", "Edge Spread", "Edge Spread");
        p->setHint("Strength of the halo spreading outside the sphere. 0 = off.");
        p->setDefault(0.0);
        p->setRange(0.0, 1.0);
        p->setDisplayRange(0.0, 1.0);
        p->setIncrement(0.01);
        edgePage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamSpreadRadius);
        p->setLabels("Spread Radius", "Spread Radius", "Spread Radius");
        p->setHint("Gaussian blur radius in pixels for the spread halo.");
        p->setDefault(15.0);
        p->setRange(0.0, 50.0);
        p->setDisplayRange(0.0, 50.0);
        p->setIncrement(1.0);
        edgePage->addChild(*p);
    }
```

BEFORE the Quality page, insert a NEW Glow page with 2 controls:
```cpp
    // ---- Page: Glow ----
    OFX::PageParamDescriptor* glowPage = p_Desc.definePageParam("Glow");
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamEdgeHighlight);
        p->setLabels("Edge Highlight", "Edge Highlight", "Edge Highlight");
        p->setHint("Strength of the bloom glow on bright pixels near the sphere edge.");
        p->setDefault(0.30);
        p->setRange(0.0, 2.0);
        p->setDisplayRange(0.0, 2.0);
        p->setIncrement(0.05);
        glowPage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamBloomThreshold);
        p->setLabels("Bloom Threshold", "Bloom Threshold", "Bloom Threshold");
        p->setHint("Luma threshold above which pixels contribute to the bloom. Uses soft knee to avoid flicker.");
        p->setDefault(0.70);
        p->setRange(0.0, 1.0);
        p->setDisplayRange(0.0, 1.0);
        p->setIncrement(0.01);
        glowPage->addChild(*p);
    }
```

- [ ] **Step 2.4: Update `DomeLensFisheyePlugin` member fields + constructor fetch calls**

In the plugin class declaration, find:
```cpp
    OFX::DoubleParam* _peephole;
```
Replace with:
```cpp
    OFX::DoubleParam* _edgeBlur;
    OFX::DoubleParam* _edgeSpread;
    OFX::DoubleParam* _spreadRadius;
    OFX::DoubleParam* _edgeHighlight;
    OFX::DoubleParam* _bloomThreshold;
```

In `DomeLensFisheyePlugin::DomeLensFisheyePlugin` constructor, find:
```cpp
    _peephole    = fetchDoubleParam(kParamPeephole);
```
Replace with:
```cpp
    _edgeBlur        = fetchDoubleParam(kParamEdgeBlur);
    _edgeSpread      = fetchDoubleParam(kParamEdgeSpread);
    _spreadRadius    = fetchDoubleParam(kParamSpreadRadius);
    _edgeHighlight   = fetchDoubleParam(kParamEdgeHighlight);
    _bloomThreshold  = fetchDoubleParam(kParamBloomThreshold);
```

- [ ] **Step 2.5: Update `setupAndProcess` — read new param values, drop peephole**

In `setupAndProcess`, find:
```cpp
    double fov, vrad, peep, ew, es, er, ed;
    _fov->getValueAtTime(p_Args.time, fov);
    _viewRadius->getValueAtTime(p_Args.time, vrad);
    _peephole->getValueAtTime(p_Args.time, peep);
    _edgeWidth->getValueAtTime(p_Args.time, ew);
    _edgeSoft->getValueAtTime(p_Args.time, es);
    _edgeRefr->getValueAtTime(p_Args.time, er);
    _edgeDisp->getValueAtTime(p_Args.time, ed);
```
Replace with:
```cpp
    double fov, vrad, ew, es, er, ed;
    double eblur, espread, sradius, ehl, bthresh;
    _fov->getValueAtTime(p_Args.time, fov);
    _viewRadius->getValueAtTime(p_Args.time, vrad);
    _edgeWidth->getValueAtTime(p_Args.time, ew);
    _edgeSoft->getValueAtTime(p_Args.time, es);
    _edgeRefr->getValueAtTime(p_Args.time, er);
    _edgeDisp->getValueAtTime(p_Args.time, ed);
    _edgeBlur->getValueAtTime(p_Args.time, eblur);
    _edgeSpread->getValueAtTime(p_Args.time, espread);
    _spreadRadius->getValueAtTime(p_Args.time, sradius);
    _edgeHighlight->getValueAtTime(p_Args.time, ehl);
    _bloomThreshold->getValueAtTime(p_Args.time, bthresh);
```

Find the call:
```cpp
    p_Proc.setParams((float)fov, (float)vrad, (float)peep,
                     (float)ew, (float)es, (float)er, (float)ed,
                     samplingMode, superSample);
```
Replace with:
```cpp
    p_Proc.setParams((float)fov, (float)vrad,
                     (float)ew, (float)es, (float)er, (float)ed,
                     (float)eblur, (float)espread, (float)sradius,
                     (float)ehl, (float)bthresh,
                     samplingMode, superSample);
```

- [ ] **Step 2.6: Update `DomeLensFisheyeProcessor` declaration + setParams signature + members + constructor inits**

In the Processor class declaration, find:
```cpp
    void setParams(float fov, float viewRadius, float peephole,
                   float edgeWidth, float edgeSoft, float edgeRefr, float edgeDisp,
                   int samplingMode, int superSample);
```
Replace with:
```cpp
    void setParams(float fov, float viewRadius,
                   float edgeWidth, float edgeSoft, float edgeRefr, float edgeDisp,
                   float edgeBlur, float edgeSpread, float spreadRadius,
                   float edgeHighlight, float bloomThreshold,
                   int samplingMode, int superSample);
```

Find the member fields:
```cpp
    float _fov, _vrad, _peep;
    float _ew, _es, _er, _ed;
    int   _samplingMode, _superSample;
```
Replace with:
```cpp
    float _fov, _vrad;
    float _ew, _es, _er, _ed;
    float _eblur, _espread, _sradius, _ehl, _bthresh;
    int   _samplingMode, _superSample;
```

In the constructor initialiser list, find:
```cpp
    : OFX::ImageProcessor(p_Instance), _srcImg(nullptr),
      _fov(170.f), _vrad(0.85f), _peep(0.f),
      _ew(0.05f), _es(0.02f), _er(0.3f), _ed(1.f),
      _samplingMode(2), _superSample(0)
```
Replace with:
```cpp
    : OFX::ImageProcessor(p_Instance), _srcImg(nullptr),
      _fov(170.f), _vrad(0.85f),
      _ew(0.05f), _es(0.02f), _er(0.3f), _ed(1.f),
      _eblur(0.3f), _espread(0.0f), _sradius(15.f), _ehl(0.3f), _bthresh(0.7f),
      _samplingMode(2), _superSample(0)
```

In the setParams definition body, find:
```cpp
    _fov = fov; _vrad = viewRadius; _peep = peephole;
    _ew = edgeWidth; _es = edgeSoft; _er = edgeRefr; _ed = edgeDisp;
    _samplingMode = samplingMode; _superSample = superSample;
```
Replace with:
```cpp
    _fov = fov; _vrad = viewRadius;
    _ew = edgeWidth; _es = edgeSoft; _er = edgeRefr; _ed = edgeDisp;
    _eblur = edgeBlur; _espread = edgeSpread; _sradius = spreadRadius;
    _ehl = edgeHighlight; _bthresh = bloomThreshold;
    _samplingMode = samplingMode; _superSample = superSample;
```

- [ ] **Step 2.7: Update `multiThreadProcessImages` + `processImagesCUDA` + `processImagesOpenCL` to drop `_peep` and stop using kernels that take peephole**

This is the breakpoint where v1.0 main kernel signature becomes invalid. We need to update the kernel call sites to NOT pass `_peep` and ALSO update CudaKernel.cu / OpenCLKernel.cpp / shared_math fisheye_project usage to handle absence of peephole.

**Step 2.7a: Update `fisheye_project` to default peephole = 0**

In `src/kernels/shared_math.h`, find:
```cpp
DLF_DEV_HOST float fisheye_project(float radial, float fov, float peephole) {
```
Add a 2-argument overload BELOW it (after the existing 3-arg version, BEFORE `compute_band_gate`):
```cpp
// Convenience overload: no peephole (v1.1+ removed Center Compensation).
DLF_DEV_HOST float fisheye_project(float radial, float fov) {
    return fisheye_project(radial, fov, 0.0f);
}
```
Both overloads coexist; CUDA + CPU pick the one matching the call site.

(OpenCL kernel source string is plain OpenCL C and doesn't support C++ overloads — handled in step 2.7c.)

**Step 2.7b: Update the CPU `multiThreadProcessImages` call**

In `DomeLensFisheye.cpp`, in `multiThreadProcessImages`, find:
```cpp
                    float projR = fisheye_project(radial, _fov, _peep);
```
Replace with:
```cpp
                    float projR = fisheye_project(radial, _fov);
```

**Step 2.7c: Update the CUDA + OpenCL kernel signatures + bodies to drop peep**

In `src/kernels/CudaKernel.cu`, find the kernel signature:
```cuda
__global__ void DomeLensFisheyeKernel(
    int W, int H,
    float fov, float vrad, float peep,
    float ew, float es, float er, float ed,
    int samplingMode, int superSample,
    const float* input, float* output)
```
Remove the `float peep,` line. Also in the kernel body, find:
```cuda
            float projR = fisheye_project(radial, fov, peep);
```
Replace with:
```cuda
            float projR = fisheye_project(radial, fov);
```

In `RunDomeLensFisheyeCudaKernel`, find:
```cuda
extern "C" void RunDomeLensFisheyeCudaKernel(
    void* p_Stream, int W, int H,
    float fov, float vrad, float peep,
    float ew, float es, float er, float ed,
    int samplingMode, int superSample,
    const float* input, float* output)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    DomeLensFisheyeKernel<<<blocks, threads, 0, stream>>>(
        W, H, fov, vrad, peep, ew, es, er, ed,
        samplingMode, superSample, input, output);
}
```
Remove the two `float peep,` and `peep,` occurrences.

In `src/kernels/OpenCLKernel.cpp`, find inside the kernel string `R"CLC(...)CLC"`:
```c
inline float fisheye_project(float radial, float fov, float peephole) {
```
Inside the OpenCL string only, change this to:
```c
inline float fisheye_project(float radial, float fov) {
    float peephole = 0.0f;
```
(I.e. drop the peephole arg from signature, hard-code it at the top of body.)

In the same OpenCL string, find the `__kernel void DomeLensFisheyeKernel` signature and body:
```c
__kernel void DomeLensFisheyeKernel(
    int W, int H,
    float fov, float vrad, float peep,
    float ew, float es, float er, float ed,
    int samplingMode, int superSample,
    __global const float* input, __global float* output)
```
Remove the `float peep,` line. Then in the body, find:
```c
            float projR = fisheye_project(radial, fov, peep);
```
Replace with:
```c
            float projR = fisheye_project(radial, fov);
```

In `RunDomeLensFisheyeOpenCLKernel`, find:
```cpp
extern "C" void RunDomeLensFisheyeOpenCLKernel(
    void* p_CmdQ, int W, int H,
    float fov, float vrad, float peep,
    float ew, float es, float er, float ed,
    int samplingMode, int superSample,
    const float* input, float* output)
```
Remove the `float peep,` line. In the body, remove these lines:
```cpp
    err |= clSetKernelArg(kernel, argIdx++, sizeof(float), &peep);
```

**Step 2.7d: Update extern "C" declarations in DomeLensFisheye.cpp**

In `DomeLensFisheye.cpp`, find the two extern "C" forward declarations (CUDA + OpenCL) at the top. In both, remove `float peep,`.

**Step 2.7e: Update processImagesCUDA + processImagesOpenCL call sites**

In `DomeLensFisheye.cpp`, find:
```cpp
    RunDomeLensFisheyeCudaKernel(
        _pCudaStream, W, H,
        _fov, _vrad, _peep, _ew, _es, _er, _ed,
        _samplingMode, _superSample,
        in, out);
```
Replace with:
```cpp
    RunDomeLensFisheyeCudaKernel(
        _pCudaStream, W, H,
        _fov, _vrad, _ew, _es, _er, _ed,
        _samplingMode, _superSample,
        in, out);
```

Similarly for OpenCL:
```cpp
    RunDomeLensFisheyeOpenCLKernel(
        _pOpenCLCmdQ, W, H,
        _fov, _vrad, _peep, _ew, _es, _er, _ed,
        _samplingMode, _superSample,
        in, out);
```
Replace with:
```cpp
    RunDomeLensFisheyeOpenCLKernel(
        _pOpenCLCmdQ, W, H,
        _fov, _vrad, _ew, _es, _er, _ed,
        _samplingMode, _superSample,
        in, out);
```

- [ ] **Step 2.8: Build**

```powershell
& $msbuild 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLensFisheye.sln' /p:Configuration=Release /p:Platform=x64 /m
```
Expected: `Build succeeded.` 0 errors. (Possible 0 warnings; if any new ones show up, investigate.)

- [ ] **Step 2.9: Commit**

```powershell
cd 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX'
git add src/DomeLensFisheye.cpp src/kernels/CudaKernel.cu src/kernels/OpenCLKernel.cpp src/kernels/shared_math.h
git commit -m "$(@'
feat(ui): drop Center Compensation, add 5 new v1.1 params

UI delta:
- removes Center Compensation (kParamPeephole) from Lens page
- adds Edge Blur, Edge Spread, Spread Radius to Edge page
- adds Glow page with Edge Highlight + Bloom Threshold

Wires Processor + Plugin member fields and setupAndProcess to
fetch the 5 new params. New param values are stored but not yet
consumed by kernels (impl follows in Tasks 3-5).

Kernel surface area shrinks: peep arg removed from main kernel
signatures (CUDA + OpenCL + CPU) and extern wrappers. fisheye_project
in shared_math.h adds a 2-arg overload that hardcodes peephole=0;
OpenCL string mirrors via a local const.

Plugin version bumps 1.0 -> 1.1 (kPluginVersionMinor).

Build green, 0 errors / 0 warnings. UI shows 13 controls; new
sliders are inert until impl tasks land.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
'@)"
git log --oneline | head -3
```

---

## Task 3: Edge Blur impl (inline in main kernel, 3 backends)

**Files:**
- Modify: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\src\DomeLensFisheye.cpp` (multiThreadProcessImages)
- Modify: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\src\kernels\CudaKernel.cu` (main kernel + Run wrapper)
- Modify: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\src\kernels\OpenCLKernel.cpp` (kernel string + Run wrapper)

Inline 3x3 box average sampling in the edge band (bandT > 0), blend with center sample by `bandT` so blur effect ramps from 0 (sphere centre) to full strength at sphere edge. `edgeBlur` slider scales the pixel offset radius.

- [ ] **Step 3.1: Plumb `edgeBlur` through CUDA wrapper + kernel signature**

In `src/kernels/CudaKernel.cu`, update the kernel signature to include `edgeBlur`:
```cuda
__global__ void DomeLensFisheyeKernel(
    int W, int H,
    float fov, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur,
    int samplingMode, int superSample,
    const float* input, float* output)
```

Update the `extern "C" RunDomeLensFisheyeCudaKernel` wrapper signature:
```cuda
extern "C" void RunDomeLensFisheyeCudaKernel(
    void* p_Stream, int W, int H,
    float fov, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur,
    int samplingMode, int superSample,
    const float* input, float* output)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    DomeLensFisheyeKernel<<<blocks, threads, 0, stream>>>(
        W, H, fov, vrad, ew, es, er, ed, edgeBlur,
        samplingMode, superSample, input, output);
}
```

- [ ] **Step 3.2: Replace the per-channel sample formula in CUDA kernel body with edge-blur-aware sampling**

In the same kernel body inside the supersampling jitter loop, find:
```cuda
            float fxR = 0.5f + (refrR + rOff) * 0.495f * cosf(theta) / (2.f * s1);
            float fyR = 0.5f + (refrR + rOff) * 0.495f * sinf(theta) / (2.f * s2);
            float fxG = 0.5f + refrR          * 0.495f * cosf(theta) / (2.f * s1);
            float fyG = 0.5f + refrR          * 0.495f * sinf(theta) / (2.f * s2);
            float fxB = 0.5f + (refrR + bOff) * 0.495f * cosf(theta) / (2.f * s1);
            float fyB = 0.5f + (refrR + bOff) * 0.495f * sinf(theta) / (2.f * s2);

            R += sample_channel(input, W, H, fxR * (float)W, fyR * (float)H, 0, samplingMode);
            G += sample_channel(input, W, H, fxG * (float)W, fyG * (float)H, 1, samplingMode);
            B += sample_channel(input, W, H, fxB * (float)W, fyB * (float)H, 2, samplingMode);
```

Replace with:
```cuda
            // 3-tap spectral CA + optional 3x3 box blur weighted by edge band gate.
            float cosT = cosf(theta), sinT = sinf(theta);
            float sxR = (0.5f + (refrR + rOff) * 0.495f * cosT / (2.f * s1)) * (float)W;
            float syR = (0.5f + (refrR + rOff) * 0.495f * sinT / (2.f * s2)) * (float)H;
            float sxG = (0.5f + refrR          * 0.495f * cosT / (2.f * s1)) * (float)W;
            float syG = (0.5f + refrR          * 0.495f * sinT / (2.f * s2)) * (float)H;
            float sxB = (0.5f + (refrR + bOff) * 0.495f * cosT / (2.f * s1)) * (float)W;
            float syB = (0.5f + (refrR + bOff) * 0.495f * sinT / (2.f * s2)) * (float)H;

            float rCenter = sample_channel(input, W, H, sxR, syR, 0, samplingMode);
            float gCenter = sample_channel(input, W, H, sxG, syG, 1, samplingMode);
            float bCenter = sample_channel(input, W, H, sxB, syB, 2, samplingMode);

            if (bandT > 0.0f && edgeBlur > 0.0f) {
                float dx = edgeBlur * bandT * 2.0f;  // pixel offset
                float rSum = 0.f, gSum = 0.f, bSum = 0.f;
                for (int oy = -1; oy <= 1; ++oy) {
                    float ofy = (float)oy * dx;
                    for (int ox = -1; ox <= 1; ++ox) {
                        float ofx = (float)ox * dx;
                        rSum += sample_channel(input, W, H, sxR + ofx, syR + ofy, 0, samplingMode);
                        gSum += sample_channel(input, W, H, sxG + ofx, syG + ofy, 1, samplingMode);
                        bSum += sample_channel(input, W, H, sxB + ofx, syB + ofy, 2, samplingMode);
                    }
                }
                float invCount = 1.0f / 9.0f;
                float rBox = rSum * invCount;
                float gBox = gSum * invCount;
                float bBox = bSum * invCount;
                // Blend by bandT: full blur at sphere edge, no blur at centre.
                R += rCenter * (1.0f - bandT) + rBox * bandT;
                G += gCenter * (1.0f - bandT) + gBox * bandT;
                B += bCenter * (1.0f - bandT) + bBox * bandT;
            } else {
                R += rCenter;
                G += gCenter;
                B += bCenter;
            }
```

- [ ] **Step 3.3: Mirror to CPU `multiThreadProcessImages`**

In `DomeLensFisheye.cpp`, find the existing `sampleAt` lambda + 3-tap CA logic in `multiThreadProcessImages` (in the supersampling jitter loop):
```cpp
                    auto sampleAt = [&](float r, int c) -> float {
                        float fx = 0.5f + r * 0.495f * cosf(theta) / (2.0f * s1);
                        float fy = 0.5f + r * 0.495f * sinf(theta) / (2.0f * s2);
                        float sx = fx * (float)W;
                        float sy = fy * (float)H;
                        return sample_channel(src, W, H, sx, sy, c, _samplingMode);
                    };

                    float r = sampleAt(refrR + rOff, 0);
                    float g = sampleAt(refrR,        1);
                    float b = sampleAt(refrR + bOff, 2);
```
Replace with:
```cpp
                    float cosT = cosf(theta), sinT = sinf(theta);
                    float sxR = (0.5f + (refrR + rOff) * 0.495f * cosT / (2.0f * s1)) * (float)W;
                    float syR = (0.5f + (refrR + rOff) * 0.495f * sinT / (2.0f * s2)) * (float)H;
                    float sxG = (0.5f + refrR          * 0.495f * cosT / (2.0f * s1)) * (float)W;
                    float syG = (0.5f + refrR          * 0.495f * sinT / (2.0f * s2)) * (float)H;
                    float sxB = (0.5f + (refrR + bOff) * 0.495f * cosT / (2.0f * s1)) * (float)W;
                    float syB = (0.5f + (refrR + bOff) * 0.495f * sinT / (2.0f * s2)) * (float)H;

                    float r = sample_channel(src, W, H, sxR, syR, 0, _samplingMode);
                    float g = sample_channel(src, W, H, sxG, syG, 1, _samplingMode);
                    float b = sample_channel(src, W, H, sxB, syB, 2, _samplingMode);

                    if (bandT > 0.0f && _eblur > 0.0f) {
                        float dx = _eblur * bandT * 2.0f;
                        float rSum = 0.f, gSum = 0.f, bSum = 0.f;
                        for (int oy = -1; oy <= 1; ++oy) {
                            float ofy = (float)oy * dx;
                            for (int ox = -1; ox <= 1; ++ox) {
                                float ofx = (float)ox * dx;
                                rSum += sample_channel(src, W, H, sxR + ofx, syR + ofy, 0, _samplingMode);
                                gSum += sample_channel(src, W, H, sxG + ofx, syG + ofy, 1, _samplingMode);
                                bSum += sample_channel(src, W, H, sxB + ofx, syB + ofy, 2, _samplingMode);
                            }
                        }
                        float invCount = 1.0f / 9.0f;
                        r = r * (1.0f - bandT) + rSum * invCount * bandT;
                        g = g * (1.0f - bandT) + gSum * invCount * bandT;
                        b = b * (1.0f - bandT) + bSum * invCount * bandT;
                    }
```

- [ ] **Step 3.4: Mirror to OpenCL kernel source string**

In `OpenCLKernel.cpp`, find the per-channel sample block inside `__kernel void DomeLensFisheyeKernel(`:
```c
            float fxR = 0.5f + (refrR + rOff) * 0.495f * cos(theta) / (2.f * s1);
            float fyR = 0.5f + (refrR + rOff) * 0.495f * sin(theta) / (2.f * s2);
            float fxG = 0.5f + refrR          * 0.495f * cos(theta) / (2.f * s1);
            float fyG = 0.5f + refrR          * 0.495f * sin(theta) / (2.f * s2);
            float fxB = 0.5f + (refrR + bOff) * 0.495f * cos(theta) / (2.f * s1);
            float fyB = 0.5f + (refrR + bOff) * 0.495f * sin(theta) / (2.f * s2);

            R += sample_channel(input, W, H, fxR * (float)W, fyR * (float)H, 0, samplingMode);
            G += sample_channel(input, W, H, fxG * (float)W, fyG * (float)H, 1, samplingMode);
            B += sample_channel(input, W, H, fxB * (float)W, fyB * (float)H, 2, samplingMode);
```

Replace with:
```c
            float cosT = cos(theta), sinT = sin(theta);
            float sxR = (0.5f + (refrR + rOff) * 0.495f * cosT / (2.f * s1)) * (float)W;
            float syR = (0.5f + (refrR + rOff) * 0.495f * sinT / (2.f * s2)) * (float)H;
            float sxG = (0.5f + refrR          * 0.495f * cosT / (2.f * s1)) * (float)W;
            float syG = (0.5f + refrR          * 0.495f * sinT / (2.f * s2)) * (float)H;
            float sxB = (0.5f + (refrR + bOff) * 0.495f * cosT / (2.f * s1)) * (float)W;
            float syB = (0.5f + (refrR + bOff) * 0.495f * sinT / (2.f * s2)) * (float)H;

            float rCenter = sample_channel(input, W, H, sxR, syR, 0, samplingMode);
            float gCenter = sample_channel(input, W, H, sxG, syG, 1, samplingMode);
            float bCenter = sample_channel(input, W, H, sxB, syB, 2, samplingMode);

            if (bandT > 0.0f && edgeBlur > 0.0f) {
                float dx = edgeBlur * bandT * 2.0f;
                float rSum = 0.f, gSum = 0.f, bSum = 0.f;
                for (int oy = -1; oy <= 1; ++oy) {
                    float ofy = (float)oy * dx;
                    for (int ox = -1; ox <= 1; ++ox) {
                        float ofx = (float)ox * dx;
                        rSum += sample_channel(input, W, H, sxR + ofx, syR + ofy, 0, samplingMode);
                        gSum += sample_channel(input, W, H, sxG + ofx, syG + ofy, 1, samplingMode);
                        bSum += sample_channel(input, W, H, sxB + ofx, syB + ofy, 2, samplingMode);
                    }
                }
                float invCount = 1.0f / 9.0f;
                R += rCenter * (1.0f - bandT) + rSum * invCount * bandT;
                G += gCenter * (1.0f - bandT) + gSum * invCount * bandT;
                B += bCenter * (1.0f - bandT) + bSum * invCount * bandT;
            } else {
                R += rCenter;
                G += gCenter;
                B += bCenter;
            }
```

Find the OpenCL kernel signature:
```c
__kernel void DomeLensFisheyeKernel(
    int W, int H,
    float fov, float vrad,
    float ew, float es, float er, float ed,
    int samplingMode, int superSample,
    __global const float* input, __global float* output)
```
Add `float edgeBlur,` after `float ed,`:
```c
__kernel void DomeLensFisheyeKernel(
    int W, int H,
    float fov, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur,
    int samplingMode, int superSample,
    __global const float* input, __global float* output)
```

Update `RunDomeLensFisheyeOpenCLKernel` signature + arg setup:
```cpp
extern "C" void RunDomeLensFisheyeOpenCLKernel(
    void* p_CmdQ, int W, int H,
    float fov, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur,
    int samplingMode, int superSample,
    const float* input, float* output)
```
And in the body, find:
```cpp
    err |= clSetKernelArg(kernel, argIdx++, sizeof(float), &ed);
```
After this line, INSERT:
```cpp
    err |= clSetKernelArg(kernel, argIdx++, sizeof(float), &edgeBlur);
```

- [ ] **Step 3.5: Update DomeLensFisheye.cpp extern "C" decls + call sites**

In `DomeLensFisheye.cpp`, update both extern "C" forward declarations to include `float edgeBlur,` after `float ed,`:
```cpp
extern "C" void RunDomeLensFisheyeCudaKernel(
    void* p_Stream, int W, int H,
    float fov, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur,
    int samplingMode, int superSample,
    const float* input, float* output);

extern "C" void RunDomeLensFisheyeOpenCLKernel(
    void* p_CmdQ, int W, int H,
    float fov, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur,
    int samplingMode, int superSample,
    const float* input, float* output);
```

In `processImagesCUDA`, find:
```cpp
    RunDomeLensFisheyeCudaKernel(
        _pCudaStream, W, H,
        _fov, _vrad, _ew, _es, _er, _ed,
        _samplingMode, _superSample,
        in, out);
```
Replace with:
```cpp
    RunDomeLensFisheyeCudaKernel(
        _pCudaStream, W, H,
        _fov, _vrad, _ew, _es, _er, _ed,
        _eblur,
        _samplingMode, _superSample,
        in, out);
```

Similarly for OpenCL:
```cpp
    RunDomeLensFisheyeOpenCLKernel(
        _pOpenCLCmdQ, W, H,
        _fov, _vrad, _ew, _es, _er, _ed,
        _eblur,
        _samplingMode, _superSample,
        in, out);
```

- [ ] **Step 3.6: Build**

```powershell
& $msbuild 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLensFisheye.sln' /p:Configuration=Release /p:Platform=x64 /m
```
Expected: 0 errors, 0 warnings.

- [ ] **Step 3.7: Commit**

```powershell
cd 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX'
git add src/DomeLensFisheye.cpp src/kernels/CudaKernel.cu src/kernels/OpenCLKernel.cpp
git commit -m "$(@'
feat: Edge Blur inline 3x3 box averaging in main kernel

Adds Edge Blur effect to all three backends (CUDA / OpenCL / CPU).
Implementation is inline in the existing main kernel:

- Hoists cosf/sinf and 3-tap RGB sample-coordinate calculation once
  per jitter sample (was: 6 redundant trig calls).
- After computing the 3 centre samples, if bandT > 0 AND edgeBlur > 0,
  also accumulates a 3x3 box average around each centre with pixel
  offset = edgeBlur * bandT * 2.
- Blends centre with box average by bandT: full blur at sphere edge,
  no blur at sphere centre.

Out-of-band pixels skip the 9 extra taps; only ~10% of frame pixels
pay the cost. At Lanczos4 in edge band: ~10 * 64 = 640 taps/sample,
acceptable.

Cross-backend math is byte-aligned: CUDA + CPU + OpenCL all use the
same formula structure.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
'@)"
git log --oneline | head -3
```

---

## Task 4: Glow impl (Edge Highlight + Bloom Threshold) — main kernel highlight output + bloom H/V + composite

**Files:**
- Modify: `src\kernels\CudaKernel.cu` (main kernel: extra output buf; add bloom_h + bloom_v kernels + Run wrappers)
- Modify: `src\kernels\OpenCLKernel.cpp` (kernel string: extra output buf + 2 new kernels; KernelCache + Run wrappers)
- Modify: `src\DomeLensFisheye.cpp` (allocate intermediate buffers; dispatch 3 kernel sequence; CPU mirror)

This is the largest task. After it: Edge Highlight + Bloom Threshold sliders produce visible bloom at the sphere rim.

### 4.1 Strategy

Main kernel writes 2 outputs per pixel: the main RGBA result AND a single-channel highlight intensity (luma above soft-knee threshold, weighted by edgeMask^2 and edgeHighlight). Bloom H/V kernels do separable Gaussian on the highlight buffer. Final bloom V also composites bloom into the main RGBA buffer and writes to a "bloomed_buf" (or, if spread is off later, directly to _dstImg). For Task 4 specifically we composite bloom directly to _dstImg (no spread yet); Task 5 will refactor.

Intermediate buffers in CUDA:
- `highlight_buf` (W*H * sizeof(float)): main kernel output (single-channel)
- `bloom_h_buf` (W*H * sizeof(float)): bloom H pass output

Tier-2 CUDA function: `RunDomeLensFisheyeMainKernel` (the existing main kernel renamed) now takes an extra `highlight_out` arg. Plus 2 new wrappers: `RunDomeLensFisheyeBloomHKernel`, `RunDomeLensFisheyeBloomVKernel`.

Same shape on OpenCL: kernel source contains 3 `__kernel` functions, KernelCache has 3 cl_kernel slots.

CPU mirror: `multiThreadProcessImages` allocates two `std::vector<float>` buffers, runs all three passes sequentially.

- [ ] **Step 4.1: Update CUDA main kernel to also write `highlight_out`**

In `CudaKernel.cu`, find the existing `DomeLensFisheyeKernel` signature:
```cuda
__global__ void DomeLensFisheyeKernel(
    int W, int H,
    float fov, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur,
    int samplingMode, int superSample,
    const float* input, float* output)
```
Rename to `DomeLensFisheyeMainKernel`, add `float edgeHighlight, float bloomThreshold,` after `float edgeBlur,`, and add `float* highlight_out` after `float* output`:
```cuda
__global__ void DomeLensFisheyeMainKernel(
    int W, int H,
    float fov, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur, float edgeHighlight, float bloomThreshold,
    int samplingMode, int superSample,
    const float* input, float* output, float* highlight_out)
```

In the kernel body, find the existing pre-multiplied alpha output block:
```cuda
    const int outIdx = (y * W + x) * 4;
    output[outIdx + 0] = R * A;
    output[outIdx + 1] = G * A;
    output[outIdx + 2] = B * A;
    output[outIdx + 3] = A;
```
Add directly AFTER it:
```cuda
    // Highlight extraction: luma above soft-knee threshold, weighted by edgeMask^2.
    float luma = 0.299f * R + 0.587f * G + 0.114f * B;
    float soft = bloom_threshold_softknee(luma, bloomThreshold, 0.5f);
    float u_center = ((float)x + 0.5f) / (float)W;
    float v_center = ((float)y + 0.5f) / (float)H;
    float r_center = compute_radial(u_center, v_center, s1, s2, vrad);
    float edgeMask = compute_band_gate(r_center, ew);
    float hl = soft * edgeMask * edgeMask * edgeHighlight;
    highlight_out[y * W + x] = hl;
```

Rename the wrapper:
```cuda
extern "C" void RunDomeLensFisheyeMainKernel(
    void* p_Stream, int W, int H,
    float fov, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur, float edgeHighlight, float bloomThreshold,
    int samplingMode, int superSample,
    const float* input, float* output, float* highlight_out)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    DomeLensFisheyeMainKernel<<<blocks, threads, 0, stream>>>(
        W, H, fov, vrad, ew, es, er, ed,
        edgeBlur, edgeHighlight, bloomThreshold,
        samplingMode, superSample, input, output, highlight_out);
}
```

(The old name `RunDomeLensFisheyeCudaKernel` is gone. We'll update all callers.)

- [ ] **Step 4.2: Add CUDA bloom H + bloom V kernels**

In `CudaKernel.cu`, AFTER the `RunDomeLensFisheyeMainKernel` definition, append:
```cuda
__global__ void DomeLensFisheyeBloomHKernel(
    int W, int H, float radius,
    const float* highlight_in, float* h_out)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    float sum = 0.0f, wsum = 0.0f;
    for (int i = -R; i <= R; ++i) {
        int xx = x + i;
        if (xx < 0 || xx >= W) continue;
        float w = gaussian_weight((float)i, sigma);
        sum += highlight_in[y * W + xx] * w;
        wsum += w;
    }
    h_out[y * W + x] = (wsum > 1e-6f) ? sum / wsum : 0.0f;
}

extern "C" void RunDomeLensFisheyeBloomHKernel(
    void* p_Stream, int W, int H, float radius,
    const float* highlight_in, float* h_out)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    DomeLensFisheyeBloomHKernel<<<blocks, threads, 0, stream>>>(
        W, H, radius, highlight_in, h_out);
}

__global__ void DomeLensFisheyeBloomVKernel(
    int W, int H, float radius,
    const float* bloom_h_in, const float* main_in, float* bloomed_out)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    float sum = 0.0f, wsum = 0.0f;
    for (int j = -R; j <= R; ++j) {
        int yy = y + j;
        if (yy < 0 || yy >= H) continue;
        float w = gaussian_weight((float)j, sigma);
        sum += bloom_h_in[yy * W + x] * w;
        wsum += w;
    }
    float bloom_v = (wsum > 1e-6f) ? sum / wsum : 0.0f;

    int idx = (y * W + x) * 4;
    bloomed_out[idx + 0] = main_in[idx + 0] + bloom_v;
    bloomed_out[idx + 1] = main_in[idx + 1] + bloom_v;
    bloomed_out[idx + 2] = main_in[idx + 2] + bloom_v;
    bloomed_out[idx + 3] = main_in[idx + 3];
}

extern "C" void RunDomeLensFisheyeBloomVKernel(
    void* p_Stream, int W, int H, float radius,
    const float* bloom_h_in, const float* main_in, float* bloomed_out)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    DomeLensFisheyeBloomVKernel<<<blocks, threads, 0, stream>>>(
        W, H, radius, bloom_h_in, main_in, bloomed_out);
}
```

- [ ] **Step 4.3: Mirror to OpenCL kernel source string**

In `OpenCLKernel.cpp`, find the OpenCL kernel source (the `R"CLC( ... )CLC"` block).

Rename `__kernel void DomeLensFisheyeKernel` to `__kernel void DomeLensFisheyeMainKernel`. Update its signature to add `float edgeHighlight, float bloomThreshold,` after `float edgeBlur,`, and add `__global float* highlight_out` after `__global float* output`:
```c
__kernel void DomeLensFisheyeMainKernel(
    int W, int H,
    float fov, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur, float edgeHighlight, float bloomThreshold,
    int samplingMode, int superSample,
    __global const float* input, __global float* output, __global float* highlight_out)
```

In its body, find the existing pre-multiplied alpha output block:
```c
    int outIdx = (y * W + x) * 4;
    output[outIdx + 0] = R * A;
    output[outIdx + 1] = G * A;
    output[outIdx + 2] = B * A;
    output[outIdx + 3] = A;
```
Add directly AFTER:
```c
    float luma = 0.299f * R + 0.587f * G + 0.114f * B;
    float soft = bloom_threshold_softknee(luma, bloomThreshold, 0.5f);
    float u_center = ((float)x + 0.5f) / (float)W;
    float v_center = ((float)y + 0.5f) / (float)H;
    float r_center = compute_radial(u_center, v_center, s1, s2, vrad);
    float edgeMask = compute_band_gate(r_center, ew);
    float hl = soft * edgeMask * edgeMask * edgeHighlight;
    highlight_out[y * W + x] = hl;
```

Also: in the OpenCL kernel source string, add `gaussian_weight` and `bloom_threshold_softknee` inline mirrors BEFORE the `__kernel` definitions (since OpenCL can't `#include` C++ headers):
```c
inline float gaussian_weight(float x, float sigma) {
    float s = max(sigma, 1e-6f);
    float t = x / s;
    return exp(-0.5f * t * t);
}

inline float bloom_threshold_softknee(float luma, float threshold, float knee) {
    float kneeWidth = threshold * knee;
    float lower = threshold - kneeWidth;
    float upper = threshold + kneeWidth;
    if (luma <= lower) return 0.0f;
    if (luma >= upper) return luma - threshold;
    float t = (luma - lower) / (2.0f * kneeWidth);
    return t * t * kneeWidth;
}
```
Place these after the existing `inline float sample_channel(...)` function but before any `__kernel` definition.

AFTER the existing `__kernel void DomeLensFisheyeMainKernel`, add two new `__kernel` functions:
```c
__kernel void DomeLensFisheyeBloomHKernel(
    int W, int H, float radius,
    __global const float* highlight_in, __global float* h_out)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= W || y >= H) return;

    int R = (int)ceil(radius);
    float sigma = radius / 3.0f;
    float sum = 0.0f, wsum = 0.0f;
    for (int i = -R; i <= R; ++i) {
        int xx = x + i;
        if (xx < 0 || xx >= W) continue;
        float w = gaussian_weight((float)i, sigma);
        sum += highlight_in[y * W + xx] * w;
        wsum += w;
    }
    h_out[y * W + x] = (wsum > 1e-6f) ? sum / wsum : 0.0f;
}

__kernel void DomeLensFisheyeBloomVKernel(
    int W, int H, float radius,
    __global const float* bloom_h_in,
    __global const float* main_in,
    __global float* bloomed_out)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= W || y >= H) return;

    int R = (int)ceil(radius);
    float sigma = radius / 3.0f;
    float sum = 0.0f, wsum = 0.0f;
    for (int j = -R; j <= R; ++j) {
        int yy = y + j;
        if (yy < 0 || yy >= H) continue;
        float w = gaussian_weight((float)j, sigma);
        sum += bloom_h_in[yy * W + x] * w;
        wsum += w;
    }
    float bloom_v = (wsum > 1e-6f) ? sum / wsum : 0.0f;

    int idx = (y * W + x) * 4;
    bloomed_out[idx + 0] = main_in[idx + 0] + bloom_v;
    bloomed_out[idx + 1] = main_in[idx + 1] + bloom_v;
    bloomed_out[idx + 2] = main_in[idx + 2] + bloom_v;
    bloomed_out[idx + 3] = main_in[idx + 3];
}
```

- [ ] **Step 4.4: Extend OpenCL `KernelCache` + wrappers**

In `OpenCLKernel.cpp`, find the existing `KernelCache` struct:
```cpp
    struct KernelCache {
        cl_program program;
        cl_kernel  kernel;
    };
```
Replace with:
```cpp
    struct KernelCache {
        cl_program program;
        cl_kernel  main_kernel;
        cl_kernel  bloom_h_kernel;
        cl_kernel  bloom_v_kernel;
    };
```

Find the existing on-cache-miss block in `RunDomeLensFisheyeOpenCLKernel`:
```cpp
            cl_int err = 0;
            const char* src = kDomeLensFisheyeOpenCLSource;
            cl_program prog = clCreateProgramWithSource(ctx, 1, &src, nullptr, &err);
            if (!checkErr(err, "clCreateProgramWithSource")) return;
            err = clBuildProgram(prog, 1, &dev, "-cl-fast-relaxed-math -cl-mad-enable", nullptr, nullptr);
            if (!checkErr(err, "clBuildProgram")) {
                return;
            }
            cl_kernel k = clCreateKernel(prog, "DomeLensFisheyeKernel", &err);
            if (!checkErr(err, "clCreateKernel")) return;
            g_cache[cmdQ] = { prog, k };
            kernel = k;
```

This whole function will be renamed/restructured. We'll extract program build to a helper, then have 3 separate `Run` wrappers each pulling its kernel from the cache. Replace the entire `RunDomeLensFisheyeOpenCLKernel` (and the cache-related code) with:

```cpp
static KernelCache* getOrBuildKernelCache(cl_command_queue cmdQ) {
    std::lock_guard<std::mutex> lock(g_cacheMutex);
    auto it = g_cache.find(cmdQ);
    if (it != g_cache.end()) return &it->second;

    cl_context ctx = nullptr;
    clGetCommandQueueInfo(cmdQ, CL_QUEUE_CONTEXT, sizeof(ctx), &ctx, nullptr);
    cl_device_id dev = nullptr;
    clGetCommandQueueInfo(cmdQ, CL_QUEUE_DEVICE, sizeof(dev), &dev, nullptr);

    cl_int err = 0;
    const char* src = kDomeLensFisheyeOpenCLSource;
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, nullptr, &err);
    if (!checkErr(err, "clCreateProgramWithSource")) return nullptr;
    err = clBuildProgram(prog, 1, &dev, "-cl-fast-relaxed-math -cl-mad-enable", nullptr, nullptr);
    if (!checkErr(err, "clBuildProgram")) return nullptr;

    cl_kernel main_k = clCreateKernel(prog, "DomeLensFisheyeMainKernel", &err);
    if (!checkErr(err, "clCreateKernel main")) return nullptr;
    cl_kernel bh_k = clCreateKernel(prog, "DomeLensFisheyeBloomHKernel", &err);
    if (!checkErr(err, "clCreateKernel bloom_h")) return nullptr;
    cl_kernel bv_k = clCreateKernel(prog, "DomeLensFisheyeBloomVKernel", &err);
    if (!checkErr(err, "clCreateKernel bloom_v")) return nullptr;

    KernelCache kc { prog, main_k, bh_k, bv_k };
    auto inserted = g_cache.emplace(cmdQ, kc);
    return &inserted.first->second;
}

extern "C" void RunDomeLensFisheyeMainKernel(
    void* p_CmdQ, int W, int H,
    float fov, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur, float edgeHighlight, float bloomThreshold,
    int samplingMode, int superSample,
    const float* input, float* output, float* highlight_out)
{
    cl_command_queue cmdQ = static_cast<cl_command_queue>(p_CmdQ);
    KernelCache* kc = getOrBuildKernelCache(cmdQ);
    if (!kc) return;

    cl_mem inBuf  = (cl_mem)input;
    cl_mem outBuf = (cl_mem)output;
    cl_mem hlBuf  = (cl_mem)highlight_out;

    cl_int err = 0;
    int argIdx = 0;
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(int),   &W);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(int),   &H);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(float), &fov);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(float), &vrad);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(float), &ew);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(float), &es);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(float), &er);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(float), &ed);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(float), &edgeBlur);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(float), &edgeHighlight);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(float), &bloomThreshold);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(int),   &samplingMode);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(int),   &superSample);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(cl_mem), &inBuf);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(cl_mem), &outBuf);
    err |= clSetKernelArg(kc->main_kernel, argIdx++, sizeof(cl_mem), &hlBuf);
    if (!checkErr(err, "clSetKernelArg main")) return;

    size_t local[2]  = { 16, 16 };
    size_t global[2] = {
        ((size_t)W + local[0] - 1) / local[0] * local[0],
        ((size_t)H + local[1] - 1) / local[1] * local[1]
    };
    clEnqueueNDRangeKernel(cmdQ, kc->main_kernel, 2, nullptr, global, local, 0, nullptr, nullptr);
}

extern "C" void RunDomeLensFisheyeBloomHKernel(
    void* p_CmdQ, int W, int H, float radius,
    const float* highlight_in, float* h_out)
{
    cl_command_queue cmdQ = static_cast<cl_command_queue>(p_CmdQ);
    KernelCache* kc = getOrBuildKernelCache(cmdQ);
    if (!kc) return;

    cl_mem inBuf  = (cl_mem)highlight_in;
    cl_mem outBuf = (cl_mem)h_out;

    cl_int err = 0;
    int argIdx = 0;
    err |= clSetKernelArg(kc->bloom_h_kernel, argIdx++, sizeof(int),    &W);
    err |= clSetKernelArg(kc->bloom_h_kernel, argIdx++, sizeof(int),    &H);
    err |= clSetKernelArg(kc->bloom_h_kernel, argIdx++, sizeof(float),  &radius);
    err |= clSetKernelArg(kc->bloom_h_kernel, argIdx++, sizeof(cl_mem), &inBuf);
    err |= clSetKernelArg(kc->bloom_h_kernel, argIdx++, sizeof(cl_mem), &outBuf);
    if (!checkErr(err, "clSetKernelArg bloom_h")) return;

    size_t local[2]  = { 16, 16 };
    size_t global[2] = {
        ((size_t)W + local[0] - 1) / local[0] * local[0],
        ((size_t)H + local[1] - 1) / local[1] * local[1]
    };
    clEnqueueNDRangeKernel(cmdQ, kc->bloom_h_kernel, 2, nullptr, global, local, 0, nullptr, nullptr);
}

extern "C" void RunDomeLensFisheyeBloomVKernel(
    void* p_CmdQ, int W, int H, float radius,
    const float* bloom_h_in, const float* main_in, float* bloomed_out)
{
    cl_command_queue cmdQ = static_cast<cl_command_queue>(p_CmdQ);
    KernelCache* kc = getOrBuildKernelCache(cmdQ);
    if (!kc) return;

    cl_mem bhBuf   = (cl_mem)bloom_h_in;
    cl_mem mainBuf = (cl_mem)main_in;
    cl_mem outBuf  = (cl_mem)bloomed_out;

    cl_int err = 0;
    int argIdx = 0;
    err |= clSetKernelArg(kc->bloom_v_kernel, argIdx++, sizeof(int),    &W);
    err |= clSetKernelArg(kc->bloom_v_kernel, argIdx++, sizeof(int),    &H);
    err |= clSetKernelArg(kc->bloom_v_kernel, argIdx++, sizeof(float),  &radius);
    err |= clSetKernelArg(kc->bloom_v_kernel, argIdx++, sizeof(cl_mem), &bhBuf);
    err |= clSetKernelArg(kc->bloom_v_kernel, argIdx++, sizeof(cl_mem), &mainBuf);
    err |= clSetKernelArg(kc->bloom_v_kernel, argIdx++, sizeof(cl_mem), &outBuf);
    if (!checkErr(err, "clSetKernelArg bloom_v")) return;

    size_t local[2]  = { 16, 16 };
    size_t global[2] = {
        ((size_t)W + local[0] - 1) / local[0] * local[0],
        ((size_t)H + local[1] - 1) / local[1] * local[1]
    };
    clEnqueueNDRangeKernel(cmdQ, kc->bloom_v_kernel, 2, nullptr, global, local, 0, nullptr, nullptr);
}
```

The old `RunDomeLensFisheyeOpenCLKernel` is removed entirely (replaced by the 3 above).

- [ ] **Step 4.5: Update DomeLensFisheye.cpp — extern decls + processImagesCUDA/OpenCL with 3-pass dispatch + buffer management**

In `DomeLensFisheye.cpp`, at the top, REPLACE the existing 2 extern declarations (RunDomeLensFisheyeCudaKernel + RunDomeLensFisheyeOpenCLKernel) with 6 new ones:
```cpp
// CUDA
extern "C" void RunDomeLensFisheyeMainKernel(
    void* p_Stream, int W, int H,
    float fov, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur, float edgeHighlight, float bloomThreshold,
    int samplingMode, int superSample,
    const float* input, float* output, float* highlight_out);

extern "C" void RunDomeLensFisheyeBloomHKernel(
    void* p_Stream, int W, int H, float radius,
    const float* highlight_in, float* h_out);

extern "C" void RunDomeLensFisheyeBloomVKernel(
    void* p_Stream, int W, int H, float radius,
    const float* bloom_h_in, const float* main_in, float* bloomed_out);

// OpenCL (same names, different translation unit — link-time these resolve correctly because of name mangling rules)
```

Wait — both CUDA and OpenCL have functions with the same name `RunDomeLensFisheyeMainKernel`. C linkage means linker conflict.

**Fix**: rename the OpenCL versions to `RunDomeLensFisheyeMainKernel_CL`, `RunDomeLensFisheyeBloomHKernel_CL`, `RunDomeLensFisheyeBloomVKernel_CL`. Revisit Step 4.4 — go back to that step and append `_CL` to the 3 OpenCL Run wrapper names. Then in this step, declare both versions:

```cpp
// CUDA backend
extern "C" void RunDomeLensFisheyeMainKernel(
    void* p_Stream, int W, int H,
    float fov, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur, float edgeHighlight, float bloomThreshold,
    int samplingMode, int superSample,
    const float* input, float* output, float* highlight_out);

extern "C" void RunDomeLensFisheyeBloomHKernel(
    void* p_Stream, int W, int H, float radius,
    const float* highlight_in, float* h_out);

extern "C" void RunDomeLensFisheyeBloomVKernel(
    void* p_Stream, int W, int H, float radius,
    const float* bloom_h_in, const float* main_in, float* bloomed_out);

// OpenCL backend
extern "C" void RunDomeLensFisheyeMainKernel_CL(
    void* p_CmdQ, int W, int H,
    float fov, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur, float edgeHighlight, float bloomThreshold,
    int samplingMode, int superSample,
    const float* input, float* output, float* highlight_out);

extern "C" void RunDomeLensFisheyeBloomHKernel_CL(
    void* p_CmdQ, int W, int H, float radius,
    const float* highlight_in, float* h_out);

extern "C" void RunDomeLensFisheyeBloomVKernel_CL(
    void* p_CmdQ, int W, int H, float radius,
    const float* bloom_h_in, const float* main_in, float* bloomed_out);
```

(**Important**: go back to Step 4.4 and rename the 3 OpenCL `extern "C"` definitions to also have `_CL` suffix to match.)

Now rewrite `processImagesCUDA`:
```cpp
void DomeLensFisheyeProcessor::processImagesCUDA()
{
    OfxRectI bounds = _srcImg->getBounds();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;
    const size_t totalPixels = (size_t)W * (size_t)H;

    const float* in  = static_cast<const float*>(_srcImg->getPixelData());
    float*       out = static_cast<float*>(_dstImg->getPixelData());

    if (_ehl <= 0.0f) {
        // Highlight off: skip bloom passes, run main kernel directly into dst.
        // We still need a dummy highlight buffer for the main kernel signature.
        float* hl_dummy = nullptr;
        cudaMalloc((void**)&hl_dummy, totalPixels * sizeof(float));
        RunDomeLensFisheyeMainKernel(
            _pCudaStream, W, H,
            _fov, _vrad, _ew, _es, _er, _ed,
            _eblur, _ehl, _bthresh,
            _samplingMode, _superSample,
            in, out, hl_dummy);
        cudaFree(hl_dummy);
        return;
    }

    // Allocate intermediate buffers.
    float* main_buf  = nullptr;
    float* hl_buf    = nullptr;
    float* bloom_h   = nullptr;
    cudaMalloc((void**)&main_buf, totalPixels * 4 * sizeof(float));
    cudaMalloc((void**)&hl_buf,   totalPixels     * sizeof(float));
    cudaMalloc((void**)&bloom_h,  totalPixels     * sizeof(float));

    // Pass 1: main kernel writes main_buf + hl_buf.
    RunDomeLensFisheyeMainKernel(
        _pCudaStream, W, H,
        _fov, _vrad, _ew, _es, _er, _ed,
        _eblur, _ehl, _bthresh,
        _samplingMode, _superSample,
        in, main_buf, hl_buf);

    // Bloom radius: edgeHighlight 0-2 -> radius 4-30 px.
    float bloomRadius = _ehl * 15.0f;
    if (bloomRadius < 4.0f) bloomRadius = 4.0f;
    if (bloomRadius > 30.0f) bloomRadius = 30.0f;

    // Pass 2: bloom H on hl_buf -> bloom_h.
    RunDomeLensFisheyeBloomHKernel(_pCudaStream, W, H, bloomRadius, hl_buf, bloom_h);

    // Pass 3: bloom V + composite -> out.
    RunDomeLensFisheyeBloomVKernel(_pCudaStream, W, H, bloomRadius, bloom_h, main_buf, out);

    cudaFree(main_buf);
    cudaFree(hl_buf);
    cudaFree(bloom_h);
}
```

Same shape for OpenCL — use `_CL` variants and `clCreateBuffer`/`clReleaseMemObject`:
```cpp
void DomeLensFisheyeProcessor::processImagesOpenCL()
{
    OfxRectI bounds = _srcImg->getBounds();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;
    const size_t totalPixels = (size_t)W * (size_t)H;

    const float* in  = static_cast<const float*>(_srcImg->getPixelData());
    float*       out = static_cast<float*>(_dstImg->getPixelData());

    cl_command_queue cmdQ = static_cast<cl_command_queue>(_pOpenCLCmdQ);
    cl_context ctx = nullptr;
    clGetCommandQueueInfo(cmdQ, CL_QUEUE_CONTEXT, sizeof(ctx), &ctx, nullptr);

    if (_ehl <= 0.0f) {
        cl_mem hl_dummy = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalPixels * sizeof(float), nullptr, nullptr);
        RunDomeLensFisheyeMainKernel_CL(
            _pOpenCLCmdQ, W, H,
            _fov, _vrad, _ew, _es, _er, _ed,
            _eblur, _ehl, _bthresh,
            _samplingMode, _superSample,
            in, out, (float*)hl_dummy);
        clReleaseMemObject(hl_dummy);
        return;
    }

    cl_mem main_buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalPixels * 4 * sizeof(float), nullptr, nullptr);
    cl_mem hl_buf   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalPixels     * sizeof(float), nullptr, nullptr);
    cl_mem bloom_h  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalPixels     * sizeof(float), nullptr, nullptr);

    RunDomeLensFisheyeMainKernel_CL(
        _pOpenCLCmdQ, W, H,
        _fov, _vrad, _ew, _es, _er, _ed,
        _eblur, _ehl, _bthresh,
        _samplingMode, _superSample,
        in, (float*)main_buf, (float*)hl_buf);

    float bloomRadius = _ehl * 15.0f;
    if (bloomRadius < 4.0f) bloomRadius = 4.0f;
    if (bloomRadius > 30.0f) bloomRadius = 30.0f;

    RunDomeLensFisheyeBloomHKernel_CL(_pOpenCLCmdQ, W, H, bloomRadius, (float*)hl_buf, (float*)bloom_h);
    RunDomeLensFisheyeBloomVKernel_CL(_pOpenCLCmdQ, W, H, bloomRadius, (float*)bloom_h, (float*)main_buf, out);

    clReleaseMemObject(main_buf);
    clReleaseMemObject(hl_buf);
    clReleaseMemObject(bloom_h);
}
```

Add include for OpenCL header at the top of `DomeLensFisheye.cpp` if not already:
```cpp
#include <CL/cl.h>
```

- [ ] **Step 4.6: Update CPU `multiThreadProcessImages` — extract helper, 3-pass mirror**

This step is the most intricate CPU change. The existing per-pixel main loop becomes its own helper. After it, do bloom_h + bloom_v sequentially.

Replace the body of `multiThreadProcessImages` with:
```cpp
void DomeLensFisheyeProcessor::multiThreadProcessImages(OfxRectI p_ProcWindow)
{
    OfxRectI bounds = _srcImg->getBounds();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;
    const float s1 = fmaxf((float)W / (float)H, 1.0f);
    const float s2 = fmaxf((float)H / (float)W, 1.0f);

    const float* src = static_cast<const float*>(_srcImg->getPixelData());

    // If no bloom: write directly into _dstImg within procWindow.
    if (_ehl <= 0.0f) {
        cpuMainPass(p_ProcWindow, W, H, s1, s2, src, nullptr, false);
        return;
    }

    // Otherwise: allocate full-frame buffers, run all 3 passes for the procWindow rows only.
    // Note: bloom Gaussian touches neighbour rows, so we run main+bloom over the full frame here
    // (this is a CPU correctness simplification; we accept the duplicate work across threads).
    std::vector<float> main_buf((size_t)W * H * 4, 0.0f);
    std::vector<float> hl_buf((size_t)W * H, 0.0f);
    std::vector<float> bloom_h_buf((size_t)W * H, 0.0f);

    // Pass 1 (full frame)
    OfxRectI fullWin = bounds;
    cpuMainPass(fullWin, W, H, s1, s2, src, hl_buf.data(), true, main_buf.data());

    // Pass 2-3 (bloom)
    float bloomRadius = _ehl * 15.0f;
    if (bloomRadius < 4.0f) bloomRadius = 4.0f;
    if (bloomRadius > 30.0f) bloomRadius = 30.0f;
    cpuBloomH(W, H, bloomRadius, hl_buf.data(), bloom_h_buf.data());
    cpuBloomVComposite(p_ProcWindow, W, H, bloomRadius, bloom_h_buf.data(), main_buf.data());
}
```

This calls 3 new private helpers. Add them as new methods on the Processor class — first add to the class declaration:
```cpp
private:
    void cpuMainPass(OfxRectI win, int W, int H, float s1, float s2,
                     const float* src, float* hl_out, bool write_main, float* main_out = nullptr);
    void cpuBloomH(int W, int H, float radius, const float* hl_in, float* h_out);
    void cpuBloomVComposite(OfxRectI win, int W, int H, float radius,
                            const float* bloom_h_in, const float* main_in);
```

Then define them OUTSIDE the class body. Define `cpuMainPass` by EXTRACTING the existing per-pixel logic from `multiThreadProcessImages`. The signature swap is:
- If `hl_out == nullptr`, write final result into `_dstImg` (no bloom path)
- If `hl_out != nullptr`, write main into `main_out` and highlights into `hl_out`

```cpp
void DomeLensFisheyeProcessor::cpuMainPass(OfxRectI win, int W, int H, float s1, float s2,
                                           const float* src, float* hl_out, bool write_main, float* main_out)
{
    const int jitterN = (_superSample == 0) ? 1 : (_superSample == 1 ? 2 : 4);
    const float jStep = 1.0f / (float)jitterN;
    const float jHalf = jStep * 0.5f;

    for (int y = win.y1; y < win.y2; ++y) {
        if (_effect.abort()) break;

        float* dstRow = (write_main) ? (main_out + (size_t)y * W * 4 + (size_t)win.x1 * 4)
                                     : static_cast<float*>(_dstImg->getPixelAddress(win.x1, y));

        for (int x = win.x1; x < win.x2; ++x) {
            float R = 0, G = 0, B = 0, A = 0;
            int samples = 0;
            float radial_center = 0.0f;
            float lastBandT = 0.0f;

            for (int jy = 0; jy < jitterN; ++jy) {
                float subY = (float)y + jHalf + (float)jy * jStep;
                float v = subY / (float)H;

                for (int jx = 0; jx < jitterN; ++jx) {
                    float subX = (float)x + jHalf + (float)jx * jStep;
                    float u = subX / (float)W;

                    float radial = compute_radial(u, v, s1, s2, _vrad);
                    if (jy == 0 && jx == 0) radial_center = radial;
                    float theta  = compute_theta(u, v);

                    float projR = fisheye_project(radial, _fov);
                    float bandT = compute_band_gate(radial, _ew);
                    lastBandT = bandT;
                    float refrR = projR + bandT * _er * 0.05f;

                    float rOff = -bandT * _ed * 0.01f;
                    float bOff = +bandT * _ed * 0.01f;

                    float cosT = cosf(theta), sinT = sinf(theta);
                    float sxR = (0.5f + (refrR + rOff) * 0.495f * cosT / (2.0f * s1)) * (float)W;
                    float syR = (0.5f + (refrR + rOff) * 0.495f * sinT / (2.0f * s2)) * (float)H;
                    float sxG = (0.5f + refrR          * 0.495f * cosT / (2.0f * s1)) * (float)W;
                    float syG = (0.5f + refrR          * 0.495f * sinT / (2.0f * s2)) * (float)H;
                    float sxB = (0.5f + (refrR + bOff) * 0.495f * cosT / (2.0f * s1)) * (float)W;
                    float syB = (0.5f + (refrR + bOff) * 0.495f * sinT / (2.0f * s2)) * (float)H;

                    float r = sample_channel(src, W, H, sxR, syR, 0, _samplingMode);
                    float g = sample_channel(src, W, H, sxG, syG, 1, _samplingMode);
                    float b = sample_channel(src, W, H, sxB, syB, 2, _samplingMode);

                    if (bandT > 0.0f && _eblur > 0.0f) {
                        float dx = _eblur * bandT * 2.0f;
                        float rSum = 0.f, gSum = 0.f, bSum = 0.f;
                        for (int oy = -1; oy <= 1; ++oy) {
                            float ofy = (float)oy * dx;
                            for (int ox = -1; ox <= 1; ++ox) {
                                float ofx = (float)ox * dx;
                                rSum += sample_channel(src, W, H, sxR + ofx, syR + ofy, 0, _samplingMode);
                                gSum += sample_channel(src, W, H, sxG + ofx, syG + ofy, 1, _samplingMode);
                                bSum += sample_channel(src, W, H, sxB + ofx, syB + ofy, 2, _samplingMode);
                            }
                        }
                        float invCount = 1.0f / 9.0f;
                        r = r * (1.0f - bandT) + rSum * invCount * bandT;
                        g = g * (1.0f - bandT) + gSum * invCount * bandT;
                        b = b * (1.0f - bandT) + bSum * invCount * bandT;
                    }

                    float a = soft_alpha(radial, _es);
                    R += r; G += g; B += b; A += a;
                    ++samples;
                }
            }

            float inv = (samples > 0) ? 1.0f / (float)samples : 0.0f;
            R *= inv; G *= inv; B *= inv; A *= inv;

            // Pre-mult RGBA output
            dstRow[0] = R * A;
            dstRow[1] = G * A;
            dstRow[2] = B * A;
            dstRow[3] = A;
            dstRow += 4;

            // Highlight extraction (only if requested)
            if (hl_out != nullptr) {
                float luma = 0.299f * R + 0.587f * G + 0.114f * B;
                float soft = bloom_threshold_softknee(luma, _bthresh, 0.5f);
                float edgeMask = compute_band_gate(radial_center, _ew);
                float hl = soft * edgeMask * edgeMask * _ehl;
                hl_out[(size_t)y * W + x] = hl;
            }
            (void)lastBandT;  // silence unused if compiler whines
        }
    }
}

void DomeLensFisheyeProcessor::cpuBloomH(int W, int H, float radius, const float* hl_in, float* h_out)
{
    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float sum = 0.0f, wsum = 0.0f;
            for (int i = -R; i <= R; ++i) {
                int xx = x + i;
                if (xx < 0 || xx >= W) continue;
                float w = gaussian_weight((float)i, sigma);
                sum  += hl_in[(size_t)y * W + xx] * w;
                wsum += w;
            }
            h_out[(size_t)y * W + x] = (wsum > 1e-6f) ? sum / wsum : 0.0f;
        }
    }
}

void DomeLensFisheyeProcessor::cpuBloomVComposite(OfxRectI win, int W, int H, float radius,
                                                  const float* bloom_h_in, const float* main_in)
{
    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    for (int y = win.y1; y < win.y2; ++y) {
        if (_effect.abort()) break;
        float* dstRow = static_cast<float*>(_dstImg->getPixelAddress(win.x1, y));
        for (int x = win.x1; x < win.x2; ++x) {
            float sum = 0.0f, wsum = 0.0f;
            for (int j = -R; j <= R; ++j) {
                int yy = y + j;
                if (yy < 0 || yy >= H) continue;
                float w = gaussian_weight((float)j, sigma);
                sum  += bloom_h_in[(size_t)yy * W + x] * w;
                wsum += w;
            }
            float bloom_v = (wsum > 1e-6f) ? sum / wsum : 0.0f;

            size_t idx = ((size_t)y * W + x) * 4;
            dstRow[0] = main_in[idx + 0] + bloom_v;
            dstRow[1] = main_in[idx + 1] + bloom_v;
            dstRow[2] = main_in[idx + 2] + bloom_v;
            dstRow[3] = main_in[idx + 3];
            dstRow += 4;
        }
    }
}
```

- [ ] **Step 4.7: Build**

```powershell
& $msbuild 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLensFisheye.sln' /p:Configuration=Release /p:Platform=x64 /m
```
Expected: 0 errors.

Common issues:
- Linker error "unresolved external `RunDomeLensFisheyeOpenCLKernel`" — old extern decl not removed. Check the top of DomeLensFisheye.cpp for stale declarations.
- "duplicate definition `RunDomeLensFisheyeMainKernel`" — CUDA and OpenCL wrappers both have same name. Apply the `_CL` suffix per Step 4.5.

- [ ] **Step 4.8: Commit**

```powershell
cd 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX'
git add src/DomeLensFisheye.cpp src/kernels/CudaKernel.cu src/kernels/OpenCLKernel.cpp
git commit -m "$(@'
feat: Edge Highlight bloom (3-pass pipeline, all 3 backends)

Adds the bloom highlight effect. Main kernel now also writes a
single-channel highlight buffer: luma above soft-knee threshold,
weighted by edgeMask^2 and edgeHighlight. Two new GPU kernels do
separable Gaussian H + V on the highlight buffer; bloom V also
composites the bloomed luma additively back into the main RGBA
to produce the final output.

Bloom radius is auto-derived from edgeHighlight in [0, 2]:
radius = clamp(edgeHighlight * 15, 4, 30) pixels. Soft knee on the
threshold avoids the frame-to-frame flicker that hard step would
produce for luma values near threshold.

Intermediate buffers (3 per render: main, highlight, bloom_h) are
allocated via cudaMalloc / clCreateBuffer / std::vector for the
3 backends; we follow the Gyroflow pattern and avoid OFX::ImageMemory.

OpenCL wrappers get a _CL suffix to avoid C-linkage conflict with
the CUDA wrappers (both use extern "C").

CPU path extracts cpuMainPass / cpuBloomH / cpuBloomVComposite
helpers; runs over the full frame for main+bloom_h (Gaussian needs
neighbours), and respects the procWindow only for the final
bloom_v composite write. Slow on 4K but correct.

edgeHighlight=0 fast path: skips bloom passes, runs main kernel
directly into dst (allocating only a dummy highlight buffer to
satisfy the kernel signature).

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
'@)"
git log --oneline | head -3
```

---

## Task 5: Spread impl (Edge Spread + Spread Radius) — spread H/V + final composite

**Files:**
- Modify: `src/kernels/CudaKernel.cu` (add 2 new kernels)
- Modify: `src/kernels/OpenCLKernel.cpp` (add 2 new kernels in source string + 2 wrappers, extend cache to 5 slots)
- Modify: `src/DomeLensFisheye.cpp` (extend processImagesCUDA/OpenCL/multiThread to 5-pass; rename CPU helpers)

Pattern is identical to Task 4 but operates on 4-channel main_buf (after bloom) instead of single-channel highlight, and the final composite blends outside-sphere pixels by `edgeSpread`.

- [ ] **Step 5.1: Add CUDA spread H + V kernels**

In `CudaKernel.cu`, AFTER `RunDomeLensFisheyeBloomVKernel`, append:
```cuda
__global__ void DomeLensFisheyeSpreadHKernel(
    int W, int H, float radius,
    const float* bloomed_in, float* spread_h_out)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f, sumA = 0.0f, wsum = 0.0f;
    for (int i = -R; i <= R; ++i) {
        int xx = x + i;
        if (xx < 0 || xx >= W) continue;
        float w = gaussian_weight((float)i, sigma);
        int idx = (y * W + xx) * 4;
        sumR += bloomed_in[idx + 0] * w;
        sumG += bloomed_in[idx + 1] * w;
        sumB += bloomed_in[idx + 2] * w;
        sumA += bloomed_in[idx + 3] * w;
        wsum += w;
    }
    float invW = (wsum > 1e-6f) ? 1.0f / wsum : 0.0f;
    int oIdx = (y * W + x) * 4;
    spread_h_out[oIdx + 0] = sumR * invW;
    spread_h_out[oIdx + 1] = sumG * invW;
    spread_h_out[oIdx + 2] = sumB * invW;
    spread_h_out[oIdx + 3] = sumA * invW;
}

extern "C" void RunDomeLensFisheyeSpreadHKernel(
    void* p_Stream, int W, int H, float radius,
    const float* bloomed_in, float* spread_h_out)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    DomeLensFisheyeSpreadHKernel<<<blocks, threads, 0, stream>>>(
        W, H, radius, bloomed_in, spread_h_out);
}

__global__ void DomeLensFisheyeSpreadVKernel(
    int W, int H, float radius, float vrad, float edgeSpread,
    const float* spread_h_in, const float* bloomed_in, float* dst_out)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f, sumA = 0.0f, wsum = 0.0f;
    for (int j = -R; j <= R; ++j) {
        int yy = y + j;
        if (yy < 0 || yy >= H) continue;
        float w = gaussian_weight((float)j, sigma);
        int idx = (yy * W + x) * 4;
        sumR += spread_h_in[idx + 0] * w;
        sumG += spread_h_in[idx + 1] * w;
        sumB += spread_h_in[idx + 2] * w;
        sumA += spread_h_in[idx + 3] * w;
        wsum += w;
    }
    float invW = (wsum > 1e-6f) ? 1.0f / wsum : 0.0f;
    float spR = sumR * invW;
    float spG = sumG * invW;
    float spB = sumB * invW;
    float spA = sumA * invW;

    // Re-derive sphere alpha for outer-mask composite.
    float s1 = fmaxf((float)W / (float)H, 1.0f);
    float s2 = fmaxf((float)H / (float)W, 1.0f);
    float u = ((float)x + 0.5f) / (float)W;
    float v = ((float)y + 0.5f) / (float)H;
    float radial = compute_radial(u, v, s1, s2, vrad);
    float outerMask = (radial >= 1.0f) ? 1.0f : 0.0f;
    float t = outerMask * edgeSpread;

    int idx = (y * W + x) * 4;
    dst_out[idx + 0] = bloomed_in[idx + 0] * (1.0f - t) + spR * t;
    dst_out[idx + 1] = bloomed_in[idx + 1] * (1.0f - t) + spG * t;
    dst_out[idx + 2] = bloomed_in[idx + 2] * (1.0f - t) + spB * t;
    dst_out[idx + 3] = bloomed_in[idx + 3] * (1.0f - t) + spA * t;
}

extern "C" void RunDomeLensFisheyeSpreadVKernel(
    void* p_Stream, int W, int H, float radius, float vrad, float edgeSpread,
    const float* spread_h_in, const float* bloomed_in, float* dst_out)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    DomeLensFisheyeSpreadVKernel<<<blocks, threads, 0, stream>>>(
        W, H, radius, vrad, edgeSpread, spread_h_in, bloomed_in, dst_out);
}
```

- [ ] **Step 5.2: Add OpenCL spread H + V kernels in source string**

In `OpenCLKernel.cpp`, AFTER the existing `__kernel void DomeLensFisheyeBloomVKernel` definition in the source string, append:
```c
__kernel void DomeLensFisheyeSpreadHKernel(
    int W, int H, float radius,
    __global const float* bloomed_in, __global float* spread_h_out)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= W || y >= H) return;

    int R = (int)ceil(radius);
    float sigma = radius / 3.0f;
    float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f, sumA = 0.0f, wsum = 0.0f;
    for (int i = -R; i <= R; ++i) {
        int xx = x + i;
        if (xx < 0 || xx >= W) continue;
        float w = gaussian_weight((float)i, sigma);
        int idx = (y * W + xx) * 4;
        sumR += bloomed_in[idx + 0] * w;
        sumG += bloomed_in[idx + 1] * w;
        sumB += bloomed_in[idx + 2] * w;
        sumA += bloomed_in[idx + 3] * w;
        wsum += w;
    }
    float invW = (wsum > 1e-6f) ? 1.0f / wsum : 0.0f;
    int oIdx = (y * W + x) * 4;
    spread_h_out[oIdx + 0] = sumR * invW;
    spread_h_out[oIdx + 1] = sumG * invW;
    spread_h_out[oIdx + 2] = sumB * invW;
    spread_h_out[oIdx + 3] = sumA * invW;
}

__kernel void DomeLensFisheyeSpreadVKernel(
    int W, int H, float radius, float vrad, float edgeSpread,
    __global const float* spread_h_in,
    __global const float* bloomed_in,
    __global float* dst_out)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= W || y >= H) return;

    int R = (int)ceil(radius);
    float sigma = radius / 3.0f;
    float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f, sumA = 0.0f, wsum = 0.0f;
    for (int j = -R; j <= R; ++j) {
        int yy = y + j;
        if (yy < 0 || yy >= H) continue;
        float w = gaussian_weight((float)j, sigma);
        int idx = (yy * W + x) * 4;
        sumR += spread_h_in[idx + 0] * w;
        sumG += spread_h_in[idx + 1] * w;
        sumB += spread_h_in[idx + 2] * w;
        sumA += spread_h_in[idx + 3] * w;
        wsum += w;
    }
    float invW = (wsum > 1e-6f) ? 1.0f / wsum : 0.0f;
    float spR = sumR * invW;
    float spG = sumG * invW;
    float spB = sumB * invW;
    float spA = sumA * invW;

    float s1 = max((float)W / (float)H, 1.0f);
    float s2 = max((float)H / (float)W, 1.0f);
    float u = ((float)x + 0.5f) / (float)W;
    float v = ((float)y + 0.5f) / (float)H;
    float radial = compute_radial(u, v, s1, s2, vrad);
    float outerMask = (radial >= 1.0f) ? 1.0f : 0.0f;
    float t = outerMask * edgeSpread;

    int idx = (y * W + x) * 4;
    dst_out[idx + 0] = bloomed_in[idx + 0] * (1.0f - t) + spR * t;
    dst_out[idx + 1] = bloomed_in[idx + 1] * (1.0f - t) + spG * t;
    dst_out[idx + 2] = bloomed_in[idx + 2] * (1.0f - t) + spB * t;
    dst_out[idx + 3] = bloomed_in[idx + 3] * (1.0f - t) + spA * t;
}
```

Extend `KernelCache` to 5 slots:
```cpp
    struct KernelCache {
        cl_program program;
        cl_kernel  main_kernel;
        cl_kernel  bloom_h_kernel;
        cl_kernel  bloom_v_kernel;
        cl_kernel  spread_h_kernel;
        cl_kernel  spread_v_kernel;
    };
```

In `getOrBuildKernelCache`, after the existing `clCreateKernel` calls, add:
```cpp
    cl_kernel sh_k = clCreateKernel(prog, "DomeLensFisheyeSpreadHKernel", &err);
    if (!checkErr(err, "clCreateKernel spread_h")) return nullptr;
    cl_kernel sv_k = clCreateKernel(prog, "DomeLensFisheyeSpreadVKernel", &err);
    if (!checkErr(err, "clCreateKernel spread_v")) return nullptr;
```
And update the `KernelCache kc { ... }` init to include them:
```cpp
    KernelCache kc { prog, main_k, bh_k, bv_k, sh_k, sv_k };
```

Add 2 new `extern "C"` wrappers (with `_CL` suffix):
```cpp
extern "C" void RunDomeLensFisheyeSpreadHKernel_CL(
    void* p_CmdQ, int W, int H, float radius,
    const float* bloomed_in, float* spread_h_out)
{
    cl_command_queue cmdQ = static_cast<cl_command_queue>(p_CmdQ);
    KernelCache* kc = getOrBuildKernelCache(cmdQ);
    if (!kc) return;

    cl_mem inBuf  = (cl_mem)bloomed_in;
    cl_mem outBuf = (cl_mem)spread_h_out;

    cl_int err = 0;
    int argIdx = 0;
    err |= clSetKernelArg(kc->spread_h_kernel, argIdx++, sizeof(int),    &W);
    err |= clSetKernelArg(kc->spread_h_kernel, argIdx++, sizeof(int),    &H);
    err |= clSetKernelArg(kc->spread_h_kernel, argIdx++, sizeof(float),  &radius);
    err |= clSetKernelArg(kc->spread_h_kernel, argIdx++, sizeof(cl_mem), &inBuf);
    err |= clSetKernelArg(kc->spread_h_kernel, argIdx++, sizeof(cl_mem), &outBuf);
    if (!checkErr(err, "clSetKernelArg spread_h")) return;

    size_t local[2]  = { 16, 16 };
    size_t global[2] = {
        ((size_t)W + local[0] - 1) / local[0] * local[0],
        ((size_t)H + local[1] - 1) / local[1] * local[1]
    };
    clEnqueueNDRangeKernel(cmdQ, kc->spread_h_kernel, 2, nullptr, global, local, 0, nullptr, nullptr);
}

extern "C" void RunDomeLensFisheyeSpreadVKernel_CL(
    void* p_CmdQ, int W, int H, float radius, float vrad, float edgeSpread,
    const float* spread_h_in, const float* bloomed_in, float* dst_out)
{
    cl_command_queue cmdQ = static_cast<cl_command_queue>(p_CmdQ);
    KernelCache* kc = getOrBuildKernelCache(cmdQ);
    if (!kc) return;

    cl_mem shBuf  = (cl_mem)spread_h_in;
    cl_mem bBuf   = (cl_mem)bloomed_in;
    cl_mem outBuf = (cl_mem)dst_out;

    cl_int err = 0;
    int argIdx = 0;
    err |= clSetKernelArg(kc->spread_v_kernel, argIdx++, sizeof(int),    &W);
    err |= clSetKernelArg(kc->spread_v_kernel, argIdx++, sizeof(int),    &H);
    err |= clSetKernelArg(kc->spread_v_kernel, argIdx++, sizeof(float),  &radius);
    err |= clSetKernelArg(kc->spread_v_kernel, argIdx++, sizeof(float),  &vrad);
    err |= clSetKernelArg(kc->spread_v_kernel, argIdx++, sizeof(float),  &edgeSpread);
    err |= clSetKernelArg(kc->spread_v_kernel, argIdx++, sizeof(cl_mem), &shBuf);
    err |= clSetKernelArg(kc->spread_v_kernel, argIdx++, sizeof(cl_mem), &bBuf);
    err |= clSetKernelArg(kc->spread_v_kernel, argIdx++, sizeof(cl_mem), &outBuf);
    if (!checkErr(err, "clSetKernelArg spread_v")) return;

    size_t local[2]  = { 16, 16 };
    size_t global[2] = {
        ((size_t)W + local[0] - 1) / local[0] * local[0],
        ((size_t)H + local[1] - 1) / local[1] * local[1]
    };
    clEnqueueNDRangeKernel(cmdQ, kc->spread_v_kernel, 2, nullptr, global, local, 0, nullptr, nullptr);
}
```

- [ ] **Step 5.3: Extend extern "C" decls + processImagesCUDA/OpenCL dispatch to 5 passes**

In `DomeLensFisheye.cpp`, at the top after the existing extern declarations, append:
```cpp
// Spread kernels (CUDA)
extern "C" void RunDomeLensFisheyeSpreadHKernel(
    void* p_Stream, int W, int H, float radius,
    const float* bloomed_in, float* spread_h_out);

extern "C" void RunDomeLensFisheyeSpreadVKernel(
    void* p_Stream, int W, int H, float radius, float vrad, float edgeSpread,
    const float* spread_h_in, const float* bloomed_in, float* dst_out);

// Spread kernels (OpenCL)
extern "C" void RunDomeLensFisheyeSpreadHKernel_CL(
    void* p_CmdQ, int W, int H, float radius,
    const float* bloomed_in, float* spread_h_out);

extern "C" void RunDomeLensFisheyeSpreadVKernel_CL(
    void* p_CmdQ, int W, int H, float radius, float vrad, float edgeSpread,
    const float* spread_h_in, const float* bloomed_in, float* dst_out);
```

Modify `processImagesCUDA` to add spread passes BEFORE the final write to `out`. Replace the existing function body with:
```cpp
void DomeLensFisheyeProcessor::processImagesCUDA()
{
    OfxRectI bounds = _srcImg->getBounds();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;
    const size_t totalPixels = (size_t)W * (size_t)H;

    const float* in  = static_cast<const float*>(_srcImg->getPixelData());
    float*       out = static_cast<float*>(_dstImg->getPixelData());

    bool needSpread = (_espread > 0.0f && _sradius > 0.0f);
    bool needBloom  = (_ehl > 0.0f);

    if (!needBloom && !needSpread) {
        // Pure v1.0-style fast path; allocate dummy highlight buffer to satisfy main kernel sig.
        float* hl_dummy = nullptr;
        cudaMalloc((void**)&hl_dummy, totalPixels * sizeof(float));
        RunDomeLensFisheyeMainKernel(
            _pCudaStream, W, H,
            _fov, _vrad, _ew, _es, _er, _ed,
            _eblur, _ehl, _bthresh,
            _samplingMode, _superSample,
            in, out, hl_dummy);
        cudaFree(hl_dummy);
        return;
    }

    // Allocate intermediates.
    float* main_buf  = nullptr;
    float* hl_buf    = nullptr;
    float* bloom_h   = nullptr;
    float* bloomed   = nullptr;  // only if spread is on
    float* spread_h  = nullptr;  // only if spread is on
    cudaMalloc((void**)&main_buf, totalPixels * 4 * sizeof(float));
    cudaMalloc((void**)&hl_buf,   totalPixels     * sizeof(float));
    cudaMalloc((void**)&bloom_h,  totalPixels     * sizeof(float));
    if (needSpread) {
        cudaMalloc((void**)&bloomed,  totalPixels * 4 * sizeof(float));
        cudaMalloc((void**)&spread_h, totalPixels * 4 * sizeof(float));
    }

    // Pass 1: main kernel.
    RunDomeLensFisheyeMainKernel(
        _pCudaStream, W, H,
        _fov, _vrad, _ew, _es, _er, _ed,
        _eblur, _ehl, _bthresh,
        _samplingMode, _superSample,
        in, main_buf, hl_buf);

    // Bloom radius.
    float bloomRadius = _ehl * 15.0f;
    if (bloomRadius < 4.0f) bloomRadius = 4.0f;
    if (bloomRadius > 30.0f) bloomRadius = 30.0f;

    // Pass 2: bloom H.
    RunDomeLensFisheyeBloomHKernel(_pCudaStream, W, H, bloomRadius, hl_buf, bloom_h);

    if (!needSpread) {
        // Bloom V composites directly into dst.
        RunDomeLensFisheyeBloomVKernel(_pCudaStream, W, H, bloomRadius, bloom_h, main_buf, out);
    } else {
        // Bloom V composites into bloomed_buf, then spread passes write to dst.
        RunDomeLensFisheyeBloomVKernel(_pCudaStream, W, H, bloomRadius, bloom_h, main_buf, bloomed);
        RunDomeLensFisheyeSpreadHKernel(_pCudaStream, W, H, _sradius, bloomed, spread_h);
        RunDomeLensFisheyeSpreadVKernel(_pCudaStream, W, H, _sradius, _vrad, _espread,
                                         spread_h, bloomed, out);
    }

    cudaFree(main_buf);
    cudaFree(hl_buf);
    cudaFree(bloom_h);
    if (needSpread) {
        cudaFree(bloomed);
        cudaFree(spread_h);
    }
}
```

Mirror the same shape for `processImagesOpenCL`:
```cpp
void DomeLensFisheyeProcessor::processImagesOpenCL()
{
    OfxRectI bounds = _srcImg->getBounds();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;
    const size_t totalPixels = (size_t)W * (size_t)H;

    const float* in  = static_cast<const float*>(_srcImg->getPixelData());
    float*       out = static_cast<float*>(_dstImg->getPixelData());

    cl_command_queue cmdQ = static_cast<cl_command_queue>(_pOpenCLCmdQ);
    cl_context ctx = nullptr;
    clGetCommandQueueInfo(cmdQ, CL_QUEUE_CONTEXT, sizeof(ctx), &ctx, nullptr);

    bool needSpread = (_espread > 0.0f && _sradius > 0.0f);
    bool needBloom  = (_ehl > 0.0f);

    if (!needBloom && !needSpread) {
        cl_mem hl_dummy = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalPixels * sizeof(float), nullptr, nullptr);
        RunDomeLensFisheyeMainKernel_CL(
            _pOpenCLCmdQ, W, H,
            _fov, _vrad, _ew, _es, _er, _ed,
            _eblur, _ehl, _bthresh,
            _samplingMode, _superSample,
            in, out, (float*)hl_dummy);
        clReleaseMemObject(hl_dummy);
        return;
    }

    cl_mem main_buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalPixels * 4 * sizeof(float), nullptr, nullptr);
    cl_mem hl_buf   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalPixels     * sizeof(float), nullptr, nullptr);
    cl_mem bloom_h  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalPixels     * sizeof(float), nullptr, nullptr);
    cl_mem bloomed  = nullptr;
    cl_mem spread_h = nullptr;
    if (needSpread) {
        bloomed  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalPixels * 4 * sizeof(float), nullptr, nullptr);
        spread_h = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalPixels * 4 * sizeof(float), nullptr, nullptr);
    }

    RunDomeLensFisheyeMainKernel_CL(
        _pOpenCLCmdQ, W, H,
        _fov, _vrad, _ew, _es, _er, _ed,
        _eblur, _ehl, _bthresh,
        _samplingMode, _superSample,
        in, (float*)main_buf, (float*)hl_buf);

    float bloomRadius = _ehl * 15.0f;
    if (bloomRadius < 4.0f) bloomRadius = 4.0f;
    if (bloomRadius > 30.0f) bloomRadius = 30.0f;

    RunDomeLensFisheyeBloomHKernel_CL(_pOpenCLCmdQ, W, H, bloomRadius, (float*)hl_buf, (float*)bloom_h);

    if (!needSpread) {
        RunDomeLensFisheyeBloomVKernel_CL(_pOpenCLCmdQ, W, H, bloomRadius, (float*)bloom_h, (float*)main_buf, out);
    } else {
        RunDomeLensFisheyeBloomVKernel_CL(_pOpenCLCmdQ, W, H, bloomRadius, (float*)bloom_h, (float*)main_buf, (float*)bloomed);
        RunDomeLensFisheyeSpreadHKernel_CL(_pOpenCLCmdQ, W, H, _sradius, (float*)bloomed, (float*)spread_h);
        RunDomeLensFisheyeSpreadVKernel_CL(_pOpenCLCmdQ, W, H, _sradius, _vrad, _espread,
                                            (float*)spread_h, (float*)bloomed, out);
    }

    clReleaseMemObject(main_buf);
    clReleaseMemObject(hl_buf);
    clReleaseMemObject(bloom_h);
    if (needSpread) {
        clReleaseMemObject(bloomed);
        clReleaseMemObject(spread_h);
    }
}
```

- [ ] **Step 5.4: Extend CPU multiThreadProcessImages + add cpuSpreadH/cpuSpreadVComposite helpers**

In `DomeLensFisheye.cpp`, in the Processor class declaration, add to `private:`:
```cpp
    void cpuSpreadH(int W, int H, float radius, const float* bloomed_in, float* spread_h_out);
    void cpuSpreadVComposite(OfxRectI win, int W, int H, float radius, float vrad,
                             const float* spread_h_in, const float* bloomed_in);
```

Modify `multiThreadProcessImages` body to handle spread:
```cpp
void DomeLensFisheyeProcessor::multiThreadProcessImages(OfxRectI p_ProcWindow)
{
    OfxRectI bounds = _srcImg->getBounds();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;
    const float s1 = fmaxf((float)W / (float)H, 1.0f);
    const float s2 = fmaxf((float)H / (float)W, 1.0f);

    const float* src = static_cast<const float*>(_srcImg->getPixelData());

    bool needSpread = (_espread > 0.0f && _sradius > 0.0f);
    bool needBloom  = (_ehl > 0.0f);

    if (!needBloom && !needSpread) {
        cpuMainPass(p_ProcWindow, W, H, s1, s2, src, nullptr, false);
        return;
    }

    std::vector<float> main_buf((size_t)W * H * 4, 0.0f);
    std::vector<float> hl_buf((size_t)W * H, 0.0f);
    std::vector<float> bloom_h_buf((size_t)W * H, 0.0f);

    OfxRectI fullWin = bounds;
    cpuMainPass(fullWin, W, H, s1, s2, src, hl_buf.data(), true, main_buf.data());

    float bloomRadius = _ehl * 15.0f;
    if (bloomRadius < 4.0f) bloomRadius = 4.0f;
    if (bloomRadius > 30.0f) bloomRadius = 30.0f;
    cpuBloomH(W, H, bloomRadius, hl_buf.data(), bloom_h_buf.data());

    if (!needSpread) {
        cpuBloomVComposite(p_ProcWindow, W, H, bloomRadius, bloom_h_buf.data(), main_buf.data());
        return;
    }

    // Need spread: bloom V writes to bloomed buffer instead of dst.
    std::vector<float> bloomed_buf((size_t)W * H * 4, 0.0f);
    std::vector<float> spread_h_buf((size_t)W * H * 4, 0.0f);

    // We need a bloom V variant that writes to a buffer instead of _dstImg.
    // Implement inline:
    {
        int Rk = (int)ceilf(bloomRadius);
        float sigma = bloomRadius / 3.0f;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                float sum = 0.0f, wsum = 0.0f;
                for (int j = -Rk; j <= Rk; ++j) {
                    int yy = y + j;
                    if (yy < 0 || yy >= H) continue;
                    float w = gaussian_weight((float)j, sigma);
                    sum  += bloom_h_buf[(size_t)yy * W + x] * w;
                    wsum += w;
                }
                float bloom_v = (wsum > 1e-6f) ? sum / wsum : 0.0f;
                size_t idx = ((size_t)y * W + x) * 4;
                bloomed_buf[idx + 0] = main_buf[idx + 0] + bloom_v;
                bloomed_buf[idx + 1] = main_buf[idx + 1] + bloom_v;
                bloomed_buf[idx + 2] = main_buf[idx + 2] + bloom_v;
                bloomed_buf[idx + 3] = main_buf[idx + 3];
            }
        }
    }

    cpuSpreadH(W, H, _sradius, bloomed_buf.data(), spread_h_buf.data());
    cpuSpreadVComposite(p_ProcWindow, W, H, _sradius, _vrad, spread_h_buf.data(), bloomed_buf.data());
}
```

Add the two helpers OUTSIDE the class:
```cpp
void DomeLensFisheyeProcessor::cpuSpreadH(int W, int H, float radius,
                                          const float* bloomed_in, float* spread_h_out)
{
    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float sumR = 0, sumG = 0, sumB = 0, sumA = 0, wsum = 0;
            for (int i = -R; i <= R; ++i) {
                int xx = x + i;
                if (xx < 0 || xx >= W) continue;
                float w = gaussian_weight((float)i, sigma);
                size_t idx = ((size_t)y * W + xx) * 4;
                sumR += bloomed_in[idx + 0] * w;
                sumG += bloomed_in[idx + 1] * w;
                sumB += bloomed_in[idx + 2] * w;
                sumA += bloomed_in[idx + 3] * w;
                wsum += w;
            }
            float invW = (wsum > 1e-6f) ? 1.0f / wsum : 0.0f;
            size_t oIdx = ((size_t)y * W + x) * 4;
            spread_h_out[oIdx + 0] = sumR * invW;
            spread_h_out[oIdx + 1] = sumG * invW;
            spread_h_out[oIdx + 2] = sumB * invW;
            spread_h_out[oIdx + 3] = sumA * invW;
        }
    }
}

void DomeLensFisheyeProcessor::cpuSpreadVComposite(OfxRectI win, int W, int H, float radius, float vrad,
                                                   const float* spread_h_in, const float* bloomed_in)
{
    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    float s1 = fmaxf((float)W / (float)H, 1.0f);
    float s2 = fmaxf((float)H / (float)W, 1.0f);
    for (int y = win.y1; y < win.y2; ++y) {
        if (_effect.abort()) break;
        float* dstRow = static_cast<float*>(_dstImg->getPixelAddress(win.x1, y));
        for (int x = win.x1; x < win.x2; ++x) {
            float sumR = 0, sumG = 0, sumB = 0, sumA = 0, wsum = 0;
            for (int j = -R; j <= R; ++j) {
                int yy = y + j;
                if (yy < 0 || yy >= H) continue;
                float w = gaussian_weight((float)j, sigma);
                size_t idx = ((size_t)yy * W + x) * 4;
                sumR += spread_h_in[idx + 0] * w;
                sumG += spread_h_in[idx + 1] * w;
                sumB += spread_h_in[idx + 2] * w;
                sumA += spread_h_in[idx + 3] * w;
                wsum += w;
            }
            float invW = (wsum > 1e-6f) ? 1.0f / wsum : 0.0f;
            float spR = sumR * invW, spG = sumG * invW, spB = sumB * invW, spA = sumA * invW;

            float u = ((float)x + 0.5f) / (float)W;
            float v = ((float)y + 0.5f) / (float)H;
            float radial = compute_radial(u, v, s1, s2, vrad);
            float outerMask = (radial >= 1.0f) ? 1.0f : 0.0f;
            float t = outerMask * _espread;

            size_t idx = ((size_t)y * W + x) * 4;
            dstRow[0] = bloomed_in[idx + 0] * (1.0f - t) + spR * t;
            dstRow[1] = bloomed_in[idx + 1] * (1.0f - t) + spG * t;
            dstRow[2] = bloomed_in[idx + 2] * (1.0f - t) + spB * t;
            dstRow[3] = bloomed_in[idx + 3] * (1.0f - t) + spA * t;
            dstRow += 4;
        }
    }
}
```

- [ ] **Step 5.5: Build**

```powershell
& $msbuild 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLensFisheye.sln' /p:Configuration=Release /p:Platform=x64 /m
```
Expected: 0 errors. The total Run wrappers count is now 5 CUDA + 5 OpenCL = 10 entry points.

- [ ] **Step 5.6: Commit**

```powershell
cd 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX'
git add src/DomeLensFisheye.cpp src/kernels/CudaKernel.cu src/kernels/OpenCLKernel.cpp
git commit -m "$(@'
feat: Edge Spread halo via separable Gaussian on bloomed buffer

Adds Edge Spread + Spread Radius effect. Two new GPU kernels do
separable Gaussian H + V on the bloomed RGBA buffer (full 4-channel
Gaussian, distinct from bloom which is single-channel highlight).
Final composite lerp(bloomed, spread, outerMask * edgeSpread) blends
spread halo only outside the sphere.

Now 5-pass pipeline when both bloom and spread are on:
  main -> bloom_h -> bloom_v_to_bloomed -> spread_h -> spread_v_to_dst.

Skip paths:
- needSpread=false && needBloom=false: 1 pass (main direct to dst).
- needSpread=false && needBloom=true:  3 passes (main -> bloom_h -> bloom_v direct to dst).
- needSpread=true && needBloom=true:   5 passes.

(needSpread=true with needBloom=false is impossible by the parameter
defaults; if the user sets edgeHighlight=0 but edgeSpread>0 we still
pay the bloom passes but with effectively zero contribution. Could
optimise later.)

OpenCL KernelCache extended to 5 cl_kernel slots. CUDA/OpenCL Run
wrappers all in place.

CPU path mirrors all 5 passes with std::vector buffers.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
'@)"
git log --oneline | head -3
```

---

## Task 6: Final smoke test + README delta

**Files:**
- Modify: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\README.md`

- [ ] **Step 6.1: Update README parameter table**

Open `README.md`. Find the parameters table. Update it to reflect 13 v1.1 params:

```markdown
| Page | Control | Range | Default | Notes |
|---|---|---|---|---|
| Lens | FOV | 90°–179° | 170 | Field of view |
| Lens | View Radius | 0.5–1.0 | 0.85 | Sphere radius as fraction of short side |
| Edge | Edge Width | 0–0.2 | 0.05 | Refraction band width |
| Edge | Edge Softness | 0–0.5 | 0.02 | Alpha falloff width |
| Edge | Edge Refraction | 0–1 | 0.30 | Radial refraction strength |
| Edge | Edge Dispersion | 0–2 | 1.00 | Spectral CA strength |
| Edge | Edge Blur | 0–4 | 0.30 | Edge band softening |
| Edge | Edge Spread | 0–1 | 0.00 | Outer-sphere halo strength |
| Edge | Spread Radius | 0–50 px | 15 | Gaussian blur radius for halo |
| Glow | Edge Highlight | 0–2 | 0.30 | Bloom strength on bright edge pixels |
| Glow | Bloom Threshold | 0–1 | 0.70 | Soft-knee luma threshold |
| Quality | Sampling Mode | Bilinear / Bicubic / Lanczos4 | Lanczos4 | |
| Quality | Supersampling | Off / 2x / 4x | Off | Use for 8K + extreme FOV |
```

Remove the "Center Compensation" row (was the third Lens row in v1.0).

Update the "Features" section to add bullets for the 3 new effects:
```markdown
- Edge band softening (Edge Blur) inline in main kernel
- HDR-aware bloom on highlights near the sphere rim (Edge Highlight, Bloom Threshold)
  with soft-knee thresholding to avoid flicker
- Halo "Edge Spread" outside the sphere via a separable Gaussian over the bloomed image
```

Add an "Upgrading from v1.0" section near the bottom (above License):
```markdown
## Upgrading from v1.0

v1.1 removes the "Center Compensation" control. Existing comps saved
under v1.0 will load under v1.1 with that parameter dropped — the
host (DaVinci Resolve) typically handles this silently or with a
non-fatal warning. All other v1.0 params auto-migrate.
```

Update Roadmap section:
```markdown
## Roadmap

- **v1.2**: bloom pyramid (Jorge Jimenez COD:AW) for wide haze (>40px radius)
- **v2**: DomeLens Sphere companion plugin, Mac / Metal backend, EWA sampling, optional Lens Mist
```

- [ ] **Step 6.2: Final build sanity**

```powershell
& $msbuild 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLensFisheye.sln' /p:Configuration=Release /p:Platform=x64 /m
```
Expected: 0 errors, 0 warnings, bundle produced.

- [ ] **Step 6.3: Verify bundle exists + size sane**

```powershell
$bundle = 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\x64\Release\DomeLensFisheye.ofx.bundle\Contents\Win64\DomeLensFisheye.ofx'
Test-Path $bundle
(Get-Item $bundle).Length
```
Expected: True. Size will be larger than v1.0's 347 KB (more kernels embedded); rough target 400-600 KB.

- [ ] **Step 6.4: Commit + tag**

```powershell
cd 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX'
git add README.md
git commit -m "$(@'
docs: README v1.1 — Edge Blur / Edge Highlight / Edge Spread, drop Peephole

Updates parameter table (13 rows now), Features list (3 new bullets),
Roadmap (v1.2 pyramid + v2 Sphere/Mac), and adds an "Upgrading from
v1.0" section explaining the Center Compensation removal.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
'@)"
git tag v1.1.0
git log --oneline | head -3
```

---

## Self-review (already done before delivery)

This plan has been self-reviewed against the spec:

**Spec coverage:**
- §1 background → preamble.
- §2 metadata (version 1.0 → 1.1, identifier unchanged) → Task 2 (Step 2.1), Task 6 (tag).
- §3 UI 13 params → Task 2 (Steps 2.2, 2.3) for UI defs; Task 3/4/5 wire the impl behind them.
- §4 5-pass kernel architecture → Tasks 3, 4, 5 (incremental: edge_blur inline; +bloom passes; +spread passes).
- §4.3 skip optimisation paths → Step 5.3 (needBloom / needSpread booleans).
- §4.4 soft-knee → Task 1 (Step 1.3) defines, Task 4 (Step 4.1) uses.
- §5 main kernel changes → Task 2 (drop peephole), Task 3 (add edgeBlur), Task 4 (highlight output + edgeHighlight + bloomThreshold).
- §6 bloom kernel details → Task 4 (Steps 4.2, 4.3, 4.4, 4.5, 4.6).
- §7 spread kernel details → Task 5.
- §8 CPU path → Tasks 4 (cpuMainPass / cpuBloomH / cpuBloomVComposite) and 5 (cpuSpreadH / cpuSpreadVComposite).
- §9 three-path alignment → Tasks 4 + 5 add identical kernels across CUDA + OpenCL + CPU.
- §10 testing → math_check additions in Task 1; cross-backend diff script (Task 10 from v1.0 plan, reused).
- §11 v1.2+ roadmap → README in Task 6.
- §12 open questions → README "Upgrading from v1.0" addresses the user-message gap; plugin identifier confirmed unchanged.
- §13 references → README + spec already document.

**Placeholders:** None. All code blocks complete and runnable.

**Type consistency:**
- `kParamXxx` constants in C++ vs string literal values match the spec §3.1 table.
- Member field names `_eblur, _espread, _sradius, _ehl, _bthresh` used consistently across Processor declaration, constructor inits, setParams body, processImagesCUDA/OpenCL, multiThreadProcessImages.
- Function names match across CUDA / OpenCL / CPU: `DomeLensFisheyeMainKernel` (CUDA + OpenCL), `cpuMainPass` (CPU); same for bloom_h/v, spread_h/v.
- `RunXxx` wrappers: CUDA versions are the base names; OpenCL versions have `_CL` suffix to avoid C-linkage conflict.

---

*plan end*
