# Generative Fisheye Optical Post-FX Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an optical-imperfection layer to the Generative Fisheye OFX effect — lateral chromatic aberration, edge softness, vignette (all inline in the main kernel), plus a content-driven spectral rim halo (separable-gaussian multi-pass) — taking it to v2.1.0.

**Architecture:** CA + edge-softness + vignette are appended to the existing single-pass `GenFisheyeKernel` (rho² radial profile). The halo re-introduces a multi-buffer conditional dispatch (3 extra passes: extract → gaussian blur H → gaussian blur V + composite) that runs only when `Halo Strength > 0`. All logic stays identical across CUDA / OpenCL / CPU.

**Tech Stack:** OpenFX 1.4 + DaVinci Resolve OFX SDK, CUDA 12.6, OpenCL, MSVC v143, MSBuild. Spec: `docs/superpowers/specs/2026-05-24-genfish-postfx-design.md`.

**Branch:** `feat/generative-fisheye` (already checked out). Commit here.

**Build commands:**
- Bundle: `& 'F:\VisualStudio\VSCPP\MSBuild\Current\Bin\MSBuild.exe' 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLens.sln' /t:Rebuild /p:Configuration=Release /p:Platform=x64 /v:minimal /nologo` → expect 0 errors, `DomeLens.dll`, `Creating bundle...`, `已复制 1 个文件。`
- math_check: `& 'F:\VisualStudio\VSCPP\MSBuild\Current\Bin\MSBuild.exe' 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\tests\math_check\math_check.vcxproj' /t:Rebuild /p:Configuration=Release /p:Platform=x64 /v:minimal /nologo` then run `tests\math_check\x64\Release\math_check.exe` → expect "All math checks passed."

**Shared constants (use these exact literals in all backends):**
- `MAX_CA_NORM = 0.03f` (CA radial offset in source-normalised u/v units at rho=1, amount=1)
- `MAX_SOFT_PX = 6.0f` (edge-softness max pixel spread)
- `MAX_SPEC_PX = 8.0f` (halo spectral per-channel radial offset, pixels)
- Halo blur radius: `radiusPx = HaloSize * 0.15f * fminf((float)W, (float)H)` (resolution-independent)
- Rim mask: `smoothstep(0.7, 1.0, rho)`

**Reference for the gaussian-bloom boilerplate:** the pre-v2.0 separable bloom kernels and multi-buffer dispatch are in git at commit `e00a338` — `git show e00a338:src/kernels/CudaKernel.cu` (DomeLensBloomHKernel / DomeLensBloomVKernel), `git show e00a338:src/kernels/OpenCLKernel.cpp`, and `git show e00a338:src/DomeLensCommon.cpp` (the conditional `cudaMalloc`/`clCreateBuffer` dispatch). Task 3 adapts these (scalar→RGB) rather than inventing from scratch.

---

### Task 1: shared_math.h post-fx helpers + math_check

Purely additive pure functions. The existing helpers stay.

**Files:**
- Modify: `src/kernels/shared_math.h` (add before the final `#endif`)
- Modify: `tests/math_check/math_check.cpp`

- [ ] **Step 1: Add helpers to `shared_math.h`** before `#endif // DOMELENS_SHARED_MATH_H`:

```c
// ============================================================================
// Optical post-FX helpers (v2.1.0).
// ============================================================================

// Gaussian weight (un-normalised; caller divides by accumulated weight).
// Re-added for the halo bloom (was removed in v2.0).
DLF_DEV_HOST float gaussian_weight(float x, float sigma) {
    float s = fmaxf(sigma, 1e-6f);
    float t = x / s;
    return expf(-0.5f * t * t);
}

// Vignette multiplier: 1 at rho=0, (1-amount) at rho=1, clamped >= 0.
DLF_DEV_HOST float vignette_factor(float rho, float amount) {
    float v = 1.0f - amount * rho * rho;
    return (v < 0.0f) ? 0.0f : v;
}

// rho^2 ramp scaled by `scale`: 0 at centre, amount*scale at rho=1.
// Used for both CA (scale in normalised u/v) and edge softness (scale in px).
DLF_DEV_HOST float fx_ramp(float rho, float amount, float scale) {
    return amount * rho * rho * scale;
}

// Halo rim gate: smoothstep(0.7, 1.0, rho). 0 below 0.7, 1 at 1.0.
DLF_DEV_HOST float halo_rim_mask(float rho) {
    float t = (rho - 0.7f) / 0.3f;
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    return t * t * (3.0f - 2.0f * t);
}

// Halo bright extraction: max(luma - threshold, 0).
DLF_DEV_HOST float halo_bright(float luma, float threshold) {
    float b = luma - threshold;
    return (b < 0.0f) ? 0.0f : b;
}
```

- [ ] **Step 2: Add checks to `math_check.cpp`** before the `if (g_failures == 0)` block:

```cpp
    // ---- Optical post-FX helpers ----
    check("gaussian_weight(0,1) -> 1",        gaussian_weight(0.0f, 1.0f), 1.0f, 1e-6f);
    check("gaussian_weight(3,1) -> e^-4.5",   gaussian_weight(3.0f, 1.0f), std::exp(-4.5f), 1e-5f);
    check("vignette_factor(0,0.5) -> 1",      vignette_factor(0.0f, 0.5f), 1.0f, 1e-6f);
    check("vignette_factor(1,0.5) -> 0.5",    vignette_factor(1.0f, 0.5f), 0.5f, 1e-6f);
    check("vignette_factor(1,1) -> 0",        vignette_factor(1.0f, 1.0f), 0.0f, 1e-6f);
    check("fx_ramp(0,..) -> 0",               fx_ramp(0.0f, 0.5f, 10.0f), 0.0f, 1e-6f);
    check("fx_ramp(1,0.5,10) -> 5",           fx_ramp(1.0f, 0.5f, 10.0f), 5.0f, 1e-5f);
    check("halo_rim_mask(0.7) -> 0",          halo_rim_mask(0.7f), 0.0f, 1e-6f);
    check("halo_rim_mask(1.0) -> 1",          halo_rim_mask(1.0f), 1.0f, 1e-6f);
    check("halo_rim_mask(0.85) -> 0.5",       halo_rim_mask(0.85f), 0.5f, 1e-5f);
    check("halo_bright(0.5,0.75) -> 0",       halo_bright(0.5f, 0.75f), 0.0f, 1e-6f);
    check("halo_bright(0.9,0.75) -> 0.15",    halo_bright(0.9f, 0.75f), 0.15f, 1e-5f);
```

- [ ] **Step 3: Build & run math_check** (command in header). Expect "All math checks passed." (now includes the 12 new post-fx checks).

- [ ] **Step 4: Commit**
```
git add src/kernels/shared_math.h tests/math_check/math_check.cpp
git commit -m "feat(postfx): shared_math helpers (gaussian/vignette/ramp/rim/bright) + tests`n`nCo-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

### Task 2: Inline FX — CA + edge softness + vignette + Optics params

Adds the three single-pass effects to the main kernel and 3 params. Visually testable on its own (halo not yet present). Apply CA + edge softness to the INSIDE-content sampling; vignette to all pixels.

**Files:**
- Modify: `src/kernels/shared_math.h` (add `sample_soft` helper)
- Modify: `src/kernels/CudaKernel.cu`, `src/kernels/OpenCLKernel.cpp`, `src/GenerativeFisheyePlugin.cpp`

- [ ] **Step 1: Add `sample_soft` to `shared_math.h`** (before `#endif`):

```c
// Sample one channel at source-normalised (u,v) with an isotropic 5-tap soft
// blur of pixel radius softPx (0 -> sharp single tap). Maps (u,v) to pixels via
// the rect half-extents, then averages centre + 4 axis taps.
DLF_DEV_HOST float sample_soft(const float* img, int W, int H,
                               float u, float v, float halfW, float halfH,
                               int c, float softPx, int mode) {
    float sx = (u/halfW * 0.5f + 0.5f) * (float)W;
    float sy = (v/halfH * 0.5f + 0.5f) * (float)H;
    if (softPx <= 0.01f) return sample_channel(img, W, H, sx, sy, c, mode);
    float acc = sample_channel(img, W, H, sx,         sy,         c, mode);
    acc      += sample_channel(img, W, H, sx + softPx, sy,        c, mode);
    acc      += sample_channel(img, W, H, sx - softPx, sy,        c, mode);
    acc      += sample_channel(img, W, H, sx,         sy + softPx, c, mode);
    acc      += sample_channel(img, W, H, sx,         sy - softPx, c, mode);
    return acc * 0.2f;
}
```
Add an OpenCL-string copy of this (with `__global const float* img` and `sample_channel` already present in the string) in Step 3.

- [ ] **Step 2: CUDA main kernel — add params + inline FX.** In `src/kernels/CudaKernel.cu`:

Add three params to `GenFisheyeKernel` and `RunGenFisheyeKernel` (+ launch) **immediately after `int superSample,`** (before `float par,`): `float caAmount, float edgeSoft, float vignette,`.

In the kernel, after `K`/`sinQ`, add: `const float MAX_CA_NORM = 0.03f; const float MAX_SOFT_PX = 6.0f;`

Replace the INSIDE-content sampling block (the `if (inside) { ... sample 3 channels at (sx,sy) ... }`) with the CA + soft version:
```c
            if (inside) {
                float caN   = fx_ramp(rho, caAmount, MAX_CA_NORM);  // normalised radial offset
                float softPx= fx_ramp(rho, edgeSoft, MAX_SOFT_PX);
                rr = sample_soft(input, W, H, u + caN*cosp, v + caN*sinp, halfW, halfH, 0, softPx, samplingMode);
                gg = sample_soft(input, W, H, u,            v,            halfW, halfH, 1, softPx, samplingMode);
                bb = sample_soft(input, W, H, u - caN*cosp, v - caN*sinp, halfW, halfH, 2, softPx, samplingMode);
            } else if (ringStyle == 1) {
```
(The ring `else` branches are unchanged.)

Apply vignette to the final averaged straight RGB using the pixel-centre rho (computed independently of the jitter loop, to match across backends). Add this right after `R *= inv; G *= inv; B *= inv; A *= inv;`:
```c
            // Vignette uses pixel-centre rho (independent of jitter).
            float pxc = ((float)x + 0.5f) / (float)W;
            float pyc = ((float)y + 0.5f) / (float)H;
            float hxc = (pxc - 0.5f) * adisp;
            float hyc = (pyc - 0.5f);
            float rhoC = sqrtf(hxc*hxc + hyc*hyc) / Rc;
            float vig = vignette_factor(rhoC, vignette);
            R *= vig; G *= vig; B *= vig;
```
(Output `R*A, G*A, B*A, A` as before — vignette multiplies straight RGB, alpha untouched.)

- [ ] **Step 3: OpenCL main kernel — mirror Step 2** in `src/kernels/OpenCLKernel.cpp`: add the `sample_soft` inline copy to the kernel string; add the same three params (`float caAmount, float edgeSoft, float vignette,` after `int superSample,`) to the `__kernel` signature; add `MAX_CA_NORM`/`MAX_SOFT_PX`; replace the inside block and add the vignette block identically (OpenCL idioms: `sqrt`, no `f` on math fns). In `RunGenFisheyeKernel_CL` add the three params to the signature and **three `clSetKernelArg` lines after the `superSample` arg, before `par`** (`caAmount`, `edgeSoft`, `vignette`).

- [ ] **Step 4: CPU path — mirror Step 2** in `src/GenerativeFisheyePlugin.cpp` `multiThreadProcessImages`: same inside-block replacement (using `sample_soft`), same vignette block using pixel-centre rho. Add `_ca, _edgeSoft, _vig` members + ctor inits (`0.15f, 0.10f, 0.20f`), extend `setParams` (append `float ca, float edgeSoft, float vignette` at the end, store them), pass `_ca,_edgeSoft,_vig` to both GPU Run calls (in the same position: after superSample, before par).

- [ ] **Step 5: Params + wiring** in `src/GenerativeFisheyePlugin.cpp`:
  - Forward decls: add `float caAmount, float edgeSoft, float vignette,` after `int superSample,` (before `float par,`) in BOTH extern "C" decls.
  - Defines: `#define kParamChromaticAberration "chromaticAberration"`, `#define kParamEdgeSoftness "edgeSoftness"`, `#define kParamVignette "vignette"`.
  - Members + fetch: `OFX::DoubleParam* _chromatic; _edgeSoftParam; _vignetteParam;` fetched in ctor.
  - Read in setupAndProcess and pass to setParams (appended after superSample arg).
  - `describeInContext`, add a new page **after the Quality page**:
```cpp
    OFX::PageParamDescriptor* opticsPage = p_Desc.definePageParam("Optics");
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamChromaticAberration);
        p->setLabels("Chromatic Aberration", "Chromatic Aberration", "Chromatic Aberration");
        p->setHint("Lateral colour fringing, zero at centre and increasing toward the rim.");
        p->setDefault(0.15); p->setRange(0.0, 1.0); p->setDisplayRange(0.0, 1.0); p->setIncrement(0.01);
        opticsPage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamEdgeSoftness);
        p->setLabels("Edge Softness", "Edge Softness", "Edge Softness");
        p->setHint("Resolution falloff toward the rim (subtle blur), zero at centre.");
        p->setDefault(0.10); p->setRange(0.0, 1.0); p->setDisplayRange(0.0, 1.0); p->setIncrement(0.01);
        opticsPage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamVignette);
        p->setLabels("Vignette", "Vignette", "Vignette");
        p->setHint("Radial darkening toward the rim.");
        p->setDefault(0.20); p->setRange(0.0, 1.0); p->setDisplayRange(0.0, 1.0); p->setIncrement(0.01);
        opticsPage->addChild(*p);
    }
```

- [ ] **Step 6: Build** (bundle command). Expect 0 errors + bundle. Grep parity: `Select-String -Path src\kernels\CudaKernel.cu,src\kernels\OpenCLKernel.cpp,src\GenerativeFisheyePlugin.cpp -Pattern 'fx_ramp|vignette_factor|sample_soft'` should show all three present in each backend.

- [ ] **Step 7: Commit**
```
git add -A
git commit -m "feat(postfx): inline CA + edge softness + vignette (Optics page)`n`nCo-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

### Task 3: Halo — spectral rim bloom (multi-pass) + Halo params

Re-introduces the conditional multi-buffer dispatch. Three new kernels per GPU backend + CPU equivalents. Skipped entirely when `Halo Strength <= 0`.

**Files:** `src/kernels/CudaKernel.cu`, `src/kernels/OpenCLKernel.cpp`, `src/GenerativeFisheyePlugin.cpp`, `src/kernels/shared_math.h` (forward decls in DomeLensCommon-style — but there is no Common header now; the extern "C" decls live in GenerativeFisheyePlugin.cpp).

- [ ] **Step 1: CUDA — three halo kernels** in `src/kernels/CudaKernel.cu` (append after the main kernel + wrapper). `luma` uses Rec.709-ish weights already used elsewhere (0.299/0.587/0.114).

```c
// Extract: rim-gated bright pixels, with per-channel radial spectral offset.
__global__ void GenFisheyeHaloExtractKernel(
    int W, int H, float threshold, float spectral, float circleScale, float par,
    const float* base, float* halo_src)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const float adisp = ((float)W * par) / (float)H;
    const float Rc = fmaxf(circleScale * adisp * 0.5f, 1e-4f);
    float px = ((float)x + 0.5f) / (float)W;
    float py = ((float)y + 0.5f) / (float)H;
    float hx = (px - 0.5f) * adisp;
    float hy = (py - 0.5f);
    float rho = sqrtf(hx*hx + hy*hy) / Rc;
    float phi = atan2f(hy, hx);
    float cosp = cosf(phi), sinp = sinf(phi);
    float rim = halo_rim_mask(rho);
    int idx = (y * W + x) * 4;
    float luma = 0.299f*base[idx] + 0.587f*base[idx+1] + 0.114f*base[idx+2];
    float factor = halo_bright(luma, threshold) * rim;
    float specPx = fx_ramp(rho, spectral, 8.0f);  // MAX_SPEC_PX
    float rC = sample_channel(base, W, H, ((float)x+0.5f) + specPx*cosp, ((float)y+0.5f) + specPx*sinp, 0, 0);
    float gC = base[idx+1];
    float bC = sample_channel(base, W, H, ((float)x+0.5f) - specPx*cosp, ((float)y+0.5f) - specPx*sinp, 2, 0);
    halo_src[idx+0] = rC * factor;
    halo_src[idx+1] = gC * factor;
    halo_src[idx+2] = bC * factor;
    halo_src[idx+3] = factor;
}

// Separable Gaussian, horizontal, RGB(+factor in A) — adapted from e00a338 BloomH.
__global__ void GenFisheyeHaloBlurHKernel(
    int W, int H, float radius, const float* in, float* out)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    float sR=0,sG=0,sB=0,sA=0,wsum=0;
    for (int i = -R; i <= R; ++i) {
        int xx = x + i; if (xx < 0 || xx >= W) continue;
        float w = gaussian_weight((float)i, sigma);
        int idx = (y*W + xx)*4;
        sR+=in[idx]*w; sG+=in[idx+1]*w; sB+=in[idx+2]*w; sA+=in[idx+3]*w; wsum+=w;
    }
    float iw = (wsum>1e-6f)?1.0f/wsum:0.0f;
    int o=(y*W+x)*4;
    out[o]=sR*iw; out[o+1]=sG*iw; out[o+2]=sB*iw; out[o+3]=sA*iw;
}

// Separable Gaussian, vertical, then additive composite over base with alpha raise.
__global__ void GenFisheyeHaloBlurVCompositeKernel(
    int W, int H, float radius, float strength,
    const float* halo_h, const float* base, float* out)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    float sR=0,sG=0,sB=0,wsum=0;
    for (int j = -R; j <= R; ++j) {
        int yy = y + j; if (yy < 0 || yy >= H) continue;
        float w = gaussian_weight((float)j, sigma);
        int idx = (yy*W + x)*4;
        sR+=halo_h[idx]*w; sG+=halo_h[idx+1]*w; sB+=halo_h[idx+2]*w; wsum+=w;
    }
    float iw = (wsum>1e-6f)?1.0f/wsum:0.0f;
    float hR=sR*iw*strength, hG=sG*iw*strength, hB=sB*iw*strength;
    float hLum = 0.299f*hR + 0.587f*hG + 0.114f*hB;
    int o=(y*W+x)*4;
    out[o+0] = base[o+0] + hR;
    out[o+1] = base[o+1] + hG;
    out[o+2] = base[o+2] + hB;
    float ba = base[o+3];
    out[o+3] = (hLum > ba) ? hLum : ba;
}
```
Add `extern "C"` Run wrappers for each (mirror the launch boilerplate of `RunGenFisheyeKernel`): `RunGenFisheyeHaloExtract(stream,W,H,threshold,spectral,circleScale,par,base,halo_src)`, `RunGenFisheyeHaloBlurH(stream,W,H,radius,in,out)`, `RunGenFisheyeHaloBlurVComposite(stream,W,H,radius,strength,halo_h,base,out)`.

- [ ] **Step 2: OpenCL — mirror the three kernels** into the kernel string in `src/kernels/OpenCLKernel.cpp` (OpenCL idioms; `sample_channel` already inlined). Add three `cl_kernel` handles to the `KernelCache` struct, create them in `getOrBuildKernelCache`, and add three `extern "C" ..._CL` Run wrappers with the matching `clSetKernelArg` chains. Use `git show e00a338:src/kernels/OpenCLKernel.cpp` as the boilerplate reference for the multi-kernel cache pattern.

- [ ] **Step 3: CPU — mirror the three kernels** as private methods on `GenFisheyeProcessor` in `src/GenerativeFisheyePlugin.cpp` (`cpuHaloExtract`, `cpuHaloBlurH`, `cpuHaloBlurVComposite`) with identical math, iterating the full image. Reference `git show e00a338:src/DomeLensCommon.cpp` for the CPU bloom loop style.

- [ ] **Step 4: Conditional dispatch.** Add Halo params to the kernel-facing path and branch on `haloStrength > 0`:
  - `setParams` gains `float haloStrength, float haloThreshold, float haloSize, float haloSpectral`; store as `_haloStr,_haloThr,_haloSize,_haloSpec`.
  - In `processImagesCUDA`: if `_haloStr <= 0.0f`, run the main kernel into `out` as today. Else allocate `base`, `halo_a`, `halo_b` device buffers (`cudaMalloc`, `W*H*4*sizeof(float)`), run main kernel into `base`, `RunGenFisheyeHaloExtract(...,base,halo_a)`, `RunGenFisheyeHaloBlurH(...,halo_a,halo_b)`, `RunGenFisheyeHaloBlurVComposite(...,halo_b,base,out)`, then `cudaFree` all three. `radiusPx = _haloSize * 0.15f * fminf((float)W,(float)H)`. Mirror the pattern in `processImagesOpenCL` (clCreateBuffer / clReleaseMemObject) and `multiThreadProcessImages` (std::vector buffers + the cpu* methods). Reference `git show e00a338:src/DomeLensCommon.cpp` for the exact malloc/free dispatch shape.
  - The main kernel call now writes to `base` (or `out` when halo off) — keep its existing signature (it already takes a destination pointer).

- [ ] **Step 5: Halo params UI.** In `src/GenerativeFisheyePlugin.cpp`: defines `kParamHaloStrength "haloStrength"`, `kParamHaloThreshold "haloThreshold"`, `kParamHaloSize "haloSize"`, `kParamHaloSpectral "haloSpectral"`; members + fetch + read; pass to setParams. Add a new page after Optics:
```cpp
    OFX::PageParamDescriptor* haloPage = p_Desc.definePageParam("Halo");
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamHaloStrength);
        p->setLabels("Halo Strength", "Halo Strength", "Halo Strength");
        p->setHint("Brightness of the spectral rim halo. 0 disables the halo passes.");
        p->setDefault(0.5); p->setRange(0.0, 2.0); p->setDisplayRange(0.0, 2.0); p->setIncrement(0.01);
        haloPage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamHaloThreshold);
        p->setLabels("Halo Threshold", "Halo Threshold", "Halo Threshold");
        p->setHint("Brightness above which rim content blooms into the halo.");
        p->setDefault(0.75); p->setRange(0.0, 1.0); p->setDisplayRange(0.0, 1.0); p->setIncrement(0.01);
        haloPage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamHaloSize);
        p->setLabels("Halo Size", "Halo Size", "Halo Size");
        p->setHint("Halo blur radius (resolution-independent).");
        p->setDefault(0.3); p->setRange(0.0, 1.0); p->setDisplayRange(0.0, 1.0); p->setIncrement(0.01);
        haloPage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamHaloSpectral);
        p->setLabels("Halo Spectral", "Halo Spectral", "Halo Spectral");
        p->setHint("Rainbow colour separation of the halo. 0 = white halo.");
        p->setDefault(0.5); p->setRange(0.0, 1.0); p->setDisplayRange(0.0, 1.0); p->setIncrement(0.01);
        haloPage->addChild(*p);
    }
```

- [ ] **Step 6: Build + parity grep.** Bundle command → 0 errors + bundle. `Select-String -Path src\kernels\CudaKernel.cu,src\kernels\OpenCLKernel.cpp,src\GenerativeFisheyePlugin.cpp -Pattern 'HaloExtract|HaloBlurH|HaloBlurVComposite|cpuHalo'` shows the three stages present in every backend. math_check still passes (unchanged helpers).

- [ ] **Step 7: Commit**
```
git add -A
git commit -m "feat(postfx): content-driven spectral rim halo (separable-gaussian multi-pass)`n`nCo-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

### Task 4: README + version v2.1.0 + tag

**Files:** `README.md`

- [ ] **Step 1: Update `README.md`** — add the Optics page (Chromatic Aberration, Edge Softness, Vignette) and Halo page (Halo Strength, Halo Threshold, Halo Size, Halo Spectral) to the parameter docs; note v2.1.0 adds the optical post-fx layer (geometry unchanged); note halo passes only run when Halo Strength > 0.

- [ ] **Step 2: Commit + tag**
```
git add README.md
git commit -m "docs: README for Optics + Halo post-fx (v2.1.0)`n`nCo-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
git tag v2.1.0
```

---

## Self-Review

**1. Spec coverage:**
- CA (RGB radial offset ∝ ca·rho²) → Task 2 inside-branch `fx_ramp` + `sample_soft` offsets. ✓
- Edge softness (rho² blur on content) → Task 2 `sample_soft` softPx. ✓
- Vignette (1−v·rho², straight RGB) → Task 2 `vignette_factor` final multiply. ✓
- Halo content-driven, rim-gated, separable gaussian, spectral, additive + alpha raise, skip when 0 → Task 3 extract/blurH/blurV-composite + conditional dispatch. ✓
- rho² profile fixed, strength sliders only → no exponent param exposed. ✓
- Re-add gaussian_weight → Task 1. ✓
- Params: Optics (3) + Halo (4), defaults & ranges per spec → Tasks 2/3. ✓
- Multi-backend parity + math_check + cross-backend + Resolve visual → all tasks build + Task 1 tests + existing compare_backends.py. ✓
- v2.1.0 → Task 4. ✓

**2. Placeholder scan:** Blur kernels given in full (CUDA); OpenCL/CPU instructed to mirror with the `e00a338` git reference for boilerplate shape — acceptable (the math is fully specified in the CUDA code; the dispatch shape is a known prior pattern). No TBD/TODO.

**3. Type consistency:** Run-wrapper param insertion point is consistent ("after superSample, before par") across CUDA/OpenCL/forward-decls/clSetKernelArg. `setParams` appends `(…, ca, edgeSoft, vignette, haloStrength, haloThreshold, haloSize, haloSpectral)` — Task 2 appends the first 3, Task 3 appends the last 4; the implementer must keep that order consistent between the signature, the members, and both GPU call sites. Halo buffers are RGBA (`W*H*4`). `fx_ramp`/`vignette_factor`/`halo_rim_mask`/`halo_bright`/`gaussian_weight`/`sample_soft` names identical across shared_math.h (CUDA/CPU) and the OpenCL inlined copies.
