# Generative Fisheye Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the DomeLens pow-Fisheye and Taylor-Sphere effects with one OFX effect that reprojects wide footage (baseline iPhone Ultra Wide, 120° diag) into a 180° equisolid circular fisheye and synthesises the peripheral ring by radial mirror + darken/soften falloff.

**Architecture:** Single-pass inverse-mapping kernel (CPU / CUDA / OpenCL). Per output pixel: screen→circle coords (decoupled `Circle Scale`), equisolid-inverse to a world ray angle, rectilinear reprojection onto the source sensor plane; pixels that land inside the source rectangle sample real content, pixels outside form the synthetic ring (mirror across the rect boundary + falloff). Single OFX factory replaces the old two.

**Tech Stack:** OpenFX 1.4 + DaVinci Resolve OFX SDK, CUDA 12.6, OpenCL, MSVC v143, MSBuild. Spec: `docs/superpowers/specs/2026-05-24-generative-fisheye-design.md`.

**Build command (used throughout):**
```powershell
& 'F:\VisualStudio\VSCPP\MSBuild\Current\Bin\MSBuild.exe' 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLens.sln' /t:Rebuild /p:Configuration=Release /p:Platform=x64 /v:minimal /nologo
```
Expected on success: `DomeLens.vcxproj -> ...\x64\Release\DomeLens.dll` then `Creating bundle...` `已复制 1 个文件。`, 0 errors (C4819 codepage warnings are benign).

**Shared constants (use these exact literals everywhere):**
- `SIN45 = 0.70710678118654752440f`
- Ring blur: 5 taps `k = -2..2`, `RING_BLUR_MAX_PX = 8.0f`
- `TMAX_RAD = 1.56207f` (89.5°, tan-blowup guard)

---

### Task 1: shared_math.h — add Generative Fisheye helpers + math_check tests

This task only ADDS pure functions (keeps all existing ones) so the tree still builds. Dead functions are removed later in Task 2 when their callers are deleted.

**Files:**
- Modify: `src/kernels/shared_math.h` (add helpers before the final `#endif`)
- Modify: `tests/math_check/math_check.cpp` (add checks)

- [ ] **Step 1: Add the six helpers to `shared_math.h`**

Insert immediately before the closing `#endif // DOMELENS_SHARED_MATH_H`:

```c
// ============================================================================
// Generative Fisheye (rectilinear source -> equisolid 180° output) helpers.
// ============================================================================

// Inverse equisolid for a 180° output: normalised circle radius rho in [0,1]
// -> world ray angle theta in [0, PI/2]. rho=1 -> 90°.
DLF_DEV_HOST float equisolid_inverse(float rho) {
    if (rho <= 0.0f) return 0.0f;
    if (rho >= 1.0f) rho = 1.0f;
    const float SIN45 = 0.70710678118654752440f;
    float s = rho * SIN45;
    if (s > 1.0f) s = 1.0f;
    return 2.0f * asinf(s);
}

// Forward equisolid for a 180° output: world ray angle theta -> normalised
// circle radius rho. Inverse of equisolid_inverse on [0, PI/2].
DLF_DEV_HOST float equisolid_forward(float theta) {
    const float SIN45 = 0.70710678118654752440f;
    return sinf(theta * 0.5f) / SIN45;
}

// Source rect half-extents with the half-diagonal normalised to 1, from the
// display aspect a = (W * par) / H.
DLF_DEV_HOST float source_halfW(float a) { return a / sqrtf(a*a + 1.0f); }
DLF_DEV_HOST float source_halfH(float a) { return 1.0f / sqrtf(a*a + 1.0f); }

// Source-plane radius for a world ray angle theta_out, given the rectilinear
// diagonal scale K = tan(theta_s). Clamps theta to 89.5° to avoid tan blow-up.
DLF_DEV_HOST float genfish_r_src(float theta_out, float K) {
    const float TMAX = 1.56207f; // 89.5° in radians
    float t = (theta_out > TMAX) ? TMAX : theta_out;
    return tanf(t) / fmaxf(K, 1e-6f);
}

// Radius along azimuth (cosp,sinp) at which a ray exits the source rect
// [-halfW,halfW] x [-halfH,halfH].
DLF_DEV_HOST float ring_boundary(float cosp, float sinp, float halfW, float halfH) {
    float ac = fabsf(cosp), as = fabsf(sinp);
    float bx = (ac > 1e-6f) ? halfW / ac : 1e30f;
    float by = (as > 1e-6f) ? halfH / as : 1e30f;
    return fminf(bx, by);
}
```

- [ ] **Step 2: Add checks to `math_check.cpp`**

Insert before the `if (g_failures == 0)` block at the end of `main()`:

```cpp
    // ---- Generative Fisheye helpers ----
    const float PI = 3.14159265358979323846f;
    check("equisolid_inverse(0) -> 0",        equisolid_inverse(0.0f), 0.0f, 1e-6f);
    check("equisolid_inverse(1) -> PI/2",     equisolid_inverse(1.0f), PI*0.5f, 1e-5f);
    check("equisolid_inverse(0.5)",           equisolid_inverse(0.5f),
          2.0f*std::asin(0.5f*0.70710678f), 1e-5f);
    check("equisolid_forward(PI/2) -> 1",     equisolid_forward(PI*0.5f), 1.0f, 1e-5f);
    check("equisolid round-trip rho=0.5",     equisolid_forward(equisolid_inverse(0.5f)), 0.5f, 1e-5f);

    check("source_halfW(16:9)",  source_halfW(16.0f/9.0f), 0.87158f, 1e-4f);
    check("source_halfH(16:9)",  source_halfH(16.0f/9.0f), 0.49026f, 1e-4f);
    check("source_halfW(4:3)",   source_halfW(4.0f/3.0f),  0.80000f, 1e-4f);
    check("source_halfH(4:3)",   source_halfH(4.0f/3.0f),  0.60000f, 1e-4f);
    check("source_halfW(3:2)",   source_halfW(3.0f/2.0f),  0.83205f, 1e-4f);
    check("source_halfH(3:2)",   source_halfH(3.0f/2.0f),  0.55470f, 1e-4f);

    check("genfish_r_src(60deg, tan60) -> 1", genfish_r_src(PI/3.0f, std::tan(PI/3.0f)), 1.0f, 1e-4f);

    check("ring_boundary axis +x",   ring_boundary(1.0f, 0.0f, 0.8f, 0.6f), 0.8f, 1e-5f);
    check("ring_boundary 45deg",     ring_boundary(0.70710678f, 0.70710678f, 0.8f, 0.6f), 0.84853f, 1e-4f);
```

- [ ] **Step 3: Build and run math_check**

```powershell
& 'F:\VisualStudio\VSCPP\MSBuild\Current\Bin\MSBuild.exe' 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\tests\math_check\math_check.vcxproj' /t:Rebuild /p:Configuration=Release /p:Platform=x64 /v:minimal /nologo
& 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\tests\math_check\x64\Release\math_check.exe'
```
Expected: `All math checks passed.` (now includes the new GenFisheye checks). If the math_check `.vcxproj` path differs, locate it with `Get-ChildItem -Recurse -Filter math_check.vcxproj`.

- [ ] **Step 4: Commit**

```powershell
cd 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX'
git add src/kernels/shared_math.h tests/math_check/math_check.cpp
git commit -m "feat(genfish): add equisolid + reprojection helpers with math_check coverage`n`nCo-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

### Task 2: Atomic backend + plugin swap (single-effect rewrite)

This is the breaking swap. All sub-steps land together so the project compiles only at the end. After this task the bundle contains exactly one effect, "Generative Fisheye".

**Files:**
- Rewrite: `src/kernels/CudaKernel.cu` (single kernel, drop the 5 old kernels)
- Rewrite: `src/kernels/OpenCLKernel.cpp` (single kernel + one wrapper)
- Create: `src/GenerativeFisheyePlugin.cpp`
- Modify: `src/kernels/shared_math.h` (remove now-dead funcs)
- Delete: `src/DomeLensCommon.cpp`, `src/DomeLensCommon.h`, `src/DomeLensFisheyePlugin.cpp`, `src/DomeLensSpherePlugin.cpp`
- Modify: `projects/DomeLens.vcxproj` (file list)

- [ ] **Step 1: Replace `src/kernels/CudaKernel.cu` entirely**

```c
#include <cuda_runtime.h>
#include "shared_math.h"

__global__ void GenFisheyeKernel(
    int W, int H,
    float sourceFovDeg, float circleScale, float centerX, float centerY,
    float circleEdgeSoftness, int ringStyle, float ringFalloff,
    int samplingMode, int superSample, float par,
    const float* input, float* output)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    const float PI = 3.14159265358979323846f;
    const float adisp  = ((float)W * par) / (float)H;
    const float thetaS = sourceFovDeg * 0.5f * (PI / 180.0f);
    const float K      = tanf(thetaS);
    const float halfW  = source_halfW(adisp);
    const float halfH  = source_halfH(adisp);
    const float Rc     = fmaxf(circleScale * adisp * 0.5f, 1e-4f);

    const int jitterN = (superSample == 0) ? 1 : (superSample == 1 ? 2 : 4);
    const float jStep = 1.0f / (float)jitterN;
    const float jHalf = jStep * 0.5f;

    float R = 0.f, G = 0.f, B = 0.f, A = 0.f;
    int samples = 0;

    for (int jy = 0; jy < jitterN; ++jy) {
        float py = ((float)y + jHalf + (float)jy * jStep) / (float)H;
        for (int jx = 0; jx < jitterN; ++jx) {
            float px = ((float)x + jHalf + (float)jx * jStep) / (float)W;

            float hx = (px - (0.5f + centerX)) * adisp;
            float hy = (py - (0.5f + centerY));
            float rho = sqrtf(hx*hx + hy*hy) / Rc;
            float aC = soft_alpha(rho, circleEdgeSoftness);  // 1 inside, 0 outside
            ++samples;
            if (aC <= 0.0f) continue;

            float phi = atan2f(hy, hx);
            float cosp = cosf(phi), sinp = sinf(phi);
            float theta = equisolid_inverse(rho);
            float r_src = genfish_r_src(theta, K);
            float u = r_src * cosp, v = r_src * sinp;

            float rr, gg, bb, br = 1.0f;
            bool inside = (fabsf(u) <= halfW && fabsf(v) <= halfH && theta < (PI*0.5f - 1e-3f));
            if (inside) {
                float sx = (u/halfW * 0.5f + 0.5f) * (float)W;
                float sy = (v/halfH * 0.5f + 0.5f) * (float)H;
                rr = sample_channel(input, W, H, sx, sy, 0, samplingMode);
                gg = sample_channel(input, W, H, sx, sy, 1, samplingMode);
                bb = sample_channel(input, W, H, sx, sy, 2, samplingMode);
            } else if (ringStyle == 1) {
                rr = gg = bb = 0.0f;
            } else {
                float r_bnd = ring_boundary(cosp, sinp, halfW, halfH);
                float r_mir = 2.0f * r_bnd - r_src;
                if (r_mir < 0.0f) r_mir = 0.0f;
                if (r_mir > r_bnd) r_mir = r_bnd;
                float theta_bnd = atanf(r_bnd * K);
                float rho_bnd = equisolid_forward(theta_bnd);
                float p = (rho - rho_bnd) / fmaxf(1.0f - rho_bnd, 1e-4f);
                if (p < 0.0f) p = 0.0f;
                if (p > 1.0f) p = 1.0f;
                float spreadPx = ringFalloff * p * 8.0f;
                float um = r_mir * cosp, vm = r_mir * sinp;
                float sxm = (um/halfW * 0.5f + 0.5f) * (float)W;
                float sym = (vm/halfH * 0.5f + 0.5f) * (float)H;
                float rs = 0.f, gs = 0.f, bs = 0.f; int n = 0;
                for (int k = -2; k <= 2; ++k) {
                    float ox = (float)k * spreadPx * cosp;
                    float oy = (float)k * spreadPx * sinp;
                    rs += sample_channel(input, W, H, sxm + ox, sym + oy, 0, samplingMode);
                    gs += sample_channel(input, W, H, sxm + ox, sym + oy, 1, samplingMode);
                    bs += sample_channel(input, W, H, sxm + ox, sym + oy, 2, samplingMode);
                    ++n;
                }
                float invn = 1.0f / (float)n;
                rr = rs * invn; gg = gs * invn; bb = bs * invn;
                br = 1.0f - ringFalloff * p;
            }

            R += rr * br; G += gg * br; B += bb * br; A += aC;
        }
    }

    float inv = (samples > 0) ? 1.0f / (float)samples : 0.0f;
    R *= inv; G *= inv; B *= inv; A *= inv;

    const int outIdx = (y * W + x) * 4;
    output[outIdx + 0] = R * A;
    output[outIdx + 1] = G * A;
    output[outIdx + 2] = B * A;
    output[outIdx + 3] = A;
}

extern "C" void RunGenFisheyeKernel(
    void* p_Stream, int W, int H,
    float sourceFovDeg, float circleScale, float centerX, float centerY,
    float circleEdgeSoftness, int ringStyle, float ringFalloff,
    int samplingMode, int superSample, float par,
    const float* input, float* output)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    GenFisheyeKernel<<<blocks, threads, 0, stream>>>(
        W, H, sourceFovDeg, circleScale, centerX, centerY,
        circleEdgeSoftness, ringStyle, ringFalloff,
        samplingMode, superSample, par, input, output);
}
```

- [ ] **Step 2: Replace `src/kernels/OpenCLKernel.cpp` entirely**

```cpp
#include <CL/cl.h>
#include <map>
#include <mutex>
#include <string>

const char* kDomeLensOpenCLSource = R"CLC(
inline float soft_alpha(float radial, float es) {
    float s = max(es, 0.001f);
    return clamp((1.0f - radial) / s, 0.0f, 1.0f);
}

inline float equisolid_inverse(float rho) {
    if (rho <= 0.0f) return 0.0f;
    if (rho >= 1.0f) rho = 1.0f;
    float SIN45 = 0.70710678118654752440f;
    float s = rho * SIN45;
    if (s > 1.0f) s = 1.0f;
    return 2.0f * asin(s);
}

inline float equisolid_forward(float theta) {
    float SIN45 = 0.70710678118654752440f;
    return sin(theta * 0.5f) / SIN45;
}

inline float source_halfW(float a) { return a / sqrt(a*a + 1.0f); }
inline float source_halfH(float a) { return 1.0f / sqrt(a*a + 1.0f); }

inline float genfish_r_src(float theta_out, float K) {
    float TMAX = 1.56207f;
    float t = (theta_out > TMAX) ? TMAX : theta_out;
    return tan(t) / max(K, 1e-6f);
}

inline float ring_boundary(float cosp, float sinp, float halfW, float halfH) {
    float ac = fabs(cosp), as = fabs(sinp);
    float bx = (ac > 1e-6f) ? halfW / ac : 1e30f;
    float by = (as > 1e-6f) ? halfH / as : 1e30f;
    return min(bx, by);
}

inline float sample_bilinear(__global const float* img, int W, int H, float fx, float fy, int c) {
    fx -= 0.5f; fy -= 0.5f;
    int x0 = (int)floor(fx); int x1 = x0 + 1;
    int y0 = (int)floor(fy); int y1 = y0 + 1;
    if (x0 < 0 || x1 >= W || y0 < 0 || y1 >= H) return 0.0f;
    float tx = fx - (float)x0;
    float ty = fy - (float)y0;
    int i00 = (y0*W + x0)*4 + c;
    int i10 = (y0*W + x1)*4 + c;
    int i01 = (y1*W + x0)*4 + c;
    int i11 = (y1*W + x1)*4 + c;
    return img[i00]*(1.f-tx)*(1.f-ty) + img[i10]*tx*(1.f-ty)
         + img[i01]*(1.f-tx)*ty       + img[i11]*tx*ty;
}

inline float mitchell_weight(float x) {
    x = fabs(x);
    float B = 1.0f/3.0f;
    float C = 1.0f/3.0f;
    float x2 = x*x, x3 = x2*x;
    if (x < 1.0f)
        return ((12.0f - 9.0f*B - 6.0f*C)*x3
              + (-18.0f + 12.0f*B + 6.0f*C)*x2
              + (6.0f - 2.0f*B)) / 6.0f;
    if (x < 2.0f)
        return ((-B - 6.0f*C)*x3
              + (6.0f*B + 30.0f*C)*x2
              + (-12.0f*B - 48.0f*C)*x
              + (8.0f*B + 24.0f*C)) / 6.0f;
    return 0.0f;
}

inline float sample_bicubic(__global const float* img, int W, int H, float fx, float fy, int c) {
    fx -= 0.5f; fy -= 0.5f;
    int ix = (int)floor(fx);
    int iy = (int)floor(fy);
    float dx = fx - (float)ix;
    float dy = fy - (float)iy;
    float sum = 0.0f;
    float wsum = 0.0f;
    for (int j = -1; j <= 2; ++j) {
        int yy = iy + j;
        if (yy < 0 || yy >= H) continue;
        float wy = mitchell_weight((float)j - dy);
        for (int i = -1; i <= 2; ++i) {
            int xx = ix + i;
            if (xx < 0 || xx >= W) continue;
            float wx = mitchell_weight((float)i - dx);
            float w = wx * wy;
            sum  += img[(yy*W + xx)*4 + c] * w;
            wsum += w;
        }
    }
    return (wsum > 1e-6f) ? sum / wsum : 0.0f;
}

inline float lanczos4_weight(float x) {
    x = fabs(x);
    if (x >= 4.0f) return 0.0f;
    if (x < 1e-6f) return 1.0f;
    float PI = 3.14159265358979323846f;
    float a = PI * x;
    float b = a * 0.25f;
    return (sin(a) / a) * (sin(b) / b);
}

inline float sample_lanczos4(__global const float* img, int W, int H, float fx, float fy, int c) {
    fx -= 0.5f; fy -= 0.5f;
    int ix = (int)floor(fx);
    int iy = (int)floor(fy);
    float dx = fx - (float)ix;
    float dy = fy - (float)iy;
    float sum = 0.0f;
    float wsum = 0.0f;
    for (int j = -3; j <= 4; ++j) {
        int yy = iy + j;
        if (yy < 0 || yy >= H) continue;
        float wy = lanczos4_weight((float)j - dy);
        for (int i = -3; i <= 4; ++i) {
            int xx = ix + i;
            if (xx < 0 || xx >= W) continue;
            float wx = lanczos4_weight((float)i - dx);
            float w = wx * wy;
            sum  += img[(yy*W + xx)*4 + c] * w;
            wsum += w;
        }
    }
    return (wsum > 1e-6f) ? sum / wsum : 0.0f;
}

inline float sample_channel(__global const float* img, int W, int H,
                            float fx, float fy, int c, int mode) {
    if (mode == 0) return sample_bilinear(img, W, H, fx, fy, c);
    if (mode == 1) return sample_bicubic (img, W, H, fx, fy, c);
    return sample_lanczos4(img, W, H, fx, fy, c);
}

__kernel void GenFisheyeKernel(
    int W, int H,
    float sourceFovDeg, float circleScale, float centerX, float centerY,
    float circleEdgeSoftness, int ringStyle, float ringFalloff,
    int samplingMode, int superSample, float par,
    __global const float* input, __global float* output)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= W || y >= H) return;

    float PI = 3.14159265358979323846f;
    float adisp  = ((float)W * par) / (float)H;
    float thetaS = sourceFovDeg * 0.5f * (PI / 180.0f);
    float K      = tan(thetaS);
    float halfW  = source_halfW(adisp);
    float halfH  = source_halfH(adisp);
    float Rc     = max(circleScale * adisp * 0.5f, 1e-4f);

    int jitterN = (superSample == 0) ? 1 : (superSample == 1 ? 2 : 4);
    float jStep = 1.0f / (float)jitterN;
    float jHalf = jStep * 0.5f;

    float R = 0.f, G = 0.f, B = 0.f, A = 0.f;
    int samples = 0;

    for (int jy = 0; jy < jitterN; ++jy) {
        float py = ((float)y + jHalf + (float)jy * jStep) / (float)H;
        for (int jx = 0; jx < jitterN; ++jx) {
            float px = ((float)x + jHalf + (float)jx * jStep) / (float)W;

            float hx = (px - (0.5f + centerX)) * adisp;
            float hy = (py - (0.5f + centerY));
            float rho = sqrt(hx*hx + hy*hy) / Rc;
            float aC = soft_alpha(rho, circleEdgeSoftness);
            ++samples;
            if (aC <= 0.0f) continue;

            float phi = atan2(hy, hx);
            float cosp = cos(phi), sinp = sin(phi);
            float theta = equisolid_inverse(rho);
            float r_src = genfish_r_src(theta, K);
            float u = r_src * cosp, v = r_src * sinp;

            float rr, gg, bb, br = 1.0f;
            bool inside = (fabs(u) <= halfW && fabs(v) <= halfH && theta < (PI*0.5f - 1e-3f));
            if (inside) {
                float sx = (u/halfW * 0.5f + 0.5f) * (float)W;
                float sy = (v/halfH * 0.5f + 0.5f) * (float)H;
                rr = sample_channel(input, W, H, sx, sy, 0, samplingMode);
                gg = sample_channel(input, W, H, sx, sy, 1, samplingMode);
                bb = sample_channel(input, W, H, sx, sy, 2, samplingMode);
            } else if (ringStyle == 1) {
                rr = gg = bb = 0.0f;
            } else {
                float r_bnd = ring_boundary(cosp, sinp, halfW, halfH);
                float r_mir = 2.0f * r_bnd - r_src;
                if (r_mir < 0.0f) r_mir = 0.0f;
                if (r_mir > r_bnd) r_mir = r_bnd;
                float theta_bnd = atan(r_bnd * K);
                float rho_bnd = equisolid_forward(theta_bnd);
                float p = (rho - rho_bnd) / max(1.0f - rho_bnd, 1e-4f);
                p = clamp(p, 0.0f, 1.0f);
                float spreadPx = ringFalloff * p * 8.0f;
                float um = r_mir * cosp, vm = r_mir * sinp;
                float sxm = (um/halfW * 0.5f + 0.5f) * (float)W;
                float sym = (vm/halfH * 0.5f + 0.5f) * (float)H;
                float rs = 0.f, gs = 0.f, bs = 0.f; int n = 0;
                for (int k = -2; k <= 2; ++k) {
                    float ox = (float)k * spreadPx * cosp;
                    float oy = (float)k * spreadPx * sinp;
                    rs += sample_channel(input, W, H, sxm + ox, sym + oy, 0, samplingMode);
                    gs += sample_channel(input, W, H, sxm + ox, sym + oy, 1, samplingMode);
                    bs += sample_channel(input, W, H, sxm + ox, sym + oy, 2, samplingMode);
                    ++n;
                }
                float invn = 1.0f / (float)n;
                rr = rs * invn; gg = gs * invn; bb = bs * invn;
                br = 1.0f - ringFalloff * p;
            }

            R += rr * br; G += gg * br; B += bb * br; A += aC;
        }
    }

    float inv = (samples > 0) ? 1.0f / (float)samples : 0.0f;
    R *= inv; G *= inv; B *= inv; A *= inv;

    int outIdx = (y * W + x) * 4;
    output[outIdx + 0] = R * A;
    output[outIdx + 1] = G * A;
    output[outIdx + 2] = B * A;
    output[outIdx + 3] = A;
}
)CLC";

namespace {
    struct KernelCache {
        cl_program program;
        cl_kernel  kernel;
    };
    std::map<cl_command_queue, KernelCache> g_cache;
    std::mutex g_cacheMutex;
}

static bool checkErr(cl_int err, const char* op) {
    (void)op;
    return err == CL_SUCCESS;
}

static KernelCache* getOrBuildKernelCache(cl_command_queue cmdQ) {
    std::lock_guard<std::mutex> lock(g_cacheMutex);
    auto it = g_cache.find(cmdQ);
    if (it != g_cache.end()) return &it->second;

    cl_context ctx = nullptr;
    clGetCommandQueueInfo(cmdQ, CL_QUEUE_CONTEXT, sizeof(ctx), &ctx, nullptr);
    cl_device_id dev = nullptr;
    clGetCommandQueueInfo(cmdQ, CL_QUEUE_DEVICE, sizeof(dev), &dev, nullptr);

    cl_int err = 0;
    const char* src = kDomeLensOpenCLSource;
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, nullptr, &err);
    if (!checkErr(err, "clCreateProgramWithSource")) return nullptr;

    err = clBuildProgram(prog, 1, &dev, "-cl-fast-relaxed-math -cl-mad-enable", nullptr, nullptr);
    if (!checkErr(err, "clBuildProgram")) { clReleaseProgram(prog); return nullptr; }

    cl_kernel k = clCreateKernel(prog, "GenFisheyeKernel", &err);
    if (!checkErr(err, "clCreateKernel")) { clReleaseProgram(prog); return nullptr; }

    KernelCache kc { prog, k };
    auto inserted = g_cache.emplace(cmdQ, kc);
    return &inserted.first->second;
}

extern "C" void RunGenFisheyeKernel_CL(
    void* p_CmdQ, int W, int H,
    float sourceFovDeg, float circleScale, float centerX, float centerY,
    float circleEdgeSoftness, int ringStyle, float ringFalloff,
    int samplingMode, int superSample, float par,
    const float* input, float* output)
{
    cl_command_queue cmdQ = static_cast<cl_command_queue>(p_CmdQ);
    KernelCache* kc = getOrBuildKernelCache(cmdQ);
    if (!kc) return;

    cl_mem inBuf  = (cl_mem)input;
    cl_mem outBuf = (cl_mem)output;

    cl_int err = 0;
    int i = 0;
    err |= clSetKernelArg(kc->kernel, i++, sizeof(int),    &W);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(int),    &H);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(float),  &sourceFovDeg);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(float),  &circleScale);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(float),  &centerX);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(float),  &centerY);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(float),  &circleEdgeSoftness);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(int),    &ringStyle);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(float),  &ringFalloff);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(int),    &samplingMode);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(int),    &superSample);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(float),  &par);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(cl_mem), &inBuf);
    err |= clSetKernelArg(kc->kernel, i++, sizeof(cl_mem), &outBuf);
    if (!checkErr(err, "clSetKernelArg")) return;

    size_t local[2]  = { 16, 16 };
    size_t global[2] = {
        ((size_t)W + local[0] - 1) / local[0] * local[0],
        ((size_t)H + local[1] - 1) / local[1] * local[1]
    };
    clEnqueueNDRangeKernel(cmdQ, kc->kernel, 2, nullptr, global, local, 0, nullptr, nullptr);
}
```

- [ ] **Step 3: Create `src/GenerativeFisheyePlugin.cpp`**

```cpp
#include <stdio.h>
#include <cmath>
#include <memory>

#include "ofxsImageEffect.h"
#include "ofxsInteract.h"
#include "ofxsMultiThread.h"
#include "ofxsProcessing.h"
#include "ofxsLog.h"
#include "kernels/shared_math.h"

#include <CL/cl.h>
#include <cuda_runtime.h>

#define kPluginName        "Generative Fisheye"
#define kPluginGrouping    "DomeLens"
#define kPluginDescription "Reproject wide footage into a 180-degree circular fisheye, synthesising the peripheral ring (radial mirror + falloff)."
#define kPluginIdentifier  "com.vibecoding.domelens.genfisheye"
#define kPluginVersionMajor 2
#define kPluginVersionMinor 0

#define kParamSourceLens      "sourceLens"
#define kParamCustomSourceFOV "customSourceFov"
#define kParamCircleScale     "circleScale"
#define kParamCenterX         "centerX"
#define kParamCenterY         "centerY"
#define kParamCircleEdgeSoft  "circleEdgeSoftness"
#define kParamRingStyle       "ringStyle"
#define kParamRingFalloff     "ringFalloff"
#define kParamSamplingMode    "samplingMode"
#define kParamSuperSample     "superSample"

// Preset diagonal FOV (degrees): 0 = iPhone Ultra Wide, 1 = iPhone Main, 2 = Custom.
static float presetFovDeg(int lensIdx, float customFov) {
    if (lensIdx == 0) return 120.0f;
    if (lensIdx == 1) return 84.0f;
    return customFov;
}

extern "C" void RunGenFisheyeKernel(
    void* p_Stream, int W, int H,
    float sourceFovDeg, float circleScale, float centerX, float centerY,
    float circleEdgeSoftness, int ringStyle, float ringFalloff,
    int samplingMode, int superSample, float par,
    const float* input, float* output);

extern "C" void RunGenFisheyeKernel_CL(
    void* p_CmdQ, int W, int H,
    float sourceFovDeg, float circleScale, float centerX, float centerY,
    float circleEdgeSoftness, int ringStyle, float ringFalloff,
    int samplingMode, int superSample, float par,
    const float* input, float* output);

////////////////////////////////////////////////////////////////////////////////
// Processor
////////////////////////////////////////////////////////////////////////////////

class GenFisheyeProcessor : public OFX::ImageProcessor {
public:
    explicit GenFisheyeProcessor(OFX::ImageEffect& p_Instance)
        : OFX::ImageProcessor(p_Instance), _srcImg(nullptr),
          _fov(120.f), _cscale(0.86f), _cx(0.f), _cy(0.f), _cedge(0.005f),
          _falloff(0.5f), _par(1.f), _ringStyle(0), _samplingMode(2), _superSample(1) {}

    virtual void processImagesCUDA() override;
    virtual void processImagesOpenCL() override;
    virtual void multiThreadProcessImages(OfxRectI p_ProcWindow) override;

    void setSrcImg(OFX::Image* p_SrcImg) { _srcImg = p_SrcImg; }
    void setParams(float fov, float cscale, float cx, float cy, float cedge,
                   int ringStyle, float falloff, int samplingMode, int superSample, float par) {
        _fov = fov; _cscale = cscale; _cx = cx; _cy = cy; _cedge = cedge;
        _ringStyle = ringStyle; _falloff = falloff;
        _samplingMode = samplingMode; _superSample = superSample; _par = par;
    }

private:
    OFX::Image* _srcImg;
    float _fov, _cscale, _cx, _cy, _cedge, _falloff, _par;
    int   _ringStyle, _samplingMode, _superSample;
};

void GenFisheyeProcessor::processImagesCUDA() {
    OfxRectI bounds = _srcImg->getBounds();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;
    const float* in  = static_cast<const float*>(_srcImg->getPixelData());
    float*       out = static_cast<float*>(_dstImg->getPixelData());
    RunGenFisheyeKernel(_pCudaStream, W, H, _fov, _cscale, _cx, _cy, _cedge,
                        _ringStyle, _falloff, _samplingMode, _superSample, _par, in, out);
}

void GenFisheyeProcessor::processImagesOpenCL() {
    OfxRectI bounds = _srcImg->getBounds();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;
    const float* in  = static_cast<const float*>(_srcImg->getPixelData());
    float*       out = static_cast<float*>(_dstImg->getPixelData());
    RunGenFisheyeKernel_CL(_pOpenCLCmdQ, W, H, _fov, _cscale, _cx, _cy, _cedge,
                           _ringStyle, _falloff, _samplingMode, _superSample, _par, in, out);
}

void GenFisheyeProcessor::multiThreadProcessImages(OfxRectI win) {
    OfxRectI bounds = _srcImg->getBounds();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;
    const float* src = static_cast<const float*>(_srcImg->getPixelData());

    const float PI = 3.14159265358979323846f;
    const float adisp  = ((float)W * _par) / (float)H;
    const float thetaS = _fov * 0.5f * (PI / 180.0f);
    const float K      = tanf(thetaS);
    const float halfW  = source_halfW(adisp);
    const float halfH  = source_halfH(adisp);
    const float Rc     = fmaxf(_cscale * adisp * 0.5f, 1e-4f);

    const int jitterN = (_superSample == 0) ? 1 : (_superSample == 1 ? 2 : 4);
    const float jStep = 1.0f / (float)jitterN;
    const float jHalf = jStep * 0.5f;

    for (int y = win.y1; y < win.y2; ++y) {
        if (_effect.abort()) break;
        float* dst = static_cast<float*>(_dstImg->getPixelAddress(win.x1, y));
        for (int x = win.x1; x < win.x2; ++x) {
            float R = 0, G = 0, B = 0, A = 0; int samples = 0;
            for (int jy = 0; jy < jitterN; ++jy) {
                float py = ((float)y + jHalf + (float)jy * jStep) / (float)H;
                for (int jx = 0; jx < jitterN; ++jx) {
                    float px = ((float)x + jHalf + (float)jx * jStep) / (float)W;
                    float hx = (px - (0.5f + _cx)) * adisp;
                    float hy = (py - (0.5f + _cy));
                    float rho = sqrtf(hx*hx + hy*hy) / Rc;
                    float aC = soft_alpha(rho, _cedge);
                    ++samples;
                    if (aC <= 0.0f) continue;

                    float phi = atan2f(hy, hx);
                    float cosp = cosf(phi), sinp = sinf(phi);
                    float theta = equisolid_inverse(rho);
                    float r_src = genfish_r_src(theta, K);
                    float u = r_src * cosp, v = r_src * sinp;

                    float rr, gg, bb, br = 1.0f;
                    bool inside = (fabsf(u) <= halfW && fabsf(v) <= halfH && theta < (PI*0.5f - 1e-3f));
                    if (inside) {
                        float sx = (u/halfW * 0.5f + 0.5f) * (float)W;
                        float sy = (v/halfH * 0.5f + 0.5f) * (float)H;
                        rr = sample_channel(src, W, H, sx, sy, 0, _samplingMode);
                        gg = sample_channel(src, W, H, sx, sy, 1, _samplingMode);
                        bb = sample_channel(src, W, H, sx, sy, 2, _samplingMode);
                    } else if (_ringStyle == 1) {
                        rr = gg = bb = 0.0f;
                    } else {
                        float r_bnd = ring_boundary(cosp, sinp, halfW, halfH);
                        float r_mir = 2.0f * r_bnd - r_src;
                        if (r_mir < 0.0f) r_mir = 0.0f;
                        if (r_mir > r_bnd) r_mir = r_bnd;
                        float theta_bnd = atanf(r_bnd * K);
                        float rho_bnd = equisolid_forward(theta_bnd);
                        float p = (rho - rho_bnd) / fmaxf(1.0f - rho_bnd, 1e-4f);
                        if (p < 0.0f) p = 0.0f;
                        if (p > 1.0f) p = 1.0f;
                        float spreadPx = _falloff * p * 8.0f;
                        float um = r_mir * cosp, vm = r_mir * sinp;
                        float sxm = (um/halfW * 0.5f + 0.5f) * (float)W;
                        float sym = (vm/halfH * 0.5f + 0.5f) * (float)H;
                        float rs = 0, gs = 0, bs = 0; int n = 0;
                        for (int k = -2; k <= 2; ++k) {
                            float ox = (float)k * spreadPx * cosp;
                            float oy = (float)k * spreadPx * sinp;
                            rs += sample_channel(src, W, H, sxm + ox, sym + oy, 0, _samplingMode);
                            gs += sample_channel(src, W, H, sxm + ox, sym + oy, 1, _samplingMode);
                            bs += sample_channel(src, W, H, sxm + ox, sym + oy, 2, _samplingMode);
                            ++n;
                        }
                        float invn = 1.0f / (float)n;
                        rr = rs * invn; gg = gs * invn; bb = bs * invn;
                        br = 1.0f - _falloff * p;
                    }
                    R += rr * br; G += gg * br; B += bb * br; A += aC;
                }
            }
            float inv = (samples > 0) ? 1.0f / (float)samples : 0.0f;
            R *= inv; G *= inv; B *= inv; A *= inv;
            dst[0] = R * A; dst[1] = G * A; dst[2] = B * A; dst[3] = A;
            dst += 4;
        }
    }
}

////////////////////////////////////////////////////////////////////////////////
// Plugin instance
////////////////////////////////////////////////////////////////////////////////

class GenFisheyePlugin : public OFX::ImageEffect {
public:
    explicit GenFisheyePlugin(OfxImageEffectHandle p_Handle);
    virtual void render(const OFX::RenderArguments& p_Args) override;
private:
    void setupAndProcess(GenFisheyeProcessor& p_Proc, const OFX::RenderArguments& p_Args);
    OFX::Clip* _dstClip;
    OFX::Clip* _srcClip;
    OFX::ChoiceParam* _sourceLens;
    OFX::DoubleParam* _customFov;
    OFX::DoubleParam* _circleScale;
    OFX::DoubleParam* _centerX;
    OFX::DoubleParam* _centerY;
    OFX::DoubleParam* _circleEdgeSoft;
    OFX::ChoiceParam* _ringStyle;
    OFX::DoubleParam* _ringFalloff;
    OFX::ChoiceParam* _samplingMode;
    OFX::ChoiceParam* _superSample;
};

GenFisheyePlugin::GenFisheyePlugin(OfxImageEffectHandle p_Handle)
    : OFX::ImageEffect(p_Handle)
{
    _dstClip = fetchClip(kOfxImageEffectOutputClipName);
    _srcClip = fetchClip(kOfxImageEffectSimpleSourceClipName);
    _sourceLens     = fetchChoiceParam(kParamSourceLens);
    _customFov      = fetchDoubleParam(kParamCustomSourceFOV);
    _circleScale    = fetchDoubleParam(kParamCircleScale);
    _centerX        = fetchDoubleParam(kParamCenterX);
    _centerY        = fetchDoubleParam(kParamCenterY);
    _circleEdgeSoft = fetchDoubleParam(kParamCircleEdgeSoft);
    _ringStyle      = fetchChoiceParam(kParamRingStyle);
    _ringFalloff    = fetchDoubleParam(kParamRingFalloff);
    _samplingMode   = fetchChoiceParam(kParamSamplingMode);
    _superSample    = fetchChoiceParam(kParamSuperSample);
}

void GenFisheyePlugin::render(const OFX::RenderArguments& p_Args) {
    if (_dstClip->getPixelDepth() != OFX::eBitDepthFloat ||
        _dstClip->getPixelComponents() != OFX::ePixelComponentRGBA) {
        OFX::throwSuiteStatusException(kOfxStatErrUnsupported);
    }
    GenFisheyeProcessor proc(*this);
    setupAndProcess(proc, p_Args);
}

void GenFisheyePlugin::setupAndProcess(GenFisheyeProcessor& p_Proc, const OFX::RenderArguments& p_Args) {
    std::unique_ptr<OFX::Image> dst(_dstClip->fetchImage(p_Args.time));
    std::unique_ptr<OFX::Image> src(_srcClip->fetchImage(p_Args.time));

    int lensIdx = 0, ringStyle = 0, samplingMode = 0, superSample = 0;
    double customFov, cscale, cx, cy, cedge, falloff;
    _sourceLens->getValueAtTime(p_Args.time, lensIdx);
    _customFov->getValueAtTime(p_Args.time, customFov);
    _circleScale->getValueAtTime(p_Args.time, cscale);
    _centerX->getValueAtTime(p_Args.time, cx);
    _centerY->getValueAtTime(p_Args.time, cy);
    _circleEdgeSoft->getValueAtTime(p_Args.time, cedge);
    _ringStyle->getValueAtTime(p_Args.time, ringStyle);
    _ringFalloff->getValueAtTime(p_Args.time, falloff);
    _samplingMode->getValueAtTime(p_Args.time, samplingMode);
    _superSample->getValueAtTime(p_Args.time, superSample);

    float fov = presetFovDeg(lensIdx, (float)customFov);
    float par = (float)_srcClip->getPixelAspectRatio();
    if (par <= 0.0f) par = 1.0f;

    p_Proc.setParams(fov, (float)cscale, (float)cx, (float)cy, (float)cedge,
                     ringStyle, (float)falloff, samplingMode, superSample, par);
    p_Proc.setDstImg(dst.get());
    p_Proc.setSrcImg(src.get());
    p_Proc.setRenderWindow(p_Args.renderWindow);
    p_Proc.setGPURenderArgs(p_Args);
    p_Proc.process();
}

////////////////////////////////////////////////////////////////////////////////
// Factory
////////////////////////////////////////////////////////////////////////////////

using namespace OFX;

class GenFisheyeFactory : public OFX::PluginFactoryHelper<GenFisheyeFactory> {
public:
    GenFisheyeFactory()
        : OFX::PluginFactoryHelper<GenFisheyeFactory>(kPluginIdentifier, kPluginVersionMajor, kPluginVersionMinor) {}
    virtual void load() {}
    virtual void unload() {}
    virtual void describe(OFX::ImageEffectDescriptor& p_Desc);
    virtual void describeInContext(OFX::ImageEffectDescriptor& p_Desc, OFX::ContextEnum p_Context);
    virtual OFX::ImageEffect* createInstance(OfxImageEffectHandle p_Handle, OFX::ContextEnum p_Context);
};

void GenFisheyeFactory::describe(OFX::ImageEffectDescriptor& p_Desc) {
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

void GenFisheyeFactory::describeInContext(OFX::ImageEffectDescriptor& p_Desc, OFX::ContextEnum /*p_Context*/) {
    OFX::ClipDescriptor* srcClip = p_Desc.defineClip(kOfxImageEffectSimpleSourceClipName);
    srcClip->addSupportedComponent(OFX::ePixelComponentRGBA);
    srcClip->setTemporalClipAccess(false);
    srcClip->setSupportsTiles(false);
    srcClip->setIsMask(false);

    OFX::ClipDescriptor* dstClip = p_Desc.defineClip(kOfxImageEffectOutputClipName);
    dstClip->addSupportedComponent(OFX::ePixelComponentRGBA);
    dstClip->setSupportsTiles(false);

    // ---- Page: Lens ----
    OFX::PageParamDescriptor* lensPage = p_Desc.definePageParam("Lens");
    {
        OFX::ChoiceParamDescriptor* c = p_Desc.defineChoiceParam(kParamSourceLens);
        c->setLabels("Source Lens", "Source Lens", "Source Lens");
        c->setHint("Diagonal field of view of the source footage. Used to reproject correctly.");
        c->appendOption("iPhone Ultra Wide (120 deg)"); // 0
        c->appendOption("iPhone Main (84 deg)");        // 1
        c->appendOption("Custom");                      // 2
        c->setDefault(0);
        lensPage->addChild(*c);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamCustomSourceFOV);
        p->setLabels("Custom Source FOV", "Custom Source FOV", "Custom Source FOV");
        p->setHint("Diagonal FOV in degrees. Used only when Source Lens = Custom.");
        p->setDefault(120.0);
        p->setRange(60.0, 180.0);
        p->setDisplayRange(60.0, 180.0);
        p->setIncrement(1.0);
        lensPage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamCircleScale);
        p->setLabels("Circle Scale", "Circle Scale", "Circle Scale");
        p->setHint("On-screen size of the fisheye circle (diameter as fraction of frame width). Screen size only; does not change the projection.");
        p->setDefault(0.86);
        p->setRange(0.3, 1.5);
        p->setDisplayRange(0.3, 1.5);
        p->setIncrement(0.01);
        lensPage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamCenterX);
        p->setLabels("Center X", "Center X", "Center X");
        p->setHint("Horizontal offset of the circle centre (fraction of frame width).");
        p->setDefault(0.0);
        p->setRange(-1.0, 1.0);
        p->setDisplayRange(-1.0, 1.0);
        p->setIncrement(0.001);
        lensPage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamCenterY);
        p->setLabels("Center Y", "Center Y", "Center Y");
        p->setHint("Vertical offset of the circle centre (fraction of frame height).");
        p->setDefault(0.0);
        p->setRange(-1.0, 1.0);
        p->setDisplayRange(-1.0, 1.0);
        p->setIncrement(0.001);
        lensPage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamCircleEdgeSoft);
        p->setLabels("Circle Edge Softness", "Circle Edge Softness", "Circle Edge Softness");
        p->setHint("Anti-aliasing width of the circle edge against the black surround.");
        p->setDefault(0.005);
        p->setRange(0.0, 0.05);
        p->setDisplayRange(0.0, 0.05);
        p->setIncrement(0.001);
        lensPage->addChild(*p);
    }

    // ---- Page: Ring ----
    OFX::PageParamDescriptor* ringPage = p_Desc.definePageParam("Ring");
    {
        OFX::ChoiceParamDescriptor* c = p_Desc.defineChoiceParam(kParamRingStyle);
        c->setLabels("Ring Style", "Ring Style", "Ring Style");
        c->setHint("How the synthesised peripheral ring is filled.");
        c->appendOption("Mirror"); // 0
        c->appendOption("Black");  // 1
        c->setDefault(0);
        ringPage->addChild(*c);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamRingFalloff);
        p->setLabels("Ring Falloff", "Ring Falloff", "Ring Falloff");
        p->setHint("Darken + soften of the synthetic ring toward the circle rim. 0 = mirror to rim, 1 = quick fade to black.");
        p->setDefault(0.5);
        p->setRange(0.0, 1.0);
        p->setDisplayRange(0.0, 1.0);
        p->setIncrement(0.01);
        ringPage->addChild(*p);
    }

    // ---- Page: Quality ----
    OFX::PageParamDescriptor* qualityPage = p_Desc.definePageParam("Quality");
    {
        OFX::ChoiceParamDescriptor* c = p_Desc.defineChoiceParam(kParamSamplingMode);
        c->setLabels("Sampling Mode", "Sampling Mode", "Sampling Mode");
        c->setHint("Pixel resampling kernel. Lanczos4 is sharpest, bilinear is fastest.");
        c->appendOption("Bilinear"); // 0
        c->appendOption("Bicubic");  // 1
        c->appendOption("Lanczos4"); // 2
        c->setDefault(2);
        qualityPage->addChild(*c);
    }
    {
        OFX::ChoiceParamDescriptor* c = p_Desc.defineChoiceParam(kParamSuperSample);
        c->setLabels("Supersampling", "Supersampling", "Supersampling");
        c->setHint("Anti-aliasing via stochastic super-sampling.");
        c->appendOption("Off"); // 0
        c->appendOption("2x");  // 1
        c->appendOption("4x");  // 2
        c->setDefault(1);       // 2x
        qualityPage->addChild(*c);
    }
}

OFX::ImageEffect* GenFisheyeFactory::createInstance(OfxImageEffectHandle p_Handle, OFX::ContextEnum /*p_Context*/) {
    return new GenFisheyePlugin(p_Handle);
}

void OFX::Plugin::getPluginIDs(OFX::PluginFactoryArray& p_FactoryArray) {
    static GenFisheyeFactory genFisheyeFactory;
    p_FactoryArray.push_back(&genFisheyeFactory);
}
```

- [ ] **Step 4: Remove now-dead functions from `src/kernels/shared_math.h`**

Delete these functions (their only callers are being deleted in this task): `compute_radial`, `compute_theta`, both `fisheye_project` overloads, `sphere_project`, `compute_band_gate`, `gaussian_weight`, `bloom_threshold_softknee`. Keep: `soft_alpha`, `sample_bilinear`, `mitchell_weight`, `sample_bicubic`, `lanczos4_weight`, `sample_lanczos4`, `sample_channel`, and the six GenFisheye helpers added in Task 1.

- [ ] **Step 5: Delete the four old source files**

```powershell
cd 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX'
git rm src/DomeLensCommon.cpp src/DomeLensCommon.h src/DomeLensFisheyePlugin.cpp src/DomeLensSpherePlugin.cpp
```

- [ ] **Step 6: Update `projects/DomeLens.vcxproj` file list**

In the `<ItemGroup>` containing `ClCompile` entries, replace the three old plugin/common lines:
```xml
    <ClCompile Include="..\src\DomeLensCommon.cpp" />
    <ClCompile Include="..\src\DomeLensFisheyePlugin.cpp" />
    <ClCompile Include="..\src\DomeLensSpherePlugin.cpp" />
```
with the single new file:
```xml
    <ClCompile Include="..\src\GenerativeFisheyePlugin.cpp" />
```
And delete the now-stale include group entirely:
```xml
  <ItemGroup>
    <ClInclude Include="..\src\DomeLensCommon.h" />
  </ItemGroup>
```
Leave the OpenCL `ClCompile`, the `CudaCompile` for `CudaKernel.cu`, and all OFX support-library entries unchanged.

- [ ] **Step 7: Full rebuild**

Run the build command from the plan header. Expected: 0 errors, `DomeLens.dll` produced, `Creating bundle...`, `已复制 1 个文件。`. If link errors mention old `RunDomeLens*` symbols, a leftover reference was missed — grep the tree: `Select-String -Path src\*.cpp,src\kernels\*.cpp,src\kernels\*.cu -Pattern 'RunDomeLens'` should return nothing.

- [ ] **Step 8: Commit**

```powershell
cd 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX'
git add -A
git commit -m "feat(genfish): single-effect Generative Fisheye, replace pow Fisheye + Taylor Sphere`n`nCo-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

### Task 3: Visual validation in Resolve (user-driven)

**Files:** none (manual).

- [ ] **Step 1: Install the bundle (user)**

Copy `projects\x64\Release\DomeLens.ofx.bundle` to `%APPDATA%\OFX\Plugins\` (delete any old `DomeLens.ofx.bundle` there first, since the effect set changed). Restart Resolve.

- [ ] **Step 2: Visual check (user)**

On an iPhone Ultra Wide clip, apply OpenFX > DomeLens > Generative Fisheye. Confirm: round circle with black surround; centre shows real footage with fisheye bend; outer ring filled by mirror + darkening; `Circle Scale` resizes the circle without changing the bend; `Source Lens` / `Ring Falloff` behave. Test a 4:3 and 2.39:1 clip to confirm no black wedges from aspect handling. The user signs off before Task 4.

---

### Task 4: Finalisation — docstring, README, version, tag

**Files:**
- Modify: `tests/cross_backend/compare_backends.py` (docstring only)
- Modify: `README.md`
- Tag: `v2.0.0`

- [ ] **Step 1: Update `compare_backends.py` docstring**

The script is plugin-agnostic (compares `cuda.png`/`opencl.png`/`cpu.png` in a directory) and needs no code change. Update the module docstring's lines 3-4 and step 1 wording from "both DomeLens Fisheye and DomeLens Sphere" / "drop the DomeLens effect (Fisheye OR Sphere)" to refer to the single "Generative Fisheye" effect.

- [ ] **Step 2: Update `README.md`**

Replace the effect/parameter documentation to describe the single Generative Fisheye effect: the 10 parameters (Source Lens, Custom Source FOV, Circle Scale, Center X/Y, Circle Edge Softness, Ring Style, Ring Falloff, Sampling Mode, Supersampling), output fixed 180° equisolid, plugin id `com.vibecoding.domelens.genfisheye`, and a note that v2.0.0 removes the old Fisheye/Sphere effects (delete old bundle before upgrading). Keep the build/install sections.

- [ ] **Step 3: Commit + tag**

```powershell
cd 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX'
git add tests/cross_backend/compare_backends.py README.md
git commit -m "docs: Generative Fisheye README + cross-backend docstring (v2.0.0)`n`nCo-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
git tag v2.0.0
```

- [ ] **Step 4 (optional, user): cross-backend parity**

Per `compare_backends.py` header, render one frame each in CUDA / OpenCL / CPU mode to a directory, then:
```powershell
python 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\tests\cross_backend\compare_backends.py' --dir <out>
```
Expected: all pairs `[OK]` within 2/255.

---

## Self-Review

**1. Spec coverage:**
- Decision 1 (full C geometry, black outside) → Task 2 kernel/CPU (circle crop via `soft_alpha`, ring synthesis). ✓
- Decision 2 (equisolid only) → `equisolid_inverse`/`equisolid_forward` (Task 1). ✓
- Decision 3 (lens preset + output fixed 180°) → `presetFovDeg`, `Source Lens`/`Custom Source FOV`; 180° baked into equisolid helpers. ✓
- Decision 4 (Circle Scale decoupled, default 0.86) → `Rc = circleScale*adisp*0.5`, projection independent. ✓
- Decision 5 (mirror + darken/soften) → ring branch in Task 2. ✓
- Decision 6 (replace both, reuse scaffolding) → Task 2 deletes old files, single factory, reuses samplers. ✓
- Decision 7 (rectilinear→equisolid) → `genfish_r_src` + hit test. ✓
- Dynamic aspect (4:3/3:2/PAR) → `source_halfW/H(adisp)` from `_srcClip->getPixelAspectRatio()`. ✓
- Files: new `GenerativeFisheyePlugin.cpp`, modified kernels + shared_math + vcxproj, deleted 4 files. ✓
- Testing: math_check (Task 1), cross-backend (Task 4), Resolve visual (Task 3). ✓
- Plugin identity `com.vibecoding.domelens.genfisheye`, v2.0.0, bundle name unchanged. ✓

**2. Placeholder scan:** No TBD/TODO. Every code step shows full code. README step describes exact content to write (acceptable — prose doc). ✓

**3. Type consistency:** `RunGenFisheyeKernel` / `RunGenFisheyeKernel_CL` signatures identical across CUDA wrapper, OpenCL wrapper, and plugin forward decls (W,H,sourceFovDeg,circleScale,centerX,centerY,circleEdgeSoftness,ringStyle,ringFalloff,samplingMode,superSample,par,input,output). Param IDs (`kParam*`) consistent between `describeInContext` and `GenFisheyePlugin` fetches. `setParams` argument order matches both call sites. Helper names (`equisolid_inverse`, `equisolid_forward`, `source_halfW`, `source_halfH`, `genfish_r_src`, `ring_boundary`, `sample_channel`, `soft_alpha`) identical in shared_math.h (CUDA/CPU) and mirrored in the OpenCL string. ✓
