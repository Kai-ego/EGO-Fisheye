# Generative Fisheye — CA Refinement + Ghosting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the Optics CA edge-aware + purple-leaning, and add a content-driven soft-disc lens-flare ghost pass, on top of the v2.1.0 GenFisheye optical layer.

**Architecture:** Three backends kept identical — CUDA (`src/kernels/CudaKernel.cu`), OpenCL string (`src/kernels/OpenCLKernel.cpp`), CPU (`src/GenerativeFisheyePlugin.cpp`). New pure math lives in `src/kernels/shared_math.h` (CUDA+CPU) mirrored as inline funcs in the OpenCL string, and is unit-tested by `tests/math_check/math_check.cpp`. CA changes are inside the existing screen-space Optics pass. Ghosting adds one gather+composite pass that reuses the (now rim-mask-free) shared bright-extraction buffer.

**Tech Stack:** OpenFX 1.4, DaVinci Resolve OFX SDK, CUDA 12.6, OpenCL, MSVC v143, MSBuild.

---

## Critical conventions (read before any task)

- **Build the bundle (CUDA+OpenCL+CPU+plugin):** PowerShell tool, never Bash (`/t:` gets mangled):
  ```
  & 'F:\VisualStudio\VSCPP\MSBuild\Current\Bin\MSBuild.exe' 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLens.sln' /t:Build /p:Configuration=Release /p:Platform=x64 /m
  ```
  Expected: `Build succeeded`, `0 Error(s)`. Harmless warnings only: C4819 (UTF-8 comments), C4101, C4996.
- **math_check is NOT in DomeLens.sln.** After editing `shared_math.h` you MUST separately build and run it, or breakage is silent:
  ```
  & 'F:\VisualStudio\VSCPP\MSBuild\Current\Bin\MSBuild.exe' 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\tests\math_check\math_check.vcxproj' /t:Build /p:Configuration=Release /p:Platform=x64
  & 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\tests\math_check\x64\Release\math_check.exe'
  ```
  Expected: `All math checks passed.`
- **Three-backend parity is mandatory.** Any formula added to `shared_math.h` must be replicated verbatim (syntax-adjusted) in the OpenCL string. CUDA `#include`s `shared_math.h` directly; OpenCL cannot, so it has hand-copied inline twins.
- **Do NOT copy the bundle to the Resolve install path.** After a successful build, give the user the copy command and let them install + verify visually.
- **Do NOT bump `kPluginVersionMinor`** (currently 2.0). The project tracks real version via git tags; changing the OFX version makes Resolve treat it as a new plugin and drop saved settings.

---

## File structure (what changes, and why)

- `src/kernels/shared_math.h` — **+8 pure helpers** (CA: `rgb_luma`, `luma_px`, `edge_gate`, `ca_spectral_offset`, `ca_spectral_weight`; ghost: `ghost_scale`, `ghost_tint`, `ghost_weight`). One responsibility: branch-free testable math.
- `tests/math_check/math_check.cpp` — **+ checks** for all 8 helpers.
- `src/kernels/CudaKernel.cu` — Optics kernel rewritten (edge gate + purple spectral); halo extract loses rim mask; halo BlurVComposite gains rim mask; **+`GenFisheyeGhostCompositeKernel`** + wrapper.
- `src/kernels/OpenCLKernel.cpp` — same edits in the kernel string + inline helper twins; **+ ghost kernel string**, **+`ghost_composite_kernel`** in `KernelCache`, **+`RunGenFisheyeGhostComposite_CL`**.
- `src/GenerativeFisheyePlugin.cpp` — `cpuOptics` rewrite; `cpuHaloExtract`/`cpuHaloBlurVComposite` rim-mask move; **+`cpuGhostComposite`**; **+ Ghost Strength param** (define/fetch/getValue/setParams/member); Halo page renamed "Glow / Flare"; dispatch branches for ghost in all three `processImages*`.

---

## Task 1: shared_math helpers + math_check

**Files:**
- Modify: `src/kernels/shared_math.h` (append before `#endif`)
- Modify: `tests/math_check/math_check.cpp`

- [ ] **Step 1: Add the 8 helpers to `shared_math.h`**

Insert immediately before the final `#endif // DOMELENS_SHARED_MATH_H` line:

```c
// ============================================================================
// CA refinement + ghosting helpers (v2.2.0).
// ============================================================================

// BT.601 luma from straight RGB.
DLF_DEV_HOST float rgb_luma(float r, float g, float b) {
    return 0.299f*r + 0.587f*g + 0.114f*b;
}

// Luma at an integer pixel (edge-clamped). Reads 4-channel RGBA*.
DLF_DEV_HOST float luma_px(const float* img, int W, int H, int xi, int yi) {
    if (xi < 0) xi = 0; if (xi >= W) xi = W - 1;
    if (yi < 0) yi = 0; if (yi >= H) yi = H - 1;
    int idx = (yi*W + xi)*4;
    return rgb_luma(img[idx], img[idx+1], img[idx+2]);
}

// Edge gate from a local luma gradient magnitude: 0 in flat regions, ramps to
// 1 at strong edges. Constants tuned for central-difference gradients in luma.
DLF_DEV_HOST float edge_gate(float gradMag) {
    const float LO = 0.02f, HI = 0.25f;
    float t = (gradMag - LO) / (HI - LO);
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    return t * t * (3.0f - 2.0f * t);
}

// Spectral CA radial offset for normalised wavelength s in [0,1]
// (0 = violet, 1 = red). Violet-biased: short wavelengths refract more, so the
// fringe leans magenta/violet rather than a symmetric rainbow.
DLF_DEV_HOST float ca_spectral_offset(float s, float spread) {
    float u = s - 0.5f;
    float disp = (u < 0.0f) ? u * 2.6f : u * 2.0f;
    return disp * spread;
}

// Spectral CA per-channel weight at wavelength s. c: 0=R (peak s=1),
// 1=G (narrowed, peak s=0.55), 2=B (peak s=0). Green is narrowed so the fringe
// is less green-dominated -> purple leaning. Caller normalises by sum.
DLF_DEV_HOST float ca_spectral_weight(float s, int c) {
    float center = (c == 0) ? 1.0f : (c == 1) ? 0.55f : 0.0f;
    float slope  = (c == 1) ? 4.0f : 3.0f;
    float w = 1.0f - slope * fabsf(s - center);
    return (w < 0.0f) ? 0.0f : w;
}

// Ghost i position along the centre line, as a fraction of the
// (centre - pixel) vector. 5 hardcoded reflections. Index clamped.
DLF_DEV_HOST float ghost_scale(int i) {
    const float S[5] = { -0.5f, -0.25f, 0.35f, 0.6f, 1.3f };
    if (i < 0) i = 0; if (i > 4) i = 4;
    return S[i];
}

// Ghost i colour tint, channel c (0=R,1=G,2=B). Subtle warm/cool alternation.
DLF_DEV_HOST float ghost_tint(int i, int c) {
    const float T[5][3] = {
        { 1.00f, 0.85f, 0.70f },
        { 0.70f, 0.85f, 1.00f },
        { 1.00f, 0.90f, 0.80f },
        { 0.80f, 0.90f, 1.00f },
        { 1.00f, 0.80f, 0.90f }
    };
    if (i < 0) i = 0; if (i > 4) i = 4;
    if (c < 0) c = 0; if (c > 2) c = 2;
    return T[i][c];
}

// Ghost i brightness falloff weight.
DLF_DEV_HOST float ghost_weight(int i) {
    const float Wt[5] = { 0.60f, 0.50f, 0.70f, 0.50f, 0.35f };
    if (i < 0) i = 0; if (i > 4) i = 4;
    return Wt[i];
}
```

- [ ] **Step 2: Add checks to `math_check.cpp`**

Insert after the last optical-post-fx check (after the `halo_bright(0.9,0.75)` line, before the `if (g_failures == 0)` block):

```cpp
    // ---- CA refinement helpers (v2.2.0) ----
    check("rgb_luma(1,1,1) -> 1",            rgb_luma(1.0f,1.0f,1.0f), 1.0f, 1e-6f);
    check("rgb_luma(1,0,0) -> 0.299",        rgb_luma(1.0f,0.0f,0.0f), 0.299f, 1e-6f);
    check("edge_gate(0) -> 0",               edge_gate(0.0f), 0.0f, 1e-6f);
    check("edge_gate(0.5) -> 1 (saturates)", edge_gate(0.5f), 1.0f, 1e-6f);
    check("edge_gate midpoint -> 0.5",       edge_gate(0.135f), 0.5f, 1e-3f);
    // Violet-biased dispersion: |offset(violet)| > |offset(red)|.
    check("ca_spectral_offset(1,10) -> +10", ca_spectral_offset(1.0f,10.0f), 10.0f, 1e-4f);
    check("ca_spectral_offset(0,10) -> -13", ca_spectral_offset(0.0f,10.0f), -13.0f, 1e-4f);
    check("ca_spectral_offset(0.5,10) -> 0", ca_spectral_offset(0.5f,10.0f), 0.0f, 1e-6f);
    check("ca_spectral_weight(1,R) -> 1",    ca_spectral_weight(1.0f,0), 1.0f, 1e-6f);
    check("ca_spectral_weight(0,B) -> 1",    ca_spectral_weight(0.0f,2), 1.0f, 1e-6f);
    check("ca_spectral_weight(0.55,G) -> 1", ca_spectral_weight(0.55f,1), 1.0f, 1e-6f);
    check("ca_spectral_weight(0.8,G) -> 0",  ca_spectral_weight(0.8f,1), 0.0f, 1e-6f);

    // ---- Ghost helpers (v2.2.0) ----
    check("ghost_scale(0) -> -0.5",          ghost_scale(0), -0.5f, 1e-6f);
    check("ghost_scale(4) -> 1.3",           ghost_scale(4), 1.3f, 1e-6f);
    check("ghost_scale(9) clamps to 1.3",    ghost_scale(9), 1.3f, 1e-6f);
    check("ghost_tint(0,R) -> 1.0",          ghost_tint(0,0), 1.0f, 1e-6f);
    check("ghost_tint(1,R) -> 0.7",          ghost_tint(1,0), 0.7f, 1e-6f);
    check("ghost_tint(4,B) -> 0.9",          ghost_tint(4,2), 0.9f, 1e-6f);
    check("ghost_weight(0) -> 0.6",          ghost_weight(0), 0.6f, 1e-6f);
    check("ghost_weight(4) -> 0.35",         ghost_weight(4), 0.35f, 1e-6f);
```

Note on `edge_gate midpoint`: smoothstep returns 0.5 where the normalised `t=0.5`, i.e. `gradMag = LO + 0.5*(HI-LO) = 0.02 + 0.5*0.23 = 0.135`.
Note on `luma_px`: needs an image buffer; it is exercised indirectly via the kernels, so no standalone check (keeping math_check buffer-free for these two — `rgb_luma` covers the arithmetic).

- [ ] **Step 3: Build + run math_check**

```
& 'F:\VisualStudio\VSCPP\MSBuild\Current\Bin\MSBuild.exe' 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\tests\math_check\math_check.vcxproj' /t:Build /p:Configuration=Release /p:Platform=x64
& 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\tests\math_check\x64\Release\math_check.exe'
```
Expected: every new line `[ OK ]`, final `All math checks passed.`

- [ ] **Step 4: Confirm main bundle still builds** (shared_math.h is included by CUDA + CPU)

```
& 'F:\VisualStudio\VSCPP\MSBuild\Current\Bin\MSBuild.exe' 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLens.sln' /t:Build /p:Configuration=Release /p:Platform=x64 /m
```
Expected: `Build succeeded`, `0 Error(s)`.

- [ ] **Step 5: Commit**

```
git add src/kernels/shared_math.h tests/math_check/math_check.cpp
git commit -m "feat(genfish): CA + ghost shared_math helpers with math_check"
```

---

## Task 2: CA refinement — edge gating + purple spectral (all 3 backends)

Rewrite the body of the Optics kernel so the chromatic shift is blended by an edge mask (flat regions keep pure edge-blur, no colour shift) and the Spectral path uses the violet-biased offset/weights. Edge blur is NOT gated — it stays a uniform rim resolution falloff.

**Files:**
- Modify: `src/kernels/CudaKernel.cu` (`GenFisheyeOpticsKernel`, lines ~141-185)
- Modify: `src/kernels/OpenCLKernel.cpp` (`GenFisheyeOpticsKernel` in the string + add inline `rgb_luma`/`luma_px`/`edge_gate`/`ca_spectral_offset`/`ca_spectral_weight` twins)
- Modify: `src/GenerativeFisheyePlugin.cpp` (`cpuOptics`, lines ~431-477)

- [ ] **Step 1: CUDA — replace the `rr,gg,bb` computation block in `GenFisheyeOpticsKernel`**

Replace everything from `float fx=(float)x+0.5f, fy=(float)y+0.5f;` down to the line before `float aa = sample_channel(...)` with:

```c
    float fx=(float)x+0.5f, fy=(float)y+0.5f;

    // Local luma gradient (central differences) -> edge gate. CA only fringes
    // at edges; flat regions stay clean.
    float lXp = luma_px(base, W, H, x+1, y);
    float lXm = luma_px(base, W, H, x-1, y);
    float lYp = luma_px(base, W, H, x, y+1);
    float lYm = luma_px(base, W, H, x, y-1);
    float gx = (lXp - lXm) * 0.5f, gy = (lYp - lYm) * 0.5f;
    float eMask = edge_gate(sqrtf(gx*gx + gy*gy));

    // Edge-blur-only targets (eMask -> 0): pure radial blur, no colour shift.
    float r0 = gauss_disk(base, W, H, fx, fy, 0, blurPx);
    float g0 = gauss_disk(base, W, H, fx, fy, 1, blurPx);
    float b0 = gauss_disk(base, W, H, fx, fy, 2, blurPx);

    float rr, gg, bb;
    if (caMode == 0) {
        // Simple: R/B split at the CA radial offset, edge-gated.
        float rS = gauss_disk(base, W, H, fx+caPx*cosp, fy+caPx*sinp, 0, blurPx);
        float bS = gauss_disk(base, W, H, fx-caPx*cosp, fy-caPx*sinp, 2, blurPx);
        rr = r0 + (rS - r0) * eMask;
        gg = g0;
        bb = b0 + (bS - b0) * eMask;
    } else {
        // Spectral: 9 violet-biased taps; edge blur widens the spread.
        const int N = 9;
        float spread = caPx + blurPx;
        float sR=0.f,sG=0.f,sB=0.f,swR=0.f,swG=0.f,swB=0.f;
        for (int i=0;i<N;++i){
            float s = (float)i/(float)(N-1);
            float off = ca_spectral_offset(s, spread);
            float wR = ca_spectral_weight(s, 0);
            float wG = ca_spectral_weight(s, 1);
            float wB = ca_spectral_weight(s, 2);
            float sx2=fx+off*cosp, sy2=fy+off*sinp;
            sR+=wR*sample_channel(base,W,H,sx2,sy2,0,0); swR+=wR;
            sG+=wG*sample_channel(base,W,H,sx2,sy2,1,0); swG+=wG;
            sB+=wB*sample_channel(base,W,H,sx2,sy2,2,0); swB+=wB;
        }
        float rSpec=(swR>1e-6f)?sR/swR:0.f;
        float gSpec=(swG>1e-6f)?sG/swG:0.f;
        float bSpec=(swB>1e-6f)?sB/swB:0.f;
        rr = r0 + (rSpec - r0) * eMask;
        gg = g0 + (gSpec - g0) * eMask;
        bb = b0 + (bSpec - b0) * eMask;
    }
```

(Leave the existing `float aa = sample_channel(base,W,H,fx,fy,3,0);` and the `out[...]` writes unchanged.)

- [ ] **Step 2: Build the bundle, confirm CUDA compiles**

```
& 'F:\VisualStudio\VSCPP\MSBuild\Current\Bin\MSBuild.exe' 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLens.sln' /t:Build /p:Configuration=Release /p:Platform=x64 /m
```
Expected: `0 Error(s)`.

- [ ] **Step 3: OpenCL — add the 5 inline helper twins**

In `src/kernels/OpenCLKernel.cpp`, inside the `R"CLC(...)"` string, immediately after the existing `inline float fx_ramp(...)` block (around line 160), add:

```c
inline float rgb_luma(float r, float g, float b) {
    return 0.299f*r + 0.587f*g + 0.114f*b;
}

inline float luma_px(__global const float* img, int W, int H, int xi, int yi) {
    if (xi < 0) xi = 0; if (xi >= W) xi = W - 1;
    if (yi < 0) yi = 0; if (yi >= H) yi = H - 1;
    int idx = (yi*W + xi)*4;
    return rgb_luma(img[idx], img[idx+1], img[idx+2]);
}

inline float edge_gate(float gradMag) {
    float LO = 0.02f, HI = 0.25f;
    float t = (gradMag - LO) / (HI - LO);
    t = clamp(t, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline float ca_spectral_offset(float s, float spread) {
    float u = s - 0.5f;
    float disp = (u < 0.0f) ? u * 2.6f : u * 2.0f;
    return disp * spread;
}

inline float ca_spectral_weight(float s, int c) {
    float center = (c == 0) ? 1.0f : (c == 1) ? 0.55f : 0.0f;
    float slope  = (c == 1) ? 4.0f : 3.0f;
    float w = 1.0f - slope * fabs(s - center);
    return (w < 0.0f) ? 0.0f : w;
}
```

- [ ] **Step 4: OpenCL — replace the matching block in the `GenFisheyeOpticsKernel` string**

Replace from `float fx=(float)x+0.5f, fy=(float)y+0.5f;` down to before `float aa = sample_channel(base,W,H,fx,fy,3,0);` with the same logic as Step 1, but OpenCL-syntax (`sqrt`/`fabs`, no `f` on `sqrtf`):

```c
    float fx=(float)x+0.5f, fy=(float)y+0.5f;

    float lXp = luma_px(base, W, H, x+1, y);
    float lXm = luma_px(base, W, H, x-1, y);
    float lYp = luma_px(base, W, H, x, y+1);
    float lYm = luma_px(base, W, H, x, y-1);
    float gx = (lXp - lXm) * 0.5f, gy = (lYp - lYm) * 0.5f;
    float eMask = edge_gate(sqrt(gx*gx + gy*gy));

    float r0 = gauss_disk(base, W, H, fx, fy, 0, blurPx);
    float g0 = gauss_disk(base, W, H, fx, fy, 1, blurPx);
    float b0 = gauss_disk(base, W, H, fx, fy, 2, blurPx);

    float rr, gg, bb;
    if (caMode == 0) {
        float rS = gauss_disk(base, W, H, fx+caPx*cosp, fy+caPx*sinp, 0, blurPx);
        float bS = gauss_disk(base, W, H, fx-caPx*cosp, fy-caPx*sinp, 2, blurPx);
        rr = r0 + (rS - r0) * eMask;
        gg = g0;
        bb = b0 + (bS - b0) * eMask;
    } else {
        const int N = 9;
        float spread = caPx + blurPx;
        float sR=0.f,sG=0.f,sB=0.f,swR=0.f,swG=0.f,swB=0.f;
        for (int i=0;i<N;++i){
            float s = (float)i/(float)(N-1);
            float off = ca_spectral_offset(s, spread);
            float wR = ca_spectral_weight(s, 0);
            float wG = ca_spectral_weight(s, 1);
            float wB = ca_spectral_weight(s, 2);
            float sx2=fx+off*cosp, sy2=fy+off*sinp;
            sR+=wR*sample_channel(base,W,H,sx2,sy2,0,0); swR+=wR;
            sG+=wG*sample_channel(base,W,H,sx2,sy2,1,0); swG+=wG;
            sB+=wB*sample_channel(base,W,H,sx2,sy2,2,0); swB+=wB;
        }
        float rSpec=(swR>1e-6f)?sR/swR:0.f;
        float gSpec=(swG>1e-6f)?sG/swG:0.f;
        float bSpec=(swB>1e-6f)?sB/swB:0.f;
        rr = r0 + (rSpec - r0) * eMask;
        gg = g0 + (gSpec - g0) * eMask;
        bb = b0 + (bSpec - b0) * eMask;
    }
```

- [ ] **Step 5: CPU — mirror in `cpuOptics`**

In `src/GenerativeFisheyePlugin.cpp`, replace the body of `cpuOptics` from `float fx = (float)x + 0.5f, fy = (float)y + 0.5f;` down to before `float aa = sample_channel(base, W, H, fx, fy, 3, 0);` with the Step 1 CUDA logic verbatim (it uses `const float*` and `sqrtf`/`fabsf`, identical to CUDA host code). `luma_px` resolves to the `shared_math.h` (non-`__global`) version.

- [ ] **Step 6: Build the bundle**

```
& 'F:\VisualStudio\VSCPP\MSBuild\Current\Bin\MSBuild.exe' 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLens.sln' /t:Build /p:Configuration=Release /p:Platform=x64 /m
```
Expected: `0 Error(s)`.

- [ ] **Step 7: Commit**

```
git add src/kernels/CudaKernel.cu src/kernels/OpenCLKernel.cpp src/GenerativeFisheyePlugin.cpp
git commit -m "feat(genfish): edge-gated + violet-biased spectral CA"
```

---

## Task 3: Move halo rim gate from extract to composite (shared-extract prep)

The bright extraction must serve ghosts (which sample bright sources anywhere in the circle), so the rim gate (`halo_rim_mask`) is removed from extraction and re-applied in the halo BlurVComposite. **Visual checkpoint: the halo should look essentially identical after this task** — this is a refactor, not a feature change.

**Files:**
- Modify: `src/kernels/CudaKernel.cu` (`GenFisheyeHaloExtractKernel`, `GenFisheyeHaloBlurVCompositeKernel`)
- Modify: `src/kernels/OpenCLKernel.cpp` (same two kernels in the string)
- Modify: `src/GenerativeFisheyePlugin.cpp` (`cpuHaloExtract`, `cpuHaloBlurVComposite`)

- [ ] **Step 1: CUDA extract — drop the rim mask**

In `GenFisheyeHaloExtractKernel`, change the `factor` line so it no longer multiplies by `halo_rim_mask(rho)`. The `rho`/`adisp`/`Rc` computation becomes unused — delete it too. New body after `if (x >= W || y >= H) return;`:

```c
    int idx = (y * W + x) * 4;
    float luma = rgb_luma(base[idx], base[idx+1], base[idx+2]);
    float factor = halo_bright(luma, threshold);
    halo_src[idx+0] = base[idx+0] * factor;
    halo_src[idx+1] = base[idx+1] * factor;
    halo_src[idx+2] = base[idx+2] * factor;
    halo_src[idx+3] = factor;
```
(Remove the `circleScale`/`par` usage in the body; keep them in the signature — the wrapper and OpenCL arg order stay stable, and they are still used by other kernels.)

- [ ] **Step 2: CUDA composite — apply the rim mask to the halo contribution**

In `GenFisheyeHaloBlurVCompositeKernel`, after computing `hR,hG,hB` (the `float hR=sR*iw*strength;...` line), multiply them by the rim mask (rho is already computed in this kernel):

```c
    float rim = halo_rim_mask(rho);
    float hR=sR*iw*strength*rim, hG=sG*iw*strength*rim, hB=sB*iw*strength*rim;
```
Replace the existing `float hR=...,hG=...,hB=...;` line with the two lines above.

- [ ] **Step 3: OpenCL — same two edits in the kernel string**

Extract: replace the `factor` computation with the rim-mask-free version (use `rgb_luma`). Composite: insert `float rim = halo_rim_mask(rho);` and fold `*rim` into `hR,hG,hB`. Syntax identical (OpenCL already has `halo_rim_mask`, `halo_bright`; `rgb_luma` was added in Task 2 Step 3).

- [ ] **Step 4: CPU — mirror in `cpuHaloExtract` and `cpuHaloBlurVComposite`**

`cpuHaloExtract`: drop `adisp`/`Rc`/`rho`/`halo_rim_mask`, compute `factor = halo_bright(luma, _haloThr);` (use `rgb_luma`).
`cpuHaloBlurVComposite`: insert `float rim = halo_rim_mask(rho);` and multiply into `hR,hG,hB`.

- [ ] **Step 5: Build the bundle**

```
& 'F:\VisualStudio\VSCPP\MSBuild\Current\Bin\MSBuild.exe' 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLens.sln' /t:Build /p:Configuration=Release /p:Platform=x64 /m
```
Expected: `0 Error(s)`.

- [ ] **Step 6: Commit**

```
git add src/kernels/CudaKernel.cu src/kernels/OpenCLKernel.cpp src/GenerativeFisheyePlugin.cpp
git commit -m "refactor(genfish): move halo rim gate extract->composite (shared bright buffer)"
```

---

## Task 4: Ghost composite kernel (CUDA + OpenCL + CPU)

Add the gather pass: for each pixel, sample the shared bright buffer at 5 mirror-scaled positions through the circle centre, soften each with `gauss_disk`, apply per-ghost tint + radial chromatic separation, accumulate, and additively composite over the current image with an alpha lift. Wire-in happens in Task 5.

**Files:**
- Modify: `src/kernels/CudaKernel.cu` (append kernel + `extern "C"` wrapper)
- Modify: `src/kernels/OpenCLKernel.cpp` (append kernel string + 8 ghost helper inline twins + cache slot + `RunGenFisheyeGhostComposite_CL`)
- Modify: `src/GenerativeFisheyePlugin.cpp` (add `cpuGhostComposite` method + decl)

- [ ] **Step 1: CUDA — append the ghost kernel + wrapper** at the end of `CudaKernel.cu`

```c
// ============================================================================
// Ghost — content-driven soft-disc lens flare. v2.2.0.
// Gathers the shared bright buffer along the line through the circle centre.
// ============================================================================
__global__ void GenFisheyeGhostCompositeKernel(
    int W, int H, float strength, float par,
    const float* bright, const float* base, float* out)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const float minWH = fminf((float)W, (float)H);
    const float cx = (float)W * 0.5f, cy = (float)H * 0.5f;
    const float dispPx = 0.010f * minWH;   // chromatic separation scale
    const float blurPx = 0.012f * minWH;   // disc softness
    float fx = (float)x + 0.5f, fy = (float)y + 0.5f;
    float dirx = cx - fx, diry = cy - fy;

    float aR = 0.f, aG = 0.f, aB = 0.f;
    for (int g = 0; g < 5; ++g) {
        float sc = ghost_scale(g);
        float sxp = cx + dirx * sc;
        float syp = cy + diry * sc;
        float gxv = sxp - cx, gyv = syp - cy;
        float gd = sqrtf(gxv*gxv + gyv*gyv);
        float nx = (gd > 1e-3f) ? gxv/gd : 0.f;
        float ny = (gd > 1e-3f) ? gyv/gd : 0.f;
        float disp = dispPx * (gd / (0.5f * minWH));
        float rr = gauss_disk(bright, W, H, sxp + disp*nx, syp + disp*ny, 0, blurPx);
        float gg = gauss_disk(bright, W, H, sxp,           syp,           1, blurPx);
        float bb = gauss_disk(bright, W, H, sxp - disp*nx, syp - disp*ny, 2, blurPx);
        float wt = ghost_weight(g);
        aR += rr * ghost_tint(g,0) * wt;
        aG += gg * ghost_tint(g,1) * wt;
        aB += bb * ghost_tint(g,2) * wt;
    }
    aR *= strength; aG *= strength; aB *= strength;

    int o = (y*W + x)*4;
    out[o+0] = base[o+0] + aR;
    out[o+1] = base[o+1] + aG;
    out[o+2] = base[o+2] + aB;
    float gLum = rgb_luma(aR, aG, aB);
    float ba = base[o+3];
    out[o+3] = (gLum > ba) ? gLum : ba;
}

extern "C" void RunGenFisheyeGhostComposite(
    void* p_Stream, int W, int H, float strength, float par,
    const float* bright, const float* base, float* out)
{
    dim3 threads(16, 16, 1);
    dim3 blocks((W + threads.x - 1) / threads.x,
                (H + threads.y - 1) / threads.y, 1);
    cudaStream_t stream = static_cast<cudaStream_t>(p_Stream);
    GenFisheyeGhostCompositeKernel<<<blocks, threads, 0, stream>>>(
        W, H, strength, par, bright, base, out);
}
```

- [ ] **Step 2: Build the bundle, confirm CUDA compiles**

```
& 'F:\VisualStudio\VSCPP\MSBuild\Current\Bin\MSBuild.exe' 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLens.sln' /t:Build /p:Configuration=Release /p:Platform=x64 /m
```
Expected: `0 Error(s)`. (Wrapper is unused for now — that is fine, no error.)

- [ ] **Step 3: OpenCL — add the 8 ghost helper inline twins** in the kernel string

After the `ca_spectral_weight` twin added in Task 2, append (note: `ghost_scale`/`ghost_tint`/`ghost_weight` mirror `shared_math.h`; arrays are function-local constants, legal in OpenCL C):

```c
inline float ghost_scale(int i) {
    float S[5] = { -0.5f, -0.25f, 0.35f, 0.6f, 1.3f };
    if (i < 0) i = 0; if (i > 4) i = 4;
    return S[i];
}
inline float ghost_tint(int i, int c) {
    float T[5][3] = {
        { 1.00f, 0.85f, 0.70f }, { 0.70f, 0.85f, 1.00f },
        { 1.00f, 0.90f, 0.80f }, { 0.80f, 0.90f, 1.00f },
        { 1.00f, 0.80f, 0.90f } };
    if (i < 0) i = 0; if (i > 4) i = 4;
    if (c < 0) c = 0; if (c > 2) c = 2;
    return T[i][c];
}
inline float ghost_weight(int i) {
    float Wt[5] = { 0.60f, 0.50f, 0.70f, 0.50f, 0.35f };
    if (i < 0) i = 0; if (i > 4) i = 4;
    return Wt[i];
}
```

- [ ] **Step 4: OpenCL — append the ghost kernel** to the string (just before the closing `)CLC";`)

```c
__kernel void GenFisheyeGhostCompositeKernel(
    int W, int H, float strength, float par,
    __global const float* bright, __global const float* base, __global float* out)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= W || y >= H) return;
    float minWH = min((float)W, (float)H);
    float cx = (float)W * 0.5f, cy = (float)H * 0.5f;
    float dispPx = 0.010f * minWH;
    float blurPx = 0.012f * minWH;
    float fx = (float)x + 0.5f, fy = (float)y + 0.5f;
    float dirx = cx - fx, diry = cy - fy;

    float aR = 0.f, aG = 0.f, aB = 0.f;
    for (int g = 0; g < 5; ++g) {
        float sc = ghost_scale(g);
        float sxp = cx + dirx * sc;
        float syp = cy + diry * sc;
        float gxv = sxp - cx, gyv = syp - cy;
        float gd = sqrt(gxv*gxv + gyv*gyv);
        float nx = (gd > 1e-3f) ? gxv/gd : 0.f;
        float ny = (gd > 1e-3f) ? gyv/gd : 0.f;
        float disp = dispPx * (gd / (0.5f * minWH));
        float rr = gauss_disk(bright, W, H, sxp + disp*nx, syp + disp*ny, 0, blurPx);
        float gg = gauss_disk(bright, W, H, sxp,           syp,           1, blurPx);
        float bb = gauss_disk(bright, W, H, sxp - disp*nx, syp - disp*ny, 2, blurPx);
        float wt = ghost_weight(g);
        aR += rr * ghost_tint(g,0) * wt;
        aG += gg * ghost_tint(g,1) * wt;
        aB += bb * ghost_tint(g,2) * wt;
    }
    aR *= strength; aG *= strength; aB *= strength;

    int o = (y*W + x)*4;
    out[o+0] = base[o+0] + aR;
    out[o+1] = base[o+1] + aG;
    out[o+2] = base[o+2] + aB;
    float gLum = rgb_luma(aR, aG, aB);
    float ba = base[o+3];
    out[o+3] = (gLum > ba) ? gLum : ba;
}
```

- [ ] **Step 5: OpenCL — register the kernel in `KernelCache` + build it**

In `struct KernelCache`, add member `cl_kernel ghost_composite_kernel;`.
In `getOrBuildKernelCache`, after `hbv_k` is created, add (with matching cleanup-on-fail like the others):

```c
    cl_kernel gh_k = clCreateKernel(prog, "GenFisheyeGhostCompositeKernel", &err);
    if (!checkErr(err, "clCreateKernel ghost")) {
        clReleaseKernel(hbv_k); clReleaseKernel(hbh_k); clReleaseKernel(he_k);
        clReleaseKernel(opt_k); clReleaseKernel(k); clReleaseProgram(prog); return nullptr;
    }
```
Change the cache aggregate init to include it: `KernelCache kc { prog, k, opt_k, he_k, hbh_k, hbv_k, gh_k };`

- [ ] **Step 6: OpenCL — add `RunGenFisheyeGhostComposite_CL`** at the end of the file

```c
extern "C" void RunGenFisheyeGhostComposite_CL(
    void* p_CmdQ, int W, int H, float strength, float par,
    const float* bright, const float* base, float* out)
{
    cl_command_queue cmdQ = static_cast<cl_command_queue>(p_CmdQ);
    KernelCache* kc = getOrBuildKernelCache(cmdQ);
    if (!kc) return;

    cl_mem brBuf   = (cl_mem)bright;
    cl_mem baseBuf = (cl_mem)base;
    cl_mem outBuf  = (cl_mem)out;

    cl_int err = 0;
    int i = 0;
    err |= clSetKernelArg(kc->ghost_composite_kernel, i++, sizeof(int),    &W);
    err |= clSetKernelArg(kc->ghost_composite_kernel, i++, sizeof(int),    &H);
    err |= clSetKernelArg(kc->ghost_composite_kernel, i++, sizeof(float),  &strength);
    err |= clSetKernelArg(kc->ghost_composite_kernel, i++, sizeof(float),  &par);
    err |= clSetKernelArg(kc->ghost_composite_kernel, i++, sizeof(cl_mem), &brBuf);
    err |= clSetKernelArg(kc->ghost_composite_kernel, i++, sizeof(cl_mem), &baseBuf);
    err |= clSetKernelArg(kc->ghost_composite_kernel, i++, sizeof(cl_mem), &outBuf);
    if (!checkErr(err, "clSetKernelArg ghost")) return;

    size_t local[2]  = { 16, 16 };
    size_t global[2] = {
        ((size_t)W + local[0] - 1) / local[0] * local[0],
        ((size_t)H + local[1] - 1) / local[1] * local[1]
    };
    clEnqueueNDRangeKernel(cmdQ, kc->ghost_composite_kernel, 2, nullptr, global, local, 0, nullptr, nullptr);
}
```

- [ ] **Step 7: CPU — add `cpuGhostComposite`** to `GenFisheyeProcessor`

Declaration (in the `private:` method list, after `cpuHaloBlurVComposite`):
```cpp
    void cpuGhostComposite(OfxRectI win, int W, int H,
                           const float* bright, const float* base);
```
Definition (after `cpuHaloBlurVComposite`'s definition). Windowed write into the destination, mirroring the CUDA kernel:
```cpp
// Ghost gather + additive composite over [win]. Mirrors GenFisheyeGhostCompositeKernel.
void GenFisheyeProcessor::cpuGhostComposite(OfxRectI win, int W, int H,
                                            const float* bright, const float* base) {
    const float minWH = fminf((float)W, (float)H);
    const float cx = (float)W * 0.5f, cy = (float)H * 0.5f;
    const float dispPx = 0.010f * minWH;
    const float blurPx = 0.012f * minWH;
    for (int y = win.y1; y < win.y2; ++y) {
        if (_effect.abort()) break;
        float* dst = static_cast<float*>(_dstImg->getPixelAddress(win.x1, y));
        for (int x = win.x1; x < win.x2; ++x) {
            float fx = (float)x + 0.5f, fy = (float)y + 0.5f;
            float dirx = cx - fx, diry = cy - fy;
            float aR = 0.f, aG = 0.f, aB = 0.f;
            for (int g = 0; g < 5; ++g) {
                float sc = ghost_scale(g);
                float sxp = cx + dirx * sc;
                float syp = cy + diry * sc;
                float gxv = sxp - cx, gyv = syp - cy;
                float gd = sqrtf(gxv*gxv + gyv*gyv);
                float nx = (gd > 1e-3f) ? gxv/gd : 0.f;
                float ny = (gd > 1e-3f) ? gyv/gd : 0.f;
                float disp = dispPx * (gd / (0.5f * minWH));
                float rr = gauss_disk(bright, W, H, sxp + disp*nx, syp + disp*ny, 0, blurPx);
                float gg = gauss_disk(bright, W, H, sxp,           syp,           1, blurPx);
                float bb = gauss_disk(bright, W, H, sxp - disp*nx, syp - disp*ny, 2, blurPx);
                float wt = ghost_weight(g);
                aR += rr * ghost_tint(g,0) * wt;
                aG += gg * ghost_tint(g,1) * wt;
                aB += bb * ghost_tint(g,2) * wt;
            }
            aR *= _ghostStr; aG *= _ghostStr; aB *= _ghostStr;
            int o = (y*W + x)*4;
            dst[0] = base[o+0] + aR;
            dst[1] = base[o+1] + aG;
            dst[2] = base[o+2] + aB;
            float gLum = rgb_luma(aR, aG, aB);
            float ba = base[o+3];
            dst[3] = (gLum > ba) ? gLum : ba;
            dst += 4;
        }
    }
}
```
(`_ghostStr` member is added in Task 5; this task adds the method body referencing it — to keep the build green in this task, add the `_ghostStr` member + constructor init in Task 5 Step 1 BEFORE building. If executing tasks strictly in order, defer the Step-8 build of this task until the member exists; simplest is to fold the member declaration here. **Add the member now:** in `setParams`/members it is introduced in Task 5; to avoid a broken intermediate build, add `float _ghostStr;` to the member list and `_ghostStr(0.f)` to the constructor initialiser list as part of THIS step.)

So also in Step 7: add `float _ghostStr;` to the `GenFisheyeProcessor` private members (next to `_haloStr`), and `, _ghostStr(0.f)` to the constructor initialiser list.

- [ ] **Step 8: Build the bundle**

```
& 'F:\VisualStudio\VSCPP\MSBuild\Current\Bin\MSBuild.exe' 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLens.sln' /t:Build /p:Configuration=Release /p:Platform=x64 /m
```
Expected: `0 Error(s)`. (`cpuGhostComposite` and the wrappers are defined but not yet called — no error.)

- [ ] **Step 9: Commit**

```
git add src/kernels/CudaKernel.cu src/kernels/OpenCLKernel.cpp src/GenerativeFisheyePlugin.cpp
git commit -m "feat(genfish): ghost gather+composite kernel (CUDA/OpenCL/CPU)"
```

---

## Task 5: Wire Ghost Strength param + dispatch (all 3 backends)

Expose `Ghost Strength`, rename the Halo page to "Glow / Flare", and route the ghost pass in `processImagesCUDA`, `processImagesOpenCL`, and `multiThreadProcessImages`.

**Files:**
- Modify: `src/GenerativeFisheyePlugin.cpp` (param define/fetch/getValue/setParams; dispatch; extern decls)

- [ ] **Step 1: Param id, extern decls, processor plumbing**

Add the param id near the others (after `kParamHaloSpectral`):
```cpp
#define kParamGhostStrength   "ghostStrength"
```
Add the extern decls (after the halo OpenCL decls, ~line 92):
```cpp
extern "C" void RunGenFisheyeGhostComposite(
    void* p_Stream, int W, int H, float strength, float par,
    const float* bright, const float* base, float* out);
extern "C" void RunGenFisheyeGhostComposite_CL(
    void* p_CmdQ, int W, int H, float strength, float par,
    const float* bright, const float* base, float* out);
```
In `GenFisheyeProcessor`: the `_ghostStr` member + `_ghostStr(0.f)` init were added in Task 4 Step 7. Extend `setParams` to take and store it. Change the signature to add a trailing `float ghostStrength` and add `_ghostStr = ghostStrength;` in the body.

- [ ] **Step 2: CUDA dispatch — add ghost branches in `processImagesCUDA`**

Replace the whole function body from `const bool needOptics ...` onward with a version that adds `needGhost` and the H/G combinations. Full replacement:

```cpp
    const bool needOptics = (_ca > 0.0f || _edgeBlur > 0.0f);
    const bool needHalo   = (_haloStr > 0.0f);
    const bool needGhost  = (_ghostStr > 0.0f);
    const size_t bytes = totalPixels * 4 * sizeof(float);

    if (!needOptics && !needHalo && !needGhost) {
        RunGenFisheyeKernel(_pCudaStream, W, H, _fov, _ofov, _cscale, _cedge,
                            _ringStyle, _falloff, _samplingMode, _superSample,
                            _vig, _par, in, out);
        return;
    }

    if (needOptics && !needHalo && !needGhost) {
        float* base = nullptr;
        cudaMalloc((void**)&base, bytes);
        RunGenFisheyeKernel(_pCudaStream, W, H, _fov, _ofov, _cscale, _cedge,
                            _ringStyle, _falloff, _samplingMode, _superSample,
                            _vig, _par, in, base);
        RunGenFisheyeOptics(_pCudaStream, W, H, _ca, _caMode, _edgeBlur, _cscale, _par, base, out);
        cudaFree(base);
        return;
    }

    // From here at least one of halo/ghost is on. Build base [-> optics -> cur],
    // shared bright extract, optional halo into comp, optional ghost into out.
    float* base   = nullptr;
    float* optBuf = nullptr;
    float* bright = nullptr;
    float* halo_b = nullptr;
    float* comp   = nullptr;
    cudaMalloc((void**)&base,   bytes);
    cudaMalloc((void**)&bright, bytes);

    RunGenFisheyeKernel(_pCudaStream, W, H, _fov, _ofov, _cscale, _cedge,
                        _ringStyle, _falloff, _samplingMode, _superSample,
                        _vig, _par, in, base);

    float* cur = base;
    if (needOptics) {
        cudaMalloc((void**)&optBuf, bytes);
        RunGenFisheyeOptics(_pCudaStream, W, H, _ca, _caMode, _edgeBlur, _cscale, _par, base, optBuf);
        cur = optBuf;
    }

    RunGenFisheyeHaloExtract(_pCudaStream, W, H, _haloThr, _cscale, _par, cur, bright);

    const float radiusPx = 0.045f * fminf((float)W, (float)H);
    // `postHalo` is the image after halo (or just `cur` if halo off). Ghost reads it.
    float* postHalo = cur;
    if (needHalo) {
        cudaMalloc((void**)&halo_b, bytes);
        // BlurH reuses `base` as scratch only when it is free; allocate a dedicated
        // buffer to stay clear of `cur`.
        float* halo_a = nullptr;
        cudaMalloc((void**)&halo_a, bytes);
        RunGenFisheyeHaloBlurH(_pCudaStream, W, H, radiusPx, bright, halo_a);
        if (needGhost) {
            cudaMalloc((void**)&comp, bytes);
            RunGenFisheyeHaloBlurVComposite(_pCudaStream, W, H, radiusPx, _haloStr,
                                            _haloSpec, _cscale, _par, halo_a, cur, comp);
            postHalo = comp;
        } else {
            RunGenFisheyeHaloBlurVComposite(_pCudaStream, W, H, radiusPx, _haloStr,
                                            _haloSpec, _cscale, _par, halo_a, cur, out);
            postHalo = nullptr; // result already in out
        }
        cudaFree(halo_a);
    }

    if (needGhost) {
        RunGenFisheyeGhostComposite(_pCudaStream, W, H, _ghostStr, _par, bright, postHalo, out);
    }

    cudaFree(base);
    if (optBuf) cudaFree(optBuf);
    cudaFree(bright);
    if (halo_b) cudaFree(halo_b);
    if (comp) cudaFree(comp);
```
(`halo_b` is left declared/unused-then-freed-if-null for symmetry; it is never allocated above, so the final `if (halo_b)` is a no-op. To avoid an unused-variable, delete the `halo_b` declaration and its free — kept out of the final code: **remove the `float* halo_b = nullptr;` line and the `if (halo_b) cudaFree(halo_b);` line**.)

- [ ] **Step 3: OpenCL dispatch — mirror in `processImagesOpenCL`**

Apply the same control flow using `clCreateBuffer`/`clReleaseMemObject` and the `_CL` wrappers. `needGhost` added; when both halo+ghost on, halo composites into a `comp` cl_mem and ghost reads it into `out`; when only ghost, ghost reads `cur` into `out`; when only halo, halo composites into `out` (today's path). Free all intermediates (`base`, `optBuf` if any, `bright`, `halo_a` if halo, `comp` if both).

- [ ] **Step 4: CPU dispatch — mirror in `multiThreadProcessImages`**

Add `const bool needGhost = (_ghostStr > 0.0f);`. Extend the "halo on (optics optional)" section so it also covers ghost. Structure:
```cpp
    // (after the !needOptics&&!needHalo&&!needGhost early-out and the
    //  needOptics&&!needHalo&&!needGhost section, both extended with !needGhost)
    std::vector<float> base((size_t)W * H * 4, 0.0f);
    cpuMainPass(fullWin, W, H, src, base.data());
    std::vector<float> optBuf;
    const float* cur = base.data();
    if (needOptics) {
        optBuf.assign((size_t)W * H * 4, 0.0f);
        cpuOptics(W, H, base.data(), optBuf.data());
        cur = optBuf.data();
    }
    std::vector<float> bright((size_t)W * H * 4, 0.0f);
    cpuHaloExtract(W, H, cur, bright.data());

    const float radiusPx = 0.045f * fminf((float)W, (float)H);
    if (needHalo && needGhost) {
        std::vector<float> halo_b((size_t)W * H * 4, 0.0f);
        std::vector<float> comp((size_t)W * H * 4, 0.0f);
        cpuHaloBlurH(W, H, radiusPx, bright.data(), halo_b.data());
        cpuHaloBlurVCompositeBuf(W, H, radiusPx, halo_b.data(), cur, comp.data());
        cpuGhostComposite(win, W, H, bright.data(), comp.data());
    } else if (needHalo) {
        std::vector<float> halo_b((size_t)W * H * 4, 0.0f);
        cpuHaloBlurH(W, H, radiusPx, bright.data(), halo_b.data());
        cpuHaloBlurVComposite(win, W, H, radiusPx, halo_b.data(), cur);
    } else { // needGhost only
        cpuGhostComposite(win, W, H, bright.data(), cur);
    }
    return;
```
This needs a full-image (non-windowed) variant of the halo composite so its output can feed the ghost gather. Add `cpuHaloBlurVCompositeBuf` that writes the composited result into a buffer instead of the destination:

Declaration:
```cpp
    void cpuHaloBlurVCompositeBuf(int W, int H, float radius,
                                  const float* halo_h, const float* base, float* out);
```
Definition: identical to `cpuHaloBlurVComposite` but iterate the full image (`for y in 0..H, x in 0..W`), write into `out[o..o+3]` instead of `dst`, and include the `rim` multiply from Task 3. (The existing windowed `cpuHaloBlurVComposite` stays for the halo-only path.)

Also extend the two early sections (`!needOptics&&!needHalo` and `needOptics&&!needHalo`) guards to `&& !needGhost` so the ghost-only / optics+ghost cases fall through to the combined section.

- [ ] **Step 5: setParams call site + getValue + UI**

In `setupAndProcess`: declare `double ghostStrength;`, fetch `_ghostStrength->getValueAtTime(p_Args.time, ghostStrength);`, and pass `(float)ghostStrength` as the new trailing arg to `p_Proc.setParams(...)`.
Add the member `OFX::DoubleParam* _ghostStrength;` to `GenFisheyePlugin`, and `_ghostStrength = fetchDoubleParam(kParamGhostStrength);` in the constructor.

In `describeInContext`: rename the Halo page label and add the Ghost Strength param to it. Change:
```cpp
    OFX::PageParamDescriptor* haloPage = p_Desc.definePageParam("Glow / Flare");
```
After the `kParamHaloSpectral` block (still inside the page), add:
```cpp
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamGhostStrength);
        p->setLabels("Ghost Strength", "Ghost Strength", "Ghost Strength");
        p->setHint("Lens-flare ghosts: soft coloured discs reflected through the centre from bright sources. 0 disables the ghost pass.");
        p->setDefault(0.0); p->setRange(0.0, 2.0); p->setDisplayRange(0.0, 2.0); p->setIncrement(0.01);
        haloPage->addChild(*p);
    }
```
(Default 0.0 — ghosts off until the user dials them in, like a real flare control.)

- [ ] **Step 6: Build the bundle**

```
& 'F:\VisualStudio\VSCPP\MSBuild\Current\Bin\MSBuild.exe' 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLens.sln' /t:Build /p:Configuration=Release /p:Platform=x64 /m
```
Expected: `0 Error(s)`.

- [ ] **Step 7: Commit**

```
git add src/GenerativeFisheyePlugin.cpp
git commit -m "feat(genfish): wire Ghost Strength param + dispatch; Glow/Flare page"
```

- [ ] **Step 8: Hand the bundle to the user for visual verification**

Tell the user the build succeeded and give them the install command (do NOT run it):
```
Copy-Item -Recurse -Force 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\x64\Release\DomeLens.ofx.bundle' 'C:\Program Files\Common Files\OFX\Plugins\'
```
Ask them to verify in Resolve: (a) halo unchanged from v2.1 at Ghost=0 (Task 3 checkpoint); (b) CA now clean in flat areas, purple at edges; (c) Ghost Strength produces a soft coloured disc chain through centre from bright sources.

---

## Task 6: README + memory close-out + tag

Only after the user signs off visually.

**Files:**
- Modify: `README.md`
- Modify: memory files under `C:\Users\PC\.claude\projects\H--VibeCoding-Davinci-Plugins\memory\`

- [ ] **Step 1: README** — add Ghost Strength to the (renamed) Glow / Flare param table; note CA is now edge-aware + violet-biased; add a v2.2.0 changelog entry.
- [ ] **Step 2: memory** — update `project_domelens_ofx_state.md` to v2.2.0 (CA edge-gate + purple, ghost pass, shared rim-mask-free extract, Glow/Flare page); append the ghost/CA notes to `feedback_postfx_ordering.md` (edge-gate CA, shared extract rim-gate moved to composite). Update `MEMORY.md` index line.
- [ ] **Step 3: Commit, then tag**
```
git add README.md
git commit -m "docs: README for CA refinement + ghosting (v2.2.0)"
git tag -a v2.2.0 -m "Generative Fisheye v2.2.0 — edge-aware violet CA + lens-flare ghosts"
```

---

## Self-review notes (author check against spec)

- **Spec §1a edge gating** → Task 2 (`edge_gate` + lerp). ✓
- **Spec §1b purple emergent** → Task 1 `ca_spectral_offset`/`ca_spectral_weight` (violet-biased, green narrowed) + Task 2. ✓ No new control. ✓
- **Spec §2 shared extraction (Halo Threshold)** → Task 3 moves rim gate out so the buffer serves both; extract still takes `threshold` = Halo Threshold. ✓ (Deviation from spec wording: extract stays full-res, ghost softens via `gauss_disk` in the gather rather than a separate downsample pass — fewer buffers, reuses an existing helper, same visual intent.)
- **Spec §2 soft disc chain, 5 hardcoded, per-ghost tint, radial chromatic, Ghost Strength only** → Task 1 helpers + Task 4 kernel + Task 5 single param. ✓
- **Spec §2 pass order / ghost independent of Halo Strength** → Task 5 dispatch: ghost reads `bright` (extract), composites over post-halo-or-cur. ✓
- **Spec pages: Glow / Flare** → Task 5 Step 5. ✓
- **Spec testing: math_check rebuilt separately; parity** → Task 1 Step 3; every kernel task builds the bundle; helpers mirrored CUDA/OpenCL/CPU. ✓
- **No OFX version bump** → conventions section. ✓
- **Type consistency:** `_ghostStr` member introduced in Task 4 Step 7 (needed by `cpuGhostComposite`), wired in Task 5; `setParams` gains one trailing `float ghostStrength`; wrappers `RunGenFisheyeGhostComposite[_CL]` signatures identical across decl/def/call. ✓
