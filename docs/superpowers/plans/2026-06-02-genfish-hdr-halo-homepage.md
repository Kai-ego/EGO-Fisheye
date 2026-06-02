# egotv.Fisheye v2.4.0 — HDR/CM fix + Halo tuning + Homepage button

> **For agentic workers:** REQUIRED SUB-SKILL: subagent-driven-development (all subagents `model: opus`), two-stage review (spec-compliance + three-backend-parity/premult-correctness).

**Goal:** Fix the outside-circle corruption under DaVinci YRGB Color Managed + HDR, halve the halo width and raise its strength ceiling, and add a homepage-jump push button.

**Architecture:** Three logically-identical backends (CUDA `CudaKernel.cu`, OpenCL kernel string in `OpenCLKernel.cpp`, CPU in `GenerativeFisheyePlugin.cpp`) plus shared `shared_math.h`. UI/params/changedParam in `GenerativeFisheyePlugin.cpp`. Pure-math tests in `tests/math_check/` (NOT in main .sln — rebuild separately).

**Root cause (already investigated):** The post-passes emit premultiplied-INVALID pixels outside the circle (`rgb > 0` while `alpha = 0`). The geometry pass is clean (`rgb = R·A`, so `rgb ≤ a`, outside = `(0,0,0,0)`). Two offenders: (1) Optics writes `out.rgb = disk/CA-sampled base` (pulls bright circle content outward) but `out.a = base centre alpha` (= 0 outside) → `rgb>0, a=0`. (2) Halo composite sets `out.a = max(hLum, baseAlpha)` (luma) — a pure-colour halo gives `a < per-channel rgb`. (3) `fx_ramp` has no rho clamp, so `caPx/blurPx` explode by rho² in the frame corners, flinging the smear far. In non-CM Resolve ignores these invalid pixels; under HDR+CM Resolve does `unpremult → transform → repremult`, and `rgb/a = +/0 = NaN/Inf` → white blocks; the CA branch samples real source content outward → "image outside the sphere". **Unifying fix: every post-pass must satisfy `alpha == 0 ⟹ rgb == 0` (premult-clean).**

**Tech Stack:** OpenFX 1.4 / DaVinci Resolve OFX SDK, MSVC v143, CUDA 12.x, C++.

---

## Task 1: Premult-clean post-passes + rho clamp (the HDR/CM bug)

**Files:**
- Modify: `src/kernels/shared_math.h` (fx_ramp)
- Modify: `src/kernels/CudaKernel.cu` (GenFisheyeOpticsKernel, GenFisheyeHaloBlurVCompositeKernel)
- Modify: `src/kernels/OpenCLKernel.cpp` (mirror both kernels in the CL string)
- Modify: `src/GenerativeFisheyePlugin.cpp` (cpuOptics, cpuHaloBlurVComposite)
- Modify: `tests/math_check/math_check.cpp` (fx_ramp clamp test)

- [ ] **Step 1.1 — `shared_math.h` fx_ramp: clamp rho ≤ 1.** Replace the body:
```cpp
// rho^2 ramp scaled by `scale`: 0 at centre, amount*scale at rho>=1 (clamped).
// Clamping at the rim stops caPx/blurPx exploding by rho^2 in the frame corners
// (outside the circle), which flung the optics smear far past the rim.
DLF_DEV_HOST float fx_ramp(float rho, float amount, float scale) {
    float r = (rho > 1.0f) ? 1.0f : rho;
    return amount * r * r * scale;
}
```

- [ ] **Step 1.2 — Optics premult clamp (CUDA).** In `GenFisheyeOpticsKernel` (CudaKernel.cu), where it currently does:
```cpp
    float aa = sample_channel(base,W,H,fx,fy,3,0);
    int o=(y*W+x)*4;
    out[o]=rr; out[o+1]=gg; out[o+2]=bb; out[o+3]=aa;
```
change to:
```cpp
    float aa = sample_channel(base,W,H,fx,fy,3,0);
    // Premult-clean: clamp rgb to coverage so rgb<=a. Outside the circle aa=0 ->
    // rgb forced to 0 (no rgb-without-alpha -> no 0/0 NaN under HDR/CM unpremult).
    rr = fminf(rr, aa); gg = fminf(gg, aa); bb = fminf(bb, aa);
    int o=(y*W+x)*4;
    out[o]=rr; out[o+1]=gg; out[o+2]=bb; out[o+3]=aa;
```

- [ ] **Step 1.3 — Optics premult clamp (CPU).** In `cpuOptics` (GenerativeFisheyePlugin.cpp), mirror exactly:
```cpp
            float aa = sample_channel(base, W, H, fx, fy, 3, 0);
            rr = fminf(rr, aa); gg = fminf(gg, aa); bb = fminf(bb, aa);
            int o = (y*W + x)*4;
            out[o]=rr; out[o+1]=gg; out[o+2]=bb; out[o+3]=aa;
```

- [ ] **Step 1.4 — Optics premult clamp (OpenCL).** In `OpenCLKernel.cpp`'s optics kernel in the CL string, mirror with OpenCL `fmin` (not `fminf`):
```c
    float aa = sample_channel(base,W,H,fx,fy,3,0);
    rr = fmin(rr, aa); gg = fmin(gg, aa); bb = fmin(bb, aa);
    int o=(y*W+x)*4;
    out[o]=rr; out[o+1]=gg; out[o+2]=bb; out[o+3]=aa;
```

- [ ] **Step 1.5 — Halo composite channel-max alpha (CUDA).** In `GenFisheyeHaloBlurVCompositeKernel`, replace:
```cpp
    float hLum = 0.299f*hR + 0.587f*hG + 0.114f*hB;
    int o=(y*W+x)*4;
    out[o+0] = base[o+0] + hR;
    out[o+1] = base[o+1] + hG;
    out[o+2] = base[o+2] + hB;
    float ba = base[o+3];
    out[o+3] = (hLum > ba) ? hLum : ba;
```
with:
```cpp
    // Channel-max (not luma) so a >= every rgb channel -> premult-clean. Outside
    // the circle base=0, so out.rgb = halo spill, out.a = max channel >= rgb.
    float hMax = fmaxf(hR, fmaxf(hG, hB));
    int o=(y*W+x)*4;
    out[o+0] = base[o+0] + hR;
    out[o+1] = base[o+1] + hG;
    out[o+2] = base[o+2] + hB;
    float ba = base[o+3];
    out[o+3] = fmaxf(ba, hMax);
```

- [ ] **Step 1.6 — Halo composite channel-max alpha (CPU).** In `cpuHaloBlurVComposite`, mirror:
```cpp
            float hR=sR*iw*_haloStr, hG=sG*iw*_haloStr, hB=sB*iw*_haloStr;
            float hMax = fmaxf(hR, fmaxf(hG, hB));
            int o=(y*W+x)*4;
            dst[0] = base[o+0] + hR;
            dst[1] = base[o+1] + hG;
            dst[2] = base[o+2] + hB;
            float ba = base[o+3];
            dst[3] = fmaxf(ba, hMax);
            dst += 4;
```

- [ ] **Step 1.7 — Halo composite channel-max alpha (OpenCL).** Mirror in the CL string with `fmax`:
```c
    float hMax = fmax(hR, fmax(hG, hB));
    int o=(y*W+x)*4;
    out[o+0]=base[o+0]+hR; out[o+1]=base[o+1]+hG; out[o+2]=base[o+2]+hB;
    float ba=base[o+3];
    out[o+3]=fmax(ba, hMax);
```
(Match the existing CL variable/struct names exactly; only the alpha formula and the `hMax` line change.)

- [ ] **Step 1.8 — math_check: add clamp test.** After the existing `fx_ramp(1,0.5,10) -> 5` line in `tests/math_check/math_check.cpp`:
```cpp
    check("fx_ramp(2,0.5,10) clamped -> 5",   fx_ramp(2.0f, 0.5f, 10.0f), 5.0f, 1e-5f);
```

## Task 2: Halo tuning — width halved, strength ceiling 2 → 4

**Files:** Modify `src/GenerativeFisheyePlugin.cpp` (3 radiusPx sites + Halo Strength range).

- [ ] **Step 2.1 — Halve halo width at all 3 dispatch sites.** Change each `const float radiusPx = 0.045f * fminf((float)W, (float)H);` to:
```cpp
    const float radiusPx = 0.0225f * fminf((float)W, (float)H);
```
There are three: `processImagesCUDA`, `processImagesOpenCL`, `multiThreadProcessImages` (CPU). All three must match.

- [ ] **Step 2.2 — Raise Halo Strength ceiling.** In `describeInContext`, the Halo Strength block, change:
```cpp
        p->setDefault(0.5); p->setRange(0.0, 2.0); p->setDisplayRange(0.0, 2.0); p->setIncrement(0.01);
```
to:
```cpp
        p->setDefault(0.5); p->setRange(0.0, 4.0); p->setDisplayRange(0.0, 4.0); p->setIncrement(0.01);
```
(Default stays 0.5. Only the range/displayRange max changes 2.0 → 4.0.)

## Task 3: Homepage-jump push button (all pages)

**Files:** Modify `src/GenerativeFisheyePlugin.cpp` (include, defines, describeInContext, changedParam).

- [ ] **Step 3.1 — Include shellapi.** In the `#ifdef _WIN32` include block at the top (after `#include <share.h>`), add:
```cpp
#include <shellapi.h>   // ShellExecuteA (homepage button)
```

- [ ] **Step 3.2 — Defines.** After `#define kParamHaloSpectral "haloSpectral"`, add:
```cpp
#define kParamHomepage        "homepage"
// Homepage opened by the button. Temporary Bilibili page; swap this one line when
// the linktree-style site is up.
#define kHomepageURL          "https://space.bilibili.com/697793"
```

- [ ] **Step 3.3 — Button param (end of FX group).** In `describeInContext`, immediately after the Halo Spectral block (before the closing `}` of the function), add:
```cpp
    {
        OFX::PushButtonParamDescriptor* b = p_Desc.definePushButtonParam(kParamHomepage);
        b->setLabels(T("Visit egotv", "访问 egotv 主页"),
                     T("Visit egotv", "访问 egotv 主页"),
                     T("Visit egotv", "访问 egotv 主页"));
        b->setHint(T("Open the egotv homepage in your browser.",
                     "在浏览器中打开 egotv 主页。"));
        b->setParent(*fxGroup);
    }
```

- [ ] **Step 3.4 — changedParam handler.** Extend `GenFisheyePlugin::changedParam` (currently only handles kParamFovLink) to:
```cpp
void GenFisheyePlugin::changedParam(const OFX::InstanceChangedArgs& p_Args, const std::string& p_ParamName) {
    if (p_ParamName == kParamFovLink) {
        bool linked = true;
        _fovLink->getValueAtTime(p_Args.time, linked);
        _outputFov->setEnabled(!linked);
    } else if (p_ParamName == kParamHomepage) {
#ifdef _WIN32
        ShellExecuteA(NULL, "open", kHomepageURL, NULL, NULL, SW_SHOWNORMAL);
#endif
    }
}
```
(No instance member needed — push buttons are handled by name in changedParam. The param appears in all contexts because describeInContext is context-agnostic here.)

## Task 4: Verify build (do NOT trust "Build succeeded")

- [ ] **Step 4.1 — math_check first** (pure functions, separate from main .sln). Build & run `tests/math_check`; expect ALL checks PASS including the new clamp test.
- [ ] **Step 4.2 — Full Rebuild** the main solution Release|x64 (use `/t:Rebuild` to defeat the PostBuildEvent silent-skip).
- [ ] **Step 4.3 — Verify the bundle binary is fresh.** Confirm `projects/x64/Release/Fisheye.egotv.ofx.bundle/Contents/Win64/Fisheye.egotv.ofx` timestamp is newer than the build start, and the DLL/.ofx sizes changed. Do NOT skip.

## Task 5: Docs + version (gate the tag on user HDR verification)

- [ ] **Step 5.1 — README:** add a v2.4.0 changelog entry (HDR/Color-Managed outside-circle fix; halo width halved + strength range 0→4; homepage button). Update the Halo Strength range in the parameter table to 0–4. Add a one-line "Homepage" note for the button.
- [ ] **Step 5.2 — Do NOT git-tag v2.4.0 yet.** Tag only after the user verifies in a real HDR / YRGB Color Managed timeline. (OFX internal version stays 2.0 by project convention; git tag records the real version.)

## Round 2 — review fixes (two-stage review found 3 real defects)

The round-1 implementation passed spec-compliance but the adversarial parity/premult review (+ orchestrator re-check) found three real correctness/HDR defects. Fix all three, mirrored across the SAME backends.

- [ ] **R2.1 — OpenCL `fx_ramp` rho clamp (DEFECT 1, HIGH).** The CL string carries its OWN copy of `fx_ramp` (NOT shared_math.h), and it was left un-clamped, so Root-cause item (3) — corner caPx/blurPx rho² explosion — is still live on the OpenCL backend (DaVinci's default GPU path on AMD/Intel/macOS). In `src/kernels/OpenCLKernel.cpp`, change the CL `fx_ramp` body from `return amount * rho * rho * scale;` to:
```c
    float r = (rho > 1.0f) ? 1.0f : rho;
    return amount * r * r * scale;
```

- [ ] **R2.2 — Optics: replace `fmin(rr,aa)` with a coverage GATE (HIGH — HDR highlight crush + negative leak).** `fmin(rr,aa)` is wrong twice: inside the circle `aa=1` so it clamps HDR highlights >1 down to 1.0 (and optics runs by default since CA defaults to 0.15), and outside it leaves negative leaked values (`fmin(neg,0)=neg` → still `rgb≠0,a=0`). Replace the round-1 clamp lines in ALL THREE optics paths.
  - CUDA `GenFisheyeOpticsKernel` — replace `rr = fminf(rr, aa); gg = fminf(gg, aa); bb = fminf(bb, aa);` with:
```cpp
    // Premult-clean coverage gate: zero rgb outside the circle (aa==0) -> no
    // rgb-without-alpha -> no 0/0 NaN under HDR/CM unpremult, and no leaked
    // content (incl. negative HDR values). Inside (aa>0) rgb passes through
    // UNCLAMPED so HDR highlights >1 are preserved.
    float gate = (aa > 0.0f) ? 1.0f : 0.0f;
    rr *= gate; gg *= gate; bb *= gate;
```
  - CPU `cpuOptics` — same (use the same `gate` form; no `fminf`).
  - OpenCL optics kernel — same with the CL form: `float gate = (aa > 0.0f) ? 1.0f : 0.0f; rr *= gate; gg *= gate; bb *= gate;`

- [ ] **R2.3 — Halo: clamp spill >=0 before channel-max (CAVEAT 2, MEDIUM).** A bloom only ADDS light; with negative HDR/ACES source the extracted halo channel can be negative and break `a >= |rgb|`. In ALL THREE halo composite paths, immediately before computing `hMax`, clamp the spill non-negative:
  - CUDA: after `float hR=sR*iw*strength, hG=sG*iw*strength, hB=sB*iw*strength;` add `hR = fmaxf(hR,0.0f); hG = fmaxf(hG,0.0f); hB = fmaxf(hB,0.0f);` then the existing `float hMax = fmaxf(hR, fmaxf(hG, hB));`.
  - CPU `cpuHaloBlurVComposite`: same (`_haloStr`, `fmaxf`).
  - OpenCL: same with `fmax` (`hR=fmax(hR,0.0f); ...`).

- [ ] **R2.4 — math_check** still passes (fx_ramp clamp test unchanged; R2 edits are in kernel bodies, not pure helpers). Re-run to confirm no regression. (Known limitation: math_check cannot cover the CL-string copies — parity is verified by reading.)

- [ ] **R2.5 — README changelog wording:** in the v2.4.0 entry, note the fix preserves HDR highlights inside the circle and is safe for negative/wide-gamut values (not just "premult-clean").

**NOT fixed this round (deliberate, noted to user):** CAVEAT 3 — in HDR the halo extract threshold (0.75) over-triggers (luma ≫ 1 in linear/PQ) producing a large but premult-VALID bright ring. This is appearance/tuning, not the NaN bug, and the user is separately retuning halo. Revisit only if the user wants HDR-aware halo extraction.

## Self-review checklist (run before handing to reviewers)
- All three backends (CUDA/OpenCL/CPU) changed identically for optics clamp, halo channel-max alpha, and radiusPx — no backend left behind.
- `fminf`/`fmin`/`fmaxf`/`fmax` correct per backend (CUDA & CPU: `fminf`/`fmaxf`; OpenCL: `fmin`/`fmax`).
- fx_ramp clamp doesn't affect rho≤1 callers (vignette uses its own formula, not fx_ramp — unaffected).
- Halo Strength default unchanged (0.5); only range max 2→4.
- Button URL is a single #define; changedParam guarded by `#ifdef _WIN32`.
