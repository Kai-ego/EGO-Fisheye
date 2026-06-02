# EGO Fisheye — macOS (Metal) Port Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a native macOS build of the EGO Fisheye OFX plugin with a Metal GPU backend, written entirely on Windows and compiled on a free GitHub Actions macOS runner, producing a signed universal `EgoFX.Fisheye.ofx.bundle`.

**Architecture:** Mirror the existing OpenCL backend into a 4th backend (`MetalKernel.mm`): the same 5 compute kernels and math, expressed in Metal Shading Language, dispatched through the SDK's already-present Metal path (`_pMetalCmdQ` / `processImagesMetal()`). The shared C++ plugin file gets cross-platform compile guards so MSVC (Windows) and clang (macOS) both build it; Windows behaviour is unchanged.

**Tech Stack:** OpenFX 1.4 C++ Support library, Objective-C++ (.mm), Metal, a GNU Makefile (macOS universal arm64+x86_64), GitHub Actions `macos-14` runner.

**Source of truth for the port:** `src/kernels/OpenCLKernel.cpp` (the Metal kernels are a near-verbatim transform of it). The implementing worker MUST read that file.

---

## File Structure

| File | Responsibility |
|---|---|
| `src/GenerativeFisheyePlugin.cpp` (modify) | Cross-platform include/guard fixes; Metal `extern "C"` decls; `processImagesMetal()`; `setSupportsMetalRender` |
| `src/kernels/OpenCLKernel.cpp` (modify) | One include shim (`<CL/cl.h>` vs `<OpenCL/cl.h>`) |
| `src/kernels/MetalKernel.mm` (create) | MSL source (math + 5 kernels) + per-queue pipeline cache + 5 `Run*_MT` + 2 buffer helpers |
| `Makefile` (create) | macOS universal build → `EgoFX.Fisheye.ofx.bundle` |
| `publish/mac/Info.plist` (create) | Bundle metadata |
| `publish/mac/install.command` / `uninstall.command` / `READ ME.txt` (create) | Mac installer (xattr de-quarantine + copy to `/Library/OFX/Plugins`) |
| `.github/workflows/macos-build.yml` (create) | Cloud build → sign → zip artifact |
| `tests/cross_backend/MAC_VERIFY.md` (create) | The acceptance runbook (render-and-diff on the user's Mac) |

**Buffer-index convention (applies to every kernel):** the Metal `[[buffer(i)]]` index of each argument equals its **0-based positional order in the kernel signature**, identical to the `clSetKernelArg` order in `OpenCLKernel.cpp`. This 1:1 mapping is the single most important anti-bug rule — the parity review checks it explicitly.

---

## Task 1: Cross-platform compile guards (Windows-verifiable)

Make the existing C++ compile on both MSVC and clang **without changing Windows behaviour**. Everything new is behind `#ifdef __APPLE__` / `#ifndef __APPLE__`.

**Files:**
- Modify: `src/GenerativeFisheyePlugin.cpp` (includes ~15-16; extern block ~113-159; `processImagesCUDA` decl ~175 and definition ~211-274; describe ~811)
- Modify: `src/kernels/OpenCLKernel.cpp:1`

- [ ] **Step 1: Plugin includes — guard CUDA, shim OpenCL header.** Replace the two lines `#include <CL/cl.h>` and `#include <cuda_runtime.h>` (currently lines 15-16) with:

```cpp
#ifdef __APPLE__
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#include <cuda_runtime.h>
#endif
```

- [ ] **Step 2: OpenCL kernel header shim.** In `src/kernels/OpenCLKernel.cpp`, replace line 1 `#include <CL/cl.h>` with:

```cpp
#ifdef __APPLE__
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif
```

- [ ] **Step 3: Regroup the `Run*` forward-decl block.** Replace the entire interleaved extern block (from `extern "C" void RunGenFisheyeKernel(` through the last `_CL` decl, currently ~lines 113-159) with three clean blocks — OpenCL unguarded, CUDA under `#ifndef __APPLE__`, Metal under `#ifdef __APPLE__`:

```cpp
// ---- OpenCL backend (all platforms) ----
extern "C" void RunGenFisheyeKernel_CL(
    void* p_CmdQ, int W, int H,
    float sourceFovDeg, float outputFovDeg, float circleScale,
    float circleEdgeSoftness, int ringStyle, float ringFalloff,
    int samplingMode, int superSample, float vignette, float par,
    const float* input, float* output);
extern "C" void RunGenFisheyeOptics_CL(
    void* p_CmdQ, int W, int H, float caAmount, int caMode, float edgeBlur,
    float circleScale, float par, const float* base, float* out);
extern "C" void RunGenFisheyeHaloExtract_CL(
    void* p_CmdQ, int W, int H, float threshold,
    float circleScale, float par, const float* base, float* halo_src);
extern "C" void RunGenFisheyeHaloBlurH_CL(
    void* p_CmdQ, int W, int H, float radius, const float* in, float* out);
extern "C" void RunGenFisheyeHaloBlurVComposite_CL(
    void* p_CmdQ, int W, int H, float radius, float strength,
    float spectral, float circleScale, float par,
    const float* halo_h, const float* base, float* out);

#ifndef __APPLE__
// ---- CUDA backend (Windows/Linux) ----
extern "C" void RunGenFisheyeKernel(
    void* p_Stream, int W, int H,
    float sourceFovDeg, float outputFovDeg, float circleScale,
    float circleEdgeSoftness, int ringStyle, float ringFalloff,
    int samplingMode, int superSample, float vignette, float par,
    const float* input, float* output);
extern "C" void RunGenFisheyeOptics(
    void* p_Stream, int W, int H, float caAmount, int caMode, float edgeBlur,
    float circleScale, float par, const float* base, float* out);
extern "C" void RunGenFisheyeHaloExtract(
    void* p_Stream, int W, int H, float threshold,
    float circleScale, float par, const float* base, float* halo_src);
extern "C" void RunGenFisheyeHaloBlurH(
    void* p_Stream, int W, int H, float radius, const float* in, float* out);
extern "C" void RunGenFisheyeHaloBlurVComposite(
    void* p_Stream, int W, int H, float radius, float strength,
    float spectral, float circleScale, float par,
    const float* halo_h, const float* base, float* out);
#endif // !__APPLE__

#ifdef __APPLE__
// ---- Metal backend (macOS) ----
extern "C" void RunGenFisheyeKernel_MT(
    void* p_CmdQ, int W, int H,
    float sourceFovDeg, float outputFovDeg, float circleScale,
    float circleEdgeSoftness, int ringStyle, float ringFalloff,
    int samplingMode, int superSample, float vignette, float par,
    const float* input, float* output);
extern "C" void RunGenFisheyeOptics_MT(
    void* p_CmdQ, int W, int H, float caAmount, int caMode, float edgeBlur,
    float circleScale, float par, const float* base, float* out);
extern "C" void RunGenFisheyeHaloExtract_MT(
    void* p_CmdQ, int W, int H, float threshold,
    float circleScale, float par, const float* base, float* halo_src);
extern "C" void RunGenFisheyeHaloBlurH_MT(
    void* p_CmdQ, int W, int H, float radius, const float* in, float* out);
extern "C" void RunGenFisheyeHaloBlurVComposite_MT(
    void* p_CmdQ, int W, int H, float radius, float strength,
    float spectral, float circleScale, float par,
    const float* halo_h, const float* base, float* out);
extern "C" void* DLF_MetalNewBuffer(void* p_CmdQ, size_t bytes);
extern "C" void  DLF_MetalReleaseBuffer(void* buf);
#endif // __APPLE__
```

- [ ] **Step 4: Guard the CUDA processor method declaration.** In the `GenFisheyeProcessor` class, wrap the CUDA override declaration so it exists only off-Apple:

```cpp
#ifndef __APPLE__
    virtual void processImagesCUDA() override;
#endif
    virtual void processImagesOpenCL() override;
#ifdef __APPLE__
    virtual void processImagesMetal() override;
#endif
```

- [ ] **Step 5: Guard the CUDA processor method definition.** Wrap the entire `void GenFisheyeProcessor::processImagesCUDA() { ... }` definition (currently ~lines 211-274) in `#ifndef __APPLE__` / `#endif`. Do not change its body.

- [ ] **Step 6: Add Metal support in describe.** Around line 811, change:

```cpp
    p_Desc.setSupportsOpenCLRender(true);
#ifndef __APPLE__
    p_Desc.setSupportsCudaRender(true);
    p_Desc.setSupportsCudaStream(true);
#endif
```

to:

```cpp
    p_Desc.setSupportsOpenCLRender(true);
#ifdef __APPLE__
    p_Desc.setSupportsMetalRender(true);
#else
    p_Desc.setSupportsCudaRender(true);
    p_Desc.setSupportsCudaStream(true);
#endif
```

- [ ] **Step 7: Verify the Windows build still compiles** (from a VS 2022 Developer PowerShell at the repo root):

Run: `msbuild projects\DomeLens.sln /p:Configuration=Release /p:Platform=x64 /m`
Expected: `Build succeeded`, 0 errors. Then confirm the bundle binary was refreshed (per the ofx-build-verify rule — incremental builds can silently skip the PostBuild copy):

Run: `Get-Item projects\x64\Release\EgoFX.Fisheye.ofx.bundle\Contents\Win64\EgoFX.Fisheye.ofx | Select-Object LastWriteTime`
Expected: timestamp within the last minute.

- [ ] **Step 8: Commit** (only on the user's go — see plan footer; if authorized):

```bash
git add src/GenerativeFisheyePlugin.cpp src/kernels/OpenCLKernel.cpp
git commit -m "build: cross-platform compile guards for macOS (no Windows behaviour change)"
```

---

## Task 2: `MetalKernel.mm` — MSL source string (math + 5 kernels)

Create the Metal source as a C-string constant. It is a **mechanical transform of `src/kernels/OpenCLKernel.cpp`**. READ that file first.

**Files:**
- Create: `src/kernels/MetalKernel.mm` (this task writes the top half: the source string)

**Transform rules (OpenCL → MSL), apply exactly:**
1. Prepend `#include <metal_stdlib>\nusing namespace metal;\n`.
2. Helper functions: change every pointer parameter `__global const float* img` → `device const float* img`. All other helper code is unchanged (`fmax/fmin/clamp/floor/fabs/sin/cos/tan/asin/atan/atan2/sqrt/exp/ceil` all exist in `metal::` with identical semantics).
3. Kernel functions: convert each `__kernel void Name(<args>)` into:
   `kernel void Name(<MSL args with explicit [[buffer(i)]]>, uint2 dlf_gid [[thread_position_in_grid]])`
   where scalar args become `constant T& name [[buffer(i)]]`, `__global const float*` → `device const float* name [[buffer(i)]]`, `__global float*` → `device float* name [[buffer(i)]]`, and `i` = the argument's 0-based position (matching the OpenCL `clSetKernelArg` order).
4. Replace each kernel body's `int x = get_global_id(0); int y = get_global_id(1);` with `int x = (int)dlf_gid.x; int y = (int)dlf_gid.y;`. Everything else in the body is **verbatim** from OpenCL.

- [ ] **Step 1: Write the file preamble + math helpers.** Begin `MetalKernel.mm`:

```objc
#import <Metal/Metal.h>
#include <cstdio>
#include <cstddef>
#include <mutex>
#include <unordered_map>

// MSL is the 4th hand-maintained copy of the kernel math. It is a verbatim
// transform of src/kernels/OpenCLKernel.cpp (pointer params gain a `device`
// address-space qualifier; everything else is identical). Keep it in lockstep
// with OpenCL; tests/cross_backend + the parity review guard against drift.
static const char* kDomeLensMetalSource =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
R"MSL(
inline float soft_alpha(float radial, float es) {
    float s = max(es, 0.001f);
    return clamp((1.0f - radial) / s, 0.0f, 1.0f);
}
inline float equisolid_inverse(float rho, float sinQuarterFov) {
    if (rho <= 0.0f) return 0.0f;
    if (rho >= 1.0f) rho = 1.0f;
    float s = rho * sinQuarterFov;
    if (s > 1.0f) s = 1.0f;
    return 2.0f * asin(s);
}
inline float equisolid_forward(float theta, float sinQuarterFov) {
    return sin(theta * 0.5f) / fmax(sinQuarterFov, 1e-6f);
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
inline float sample_bilinear(device const float* img, int W, int H, float fx, float fy, int c) {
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
)MSL"
```

Then continue the string with **verbatim transforms** of, in order from `OpenCLKernel.cpp`: `mitchell_weight` (55-70), `sample_bicubic` (72-94 → `device const float*`), `lanczos4_weight` (96-104), `sample_lanczos4` (106-128 → `device const float*`), `sample_channel` (130-135 → `device const float*`), `gauss_disk` (137-160 → `device const float*`), `vignette_factor` (162-165), `fx_ramp` (167-170). (Each as another `R"MSL(...)MSL"` chunk concatenated with `\n` literals as needed — MSL has no MSVC 16380-byte literal limit, but keep chunks readable.)

- [ ] **Step 2: Append the 5 kernels.** Transform, in order: `GenFisheyeKernel` (OpenCL 175-287), `GenFisheyeOpticsKernel` (290-341), then the inter-kernel helpers `gaussian_weight` (343-347), `halo_rim_mask` (349-355), `halo_bright` (357-360), then `GenFisheyeHaloExtractKernel` (363-384), `GenFisheyeHaloBlurHKernel` (387-405), `GenFisheyeHaloBlurVCompositeKernel` (409-441). The **main kernel** transformed in full (use this as the worked reference for the index mapping and the `dlf_gid` substitution):

```objc
R"MSL(
kernel void GenFisheyeKernel(
    constant int& W [[buffer(0)]], constant int& H [[buffer(1)]],
    constant float& sourceFovDeg [[buffer(2)]], constant float& outputFovDeg [[buffer(3)]],
    constant float& circleScale [[buffer(4)]], constant float& circleEdgeSoftness [[buffer(5)]],
    constant int& ringStyle [[buffer(6)]], constant float& ringFalloff [[buffer(7)]],
    constant int& samplingMode [[buffer(8)]], constant int& superSample [[buffer(9)]],
    constant float& vignette [[buffer(10)]], constant float& par [[buffer(11)]],
    device const float* input [[buffer(12)]], device float* output [[buffer(13)]],
    uint2 dlf_gid [[thread_position_in_grid]])
{
    int x = (int)dlf_gid.x;
    int y = (int)dlf_gid.y;
    if (x >= W || y >= H) return;
    // ... body VERBATIM from OpenCLKernel.cpp lines 188-286 ...
}
)MSL"
```

The other four kernel **signatures** (bodies verbatim from the cited OpenCL lines, with the `get_global_id`→`dlf_gid` substitution):

```objc
// Optics (OpenCL body 296-340):
kernel void GenFisheyeOpticsKernel(
    constant int& W [[buffer(0)]], constant int& H [[buffer(1)]],
    constant float& caAmount [[buffer(2)]], constant int& caMode [[buffer(3)]],
    constant float& edgeBlur [[buffer(4)]], constant float& circleScale [[buffer(5)]],
    constant float& par [[buffer(6)]],
    device const float* base [[buffer(7)]], device float* out [[buffer(8)]],
    uint2 dlf_gid [[thread_position_in_grid]])

// HaloExtract (OpenCL body 369-383):
kernel void GenFisheyeHaloExtractKernel(
    constant int& W [[buffer(0)]], constant int& H [[buffer(1)]],
    constant float& threshold [[buffer(2)]], constant float& circleScale [[buffer(3)]],
    constant float& par [[buffer(4)]],
    device const float* base [[buffer(5)]], device float* halo_src [[buffer(6)]],
    uint2 dlf_gid [[thread_position_in_grid]])

// HaloBlurH (OpenCL body 392-404):
kernel void GenFisheyeHaloBlurHKernel(
    constant int& W [[buffer(0)]], constant int& H [[buffer(1)]],
    constant float& radius [[buffer(2)]],
    device const float* in_ [[buffer(3)]], device float* out [[buffer(4)]],
    uint2 dlf_gid [[thread_position_in_grid]])
// NOTE: rename the OpenCL parameter `in` to `in_` everywhere in this kernel body
// (`in` is not reserved in MSL, but rename for clarity/safety).

// HaloBlurVComposite (OpenCL body 415-440):
kernel void GenFisheyeHaloBlurVCompositeKernel(
    constant int& W [[buffer(0)]], constant int& H [[buffer(1)]],
    constant float& radius [[buffer(2)]], constant float& strength [[buffer(3)]],
    constant float& spectral [[buffer(4)]], constant float& circleScale [[buffer(5)]],
    constant float& par [[buffer(6)]],
    device const float* halo_h [[buffer(7)]], device const float* base [[buffer(8)]],
    device float* out [[buffer(9)]],
    uint2 dlf_gid [[thread_position_in_grid]])
```

- [ ] **Step 3: Self-check (the worker's own parity pass).** Re-read each transformed kernel body side-by-side with its OpenCL source lines and confirm: (a) only `get_global_id` and pointer-qualifier changes were made; (b) every `[[buffer(i)]]` index equals the positional order; (c) no `__global` / `__kernel` tokens remain. Note any deviation in the task report.

(No Windows compile here — `.mm` only builds on macOS. Verification is the parity review + first CI run in Task 6.)

---

## Task 3: `MetalKernel.mm` — host side (pipeline cache + buffer helpers + 5 `Run*_MT`)

**Files:**
- Modify: `src/kernels/MetalKernel.mm` (append below the source string)

- [ ] **Step 1: Pipeline cache + PSO builder.**

```objc
namespace {
struct PipelineSet {
    id<MTLComputePipelineState> mainKernel;
    id<MTLComputePipelineState> optics;
    id<MTLComputePipelineState> haloExtract;
    id<MTLComputePipelineState> haloBlurH;
    id<MTLComputePipelineState> haloBlurV;
};
std::mutex s_mutex;
std::unordered_map<id<MTLCommandQueue>, PipelineSet> s_map;

static id<MTLComputePipelineState> makePSO(id<MTLDevice> device, id<MTLLibrary> lib, const char* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) { fprintf(stderr, "DomeLens Metal: missing kernel %s\n", name); return nil; }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    [fn release];
    if (!pso) { fprintf(stderr, "DomeLens Metal: pipeline failed for %s: %s\n",
                        name, err ? err.localizedDescription.UTF8String : "?"); return nil; }
    return pso;
}

static PipelineSet* getOrBuildPipelines(id<MTLCommandQueue> queue) {
    std::lock_guard<std::mutex> lock(s_mutex);
    auto it = s_map.find(queue);
    if (it != s_map.end()) return &it->second;

    id<MTLDevice> device = queue.device;
    NSError* err = nil;
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.fastMathEnabled = NO;   // align precise trig/division with CUDA/OpenCL
    id<MTLLibrary> lib = [device newLibraryWithSource:@(kDomeLensMetalSource) options:opts error:&err];
    [opts release];
    if (!lib) { fprintf(stderr, "DomeLens Metal: library compile failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "?"); return nullptr; }

    PipelineSet ps;
    ps.mainKernel  = makePSO(device, lib, "GenFisheyeKernel");
    ps.optics      = makePSO(device, lib, "GenFisheyeOpticsKernel");
    ps.haloExtract = makePSO(device, lib, "GenFisheyeHaloExtractKernel");
    ps.haloBlurH   = makePSO(device, lib, "GenFisheyeHaloBlurHKernel");
    ps.haloBlurV   = makePSO(device, lib, "GenFisheyeHaloBlurVCompositeKernel");
    [lib release];
    if (!ps.mainKernel || !ps.optics || !ps.haloExtract || !ps.haloBlurH || !ps.haloBlurV)
        return nullptr;

    auto res = s_map.emplace(queue, ps);
    return &res.first->second;
}

static void dispatch2D(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, int W, int H) {
    NSUInteger tew = pso.threadExecutionWidth;
    NSUInteger tgh = pso.maxTotalThreadsPerThreadgroup / tew;
    if (tgh < 1) tgh = 1;
    MTLSize tpg = MTLSizeMake(tew, tgh, 1);
    MTLSize grp = MTLSizeMake(((NSUInteger)W + tew - 1) / tew,
                              ((NSUInteger)H + tgh - 1) / tgh, 1);
    [enc dispatchThreadgroups:grp threadsPerThreadgroup:tpg];
}
} // namespace
```

- [ ] **Step 2: Buffer helpers.**

```objc
extern "C" void* DLF_MetalNewBuffer(void* p_CmdQ, size_t bytes) {
    id<MTLCommandQueue> queue = static_cast<id<MTLCommandQueue>>(p_CmdQ);
    id<MTLDevice> device = queue.device;
    id<MTLBuffer> buf = [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    return (void*)buf;   // +1 retained (MRR); released by DLF_MetalReleaseBuffer
}
extern "C" void DLF_MetalReleaseBuffer(void* buf) {
    if (buf) [(id<MTLBuffer>)buf release];
}
```

- [ ] **Step 3: `RunGenFisheyeKernel_MT` (worked reference — `setBytes`/`setBuffer` index = positional order).**

```objc
extern "C" void RunGenFisheyeKernel_MT(
    void* p_CmdQ, int W, int H,
    float sourceFovDeg, float outputFovDeg, float circleScale,
    float circleEdgeSoftness, int ringStyle, float ringFalloff,
    int samplingMode, int superSample, float vignette, float par,
    const float* input, float* output)
{
    id<MTLCommandQueue> queue = static_cast<id<MTLCommandQueue>>(p_CmdQ);
    PipelineSet* ps = getOrBuildPipelines(queue);
    if (!ps) return;

    id<MTLBuffer> inBuf  = reinterpret_cast<id<MTLBuffer>>(const_cast<float*>(input));
    id<MTLBuffer> outBuf = reinterpret_cast<id<MTLBuffer>>(output);

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps->mainKernel];
    [enc setBytes:&W                  length:sizeof(int)   atIndex:0];
    [enc setBytes:&H                  length:sizeof(int)   atIndex:1];
    [enc setBytes:&sourceFovDeg       length:sizeof(float) atIndex:2];
    [enc setBytes:&outputFovDeg       length:sizeof(float) atIndex:3];
    [enc setBytes:&circleScale        length:sizeof(float) atIndex:4];
    [enc setBytes:&circleEdgeSoftness length:sizeof(float) atIndex:5];
    [enc setBytes:&ringStyle          length:sizeof(int)   atIndex:6];
    [enc setBytes:&ringFalloff        length:sizeof(float) atIndex:7];
    [enc setBytes:&samplingMode       length:sizeof(int)   atIndex:8];
    [enc setBytes:&superSample        length:sizeof(int)   atIndex:9];
    [enc setBytes:&vignette           length:sizeof(float) atIndex:10];
    [enc setBytes:&par                length:sizeof(float) atIndex:11];
    [enc setBuffer:inBuf  offset:0 atIndex:12];
    [enc setBuffer:outBuf offset:0 atIndex:13];
    dispatch2D(enc, ps->mainKernel, W, H);
    [enc endEncoding];
    [cb commit];
}
```

- [ ] **Step 4: The other four `Run*_MT`.** Same skeleton, using the matching pipeline (`ps->optics`, `ps->haloExtract`, `ps->haloBlurH`, `ps->haloBlurV`) and binding each argument at its positional index per the Task 2 signatures. Buffers via `setBuffer:offset:0 atIndex:`, scalars via `setBytes:length:sizeof(...) atIndex:`. Signatures match the `extern "C"` decls from Task 1 Step 3:
  - `RunGenFisheyeOptics_MT(p_CmdQ,W,H,caAmount,caMode,edgeBlur,circleScale,par,base,out)` → indices: W0 H1 caAmount2 caMode3 edgeBlur4 circleScale5 par6 base7 out8.
  - `RunGenFisheyeHaloExtract_MT(p_CmdQ,W,H,threshold,circleScale,par,base,halo_src)` → W0 H1 threshold2 circleScale3 par4 base5 halo_src6.
  - `RunGenFisheyeHaloBlurH_MT(p_CmdQ,W,H,radius,in,out)` → W0 H1 radius2 in3 out4.
  - `RunGenFisheyeHaloBlurVComposite_MT(p_CmdQ,W,H,radius,strength,spectral,circleScale,par,halo_h,base,out)` → W0 H1 radius2 strength3 spectral4 circleScale5 par6 halo_h7 base8 out9.

- [ ] **Step 5: Self-check.** For each `Run*_MT`, confirm the `atIndex:` numbers exactly match the kernel signature `[[buffer(i)]]` from Task 2, and that buffer args use `setBuffer` while scalars use `setBytes`. (Compiles only on macOS — Task 6.)

---

## Task 4: Plugin `processImagesMetal()`

**Files:**
- Modify: `src/GenerativeFisheyePlugin.cpp` (add after `processImagesOpenCL()`'s definition, ~line 336)

- [ ] **Step 1: Add the guarded definition** (structural clone of `processImagesOpenCL`, OpenCL calls → Metal):

```cpp
#ifdef __APPLE__
void GenFisheyeProcessor::processImagesMetal() {
    OfxRectI bounds = _srcImg->getBounds();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;
    const size_t totalPixels = (size_t)W * (size_t)H;
    const float* in  = static_cast<const float*>(_srcImg->getPixelData());
    float*       out = static_cast<float*>(_dstImg->getPixelData());

    const bool needOptics = (_ca > 0.0f || _edgeBlur > 0.0f);
    const bool needHalo   = (_haloStr > 0.0f);
    const size_t bytes = totalPixels * 4 * sizeof(float);

    if (!needOptics && !needHalo) {
        RunGenFisheyeKernel_MT(_pMetalCmdQ, W, H, _fov, _ofov, _cscale, _cedge,
                               _ringStyle, _falloff, _samplingMode, _superSample,
                               _vig, _par, in, out);
        return;
    }

    if (needOptics && !needHalo) {
        float* base = (float*)DLF_MetalNewBuffer(_pMetalCmdQ, bytes);
        RunGenFisheyeKernel_MT(_pMetalCmdQ, W, H, _fov, _ofov, _cscale, _cedge,
                               _ringStyle, _falloff, _samplingMode, _superSample,
                               _vig, _par, in, base);
        RunGenFisheyeOptics_MT(_pMetalCmdQ, W, H, _ca, _caMode, _edgeBlur, _cscale, _par, base, out);
        DLF_MetalReleaseBuffer(base);
        return;
    }

    float* base   = (float*)DLF_MetalNewBuffer(_pMetalCmdQ, bytes);
    float* optBuf = nullptr;
    float* halo_a = (float*)DLF_MetalNewBuffer(_pMetalCmdQ, bytes);
    float* halo_b = (float*)DLF_MetalNewBuffer(_pMetalCmdQ, bytes);

    RunGenFisheyeKernel_MT(_pMetalCmdQ, W, H, _fov, _ofov, _cscale, _cedge,
                           _ringStyle, _falloff, _samplingMode, _superSample,
                           _vig, _par, in, base);

    float* cur = base;
    if (needOptics) {
        optBuf = (float*)DLF_MetalNewBuffer(_pMetalCmdQ, bytes);
        RunGenFisheyeOptics_MT(_pMetalCmdQ, W, H, _ca, _caMode, _edgeBlur, _cscale, _par, base, optBuf);
        cur = optBuf;
    }

    const float radiusPx = 0.011f * fminf((float)W, (float)H);
    RunGenFisheyeHaloExtract_MT(_pMetalCmdQ, W, H, _haloThr, _cscale, _par, cur, halo_a);
    RunGenFisheyeHaloBlurH_MT(_pMetalCmdQ, W, H, radiusPx, halo_a, halo_b);
    RunGenFisheyeHaloBlurVComposite_MT(_pMetalCmdQ, W, H, radiusPx, _haloStr,
                                       _haloSpec, _cscale, _par, halo_b, cur, out);

    DLF_MetalReleaseBuffer(base);
    if (optBuf) DLF_MetalReleaseBuffer(optBuf);
    DLF_MetalReleaseBuffer(halo_a);
    DLF_MetalReleaseBuffer(halo_b);
}
#endif // __APPLE__
```

- [ ] **Step 2: Verify Windows build is still green** (the `#ifdef __APPLE__` block is excluded on MSVC, so this confirms nothing leaked out of the guard):

Run: `msbuild projects\DomeLens.sln /p:Configuration=Release /p:Platform=x64 /m`
Expected: `Build succeeded`, 0 errors.

- [ ] **Step 3: Commit** (if authorized):

```bash
git add src/GenerativeFisheyePlugin.cpp src/kernels/MetalKernel.mm
git commit -m "feat(macos): Metal backend (5 kernels) + processImagesMetal wiring"
```

---

## Task 5: macOS build files (`Makefile`, `Info.plist`)

**Files:**
- Create: `Makefile`
- Create: `publish/mac/Info.plist`

- [ ] **Step 1: `Makefile`** (macOS-only; Windows still builds via the `.vcxproj`):

```makefile
# macOS universal build for EGO Fisheye OFX (Metal + OpenCL + CPU).
# Windows builds via projects/DomeLens.vcxproj (MSVC); this Makefile is macOS-only.
UNAME_SYSTEM := $(shell uname -s)

SDK = vendor/openfx-sdk
CXXFLAGS = -std=c++14 -fvisibility=hidden -O2 -DNDEBUG \
           -DCL_SILENCE_DEPRECATION -Wno-deprecated-declarations \
           -I$(SDK)/OpenFX-1.4/include -I$(SDK)/Support/include

ifeq ($(UNAME_SYSTEM), Darwin)
    ARCH_FLAGS = -arch arm64 -arch x86_64
    CXXFLAGS  += $(ARCH_FLAGS)
    LDFLAGS = -bundle -fvisibility=hidden -F/Library/Frameworks \
              -framework OpenCL -framework Metal -framework Foundation -framework AppKit \
              $(ARCH_FLAGS)
    BUNDLE = EgoFX.Fisheye.ofx.bundle
    BUNDLE_DIR = $(BUNDLE)/Contents/MacOS
else
    $(error This Makefile is macOS-only; build Windows via projects/DomeLens.vcxproj)
endif

SUPPORT_OBJS = ofxsCore.o ofxsImageEffect.o ofxsInteract.o ofxsLog.o \
               ofxsMultiThread.o ofxsParams.o ofxsProperty.o ofxsPropertyValidation.o
PLUGIN_OBJS  = GenerativeFisheyePlugin.o OpenCLKernel.o MetalKernel.o

EgoFX.Fisheye.ofx: $(PLUGIN_OBJS) $(SUPPORT_OBJS)
	$(CXX) $^ -o $@ $(LDFLAGS)
	mkdir -p $(BUNDLE_DIR) $(BUNDLE)/Contents/Resources
	cp EgoFX.Fisheye.ofx $(BUNDLE_DIR)/
	cp publish/mac/Info.plist $(BUNDLE)/Contents/Info.plist
	cp resources/com.egotv.fisheye.png $(BUNDLE)/Contents/Resources/ 2>/dev/null || true

GenerativeFisheyePlugin.o: src/GenerativeFisheyePlugin.cpp
	$(CXX) -c $< $(CXXFLAGS) -o $@
OpenCLKernel.o: src/kernels/OpenCLKernel.cpp
	$(CXX) -c $< $(CXXFLAGS) -o $@
MetalKernel.o: src/kernels/MetalKernel.mm
	$(CXX) -c $< $(CXXFLAGS) -o $@
%.o: $(SDK)/Support/Library/%.cpp
	$(CXX) -c $< $(CXXFLAGS) -o $@

clean:
	rm -f *.o EgoFX.Fisheye.ofx
	rm -rf $(BUNDLE)

install: EgoFX.Fisheye.ofx
	cp -fr $(BUNDLE) /Library/OFX/Plugins
```

- [ ] **Step 2: `publish/mac/Info.plist`.**

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key>     <string>EgoFX.Fisheye.ofx</string>
    <key>CFBundleIdentifier</key>     <string>com.egotv.fisheye</string>
    <key>CFBundlePackageType</key>    <string>BNDL</string>
    <key>CFBundleVersion</key>        <string>1.0</string>
    <key>CFBundleShortVersionString</key> <string>1.0</string>
    <key>LSMinimumSystemVersion</key> <string>10.13</string>
</dict>
</plist>
```

(No Windows-side verification; the Makefile is exercised by Task 6.)

---

## Task 6: GitHub Actions macOS build

**Files:**
- Create: `.github/workflows/macos-build.yml`

- [ ] **Step 1: Workflow.**

```yaml
name: macOS build
on:
  push:
  workflow_dispatch:

jobs:
  build:
    runs-on: macos-14
    steps:
      - uses: actions/checkout@v4

      - name: Build (make)
        run: make

      - name: Ad-hoc codesign
        run: codesign --force --deep -s - EgoFX.Fisheye.ofx.bundle

      - name: Verify universal binary
        run: |
          BIN=EgoFX.Fisheye.ofx.bundle/Contents/MacOS/EgoFX.Fisheye.ofx
          file "$BIN"
          lipo -archs "$BIN"
          lipo -archs "$BIN" | grep -q arm64
          lipo -archs "$BIN" | grep -q x86_64

      - name: Assemble package
        run: |
          PKG=EGO_Fisheye_1.0_macOS
          mkdir -p "$PKG"
          cp -R EgoFX.Fisheye.ofx.bundle "$PKG/"
          cp publish/mac/install.command "$PKG/"
          cp publish/mac/uninstall.command "$PKG/"
          cp "publish/mac/READ ME.txt" "$PKG/"
          chmod +x "$PKG/install.command" "$PKG/uninstall.command"
          zip -r "$PKG.zip" "$PKG"

      - uses: actions/upload-artifact@v4
        with:
          name: EGO_Fisheye_macOS
          path: EGO_Fisheye_1.0_macOS.zip
```

- [ ] **Step 2: Integration test (requires the user's public GitHub repo).** After the user creates the public repo and pushes (`git remote add origin <url>`; `git push -u origin master`), open the **Actions** tab and confirm the run is green and produces the `EGO_Fisheye_macOS` artifact. Read the "Verify universal binary" step log: it must list both `arm64` and `x86_64`.
  - If `make` fails on a missing `<OpenCL/cl.h>` symbol or a CUDA include, revisit Task 1 guards.
  - If the MSL `newLibraryWithSource` fails at runtime, that surfaces on the Mac (Task 8), not CI.

---

## Task 7: Mac installer scripts

**Files:**
- Create: `publish/mac/install.command`
- Create: `publish/mac/uninstall.command`
- Create: `publish/mac/READ ME.txt`

- [ ] **Step 1: `install.command`.**

```bash
#!/bin/bash
# EGO Fisheye — macOS installer. Double-click to run.
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
BUNDLE="EgoFX.Fisheye.ofx.bundle"
DEST="/Library/OFX/Plugins"

echo "=== EGO Fisheye installer ==="
if pgrep -x "DaVinci Resolve" >/dev/null 2>&1; then
  echo "DaVinci Resolve is running. Quit it completely, then run this again."
  exit 1
fi

# Remove Gatekeeper quarantine so the ad-hoc-signed bundle loads.
xattr -dr com.apple.quarantine "$DIR/$BUNDLE" 2>/dev/null || true

echo "Installing to $DEST (administrator password required)..."
sudo mkdir -p "$DEST"
# Clean any prior versions / old names.
sudo rm -rf "$DEST/$BUNDLE" "$DEST/DomeLens.ofx.bundle" "$DEST/Fisheye.egotv.ofx.bundle"
sudo cp -R "$DIR/$BUNDLE" "$DEST/"

if [ -f "$DEST/$BUNDLE/Contents/MacOS/EgoFX.Fisheye.ofx" ]; then
  echo "Installed. Launch DaVinci Resolve -> Effects -> EgoFX > EGO Fisheye > Fisheye."
else
  echo "Install FAILED (bundle not found at destination)."
  exit 1
fi
```

- [ ] **Step 2: `uninstall.command`.**

```bash
#!/bin/bash
set -e
DEST="/Library/OFX/Plugins/EgoFX.Fisheye.ofx.bundle"

echo "=== EGO Fisheye uninstaller ==="
if pgrep -x "DaVinci Resolve" >/dev/null 2>&1; then
  echo "Quit DaVinci Resolve first, then run again."
  exit 1
fi
sudo rm -rf "$DEST"
if [ -d "$DEST" ]; then echo "Uninstall FAILED."; exit 1; fi
echo "Uninstalled."
```

- [ ] **Step 3: `READ ME.txt`** (bilingual):

```
EGO Fisheye — macOS (v1.0)

REQUIRES: DaVinci Resolve STUDIO (third-party OFX plugins do not load in the free version).

INSTALL
1. Quit DaVinci Resolve completely.
2. Double-click "install.command". (If macOS blocks it: right-click > Open, or
   System Settings > Privacy & Security > Open Anyway.) Enter your password when asked.
3. Launch Resolve. The effect is under Effects > EgoFX > EGO Fisheye > Fisheye.

UNINSTALL: quit Resolve, double-click "uninstall.command".

---

EGO Fisheye — macOS 版 (v1.0)

需要: DaVinci Resolve Studio (免费版不加载第三方 OFX 插件)。

安装
1. 完全退出 DaVinci Resolve。
2. 双击 “install.command”。(若被 macOS 拦截: 右键 > 打开, 或在 系统设置 >
   隐私与安全性 里点 “仍要打开”。) 按提示输入开机密码。
3. 打开 Resolve, 效果在 特效 > EgoFX > EGO Fisheye > Fisheye。

卸载: 退出 Resolve, 双击 “uninstall.command”。
```

- [ ] **Step 4: Commit** (if authorized):

```bash
git add Makefile publish/mac .github/workflows/macos-build.yml
git commit -m "build(macos): Makefile, GitHub Actions CI, installer scripts"
```

---

## Task 8: Acceptance runbook (`tests/cross_backend/MAC_VERIFY.md`) + Mac verification

**Files:**
- Create: `tests/cross_backend/MAC_VERIFY.md`

- [ ] **Step 1: Write the runbook.**

```markdown
# macOS Metal — acceptance verification

Goal: prove the Metal backend matches the Windows backends within tolerance (2/255),
without a Mac toolchain — render the same frame on both platforms and diff.

## A. Make the Windows reference (once, on the Windows machine, in Resolve)
1. Drop EGO Fisheye on a known test clip. Note EVERY parameter value (screenshot the panel).
2. Set a config that exercises all passes: Halo Strength > 0, CA > 0, Edge Blur > 0.
3. Render one frame as PNG (16-bit) to tests/cross_backend/golden/windows_ref.png.

## B. Build + install on the Mac
1. Download the EGO_Fisheye_macOS artifact zip from the GitHub Actions run.
2. Unzip, run install.command (quit Resolve first).
3. Launch Resolve Studio.

## C. Render the Metal frame + diff
1. Recreate the SAME clip + the SAME parameters (from the step-A screenshot).
2. GPU mode = Metal (Preferences > Memory and GPU). Render the same frame to
   tests/cross_backend/golden/metal.png.
3. On either machine: python tests/cross_backend/compare_backends.py --dir tests/cross_backend/golden
   (rename files so the script picks them up, or compare the two PNGs directly).
   PASS = max channel diff <= 2/255.

## D. Visual sign-off
- Outside the fisheye circle must be clean (no white blocks / leaked content) under
  YRGB Color Managed + HDR.
- Halo width and ring look identical to Windows.
```

- [ ] **Step 2: User-driven verification** (the actual Mac test). The user follows MAC_VERIFY.md and reports PASS/FAIL + a screenshot. On failure: triage per the spec risk table (fast-math → `precise::`; black/garbage → re-check the Task 3 index maps against Task 2; circle-exterior corruption → re-check the optics gate translated verbatim).

- [ ] **Step 3: Commit** (if authorized):

```bash
git add tests/cross_backend/MAC_VERIFY.md
git commit -m "docs: macOS Metal acceptance runbook"
```

---

## Self-Review (completed by plan author)

**Spec coverage:** §2 deliverables 1-6 → Tasks 2-3 (MetalKernel.mm), 4 (processImagesMetal), 5 (Makefile), 6 (CI), 7 (installers), 8 (golden runbook); §3 kernel rules → Task 2; §4 wiring + guards → Tasks 1, 4; §5 build → Task 5; §6 CI → Task 6; §7 no-regression → Task 8 + the parity review in the execution stage; §8 risks → Task 8 Step 2 triage. No spec section is unmapped.

**Placeholder scan:** The "body verbatim from OpenCL lines X-Y" instructions are precise mechanical transforms with explicit rules + line refs + a fully-worked example kernel — not vague TODOs. No "TBD"/"add error handling"/"similar to Task N" left.

**Type consistency:** `Run*_MT` signatures match between Task 1 (extern decls), Task 3 (definitions), and Task 4 (call sites). `DLF_MetalNewBuffer`/`DLF_MetalReleaseBuffer` consistent across Tasks 1/3/4. Buffer-index maps consistent between Task 2 (kernel `[[buffer(i)]]`) and Task 3 (`atIndex:`). Bundle name `EgoFX.Fisheye.ofx.bundle` consistent across Makefile, CI, installers, Info.plist.

**Known platform limitation:** Tasks 2, 3, 5, 6, 7 produce macOS-only artifacts that cannot compile on Windows; their first real compile is the CI run (Task 6 Step 2). The two compile gates available on Windows (Task 1 Step 7, Task 4 Step 2) guard the shared `.cpp` so Windows never regresses. The correctness gate is the parity review (execution stage) + Task 8.
```
