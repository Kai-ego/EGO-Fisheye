# EGO Fisheye — macOS Native (Metal) Port — Design

**Date:** 2026-06-02
**Status:** Approved (design), pending implementation plan
**Effect:** EGO Fisheye (`com.egotv.fisheye`), single OFX effect, currently Windows-only v1.0.
**Goal:** Ship a native macOS build of the existing plugin with a Metal GPU backend, built entirely on Windows + GitHub Actions, verified on the user's Mac inside DaVinci Resolve.

---

## 1. Context & Constraints

- The plugin already has three logically-identical backends — CUDA (`CudaKernel.cu`), OpenCL (`OpenCLKernel.cpp`), CPU (`GenerativeFisheyePlugin.cpp`) — sharing math in `shared_math.h`. The OpenCL backend is the closest analog to Metal and is the porting source of truth.
- The vendored OFX SDK already exposes the Metal path: `setSupportsMetalRender(bool)`, processor member `_pMetalCmdQ`, override `processImagesMetal()`. SDK dispatch order is **OpenCL → CUDA → Metal → CPU** (`ofxsProcessing.h`). On `__APPLE__` we already compile CUDA off and OpenCL on.
- `GainPlugin` (BMD sample) ships a 1:1 reference: `MetalKernel.mm`, `Makefile`, `GainPlugin.xcodeproj`. We mirror its Metal idiom (reinterpret OFX `float*` as `id<MTLBuffer>`, per-queue pipeline cache, `setBytes`/`setBuffer` by explicit index).
- **No Mac runs Claude Code or a toolchain.** The user's Mac is **test-only**: download the built bundle, drop into DaVinci, eyeball + one data-diff. Compilation happens on a **free GitHub Actions macOS runner** (public repo → unlimited macOS minutes).
- **No code signing fee.** Ad-hoc signature (`codesign -s -`) + install script strips quarantine (`xattr -dr com.apple.quarantine`). No $99 account, no notarization.
- **OFX internal version stays 2.0.** Same identifier `com.egotv.fisheye`; the Mac build is the same plugin, different platform binary. Public version tracking stays on git tags.

## 2. Deliverables

1. `src/kernels/MetalKernel.mm` — Metal backend (5 kernels + math copy + 5 `Run*_MT` entry points + buffer alloc/free helpers).
2. `src/GenerativeFisheyePlugin.cpp` — `processImagesMetal()` + `setSupportsMetalRender(true)` under `__APPLE__` + Metal `extern "C"` decls.
3. `Makefile` — macOS universal build (arm64 + x86_64), adapted from GainPlugin to our `src/` layout; Mac builds Metal + OpenCL + CPU (no CUDA).
4. `.github/workflows/macos-build.yml` — cloud build → ad-hoc sign → zip artifact.
5. `publish/mac/` — `install.command`, `uninstall.command`, bilingual `READ ME.txt`.
6. Golden test frame(s) under `tests/cross_backend/golden/` + short doc on the Mac verify step.

## 3. Metal Kernel — `src/kernels/MetalKernel.mm`

### 3.1 Structure (mirror of `OpenCLKernel.cpp`)
- One MSL source string: `#include <metal_stdlib>` / `using namespace metal;` then **the 4th hand-maintained copy of all math helpers**, then 5 `kernel void` functions mirroring, **line for line**, the OpenCL kernels:
  1. `GenFisheyeKernel` — main rectilinear→equisolid reprojection + ring synthesis + vignette.
  2. `GenFisheyeOpticsKernel` — screen-space CA + radial edge blur (with the premult coverage gate).
  3. `GenFisheyeHaloExtractKernel` — rim-gated bright extraction.
  4. `GenFisheyeHaloBlurHKernel` — separable gaussian, horizontal.
  5. `GenFisheyeHaloBlurVCompositeKernel` — vertical gaussian + spectral offset + additive composite (channel-max alpha).
- Per-queue pipeline cache: `std::mutex` + `std::unordered_map<id<MTLCommandQueue>, {5 × id<MTLComputePipelineState>}>` (GainPlugin pattern, generalized to 5 pipelines built from one library).
- 5 `extern "C" void RunGenFisheye*_MT(void* p_CmdQ, ...)` — identical signatures to the `_CL` versions. Each: cast queue → device, get/build pipelines, reinterpret `float*` args as `id<MTLBuffer>`, make command buffer + compute encoder, `setBuffer`/`setBytes` by explicit index, dispatch 2D threadgroups, `endEncoding`, `commit`.

### 3.2 MSL translation rules (OpenCL → MSL)
- Pointer params: `__global const float*` → `device const float*`; `__global float*` → `device float*`. Scalar kernel args become `constant T& [[buffer(N)]]`.
- Builtins map directly: `get_global_id(0/1)` → `uint2 id [[thread_position_in_grid]]` (`id.x`/`id.y`); `fmax`/`fmin`/`clamp`/`floor`/`fabs`/`sin`/`cos`/`tan`/`asin`/`atan`/`atan2`/`sqrt`/`exp`/`ceil` exist in `metal::` namespace with identical semantics.
- **`MTLCompileOptions.fastMathEnabled = NO`** — aligns trig/division rounding with CUDA/OpenCL precise math; primary anti-regression lever. (GainPlugin uses YES; we deliberately differ.)
- Explicit buffer-index convention (documented at top of the `.mm`): scalars start at index 11 (matching GainPlugin's convention to avoid collision with image buffers at 0/8); image/data buffers get distinct low indices. Each kernel's index map is written once and used identically in the kernel signature and the `Run*_MT` `setBuffer`/`setBytes` calls. **The index map is the highest-risk surface — it is asserted by golden diff.**

### 3.3 Intermediate buffers
- `extern "C" void* DLF_MetalNewBuffer(void* p_CmdQ, size_t bytes)` → `[device newBufferWithLength:bytes options:MTLResourceStorageModePrivate]`, returned as `void*` (retained, MRR).

  > Storage mode: must match how OFX hands us src/dst. GainPlugin treats them as opaque `id<MTLBuffer>` with `offset:0`. Intermediate buffers are GPU-only scratch → `Private` is correct and fastest. (If the runner/real-Mac shows issues, fall back to `MTLResourceStorageModeManaged`; decided at verify time.)
- `extern "C" void DLF_MetalReleaseBuffer(void* buf)` → `[buf release]`.
- Lifetime: command buffers retain referenced resources until completion, so releasing the handle right after the last `commit` is safe — identical lifetime model to OpenCL's `clReleaseMemObject`. All passes enqueue on the same in-order queue, preserving pass ordering.
- The `.mm` is compiled as Objective-C++ (MRR, no ARC, matching GainPlugin). The `.cpp` stays pure C++ and only ever sees `void*`/`float*`.

## 4. Plugin Wiring — `GenerativeFisheyePlugin.cpp`

- Add Metal `extern "C"` decls (5 `Run*_MT` + 2 buffer helpers) alongside the existing `_CL` block.
- Add `processImagesMetal()` override: a **structural clone of `processImagesOpenCL()`** with three substitutions:
  - `clCreateBuffer(ctx,…)` → `DLF_MetalNewBuffer(_pMetalCmdQ, bytes)`; `clReleaseMemObject` → `DLF_MetalReleaseBuffer`.
  - `_pOpenCLCmdQ` → `_pMetalCmdQ`; `Run*_CL` → `Run*_MT`.
  - No `clGetCommandQueueInfo`/`cl_context` needed (the alloc helper derives the device from the queue).
  - Same four branches: (a) no-FX single pass; (b) optics only; (c) halo ± optics; same `radiusPx = 0.011f * fminf(W,H)`.
- `describe()`: under `#ifdef __APPLE__`, add `p_Desc.setSupportsMetalRender(true);` (leave OpenCL on, CUDA already off on Apple).
- The `.cpp` must remain compilable by both MSVC (Windows, no Metal) and clang (Mac). Metal decls/calls are unconditional (they're plain `extern "C"` taking `void*`); the **definitions** live only in `MetalKernel.mm`, which is only in the Mac build. On Windows `processImagesMetal()` is still compiled but never called (no Metal support advertised) and links against… nothing — so it must be guarded: **`processImagesMetal()` body and the Metal `extern "C"` decls are wrapped in `#ifdef __APPLE__`**, with a trivial Windows stub override (or omit the override on Windows). Chosen: guard the whole Metal block with `#ifdef __APPLE__` so Windows never references the unresolved `Run*_MT` symbols.

## 5. macOS Build — `Makefile`

Adapt GainPlugin's Makefile:
- `ARCH_FLAGS = -arch arm64 -arch x86_64` (universal; Apple-Silicon runner cross-compiles x86_64).
- `CXXFLAGS += -fvisibility=hidden -I vendor/openfx-sdk/include -I vendor/openfx-sdk/Support/include` (paths adjusted to our `vendor/` layout — verified at implementation time).
- `LDFLAGS = -bundle -fvisibility=hidden -F/Library/Frameworks -framework OpenCL -framework Metal -framework AppKit` + arch flags.
- Objects: `GenerativeFisheyePlugin.o MetalKernel.o OpenCLKernel.o` + the OFX Support `.cpp`s. **No `CudaKernel.o` on Mac.**
- `BUNDLE_DIR = EgoFX.Fisheye.ofx.bundle/Contents/MacOS/`; also copy `resources/com.egotv.fisheye.png` → `EgoFX.Fisheye.ofx.bundle/Contents/Resources/`.
- The OpenCL backend currently `#include <CL/cl.h>`; on Mac that header lives under the OpenCL framework as `<OpenCL/cl.h>`. Handle with an `#ifdef __APPLE__` include shim in `OpenCLKernel.cpp` (and the plugin). **This is a required cross-platform fix, not optional.**
- `CudaKernel.cu` and `cuda_runtime.h` must be excluded from the Mac TU set; the plugin's `#include <cuda_runtime.h>` is already (or must be) under `#ifndef __APPLE__`.

## 6. CI — `.github/workflows/macos-build.yml`

- `on: [push, workflow_dispatch]`; `runs-on: macos-14`.
- Steps: `actions/checkout` → `make` → `codesign --force --deep -s - EgoFX.Fisheye.ofx.bundle` → assemble `EGO_Fisheye_<ver>_macOS/` (bundle + `install.command` + `uninstall.command` + READ ME) → zip → `actions/upload-artifact`.
- The user downloads the artifact from the Actions run, unzips on the Mac, runs `install.command`.

## 7. No-Regression Strategy

Ordered by hardness:
1. **MSL↔OpenCL line parity (compile-time, hardest guarantee available on Windows).** The MSL math + kernels are a near-verbatim copy of the OpenCL backend, which `tests/cross_backend` already proved equals CUDA/CPU within 2/255 on Windows. A dedicated **parity-review subagent diffs MSL against OpenCL line by line** (this project's reviews have repeatedly caught real drift, e.g. an unsynced `fx_ramp` copy).
2. **`fastMathEnabled = NO`** — aligns precise math.
3. **cross_backend PNG diff on the user's Mac (the data check).** Ship a Windows golden frame (CUDA render, fixed clip + documented param set) in `tests/cross_backend/golden/`. The user renders the **same frame** in Resolve on the Mac under Metal → `metal.png` → `python compare_backends.py` against the golden → must be ≤ 2/255. This reuses the existing harness and fits "Mac = test in DaVinci". This is the acceptance gate.
4. **Visual eyeball in DaVinci** — final human sign-off (HDR/CM circle-exterior, halo, ring).
- *(Dropped as primary: CI golden-EXR — GitHub macOS-runner Metal GPU availability is unreliable. May be added later as a non-fatal job.)*

## 8. Risks (ranked)

1. fast-math precision divergence — mitigated by `fastMathEnabled=NO`; if rim still differs, selectively use `precise::sin/cos/...`. (med prob / low sev / easy fix)
2. `setBytes`/`setBuffer` index misalignment — black frame or garbage; caught immediately by cross_backend diff / eyeball. (med prob / high sev)
3. 4th math copy drift over future edits — parity review + the diff harness. (ongoing)
4. Intermediate `MTLBuffer` storage-mode / lifetime — `Private` + command-buffer retention; managed fallback if needed. (low-med)
5. `<CL/cl.h>` vs `<OpenCL/cl.h>` and CUDA include leakage breaking the Mac compile — addressed by include shims + `#ifndef __APPLE__` guards. (med prob / build-time / caught on first CI run)

## 9. Execution Model

Per project convention (`subagent-driven-development`, all Opus, two-stage review):
- **Block ①** MetalKernel.mm (kernel + math copy + Run\*_MT + buffer helpers) — depends on reading OpenCLKernel.cpp.
- **Block ②** Plugin wiring (`processImagesMetal`, describe, decls, cross-platform include guards) — depends on ①'s signatures.
- **Block ③** Build + CI + install scripts + golden frame — independent of ①②.
- Reviews: (a) **spec-compliance** review; (b) **parity-vs-OpenCL** review of the MSL kernel (the critical one). Windows build must stay green throughout (the `.cpp` changes must not break the existing MSVC build).

## 10. Out of Scope

- Notarization / paid Apple Developer account.
- `feat/ca-ghost` (frozen).
- Any kernel math change — this is a pure backend port; pixels must match the existing backends.
- An Xcode project file (Makefile suffices for CI; `.xcodeproj` only if a future manual-Mac-build path is wanted).
