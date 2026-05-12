# DomeLens OFX Fisheye v1.0 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port DomeLens Fusion v1.13 fisheye projection to a standalone DaVinci Resolve OFX plugin (CUDA + OpenCL + CPU), single-kernel architecture inspired by Gyroflow, with quality improvements (Lanczos4 sampling, spectral CA, supersampling).

**Architecture:** Single GPU compute kernel per backend. Math shared between CUDA and CPU via `shared_math.h` (`__device__ __host__ inline` macro); OpenCL kernel mirrors the math as a runtime-compiled string. Intermediate buffers not needed (no bloom in v1.0). OFX C++ Support library handles host dispatch.

**Tech Stack:** OpenFX 1.4 (C ABI + C++ Support library), CUDA Toolkit ≥ 12.4, OpenCL 1.2, Visual Studio 2022 (MSVC v143), Windows SDK 10.0.22xxx, C++17.

**Spec:** `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\docs\superpowers\specs\2026-05-12-domelens-ofx-fisheye-v1-design.md`

**Prerequisite:** OFX SDK at `H:\Tools\ResolveOFX_SDK\OpenFX\`, DomeLensProto demo at `H:\Tools\ResolveOFX_SDK\OpenFX\DomeLensProto\` (used as scaffold), DomeLens Fusion v1.13 macro at `H:\VibeCoding\Davinci_Plugins\DomeLens\settings\DomeLens.setting` (visual reference).

---

## File Structure

### Files created in this plan

```
H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\
├── .gitignore                                    ← Task 1
├── .gitattributes                                ← Task 1
├── README.md                                     ← Task 12
├── vendor\openfx-sdk\                            ← Task 1
│   ├── OpenFX-1.4\           (copied from SDK)
│   └── Support\              (copied from SDK)
├── src\
│   ├── DomeLensFisheye.h                         ← Task 2
│   ├── DomeLensFisheye.cpp                       ← Tasks 2, 4, 5, 8
│   └── kernels\
│       ├── shared_math.h                         ← Tasks 3, 7, 8
│       ├── CudaKernel.cu                         ← Tasks 6, 7, 8
│       └── OpenCLKernel.cpp                      ← Task 9
├── projects\
│   ├── DomeLensFisheye.sln                       ← Task 2
│   ├── DomeLensFisheye.vcxproj                   ← Task 2
│   └── DomeLensFisheye.vcxproj.user              ← Task 2
├── tests\
│   ├── math_check\
│   │   ├── math_check.cpp                        ← Task 3
│   │   └── math_check.vcxproj                    ← Task 3
│   └── cross_backend\
│       └── compare_backends.py                   ← Task 10
└── scripts\
    └── install_to_resolve.ps1                    ← Task 12
```

### Responsibility per file

| File | Responsibility |
|---|---|
| `DomeLensFisheye.h` | Factory class declaration (forward decl for `OFX::PluginFactoryHelper` subclass) |
| `DomeLensFisheye.cpp` | OFX descriptors, parameter UI, `ImageProcessor` subclass, render dispatcher, CPU fallback path |
| `shared_math.h` | Inline math: fisheye projection, band gate, soft alpha, bilinear/bicubic/lanczos4 sample functions, Lanczos LUT. Used by both CUDA `.cu` and CPU `.cpp` |
| `CudaKernel.cu` | CUDA `__global__` kernel + `RunCudaKernel` wrapper. Includes `shared_math.h` |
| `OpenCLKernel.cpp` | OpenCL kernel as raw string literal (mirrors `shared_math.h` math) + `RunOpenCLKernel` wrapper with `clCreateProgramWithSource`/cache |
| `math_check.cpp` | Standalone host program that calls `shared_math.h` functions and prints/asserts known reference values. No OFX/CUDA dependency |
| `compare_backends.py` | Cross-backend pixel-diff harness: renders same clip via CUDA/OpenCL/CPU paths in Resolve (manual switching), diffs frames |
| `install_to_resolve.ps1` | Optional user-runnable copy-to-Plugins helper |

---

## Tasks Overview

| # | Title | Output | Tests |
|---|---|---|---|
| 1 | Project skeleton + vendor SDK | `vendor/`, `.gitignore`, optional git init | Directory layout exists |
| 2 | Fork DomeLensProto into DomeLensFisheye | `src/`, `projects/`, first build | Empty plugin compiles, bundle generated |
| 3 | `shared_math.h` + standalone math check | Math functions verified against reference values | `math_check.exe` passes |
| 4 | 9-parameter UI | UI shows in Resolve OpenFX panel | Manual: parameters visible, defaults correct |
| 5 | CPU `multiThreadProcessImages` baseline | Fisheye effect renders via CPU path | Manual: visible fisheye on clip |
| 6 | CUDA kernel main path | Fisheye via CUDA path | CPU vs CUDA pixel diff < 2/255 |
| 7 | Three sampling modes (Bilinear/Bicubic/Lanczos4) | All 3 modes work CPU + CUDA | Switching mode changes sharpness visibly |
| 8 | Spectral CA + supersampling | CA + super work CPU + CUDA | Edge color split visible at edgeDisp=1 |
| 9 | OpenCL kernel mirror | OpenCL path renders identically | CPU vs CUDA vs OpenCL diff < 2/255 |
| 10 | Cross-backend diff script | `compare_backends.py` automated diff | All 3 backends within 2/255 |
| 11 | Visual comparison vs Fusion v1.13 | User-led, side-by-side comparison frames | User accepts visual parity or improvement |
| 12 | README + installer + plugin ID | Release-ready bundle | User installs to Resolve, plugin loads, version = 1.0.0 |

---

## Task 1: Project skeleton + vendor SDK

**Files:**
- Create: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\.gitignore`
- Create: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\.gitattributes`
- Create: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\vendor\openfx-sdk\` (copied tree)

- [ ] **Step 1.1: Confirm SDK source exists**

Run:
```powershell
Test-Path 'H:\Tools\ResolveOFX_SDK\OpenFX\OpenFX-1.4\include\ofxCore.h'
Test-Path 'H:\Tools\ResolveOFX_SDK\OpenFX\Support\include\ofxsImageEffect.h'
```
Expected: both `True`. If false, stop and re-clone SDK from https://github.com/illusionyy/DaVinci-Resolve-OpenFX-Samples.

- [ ] **Step 1.2: Vendor SDK into project**

Run:
```powershell
$src = 'H:\Tools\ResolveOFX_SDK\OpenFX'
$dst = 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\vendor\openfx-sdk'
New-Item -ItemType Directory -Force -Path $dst | Out-Null
Copy-Item "$src\OpenFX-1.4" $dst -Recurse -Force
Copy-Item "$src\Support" $dst -Recurse -Force
```
Verify:
```powershell
Test-Path "$dst\OpenFX-1.4\include\ofxCore.h"
Test-Path "$dst\Support\include\ofxsImageEffect.h"
(Get-ChildItem "$dst\Support\Library\*.cpp").Count
```
Expected: `True`, `True`, and a count ≥ 5 (`ofxsCore.cpp`, `ofxsImageEffect.cpp`, etc.).

- [ ] **Step 1.3: Create `.gitignore`**

Write `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\.gitignore`:
```
# Build output
x64/
projects/x64/
*.ofx.bundle/
**/*.bundle/
.vs/
*.user
*.suo
*.cache
*.tlog
*.obj
*.pdb
*.ilk
*.exp
*.iobj
*.ipdb
*.log

# Temp research files
_research_tmp/

# OS / editor
.DS_Store
Thumbs.db
*.swp
```

- [ ] **Step 1.4: Create `.gitattributes`**

Write `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\.gitattributes`:
```
* text=auto eol=lf
*.cpp text eol=lf
*.h text eol=lf
*.cu text eol=lf
*.cl text eol=lf
*.bat text eol=crlf
*.ps1 text eol=crlf
*.png binary
*.jpg binary
*.tif binary
```

- [ ] **Step 1.5: Initialize git repository (optional but recommended)**

Ask the user whether to `git init` the project. If yes:
```powershell
cd 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX'
git init
git add .gitignore .gitattributes vendor/
git commit -m "chore: vendor OFX SDK and add gitignore/gitattributes"
```
If no, skip all `git commit` steps in this plan (they remain optional).

- [ ] **Step 1.6: Verify**

Run:
```powershell
Get-ChildItem 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX' -Force
```
Expected: `.gitignore`, `.gitattributes`, `docs/`, `vendor/` (the user may also see `.git/` if step 1.5 ran).

---

## Task 2: Fork DomeLensProto into DomeLensFisheye + first build

**Files:**
- Create: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\src\DomeLensFisheye.h`
- Create: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\src\DomeLensFisheye.cpp`
- Create: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\src\kernels\CudaKernel.cu`
- Create: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\src\kernels\OpenCLKernel.cpp`
- Create: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLensFisheye.sln`
- Create: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLensFisheye.vcxproj`

- [ ] **Step 2.1: Copy Proto sources**

```powershell
$src = 'H:\Tools\ResolveOFX_SDK\OpenFX\DomeLensProto'
$srcDst = 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\src'
$projDst = 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects'
$kernelsDst = "$srcDst\kernels"
New-Item -ItemType Directory -Force -Path $srcDst, $projDst, $kernelsDst | Out-Null

Copy-Item "$src\DomeLensProto.h"   "$srcDst\DomeLensFisheye.h" -Force
Copy-Item "$src\DomeLensProto.cpp" "$srcDst\DomeLensFisheye.cpp" -Force
Copy-Item "$src\CudaKernel.cu"     "$kernelsDst\CudaKernel.cu" -Force
Copy-Item "$src\OpenCLKernel.cpp"  "$kernelsDst\OpenCLKernel.cpp" -Force
Copy-Item "$src\DomeLensProto.sln"     "$projDst\DomeLensFisheye.sln" -Force
Copy-Item "$src\DomeLensProto.vcxproj" "$projDst\DomeLensFisheye.vcxproj" -Force
```

- [ ] **Step 2.2: Rename `DomeLensProto` → `DomeLensFisheye` in source files**

In each of `src/DomeLensFisheye.h`, `src/DomeLensFisheye.cpp`, `src/kernels/CudaKernel.cu`, `src/kernels/OpenCLKernel.cpp`:
- Find/replace `DomeLensProto` → `DomeLensFisheye` (case-sensitive)
- Find/replace `domelensproto` → `domelensfisheye`

In `DomeLensFisheye.cpp`, update the plugin metadata constants:
```cpp
#define kPluginName        "Dome Lens — Fisheye"
#define kPluginGrouping    "DomeLens"
#define kPluginDescription "Fisheye lens distortion with edge refraction, spectral chromatic aberration, and Lanczos4 sampling."
#define kPluginIdentifier  "com.vibecoding.domelens.fisheye"
#define kPluginVersionMajor 1
#define kPluginVersionMinor 0
```
(Plugin identifier is the spec's placeholder — final value still TBD per spec §10, but locked now to a valid format so the first load works.)

- [ ] **Step 2.3: Generate new ProjectGuid for vcxproj**

Generate a fresh GUID:
```powershell
$guid = '{' + [guid]::NewGuid().ToString().ToUpper() + '}'
$guid
```
Note the value. In `projects/DomeLensFisheye.vcxproj` replace the existing `<ProjectGuid>{...}</ProjectGuid>` with the new GUID. In `projects/DomeLensFisheye.sln` replace the same old GUID with the new one in BOTH locations (Project line + ProjectConfigurationPlatforms).

Also find/replace `DomeLensProto` → `DomeLensFisheye` (case-sensitive) throughout `.sln` and `.vcxproj`. This catches `<RootNamespace>`, `<TargetName>`, output bundle name, and post-build copy command.

- [ ] **Step 2.4: Fix include paths in vcxproj for vendored SDK**

In `projects/DomeLensFisheye.vcxproj`, find `<AdditionalIncludeDirectories>` entries and replace SDK-relative paths with vendor-relative paths. The Proto used `..\OpenFX-1.4\include;..\Support\include;...`. Change to:
```xml
<AdditionalIncludeDirectories>..\vendor\openfx-sdk\OpenFX-1.4\include;..\vendor\openfx-sdk\Support\include;..\vendor\openfx-sdk\Support\Plugins\include;%(AdditionalIncludeDirectories)</AdditionalIncludeDirectories>
```
Apply to BOTH Debug and Release configurations.

Then update the `<ClCompile>` entries that pull Support library .cpp files (Proto referenced `..\Support\Library\ofxsCore.cpp` etc.). Replace `..\Support\Library\` with `..\vendor\openfx-sdk\Support\Library\` throughout the vcxproj. The Support `.cpp` files that need to be in the project are:
```
ofxsCore.cpp
ofxsImageEffect.cpp
ofxsInteract.cpp
ofxsLog.cpp
ofxsMultiThread.cpp
ofxsParams.cpp
ofxsProperty.cpp
ofxsPropertyValidation.cpp
```

Verify all 8 are referenced; if any is missing add a `<ClCompile Include="..\vendor\openfx-sdk\Support\Library\<name>.cpp" />` line.

- [ ] **Step 2.5: Fix source file paths in vcxproj**

Proto's vcxproj referenced source files in the project root (e.g. `<ClCompile Include="DomeLensProto.cpp" />`). After the file move into `src/` and `src/kernels/`, update:
```xml
<ClCompile Include="..\src\DomeLensFisheye.cpp" />
<ClCompile Include="..\src\kernels\OpenCLKernel.cpp" />
<ClInclude Include="..\src\DomeLensFisheye.h" />
<CudaCompile Include="..\src\kernels\CudaKernel.cu" />
```

- [ ] **Step 2.6: Verify CUDA build customization**

Open `projects/DomeLensFisheye.vcxproj` in a text editor. Confirm it imports:
```xml
<ImportGroup Label="ExtensionSettings">
  <Import Project="$(VCTargetsPath)\BuildCustomizations\CUDA 12.6.props" />
</ImportGroup>
```
(or the CUDA version you have installed — check with `nvcc --version`). If the version mismatches, edit to match. If the customization file is missing from VS BuildCustomizations, follow ofx_workflow_guide.md §1.3 to copy the CUDA MSBuild integration files.

- [ ] **Step 2.7: First build**

```powershell
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vsRoot  = & $vswhere -latest -property installationPath
$msbuild = "$vsRoot\MSBuild\Current\Bin\MSBuild.exe"

& $msbuild 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLensFisheye.sln' /p:Configuration=Release /p:Platform=x64 /m
```
Expected: `Build succeeded.` and `0 Error(s)`.

Common failures (per ofx_workflow_guide.md §5):
- CUDA version unsupported → install CUDA 12.4+ or set `--allow-unsupported-compiler`
- GBK encoding warning → make sure no `—`/Chinese chars in source files
- Include path not found → re-check Step 2.4

- [ ] **Step 2.8: Verify bundle exists**

```powershell
$bundle = 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\x64\Release\DomeLensFisheye.ofx.bundle'
Test-Path "$bundle\Contents\Win64\DomeLensFisheye.ofx"
(Get-Item "$bundle\Contents\Win64\DomeLensFisheye.ofx").Length
```
Expected: `True`, and file size > 100 KB (rough sanity).

- [ ] **Step 2.9: Smoke test in Resolve**

Manual: copy bundle to `C:\Program Files\Common Files\OFX\Plugins\`, restart Resolve, look for `DomeLens > Dome Lens — Fisheye` in the OpenFX Effects panel. Drop on a clip. At this stage UI parameters will still be Proto's set — that's fine, this just confirms the OFX framework loads.

```powershell
# Manual install (Admin):
$bundle = 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\x64\Release\DomeLensFisheye.ofx.bundle'
Copy-Item $bundle 'C:\Program Files\Common Files\OFX\Plugins\' -Recurse -Force
```
Expected: plugin appears, drops on clip without Resolve crash.

- [ ] **Step 2.10: Commit**

```powershell
git add src projects
git commit -m "chore: fork DomeLensProto scaffold to DomeLensFisheye, vendored include paths, first build green"
```

---

## Task 3: `shared_math.h` + standalone math check

**Files:**
- Create: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\src\kernels\shared_math.h`
- Create: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\tests\math_check\math_check.cpp`
- Create: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\tests\math_check\math_check.vcxproj`

- [ ] **Step 3.1: Write the test program first (math_check.cpp)**

Write `tests/math_check/math_check.cpp`:
```cpp
// Standalone reference test for shared_math.h
// No CUDA, no OFX. Pure CPU host code with known reference values.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "../../src/kernels/shared_math.h"

static int g_failures = 0;

static void check(const char* name, float actual, float expected, float tol = 1e-4f) {
    float diff = std::fabs(actual - expected);
    if (diff <= tol) {
        std::printf("[ OK ]  %-40s actual=%.6f expected=%.6f\n", name, actual, expected);
    } else {
        std::printf("[FAIL]  %-40s actual=%.6f expected=%.6f diff=%.6f\n",
                    name, actual, expected, diff);
        ++g_failures;
    }
}

int main() {
    // fisheye_project: radial=0 should return 0 (no distortion at center)
    check("fisheye_project(r=0, fov=170, peep=0)",
          fisheye_project(0.0f, 170.0f, 0.0f), 0.0f);

    // fisheye_project: radial=1 should return 1 (normalization at sphere edge)
    check("fisheye_project(r=1, fov=170, peep=0)",
          fisheye_project(1.0f, 170.0f, 0.0f), 1.0f);

    // fisheye_project: radial=0.5, fov=170, peep=0:
    // exponent p = 1 + (170*170/8100 - 1) * pow(0.5, 0) = 1 + (3.567 - 1) * 1 = 3.567
    // r^p = 0.5^3.567 = 0.0843...
    check("fisheye_project(r=0.5, fov=170, peep=0)",
          fisheye_project(0.5f, 170.0f, 0.0f), std::pow(0.5f, 3.567901f), 1e-3f);

    // compute_band_gate: radial=0 (deep inside sphere) → t=0
    check("compute_band_gate(r=0, w=0.05)",
          compute_band_gate(0.0f, 0.05f), 0.0f);

    // compute_band_gate: radial=1 (at sphere edge) → t=1
    check("compute_band_gate(r=1, w=0.05)",
          compute_band_gate(1.0f, 0.05f), 1.0f);

    // compute_band_gate: radial=0.975 (midway in 0.05 band) → t=0.5
    check("compute_band_gate(r=0.975, w=0.05)",
          compute_band_gate(0.975f, 0.05f), 0.5f);

    // soft_alpha: radial=0 → 1 (fully inside)
    check("soft_alpha(r=0, soft=0.02)",
          soft_alpha(0.0f, 0.02f), 1.0f);

    // soft_alpha: radial=1 → 0 (right at edge)
    check("soft_alpha(r=1, soft=0.02)",
          soft_alpha(1.0f, 0.02f), 0.0f);

    // soft_alpha: radial=0.99 (midway in 0.02 soft band) → 0.5
    check("soft_alpha(r=0.99, soft=0.02)",
          soft_alpha(0.99f, 0.02f), 0.5f);

    // Lanczos weight at x=0 → 1.0 (peak)
    check("lanczos4_weight(0)",
          lanczos4_weight(0.0f), 1.0f);

    // Lanczos weight at x=1 → ~0 (zero crossing)
    check("lanczos4_weight(1)",
          lanczos4_weight(1.0f), 0.0f, 1e-3f);

    // Lanczos weight at x=4 → 0 (cutoff)
    check("lanczos4_weight(4)",
          lanczos4_weight(4.0f), 0.0f);

    // Lanczos weight at x>4 → 0
    check("lanczos4_weight(5)",
          lanczos4_weight(5.0f), 0.0f);

    if (g_failures == 0) {
        std::printf("\nAll math checks passed.\n");
        return 0;
    }
    std::printf("\n%d math check(s) FAILED.\n", g_failures);
    return 1;
}
```

- [ ] **Step 3.2: Create math_check vcxproj**

Write `tests/math_check/math_check.vcxproj` (minimal console x64 Release project):
```xml
<?xml version="1.0" encoding="utf-8"?>
<Project DefaultTargets="Build" xmlns="http://schemas.microsoft.com/developer/msbuild/2003">
  <ItemGroup Label="ProjectConfigurations">
    <ProjectConfiguration Include="Release|x64">
      <Configuration>Release</Configuration>
      <Platform>x64</Platform>
    </ProjectConfiguration>
  </ItemGroup>
  <PropertyGroup Label="Globals">
    <ProjectGuid>{REPLACE_WITH_NEW_GUID}</ProjectGuid>
    <RootNamespace>math_check</RootNamespace>
    <WindowsTargetPlatformVersion>10.0</WindowsTargetPlatformVersion>
  </PropertyGroup>
  <Import Project="$(VCTargetsPath)\Microsoft.Cpp.Default.props" />
  <PropertyGroup>
    <ConfigurationType>Application</ConfigurationType>
    <PlatformToolset>v143</PlatformToolset>
    <CharacterSet>Unicode</CharacterSet>
    <UseDebugLibraries>false</UseDebugLibraries>
    <WholeProgramOptimization>true</WholeProgramOptimization>
  </PropertyGroup>
  <Import Project="$(VCTargetsPath)\Microsoft.Cpp.props" />
  <ItemDefinitionGroup>
    <ClCompile>
      <LanguageStandard>stdcpp17</LanguageStandard>
      <Optimization>MaxSpeed</Optimization>
    </ClCompile>
  </ItemDefinitionGroup>
  <ItemGroup>
    <ClCompile Include="math_check.cpp" />
  </ItemGroup>
  <Import Project="$(VCTargetsPath)\Microsoft.Cpp.targets" />
</Project>
```
Replace `{REPLACE_WITH_NEW_GUID}` with a fresh GUID (use `[guid]::NewGuid()` in PowerShell).

- [ ] **Step 3.3: Run test, expect failure (no shared_math.h yet)**

```powershell
& $msbuild 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\tests\math_check\math_check.vcxproj' /p:Configuration=Release /p:Platform=x64
```
Expected: Build FAILS with `'shared_math.h': No such file or directory` — confirming the test sees the missing header.

- [ ] **Step 3.4: Write `shared_math.h`**

Write `src/kernels/shared_math.h`:
```cpp
#ifndef DOMELENS_SHARED_MATH_H
#define DOMELENS_SHARED_MATH_H

#include <math.h>

#ifdef __CUDACC__
  #define DLF_DEV_HOST __device__ __host__ inline
#else
  #define DLF_DEV_HOST static inline
#endif

// ---------------- Geometry ----------------

// radial scaled by viewRadius; aspect-corrected s1=max(W/H,1), s2=max(H/W,1)
DLF_DEV_HOST float compute_radial(float u, float v, float s1, float s2, float viewRadius) {
    float dx = (u - 0.5f) * 2.0f * s1;
    float dy = (v - 0.5f) * 2.0f * s2;
    float r = sqrtf(dx*dx + dy*dy);
    return r / fmaxf(viewRadius, 0.001f);
}

DLF_DEV_HOST float compute_theta(float u, float v) {
    return atan2f(v - 0.5f, u - 0.5f);
}

// Fisheye polynomial projection. Self-normalizing: r=0→0, r=1→1.
// exponent p = 1 + (fov^2/8100 - 1) * r^(peephole*8)
DLF_DEV_HOST float fisheye_project(float radial, float fov, float peephole) {
    if (radial <= 0.0f) return 0.0f;
    float exponent = 1.0f + (fov*fov/8100.0f - 1.0f) * powf(radial, peephole * 8.0f);
    return powf(radial, exponent);
}

// Band gate: 0 deep inside, ramps to 1 at sphere edge over `edgeWidth`.
DLF_DEV_HOST float compute_band_gate(float radial, float edgeWidth) {
    float w = fmaxf(edgeWidth, 0.001f);
    float t = (radial + w - 1.0f) / w;
    if (t < 0.0f) return 0.0f;
    if (t > 1.0f) return 1.0f;
    return t;
}

// Soft alpha: 1 deep inside, ramps to 0 at radial=1 over `softness`.
DLF_DEV_HOST float soft_alpha(float radial, float softness) {
    float s = fmaxf(softness, 0.001f);
    float a = (1.0f - radial) / s;
    if (a < 0.0f) return 0.0f;
    if (a > 1.0f) return 1.0f;
    return a;
}

// ---------------- Sampling ----------------

// Bilinear (4-tap). c = channel offset (0=R, 1=G, 2=B, 3=A).
DLF_DEV_HOST float sample_bilinear(const float* img, int W, int H, float fx, float fy, int c) {
    fx -= 0.5f; fy -= 0.5f;
    int x0 = (int)floorf(fx); int x1 = x0 + 1;
    int y0 = (int)floorf(fy); int y1 = y0 + 1;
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

// Mitchell-Netravali B=1/3, C=1/3 — for bicubic sampling weight at distance x.
DLF_DEV_HOST float mitchell_weight(float x) {
    x = fabsf(x);
    const float B = 1.0f/3.0f;
    const float C = 1.0f/3.0f;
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

// Bicubic Mitchell (16-tap). 4x4 neighbourhood around (fx,fy).
DLF_DEV_HOST float sample_bicubic(const float* img, int W, int H, float fx, float fy, int c) {
    fx -= 0.5f; fy -= 0.5f;
    int ix = (int)floorf(fx);
    int iy = (int)floorf(fy);
    float dx = fx - (float)ix;
    float dy = fy - (float)iy;
    float sum = 0.0f;
    for (int j = -1; j <= 2; ++j) {
        int yy = iy + j;
        if (yy < 0 || yy >= H) continue;
        float wy = mitchell_weight((float)j - dy);
        for (int i = -1; i <= 2; ++i) {
            int xx = ix + i;
            if (xx < 0 || xx >= W) continue;
            float wx = mitchell_weight((float)i - dx);
            sum += img[(yy*W + xx)*4 + c] * wx * wy;
        }
    }
    return sum;
}

// Lanczos-4 separable kernel weight. a=4 (8-tap radius in each axis).
// sinc(πx) * sinc(πx/4), zeroed beyond |x| >= 4.
DLF_DEV_HOST float lanczos4_weight(float x) {
    x = fabsf(x);
    if (x >= 4.0f) return 0.0f;
    if (x < 1e-6f) return 1.0f;
    const float PI = 3.14159265358979323846f;
    float a = PI * x;
    float b = a * 0.25f;
    return (sinf(a) / a) * (sinf(b) / b);
}

// Lanczos-4 sample (64-tap, 8x8 neighbourhood).
DLF_DEV_HOST float sample_lanczos4(const float* img, int W, int H, float fx, float fy, int c) {
    fx -= 0.5f; fy -= 0.5f;
    int ix = (int)floorf(fx);
    int iy = (int)floorf(fy);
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

// Dispatch by sampling mode (0=bilinear, 1=bicubic, 2=lanczos4).
DLF_DEV_HOST float sample_channel(const float* img, int W, int H,
                                  float fx, float fy, int c, int mode) {
    if (mode == 0) return sample_bilinear(img, W, H, fx, fy, c);
    if (mode == 1) return sample_bicubic (img, W, H, fx, fy, c);
    return sample_lanczos4(img, W, H, fx, fy, c);
}

#endif // DOMELENS_SHARED_MATH_H
```

- [ ] **Step 3.5: Run test, expect pass**

```powershell
& $msbuild 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\tests\math_check\math_check.vcxproj' /p:Configuration=Release /p:Platform=x64
& 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\tests\math_check\x64\Release\math_check.exe'
```
Expected:
```
[ OK ]  fisheye_project(r=0, fov=170, peep=0)    actual=0.000000 expected=0.000000
[ OK ]  fisheye_project(r=1, fov=170, peep=0)    actual=1.000000 expected=1.000000
... (13 OK lines total)
All math checks passed.
```
Process exit code 0.

If any check fails, fix the corresponding function in `shared_math.h` and re-run.

- [ ] **Step 3.6: Commit**

```powershell
git add src/kernels/shared_math.h tests/math_check/
git commit -m "feat: shared_math.h with fisheye projection, band/alpha gates, bilinear/bicubic/lanczos4 sampling"
```

---

## Task 4: 9-parameter UI

**Files:**
- Modify: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\src\DomeLensFisheye.cpp` (replace `describeInContext` body)

- [ ] **Step 4.1: Define parameter name constants**

In `DomeLensFisheye.cpp`, near the top after the `#define kPluginXxx` block, add:
```cpp
// Parameter IDs (stable, used by Resolve to identify keyframes/automation)
#define kParamFov         "fov"
#define kParamViewRadius  "viewRadius"
#define kParamPeephole    "peephole"
#define kParamEdgeWidth   "edgeWidth"
#define kParamEdgeSoft    "edgeSoftness"
#define kParamEdgeRefr    "edgeRefraction"
#define kParamEdgeDisp    "edgeDispersion"
#define kParamSamplingMode "samplingMode"
#define kParamSuperSample  "superSample"
```

- [ ] **Step 4.2: Replace `describeInContext` body with 9-parameter UI**

Find the existing `describeInContext` method in `DomeLensFisheye.cpp`. Replace its body with:
```cpp
void DomeLensFisheyeFactory::describeInContext(OFX::ImageEffectDescriptor& p_Desc, OFX::ContextEnum /*p_Context*/)
{
    // Input/output clips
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
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamFov);
        p->setLabels("FOV", "FOV", "FOV");
        p->setHint("Fisheye field of view in degrees.");
        p->setDefault(170.0);
        p->setRange(90.0, 179.0);
        p->setDisplayRange(90.0, 179.0);
        p->setIncrement(1.0);
        p->setDoubleType(OFX::eDoubleTypeAngle);
        lensPage->addChild(*p);
    }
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
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamPeephole);
        p->setLabels("Center Compensation", "Center Compensation", "Center Compensation");
        p->setHint("Flattens distortion at the centre of the lens.");
        p->setDefault(0.0);
        p->setRange(0.0, 1.0);
        p->setDisplayRange(0.0, 1.0);
        p->setIncrement(0.01);
        lensPage->addChild(*p);
    }

    // ---- Page: Edge ----
    OFX::PageParamDescriptor* edgePage = p_Desc.definePageParam("Edge");
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamEdgeWidth);
        p->setLabels("Edge Width", "Edge Width", "Edge Width");
        p->setHint("Width of the refraction band at the sphere edge.");
        p->setDefault(0.05);
        p->setRange(0.0, 0.2);
        p->setDisplayRange(0.0, 0.2);
        p->setIncrement(0.005);
        edgePage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamEdgeSoft);
        p->setLabels("Edge Softness", "Edge Softness", "Edge Softness");
        p->setHint("Width of the alpha falloff at the sphere edge.");
        p->setDefault(0.02);
        p->setRange(0.0, 0.5);
        p->setDisplayRange(0.0, 0.5);
        p->setIncrement(0.005);
        edgePage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamEdgeRefr);
        p->setLabels("Edge Refraction", "Edge Refraction", "Edge Refraction");
        p->setHint("Strength of radial refraction inside the edge band.");
        p->setDefault(0.30);
        p->setRange(0.0, 1.0);
        p->setDisplayRange(0.0, 1.0);
        p->setIncrement(0.01);
        edgePage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamEdgeDisp);
        p->setLabels("Edge Dispersion", "Edge Dispersion", "Edge Dispersion");
        p->setHint("Spectral chromatic aberration strength along the radial axis.");
        p->setDefault(1.0);
        p->setRange(0.0, 2.0);
        p->setDisplayRange(0.0, 2.0);
        p->setIncrement(0.01);
        edgePage->addChild(*p);
    }

    // ---- Page: Quality ----
    OFX::PageParamDescriptor* qualityPage = p_Desc.definePageParam("Quality");
    {
        OFX::ChoiceParamDescriptor* c = p_Desc.defineChoiceParam(kParamSamplingMode);
        c->setLabels("Sampling Mode", "Sampling Mode", "Sampling Mode");
        c->setHint("Pixel resampling kernel. Lanczos4 is sharpest, bilinear is fastest.");
        c->appendOption("Bilinear");   // index 0
        c->appendOption("Bicubic");    // index 1
        c->appendOption("Lanczos4");   // index 2
        c->setDefault(2);              // Lanczos4
        qualityPage->addChild(*c);
    }
    {
        OFX::ChoiceParamDescriptor* c = p_Desc.defineChoiceParam(kParamSuperSample);
        c->setLabels("Supersampling", "Supersampling", "Supersampling");
        c->setHint("Anti-aliasing via stochastic super-sampling. Use only on 8K or extreme FOV.");
        c->appendOption("Off");        // index 0
        c->appendOption("2x");         // index 1
        c->appendOption("4x");         // index 2
        c->setDefault(0);              // Off
        qualityPage->addChild(*c);
    }
}
```

- [ ] **Step 4.3: Update `describe` to declare GPU support flags**

Find `DomeLensFisheyeFactory::describe`. Ensure it contains (add if missing):
```cpp
void DomeLensFisheyeFactory::describe(OFX::ImageEffectDescriptor& p_Desc)
{
    p_Desc.setLabels(kPluginName, kPluginName, kPluginName);
    p_Desc.setPluginGrouping(kPluginGrouping);
    p_Desc.setPluginDescription(kPluginDescription);

    p_Desc.addSupportedContext(OFX::eContextFilter);
    p_Desc.addSupportedContext(OFX::eContextGeneral);
    p_Desc.addSupportedPixelDepth(OFX::eBitDepthFloat);

    p_Desc.setSingleInstance(false);
    p_Desc.setHostFrameThreading(false);
    p_Desc.setSupportsMultiResolution(false);
    p_Desc.setSupportsTiles(false);
    p_Desc.setTemporalClipAccess(false);
    p_Desc.setRenderTwiceAlways(false);
    p_Desc.setSupportsMultipleClipPARs(false);
    p_Desc.setSupportsMultipleClipDepths(false);
    p_Desc.setRenderThreadSafety(OFX::eRenderFullySafe);

    // GPU support
    p_Desc.setSupportsOpenCLRender(true);
#ifndef __APPLE__
    p_Desc.setSupportsCudaRender(true);
    p_Desc.setSupportsCudaStream(true);
#endif
    // Metal left for v2
    p_Desc.setNoSpatialAwareness(false);  // refraction reads neighbour pixels
}
```

- [ ] **Step 4.4: Rebuild and verify UI**

```powershell
& $msbuild 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLensFisheye.sln' /p:Configuration=Release /p:Platform=x64 /m
```
Expected: `Build succeeded.`

Manual: install bundle, restart Resolve, drop plugin on clip. Expected: panel shows 3 pages (Lens / Edge / Quality), 9 controls, defaults match spec §4.

If any parameter is missing or default is wrong, fix in `describeInContext` and rebuild.

- [ ] **Step 4.5: Commit**

```powershell
git add src/DomeLensFisheye.cpp
git commit -m "feat: 9-parameter UI (Lens/Edge/Quality pages) per spec §4"
```

---

## Task 5: CPU `multiThreadProcessImages` baseline

**Files:**
- Modify: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\src\DomeLensFisheye.cpp` (ImageProcessor subclass + render dispatcher)

This task implements the CPU path first — it's the ground truth for cross-backend diffs and the only path that can be debugged with a regular debugger.

- [ ] **Step 5.1: Add includes**

At the top of `DomeLensFisheye.cpp` (after existing includes), add:
```cpp
#include "kernels/shared_math.h"
#include "ofxsImageEffect.h"
#include "ofxsProcessing.h"
#include "ofxsMultiThread.h"
```

(Some of these may already be there from Proto. Leave duplicates as-is — `#include` guards handle it. Do NOT include `shared_math.h` from within a CUDA `__device__` context block in this file.)

- [ ] **Step 5.2: Define the ImageProcessor subclass**

Replace the existing Proto processor class declaration with:
```cpp
class DomeLensFisheyeProcessor : public OFX::ImageProcessor
{
public:
    explicit DomeLensFisheyeProcessor(OFX::ImageEffect& p_Instance);

    virtual void processImagesCUDA() override;
    virtual void processImagesOpenCL() override;
    virtual void multiThreadProcessImages(OfxRectI p_ProcWindow) override;

    void setSrcImg(OFX::Image* p_SrcImg);
    void setParams(float fov, float viewRadius, float peephole,
                   float edgeWidth, float edgeSoft, float edgeRefr, float edgeDisp,
                   int samplingMode, int superSample);

private:
    OFX::Image* _srcImg;
    float _fov, _vrad, _peep;
    float _ew, _es, _er, _ed;
    int   _samplingMode, _superSample;
};

DomeLensFisheyeProcessor::DomeLensFisheyeProcessor(OFX::ImageEffect& p_Instance)
    : OFX::ImageProcessor(p_Instance), _srcImg(nullptr),
      _fov(170.f), _vrad(0.85f), _peep(0.f),
      _ew(0.05f), _es(0.02f), _er(0.3f), _ed(1.f),
      _samplingMode(2), _superSample(0)
{}

void DomeLensFisheyeProcessor::setSrcImg(OFX::Image* p_SrcImg) { _srcImg = p_SrcImg; }

void DomeLensFisheyeProcessor::setParams(float fov, float viewRadius, float peephole,
                                         float edgeWidth, float edgeSoft, float edgeRefr, float edgeDisp,
                                         int samplingMode, int superSample)
{
    _fov = fov; _vrad = viewRadius; _peep = peephole;
    _ew = edgeWidth; _es = edgeSoft; _er = edgeRefr; _ed = edgeDisp;
    _samplingMode = samplingMode; _superSample = superSample;
}
```

- [ ] **Step 5.3: Implement `multiThreadProcessImages` (CPU baseline)**

Add after the class:
```cpp
void DomeLensFisheyeProcessor::multiThreadProcessImages(OfxRectI p_ProcWindow)
{
    OfxRectI bounds = _srcImg->getRegionOfDefinition();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;
    const float s1 = fmaxf((float)W / (float)H, 1.0f);
    const float s2 = fmaxf((float)H / (float)W, 1.0f);

    const float* src = static_cast<const float*>(_srcImg->getPixelData());

    const int jitterN = (_superSample == 0) ? 1 : (_superSample == 1 ? 2 : 4);  // 1x, 2x, 4x
    const float jStep = 1.0f / (float)jitterN;
    const float jHalf = jStep * 0.5f;

    for (int y = p_ProcWindow.y1; y < p_ProcWindow.y2; ++y) {
        if (_effect.abort()) break;
        float* dstRow = static_cast<float*>(_dstImg->getPixelAddress(p_ProcWindow.x1, y));

        for (int x = p_ProcWindow.x1; x < p_ProcWindow.x2; ++x) {
            float R = 0, G = 0, B = 0, A = 0;
            int samples = 0;

            for (int jy = 0; jy < jitterN; ++jy) {
                float subY = (float)y + jHalf + (float)jy * jStep;
                float v = subY / (float)H;

                for (int jx = 0; jx < jitterN; ++jx) {
                    float subX = (float)x + jHalf + (float)jx * jStep;
                    float u = subX / (float)W;

                    float radial = compute_radial(u, v, s1, s2, _vrad);
                    float theta  = compute_theta(u, v);

                    float projR = fisheye_project(radial, _fov, _peep);
                    float bandT = compute_band_gate(radial, _ew);
                    float refrR = projR + bandT * _er * 0.05f;

                    float rOff = -bandT * _ed * 0.01f;
                    float bOff = +bandT * _ed * 0.01f;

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
                    float a = soft_alpha(radial, _es);

                    R += r; G += g; B += b; A += a;
                    ++samples;
                }
            }

            float inv = (samples > 0) ? 1.0f / (float)samples : 0.0f;
            R *= inv; G *= inv; B *= inv; A *= inv;

            // Pre-multiplied alpha
            dstRow[0] = R * A;
            dstRow[1] = G * A;
            dstRow[2] = B * A;
            dstRow[3] = A;
            dstRow += 4;
        }
    }
}
```

- [ ] **Step 5.4: Stub GPU paths to fall through to CPU**

```cpp
void DomeLensFisheyeProcessor::processImagesCUDA()   { multiThreadProcessImages(_renderWindow); }
void DomeLensFisheyeProcessor::processImagesOpenCL() { multiThreadProcessImages(_renderWindow); }
```
These will be replaced in Tasks 6 and 9.

- [ ] **Step 5.5: Implement render dispatcher**

Replace the existing Proto plugin instance class (likely named `DomeLensProtoPlugin`) — find/rename to `DomeLensFisheyePlugin` and update its render method:
```cpp
class DomeLensFisheyePlugin : public OFX::ImageEffect
{
public:
    explicit DomeLensFisheyePlugin(OfxImageEffectHandle p_Handle);
    virtual void render(const OFX::RenderArguments& p_Args) override;

private:
    void setupAndProcess(DomeLensFisheyeProcessor& p_Proc, const OFX::RenderArguments& p_Args);

    OFX::Clip* _dstClip;
    OFX::Clip* _srcClip;
    OFX::DoubleParam* _fov;
    OFX::DoubleParam* _viewRadius;
    OFX::DoubleParam* _peephole;
    OFX::DoubleParam* _edgeWidth;
    OFX::DoubleParam* _edgeSoft;
    OFX::DoubleParam* _edgeRefr;
    OFX::DoubleParam* _edgeDisp;
    OFX::ChoiceParam* _samplingMode;
    OFX::ChoiceParam* _superSample;
};

DomeLensFisheyePlugin::DomeLensFisheyePlugin(OfxImageEffectHandle p_Handle)
    : OFX::ImageEffect(p_Handle)
{
    _dstClip = fetchClip(kOfxImageEffectOutputClipName);
    _srcClip = fetchClip(kOfxImageEffectSimpleSourceClipName);

    _fov         = fetchDoubleParam(kParamFov);
    _viewRadius  = fetchDoubleParam(kParamViewRadius);
    _peephole    = fetchDoubleParam(kParamPeephole);
    _edgeWidth   = fetchDoubleParam(kParamEdgeWidth);
    _edgeSoft    = fetchDoubleParam(kParamEdgeSoft);
    _edgeRefr    = fetchDoubleParam(kParamEdgeRefr);
    _edgeDisp    = fetchDoubleParam(kParamEdgeDisp);
    _samplingMode = fetchChoiceParam(kParamSamplingMode);
    _superSample  = fetchChoiceParam(kParamSuperSample);
}

void DomeLensFisheyePlugin::render(const OFX::RenderArguments& p_Args)
{
    if (_dstClip->getPixelDepth() != OFX::eBitDepthFloat ||
        _dstClip->getPixelComponents() != OFX::ePixelComponentRGBA) {
        OFX::throwSuiteStatusException(kOfxStatErrUnsupported);
    }
    DomeLensFisheyeProcessor proc(*this);
    setupAndProcess(proc, p_Args);
}

void DomeLensFisheyePlugin::setupAndProcess(DomeLensFisheyeProcessor& p_Proc,
                                            const OFX::RenderArguments& p_Args)
{
    std::unique_ptr<OFX::Image> dst(_dstClip->fetchImage(p_Args.time));
    std::unique_ptr<OFX::Image> src(_srcClip->fetchImage(p_Args.time));

    double fov, vrad, peep, ew, es, er, ed;
    _fov->getValueAtTime(p_Args.time, fov);
    _viewRadius->getValueAtTime(p_Args.time, vrad);
    _peephole->getValueAtTime(p_Args.time, peep);
    _edgeWidth->getValueAtTime(p_Args.time, ew);
    _edgeSoft->getValueAtTime(p_Args.time, es);
    _edgeRefr->getValueAtTime(p_Args.time, er);
    _edgeDisp->getValueAtTime(p_Args.time, ed);

    // ChoiceParam uses reference-output form (see spec §4.1)
    int samplingMode = 0;
    int superSample  = 0;
    _samplingMode->getValueAtTime(p_Args.time, samplingMode);
    _superSample->getValueAtTime(p_Args.time, superSample);

    p_Proc.setParams((float)fov, (float)vrad, (float)peep,
                     (float)ew, (float)es, (float)er, (float)ed,
                     samplingMode, superSample);
    p_Proc.setDstImg(dst.get());
    p_Proc.setSrcImg(src.get());
    p_Proc.setRenderWindow(p_Args.renderWindow);
    p_Proc.process();
}
```

- [ ] **Step 5.6: Register the plugin instance in the factory**

Find `DomeLensFisheyeFactory::createInstance` (renamed in Task 2). Replace its body:
```cpp
OFX::ImageEffect* DomeLensFisheyeFactory::createInstance(OfxImageEffectHandle p_Handle, OFX::ContextEnum /*p_Context*/)
{
    return new DomeLensFisheyePlugin(p_Handle);
}
```

- [ ] **Step 5.7: Build, install, smoke test**

```powershell
& $msbuild 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLensFisheye.sln' /p:Configuration=Release /p:Platform=x64 /m
```
Expected: `Build succeeded.`

Install bundle to Resolve plugins folder (manual, see Step 2.9 commands), restart Resolve, drop on clip.

To force CPU path during this smoke test, in Resolve Preferences > Memory and GPU, set GPU configuration to Auto but keep an eye on Activity Monitor / Task Manager — if CUDA is enabled the GPU path will run (which is the stub fallback to CPU at this stage).

Expected visual: fisheye distortion visible (image bulges into a circle), edges softened by alpha, default FOV 170 gives strong barrel distortion. No edge color split yet (that comes in Task 8 once CA is wired through GPU — CPU already has it, so if you push `Edge Dispersion` slider you should see colour offset at the rim).

- [ ] **Step 5.8: Commit**

```powershell
git add src/DomeLensFisheye.cpp
git commit -m "feat: CPU multiThreadProcessImages baseline path with full fisheye + CA + supersampling"
```

---

## Task 6: CUDA kernel main path

**Files:**
- Modify: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\src\kernels\CudaKernel.cu`
- Modify: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\src\DomeLensFisheye.cpp` (`processImagesCUDA`)

- [ ] **Step 6.1: Rewrite `CudaKernel.cu`**

Replace contents of `src/kernels/CudaKernel.cu`:
```cuda
#include <cuda_runtime.h>
#include "shared_math.h"

__global__ void DomeLensFisheyeKernel(
    int W, int H,
    float fov, float vrad, float peep,
    float ew, float es, float er, float ed,
    int samplingMode, int superSample,
    const float* input, float* output)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    const float s1 = fmaxf((float)W / (float)H, 1.0f);
    const float s2 = fmaxf((float)H / (float)W, 1.0f);

    const int jitterN = (superSample == 0) ? 1 : (superSample == 1 ? 2 : 4);
    const float jStep = 1.0f / (float)jitterN;
    const float jHalf = jStep * 0.5f;

    float R = 0.f, G = 0.f, B = 0.f, A = 0.f;
    int samples = 0;

    for (int jy = 0; jy < jitterN; ++jy) {
        float subY = (float)y + jHalf + (float)jy * jStep;
        float v = subY / (float)H;

        for (int jx = 0; jx < jitterN; ++jx) {
            float subX = (float)x + jHalf + (float)jx * jStep;
            float u = subX / (float)W;

            float radial = compute_radial(u, v, s1, s2, vrad);
            float theta  = compute_theta(u, v);

            float projR = fisheye_project(radial, fov, peep);
            float bandT = compute_band_gate(radial, ew);
            float refrR = projR + bandT * er * 0.05f;

            float rOff = -bandT * ed * 0.01f;
            float bOff = +bandT * ed * 0.01f;

            float fxR = 0.5f + (refrR + rOff) * 0.495f * cosf(theta) / (2.f * s1);
            float fyR = 0.5f + (refrR + rOff) * 0.495f * sinf(theta) / (2.f * s2);
            float fxG = 0.5f + refrR          * 0.495f * cosf(theta) / (2.f * s1);
            float fyG = 0.5f + refrR          * 0.495f * sinf(theta) / (2.f * s2);
            float fxB = 0.5f + (refrR + bOff) * 0.495f * cosf(theta) / (2.f * s1);
            float fyB = 0.5f + (refrR + bOff) * 0.495f * sinf(theta) / (2.f * s2);

            R += sample_channel(input, W, H, fxR * (float)W, fyR * (float)H, 0, samplingMode);
            G += sample_channel(input, W, H, fxG * (float)W, fyG * (float)H, 1, samplingMode);
            B += sample_channel(input, W, H, fxB * (float)W, fyB * (float)H, 2, samplingMode);
            A += soft_alpha(radial, es);
            ++samples;
        }
    }

    float inv = 1.0f / (float)samples;
    R *= inv; G *= inv; B *= inv; A *= inv;

    const int outIdx = (y * W + x) * 4;
    output[outIdx + 0] = R * A;
    output[outIdx + 1] = G * A;
    output[outIdx + 2] = B * A;
    output[outIdx + 3] = A;
}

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

- [ ] **Step 6.2: Wire `processImagesCUDA` to call the kernel**

In `DomeLensFisheye.cpp`, add forward declaration near the top (after includes):
```cpp
extern "C" void RunDomeLensFisheyeCudaKernel(
    void* p_Stream, int W, int H,
    float fov, float vrad, float peep,
    float ew, float es, float er, float ed,
    int samplingMode, int superSample,
    const float* input, float* output);
```

Replace `processImagesCUDA`:
```cpp
void DomeLensFisheyeProcessor::processImagesCUDA()
{
    OfxRectI bounds = _srcImg->getRegionOfDefinition();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;

    const float* in  = static_cast<const float*>(_srcImg->getPixelData());
    float*       out = static_cast<float*>(_dstImg->getPixelData());

    RunDomeLensFisheyeCudaKernel(
        _pCudaStream, W, H,
        _fov, _vrad, _peep, _ew, _es, _er, _ed,
        _samplingMode, _superSample,
        in, out);
}
```

- [ ] **Step 6.3: Build**

```powershell
& $msbuild 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLensFisheye.sln' /p:Configuration=Release /p:Platform=x64 /m
```
Expected: `Build succeeded.` 

Common failures: nvcc cannot include `shared_math.h` because `__CUDACC__` not auto-defined → it is auto-defined by nvcc, so check the file is being compiled by the `<CudaCompile>` target (re-check Step 2.5). If the file is being compiled by MSVC `<ClCompile>` instead, fix the vcxproj.

- [ ] **Step 6.4: Install and verify CUDA path**

Manual: install bundle, restart Resolve. In Preferences > Memory and GPU, set processing mode to **CUDA**. Drop plugin on a clip. Same visual as CPU baseline (Task 5).

- [ ] **Step 6.5: CPU vs CUDA pixel diff (informal)**

For now this is a visual check — render a frame with same params on CUDA and CPU, eyeball-compare. Automated diff arrives in Task 10.

- [ ] **Step 6.6: Commit**

```powershell
git add src/kernels/CudaKernel.cu src/DomeLensFisheye.cpp
git commit -m "feat: CUDA kernel main path (single-pass fisheye + CA + supersampling) using shared_math.h"
```

---

## Task 7: Three sampling modes verified across CPU + CUDA

Both CPU and CUDA already call `sample_channel(..., samplingMode)` which dispatches to bilinear/bicubic/lanczos4. So the code is in place. This task is verification.

- [ ] **Step 7.1: Manual visual test, Sampling Mode = Bilinear**

In Resolve with plugin on clip, set Sampling Mode to **Bilinear (0)**. Render. Expected: fastest path, slight blur at fine details.

- [ ] **Step 7.2: Manual visual test, Sampling Mode = Bicubic**

Set Sampling Mode to **Bicubic (1)**. Render. Expected: noticeably sharper than bilinear, no ringing.

- [ ] **Step 7.3: Manual visual test, Sampling Mode = Lanczos4**

Set Sampling Mode to **Lanczos4 (2)**. Render. Expected: sharpest, slight ringing on high-contrast edges (this is Lanczos signature, not a bug).

- [ ] **Step 7.4: Performance check on Lanczos4 + 4K**

Drop on 4K clip, Sampling Mode = Lanczos4, Supersampling = Off. Watch frame time in Resolve viewer. Expected: ≥ 30 fps on RTX 4090. If much lower, that's a perf gap to investigate before declaring v1.0 done — but does not block this task.

- [ ] **Step 7.5: Commit (no code change unless perf issue found)**

If no code changes: skip commit. If perf-fix changes were made:
```powershell
git add src
git commit -m "perf: <describe what was tuned>"
```

---

## Task 8: Spectral CA + Supersampling

CA is already implemented (Task 5 CPU, Task 6 CUDA via `bOff`/`rOff`). Supersampling is already implemented (jitter loop). This task is verification + tuning.

- [ ] **Step 8.1: Manual test: Edge Dispersion = 0**

Edge Dispersion = 0 should produce zero colour split at the rim. Render a high-contrast frame (e.g. white object on black background near sphere edge). Expected: R/G/B perfectly aligned.

- [ ] **Step 8.2: Manual test: Edge Dispersion = 1 (default)**

Render same frame. Expected: visible R/B split along radial direction at rim. R offset outward, B offset inward.

- [ ] **Step 8.3: Manual test: Edge Dispersion = 2 (max)**

Expected: doubled CA strength, clearly visible without inspection.

- [ ] **Step 8.4: Manual test: Supersampling 2x**

On a high-aliasing source (sharp diagonal lines) at extreme FOV (179), set Supersampling = 2x. Expected: aliasing reduced, frame rate roughly 1/4.

- [ ] **Step 8.5: Manual test: Supersampling 4x**

Expected: aliasing further reduced, frame rate roughly 1/16. Confirm it stays usable for offline render even if too slow for preview.

- [ ] **Step 8.6: Commit (only if changes were made)**

```powershell
# Only if anything was tuned
git add src
git commit -m "tune: spectral CA / supersampling defaults verified"
```

---

## Task 9: OpenCL kernel mirror

**Files:**
- Modify: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\src\kernels\OpenCLKernel.cpp`
- Modify: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\src\DomeLensFisheye.cpp` (`processImagesOpenCL`)

The OpenCL kernel is a runtime-compiled string. It cannot `#include "shared_math.h"`. The math must be **mirrored** as OpenCL C inside the kernel source string.

- [ ] **Step 9.1: Replace `OpenCLKernel.cpp` with full mirror**

Write `src/kernels/OpenCLKernel.cpp`:
```cpp
#include <CL/cl.h>
#include <map>
#include <mutex>
#include <string>

const char* kDomeLensFisheyeOpenCLSource = R"CLC(
#pragma OPENCL EXTENSION cl_khr_fp32 : enable

inline float compute_radial(float u, float v, float s1, float s2, float vrad) {
    float dx = (u - 0.5f) * 2.0f * s1;
    float dy = (v - 0.5f) * 2.0f * s2;
    float r = sqrt(dx*dx + dy*dy);
    return r / max(vrad, 0.001f);
}

inline float compute_theta(float u, float v) {
    return atan2(v - 0.5f, u - 0.5f);
}

inline float fisheye_project(float radial, float fov, float peephole) {
    if (radial <= 0.0f) return 0.0f;
    float exponent = 1.0f + (fov*fov/8100.0f - 1.0f) * pow(radial, peephole * 8.0f);
    return pow(radial, exponent);
}

inline float compute_band_gate(float radial, float ew) {
    float w = max(ew, 0.001f);
    float t = (radial + w - 1.0f) / w;
    return clamp(t, 0.0f, 1.0f);
}

inline float soft_alpha(float radial, float es) {
    float s = max(es, 0.001f);
    return clamp((1.0f - radial) / s, 0.0f, 1.0f);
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
    for (int j = -1; j <= 2; ++j) {
        int yy = iy + j;
        if (yy < 0 || yy >= H) continue;
        float wy = mitchell_weight((float)j - dy);
        for (int i = -1; i <= 2; ++i) {
            int xx = ix + i;
            if (xx < 0 || xx >= W) continue;
            float wx = mitchell_weight((float)i - dx);
            sum += img[(yy*W + xx)*4 + c] * wx * wy;
        }
    }
    return sum;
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

__kernel void DomeLensFisheyeKernel(
    int W, int H,
    float fov, float vrad, float peep,
    float ew, float es, float er, float ed,
    int samplingMode, int superSample,
    __global const float* input, __global float* output)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= W || y >= H) return;

    float s1 = max((float)W / (float)H, 1.0f);
    float s2 = max((float)H / (float)W, 1.0f);

    int jitterN = (superSample == 0) ? 1 : (superSample == 1 ? 2 : 4);
    float jStep = 1.0f / (float)jitterN;
    float jHalf = jStep * 0.5f;

    float R = 0.f, G = 0.f, B = 0.f, A = 0.f;
    int samples = 0;

    for (int jy = 0; jy < jitterN; ++jy) {
        float subY = (float)y + jHalf + (float)jy * jStep;
        float v = subY / (float)H;
        for (int jx = 0; jx < jitterN; ++jx) {
            float subX = (float)x + jHalf + (float)jx * jStep;
            float u = subX / (float)W;

            float radial = compute_radial(u, v, s1, s2, vrad);
            float theta  = compute_theta(u, v);

            float projR = fisheye_project(radial, fov, peep);
            float bandT = compute_band_gate(radial, ew);
            float refrR = projR + bandT * er * 0.05f;
            float rOff = -bandT * ed * 0.01f;
            float bOff = +bandT * ed * 0.01f;

            float fxR = 0.5f + (refrR + rOff) * 0.495f * cos(theta) / (2.f * s1);
            float fyR = 0.5f + (refrR + rOff) * 0.495f * sin(theta) / (2.f * s2);
            float fxG = 0.5f + refrR          * 0.495f * cos(theta) / (2.f * s1);
            float fyG = 0.5f + refrR          * 0.495f * sin(theta) / (2.f * s2);
            float fxB = 0.5f + (refrR + bOff) * 0.495f * cos(theta) / (2.f * s1);
            float fyB = 0.5f + (refrR + bOff) * 0.495f * sin(theta) / (2.f * s2);

            R += sample_channel(input, W, H, fxR * (float)W, fyR * (float)H, 0, samplingMode);
            G += sample_channel(input, W, H, fxG * (float)W, fyG * (float)H, 1, samplingMode);
            B += sample_channel(input, W, H, fxB * (float)W, fyB * (float)H, 2, samplingMode);
            A += soft_alpha(radial, es);
            ++samples;
        }
    }

    float inv = 1.0f / (float)samples;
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
    if (err == CL_SUCCESS) return true;
    // No-op for v1.0; could log via ofxsLog. Production code should report.
    (void)op;
    return false;
}

extern "C" void RunDomeLensFisheyeOpenCLKernel(
    void* p_CmdQ, int W, int H,
    float fov, float vrad, float peep,
    float ew, float es, float er, float ed,
    int samplingMode, int superSample,
    const float* input, float* output)
{
    cl_command_queue cmdQ = static_cast<cl_command_queue>(p_CmdQ);

    cl_kernel kernel = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_cacheMutex);
        auto it = g_cache.find(cmdQ);
        if (it != g_cache.end()) {
            kernel = it->second.kernel;
        } else {
            cl_context ctx = nullptr;
            clGetCommandQueueInfo(cmdQ, CL_QUEUE_CONTEXT, sizeof(ctx), &ctx, nullptr);
            cl_device_id dev = nullptr;
            clGetCommandQueueInfo(cmdQ, CL_QUEUE_DEVICE, sizeof(dev), &dev, nullptr);

            cl_int err = 0;
            const char* src = kDomeLensFisheyeOpenCLSource;
            cl_program prog = clCreateProgramWithSource(ctx, 1, &src, nullptr, &err);
            if (!checkErr(err, "clCreateProgramWithSource")) return;
            err = clBuildProgram(prog, 1, &dev, "-cl-fast-relaxed-math -cl-mad-enable", nullptr, nullptr);
            if (!checkErr(err, "clBuildProgram")) {
                // Optionally fetch build log here for debug
                return;
            }
            cl_kernel k = clCreateKernel(prog, "DomeLensFisheyeKernel", &err);
            if (!checkErr(err, "clCreateKernel")) return;
            g_cache[cmdQ] = { prog, k };
            kernel = k;
        }
    }

    // Buffers passed by Resolve as raw cl_mem-equivalent (DaVinci OFX
    // hands us OpenCL buffer pointers directly via pixel data).
    cl_mem inBuf  = (cl_mem)input;
    cl_mem outBuf = (cl_mem)output;

    cl_int err = 0;
    int argIdx = 0;
    err |= clSetKernelArg(kernel, argIdx++, sizeof(int),   &W);
    err |= clSetKernelArg(kernel, argIdx++, sizeof(int),   &H);
    err |= clSetKernelArg(kernel, argIdx++, sizeof(float), &fov);
    err |= clSetKernelArg(kernel, argIdx++, sizeof(float), &vrad);
    err |= clSetKernelArg(kernel, argIdx++, sizeof(float), &peep);
    err |= clSetKernelArg(kernel, argIdx++, sizeof(float), &ew);
    err |= clSetKernelArg(kernel, argIdx++, sizeof(float), &es);
    err |= clSetKernelArg(kernel, argIdx++, sizeof(float), &er);
    err |= clSetKernelArg(kernel, argIdx++, sizeof(float), &ed);
    err |= clSetKernelArg(kernel, argIdx++, sizeof(int),   &samplingMode);
    err |= clSetKernelArg(kernel, argIdx++, sizeof(int),   &superSample);
    err |= clSetKernelArg(kernel, argIdx++, sizeof(cl_mem), &inBuf);
    err |= clSetKernelArg(kernel, argIdx++, sizeof(cl_mem), &outBuf);
    if (!checkErr(err, "clSetKernelArg")) return;

    size_t local[2]  = { 16, 16 };
    size_t global[2] = {
        ((size_t)W + local[0] - 1) / local[0] * local[0],
        ((size_t)H + local[1] - 1) / local[1] * local[1]
    };
    clEnqueueNDRangeKernel(cmdQ, kernel, 2, nullptr, global, local, 0, nullptr, nullptr);
}
```

- [ ] **Step 9.2: Wire `processImagesOpenCL` to call the kernel**

In `DomeLensFisheye.cpp`, add forward declaration:
```cpp
extern "C" void RunDomeLensFisheyeOpenCLKernel(
    void* p_CmdQ, int W, int H,
    float fov, float vrad, float peep,
    float ew, float es, float er, float ed,
    int samplingMode, int superSample,
    const float* input, float* output);
```

Replace `processImagesOpenCL`:
```cpp
void DomeLensFisheyeProcessor::processImagesOpenCL()
{
    OfxRectI bounds = _srcImg->getRegionOfDefinition();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;

    const float* in  = static_cast<const float*>(_srcImg->getPixelData());
    float*       out = static_cast<float*>(_dstImg->getPixelData());

    RunDomeLensFisheyeOpenCLKernel(
        _pOpenCLCmdQ, W, H,
        _fov, _vrad, _peep, _ew, _es, _er, _ed,
        _samplingMode, _superSample,
        in, out);
}
```

- [ ] **Step 9.3: Build**

```powershell
& $msbuild 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLensFisheye.sln' /p:Configuration=Release /p:Platform=x64 /m
```
Expected: `Build succeeded.`

If linker complains about `clCreateProgramWithSource` etc., add OpenCL.lib to project link inputs. CUDA Toolkit ships OpenCL headers and OpenCL.lib at `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\lib\x64\OpenCL.lib`. Add to vcxproj `<AdditionalDependencies>`.

- [ ] **Step 9.4: Install and verify OpenCL path**

Manual: install bundle. In Resolve Preferences > Memory and GPU, switch to **OpenCL**. Restart Resolve, drop plugin on clip. Expected: same visual as CUDA/CPU.

- [ ] **Step 9.5: Commit**

```powershell
git add src/kernels/OpenCLKernel.cpp src/DomeLensFisheye.cpp projects/DomeLensFisheye.vcxproj
git commit -m "feat: OpenCL kernel mirror with sampling modes and CA, kernel cache per command queue"
```

---

## Task 10: Cross-backend pixel-diff script

**Files:**
- Create: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\tests\cross_backend\compare_backends.py`

This is a **manual-driven** harness because Resolve does not expose backend switching via API. The script automates the diff stage; the user manually renders 3 versions in Resolve.

- [ ] **Step 10.1: Write the script**

Write `tests/cross_backend/compare_backends.py`:
```python
"""Cross-backend pixel-diff harness for DomeLens OFX.

Workflow (manual):
1. In Resolve, drop DomeLens Fisheye on a test clip with known params.
2. Set Preferences > Memory and GPU > GPU processing mode = CUDA.
   Render a single frame to <out>/cuda.png.
3. Switch to OpenCL, render to <out>/opencl.png.
4. Disable GPU (CPU only), render to <out>/cpu.png.
5. Run this script:
     python compare_backends.py --dir <out>

It prints max channel diff per pair and fails if any pair exceeds the
tolerance threshold (default 2/255).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import numpy as np
    from PIL import Image
except ImportError:
    sys.stderr.write("This script requires numpy and Pillow:\n  pip install numpy pillow\n")
    sys.exit(2)

TOLERANCE = 2.0 / 255.0  # spec §8.2


def load_float(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGBA")
    return np.asarray(img, dtype=np.float32) / 255.0


def diff(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    d = np.abs(a - b)
    return float(d.max()), float(d.mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, type=Path,
                    help="Directory containing cuda.png, opencl.png, cpu.png")
    ap.add_argument("--tol", default=TOLERANCE, type=float,
                    help=f"Max-channel tolerance, default {TOLERANCE:.4f} (2/255)")
    args = ap.parse_args()

    paths = {name: args.dir / f"{name}.png" for name in ("cuda", "opencl", "cpu")}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        sys.stderr.write("Missing frames:\n  " + "\n  ".join(missing) + "\n")
        return 2

    imgs = {name: load_float(p) for name, p in paths.items()}
    shapes = {name: img.shape for name, img in imgs.items()}
    if len(set(shapes.values())) != 1:
        sys.stderr.write(f"Frame shapes differ: {shapes}\n")
        return 2

    failed = False
    for a, b in [("cuda", "cpu"), ("opencl", "cpu"), ("cuda", "opencl")]:
        mx, mean = diff(imgs[a], imgs[b])
        verdict = "OK" if mx <= args.tol else "FAIL"
        if mx > args.tol:
            failed = True
        print(f"[{verdict}] {a:>6} vs {b:>6}  max={mx:.4f}  mean={mean:.6f}  "
              f"({mx*255:.2f}/255 vs tol {args.tol*255:.2f}/255)")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 10.2: Generate reference frames**

Manual: in Resolve, set up a fixed test scene:
- Single clip (e.g. colour bars or a test pattern)
- Plugin on top with default 9 params, Sampling Mode = Lanczos4
- Time = first frame
- Output at 1920x1080 PNG, lossless

For each GPU mode (CUDA, OpenCL, "GPU Off" forces CPU multiThread path), in Resolve Preferences > Memory and GPU, restart Resolve, then render frame to `tests\cross_backend\reference\<mode>.png` (file names: `cuda.png`, `opencl.png`, `cpu.png`).

- [ ] **Step 10.3: Run the script**

```powershell
cd 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\tests\cross_backend'
python compare_backends.py --dir reference
```
Expected output (success):
```
[OK]   cuda vs    cpu  max=0.0078  mean=0.000412  (1.98/255 vs tol 2.00/255)
[OK] opencl vs    cpu  max=0.0078  mean=0.000389  (1.98/255 vs tol 2.00/255)
[OK]   cuda vs opencl  max=0.0039  mean=0.000204  (1.00/255 vs tol 2.00/255)
```
Exit code 0.

If any FAIL: the kernel math is not byte-aligned between backends. Trace the divergence:
- Look at OpenCL `pow`/`sin`/`atan2` precision vs CUDA — OpenCL `-cl-fast-relaxed-math` is permissive; remove this flag and rebuild to see if it improves
- Check `sample_channel` dispatch arm matches
- Confirm jitter `superSample` produces same sample count on both paths
- Confirm Lanczos LUT not used yet (we use inline `sin` for v1.0; LUT upgrade is a v1.1 optimisation)

- [ ] **Step 10.4: Commit**

```powershell
git add tests/cross_backend/
git commit -m "test: cross-backend diff harness, validates CUDA/OpenCL/CPU agree within 2/255"
```

---

## Task 11: Visual comparison vs Fusion v1.13

This task is **user-led**. Claude prepares the test setup; the user judges visual parity/improvement.

- [ ] **Step 11.1: Prepare test clips**

Pick 2–3 representative clips:
- High-detail static scene (architecture, text)
- High-contrast specular scene (chrome, sunset reflection)
- Skin-tone subject (face close-up)

Place them on a Resolve timeline.

- [ ] **Step 11.2: Render Fusion v1.13 version**

For each clip:
- Apply `H:\VibeCoding\Davinci_Plugins\DomeLens\settings\DomeLens.setting` as a Fusion macro (Edit page > effects panel > DomeLens)
- Default params (Projection = Fisheye, FOV = 170, View Radius = 0.85, etc.)
- Export frame to `tests\visual_compare\fusion_v113\<clip_name>.png`

- [ ] **Step 11.3: Render OFX v1.0 version**

For each clip:
- Apply DomeLens OFX Fisheye
- Match params: FOV = 170, View Radius = 0.85, Edge Width = 0.05, Edge Softness = 0.02, Edge Refraction = 0.30, Edge Dispersion = 1.00, Sampling Mode = Lanczos4, Supersampling = Off
- Export frame to `tests\visual_compare\ofx_v1\<clip_name>.png`

- [ ] **Step 11.4: User reviews side-by-side**

Open Fusion vs OFX frames side by side at 1:1 zoom. Expected:
- Geometric distortion matches (centre-to-edge progression identical)
- Alpha softness matches at sphere edge
- Sampling: OFX should be noticeably sharper (Lanczos4 vs Fusion bilinear)
- CA at rim: OFX should show smoother colour split (spectral 3-tap vs Fusion EdgeCA node)

The user accepts ("OFX v1.0 visual parity or improvement vs Fusion v1.13 confirmed") or flags differences for Claude to address.

- [ ] **Step 11.5: Address user-flagged issues**

If user flags any visual gap (e.g. "OFX rim looks darker than Fusion"), it almost certainly maps to one of:
- 0.495 inset constant (spec §5.3 — try 0.5 if user prefers "fuller" sphere)
- soft_alpha tail shape (try `pow(alpha, 0.5)` for slower falloff)
- spectral CA direction sign (R outward / B inward — check user expects same as Fusion)

Make targeted fix, rebuild, re-render comparison frames, re-show user.

- [ ] **Step 11.6: Commit (only if changes made)**

```powershell
git add src
git commit -m "tune: visual parity adjustments per Fusion v1.13 comparison"
```

---

## Task 12: README + installer + plugin ID finalisation

**Files:**
- Create: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\README.md`
- Create: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\scripts\install_to_resolve.ps1`
- Modify: `H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\src\DomeLensFisheye.cpp` (plugin id confirmation)

- [ ] **Step 12.1: Confirm plugin identifier with user**

Ask user: "The plugin identifier was placeholder `com.vibecoding.domelens.fisheye`. Is this the final value? Once published it cannot change."

Possible answers:
- "Keep `com.vibecoding.domelens.fisheye`" → no change
- New value → update `kPluginIdentifier` in `DomeLensFisheye.cpp`, rebuild

- [ ] **Step 12.2: Write installer script**

Write `scripts/install_to_resolve.ps1`:
```powershell
# DomeLens OFX Fisheye - install to Resolve
# Requires administrator privileges.
[CmdletBinding()]
param(
    [string]$Configuration = 'Release',
    [string]$BundleName    = 'DomeLensFisheye.ofx.bundle',
    [string]$OFXPluginsDir = 'C:\Program Files\Common Files\OFX\Plugins'
)

$ErrorActionPreference = 'Stop'

$repoRoot   = Split-Path -Parent $PSScriptRoot
$bundlePath = Join-Path $repoRoot "projects\x64\$Configuration\$BundleName"

if (-not (Test-Path $bundlePath)) {
    Write-Error "Bundle not found at $bundlePath. Build the project in $Configuration x64 first."
}

if (-not (Test-Path $OFXPluginsDir)) {
    Write-Error "OFX plugins directory not found at $OFXPluginsDir. Is DaVinci Resolve installed?"
}

Write-Host "Installing $BundleName -> $OFXPluginsDir" -ForegroundColor Cyan
Copy-Item $bundlePath $OFXPluginsDir -Recurse -Force
Write-Host "Done. Restart DaVinci Resolve to load the plugin." -ForegroundColor Green
```

- [ ] **Step 12.3: Write README**

Write `README.md`:
```markdown
# DomeLens OFX — Fisheye v1.0

Single-pass GPU fisheye lens distortion plugin for DaVinci Resolve, with edge refraction, spectral chromatic aberration, and Lanczos4 / bicubic / bilinear sampling.

## Features

- Fisheye polynomial projection, FOV 90°–179°, centre-compensation control
- Edge refraction band with adjustable width, softness, and strength
- Spectral 3-tap radial chromatic aberration
- Three sampling modes: Bilinear (fast), Bicubic (Mitchell-Netravali), Lanczos4 (highest quality, default)
- Optional 2x/4x supersampling for extreme FOV
- Pre-multiplied alpha output
- CUDA / OpenCL / CPU backends (Windows x64)

## Requirements

- DaVinci Resolve 20+ (Studio or free)
- Windows x64
- For CUDA backend: NVIDIA GPU + driver ≥ 555.x

## Installation

1. Download `DomeLensFisheye.ofx.bundle` (from `projects\x64\Release\` after build, or from a release).
2. Copy the bundle folder to `C:\Program Files\Common Files\OFX\Plugins\` (requires administrator privileges). Alternatively run `scripts\install_to_resolve.ps1` from an elevated PowerShell.
3. Restart DaVinci Resolve.
4. The plugin appears in **Edit / Color / Fusion page > OpenFX > DomeLens > Dome Lens — Fisheye**.

## Parameters

| Page | Control | Range | Default | Notes |
|---|---|---|---|---|
| Lens | FOV | 90°–179° | 170 | Field of view |
| Lens | View Radius | 0.5–1.0 | 0.85 | Sphere radius as fraction of short side |
| Lens | Center Compensation | 0–1 | 0.0 | Flattens centre distortion |
| Edge | Edge Width | 0–0.2 | 0.05 | Refraction band width |
| Edge | Edge Softness | 0–0.5 | 0.02 | Alpha falloff width |
| Edge | Edge Refraction | 0–1 | 0.30 | Radial refraction strength |
| Edge | Edge Dispersion | 0–2 | 1.00 | Spectral CA strength |
| Quality | Sampling Mode | Bilinear / Bicubic / Lanczos4 | Lanczos4 | |
| Quality | Supersampling | Off / 2x / 4x | Off | Use for 8K + extreme FOV |

## Build from source

See `docs\superpowers\specs\` and `docs\superpowers\plans\` for the design and implementation plan. Build requirements:

- Visual Studio 2022 (C++ desktop workload)
- CUDA Toolkit 12.4 or newer
- Windows SDK 10.0.22xxx

Open `projects\DomeLensFisheye.sln`, set Release / x64, Build. Bundle appears at `projects\x64\Release\DomeLensFisheye.ofx.bundle`.

## License

TBD — set by project owner before public release.

## Roadmap

- **v1.1**: HDR bloom (separable Gaussian, edge-mask weighted)
- **v2**: DomeLens Sphere companion plugin, Mac / Metal backend, EWA sampling
```

- [ ] **Step 12.4: Final build + install**

```powershell
& $msbuild 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLensFisheye.sln' /p:Configuration=Release /p:Platform=x64 /m
# Then user runs (admin PowerShell):
& 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\scripts\install_to_resolve.ps1'
```

- [ ] **Step 12.5: Final smoke test**

Restart Resolve, drop plugin on a clip, confirm all 9 parameters work, switch sampling mode, switch supersampling, switch GPU backend in Preferences (CUDA / OpenCL / Off). Plugin should render correctly in all combinations.

- [ ] **Step 12.6: Commit + tag**

```powershell
git add README.md scripts/install_to_resolve.ps1 src/DomeLensFisheye.cpp
git commit -m "docs: README and installer script, v1.0 release"
git tag v1.0.0
```

If git was not initialised (Step 1.5 declined), skip git commands and instead note in a CHANGELOG.md that v1.0 is shipped.

---

## Self-review (already done before delivery)

This plan has been self-reviewed against the spec:

1. **Spec coverage**: All 11 spec sections map to tasks. §1 background → preamble. §2 scope → Tasks 1-9. §3 project structure → Task 1, 2. §4 UI → Task 4. §5 kernel math → Tasks 3, 5, 6, 9. §6 three-path alignment → Tasks 5 (CPU), 6 (CUDA), 9 (OpenCL), 10 (verification). §7 build/install → Task 1, 2, 12. §8 testing → Tasks 3, 10, 11. §9 v1.1 roadmap → in README and spec, no task needed in v1.0. §10 open questions → Task 12.1 (plugin id confirm). §11 references → preamble.
2. **Placeholders**: None — all code blocks are complete and runnable. `kPluginIdentifier` placeholder is explicitly flagged as "still TBD" with user confirmation step (12.1).
3. **Type consistency**: Function names match across `shared_math.h`, CUDA kernel, OpenCL string, and CPU path (`compute_radial`, `compute_theta`, `fisheye_project`, `compute_band_gate`, `soft_alpha`, `sample_bilinear`, `mitchell_weight`, `sample_bicubic`, `lanczos4_weight`, `sample_lanczos4`, `sample_channel`). Param names match across `kParamXxx` constants and `_xxx` member fields. Plugin class names: `DomeLensFisheyePlugin`, `DomeLensFisheyeProcessor`, `DomeLensFisheyeFactory`. Run wrappers: `RunDomeLensFisheyeCudaKernel`, `RunDomeLensFisheyeOpenCLKernel`.

---

*plan end*
