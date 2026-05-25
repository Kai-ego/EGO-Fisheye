# Bilingual UI (CN/EN auto) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`).

**Goal:** Localize the Generative Fisheye parameter UI to Simplified Chinese or English, auto-selected by the Windows UI language.

**Architecture:** One file (`src/GenerativeFisheyePlugin.cpp`): add an `isZh()` locale detector + `T(en,zh)` string selector, wrap every user-facing string with `T(...)`, and add `/utf-8` to the C++ compile so the Chinese literals are emitted as UTF-8 (what Resolve expects). Kernels untouched.

**Tech Stack:** OpenFX 1.4, MSVC v143, MSBuild. Source files are UTF-8.

---

## Conventions
- Build (PowerShell): `& 'F:\VisualStudio\VSCPP\MSBuild\Current\Bin\MSBuild.exe' 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLens.sln' /t:Build /p:Configuration=Release /p:Platform=x64 /m` → 0 Error.
- **Verify bundle after build** (PostBuildEvent can silently skip): read the bundle `.ofx` bytes **as UTF-8** and confirm a Chinese label is present + timestamp fresh.
- Effect name "Generative Fisheye" + grouping "DomeLens" stay English. Param ids / group identifiers / option indices unchanged — only display strings localize.

---

## Task 1: Bilingual UI

**Files:**
- Modify: `src/GenerativeFisheyePlugin.cpp`
- Modify: `projects/DomeLens.vcxproj` (add `/utf-8`)

- [ ] **Step 1: Add the locale helpers**

Near the top of `src/GenerativeFisheyePlugin.cpp` (after the existing `#include`s, before the `#define kParam...` block) add:
```cpp
#ifdef _WIN32
#include <windows.h>
#endif

// Bilingual UI: Chinese system UI language -> Chinese strings, else English.
// Detected once; Resolve can't re-label live so there is no in-UI switch.
static bool isZh() {
    static int cached = -1;
    if (cached < 0) {
#ifdef _WIN32
        LANGID lid = GetUserDefaultUILanguage();
        cached = (PRIMARYLANGID(lid) == LANG_CHINESE) ? 1 : 0;
#else
        cached = 0;
#endif
    }
    return cached != 0;
}
static const char* T(const char* en, const char* zh) { return isZh() ? zh : en; }
```

- [ ] **Step 2: Localize the plugin description**

In `GenFisheyeFactory::describe`, change `p_Desc.setPluginDescription(kPluginDescription);` to:
```cpp
    p_Desc.setPluginDescription(T(kPluginDescription, "把广角素材重投影成圆形鱼眼，并合成边缘外圈。"));
```
(Leave `setLabels(kPluginName, ...)` and `setPluginGrouping(kPluginGrouping)` ENGLISH — brand.)

- [ ] **Step 3: Wrap every label / hint / option in `describeInContext` with `T(en, zh)`**

For EACH parameter block, wrap the existing English string in `T("<existing English>", "<中文>")`. Do not restructure, reorder, or change ids/defaults/ranges/option order — only wrap the display strings. Use this table.

Group labels:
- `lensGroup->setLabels(...)`: English "Lens" → `T("Lens","镜头")` (all three args)
- `fxGroup->setLabels(...)`: "FX" → `T("FX","特效")`

Lens group params — `setLabels` (all 3 args same) + `setHint`:
| setLabels EN | 中文 | setHint 中文 |
|---|---|---|
| Source Lens | 源镜头 | 源素材的对角视场角，用于正确重投影。 |
| Custom Source FOV | 源FOV | 对角视场角（度），仅当源镜头=自定义时生效。 |
| Link Output to Source FOV | 输出锁定源 FOV | 开：圆形正好显示源视场（填满圆，无合成外圈）。关：独立设置输出 FOV，推向更广鱼眼并产生合成外圈。 |
| Output FOV | 输出 FOV | 整个圆代表的视场角（度）。越低源填充越多、合成环越少；180=满鱼眼+更大合成环。 |
| Circle Scale | 球面缩放 | 屏幕上鱼眼圆的大小（直径占画面宽的比例）。仅屏幕尺寸，不改变投影。保持圆≥画框可把上下合成环裁到画外。 |
| Circle Edge Softness | 边缘软化 | 圆轮廓与黑色背景之间的抗锯齿宽度。 |
| Edge Fill | 边缘填充 | 输出 FOV 超过源 FOV 时如何生成合成外圈。镜像=反射源边缘向内；边缘拉伸=把最近的边缘像素向外拉成放射条纹。 |
| Quality | 质量 | 渲染质量预设。低=双线性；中=双三次；高=Lanczos4+2x；最佳=Lanczos4+4x。 |

Lens group — `appendOption` (wrap each):
| EN option | 中文 |
|---|---|
| iPhone Ultra Wide (120 deg) | iPhone 超广角 (120°) |
| Full-frame 10mm (130 deg) | 全画幅 10mm (130°) |
| Full-frame 12mm (122 deg) | 全画幅 12mm (122°) |
| Full-frame 16mm (107 deg) | 全画幅 16mm (107°) |
| Full-frame 18mm (100 deg) | 全画幅 18mm (100°) |
| Full-frame 20mm (94 deg) | 全画幅 20mm (94°) |
| iPhone Main / FF 24mm (84 deg) | iPhone 主摄 / 全画幅 24mm (84°) |
| Full-frame 28mm (75 deg) | 全画幅 28mm (75°) |
| Custom | 自定义 |
| Mirror | 镜像 |
| Edge Stretch | 边缘拉伸 |
| Low | 低 |
| Medium | 中 |
| High | 高 |
| Best | 最佳 |

FX group params — `setLabels` + `setHint`:
| setLabels EN | 中文 | setHint 中文 |
|---|---|---|
| Chromatic Aberration | 色散 | 横向色散色边，中心为零、球边最强。 |
| CA Mode | 色散模式 | 色散模型。简单=红/蓝分离；光谱=平滑 9 波长彩虹。 |
| Edge Blur | 边缘模糊 | 朝球边的分辨率衰减（无色，17-tap 高斯盘）。最大约短边 3%。 |
| Vignette | 暗角 | 朝球边的径向压暗。 |
| Halo Strength | 光晕强度 | 光谱球边光晕的亮度。0 关闭光晕。 |
| Halo Threshold | 光晕阈值 | 高于此亮度的球边内容产生光晕。 |
| Halo Spectral | 光晕色散 | 光晕的彩虹色分离（0=白）。在模糊之后上色以保持可见。 |

FX group — `appendOption`:
| EN | 中文 |
|---|---|
| Simple | 简单 |
| Spectral | 光谱 |

Example of the wrap pattern (Source Lens):
```cpp
        c->setLabels(T("Source Lens","源镜头"), T("Source Lens","源镜头"), T("Source Lens","源镜头"));
        c->setHint(T("Diagonal field of view of the source footage. Used to reproject correctly.","源素材的对角视场角，用于正确重投影。"));
        c->appendOption(T("iPhone Ultra Wide (120 deg)","iPhone 超广角 (120°)"));
```
(Match each block's EXISTING English string as the first arg — copy it verbatim from the current code so `T()`'s English path is byte-identical to today.)

- [ ] **Step 4: Add `/utf-8` to the C++ compile**

In `projects/DomeLens.vcxproj`, find the `<ClCompile>` block inside the Release|x64 `<ItemDefinitionGroup>` and add (or merge into the existing `<AdditionalOptions>`):
```xml
      <AdditionalOptions>/utf-8 %(AdditionalOptions)</AdditionalOptions>
```
This makes MSVC read the UTF-8 source and emit UTF-8 narrow string literals (so Resolve shows the Chinese correctly), and silences the C4819 codepage warnings for the .cpp files. (If a Debug|x64 ClCompile exists too, add it there as well for consistency — but Release is what we ship.)

- [ ] **Step 5: Build**
```
& 'F:\VisualStudio\VSCPP\MSBuild\Current\Bin\MSBuild.exe' 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\DomeLens.sln' /t:Build /p:Configuration=Release /p:Platform=x64 /m
```
Expected: 0 Error. The .cpp C4819 warnings should now be gone (CUDA .cu may still warn — harmless).

- [ ] **Step 6: Verify the bundle has the Chinese strings as UTF-8 + is fresh**
```
$f='H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\x64\Release\DomeLens.ofx.bundle\Contents\Win64\DomeLens.ofx'
$t=[Text.Encoding]::UTF8.GetString([IO.File]::ReadAllBytes($f))
'源镜头: '+$t.Contains('源镜头'); '色散: '+$t.Contains('色散'); '边缘拉伸: '+$t.Contains('边缘拉伸'); (Get-Item $f).LastWriteTime
```
ALL must be `True` (proves the CN literals are UTF-8-encoded in the binary, not GBK) and timestamp fresh. Also confirm the English path survives: `'English Source Lens still present: '+([Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($f))).Contains('Source Lens')` → True. If the CN checks are False, MSVC didn't emit UTF-8 — re-check `/utf-8` is actually applied. If the bundle is stale, `Copy-Item -Force 'H:\...\DomeLens.dll' $f` and re-check.

- [ ] **Step 7: Commit**
```
git add src/GenerativeFisheyePlugin.cpp projects/DomeLens.vcxproj
git commit -m "feat(genfish): bilingual CN/EN UI auto-selected by system locale"
```

---

## Self-review
- **Spec: detection (zh→CN else EN, once)** → Step 1 isZh(). ✓
- **Spec: translate labels/hints/options/group labels/description** → Steps 2–3 with the full table (every string from the spec). ✓
- **Spec: effect name/group stay English, ids/order unchanged** → Step 2 note + Step 3 "wrap only display strings". ✓
- **Spec: UTF-8 encoding (the make-or-break)** → Step 4 `/utf-8` + Step 6 UTF-8 byte verification. ✓
- **Placeholder scan**: full helper code + full string table given. ✓
- **Type consistency**: `T(const char*, const char*)` returns `const char*` — accepted everywhere setLabels/setHint/appendOption take `const std::string&`/`const char*` (implicit construct). isZh() static-cached. No id/signature changes.
