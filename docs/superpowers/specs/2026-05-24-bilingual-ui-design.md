# Generative Fisheye — Bilingual UI (CN / EN, auto by system locale)

**Status:** approved 2026-05-24 (verbal, translations reviewed)
**Base:** master v2.2.0. Branch `feat/i18n-bilingual`.

## Goal

Localize the plugin's parameter UI to Simplified Chinese or English, chosen automatically by the system UI language. The plugin is free — no licensing. (A homepage-jump button is a separate later task.)

## Decisions

- **Detection:** read the Windows UI language once at load; if the primary language is Chinese (any variant) → Chinese UI, else English. No live in-UI switch (Resolve won't re-label live).
- **Scope of translation:** all parameter **labels**, **hints**, **choice-option** strings, the two **group labels** (Lens / FX), and the plugin **description**. 
- **NOT translated (English brand):** the effect name `"Generative Fisheye"` and the plugin grouping `"DomeLens"` (menu discoverability / tutorial consistency). Param **ids** (`kParam*`), group identifiers passed to `defineGroupParam("Lens"/"FX")`, and ChoiceParam option **order/indices** are unchanged (only display strings localize).
- Single file: `src/GenerativeFisheyePlugin.cpp`. Kernels untouched.

## Mechanism

```cpp
#ifdef _WIN32
#include <windows.h>
#endif

// Detect once: Chinese system UI language -> Chinese strings, else English.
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
// Pick localized string.
static const char* T(const char* en, const char* zh) { return isZh() ? zh : en; }
```

`T(en, zh)` wraps every user-facing string in `describe()` (description) and `describeInContext()` (group labels, param labels, hints, options). `setLabels(a,b,c)` gets the same localized string for all three args.

## Translation table (final, reviewed)

**Groups:** Lens → 镜头 · FX → 特效

**Lens group**
| English label | 中文 | hint (中文) |
|---|---|---|
| Source Lens | 源镜头 | 源素材的对角视场角,用于正确重投影。 |
| Custom Source FOV | 源FOV | 对角视场角(度),仅当源镜头=自定义时生效。 |
| Link Output to Source FOV | 输出锁定源 FOV | 开:圆形正好显示源视场(填满圆,无合成外圈)。关:独立设置输出 FOV,推向更广鱼眼并产生合成外圈。 |
| Output FOV | 输出 FOV | 整个圆代表的视场角(度)。越低源填充越多、合成环越少;180=满鱼眼+更大合成环。 |
| Circle Scale | 球面缩放 | 屏幕上鱼眼圆的大小(直径占画面宽的比例)。仅屏幕尺寸,不改变投影。保持圆≥画框可把上下合成环裁到画外。 |
| Circle Edge Softness | 边缘软化 | 圆轮廓与黑色背景之间的抗锯齿宽度。 |
| Edge Fill | 边缘填充 | 输出 FOV 超过源 FOV 时如何生成合成外圈。镜像=反射源边缘向内;边缘拉伸=把最近的边缘像素向外拉成放射条纹。 |
| Quality | 质量 | 渲染质量预设。低=双线性;中=双三次;高=Lanczos4+2x;最佳=Lanczos4+4x。 |

**Lens group — options**
| English option | 中文 |
|---|---|
| Full-frame 10mm (130 deg) | 全画幅 10mm (130°) |
| Full-frame 12mm (122 deg) | 全画幅 12mm (122°) |
| iPhone Ultra Wide (120 deg) | iPhone 超广角 (120°) |
| Full-frame 16mm (107 deg) | 全画幅 16mm (107°) |
| Full-frame 18mm (100 deg) | 全画幅 18mm (100°) |
| Full-frame 20mm (94 deg) | 全画幅 20mm (94°) |
| iPhone Main / FF 24mm (84 deg) | iPhone 主摄 / 全画幅 24mm (84°) |
| Full-frame 28mm (75 deg) | 全画幅 28mm (75°) |
| Custom | 自定义 |
| Mirror / Edge Stretch | 镜像 / 边缘拉伸 |
| Low / Medium / High / Best | 低 / 中 / 高 / 最佳 |

**FX group**
| English label | 中文 | hint (中文) |
|---|---|---|
| Chromatic Aberration | 色散 | 横向色散色边,中心为零、球边最强。 |
| CA Mode | 色散模式 | 色散模型。简单=红/蓝分离;光谱=平滑 9 波长彩虹。 |
| Edge Blur | 边缘模糊 | 朝球边的分辨率衰减(无色,17-tap 高斯盘)。最大约短边 3%。 |
| Vignette | 暗角 | 朝球边的径向压暗。 |
| Halo Strength | 光晕强度 | 光谱球边光晕的亮度。0 关闭光晕。 |
| Halo Threshold | 光晕阈值 | 高于此亮度的球边内容产生光晕。 |
| Halo Spectral | 光晕色散 | 光晕的彩虹色分离(0=白)。在模糊之后上色以保持可见。 |

**FX group — options:** Simple / Spectral → 简单 / 光谱

**Plugin description** (`setPluginDescription`): EN "Reproject wide footage into a circular fisheye, synthesising the peripheral ring." → 中 "把广角素材重投影成圆形鱼眼,并合成边缘外圈。"

## Architecture / testing
- `isZh()` is `static` with a cached result (computed once). `T()` is a thin selector. Both live at file scope in `GenerativeFisheyePlugin.cpp`.
- Source file must be UTF-8 so the CN literals encode correctly. The project already triggers C4819 (codepage) warnings — ensure the CN string literals are valid UTF-8 (MSVC reads them as UTF-8 byte strings → OFX passes through to the host, which displays UTF-8). If MSVC mangles non-ASCII narrow literals, add `/utf-8` to the compile flags (verify the CN renders correctly in Resolve under a Chinese system locale).
- Kernels / Processor untouched. No OFX version bump. Build-verify the bundle (PostBuildEvent can silently skip).
- No math_check change (no math touched).

## Out of scope
Homepage-jump button (later), licensing, Traditional-Chinese-specific strings (all Chinese locales → Simplified), live language switching.
