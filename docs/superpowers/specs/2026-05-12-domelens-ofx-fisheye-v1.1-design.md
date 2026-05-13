# DomeLens OFX Fisheye v1.1 — 设计文档

**日期**: 2026-05-12
**作者**: 协同设计 (用户 + Claude)
**状态**: 设计阶段, 待用户审阅, 未实施
**前置依赖**: v1.0 已发布 (commit `8e299ea`), 见 `2026-05-12-domelens-ofx-fisheye-v1-design.md`

---

## 1. 背景与目标

v1.0 上线后用户在 DaVinci Resolve 验证 Fisheye OFX 正常加载 + 渲染。复盘对照 Fusion v1.13 的 11 节点 12 控件, v1.0 拿了 8 个 (核心几何 + 边缘折射 + spectral CA), 留了 4 个未移植 (Edge Highlight Glow / Edge Blur / Lens Mist / Edge Spread)。

**v1.1 目标**: 把 Fusion v1.13 剩下的玻璃质感拿过来, 去掉 v1.0 没人用的参数。视觉野心不变 (富人版: spectral CA + HDR bloom + Lanczos4)。

### 1.1 范围决策记录

| Fusion v1.13 控件 | v1.1 处理 | 原因 |
|---|---|---|
| Edge Highlight (Glow) | **加 (独立 page "Glow")** | 玻璃质感核心 (用户原话: "最贴你想要的") |
| Edge Blur (VariBlur) | **加 (inline 在 main kernel)** | 球边软化, 实现廉价 |
| Edge Spread (球外光散) | **加 (独立 param + 独立 radius)** | 用户选最完整 Fusion 语义 |
| Lens Mist (PrismBlur) | **不加** | 用户可自己挂 ResolveFX Lens Blur |
| Center Compensation (Peephole) | **删除** | v1.0 上线后确认没人用 |

### 1.2 v1.1 不在范围
- DomeLens Sphere 姐妹插件 (留 v2)
- Mac / Metal backend (留 v2)
- HDR bloom pyramid Jorge Jimenez COD:AW (留 v2+, 当前 bloom 半径 10-20px 用 separable 已足够)
- Lens Mist 不复刻

---

## 2. Plugin 元数据 (与 v1.0 兼容)

| 项 | 值 | v1.0 → v1.1 变化 |
|---|---|---|
| `kPluginIdentifier` | `com.vibecoding.domelens.fisheye` | 不变 (永不可改) |
| `kPluginName` | `Dome Lens - Fisheye` | 不变 |
| `kPluginGrouping` | `DomeLens` | 不变 |
| `kPluginVersionMajor` | 1 | 不变 |
| `kPluginVersionMinor` | 0 → **1** | 变 |

**兼容性保证**: v1.0 时间线上的 comp 升级到 v1.1 自动继承所有共同参数 (8 个)。Center Compensation 在用户 comp 里如果有值, 会被 Resolve 报 "unknown parameter" 警告并忽略 (而非 crash)。我们手动把删除参数文档化, 让用户知道升级行为。

---

## 3. 参数 UI (13 个, 4 page)

```
Lens (2):
  FOV                 90-179°    default 170
  View Radius         0.5-1.0    default 0.85

Edge (7):
  Edge Width          0-0.2      default 0.05
  Edge Softness       0-0.5      default 0.02
  Edge Refraction     0-1        default 0.30
  Edge Dispersion     0-2        default 1.00
  Edge Blur           0-4        default 0.30
  Edge Spread         0-1        default 0.00
  Spread Radius       0-50 (px)  default 15

Glow (2):
  Edge Highlight      0-2        default 0.30
  Bloom Threshold     0-1        default 0.70

Quality (2):
  Sampling Mode       {Bilinear, Bicubic, Lanczos4}   default Lanczos4
  Supersampling       {Off, 2x, 4x}                   default Off
```

### 3.1 参数 ID + 类型 (代码内 `#define kParam...`)

| 控件 | OFX 类型 | Param ID | Page |
|---|---|---|---|
| FOV | DoubleParam | `fov` | Lens |
| View Radius | DoubleParam | `viewRadius` | Lens |
| Edge Width | DoubleParam | `edgeWidth` | Edge |
| Edge Softness | DoubleParam | `edgeSoftness` | Edge |
| Edge Refraction | DoubleParam | `edgeRefraction` | Edge |
| Edge Dispersion | DoubleParam | `edgeDispersion` | Edge |
| Edge Blur | DoubleParam | `edgeBlur` | Edge |
| Edge Spread | DoubleParam | `edgeSpread` | Edge |
| Spread Radius | DoubleParam | `spreadRadius` | Edge |
| Edge Highlight | DoubleParam | `edgeHighlight` | Glow |
| Bloom Threshold | DoubleParam | `bloomThreshold` | Glow |
| Sampling Mode | ChoiceParam | `samplingMode` | Quality |
| Supersampling | ChoiceParam | `superSample` | Quality |

**v1.0 vs v1.1 ID 改动**:
- 删除: `peephole` (kParamPeephole)
- 新增: `edgeBlur`, `edgeSpread`, `spreadRadius`, `edgeHighlight`, `bloomThreshold`

---

## 4. GPU Kernel 架构 — 5-pass pipeline

### 4.1 数据流图

```
Input (_srcImg, OFX float RGBA)
  │
  ▼
[1. Main Kernel] (replaces v1.0 main kernel)
   Per pixel:
     - radial / theta
     - fisheye_project (no peephole arg now)
     - bandT = compute_band_gate(radial, edgeWidth)
     - refracted_r = projR + bandT * edgeRefr * 0.05
     - 3-tap spectral CA (R/B radial offset)
     - Lanczos4/Bicubic/Bilinear sample per channel
     - EdgeBlur INLINE: if bandT > 0, do 3x3 box average of jittered samples
       weighted by `edgeBlur * bandT * 0.5`. Out-of-band pixels skip blur.
     - soft_alpha = sphere alpha
     - Output to main_buf: (R*α, G*α, B*α, α) premultiplied
     - Also compute and write to highlight_buf:
         luma  = 0.299*R + 0.587*G + 0.114*B
         soft_knee = bloom_threshold_softknee(luma, bloomThreshold, knee=0.5)
         hl_intensity = soft_knee * edgeMask^2 * edgeHighlight
         (edgeMask = compute_edge_mask(radial, edgeWidth))
         Write to highlight_buf (single-channel float)
  │
  ├─→ main_buf       (RGBA float, W*H)
  └─→ highlight_buf  (R float, W*H)
       │
       ▼
[2. Bloom H Kernel]
   horizontal separable Gaussian on highlight_buf
   radius = clamp(edgeHighlight * 20.0, 4, 30)
   stride = 1 pixel
  │
  ▼
   bloom_h_buf (R float, W*H)
  │
  ▼
[3. Bloom V Kernel + composite]
   vertical Gaussian on bloom_h_buf → bloom_v
   composite: bloomed_buf[xy] = main_buf[xy] + vec4(bloom_v, bloom_v, bloom_v, 0)
              (bloom adds to RGB, not alpha)
  │
  ▼
   bloomed_buf (RGBA float, W*H)
  │
  ▼
[4. Spread H Kernel]
   horizontal Gaussian on bloomed_buf (RGBA all channels)
   radius = spreadRadius (clamped to [0, 50])
   if edgeSpread == 0 OR spreadRadius == 0: skip this pass, pass bloomed_buf through to spread_h_buf
  │
  ▼
   spread_h_buf (RGBA float, W*H)
  │
  ▼
[5. Spread V Kernel + Final Composite]
   vertical Gaussian on spread_h_buf → spread_v
   final composite:
     out_mask = (1 - sphere_alpha) (sphere_alpha re-derived from radial)
     blended = lerp(bloomed_buf, spread_v, out_mask * edgeSpread)
     write to dst_buf
  │
  ▼
Output (_dstImg, OFX float RGBA)
```

### 4.2 中间 buffer

| Buffer | Size | Lifecycle | Allocator |
|---|---|---|---|
| main_buf | W*H*4 floats | full render | `cudaMalloc` (CUDA) / `clCreateBuffer` (OpenCL) / `std::vector<float>` (CPU) |
| highlight_buf | W*H*1 floats | until pass 4 | same |
| bloom_h_buf | W*H*1 floats | until pass 3 | same |
| bloomed_buf | W*H*4 floats | until pass 5 | same |
| spread_h_buf | W*H*4 floats | until pass 5 | same |

**Memory footprint** (4K = 3840×2160):
- main_buf: ~133 MB
- highlight_buf: ~33 MB
- bloom_h_buf: ~33 MB
- bloomed_buf: ~133 MB
- spread_h_buf: ~133 MB
- **Total intermediate: ~465 MB**, plus OFX-provided src + dst

Resolve typically has > 8 GB GPU available; acceptable. 8K (7680×4320) = 4× this = ~1.9 GB intermediate. Still OK on RTX 4090 (24 GB). Document as 8K caveat.

**OpenCL buffer reuse**: bloom_h_buf和 spread_h_buf 不会同时活, 可共用一个 RGBA buf 给 spread_h_buf, 给 bloom_h_buf 单独的 R buf。代码上不主动复用以保持清晰。

### 4.3 Skip 优化

- If `edgeHighlight == 0`: skip passes 2 + 3, copy main_buf → bloomed_buf
- If `edgeSpread == 0 OR spreadRadius == 0`: skip passes 4 + 5, copy bloomed_buf → dst_buf
- All-zero case (highlight + spread both 0): 等于 v1.0 行为, 只跑 main kernel

跳过判断在 cpp dispatcher 里, 不进 GPU。

### 4.4 Soft-knee threshold (bloom)

避免 hard threshold 在 luma ≈ threshold 像素的 frame-to-frame flicker。

```cpp
// in shared_math.h
DLF_DEV_HOST float bloom_threshold_softknee(float luma, float threshold, float knee /* 0.5 */) {
    float kneeWidth = threshold * knee;
    float upper = threshold + kneeWidth;
    if (luma <= threshold - kneeWidth) return 0.0f;
    if (luma >= upper) return luma - threshold;
    float t = (luma - (threshold - kneeWidth)) / (2.0f * kneeWidth);
    return t * t * kneeWidth;  // quadratic ramp
}
```

公式参考 Unity HDRP `Bloom Threshold` 默认实现。

---

## 5. Main Kernel 改动详情

### 5.1 签名变化

```cuda
__global__ void DomeLensFisheyeKernel(
    int W, int H,
    float fov, float vrad,                          // peephole removed
    float ew, float es, float er, float ed,
    float edgeBlur, float edgeHighlight, float bloomThreshold,  // new
    int samplingMode, int superSample,
    const float* input,
    float* main_out,        // RGBA
    float* highlight_out);  // R only
```

`edgeSpread` 和 `spreadRadius` 不传给 main kernel — 它们只影响 Spread H/V passes 的 dispatch 决策。

### 5.2 EdgeBlur inline 实现

Replace v1.0's single-pixel sample with band-conditional 3x3 box average:

```cuda
// inside main kernel, after computing refrR, theta, bandT:
auto sample_with_edge_blur = [&](float r, int c) {
    float u_center = 0.5f + r * 0.495f * cosf(theta) / (2.f * s1);
    float v_center = 0.5f + r * 0.495f * sinf(theta) / (2.f * s2);
    float sx = u_center * (float)W;
    float sy = v_center * (float)H;

    // Center sample
    float center = sample_channel(input, W, H, sx, sy, c, samplingMode);

    if (bandT <= 0.0f || edgeBlur <= 0.0f) return center;

    // 3x3 box average, weighted by bandT * edgeBlur
    float dx = edgeBlur * bandT * 2.0f;  // pixel offset in source space
    float sum = 0.0f;
    int count = 0;
    for (int oy = -1; oy <= 1; ++oy) {
        for (int ox = -1; ox <= 1; ++ox) {
            float tx = sx + (float)ox * dx;
            float ty = sy + (float)oy * dx;
            sum += sample_channel(input, W, H, tx, ty, c, samplingMode);
            ++count;
        }
    }
    float box_avg = sum / (float)count;

    // Blend center with box average by bandT (full blur at sphere edge, no blur at center)
    return center * (1.0f - bandT) + box_avg * bandT;
};
```

Cost: 9 extra `sample_channel` calls per pixel **only in edge band** (bandT > 0). At Lanczos4, edge zone goes from 64 taps/sample → 9*64 = 576 taps/sample but only for the band band, ~10% of total pixels. Performance budget acceptable.

### 5.3 Highlight buffer extraction

After computing R, G, B, alpha:

```cuda
// in main kernel, before writing to main_out:
float luma = 0.299f * R + 0.587f * G + 0.114f * B;
float soft = bloom_threshold_softknee(luma, bloomThreshold, 0.5f);
float edgeMask = compute_band_gate(radial, ew);  // same band gate
float hl = soft * edgeMask * edgeMask * edgeHighlight;  // edgeMask^2 for sharper falloff
highlight_out[y * W + x] = hl;
```

Single-channel float buffer (R only).

---

## 6. Bloom H + V Kernel 细节

### 6.1 Bloom radius mapping

```cuda
float bloomRadius(float edgeHighlight) {
    // edgeHighlight 0-2 → radius 4-30 px
    return clamp(edgeHighlight * 15.0f, 4.0f, 30.0f);
}
```

Radius in pixels (not normalised), independent of frame size — this matches DaVinci Resolve / Sapphire S_Glow convention (radius slider has unit "pixel").

### 6.2 Gaussian weights

```cuda
__device__ float gaussian_weight(float x, float sigma) {
    return expf(-x * x / (2.0f * sigma * sigma));
}
```

Use `sigma = radius / 3.0f` (FWHM convention). Truncate to ±radius.

### 6.3 Bloom H kernel

```cuda
__global__ void BloomHKernel(int W, int H, float radius, const float* highlight_in, float* h_out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    float sum = 0.0f;
    float wsum = 0.0f;
    for (int i = -R; i <= R; ++i) {
        int xx = x + i;
        if (xx < 0 || xx >= W) continue;
        float w = gaussian_weight((float)i, sigma);
        sum += highlight_in[y * W + xx] * w;
        wsum += w;
    }
    h_out[y * W + x] = sum / wsum;
}
```

### 6.4 Bloom V + composite

```cuda
__global__ void BloomVKernel(int W, int H, float radius,
                              const float* bloom_h_in,
                              const float* main_in, float* bloomed_out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    float sum = 0.0f;
    float wsum = 0.0f;
    for (int j = -R; j <= R; ++j) {
        int yy = y + j;
        if (yy < 0 || yy >= H) continue;
        float w = gaussian_weight((float)j, sigma);
        sum += bloom_h_in[yy * W + x] * w;
        wsum += w;
    }
    float bloom_v = sum / wsum;

    // Composite: add bloom to RGB (alpha untouched)
    int idx = (y * W + x) * 4;
    bloomed_out[idx + 0] = main_in[idx + 0] + bloom_v;
    bloomed_out[idx + 1] = main_in[idx + 1] + bloom_v;
    bloomed_out[idx + 2] = main_in[idx + 2] + bloom_v;
    bloomed_out[idx + 3] = main_in[idx + 3];
}
```

Bloom is single-channel (luminance-based), so all 3 RGB channels get same additive bloom. This is fine for v1.1 highlight glow — sphere lens spec doesn't require chromatic bloom.

---

## 7. Spread H + V Kernel 细节

### 7.1 Spread H

```cuda
__global__ void SpreadHKernel(int W, int H, float radius,
                               const float* bloomed_in, float* spread_h_out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    // 4-channel Gaussian
    float sumR = 0, sumG = 0, sumB = 0, sumA = 0;
    float wsum = 0;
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
    int oidx = (y * W + x) * 4;
    spread_h_out[oidx + 0] = sumR / wsum;
    spread_h_out[oidx + 1] = sumG / wsum;
    spread_h_out[oidx + 2] = sumB / wsum;
    spread_h_out[oidx + 3] = sumA / wsum;
}
```

### 7.2 Spread V + Final Composite

```cuda
__global__ void SpreadVKernel(int W, int H, float radius,
                               float vrad,             // for sphere alpha re-derivation
                               float edgeSpread,
                               const float* spread_h_in,
                               const float* bloomed_in,
                               float* dst_out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    float sumR = 0, sumG = 0, sumB = 0, sumA = 0;
    float wsum = 0;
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
    sumR /= wsum; sumG /= wsum; sumB /= wsum; sumA /= wsum;

    // Re-derive sphere alpha for composite mask
    float s1 = fmaxf((float)W / (float)H, 1.0f);
    float s2 = fmaxf((float)H / (float)W, 1.0f);
    float u = ((float)x + 0.5f) / (float)W;
    float v = ((float)y + 0.5f) / (float)H;
    float radial = compute_radial(u, v, s1, s2, vrad);
    float sphereAlpha = (radial < 1.0f) ? 1.0f : 0.0f;  // sharp; we don't need soft here
    float outerMask = 1.0f - sphereAlpha;

    // Composite: lerp between bloomed (sharp) and spread (blurred) by outerMask * edgeSpread
    int idx = (y * W + x) * 4;
    float t = outerMask * edgeSpread;
    dst_out[idx + 0] = bloomed_in[idx + 0] * (1.0f - t) + sumR * t;
    dst_out[idx + 1] = bloomed_in[idx + 1] * (1.0f - t) + sumG * t;
    dst_out[idx + 2] = bloomed_in[idx + 2] * (1.0f - t) + sumB * t;
    dst_out[idx + 3] = bloomed_in[idx + 3] * (1.0f - t) + sumA * t;
}
```

Sphere alpha used for composite mask is **hard** (1 inside / 0 outside) — soft falloff already happens in bloomed_in's RGBA. We're only deciding which pixels read from `bloomed_in` (sphere area, sharp) vs `spread_h_in` blurred (outside sphere, spilled).

---

## 8. CPU 路径

CPU `multiThreadProcessImages` 必须模拟 5-pass pipeline (no GPU parallelism). 实现:

```cpp
void multiThreadProcessImages(OfxRectI win) {
    // Allocate intermediate buffers
    std::vector<float> main_buf(W * H * 4);
    std::vector<float> highlight_buf(W * H);
    std::vector<float> bloom_h(W * H);
    std::vector<float> bloomed(W * H * 4);
    std::vector<float> spread_h(W * H * 4);

    // Pass 1: main kernel (loops over win)
    cpu_main_pass(_srcImg_data, main_buf.data(), highlight_buf.data(), ...);

    // Pass 2-3: bloom H + V
    if (edgeHighlight > 0) {
        cpu_bloom_h(highlight_buf.data(), bloom_h.data(), bloomRadius);
        cpu_bloom_v(bloom_h.data(), main_buf.data(), bloomed.data(), bloomRadius);
    } else {
        std::copy(main_buf.begin(), main_buf.end(), bloomed.begin());
    }

    // Pass 4-5: spread H + V + final composite
    if (edgeSpread > 0 && spreadRadius > 0) {
        cpu_spread_h(bloomed.data(), spread_h.data(), spreadRadius);
        cpu_spread_v(spread_h.data(), bloomed.data(), _dstImg_data, spreadRadius, edgeSpread);
    } else {
        // Write bloomed directly to dst within win
        for (int y = win.y1; y < win.y2; ++y)
            for (int x = win.x1; x < win.x2; ++x)
                for (int c = 0; c < 4; ++c)
                    dstImg_data[(y*W+x)*4+c] = bloomed[(y*W+x)*4+c];
    }
}
```

Note: CPU path does NOT respect `_renderWindow` for passes 1-4 (they need full frame for Gaussian neighbours). Only final composite (pass 5) writes within `win`. This is consistent with how OFX hosts call `multiThreadProcessImages` — the host may slice frame for parallel CPU threads, but each thread sees the full image data and only writes its row range.

**Performance**: CPU at 4K with Lanczos4 + 4x super + 5-pass will be slow (multi-second per frame). Acceptable for fallback only. Document in README.

---

## 9. 三路对齐策略

`shared_math.h` 扩展:
- `bloom_threshold_softknee(luma, threshold, knee)` — new
- `gaussian_weight(x, sigma)` — new
- All v1.0 functions unchanged

`CudaKernel.cu` 扩展:
- Renames v1.0's single `DomeLensFisheyeKernel` → `DomeLensFisheyeMainKernel`
- Adds `DomeLensFisheyeBloomHKernel`, `DomeLensFisheyeBloomVKernel`, `DomeLensFisheyeSpreadHKernel`, `DomeLensFisheyeSpreadVKernel`
- Adds 4 corresponding `extern "C" RunXxxKernel` wrappers

`OpenCLKernel.cpp`:
- Source string now contains 5 `__kernel` functions
- `KernelCache` struct extended to hold 5 cl_kernel handles
- 5 corresponding `RunXxxKernel` extern "C" wrappers

`DomeLensFisheye.cpp`:
- `Processor::setParams` extended with new params (peephole gone)
- `processImagesCUDA` / `processImagesOpenCL`: allocate intermediate buffers (cudaMalloc / clCreateBuffer), launch 5 kernels in sequence with cudaStreamSync between, free buffers
- `multiThreadProcessImages`: implement CPU 5-pass with `std::vector` buffers

Cross-backend pixel diff tolerance unchanged (< 2/255).

---

## 10. 测试与验证

### 10.1 自动化

- Math check (Task 3 v1.0): no changes needed (shared_math.h additions are standalone). Add 3 new checks:
  - `bloom_threshold_softknee(0.4, 0.7, 0.5) == 0.0` (below threshold)
  - `bloom_threshold_softknee(0.8, 0.7, 0.5) ≈ 0.1` (above by 0.1)
  - `gaussian_weight(0, 1.0) == 1.0` (peak)
  - `gaussian_weight(3, 1.0) ≈ 0.0111` (3-sigma tail)
- Build green Release|x64
- Cross-backend diff (Task 10 v1.0 script): no changes needed; user runs after rendering 3 PNGs

### 10.2 用户视觉验证

| Test | Expected |
|---|---|
| `edgeHighlight = 0`: skip glow passes | Visually equal to v1.0 |
| `edgeHighlight = 0.3` (default): subtle rim glow | Bright pixels at sphere edge bloom outward |
| `edgeHighlight = 1, threshold = 0.5`: aggressive | Strong bloom, no flicker |
| `edgeBlur = 0`: no edge softening | Hard refracted edge (v1.0 baseline) |
| `edgeBlur = 1`: soft edge | Sphere edge pixels visibly softened |
| `edgeSpread = 0`: no halo | No light bleed outside sphere |
| `edgeSpread = 0.5, radius = 15`: medium halo | Sphere outline spills into outer area |
| Center Compensation absent | Resolve UI shows no "Center Compensation" slider |
| Comp upgraded from v1.0 | Resolve loads, keeps all 8 common params; `peephole` value in saved comp is orphaned (host behavior is typically silent drop, may log a warning) |

### 10.3 性能目标 (RTX 4090)

| 配置 | 1080p | 4K |
|---|---|---|
| All effects off (= v1.0 path) | ≥ 60 fps | ≥ 30 fps |
| Highlight only (radius 15px) | ≥ 50 fps | ≥ 25 fps |
| Highlight + Spread (radius 30px) | ≥ 35 fps | ≥ 15 fps |

低于阈值 → 优化 Gaussian sigma 或 downsample bloom pass。Out of scope for v1.1 unless gating.

---

## 11. v1.2+ 路线图

- Bloom pyramid (Jorge Jimenez COD:AW) 替代 separable Gaussian, for radius > 40px
- DomeLens Sphere 姐妹插件
- Mac/Metal backend
- LensMist 重做 (如果用户反馈需要)

---

## 12. 未解决问题

| 项 | 待办 |
|---|---|
| Plugin identifier 仍占位 | 跟 v1.0 一致 (`com.vibecoding.domelens.fisheye`); 改名 = 老 comp 失效 |
| v1.0 → v1.1 升级 user message | README 说明: Center Compensation 删除, comp 自动迁移其它参数, peephole 值会被丢弃 |
| Plugin display name 中英 | 当前英文; 中文名称是否双语 (e.g. "Dome Lens - Fisheye / 穹顶镜头 - 鱼眼") 留后续 |

---

## 13. 参考资料

- v1.0 spec: `2026-05-12-domelens-ofx-fisheye-v1-design.md`
- v1.0 plan: `2026-05-12-domelens-ofx-fisheye-v1.md`
- Bloom theory: https://www.iryoku.com/next-generation-post-processing-in-call-of-duty-advanced-warfare/
- Unity HDRP soft-knee bloom: https://docs.unity3d.com/Packages/com.unity.render-pipelines.high-definition@17.0/manual/Post-Processing-Bloom.html
- Gyroflow OFX (single-kernel ref): https://github.com/gyroflow/gyroflow-plugins

---

*spec end*
