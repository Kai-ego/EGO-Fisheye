# DomeLens OFX Fisheye v1.0 — 设计文档

**日期**: 2026-05-12
**作者**: 协同设计 (用户 + Claude)
**状态**: 设计阶段, 待用户审阅, 未实施
**前置依赖**: `H:\VibeCoding\Davinci_Plugins\docs\ofx_workflow_guide.md` (OFX 开发工作指南), DomeLens Fusion v1.13 (`H:\VibeCoding\Davinci_Plugins\DomeLens\`)

---

## 1. 背景与目标

DomeLens Fusion 版 v1.13 是 11 节点 macro 成品: 双投影 (鱼眼/玻璃球) + 边缘折射/羽化/宽度 + Glow 高光 + PrismBlur 镜头雾感 + Blur 球边光散 + EdgeCA + 12 控件。已发布。

**本项目目标**: 把 DomeLens 移植到 OFX 插件格式, 作为本工作区**第一个正式 OFX 尝试**, 同时利用 OFX 的 GPU shader 强项 (单 kernel 一次 pass + 高质量采样 + spectral CA + HDR-friendly) 让 OFX 版本视觉**超过** Fusion v1.13, 不做完全复刻。

**为什么从 Fisheye 开始**:
- 鱼眼是更经典的镜头视觉, 需求面更广
- 数学只用 polynomial, 避开 Fusion v1.13 Sphere 路径的 Taylor 过冲与 cardinal 黑点陷阱
- Gyroflow OFX (开源参考) 已经验证 fisheye 单 kernel 路径可行

**Sphere 留 v2** — 同样架构, 数学改 orthographic Taylor, UI 改成 SphereStrength。

---

## 2. 范围

### 2.1 v1.0 包含
- 1 个 OFX 插件: **DomeLens — Fisheye**
- Windows x64 (CUDA + OpenCL + CPU)
- Resolve 20+ 加载
- 9 个用户参数 (镜头 3 + 边缘 4 + 质量 2)
- 单 GPU kernel 完成: fisheye 投影 + 边缘折射 + spectral CA + Lanczos4 采样 + supersampling + alpha 软边
- 三路实现 (CUDA / OpenCL / CPU) 数学字节级对齐

### 2.2 v1.0 不包含 (推后)
- **Bloom / 边缘高光** — 推 v1.1 (单独迭代, 主 kernel + 2-pass separable Gaussian + cudaMalloc 中间 buffer)
- **PrismBlur 镜头雾感 / 球边光散 / 边缘模糊** — 不复刻, 用户需要可在 OFX 后挂 Resolve 自带 FX
- **Sphere 投影** — 留 v2, 姐妹插件 (DomeLens — Sphere)
- **Mac / Metal backend** — 留 v2
- **HDR bloom pyramid (Jorge Jimenez COD:AW)** — 远景

### 2.3 v1.0 视觉超过 Fusion v1.13 的地方
- 采样质量 (Lanczos4 vs Fusion 只能 bilinear)
- Spectral CA (径向 R/G/B offset 而非节点级 EdgeCA)
- Supersampling 抗锯齿 (4K + 极端 FOV 可开 2x/4x)
- GPU 一次 pass 无中间纹理 (Fusion 11 节点串行调度有间损)
- 32-bit float kernel (HDR friendly, 为 v1.1 bloom 铺底)

---

## 3. 项目结构

```
H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\
├── docs\
│   ├── superpowers\specs\
│   │   └── 2026-05-12-domelens-ofx-fisheye-v1-design.md   ← 本文档
│   └── README.md
├── vendor\openfx-sdk\                          ← 一次性 copy 自 H:\Tools\ResolveOFX_SDK\OpenFX
│   ├── OpenFX-1.4\
│   └── Support\
├── src\
│   ├── DomeLensFisheye.h
│   ├── DomeLensFisheye.cpp
│   └── kernels\
│       ├── CudaKernel.cu
│       ├── OpenCLKernel.cpp
│       └── shared_math.h                       ← CUDA + CPU 共享 inline 数学
├── projects\
│   ├── DomeLensFisheye.sln
│   ├── DomeLensFisheye.vcxproj
│   └── DomeLensFisheye.vcxproj.user
├── scripts\
│   └── install_to_resolve.ps1                  ← 可选, 用户运行
├── .gitignore                                  ← x64\, *.bundle\, .vs\
├── .gitattributes                              ← LF for .cpp/.h/.cu/.cl
└── README.md
```

### 3.1 命名

| 项 | 值 |
|---|---|
| 项目 / 文件夹 | `DomeLensFisheye` |
| Resolve UI 显示 | `Dome Lens — Fisheye` |
| Group (OpenFX 分类) | `DomeLens` |
| Plugin identifier | **占位** `com.vibecoding.domelens.fisheye` (正式 ID 待用户确认; 一旦发布不可改) |
| Plugin version | 1.0.0 (kPluginVersionMajor=1, Minor=0) |
| Bundle 路径 | `DomeLensFisheye.ofx.bundle\Contents\Win64\DomeLensFisheye.ofx` |

### 3.2 SDK 引用 (vendor 策略)

把 `OpenFX-1.4\` (~40 个 .h, C ABI) 和 `Support\` (~20 个 .cpp/.h, C++ wrapper) 整份 copy 到 `vendor\openfx-sdk\`. vcxproj include 路径用 `..\vendor\openfx-sdk\Support\include` 等相对路径。

**理由**:
- 版本锁死, 项目换机器不会突然崩
- 大小 ~200 KB, 几乎不占地
- 朋友 clone 仓库就能开干, 无需额外下载 SDK
- SDK 升级时手动 sync 一次, 频率年级别, 成本可忽略
- 符合 OFX 工作指南 §9.1 团队仓库布局

---

## 4. 参数 UI

9 个用户参数, 3 个 Page。

| Page | 控件 | 类型 | 范围 | 默认 | 作用 |
|---|---|---|---|---|---|
| Lens | FOV | DoubleParam | 90–179° | 170 | 鱼眼视场角 |
| Lens | 视野半径 | DoubleParam | 0.5–1.0 | 0.85 | 球占短边比例, 留 FX 余量 |
| Lens | 中心补偿 | DoubleParam | 0–1 | 0.0 | 鱼眼中心扁平度 (PeepholeAmount) |
| Edge | 边缘宽度 | DoubleParam | 0–0.2 | 0.05 | band 几何宽度 |
| Edge | 边缘羽化 | DoubleParam | 0–0.5 | 0.02 | 软边宽度 |
| Edge | 边缘折射 | DoubleParam | 0–1 | 0.30 | band-gated radial push |
| Edge | 边缘色散 | DoubleParam | 0–2 | 1.00 | spectral 3-tap 径向 R/G/B offset |
| Quality | 采样模式 | ChoiceParam | Bilinear / Bicubic / Lanczos4 | Lanczos4 (index 2) | 重采样 kernel |
| Quality | 超采样 | ChoiceParam | Off / 2x / 4x | Off (index 0) | 抗锯齿, 4K + 极端 FOV 才开 |

### 4.1 ChoiceParam 使用注意 (踩过的坑)

OFX C++ Support 库的 ChoiceParam 没有 `int getValueAtTime(t)` 返回值版本, 必须用引用输出形式:

```cpp
int samplingMode = 0;
m_SamplingMode->getValueAtTime(p_Args.time, samplingMode);  // 对
// const int v = m_SamplingMode->getValueAtTime(t);  // 编译错
```

---

## 5. GPU Kernel 数学 (单 pass)

### 5.1 主 kernel 签名 (CUDA)

```cuda
__global__ void DomeLensFisheyeKernel(
    int W, int H,
    float fov, float vrad, float peephole,
    float edgeWidth, float edgeSoft, float edgeRefr, float edgeDisp,
    int samplingMode, int superSample,
    const float* input, float* output);
```

OpenCL `__kernel` 函数签名等价, CPU `multiThreadProcessImages(procWindow)` 在内部循环调用同一份数学。

### 5.2 每像素流程 (伪代码)

```
for each output pixel (x, y):
    samples = []
    jitterCount = superSample == 0 ? 1 : (superSample == 1 ? 4 : 16)

    for jx, jy in jitter_grid(jitterCount):
        u = (x + jx + 0.5) / W
        v = (y + jy + 0.5) / H

        # Radial coordinate (scaled by vrad to leave FX margin)
        s1 = max(W/H, 1.0)
        s2 = max(H/W, 1.0)
        radial = sqrt(((u - 0.5) * 2 * s1)² + ((v - 0.5) * 2 * s2)²) / vrad
        theta  = atan2(v - 0.5, u - 0.5)

        # Fisheye polynomial projection
        # 与 Fusion v1.13 一致, FOV→exponent 映射 (自动归一化 1^任何=1)
        project_r = pow(radial, 1.0 + (fov*fov/8100.0 - 1.0) * pow(radial, peephole*8.0))

        # Edge band-gated refraction
        bandT = clamp((radial + edgeWidth - 1.0) / max(edgeWidth, 0.001), 0.0, 1.0)
        refracted_r = project_r + bandT * edgeRefr * 0.05

        # Spectral chromatic aberration (3-tap radial offset)
        r_off = -bandT * edgeDisp * 0.01    # R 偏外 (长波长被推外)
        b_off = +bandT * edgeDisp * 0.01    # B 偏内 (短波长被拉内)

        # Sample 3 channels independently
        R = sample(input, W, H, refracted_r + r_off, theta, samplingMode, s1, s2)
        G = sample(input, W, H, refracted_r,         theta, samplingMode, s1, s2)
        B = sample(input, W, H, refracted_r + b_off, theta, samplingMode, s1, s2)

        # Alpha soft edge (inside sphere = 1, outside = 0, soft transition)
        alpha = clamp((1.0 - radial) / max(edgeSoft, 0.001), 0.0, 1.0)

        samples.append((R, G, B, alpha))

    # Average jittered samples
    avg = mean(samples)

    # Pre-multiplied alpha output (OFX convention)
    output[x, y] = (avg.R * avg.alpha, avg.G * avg.alpha, avg.B * avg.alpha, avg.alpha)
```

### 5.3 采样函数 `sample(img, W, H, r, theta, mode, s1, s2)`

把极坐标 `(r, theta)` 反推到输入像素坐标 `(sx, sy)`:
```
sx = 0.5 + r * 0.495 * cos(theta) / (2 * s1)   # 0.495 = visual continuity with Fusion v1.13
sy = 0.5 + r * 0.495 * sin(theta) / (2 * s2)
sample_x = sx * W
sample_y = sy * H
```

**关于 0.495 inset 的取舍**: Fusion v1.13 必须用 0.495 是因为 `getR1b` bilinear 在帧边半数零化产生 cardinal 黑点。OFX 版手动判出界返回 0, 技术上可用 0.5 (full radius)。保留 0.495 是为了视觉上跟 Fusion v1.13 的"球大小"感受一致, 用户切换两个版本不会觉得"OFX 版球变大了"。如果用户偏好 full radius, 改为 0.5 即可, 没有边界 artifact 风险。

`mode` 切采样 kernel:
- **0 = Bilinear**: 4 tap, 标准 2D linear interpolation
- **1 = Bicubic**: 16 tap, Mitchell-Netravali (B=1/3, C=1/3) 较 sharp 较少 ringing
- **2 = Lanczos4**: 8x8=64 tap, sinc(πx) * sinc(πx/4), 工业级默认, **用 256-entry pre-computed coefficient LUT** 加速

边界处理: 若 sample 坐标落在 `[0, W) × [0, H)` 之外, 直接返回 0.0 (与 alpha 软边联动, 不会在球内可见)。

### 5.4 设计决策

- **没有 Taylor 过冲问题**: fisheye polynomial `r^p` 自动归一化 `1^任何=1`, 不需要 `min(.., 1)` 截顶 (Fusion v1.13 Sphere 路径才需要)
- **没有 bilinear 边界半零化**: CUDA/CPU 直接判出界返回 0, 比 Fusion Custom Tool `getR1b` 的边界半零行为可控
- **三角函数无限制**: CUDA/OpenCL 原生支持 sin/cos/atan2, 不受 Fusion Custom Intermediate 槽 silent-fail 限制
- **Spectral CA 简化为 3-tap**: 跟 Gyroflow 一致, 工业实践证明 3-tap 在镜头边缘色散足够真实; 5-tap / 7-tap 是 v2+ 升级路径
- **Supersampling 默认 Off**: Lanczos4 已经够清晰, super 仅用于 8K + 极端 FOV; 默认开启会无谓拖性能

---

## 6. 三路对齐策略

### 6.1 问题

CUDA + OpenCL + CPU 三处数学必须字节级一致, 否则 Resolve 在不同 GPU 配置下切换会画面跳变。

### 6.2 解决方案

**CUDA + CPU 共享一份 C++ 头**:

```cpp
// src/kernels/shared_math.h
#ifdef __CUDACC__
  #define DEV_HOST __device__ __host__ inline
#else
  #define DEV_HOST static inline
#endif

#include <math.h>

DEV_HOST float fisheye_project(float radial, float fov, float peephole) {
    return powf(radial, 1.0f + (fov*fov/8100.0f - 1.0f) * powf(radial, peephole*8.0f));
}

DEV_HOST float compute_band_gate(float radial, float edgeWidth) {
    float t = (radial + edgeWidth - 1.0f) / fmaxf(edgeWidth, 0.001f);
    return fminf(fmaxf(t, 0.0f), 1.0f);
}

DEV_HOST float lanczos_weight(float x, int N) { ... }  // 用 LUT
// ... 等
```

- `CudaKernel.cu` `#include "shared_math.h"` → 函数自动变 `__device__ __host__`
- `DomeLensFisheye.cpp` 的 `multiThreadProcessImages` 也 `#include "shared_math.h"` → 函数变 `static inline`, 跑 CPU

**OpenCL 手工镜像**:
OpenCL kernel 是运行时编译的字符串, 不能 `#include` C++ 头。`OpenCLKernel.cpp` 把同一份数学**手工镜像**到 OpenCL `__kernel` 字符串里:

```cpp
const char* KernelSource = R"CLC(
float fisheye_project(float radial, float fov, float peephole) {
    return pow(radial, 1.0f + (fov*fov/8100.0f - 1.0f) * pow(radial, peephole*8.0f));
}
// ... etc
__kernel void DomeLensFisheyeKernel(...) { ... }
)CLC";
```

**约束**: 每次修改 `shared_math.h` 必须同步修改 OpenCL 字符串。Cross-backend 一致性测试 (见 §8.2) 作为强制 gate。

### 6.3 Lanczos4 LUT 加速

64-tap Lanczos 直接算 `sinc(πx) * sinc(πx/4)` 太慢。Gyroflow 的做法是 256-entry pre-computed coefficient LUT (1 KB 内存)。

实现:
- CPU: `static const float lanczos4_lut[256] = { ... };` (build time 算好)
- CUDA: `__constant__ float lanczos4_lut[256];` 用 `cudaMemcpyToSymbol` 加载
- OpenCL: `__constant float lanczos4_lut[256] = { ... };` 嵌入 kernel 字符串

### 6.4 Backend cascade

OFX Support 库自动按 host capability 调度:
```
hasCUDAEnabled? → processImagesCUDA()
else hasOpenCLEnabled? → processImagesOpenCL()
else → multiThreadProcessImages()  (CPU)
```

OFX 描述符声明:
```cpp
p_Desc.setSupportsOpenCLRender(true);
p_Desc.setSupportsCudaRender(true);
p_Desc.setSupportsCudaStream(true);
// Metal 留 v2
```

---

## 7. 构建 + 安装 Pipeline

### 7.1 一次性 Setup

1. Copy `H:\Tools\ResolveOFX_SDK\OpenFX\{OpenFX-1.4, Support}` → `DomeLens_OFX\vendor\openfx-sdk\`
2. Copy `H:\Tools\ResolveOFX_SDK\OpenFX\DomeLensProto\*` → `DomeLens_OFX\src\` (作为脚手架)
3. 改名: `DomeLensProto.*` → `DomeLensFisheye.*`
4. 改 vcxproj:
   - 新 GUID: `python -c "import uuid; print('{'+str(uuid.uuid4()).upper()+'}')"`
   - 替换 `<ProjectGuid>`
   - 全文 `DomeLensProto` → `DomeLensFisheye`
   - include 路径改相对到 `..\vendor\openfx-sdk\...`
5. 改 .sln 同步 GUID 与项目名
6. 改 .cpp 的 `kPluginName`, `kPluginGrouping`, `kPluginIdentifier`, 类名

### 7.2 每次 Build

1. VS 2022 打开 `projects\DomeLensFisheye.sln`
2. 顶部下拉切 **Release / x64**
3. Build (Ctrl+Shift+B)
4. 输出: `projects\x64\Release\DomeLensFisheye.ofx.bundle\Contents\Win64\DomeLensFisheye.ofx`

### 7.3 安装到 Resolve

**默认手动** (符合 `feedback_manual_install.md`: 写完只放项目目录, 不主动 cp 到 Resolve 安装路径):

```powershell
# 用户运行 (管理员):
Copy-Item 'H:\VibeCoding\Davinci_Plugins\DomeLens_OFX\projects\x64\Release\DomeLensFisheye.ofx.bundle' `
          'C:\Program Files\Common Files\OFX\Plugins\' -Recurse -Force
```

可选: `scripts\install_to_resolve.ps1` 自动化, 但**只在 README 指给用户运行, 实施时 Claude 不主动跑**。

### 7.4 环境要求 (来自 ofx_workflow_guide.md §1)

| 组件 | 版本 |
|---|---|
| Visual Studio 2022 Community | 17.x latest |
| CUDA Toolkit | ≥ 12.4 (实测 12.6 稳) |
| NVIDIA 驱动 | ≥ 555.x |
| Windows SDK | 10.0.22xxx latest |
| C++ 标准 | C++17 |

VS BuildCustomizations 需含 CUDA 12.x (装 CUDA 在 VS 之后, 可能要手工 copy customization 文件)。

---

## 8. 测试与验证策略

### 8.1 编译 + 加载层

| Gate | 验收 |
|---|---|
| 编译通过 | `Build: 1 succeeded` + `.ofx.bundle` 生成 |
| Resolve 加载 | Resolve 重启后 OpenFX 列表出现 "DomeLens > Dome Lens — Fisheye" |
| UI 显示 | 拖到 clip 上 9 个参数全显示, page 分组正确, 默认值正确 |

### 8.2 Cross-backend 一致性测试 (强制 gate)

**单独测试脚本**:
- 同一 input frame + 同一参数集
- 分别用 CUDA / OpenCL / CPU 三路渲染 (Resolve 设置切 GPU 后端)
- pixel-level diff (用 `magick compare` 或 Python OpenCV)
- 允许 < 2/255 误差 (Lanczos 256-entry LUT 量化 + sin/cos/pow 不同 backend 实现差)
- 任何 backend 不一致 → 阻塞发布

### 8.3 视觉对照 Fusion v1.13

| 测试项 | 期望 |
|---|---|
| FOV 170 默认参数 | 几何投影一致或更清晰 |
| 边缘折射 0.3 默认 | 折射方向与强度一致, 边缘更平滑 |
| 边缘色散 1.0 默认 | 色散方向一致 (R 外 B 内), 颜色分离更"贵气" (spectral vs RGB) |
| Alpha 软边 0.02 | 球外完全透明, 球内不透明, 过渡软 |
| 采样质量对比 | Lanczos4 明显比 Fusion bilinear 锐利, 4K 高频细节保留更好 |

视觉验收**用户主导**, Claude 不替用户判定"是否更好"。

### 8.4 性能基准 (RTX 4090 目标)

| 分辨率 | 后端 | 期望 fps |
|---|---|---|
| 1080p | CUDA | ≥ 60 |
| 4K | CUDA | ≥ 30 |
| 8K | CUDA | ≥ 15 |
| 1080p | OpenCL | ≥ 45 |
| 1080p | CPU | ≥ 5 (可接受预览) |

低于阈值 → 优化 LUT / kernel block size / supersampling 默认值。

---

## 9. v1.1 路线图 (后续 spec)

### 9.1 v1.0 留的钩子

- OFX 描述符已声明 `setSupportsCudaRender(true)` 等, v1.1 无需改插件级配置
- 主 kernel 输出已是 32-bit float pre-multiplied alpha, HDR-friendly, bloom 直接读
- `kPluginIdentifier` 不变, 老 comp 自动继承; 仅 `kPluginVersionMinor` 0 → 1

### 9.2 v1.1 加入 Bloom

新增:
- 主 kernel 多输出一个 highlight mask (内联到现有 kernel, 不增加 pass)
- Bloom H kernel (separable Gaussian 横向)
- Bloom V + composite kernel (separable Gaussian 竖向 + 合到主图)
- 中间 buffer 用 `cudaMalloc` / `clCreateBuffer` (**不用 OFX::ImageMemory** — Gyroflow 验证过的工业做法)
- UI 加 page "光感": 边缘高光强度 (0–2, 默认 0.3) + Bloom 阈值 (0–1, 默认 0.7)

总 kernel 数: 3 (CUDA) + 3 (OpenCL) + 1 (CPU 多线程顺序) = 7 个 kernel 函数, 工程量是 v1.0 的 ~3 倍。

### 9.3 远景 (v2+)

- DomeLens Sphere OFX 姐妹插件 (复用 vendor + shared_math, 改投影数学)
- Mac / Metal backend (MetalKernel.mm)
- EWA (Elliptical Weighted Average) 采样模式 (Gyroflow 高级模式)
- HDR bloom pyramid (Jorge Jimenez COD:AW, Karis average, soft knee threshold) — 当用户需求出现 wide haze (>40px radius) 时升级

---

## 10. 未解决问题 / 待用户确认

| 项 | 待办 |
|---|---|
| Plugin identifier 最终值 | 用户拍板 (`com.vibecoding.domelens.fisheye` vs `uk.ac.rca.davinciplugins.domelens.fisheye` vs 其他) — 一旦发布不可改 |
| Plugin display name 翻译 | UI 是否中英双语 (e.g. "Dome Lens — Fisheye / 穹顶镜头 — 鱼眼"), 还是英文 only |
| Bundle 是否走代码签名 | Windows 不强制, 但 Mac 必须; v1.0 Windows-only 可跳过 |

---

## 11. 参考资料

- `H:\VibeCoding\Davinci_Plugins\docs\ofx_workflow_guide.md` — OFX 开发工作指南
- `H:\Tools\ResolveOFX_SDK\OpenFX\GainPlugin\` — Resolve SDK 最简单 baseline
- `H:\Tools\ResolveOFX_SDK\OpenFX\DomeLensProto\` — 之前的 v0.2 验证 (双投影 + CA + 折射, 900 行)
- https://github.com/gyroflow/gyroflow-plugins — Gyroflow OFX (开源 fisheye 镜头矫正, 主要 GPU 实现参考)
- https://github.com/gyroflow/gyroflow/tree/master/src/core/gpu — Gyroflow GPU kernel (WGSL + OpenCL)
- https://github.com/illusionyy/DaVinci-Resolve-OpenFX-Samples — OFX SDK mirror
- https://openfx.readthedocs.io/en/main/ — OpenFX 1.4 官方文档
- https://www.iryoku.com/next-generation-post-processing-in-call-of-duty-advanced-warfare/ — HDR bloom pyramid (v1.1+ 参考)
- DomeLens Fusion v1.13: `H:\VibeCoding\Davinci_Plugins\DomeLens\settings\DomeLens.setting`

---

*spec end*
