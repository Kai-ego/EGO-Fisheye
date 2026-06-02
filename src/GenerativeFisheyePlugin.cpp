#include <stdio.h>
#include <stdlib.h>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "ofxsImageEffect.h"
#include "ofxsInteract.h"
#include "ofxsMultiThread.h"
#include "ofxsProcessing.h"
#include "ofxsLog.h"
#include "kernels/shared_math.h"

#ifdef __APPLE__
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#include <cuda_runtime.h>
#endif

#ifdef _WIN32
#include <windows.h>
#include <share.h>   // _SH_DENYNO
#include <shellapi.h>   // ShellExecuteA (homepage button)
#endif

// Read DaVinci Resolve's UI language from its own log: the last
// `UI language is set to "XX"` line. Returns 1=Chinese, 0=other/English,
// -1=unknown. Uses _fsopen share-mode so it can read the log while Resolve
// holds it open for writing (plain fopen fails with a sharing violation).
static int resolveLogLang() {
#ifdef _WIN32
    char* appdata = nullptr; size_t n = 0;
    if (_dupenv_s(&appdata, &n, "APPDATA") != 0 || !appdata) return -1;
    std::string path = std::string(appdata) +
        "\\Blackmagic Design\\DaVinci Resolve\\Support\\logs\\davinci_resolve.log";
    free(appdata);
    FILE* f = _fsopen(path.c_str(), "rb", _SH_DENYNO);
    if (!f) return -1;
    fseek(f, 0, SEEK_END); long sz = ftell(f);
    if (sz <= 0) { fclose(f); return -1; }
    const long TAIL = 262144; long start = (sz > TAIL) ? sz - TAIL : 0;
    fseek(f, start, SEEK_SET);
    std::string buf; buf.resize((size_t)(sz - start));
    size_t rd = fread(&buf[0], 1, buf.size(), f); fclose(f); buf.resize(rd);
    const char* key = "UI language is set to \"";
    size_t pos = buf.rfind(key);
    if (pos == std::string::npos) return -1;
    size_t v = pos + strlen(key);
    if (v + 1 >= buf.size()) return -1;
    return (buf[v] == 'z' && buf[v + 1] == 'h') ? 1 : 0;
#else
    return -1;
#endif
}

// Bilingual UI language, detected once: Resolve's own UI language (from its
// log) if determinable, else the Windows system UI language. Resolve can't
// re-label live, so there is no in-UI switch (it re-describes on next launch).
static bool isZh() {
    static int cached = -1;
    if (cached < 0) {
        int lang = resolveLogLang();
#ifdef _WIN32
        if (lang < 0) {
            LANGID lid = GetUserDefaultUILanguage();
            lang = (PRIMARYLANGID(lid) == LANG_CHINESE) ? 1 : 0;
        }
#endif
        cached = (lang == 1) ? 1 : 0;
    }
    return cached != 0;
}
static const char* T(const char* en, const char* zh) { return isZh() ? zh : en; }

#define kPluginName        "Fisheye"
#define kPluginGrouping    "EGO Fisheye"
#define kPluginDescription "Reproject wide footage into a 180-degree circular fisheye, synthesising the peripheral ring (radial mirror + falloff)."
#define kPluginIdentifier  "com.egotv.fisheye"
#define kPluginVersionMajor 2
#define kPluginVersionMinor 0

#define kParamSourceLens      "sourceLens"
#define kParamCustomSourceFOV "customSourceFov"
#define kParamOutputFOV       "outputFov"
#define kParamCircleScale     "circleScale"
#define kParamFovLink         "fovLink"
#define kParamCircleEdgeSoft  "circleEdgeSoftness"
#define kParamEdgeFill        "edgeFill"
#define kParamQuality         "quality"
#define kParamChromaticAberration "chromaticAberration"
#define kParamCAMode          "caMode"
#define kParamEdgeBlur        "edgeBlur"
#define kParamVignette        "vignette"
#define kParamHaloStrength    "haloStrength"
#define kParamHaloThreshold   "haloThreshold"
#define kParamHaloSpectral    "haloSpectral"
#define kParamHomepage        "homepage"
// Homepage opened by the button. Temporary Bilibili page; swap this one line when
// the linktree-style site is up.
#define kHomepageURL          "https://space.bilibili.com/697793"

// Preset diagonal FOV (degrees), FOV descending. Full-frame diag 43.27mm.
// 0=FF10mm 1=FF12mm 2=iPhone UltraWide 3=FF16 4=FF18 5=FF20 6=iPhoneMain/FF24 7=FF28 8=Custom.
static float presetFovDeg(int lensIdx, float customFov) {
    if (lensIdx == 0) return 130.0f;
    if (lensIdx == 1) return 122.0f;
    if (lensIdx == 2) return 120.0f;
    if (lensIdx == 3) return 107.0f;
    if (lensIdx == 4) return 100.0f;
    if (lensIdx == 5) return 94.0f;
    if (lensIdx == 6) return 84.0f;
    if (lensIdx == 7) return 75.0f;
    return customFov;
}

// ---- OpenCL backend (all platforms) ----
extern "C" void RunGenFisheyeKernel_CL(
    void* p_CmdQ, int W, int H,
    float sourceFovDeg, float outputFovDeg, float circleScale,
    float circleEdgeSoftness, int ringStyle, float ringFalloff,
    int samplingMode, int superSample,
    float vignette,
    float par,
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
    int samplingMode, int superSample,
    float vignette,
    float par,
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
    int samplingMode, int superSample,
    float vignette,
    float par,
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

////////////////////////////////////////////////////////////////////////////////
// Processor
////////////////////////////////////////////////////////////////////////////////

class GenFisheyeProcessor : public OFX::ImageProcessor {
public:
    explicit GenFisheyeProcessor(OFX::ImageEffect& p_Instance)
        : OFX::ImageProcessor(p_Instance), _srcImg(nullptr),
          _fov(120.f), _ofov(150.f), _cscale(0.86f), _cedge(0.005f),
          _falloff(0.f), _par(1.f), _ringStyle(0), _samplingMode(2), _superSample(1),
          _ca(0.15f), _caMode(1), _edgeBlur(0.10f), _vig(0.20f),
          _haloStr(0.5f), _haloThr(0.75f), _haloSpec(0.5f) {}

#ifndef __APPLE__
    virtual void processImagesCUDA() override;
#endif
    virtual void processImagesOpenCL() override;
#ifdef __APPLE__
    virtual void processImagesMetal() override;
#endif
    virtual void multiThreadProcessImages(OfxRectI p_ProcWindow) override;

    void setSrcImg(OFX::Image* p_SrcImg) { _srcImg = p_SrcImg; }
    void setParams(float fov, float ofov, float cscale, float cedge,
                   int ringStyle, float falloff, int samplingMode, int superSample, float par,
                   float ca, int caMode, float edgeBlur, float vignette,
                   float haloStrength, float haloThreshold, float haloSpectral) {
        _fov = fov; _ofov = ofov; _cscale = cscale; _cedge = cedge;
        _ringStyle = ringStyle; _falloff = falloff;
        _samplingMode = samplingMode; _superSample = superSample; _par = par;
        _ca = ca; _caMode = caMode; _edgeBlur = edgeBlur; _vig = vignette;
        _haloStr = haloStrength; _haloThr = haloThreshold;
        _haloSpec = haloSpectral;
    }

private:
    // CPU main pass over [win], writing straight-RGBA*A into `dstBuf` (W*H*4),
    // or into the destination image when dstBuf is null.
    void cpuMainPass(OfxRectI win, int W, int H, const float* src, float* dstBuf);
    void cpuOptics(int W, int H, const float* base, float* out);
    void cpuHaloExtract(int W, int H, const float* base, float* halo_src);
    void cpuHaloBlurH(int W, int H, float radius, const float* in, float* out);
    void cpuHaloBlurVComposite(OfxRectI win, int W, int H, float radius,
                               const float* halo_h, const float* base);

    OFX::Image* _srcImg;
    float _fov, _ofov, _cscale, _cedge, _falloff, _par;
    int   _ringStyle, _samplingMode, _superSample;
    float _ca, _vig;
    int   _caMode;
    float _edgeBlur;
    float _haloStr, _haloThr, _haloSpec;
};

#ifndef __APPLE__
void GenFisheyeProcessor::processImagesCUDA() {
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
        // Single-pass: main kernel straight into the destination (today's path).
        RunGenFisheyeKernel(_pCudaStream, W, H, _fov, _ofov, _cscale, _cedge,
                            _ringStyle, _falloff, _samplingMode, _superSample,
                            _vig, _par, in, out);
        return;
    }

    if (needOptics && !needHalo) {
        // main -> base, Optics(base -> out).
        float* base = nullptr;
        cudaMalloc((void**)&base, bytes);
        RunGenFisheyeKernel(_pCudaStream, W, H, _fov, _ofov, _cscale, _cedge,
                            _ringStyle, _falloff, _samplingMode, _superSample,
                            _vig, _par, in, base);
        RunGenFisheyeOptics(_pCudaStream, W, H, _ca, _caMode, _edgeBlur, _cscale, _par, base, out);
        cudaFree(base);
        return;
    }

    // Halo on (optics optional): main -> base; if optics: Optics(base -> cur) else cur=base;
    // Extract(cur -> halo_a); BlurH(halo_a -> halo_b); BlurVComposite(halo_b, cur -> out).
    float* base   = nullptr;
    float* optBuf = nullptr;
    float* halo_a = nullptr;
    float* halo_b = nullptr;
    cudaMalloc((void**)&base,   bytes);
    cudaMalloc((void**)&halo_a, bytes);
    cudaMalloc((void**)&halo_b, bytes);

    RunGenFisheyeKernel(_pCudaStream, W, H, _fov, _ofov, _cscale, _cedge,
                        _ringStyle, _falloff, _samplingMode, _superSample,
                        _vig, _par, in, base);

    float* cur = base;
    if (needOptics) {
        cudaMalloc((void**)&optBuf, bytes);
        RunGenFisheyeOptics(_pCudaStream, W, H, _ca, _caMode, _edgeBlur, _cscale, _par, base, optBuf);
        cur = optBuf;
    }

    const float radiusPx = 0.011f * fminf((float)W, (float)H);
    RunGenFisheyeHaloExtract(_pCudaStream, W, H, _haloThr, _cscale, _par, cur, halo_a);
    RunGenFisheyeHaloBlurH(_pCudaStream, W, H, radiusPx, halo_a, halo_b);
    RunGenFisheyeHaloBlurVComposite(_pCudaStream, W, H, radiusPx, _haloStr,
                                    _haloSpec, _cscale, _par, halo_b, cur, out);

    cudaFree(base);
    if (optBuf) cudaFree(optBuf);
    cudaFree(halo_a);
    cudaFree(halo_b);
}
#endif // !__APPLE__ (CUDA)

void GenFisheyeProcessor::processImagesOpenCL() {
    OfxRectI bounds = _srcImg->getBounds();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;
    const size_t totalPixels = (size_t)W * (size_t)H;
    const float* in  = static_cast<const float*>(_srcImg->getPixelData());
    float*       out = static_cast<float*>(_dstImg->getPixelData());

    const bool needOptics = (_ca > 0.0f || _edgeBlur > 0.0f);
    const bool needHalo   = (_haloStr > 0.0f);

    if (!needOptics && !needHalo) {
        RunGenFisheyeKernel_CL(_pOpenCLCmdQ, W, H, _fov, _ofov, _cscale, _cedge,
                               _ringStyle, _falloff, _samplingMode, _superSample,
                               _vig, _par, in, out);
        return;
    }

    cl_command_queue cmdQ = static_cast<cl_command_queue>(_pOpenCLCmdQ);
    cl_context ctx = nullptr;
    clGetCommandQueueInfo(cmdQ, CL_QUEUE_CONTEXT, sizeof(ctx), &ctx, nullptr);
    const size_t bytes = totalPixels * 4 * sizeof(float);

    if (needOptics && !needHalo) {
        cl_mem base = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, nullptr, nullptr);
        RunGenFisheyeKernel_CL(_pOpenCLCmdQ, W, H, _fov, _ofov, _cscale, _cedge,
                               _ringStyle, _falloff, _samplingMode, _superSample,
                               _vig, _par, in, (float*)base);
        RunGenFisheyeOptics_CL(_pOpenCLCmdQ, W, H, _ca, _caMode, _edgeBlur, _cscale, _par, (float*)base, out);
        clReleaseMemObject(base);
        return;
    }

    // Halo on (optics optional).
    cl_mem base   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, nullptr, nullptr);
    cl_mem optBuf = nullptr;
    cl_mem halo_a = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, nullptr, nullptr);
    cl_mem halo_b = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, nullptr, nullptr);

    RunGenFisheyeKernel_CL(_pOpenCLCmdQ, W, H, _fov, _ofov, _cscale, _cedge,
                           _ringStyle, _falloff, _samplingMode, _superSample,
                           _vig, _par, in, (float*)base);

    cl_mem cur = base;
    if (needOptics) {
        optBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, nullptr, nullptr);
        RunGenFisheyeOptics_CL(_pOpenCLCmdQ, W, H, _ca, _caMode, _edgeBlur, _cscale, _par, (float*)base, (float*)optBuf);
        cur = optBuf;
    }

    const float radiusPx = 0.011f * fminf((float)W, (float)H);
    RunGenFisheyeHaloExtract_CL(_pOpenCLCmdQ, W, H, _haloThr, _cscale, _par, (float*)cur, (float*)halo_a);
    RunGenFisheyeHaloBlurH_CL(_pOpenCLCmdQ, W, H, radiusPx, (float*)halo_a, (float*)halo_b);
    RunGenFisheyeHaloBlurVComposite_CL(_pOpenCLCmdQ, W, H, radiusPx, _haloStr,
                                       _haloSpec, _cscale, _par, (float*)halo_b, (float*)cur, out);

    clReleaseMemObject(base);
    if (optBuf) clReleaseMemObject(optBuf);
    clReleaseMemObject(halo_a);
    clReleaseMemObject(halo_b);
}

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

    // Halo on (optics optional).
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

void GenFisheyeProcessor::multiThreadProcessImages(OfxRectI win) {
    OfxRectI bounds = _srcImg->getBounds();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;
    const float* src = static_cast<const float*>(_srcImg->getPixelData());

    const bool needOptics = (_ca > 0.0f || _edgeBlur > 0.0f);
    const bool needHalo   = (_haloStr > 0.0f);

    if (!needOptics && !needHalo) {
        // Single-pass: main kernel straight into the destination (today's path).
        cpuMainPass(win, W, H, src, nullptr);
        return;
    }

    // The main + optics + extract + blurH passes need the full image; only the
    // final stage is windowed (one thread tile per call). Compute full-image
    // intermediates, then write the windowed result into the destination.
    OfxRectI fullWin = bounds;

    if (needOptics && !needHalo) {
        std::vector<float> base((size_t)W * H * 4, 0.0f);
        cpuMainPass(fullWin, W, H, src, base.data());
        // cpuOptics writes the full image into a buffer; copy the window out.
        std::vector<float> opt((size_t)W * H * 4, 0.0f);
        cpuOptics(W, H, base.data(), opt.data());
        for (int y = win.y1; y < win.y2; ++y) {
            float* dst = static_cast<float*>(_dstImg->getPixelAddress(win.x1, y));
            const float* s = opt.data() + ((size_t)y * W + win.x1) * 4;
            for (int x = win.x1; x < win.x2; ++x) {
                dst[0]=s[0]; dst[1]=s[1]; dst[2]=s[2]; dst[3]=s[3];
                dst += 4; s += 4;
            }
        }
        return;
    }

    // Halo on (optics optional).
    std::vector<float> base((size_t)W * H * 4, 0.0f);
    std::vector<float> halo_a((size_t)W * H * 4, 0.0f);
    std::vector<float> halo_b((size_t)W * H * 4, 0.0f);

    cpuMainPass(fullWin, W, H, src, base.data());

    std::vector<float> optBuf;
    const float* cur = base.data();
    if (needOptics) {
        optBuf.assign((size_t)W * H * 4, 0.0f);
        cpuOptics(W, H, base.data(), optBuf.data());
        cur = optBuf.data();
    }

    const float radiusPx = 0.011f * fminf((float)W, (float)H);
    cpuHaloExtract(W, H, cur, halo_a.data());
    cpuHaloBlurH(W, H, radiusPx, halo_a.data(), halo_b.data());
    cpuHaloBlurVComposite(win, W, H, radiusPx, halo_b.data(), cur);
}

void GenFisheyeProcessor::cpuMainPass(OfxRectI win, int W, int H,
                                      const float* src, float* dstBuf) {
    const float PI = 3.14159265358979323846f;
    const float adisp  = ((float)W * _par) / (float)H;
    const float thetaS = _fov * 0.5f * (PI / 180.0f);
    const float K      = tanf(thetaS);
    const float sinQ   = sinf(_ofov * 0.25f * (PI / 180.0f));
    const float halfW  = source_halfW(adisp);
    const float halfH  = source_halfH(adisp);
    const float Rc     = fmaxf(_cscale * adisp * 0.5f, 1e-4f);

    const int jitterN = (_superSample == 0) ? 1 : (_superSample == 1 ? 2 : 4);
    const float jStep = 1.0f / (float)jitterN;
    const float jHalf = jStep * 0.5f;

    for (int y = win.y1; y < win.y2; ++y) {
        if (_effect.abort()) break;
        float* dst = dstBuf ? (dstBuf + ((size_t)y * W + win.x1) * 4)
                            : static_cast<float*>(_dstImg->getPixelAddress(win.x1, y));
        for (int x = win.x1; x < win.x2; ++x) {
            float R = 0, G = 0, B = 0, A = 0; int samples = 0;
            for (int jy = 0; jy < jitterN; ++jy) {
                float py = ((float)y + jHalf + (float)jy * jStep) / (float)H;
                for (int jx = 0; jx < jitterN; ++jx) {
                    float px = ((float)x + jHalf + (float)jx * jStep) / (float)W;
                    float hx = (px - 0.5f) * adisp;
                    float hy = (py - 0.5f);
                    float rho = sqrtf(hx*hx + hy*hy) / Rc;
                    float aC = soft_alpha(rho, _cedge);
                    ++samples;
                    if (aC <= 0.0f) continue;

                    float phi = atan2f(hy, hx);
                    float cosp = cosf(phi), sinp = sinf(phi);
                    float theta = equisolid_inverse(rho, sinQ);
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
                        // Edge fill = Edge Stretch: clamp to the nearest
                        // source-edge pixel along this azimuth (radial streaks).
                        float r_bnd = ring_boundary(cosp, sinp, halfW, halfH);
                        float ue = r_bnd * cosp, ve = r_bnd * sinp;
                        float sxe = (ue/halfW * 0.5f + 0.5f) * (float)W;
                        float sye = (ve/halfH * 0.5f + 0.5f) * (float)H;
                        rr = sample_channel(src, W, H, sxe, sye, 0, _samplingMode);
                        gg = sample_channel(src, W, H, sxe, sye, 1, _samplingMode);
                        bb = sample_channel(src, W, H, sxe, sye, 2, _samplingMode);
                    } else {
                        float r_bnd = ring_boundary(cosp, sinp, halfW, halfH);
                        float theta_bnd = atanf(r_bnd * K);
                        float rho_bnd = equisolid_forward(theta_bnd, sinQ);
                        // Reflect the ring across the barrel boundary in screen (rho)
                        // space — bounded, so the whole ring maps back onto real source
                        // content (edge -> inward) instead of collapsing to the centre.
                        float rho_mir = 2.0f * rho_bnd - rho;
                        if (rho_mir < 0.0f) rho_mir = 0.0f;
                        if (rho_mir > rho_bnd) rho_mir = rho_bnd;
                        float theta_m = equisolid_inverse(rho_mir, sinQ);
                        float r_m = genfish_r_src(theta_m, K);
                        float p = (rho - rho_bnd) / fmaxf(1.0f - rho_bnd, 1e-4f);
                        if (p < 0.0f) p = 0.0f;
                        if (p > 1.0f) p = 1.0f;
                        float spreadPx = _falloff * p * 8.0f;
                        float um = r_m * cosp, vm = r_m * sinp;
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

            // Vignette uses pixel-centre rho (independent of jitter).
            float pxc = ((float)x + 0.5f) / (float)W;
            float pyc = ((float)y + 0.5f) / (float)H;
            float hxc = (pxc - 0.5f) * adisp;
            float hyc = (pyc - 0.5f);
            float rhoC = sqrtf(hxc*hxc + hyc*hyc) / Rc;
            float vig = vignette_factor(rhoC, _vig);
            R *= vig; G *= vig; B *= vig;

            dst[0] = R * A; dst[1] = G * A; dst[2] = B * A; dst[3] = A;
            dst += 4;
        }
    }
}

// Optics: screen-space CA + radial edge blur post pass. Mirrors
// GenFisheyeOpticsKernel. Writes the full image into `out`.
void GenFisheyeProcessor::cpuOptics(int W, int H, const float* base, float* out) {
    const float adisp = ((float)W * _par) / (float)H;
    const float Rc = fmaxf(_cscale * adisp * 0.5f, 1e-4f);
    const float minWH = fminf((float)W, (float)H);
    for (int y = 0; y < H; ++y) {
        if (_effect.abort()) break;
        for (int x = 0; x < W; ++x) {
            float px = ((float)x + 0.5f) / (float)W;
            float py = ((float)y + 0.5f) / (float)H;
            float hx = (px - 0.5f) * adisp;
            float hy = (py - 0.5f);
            float rho = sqrtf(hx*hx + hy*hy) / Rc;
            float phi = atan2f(hy, hx);
            float cosp = cosf(phi), sinp = sinf(phi);
            float caPx   = fx_ramp(rho, _ca, 0.02f * minWH);
            float blurPx = fx_ramp(rho, _edgeBlur, 0.01f * minWH);
            float fx = (float)x + 0.5f, fy = (float)y + 0.5f;
            float rr, gg, bb;
            if (_caMode == 0) {
                // Simple: per-channel gaussian-disk at the CA radial offset
                rr = gauss_disk(base, W, H, fx + caPx*cosp, fy + caPx*sinp, 0, blurPx);
                gg = gauss_disk(base, W, H, fx,             fy,             1, blurPx);
                bb = gauss_disk(base, W, H, fx - caPx*cosp, fy - caPx*sinp, 2, blurPx);
            } else {
                // Spectral: 9 wavelength taps along the radius. Chromatic spread comes
                // from CA only; edge blur is applied achromatically per tap (gauss_disk).
                const int N = 9;
                float spread = caPx;
                float sR=0.f,sG=0.f,sB=0.f,swR=0.f,swG=0.f,swB=0.f;
                for (int i=0;i<N;++i){
                    float s = (float)i/(float)(N-1);
                    float off = (s-0.5f)*2.0f*spread;        // blue inner .. red outer
                    float wR = 1.0f-3.0f*fabsf(s-1.0f); if(wR<0.f)wR=0.f;
                    float wG = 1.0f-3.0f*fabsf(s-0.5f); if(wG<0.f)wG=0.f;
                    float wB = 1.0f-3.0f*fabsf(s-0.0f); if(wB<0.f)wB=0.f;
                    float sx2=fx+off*cosp, sy2=fy+off*sinp;
                    sR+=wR*gauss_disk(base,W,H,sx2,sy2,0,blurPx); swR+=wR;
                    sG+=wG*gauss_disk(base,W,H,sx2,sy2,1,blurPx); swG+=wG;
                    sB+=wB*gauss_disk(base,W,H,sx2,sy2,2,blurPx); swB+=wB;
                }
                rr=(swR>1e-6f)?sR/swR:0.f; gg=(swG>1e-6f)?sG/swG:0.f; bb=(swB>1e-6f)?sB/swB:0.f;
            }
            float aa = sample_channel(base, W, H, fx, fy, 3, 0);
            // Premult-clean coverage gate: zero rgb outside the circle (aa==0) -> no
            // rgb-without-alpha -> no 0/0 NaN under HDR/CM unpremult, and no leaked
            // content (incl. negative HDR values). Inside (aa>0) rgb passes through
            // UNCLAMPED so HDR highlights >1 are preserved.
            float gate = (aa > 0.0f) ? 1.0f : 0.0f;
            rr *= gate; gg *= gate; bb *= gate;
            int o = (y*W + x)*4;
            out[o]=rr; out[o+1]=gg; out[o+2]=bb; out[o+3]=aa;
        }
    }
}

// Extract: rim-gated bright pixels (samples base at the pixel centre).
// Mirrors GenFisheyeHaloExtractKernel exactly.
void GenFisheyeProcessor::cpuHaloExtract(int W, int H, const float* base, float* halo_src) {
    const float adisp = ((float)W * _par) / (float)H;
    const float Rc = fmaxf(_cscale * adisp * 0.5f, 1e-4f);
    for (int y = 0; y < H; ++y) {
        if (_effect.abort()) break;
        for (int x = 0; x < W; ++x) {
            float px = ((float)x + 0.5f) / (float)W;
            float py = ((float)y + 0.5f) / (float)H;
            float hx = (px - 0.5f) * adisp;
            float hy = (py - 0.5f);
            float rho = sqrtf(hx*hx + hy*hy) / Rc;
            int idx = (y * W + x) * 4;
            float luma = 0.299f*base[idx] + 0.587f*base[idx+1] + 0.114f*base[idx+2];
            float factor = halo_bright(luma, _haloThr) * halo_rim_mask(rho);
            halo_src[idx+0] = base[idx+0] * factor;
            halo_src[idx+1] = base[idx+1] * factor;
            halo_src[idx+2] = base[idx+2] * factor;
            halo_src[idx+3] = factor;
        }
    }
}

// Separable Gaussian, horizontal, RGBA. Mirrors GenFisheyeHaloBlurHKernel.
void GenFisheyeProcessor::cpuHaloBlurH(int W, int H, float radius,
                                       const float* in, float* out) {
    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    for (int y = 0; y < H; ++y) {
        if (_effect.abort()) break;
        for (int x = 0; x < W; ++x) {
            float sR=0,sG=0,sB=0,sA=0,wsum=0;
            for (int i = -R; i <= R; ++i) {
                int xx = x + i; if (xx < 0 || xx >= W) continue;
                float w = gaussian_weight((float)i, sigma);
                int idx = (y*W + xx)*4;
                sR+=in[idx]*w; sG+=in[idx+1]*w; sB+=in[idx+2]*w; sA+=in[idx+3]*w; wsum+=w;
            }
            float iw = (wsum>1e-6f)?1.0f/wsum:0.0f;
            int o=(y*W+x)*4;
            out[o]=sR*iw; out[o+1]=sG*iw; out[o+2]=sB*iw; out[o+3]=sA*iw;
        }
    }
}

// Separable Gaussian, vertical, then additive composite over base with alpha
// raise, written into the destination image over [win]. Mirrors
// GenFisheyeHaloBlurVCompositeKernel.
void GenFisheyeProcessor::cpuHaloBlurVComposite(OfxRectI win, int W, int H, float radius,
                                                const float* halo_h, const float* base) {
    const float adisp = ((float)W * _par) / (float)H;
    const float Rc = fmaxf(_cscale * adisp * 0.5f, 1e-4f);
    const float specPx = _haloSpec * radius * 0.5f;  // post-blur, scales with halo size
    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    for (int y = win.y1; y < win.y2; ++y) {
        if (_effect.abort()) break;
        float* dst = static_cast<float*>(_dstImg->getPixelAddress(win.x1, y));
        for (int x = win.x1; x < win.x2; ++x) {
            float px = ((float)x + 0.5f) / (float)W, py = ((float)y + 0.5f) / (float)H;
            float hx = (px - 0.5f) * adisp, hy = (py - 0.5f);
            float rho = sqrtf(hx*hx + hy*hy) / Rc;
            float phi = atan2f(hy, hx); float cosp = cosf(phi), sinp = sinf(phi);
            float sR=0,sG=0,sB=0,wsum=0;
            for (int j = -R; j <= R; ++j) {
                float w = gaussian_weight((float)j, sigma);
                sR += sample_channel(halo_h, W, H, (float)x+0.5f + specPx*cosp, (float)y+0.5f + (float)j + specPx*sinp, 0, 0)*w;
                sG += sample_channel(halo_h, W, H, (float)x+0.5f,               (float)y+0.5f + (float)j,               1, 0)*w;
                sB += sample_channel(halo_h, W, H, (float)x+0.5f - specPx*cosp, (float)y+0.5f + (float)j - specPx*sinp, 2, 0)*w;
                wsum += w;
            }
            float iw = (wsum>1e-6f)?1.0f/wsum:0.0f;
            float hR=sR*iw*_haloStr, hG=sG*iw*_haloStr, hB=sB*iw*_haloStr;
            hR = fmaxf(hR,0.0f); hG = fmaxf(hG,0.0f); hB = fmaxf(hB,0.0f);
            float hMax = fmaxf(hR, fmaxf(hG, hB));
            int o=(y*W+x)*4;
            dst[0] = base[o+0] + hR;
            dst[1] = base[o+1] + hG;
            dst[2] = base[o+2] + hB;
            float ba = base[o+3];
            dst[3] = fmaxf(ba, hMax);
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
    virtual void changedParam(const OFX::InstanceChangedArgs& p_Args, const std::string& p_ParamName) override;
private:
    void setupAndProcess(GenFisheyeProcessor& p_Proc, const OFX::RenderArguments& p_Args);
    OFX::Clip* _dstClip;
    OFX::Clip* _srcClip;
    OFX::ChoiceParam* _sourceLens;
    OFX::DoubleParam* _customFov;
    OFX::BooleanParam* _fovLink;
    OFX::DoubleParam* _outputFov;
    OFX::DoubleParam* _circleScale;
    OFX::DoubleParam* _circleEdgeSoft;
    OFX::ChoiceParam* _edgeFill;
    OFX::ChoiceParam* _quality;
    OFX::DoubleParam* _chromatic;
    OFX::ChoiceParam* _caModeParam;
    OFX::DoubleParam* _edgeBlurParam;
    OFX::DoubleParam* _vignetteParam;
    OFX::DoubleParam* _haloStrength;
    OFX::DoubleParam* _haloThreshold;
    OFX::DoubleParam* _haloSpectral;
};

GenFisheyePlugin::GenFisheyePlugin(OfxImageEffectHandle p_Handle)
    : OFX::ImageEffect(p_Handle)
{
    _dstClip = fetchClip(kOfxImageEffectOutputClipName);
    _srcClip = fetchClip(kOfxImageEffectSimpleSourceClipName);
    _sourceLens     = fetchChoiceParam(kParamSourceLens);
    _customFov      = fetchDoubleParam(kParamCustomSourceFOV);
    _fovLink        = fetchBooleanParam(kParamFovLink);
    _outputFov      = fetchDoubleParam(kParamOutputFOV);
    _circleScale    = fetchDoubleParam(kParamCircleScale);
    _circleEdgeSoft = fetchDoubleParam(kParamCircleEdgeSoft);
    _edgeFill = fetchChoiceParam(kParamEdgeFill);
    _quality  = fetchChoiceParam(kParamQuality);
    _chromatic      = fetchDoubleParam(kParamChromaticAberration);
    _caModeParam    = fetchChoiceParam(kParamCAMode);
    _edgeBlurParam  = fetchDoubleParam(kParamEdgeBlur);
    _vignetteParam  = fetchDoubleParam(kParamVignette);
    _haloStrength   = fetchDoubleParam(kParamHaloStrength);
    _haloThreshold  = fetchDoubleParam(kParamHaloThreshold);
    _haloSpectral   = fetchDoubleParam(kParamHaloSpectral);

    bool linked0 = true;
    _fovLink->getValue(linked0);
    _outputFov->setEnabled(!linked0);
}

void GenFisheyePlugin::changedParam(const OFX::InstanceChangedArgs& p_Args, const std::string& p_ParamName) {
    if (p_ParamName == kParamFovLink) {
        bool linked = true;
        _fovLink->getValueAtTime(p_Args.time, linked);
        _outputFov->setEnabled(!linked);
    } else if (p_ParamName == kParamHomepage) {
#ifdef _WIN32
        ShellExecuteA(NULL, "open", kHomepageURL, NULL, NULL, SW_SHOWNORMAL);
#elif defined(__APPLE__)
        system("open \"" kHomepageURL "\"");
#endif
    }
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

    int lensIdx = 0, caMode = 1, edgeFill = 0, quality = 2;
    double customFov, outputFovSlider, cscale, cedge;
    double ca, edgeBlur, vignette;
    double haloStrength, haloThreshold, haloSpectral;
    _sourceLens->getValueAtTime(p_Args.time, lensIdx);
    _customFov->getValueAtTime(p_Args.time, customFov);
    _outputFov->getValueAtTime(p_Args.time, outputFovSlider);
    _circleScale->getValueAtTime(p_Args.time, cscale);
    _circleEdgeSoft->getValueAtTime(p_Args.time, cedge);
    _edgeFill->getValueAtTime(p_Args.time, edgeFill);
    _quality->getValueAtTime(p_Args.time, quality);
    _chromatic->getValueAtTime(p_Args.time, ca);
    _caModeParam->getValueAtTime(p_Args.time, caMode);
    _edgeBlurParam->getValueAtTime(p_Args.time, edgeBlur);
    _vignetteParam->getValueAtTime(p_Args.time, vignette);
    _haloStrength->getValueAtTime(p_Args.time, haloStrength);
    _haloThreshold->getValueAtTime(p_Args.time, haloThreshold);
    _haloSpectral->getValueAtTime(p_Args.time, haloSpectral);

    bool fovLink = true;
    _fovLink->getValueAtTime(p_Args.time, fovLink);
    float fovSource = presetFovDeg(lensIdx, (float)customFov);
    float fovOut = fovLink ? fovSource : (float)outputFovSlider;

    float par = (float)_srcClip->getPixelAspectRatio();
    if (par <= 0.0f) par = 1.0f;

    // Quality preset -> sampling kernel + supersampling.
    int samplingMode, superSample;
    switch (quality) {
        case 0: samplingMode = 0; superSample = 0; break; // Low:    Bilinear, off
        case 1: samplingMode = 1; superSample = 0; break; // Medium: Bicubic, off
        case 3: samplingMode = 2; superSample = 2; break; // Best:   Lanczos4, 4x
        default: samplingMode = 2; superSample = 1; break; // High:   Lanczos4, 2x
    }

    p_Proc.setParams(fovSource, fovOut, (float)cscale, (float)cedge,
                     edgeFill, 0.0f, samplingMode, superSample, par,
                     (float)ca, caMode, (float)edgeBlur, (float)vignette,
                     (float)haloStrength, (float)haloThreshold,
                     (float)haloSpectral);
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
    p_Desc.setPluginDescription(T(kPluginDescription, "把广角素材重投影成圆形鱼眼，并合成边缘外圈。"));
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
#ifdef __APPLE__
    p_Desc.setSupportsMetalRender(true);
#else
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

    // ---- Groups (Resolve renders GroupParam as collapsible sections; it
    //      ignores PageParam, so we use groups instead of pages) ----
    OFX::GroupParamDescriptor* lensGroup = p_Desc.defineGroupParam("Lens");
    lensGroup->setLabels(T("Lens", "镜头"), T("Lens", "镜头"), T("Lens", "镜头"));
    OFX::GroupParamDescriptor* fxGroup = p_Desc.defineGroupParam("FX");
    fxGroup->setLabels(T("FX", "特效"), T("FX", "特效"), T("FX", "特效"));
    // Defined after FX so it renders as the last PLUGIN group (right above the
    // host's Global Blend / Use Alpha section, which Resolve always appends).
    OFX::GroupParamDescriptor* aboutGroup = p_Desc.defineGroupParam("VisitEgotv");
    aboutGroup->setLabels(T("VISIT EGOTV", "访问EGOTV"), T("VISIT EGOTV", "访问EGOTV"), T("VISIT EGOTV", "访问EGOTV"));

    // ---- Group: Lens (projection + render quality) ----
    {
        OFX::ChoiceParamDescriptor* c = p_Desc.defineChoiceParam(kParamSourceLens);
        c->setLabels(T("Source Lens", "源镜头"), T("Source Lens", "源镜头"), T("Source Lens", "源镜头"));
        c->setHint(T("Diagonal field of view of the source footage. Used to reproject correctly.", "源素材的对角视场角，用于正确重投影。"));
        c->appendOption(T("Full-frame 10mm (130 deg)", "全画幅 10mm (130°)"));      // 0
        c->appendOption(T("Full-frame 12mm (122 deg)", "全画幅 12mm (122°)"));      // 1
        c->appendOption(T("iPhone Ultra Wide (120 deg)", "iPhone 超广角 (120°)"));    // 2
        c->appendOption(T("Full-frame 16mm (107 deg)", "全画幅 16mm (107°)"));      // 3
        c->appendOption(T("Full-frame 18mm (100 deg)", "全画幅 18mm (100°)"));      // 4
        c->appendOption(T("Full-frame 20mm (94 deg)", "全画幅 20mm (94°)"));       // 5
        c->appendOption(T("iPhone Main / FF 24mm (84 deg)", "iPhone 主摄 / 全画幅 24mm (84°)")); // 6
        c->appendOption(T("Full-frame 28mm (75 deg)", "全画幅 28mm (75°)"));       // 7
        c->appendOption(T("Custom", "自定义"));                          // 8
        c->setDefault(2);
        c->setParent(*lensGroup);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamCustomSourceFOV);
        p->setLabels(T("Custom Source FOV", "源FOV"), T("Custom Source FOV", "源FOV"), T("Custom Source FOV", "源FOV"));
        p->setHint(T("Diagonal FOV in degrees. Used only when Source Lens = Custom.", "对角视场角（度），仅当源镜头=自定义时生效。"));
        p->setDefault(120.0);
        p->setRange(60.0, 180.0);
        p->setDisplayRange(60.0, 180.0);
        p->setIncrement(1.0);
        p->setParent(*lensGroup);
    }
    {
        OFX::BooleanParamDescriptor* p = p_Desc.defineBooleanParam(kParamFovLink);
        p->setLabels(T("Link Output to Source FOV", "输出锁定源 FOV"), T("Link Output to Source FOV", "输出锁定源 FOV"), T("Link Output to Source FOV", "输出锁定源 FOV"));
        p->setHint(T("On: the circle shows exactly the source field of view (fills the circle, no synthetic ring). Off: set Output FOV independently to push toward a wider fisheye with a synthetic outer ring.", "开：圆形正好显示源视场（填满圆，无合成外圈）。关：独立设置输出 FOV，推向更广鱼眼并产生合成外圈。"));
        p->setDefault(true);
        p->setParent(*lensGroup);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamOutputFOV);
        p->setLabels(T("Output FOV", "输出 FOV"), T("Output FOV", "输出 FOV"), T("Output FOV", "输出 FOV"));
        p->setHint(T("Field of view the full circle represents (degrees). Lower = source fills more of the circle with less synthetic ring; 180 = full fisheye with a larger synthetic ring.", "整个圆代表的视场角（度）。越低源填充越多、合成环越少；180=满鱼眼+更大合成环。"));
        p->setDefault(150.0);
        p->setRange(60.0, 180.0);
        p->setDisplayRange(60.0, 180.0);
        p->setIncrement(1.0);
        p->setParent(*lensGroup);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamCircleScale);
        p->setLabels(T("Circle Scale", "球面缩放"), T("Circle Scale", "球面缩放"), T("Circle Scale", "球面缩放"));
        p->setHint(T("On-screen size of the fisheye circle (diameter as fraction of frame width). Screen size only; does not change the projection.", "屏幕上鱼眼圆的大小（直径占画面宽的比例）。仅屏幕尺寸，不改变投影。保持圆≥画框可把上下合成环裁到画外。"));
        p->setDefault(0.86);
        p->setRange(0.3, 1.5);
        p->setDisplayRange(0.3, 1.5);
        p->setIncrement(0.01);
        p->setParent(*lensGroup);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamCircleEdgeSoft);
        p->setLabels(T("Circle Edge Softness", "边缘软化"), T("Circle Edge Softness", "边缘软化"), T("Circle Edge Softness", "边缘软化"));
        p->setHint(T("Anti-aliasing width of the circle edge against the black surround.", "圆轮廓与黑色背景之间的抗锯齿宽度。"));
        p->setDefault(0.005);
        p->setRange(0.0, 0.05);
        p->setDisplayRange(0.0, 0.05);
        p->setIncrement(0.001);
        p->setParent(*lensGroup);
    }
    {
        OFX::ChoiceParamDescriptor* c = p_Desc.defineChoiceParam(kParamEdgeFill);
        c->setLabels(T("Edge Fill", "边缘填充"), T("Edge Fill", "边缘填充"), T("Edge Fill", "边缘填充"));
        c->setHint(T("How the synthetic outer ring is generated when Output FOV exceeds the source FOV. Mirror reflects the source edge inward; Edge Stretch smears the nearest edge pixel outward into radial streaks.", "输出 FOV 超过源 FOV 时如何生成合成外圈。镜像=反射源边缘向内；边缘拉伸=把最近的边缘像素向外拉成放射条纹。"));
        c->appendOption(T("Mirror", "镜像"));        // 0
        c->appendOption(T("Edge Stretch", "边缘拉伸"));  // 1
        c->setDefault(0);
        c->setParent(*lensGroup);
    }
    {
        OFX::ChoiceParamDescriptor* c = p_Desc.defineChoiceParam(kParamQuality);
        c->setLabels(T("Quality", "质量"), T("Quality", "质量"), T("Quality", "质量"));
        c->setHint(T("Render quality preset. Low=Bilinear; Medium=Bicubic; High=Lanczos4 + 2x; Best=Lanczos4 + 4x.", "渲染质量预设。低=双线性；中=双三次；高=Lanczos4+2x；最佳=Lanczos4+4x。"));
        c->appendOption(T("Low", "低"));     // 0  Bilinear, off
        c->appendOption(T("Medium", "中"));  // 1  Bicubic, off
        c->appendOption(T("High", "高"));    // 2  Lanczos4, 2x
        c->appendOption(T("Best", "最佳"));    // 3  Lanczos4, 4x
        c->setDefault(2);
        c->setParent(*lensGroup);
    }

    // ---- Group: FX (optical effects) ----
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamChromaticAberration);
        p->setLabels(T("Chromatic Aberration", "色散"), T("Chromatic Aberration", "色散"), T("Chromatic Aberration", "色散"));
        p->setHint(T("Lateral colour fringing, zero at centre and increasing toward the rim.", "横向色散色边，中心为零、球边最强。"));
        p->setDefault(0.15); p->setRange(0.0, 1.0); p->setDisplayRange(0.0, 1.0); p->setIncrement(0.01);
        p->setParent(*fxGroup);
    }
    {
        OFX::ChoiceParamDescriptor* c = p_Desc.defineChoiceParam(kParamCAMode);
        c->setLabels(T("CA Mode", "色散模式"), T("CA Mode", "色散模式"), T("CA Mode", "色散模式"));
        c->setHint(T("Chromatic aberration model. Simple = R/B split; Spectral = smooth rainbow.", "色散模型。简单=红/蓝分离；光谱=平滑 9 波长彩虹。"));
        c->appendOption(T("Simple", "简单"));   // 0
        c->appendOption(T("Spectral", "光谱")); // 1
        c->setDefault(1);
        c->setParent(*fxGroup);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamEdgeBlur);
        p->setLabels(T("Edge Blur", "边缘模糊"), T("Edge Blur", "边缘模糊"), T("Edge Blur", "边缘模糊"));
        p->setHint(T("Resolution falloff toward the rim (radial blur), zero at centre. Higher = softer rim.", "朝球边的分辨率衰减（无色，17-tap 高斯盘）。最大约短边 3%。"));
        p->setDefault(0.10); p->setRange(0.0, 3.0); p->setDisplayRange(0.0, 3.0); p->setIncrement(0.01);
        p->setParent(*fxGroup);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamVignette);
        p->setLabels(T("Vignette", "暗角"), T("Vignette", "暗角"), T("Vignette", "暗角"));
        p->setHint(T("Radial darkening toward the rim.", "朝球边的径向压暗。"));
        p->setDefault(0.20); p->setRange(0.0, 1.0); p->setDisplayRange(0.0, 1.0); p->setIncrement(0.01);
        p->setParent(*fxGroup);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamHaloStrength);
        p->setLabels(T("Halo Strength", "光晕强度"), T("Halo Strength", "光晕强度"), T("Halo Strength", "光晕强度"));
        p->setHint(T("Brightness of the spectral rim halo. 0 disables the halo passes.", "光谱球边光晕的亮度。0 关闭光晕。"));
        p->setDefault(0.5); p->setRange(0.0, 4.0); p->setDisplayRange(0.0, 4.0); p->setIncrement(0.01);
        p->setParent(*fxGroup);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamHaloThreshold);
        p->setLabels(T("Halo Threshold", "光晕阈值"), T("Halo Threshold", "光晕阈值"), T("Halo Threshold", "光晕阈值"));
        p->setHint(T("Brightness above which rim content blooms into the halo.", "高于此亮度的球边内容产生光晕。"));
        p->setDefault(0.75); p->setRange(0.0, 1.0); p->setDisplayRange(0.0, 1.0); p->setIncrement(0.01);
        p->setParent(*fxGroup);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamHaloSpectral);
        p->setLabels(T("Halo Spectral", "光晕色散"), T("Halo Spectral", "光晕色散"), T("Halo Spectral", "光晕色散"));
        p->setHint(T("Rainbow colour separation of the halo. 0 = white halo.", "光晕的彩虹色分离（0=白）。在模糊之后上色以保持可见。"));
        p->setDefault(0.5); p->setRange(0.0, 1.0); p->setDisplayRange(0.0, 1.0); p->setIncrement(0.01);
        p->setParent(*fxGroup);
    }
    {
        OFX::PushButtonParamDescriptor* b = p_Desc.definePushButtonParam(kParamHomepage);
        b->setLabels(T("Open Homepage", "打开主页"),
                     T("Open Homepage", "打开主页"),
                     T("Open Homepage", "打开主页"));
        b->setHint(T("Open the egotv homepage in your browser.",
                     "在浏览器中打开 egotv 主页。"));
        b->setParent(*aboutGroup);
    }
}

OFX::ImageEffect* GenFisheyeFactory::createInstance(OfxImageEffectHandle p_Handle, OFX::ContextEnum /*p_Context*/) {
    return new GenFisheyePlugin(p_Handle);
}

void OFX::Plugin::getPluginIDs(OFX::PluginFactoryArray& p_FactoryArray) {
    static GenFisheyeFactory genFisheyeFactory;
    p_FactoryArray.push_back(&genFisheyeFactory);
}
