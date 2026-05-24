#include <stdio.h>
#include <cmath>
#include <memory>
#include <vector>

#include "ofxsImageEffect.h"
#include "ofxsInteract.h"
#include "ofxsMultiThread.h"
#include "ofxsProcessing.h"
#include "ofxsLog.h"
#include "kernels/shared_math.h"

#include <CL/cl.h>
#include <cuda_runtime.h>

#define kPluginName        "Generative Fisheye"
#define kPluginGrouping    "DomeLens"
#define kPluginDescription "Reproject wide footage into a 180-degree circular fisheye, synthesising the peripheral ring (radial mirror + falloff)."
#define kPluginIdentifier  "com.vibecoding.domelens.genfisheye"
#define kPluginVersionMajor 2
#define kPluginVersionMinor 0

#define kParamSourceLens      "sourceLens"
#define kParamCustomSourceFOV "customSourceFov"
#define kParamOutputFOV       "outputFov"
#define kParamCircleScale     "circleScale"
#define kParamFovLink         "fovLink"
#define kParamCircleEdgeSoft  "circleEdgeSoftness"
#define kParamRingStyle       "ringStyle"
#define kParamRingFalloff     "ringFalloff"
#define kParamSamplingMode    "samplingMode"
#define kParamSuperSample     "superSample"
#define kParamChromaticAberration "chromaticAberration"
#define kParamEdgeSoftness    "edgeSoftness"
#define kParamVignette        "vignette"
#define kParamHaloStrength    "haloStrength"
#define kParamHaloThreshold   "haloThreshold"
#define kParamHaloSize        "haloSize"
#define kParamHaloSpectral    "haloSpectral"

// Preset diagonal FOV (degrees): 0 = iPhone Ultra Wide, 1 = iPhone Main, 2 = Custom.
static float presetFovDeg(int lensIdx, float customFov) {
    if (lensIdx == 0) return 120.0f;
    if (lensIdx == 1) return 84.0f;
    return customFov;
}

extern "C" void RunGenFisheyeKernel(
    void* p_Stream, int W, int H,
    float sourceFovDeg, float outputFovDeg, float circleScale,
    float circleEdgeSoftness, int ringStyle, float ringFalloff,
    int samplingMode, int superSample,
    float caAmount, float edgeSoft, float vignette,
    float par,
    const float* input, float* output);

extern "C" void RunGenFisheyeKernel_CL(
    void* p_CmdQ, int W, int H,
    float sourceFovDeg, float outputFovDeg, float circleScale,
    float circleEdgeSoftness, int ringStyle, float ringFalloff,
    int samplingMode, int superSample,
    float caAmount, float edgeSoft, float vignette,
    float par,
    const float* input, float* output);

// Halo multi-pass (CUDA)
extern "C" void RunGenFisheyeHaloExtract(
    void* p_Stream, int W, int H, float threshold, float spectral,
    float circleScale, float par, const float* base, float* halo_src);
extern "C" void RunGenFisheyeHaloBlurH(
    void* p_Stream, int W, int H, float radius, const float* in, float* out);
extern "C" void RunGenFisheyeHaloBlurVComposite(
    void* p_Stream, int W, int H, float radius, float strength,
    const float* halo_h, const float* base, float* out);

// Halo multi-pass (OpenCL)
extern "C" void RunGenFisheyeHaloExtract_CL(
    void* p_CmdQ, int W, int H, float threshold, float spectral,
    float circleScale, float par, const float* base, float* halo_src);
extern "C" void RunGenFisheyeHaloBlurH_CL(
    void* p_CmdQ, int W, int H, float radius, const float* in, float* out);
extern "C" void RunGenFisheyeHaloBlurVComposite_CL(
    void* p_CmdQ, int W, int H, float radius, float strength,
    const float* halo_h, const float* base, float* out);

////////////////////////////////////////////////////////////////////////////////
// Processor
////////////////////////////////////////////////////////////////////////////////

class GenFisheyeProcessor : public OFX::ImageProcessor {
public:
    explicit GenFisheyeProcessor(OFX::ImageEffect& p_Instance)
        : OFX::ImageProcessor(p_Instance), _srcImg(nullptr),
          _fov(120.f), _ofov(150.f), _cscale(0.86f), _cedge(0.005f),
          _falloff(0.5f), _par(1.f), _ringStyle(0), _samplingMode(2), _superSample(1),
          _ca(0.15f), _edgeSoft(0.10f), _vig(0.20f),
          _haloStr(0.5f), _haloThr(0.75f), _haloSize(0.3f), _haloSpec(0.5f) {}

    virtual void processImagesCUDA() override;
    virtual void processImagesOpenCL() override;
    virtual void multiThreadProcessImages(OfxRectI p_ProcWindow) override;

    void setSrcImg(OFX::Image* p_SrcImg) { _srcImg = p_SrcImg; }
    void setParams(float fov, float ofov, float cscale, float cedge,
                   int ringStyle, float falloff, int samplingMode, int superSample, float par,
                   float ca, float edgeSoft, float vignette,
                   float haloStrength, float haloThreshold, float haloSize, float haloSpectral) {
        _fov = fov; _ofov = ofov; _cscale = cscale; _cedge = cedge;
        _ringStyle = ringStyle; _falloff = falloff;
        _samplingMode = samplingMode; _superSample = superSample; _par = par;
        _ca = ca; _edgeSoft = edgeSoft; _vig = vignette;
        _haloStr = haloStrength; _haloThr = haloThreshold;
        _haloSize = haloSize; _haloSpec = haloSpectral;
    }

private:
    // CPU main pass over [win], writing straight-RGBA*A into `dstBuf` (W*H*4),
    // or into the destination image when dstBuf is null.
    void cpuMainPass(OfxRectI win, int W, int H, const float* src, float* dstBuf);
    void cpuHaloExtract(int W, int H, const float* base, float* halo_src);
    void cpuHaloBlurH(int W, int H, float radius, const float* in, float* out);
    void cpuHaloBlurVComposite(OfxRectI win, int W, int H, float radius,
                               const float* halo_h, const float* base);

    OFX::Image* _srcImg;
    float _fov, _ofov, _cscale, _cedge, _falloff, _par;
    int   _ringStyle, _samplingMode, _superSample;
    float _ca, _edgeSoft, _vig;
    float _haloStr, _haloThr, _haloSize, _haloSpec;
};

void GenFisheyeProcessor::processImagesCUDA() {
    OfxRectI bounds = _srcImg->getBounds();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;
    const size_t totalPixels = (size_t)W * (size_t)H;
    const float* in  = static_cast<const float*>(_srcImg->getPixelData());
    float*       out = static_cast<float*>(_dstImg->getPixelData());

    if (_haloStr <= 0.0f) {
        // Single-pass: main kernel straight into the destination (today's path).
        RunGenFisheyeKernel(_pCudaStream, W, H, _fov, _ofov, _cscale, _cedge,
                            _ringStyle, _falloff, _samplingMode, _superSample,
                            _ca, _edgeSoft, _vig, _par, in, out);
        return;
    }

    // Halo on: main -> base, extract -> halo_a, blurH -> halo_b, blurV+composite -> out.
    float* base   = nullptr;
    float* halo_a = nullptr;
    float* halo_b = nullptr;
    cudaMalloc((void**)&base,   totalPixels * 4 * sizeof(float));
    cudaMalloc((void**)&halo_a, totalPixels * 4 * sizeof(float));
    cudaMalloc((void**)&halo_b, totalPixels * 4 * sizeof(float));

    RunGenFisheyeKernel(_pCudaStream, W, H, _fov, _ofov, _cscale, _cedge,
                        _ringStyle, _falloff, _samplingMode, _superSample,
                        _ca, _edgeSoft, _vig, _par, in, base);

    const float radiusPx = _haloSize * 0.15f * fminf((float)W, (float)H);
    RunGenFisheyeHaloExtract(_pCudaStream, W, H, _haloThr, _haloSpec, _cscale, _par, base, halo_a);
    RunGenFisheyeHaloBlurH(_pCudaStream, W, H, radiusPx, halo_a, halo_b);
    RunGenFisheyeHaloBlurVComposite(_pCudaStream, W, H, radiusPx, _haloStr, halo_b, base, out);

    cudaFree(base);
    cudaFree(halo_a);
    cudaFree(halo_b);
}

void GenFisheyeProcessor::processImagesOpenCL() {
    OfxRectI bounds = _srcImg->getBounds();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;
    const size_t totalPixels = (size_t)W * (size_t)H;
    const float* in  = static_cast<const float*>(_srcImg->getPixelData());
    float*       out = static_cast<float*>(_dstImg->getPixelData());

    if (_haloStr <= 0.0f) {
        RunGenFisheyeKernel_CL(_pOpenCLCmdQ, W, H, _fov, _ofov, _cscale, _cedge,
                               _ringStyle, _falloff, _samplingMode, _superSample,
                               _ca, _edgeSoft, _vig, _par, in, out);
        return;
    }

    cl_command_queue cmdQ = static_cast<cl_command_queue>(_pOpenCLCmdQ);
    cl_context ctx = nullptr;
    clGetCommandQueueInfo(cmdQ, CL_QUEUE_CONTEXT, sizeof(ctx), &ctx, nullptr);

    cl_mem base   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalPixels * 4 * sizeof(float), nullptr, nullptr);
    cl_mem halo_a = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalPixels * 4 * sizeof(float), nullptr, nullptr);
    cl_mem halo_b = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalPixels * 4 * sizeof(float), nullptr, nullptr);

    RunGenFisheyeKernel_CL(_pOpenCLCmdQ, W, H, _fov, _ofov, _cscale, _cedge,
                           _ringStyle, _falloff, _samplingMode, _superSample,
                           _ca, _edgeSoft, _vig, _par, in, (float*)base);

    const float radiusPx = _haloSize * 0.15f * fminf((float)W, (float)H);
    RunGenFisheyeHaloExtract_CL(_pOpenCLCmdQ, W, H, _haloThr, _haloSpec, _cscale, _par, (float*)base, (float*)halo_a);
    RunGenFisheyeHaloBlurH_CL(_pOpenCLCmdQ, W, H, radiusPx, (float*)halo_a, (float*)halo_b);
    RunGenFisheyeHaloBlurVComposite_CL(_pOpenCLCmdQ, W, H, radiusPx, _haloStr, (float*)halo_b, (float*)base, out);

    clReleaseMemObject(base);
    clReleaseMemObject(halo_a);
    clReleaseMemObject(halo_b);
}

void GenFisheyeProcessor::multiThreadProcessImages(OfxRectI win) {
    OfxRectI bounds = _srcImg->getBounds();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;
    const float* src = static_cast<const float*>(_srcImg->getPixelData());

    if (_haloStr <= 0.0f) {
        // Single-pass: main kernel straight into the destination (today's path).
        cpuMainPass(win, W, H, src, nullptr);
        return;
    }

    // Halo on: compute the full main pass into base, then extract -> halo_a,
    // blurH -> halo_b, blurV+composite over `win` into the destination.
    // The main + extract + blurH passes need the full image; only the final
    // composite is windowed (one thread tile per call).
    std::vector<float> base((size_t)W * H * 4, 0.0f);
    std::vector<float> halo_a((size_t)W * H * 4, 0.0f);
    std::vector<float> halo_b((size_t)W * H * 4, 0.0f);

    OfxRectI fullWin = bounds;
    cpuMainPass(fullWin, W, H, src, base.data());

    const float radiusPx = _haloSize * 0.15f * fminf((float)W, (float)H);
    cpuHaloExtract(W, H, base.data(), halo_a.data());
    cpuHaloBlurH(W, H, radiusPx, halo_a.data(), halo_b.data());
    cpuHaloBlurVComposite(win, W, H, radiusPx, halo_b.data(), base.data());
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

    const float MAX_CA_NORM = 0.03f;
    const float MAX_SOFT_PX = 6.0f;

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
                        float caN   = fx_ramp(rho, _ca, MAX_CA_NORM);  // normalised radial offset
                        float softPx= fx_ramp(rho, _edgeSoft, MAX_SOFT_PX);
                        rr = sample_soft(src, W, H, u + caN*cosp, v + caN*sinp, halfW, halfH, 0, softPx, _samplingMode);
                        gg = sample_soft(src, W, H, u,            v,            halfW, halfH, 1, softPx, _samplingMode);
                        bb = sample_soft(src, W, H, u - caN*cosp, v - caN*sinp, halfW, halfH, 2, softPx, _samplingMode);
                    } else if (_ringStyle == 1) {
                        rr = gg = bb = 0.0f;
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

// Extract: rim-gated bright pixels, with per-channel radial spectral offset.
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
            float phi = atan2f(hy, hx);
            float cosp = cosf(phi), sinp = sinf(phi);
            float rim = halo_rim_mask(rho);
            int idx = (y * W + x) * 4;
            float luma = 0.299f*base[idx] + 0.587f*base[idx+1] + 0.114f*base[idx+2];
            float factor = halo_bright(luma, _haloThr) * rim;
            float specPx = fx_ramp(rho, _haloSpec, 8.0f);  // MAX_SPEC_PX
            float rC = sample_channel(base, W, H, ((float)x+0.5f) + specPx*cosp, ((float)y+0.5f) + specPx*sinp, 0, 0);
            float gC = base[idx+1];
            float bC = sample_channel(base, W, H, ((float)x+0.5f) - specPx*cosp, ((float)y+0.5f) - specPx*sinp, 2, 0);
            halo_src[idx+0] = rC * factor;
            halo_src[idx+1] = gC * factor;
            halo_src[idx+2] = bC * factor;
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
    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    for (int y = win.y1; y < win.y2; ++y) {
        if (_effect.abort()) break;
        float* dst = static_cast<float*>(_dstImg->getPixelAddress(win.x1, y));
        for (int x = win.x1; x < win.x2; ++x) {
            float sR=0,sG=0,sB=0,wsum=0;
            for (int j = -R; j <= R; ++j) {
                int yy = y + j; if (yy < 0 || yy >= H) continue;
                float w = gaussian_weight((float)j, sigma);
                int idx = (yy*W + x)*4;
                sR+=halo_h[idx]*w; sG+=halo_h[idx+1]*w; sB+=halo_h[idx+2]*w; wsum+=w;
            }
            float iw = (wsum>1e-6f)?1.0f/wsum:0.0f;
            float hR=sR*iw*_haloStr, hG=sG*iw*_haloStr, hB=sB*iw*_haloStr;
            float hLum = 0.299f*hR + 0.587f*hG + 0.114f*hB;
            int o=(y*W+x)*4;
            dst[0] = base[o+0] + hR;
            dst[1] = base[o+1] + hG;
            dst[2] = base[o+2] + hB;
            float ba = base[o+3];
            dst[3] = (hLum > ba) ? hLum : ba;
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
    OFX::ChoiceParam* _ringStyle;
    OFX::DoubleParam* _ringFalloff;
    OFX::ChoiceParam* _samplingMode;
    OFX::ChoiceParam* _superSample;
    OFX::DoubleParam* _chromatic;
    OFX::DoubleParam* _edgeSoftParam;
    OFX::DoubleParam* _vignetteParam;
    OFX::DoubleParam* _haloStrength;
    OFX::DoubleParam* _haloThreshold;
    OFX::DoubleParam* _haloSize;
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
    _ringStyle      = fetchChoiceParam(kParamRingStyle);
    _ringFalloff    = fetchDoubleParam(kParamRingFalloff);
    _samplingMode   = fetchChoiceParam(kParamSamplingMode);
    _superSample    = fetchChoiceParam(kParamSuperSample);
    _chromatic      = fetchDoubleParam(kParamChromaticAberration);
    _edgeSoftParam  = fetchDoubleParam(kParamEdgeSoftness);
    _vignetteParam  = fetchDoubleParam(kParamVignette);
    _haloStrength   = fetchDoubleParam(kParamHaloStrength);
    _haloThreshold  = fetchDoubleParam(kParamHaloThreshold);
    _haloSize       = fetchDoubleParam(kParamHaloSize);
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

    int lensIdx = 0, ringStyle = 0, samplingMode = 0, superSample = 0;
    double customFov, outputFovSlider, cscale, cedge, falloff;
    double ca, edgeSoft, vignette;
    double haloStrength, haloThreshold, haloSize, haloSpectral;
    _sourceLens->getValueAtTime(p_Args.time, lensIdx);
    _customFov->getValueAtTime(p_Args.time, customFov);
    _outputFov->getValueAtTime(p_Args.time, outputFovSlider);
    _circleScale->getValueAtTime(p_Args.time, cscale);
    _circleEdgeSoft->getValueAtTime(p_Args.time, cedge);
    _ringStyle->getValueAtTime(p_Args.time, ringStyle);
    _ringFalloff->getValueAtTime(p_Args.time, falloff);
    _samplingMode->getValueAtTime(p_Args.time, samplingMode);
    _superSample->getValueAtTime(p_Args.time, superSample);
    _chromatic->getValueAtTime(p_Args.time, ca);
    _edgeSoftParam->getValueAtTime(p_Args.time, edgeSoft);
    _vignetteParam->getValueAtTime(p_Args.time, vignette);
    _haloStrength->getValueAtTime(p_Args.time, haloStrength);
    _haloThreshold->getValueAtTime(p_Args.time, haloThreshold);
    _haloSize->getValueAtTime(p_Args.time, haloSize);
    _haloSpectral->getValueAtTime(p_Args.time, haloSpectral);

    bool fovLink = true;
    _fovLink->getValueAtTime(p_Args.time, fovLink);
    float fovSource = presetFovDeg(lensIdx, (float)customFov);
    float fovOut = fovLink ? fovSource : (float)outputFovSlider;

    float par = (float)_srcClip->getPixelAspectRatio();
    if (par <= 0.0f) par = 1.0f;

    p_Proc.setParams(fovSource, fovOut, (float)cscale, (float)cedge,
                     ringStyle, (float)falloff, samplingMode, superSample, par,
                     (float)ca, (float)edgeSoft, (float)vignette,
                     (float)haloStrength, (float)haloThreshold,
                     (float)haloSize, (float)haloSpectral);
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
    p_Desc.setPluginDescription(kPluginDescription);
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
#ifndef __APPLE__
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

    // ---- Page: Lens ----
    OFX::PageParamDescriptor* lensPage = p_Desc.definePageParam("Lens");
    {
        OFX::ChoiceParamDescriptor* c = p_Desc.defineChoiceParam(kParamSourceLens);
        c->setLabels("Source Lens", "Source Lens", "Source Lens");
        c->setHint("Diagonal field of view of the source footage. Used to reproject correctly.");
        c->appendOption("iPhone Ultra Wide (120 deg)"); // 0
        c->appendOption("iPhone Main (84 deg)");        // 1
        c->appendOption("Custom");                      // 2
        c->setDefault(0);
        lensPage->addChild(*c);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamCustomSourceFOV);
        p->setLabels("Custom Source FOV", "Custom Source FOV", "Custom Source FOV");
        p->setHint("Diagonal FOV in degrees. Used only when Source Lens = Custom.");
        p->setDefault(120.0);
        p->setRange(60.0, 180.0);
        p->setDisplayRange(60.0, 180.0);
        p->setIncrement(1.0);
        lensPage->addChild(*p);
    }
    {
        OFX::BooleanParamDescriptor* p = p_Desc.defineBooleanParam(kParamFovLink);
        p->setLabels("Link Output to Source FOV", "Link Output to Source FOV", "Link Output to Source FOV");
        p->setHint("On: the circle shows exactly the source field of view (fills the circle, no synthetic ring). Off: set Output FOV independently to push toward a wider fisheye with a synthetic outer ring.");
        p->setDefault(true);
        lensPage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamOutputFOV);
        p->setLabels("Output FOV", "Output FOV", "Output FOV");
        p->setHint("Field of view the full circle represents (degrees). Lower = source fills more of the circle with less synthetic ring; 180 = full fisheye with a larger synthetic ring.");
        p->setDefault(150.0);
        p->setRange(60.0, 180.0);
        p->setDisplayRange(60.0, 180.0);
        p->setIncrement(1.0);
        lensPage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamCircleScale);
        p->setLabels("Circle Scale", "Circle Scale", "Circle Scale");
        p->setHint("On-screen size of the fisheye circle (diameter as fraction of frame width). Screen size only; does not change the projection.");
        p->setDefault(0.86);
        p->setRange(0.3, 1.5);
        p->setDisplayRange(0.3, 1.5);
        p->setIncrement(0.01);
        lensPage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamCircleEdgeSoft);
        p->setLabels("Circle Edge Softness", "Circle Edge Softness", "Circle Edge Softness");
        p->setHint("Anti-aliasing width of the circle edge against the black surround.");
        p->setDefault(0.005);
        p->setRange(0.0, 0.05);
        p->setDisplayRange(0.0, 0.05);
        p->setIncrement(0.001);
        lensPage->addChild(*p);
    }

    // ---- Page: Ring ----
    OFX::PageParamDescriptor* ringPage = p_Desc.definePageParam("Ring");
    {
        OFX::ChoiceParamDescriptor* c = p_Desc.defineChoiceParam(kParamRingStyle);
        c->setLabels("Ring Style", "Ring Style", "Ring Style");
        c->setHint("How the synthesised peripheral ring is filled.");
        c->appendOption("Mirror"); // 0
        c->appendOption("Black");  // 1
        c->setDefault(0);
        ringPage->addChild(*c);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamRingFalloff);
        p->setLabels("Ring Falloff", "Ring Falloff", "Ring Falloff");
        p->setHint("Darken + soften of the synthetic ring toward the circle rim. 0 = mirror to rim, 1 = quick fade to black.");
        p->setDefault(0.5);
        p->setRange(0.0, 1.0);
        p->setDisplayRange(0.0, 1.0);
        p->setIncrement(0.01);
        ringPage->addChild(*p);
    }

    // ---- Page: Quality ----
    OFX::PageParamDescriptor* qualityPage = p_Desc.definePageParam("Quality");
    {
        OFX::ChoiceParamDescriptor* c = p_Desc.defineChoiceParam(kParamSamplingMode);
        c->setLabels("Sampling Mode", "Sampling Mode", "Sampling Mode");
        c->setHint("Pixel resampling kernel. Lanczos4 is sharpest, bilinear is fastest.");
        c->appendOption("Bilinear"); // 0
        c->appendOption("Bicubic");  // 1
        c->appendOption("Lanczos4"); // 2
        c->setDefault(2);
        qualityPage->addChild(*c);
    }
    {
        OFX::ChoiceParamDescriptor* c = p_Desc.defineChoiceParam(kParamSuperSample);
        c->setLabels("Supersampling", "Supersampling", "Supersampling");
        c->setHint("Anti-aliasing via stochastic super-sampling.");
        c->appendOption("Off"); // 0
        c->appendOption("2x");  // 1
        c->appendOption("4x");  // 2
        c->setDefault(1);       // 2x
        qualityPage->addChild(*c);
    }

    // ---- Page: Optics ----
    OFX::PageParamDescriptor* opticsPage = p_Desc.definePageParam("Optics");
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamChromaticAberration);
        p->setLabels("Chromatic Aberration", "Chromatic Aberration", "Chromatic Aberration");
        p->setHint("Lateral colour fringing, zero at centre and increasing toward the rim.");
        p->setDefault(0.15); p->setRange(0.0, 1.0); p->setDisplayRange(0.0, 1.0); p->setIncrement(0.01);
        opticsPage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamEdgeSoftness);
        p->setLabels("Edge Softness", "Edge Softness", "Edge Softness");
        p->setHint("Resolution falloff toward the rim (subtle blur), zero at centre.");
        p->setDefault(0.10); p->setRange(0.0, 1.0); p->setDisplayRange(0.0, 1.0); p->setIncrement(0.01);
        opticsPage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamVignette);
        p->setLabels("Vignette", "Vignette", "Vignette");
        p->setHint("Radial darkening toward the rim.");
        p->setDefault(0.20); p->setRange(0.0, 1.0); p->setDisplayRange(0.0, 1.0); p->setIncrement(0.01);
        opticsPage->addChild(*p);
    }

    // ---- Page: Halo ----
    OFX::PageParamDescriptor* haloPage = p_Desc.definePageParam("Halo");
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamHaloStrength);
        p->setLabels("Halo Strength", "Halo Strength", "Halo Strength");
        p->setHint("Brightness of the spectral rim halo. 0 disables the halo passes.");
        p->setDefault(0.5); p->setRange(0.0, 2.0); p->setDisplayRange(0.0, 2.0); p->setIncrement(0.01);
        haloPage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamHaloThreshold);
        p->setLabels("Halo Threshold", "Halo Threshold", "Halo Threshold");
        p->setHint("Brightness above which rim content blooms into the halo.");
        p->setDefault(0.75); p->setRange(0.0, 1.0); p->setDisplayRange(0.0, 1.0); p->setIncrement(0.01);
        haloPage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamHaloSize);
        p->setLabels("Halo Size", "Halo Size", "Halo Size");
        p->setHint("Halo blur radius (resolution-independent).");
        p->setDefault(0.3); p->setRange(0.0, 1.0); p->setDisplayRange(0.0, 1.0); p->setIncrement(0.01);
        haloPage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamHaloSpectral);
        p->setLabels("Halo Spectral", "Halo Spectral", "Halo Spectral");
        p->setHint("Rainbow colour separation of the halo. 0 = white halo.");
        p->setDefault(0.5); p->setRange(0.0, 1.0); p->setDisplayRange(0.0, 1.0); p->setIncrement(0.01);
        haloPage->addChild(*p);
    }
}

OFX::ImageEffect* GenFisheyeFactory::createInstance(OfxImageEffectHandle p_Handle, OFX::ContextEnum /*p_Context*/) {
    return new GenFisheyePlugin(p_Handle);
}

void OFX::Plugin::getPluginIDs(OFX::PluginFactoryArray& p_FactoryArray) {
    static GenFisheyeFactory genFisheyeFactory;
    p_FactoryArray.push_back(&genFisheyeFactory);
}
