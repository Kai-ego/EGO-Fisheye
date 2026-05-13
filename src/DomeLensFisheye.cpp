#include "DomeLensFisheye.h"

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

// CUDA backend
extern "C" void RunDomeLensFisheyeMainKernel(
    void* p_Stream, int W, int H,
    float fov, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur, float edgeHighlight, float bloomThreshold,
    int samplingMode, int superSample,
    const float* input, float* output, float* highlight_out);

extern "C" void RunDomeLensFisheyeBloomHKernel(
    void* p_Stream, int W, int H, float radius,
    const float* highlight_in, float* h_out);

extern "C" void RunDomeLensFisheyeBloomVKernel(
    void* p_Stream, int W, int H, float radius,
    const float* bloom_h_in, const float* main_in, float* bloomed_out);

// OpenCL backend
extern "C" void RunDomeLensFisheyeMainKernel_CL(
    void* p_CmdQ, int W, int H,
    float fov, float vrad,
    float ew, float es, float er, float ed,
    float edgeBlur, float edgeHighlight, float bloomThreshold,
    int samplingMode, int superSample,
    const float* input, float* output, float* highlight_out);

extern "C" void RunDomeLensFisheyeBloomHKernel_CL(
    void* p_CmdQ, int W, int H, float radius,
    const float* highlight_in, float* h_out);

extern "C" void RunDomeLensFisheyeBloomVKernel_CL(
    void* p_CmdQ, int W, int H, float radius,
    const float* bloom_h_in, const float* main_in, float* bloomed_out);

// Spread kernels (CUDA)
extern "C" void RunDomeLensFisheyeSpreadHKernel(
    void* p_Stream, int W, int H, float radius,
    const float* bloomed_in, float* spread_h_out);

extern "C" void RunDomeLensFisheyeSpreadVKernel(
    void* p_Stream, int W, int H, float radius, float vrad, float edgeSpread,
    const float* spread_h_in, const float* bloomed_in, float* dst_out);

// Spread kernels (OpenCL)
extern "C" void RunDomeLensFisheyeSpreadHKernel_CL(
    void* p_CmdQ, int W, int H, float radius,
    const float* bloomed_in, float* spread_h_out);

extern "C" void RunDomeLensFisheyeSpreadVKernel_CL(
    void* p_CmdQ, int W, int H, float radius, float vrad, float edgeSpread,
    const float* spread_h_in, const float* bloomed_in, float* dst_out);

#define kPluginName        "Dome Lens - Fisheye"
#define kPluginGrouping    "DomeLens"
#define kPluginDescription "Fisheye lens distortion with edge refraction, spectral chromatic aberration, and Lanczos4 sampling."
#define kPluginIdentifier  "com.vibecoding.domelens.fisheye"
#define kPluginVersionMajor 1
#define kPluginVersionMinor 1

#define kSupportsTiles false
#define kSupportsMultiResolution false
#define kSupportsMultipleClipPARs false

// Parameter IDs (stable, used by Resolve to identify keyframes/automation)
#define kParamFov            "fov"
#define kParamViewRadius     "viewRadius"
#define kParamEdgeWidth      "edgeWidth"
#define kParamEdgeSoftness   "edgeSoftness"
#define kParamEdgeRefraction "edgeRefraction"
#define kParamEdgeDispersion "edgeDispersion"
#define kParamEdgeBlur        "edgeBlur"
#define kParamEdgeSpread      "edgeSpread"
#define kParamSpreadRadius    "spreadRadius"
#define kParamEdgeHighlight   "edgeHighlight"
#define kParamBloomThreshold  "bloomThreshold"
#define kParamSamplingMode   "samplingMode"
#define kParamSuperSample    "superSample"

////////////////////////////////////////////////////////////////////////////////

class DomeLensFisheyeProcessor : public OFX::ImageProcessor
{
public:
    explicit DomeLensFisheyeProcessor(OFX::ImageEffect& p_Instance);

    virtual void processImagesCUDA() override;
    virtual void processImagesOpenCL() override;
    virtual void multiThreadProcessImages(OfxRectI p_ProcWindow) override;

    void setSrcImg(OFX::Image* p_SrcImg);
    void setParams(float fov, float viewRadius,
                   float edgeWidth, float edgeSoft, float edgeRefr, float edgeDisp,
                   float edgeBlur, float edgeSpread, float spreadRadius,
                   float edgeHighlight, float bloomThreshold,
                   int samplingMode, int superSample);

private:
    OFX::Image* _srcImg;
    float _fov, _vrad;
    float _ew, _es, _er, _ed;
    float _eblur, _espread, _sradius, _ehl, _bthresh;
    int   _samplingMode, _superSample;

    void cpuMainPass(OfxRectI win, int W, int H, float s1, float s2,
                     const float* src, float* hl_out, bool write_main, float* main_out = nullptr);
    void cpuBloomH(int W, int H, float radius, const float* hl_in, float* h_out);
    void cpuBloomVComposite(OfxRectI win, int W, int H, float radius,
                            const float* bloom_h_in, const float* main_in);
    void cpuSpreadH(int W, int H, float radius, const float* bloomed_in, float* spread_h_out);
    void cpuSpreadVComposite(OfxRectI win, int W, int H, float radius, float vrad,
                             const float* spread_h_in, const float* bloomed_in);
};

DomeLensFisheyeProcessor::DomeLensFisheyeProcessor(OFX::ImageEffect& p_Instance)
    : OFX::ImageProcessor(p_Instance), _srcImg(nullptr),
      _fov(170.f), _vrad(0.85f),
      _ew(0.05f), _es(0.02f), _er(0.3f), _ed(1.f),
      _eblur(0.3f), _espread(0.0f), _sradius(15.f), _ehl(0.3f), _bthresh(0.7f),
      _samplingMode(2), _superSample(0)
{}

void DomeLensFisheyeProcessor::setSrcImg(OFX::Image* p_SrcImg) { _srcImg = p_SrcImg; }

void DomeLensFisheyeProcessor::setParams(float fov, float viewRadius,
                                         float edgeWidth, float edgeSoft, float edgeRefr, float edgeDisp,
                                         float edgeBlur, float edgeSpread, float spreadRadius,
                                         float edgeHighlight, float bloomThreshold,
                                         int samplingMode, int superSample)
{
    _fov = fov; _vrad = viewRadius;
    _ew = edgeWidth; _es = edgeSoft; _er = edgeRefr; _ed = edgeDisp;
    _eblur = edgeBlur; _espread = edgeSpread; _sradius = spreadRadius;
    _ehl = edgeHighlight; _bthresh = bloomThreshold;
    _samplingMode = samplingMode; _superSample = superSample;
}

////////////////////////////////////////////////////////////////////////////////

void DomeLensFisheyeProcessor::processImagesCUDA()
{
    OfxRectI bounds = _srcImg->getBounds();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;
    const size_t totalPixels = (size_t)W * (size_t)H;

    const float* in  = static_cast<const float*>(_srcImg->getPixelData());
    float*       out = static_cast<float*>(_dstImg->getPixelData());

    bool needSpread = (_espread > 0.0f && _sradius > 0.0f);
    bool needBloom  = (_ehl > 0.0f);

    if (!needBloom && !needSpread) {
        float* hl_dummy = nullptr;
        cudaMalloc((void**)&hl_dummy, totalPixels * sizeof(float));
        RunDomeLensFisheyeMainKernel(
            _pCudaStream, W, H,
            _fov, _vrad, _ew, _es, _er, _ed,
            _eblur, _ehl, _bthresh,
            _samplingMode, _superSample,
            in, out, hl_dummy);
        cudaFree(hl_dummy);
        return;
    }

    // Allocate buffers needed in any non-A case.
    float* main_buf = nullptr;
    float* hl_buf   = nullptr;
    cudaMalloc((void**)&main_buf, totalPixels * 4 * sizeof(float));
    cudaMalloc((void**)&hl_buf,   totalPixels     * sizeof(float));

    RunDomeLensFisheyeMainKernel(
        _pCudaStream, W, H,
        _fov, _vrad, _ew, _es, _er, _ed,
        _eblur, _ehl, _bthresh,
        _samplingMode, _superSample,
        in, main_buf, hl_buf);

    float* bloom_h_buf = nullptr;   // alloc only if needBloom
    float* bloomed_buf = nullptr;   // alloc only if needBloom && needSpread
    float* spread_input = main_buf; // default for case D (no bloom)

    if (needBloom) {
        float bloomRadius = _ehl * 15.0f;
        if (bloomRadius < 4.0f) bloomRadius = 4.0f;
        if (bloomRadius > 30.0f) bloomRadius = 30.0f;

        cudaMalloc((void**)&bloom_h_buf, totalPixels * sizeof(float));
        RunDomeLensFisheyeBloomHKernel(_pCudaStream, W, H, bloomRadius, hl_buf, bloom_h_buf);

        if (!needSpread) {
            // Case B: bloom V composites directly into dst.
            RunDomeLensFisheyeBloomVKernel(_pCudaStream, W, H, bloomRadius, bloom_h_buf, main_buf, out);
        } else {
            // Case C: bloom V composites into bloomed_buf, then spread reads it.
            cudaMalloc((void**)&bloomed_buf, totalPixels * 4 * sizeof(float));
            RunDomeLensFisheyeBloomVKernel(_pCudaStream, W, H, bloomRadius, bloom_h_buf, main_buf, bloomed_buf);
            spread_input = bloomed_buf;
        }
    }

    if (needSpread) {
        // Cases C + D: run spread on spread_input.
        float* spread_h_buf = nullptr;
        cudaMalloc((void**)&spread_h_buf, totalPixels * 4 * sizeof(float));
        RunDomeLensFisheyeSpreadHKernel(_pCudaStream, W, H, _sradius, spread_input, spread_h_buf);
        RunDomeLensFisheyeSpreadVKernel(_pCudaStream, W, H, _sradius, _vrad, _espread,
                                         spread_h_buf, spread_input, out);
        cudaFree(spread_h_buf);
    }

    cudaFree(main_buf);
    cudaFree(hl_buf);
    if (bloom_h_buf) cudaFree(bloom_h_buf);
    if (bloomed_buf) cudaFree(bloomed_buf);
}

void DomeLensFisheyeProcessor::processImagesOpenCL()
{
    OfxRectI bounds = _srcImg->getBounds();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;
    const size_t totalPixels = (size_t)W * (size_t)H;

    const float* in  = static_cast<const float*>(_srcImg->getPixelData());
    float*       out = static_cast<float*>(_dstImg->getPixelData());

    cl_command_queue cmdQ = static_cast<cl_command_queue>(_pOpenCLCmdQ);
    cl_context ctx = nullptr;
    clGetCommandQueueInfo(cmdQ, CL_QUEUE_CONTEXT, sizeof(ctx), &ctx, nullptr);

    bool needSpread = (_espread > 0.0f && _sradius > 0.0f);
    bool needBloom  = (_ehl > 0.0f);

    if (!needBloom && !needSpread) {
        cl_mem hl_dummy = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalPixels * sizeof(float), nullptr, nullptr);
        RunDomeLensFisheyeMainKernel_CL(
            _pOpenCLCmdQ, W, H,
            _fov, _vrad, _ew, _es, _er, _ed,
            _eblur, _ehl, _bthresh,
            _samplingMode, _superSample,
            in, out, (float*)hl_dummy);
        clReleaseMemObject(hl_dummy);
        return;
    }

    cl_mem main_buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalPixels * 4 * sizeof(float), nullptr, nullptr);
    cl_mem hl_buf   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalPixels     * sizeof(float), nullptr, nullptr);

    RunDomeLensFisheyeMainKernel_CL(
        _pOpenCLCmdQ, W, H,
        _fov, _vrad, _ew, _es, _er, _ed,
        _eblur, _ehl, _bthresh,
        _samplingMode, _superSample,
        in, (float*)main_buf, (float*)hl_buf);

    cl_mem bloom_h_buf = nullptr;
    cl_mem bloomed_buf = nullptr;
    cl_mem spread_input = main_buf;  // default for case D

    if (needBloom) {
        float bloomRadius = _ehl * 15.0f;
        if (bloomRadius < 4.0f) bloomRadius = 4.0f;
        if (bloomRadius > 30.0f) bloomRadius = 30.0f;

        bloom_h_buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalPixels * sizeof(float), nullptr, nullptr);
        RunDomeLensFisheyeBloomHKernel_CL(_pOpenCLCmdQ, W, H, bloomRadius, (float*)hl_buf, (float*)bloom_h_buf);

        if (!needSpread) {
            // Case B: bloom V composites directly into dst.
            RunDomeLensFisheyeBloomVKernel_CL(_pOpenCLCmdQ, W, H, bloomRadius, (float*)bloom_h_buf, (float*)main_buf, out);
        } else {
            // Case C: bloom V composites into bloomed_buf, then spread reads it.
            bloomed_buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalPixels * 4 * sizeof(float), nullptr, nullptr);
            RunDomeLensFisheyeBloomVKernel_CL(_pOpenCLCmdQ, W, H, bloomRadius, (float*)bloom_h_buf, (float*)main_buf, (float*)bloomed_buf);
            spread_input = bloomed_buf;
        }
    }

    if (needSpread) {
        // Cases C + D: run spread on spread_input.
        cl_mem spread_h_buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalPixels * 4 * sizeof(float), nullptr, nullptr);
        RunDomeLensFisheyeSpreadHKernel_CL(_pOpenCLCmdQ, W, H, _sradius, (float*)spread_input, (float*)spread_h_buf);
        RunDomeLensFisheyeSpreadVKernel_CL(_pOpenCLCmdQ, W, H, _sradius, _vrad, _espread,
                                            (float*)spread_h_buf, (float*)spread_input, out);
        clReleaseMemObject(spread_h_buf);
    }

    clReleaseMemObject(main_buf);
    clReleaseMemObject(hl_buf);
    if (bloom_h_buf) clReleaseMemObject(bloom_h_buf);
    if (bloomed_buf) clReleaseMemObject(bloomed_buf);
}

void DomeLensFisheyeProcessor::multiThreadProcessImages(OfxRectI p_ProcWindow)
{
    OfxRectI bounds = _srcImg->getBounds();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;
    const float s1 = fmaxf((float)W / (float)H, 1.0f);
    const float s2 = fmaxf((float)H / (float)W, 1.0f);

    const float* src = static_cast<const float*>(_srcImg->getPixelData());

    bool needSpread = (_espread > 0.0f && _sradius > 0.0f);
    bool needBloom  = (_ehl > 0.0f);

    if (!needBloom && !needSpread) {
        cpuMainPass(p_ProcWindow, W, H, s1, s2, src, nullptr, false);
        return;
    }

    // Allocate main_buf and hl_buf (hl_buf only used if needBloom; allocate anyway for cpuMainPass signature).
    std::vector<float> main_buf((size_t)W * H * 4, 0.0f);
    std::vector<float> hl_buf((size_t)W * H, 0.0f);

    OfxRectI fullWin = bounds;
    cpuMainPass(fullWin, W, H, s1, s2, src, hl_buf.data(), true, main_buf.data());

    std::vector<float> bloom_h_buf;     // allocated only if needBloom
    std::vector<float> bloomed_buf;     // allocated only if needBloom && needSpread
    const float* spread_input = main_buf.data();  // default for case D

    if (needBloom) {
        float bloomRadius = _ehl * 15.0f;
        if (bloomRadius < 4.0f) bloomRadius = 4.0f;
        if (bloomRadius > 30.0f) bloomRadius = 30.0f;

        bloom_h_buf.assign((size_t)W * H, 0.0f);
        cpuBloomH(W, H, bloomRadius, hl_buf.data(), bloom_h_buf.data());

        if (!needSpread) {
            // Case B: bloom V composites into dst.
            cpuBloomVComposite(p_ProcWindow, W, H, bloomRadius, bloom_h_buf.data(), main_buf.data());
            return;
        }

        // Case C: bloom V composites into bloomed_buf for spread to read.
        bloomed_buf.assign((size_t)W * H * 4, 0.0f);
        int Rk = (int)ceilf(bloomRadius);
        float sigma = bloomRadius / 3.0f;
        for (int y = 0; y < H; ++y) {
            if (_effect.abort()) break;
            for (int x = 0; x < W; ++x) {
                float sum = 0.0f, wsum = 0.0f;
                for (int j = -Rk; j <= Rk; ++j) {
                    int yy = y + j;
                    if (yy < 0 || yy >= H) continue;
                    float w = gaussian_weight((float)j, sigma);
                    sum  += bloom_h_buf[(size_t)yy * W + x] * w;
                    wsum += w;
                }
                float bloom_v = (wsum > 1e-6f) ? sum / wsum : 0.0f;
                size_t idx = ((size_t)y * W + x) * 4;
                bloomed_buf[idx + 0] = main_buf[idx + 0] + bloom_v;
                bloomed_buf[idx + 1] = main_buf[idx + 1] + bloom_v;
                bloomed_buf[idx + 2] = main_buf[idx + 2] + bloom_v;
                bloomed_buf[idx + 3] = main_buf[idx + 3];
            }
        }
        spread_input = bloomed_buf.data();
    }

    // Case C or D: spread.
    std::vector<float> spread_h_buf((size_t)W * H * 4, 0.0f);
    cpuSpreadH(W, H, _sradius, spread_input, spread_h_buf.data());
    cpuSpreadVComposite(p_ProcWindow, W, H, _sradius, _vrad, spread_h_buf.data(), spread_input);
}

void DomeLensFisheyeProcessor::cpuMainPass(OfxRectI win, int W, int H, float s1, float s2,
                                           const float* src, float* hl_out, bool write_main, float* main_out)
{
    const int jitterN = (_superSample == 0) ? 1 : (_superSample == 1 ? 2 : 4);
    const float jStep = 1.0f / (float)jitterN;
    const float jHalf = jStep * 0.5f;

    for (int y = win.y1; y < win.y2; ++y) {
        if (_effect.abort()) break;

        float* dstRow = (write_main) ? (main_out + (size_t)y * W * 4 + (size_t)win.x1 * 4)
                                     : static_cast<float*>(_dstImg->getPixelAddress(win.x1, y));

        for (int x = win.x1; x < win.x2; ++x) {
            float R = 0, G = 0, B = 0, A = 0;
            int samples = 0;

            // Pixel-centre radial for highlight extraction (independent of jitter to match GPU).
            float u_center = ((float)x + 0.5f) / (float)W;
            float v_center = ((float)y + 0.5f) / (float)H;
            float radial_center = compute_radial(u_center, v_center, s1, s2, _vrad);

            for (int jy = 0; jy < jitterN; ++jy) {
                float subY = (float)y + jHalf + (float)jy * jStep;
                float v = subY / (float)H;

                for (int jx = 0; jx < jitterN; ++jx) {
                    float subX = (float)x + jHalf + (float)jx * jStep;
                    float u = subX / (float)W;

                    float radial = compute_radial(u, v, s1, s2, _vrad);
                    float theta  = compute_theta(u, v);

                    float projR = fisheye_project(radial, _fov);
                    float bandT = compute_band_gate(radial, _ew);
                    float refrR = projR + bandT * _er * 0.05f;

                    float rOff = -bandT * _ed * 0.01f;
                    float bOff = +bandT * _ed * 0.01f;

                    float cosT = cosf(theta), sinT = sinf(theta);
                    float sxR = (0.5f + (refrR + rOff) * 0.495f * cosT / (2.0f * s1)) * (float)W;
                    float syR = (0.5f + (refrR + rOff) * 0.495f * sinT / (2.0f * s2)) * (float)H;
                    float sxG = (0.5f + refrR          * 0.495f * cosT / (2.0f * s1)) * (float)W;
                    float syG = (0.5f + refrR          * 0.495f * sinT / (2.0f * s2)) * (float)H;
                    float sxB = (0.5f + (refrR + bOff) * 0.495f * cosT / (2.0f * s1)) * (float)W;
                    float syB = (0.5f + (refrR + bOff) * 0.495f * sinT / (2.0f * s2)) * (float)H;

                    float r = sample_channel(src, W, H, sxR, syR, 0, _samplingMode);
                    float g = sample_channel(src, W, H, sxG, syG, 1, _samplingMode);
                    float b = sample_channel(src, W, H, sxB, syB, 2, _samplingMode);

                    if (bandT > 0.0f && _eblur > 0.0f) {
                        float dx = _eblur * bandT * 2.0f;
                        float rSum = 0.f, gSum = 0.f, bSum = 0.f;
                        for (int oy = -1; oy <= 1; ++oy) {
                            float ofy = (float)oy * dx;
                            for (int ox = -1; ox <= 1; ++ox) {
                                float ofx = (float)ox * dx;
                                rSum += sample_channel(src, W, H, sxR + ofx, syR + ofy, 0, _samplingMode);
                                gSum += sample_channel(src, W, H, sxG + ofx, syG + ofy, 1, _samplingMode);
                                bSum += sample_channel(src, W, H, sxB + ofx, syB + ofy, 2, _samplingMode);
                            }
                        }
                        float invCount = 1.0f / 9.0f;
                        r = r * (1.0f - bandT) + rSum * invCount * bandT;
                        g = g * (1.0f - bandT) + gSum * invCount * bandT;
                        b = b * (1.0f - bandT) + bSum * invCount * bandT;
                    }

                    float a = soft_alpha(radial, _es);
                    R += r; G += g; B += b; A += a;
                    ++samples;
                }
            }

            float inv = (samples > 0) ? 1.0f / (float)samples : 0.0f;
            R *= inv; G *= inv; B *= inv; A *= inv;

            // Pre-mult RGBA output
            dstRow[0] = R * A;
            dstRow[1] = G * A;
            dstRow[2] = B * A;
            dstRow[3] = A;
            dstRow += 4;

            // Highlight extraction (only if requested)
            // luma *= A so outside-sphere pixels (A=0) contribute zero highlight — matches
            // Fusion v1.13 where Glow's input is the EdgeFX premultiplied RGBA buffer.
            if (hl_out != nullptr) {
                float luma = (0.299f * R + 0.587f * G + 0.114f * B) * A;
                float soft = bloom_threshold_softknee(luma, _bthresh, 0.5f);
                float edgeMask = compute_band_gate(radial_center, _ew);
                float hl = soft * edgeMask * edgeMask * _ehl;
                hl_out[(size_t)y * W + x] = hl;
            }
        }
    }
}

void DomeLensFisheyeProcessor::cpuBloomH(int W, int H, float radius, const float* hl_in, float* h_out)
{
    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    for (int y = 0; y < H; ++y) {
        if (_effect.abort()) break;
        for (int x = 0; x < W; ++x) {
            float sum = 0.0f, wsum = 0.0f;
            for (int i = -R; i <= R; ++i) {
                int xx = x + i;
                if (xx < 0 || xx >= W) continue;
                float w = gaussian_weight((float)i, sigma);
                sum  += hl_in[(size_t)y * W + xx] * w;
                wsum += w;
            }
            h_out[(size_t)y * W + x] = (wsum > 1e-6f) ? sum / wsum : 0.0f;
        }
    }
}

void DomeLensFisheyeProcessor::cpuBloomVComposite(OfxRectI win, int W, int H, float radius,
                                                  const float* bloom_h_in, const float* main_in)
{
    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    for (int y = win.y1; y < win.y2; ++y) {
        if (_effect.abort()) break;
        float* dstRow = static_cast<float*>(_dstImg->getPixelAddress(win.x1, y));
        for (int x = win.x1; x < win.x2; ++x) {
            float sum = 0.0f, wsum = 0.0f;
            for (int j = -R; j <= R; ++j) {
                int yy = y + j;
                if (yy < 0 || yy >= H) continue;
                float w = gaussian_weight((float)j, sigma);
                sum  += bloom_h_in[(size_t)yy * W + x] * w;
                wsum += w;
            }
            float bloom_v = (wsum > 1e-6f) ? sum / wsum : 0.0f;

            size_t idx = ((size_t)y * W + x) * 4;
            dstRow[0] = main_in[idx + 0] + bloom_v;
            dstRow[1] = main_in[idx + 1] + bloom_v;
            dstRow[2] = main_in[idx + 2] + bloom_v;
            dstRow[3] = main_in[idx + 3];
            dstRow += 4;
        }
    }
}

void DomeLensFisheyeProcessor::cpuSpreadH(int W, int H, float radius,
                                          const float* bloomed_in, float* spread_h_out)
{
    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    for (int y = 0; y < H; ++y) {
        if (_effect.abort()) break;
        for (int x = 0; x < W; ++x) {
            float sumR = 0, sumG = 0, sumB = 0, sumA = 0, wsum = 0;
            for (int i = -R; i <= R; ++i) {
                int xx = x + i;
                if (xx < 0 || xx >= W) continue;
                float w = gaussian_weight((float)i, sigma);
                size_t idx = ((size_t)y * W + xx) * 4;
                sumR += bloomed_in[idx + 0] * w;
                sumG += bloomed_in[idx + 1] * w;
                sumB += bloomed_in[idx + 2] * w;
                sumA += bloomed_in[idx + 3] * w;
                wsum += w;
            }
            float invW = (wsum > 1e-6f) ? 1.0f / wsum : 0.0f;
            size_t oIdx = ((size_t)y * W + x) * 4;
            spread_h_out[oIdx + 0] = sumR * invW;
            spread_h_out[oIdx + 1] = sumG * invW;
            spread_h_out[oIdx + 2] = sumB * invW;
            spread_h_out[oIdx + 3] = sumA * invW;
        }
    }
}

void DomeLensFisheyeProcessor::cpuSpreadVComposite(OfxRectI win, int W, int H, float radius, float vrad,
                                                   const float* spread_h_in, const float* bloomed_in)
{
    int R = (int)ceilf(radius);
    float sigma = radius / 3.0f;
    float s1 = fmaxf((float)W / (float)H, 1.0f);
    float s2 = fmaxf((float)H / (float)W, 1.0f);
    for (int y = win.y1; y < win.y2; ++y) {
        if (_effect.abort()) break;
        float* dstRow = static_cast<float*>(_dstImg->getPixelAddress(win.x1, y));
        for (int x = win.x1; x < win.x2; ++x) {
            float sumR = 0, sumG = 0, sumB = 0, sumA = 0, wsum = 0;
            for (int j = -R; j <= R; ++j) {
                int yy = y + j;
                if (yy < 0 || yy >= H) continue;
                float w = gaussian_weight((float)j, sigma);
                size_t idx = ((size_t)yy * W + x) * 4;
                sumR += spread_h_in[idx + 0] * w;
                sumG += spread_h_in[idx + 1] * w;
                sumB += spread_h_in[idx + 2] * w;
                sumA += spread_h_in[idx + 3] * w;
                wsum += w;
            }
            float invW = (wsum > 1e-6f) ? 1.0f / wsum : 0.0f;
            float spR = sumR * invW, spG = sumG * invW, spB = sumB * invW, spA = sumA * invW;

            float u = ((float)x + 0.5f) / (float)W;
            float v = ((float)y + 0.5f) / (float)H;
            float radial = compute_radial(u, v, s1, s2, vrad);
            float outerMask = (radial >= 1.0f) ? 1.0f : 0.0f;
            float t = outerMask * _espread;

            size_t idx = ((size_t)y * W + x) * 4;
            dstRow[0] = bloomed_in[idx + 0] * (1.0f - t) + spR * t;
            dstRow[1] = bloomed_in[idx + 1] * (1.0f - t) + spG * t;
            dstRow[2] = bloomed_in[idx + 2] * (1.0f - t) + spB * t;
            dstRow[3] = bloomed_in[idx + 3] * (1.0f - t) + spA * t;
            dstRow += 4;
        }
    }
}

////////////////////////////////////////////////////////////////////////////////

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
    OFX::DoubleParam* _edgeWidth;
    OFX::DoubleParam* _edgeSoft;
    OFX::DoubleParam* _edgeRefr;
    OFX::DoubleParam* _edgeDisp;
    OFX::DoubleParam* _edgeBlur;
    OFX::DoubleParam* _edgeSpread;
    OFX::DoubleParam* _spreadRadius;
    OFX::DoubleParam* _edgeHighlight;
    OFX::DoubleParam* _bloomThreshold;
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
    _edgeWidth   = fetchDoubleParam(kParamEdgeWidth);
    _edgeSoft    = fetchDoubleParam(kParamEdgeSoftness);
    _edgeRefr    = fetchDoubleParam(kParamEdgeRefraction);
    _edgeDisp    = fetchDoubleParam(kParamEdgeDispersion);
    _edgeBlur        = fetchDoubleParam(kParamEdgeBlur);
    _edgeSpread      = fetchDoubleParam(kParamEdgeSpread);
    _spreadRadius    = fetchDoubleParam(kParamSpreadRadius);
    _edgeHighlight   = fetchDoubleParam(kParamEdgeHighlight);
    _bloomThreshold  = fetchDoubleParam(kParamBloomThreshold);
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

    double fov, vrad, ew, es, er, ed;
    double eblur, espread, sradius, ehl, bthresh;
    _fov->getValueAtTime(p_Args.time, fov);
    _viewRadius->getValueAtTime(p_Args.time, vrad);
    _edgeWidth->getValueAtTime(p_Args.time, ew);
    _edgeSoft->getValueAtTime(p_Args.time, es);
    _edgeRefr->getValueAtTime(p_Args.time, er);
    _edgeDisp->getValueAtTime(p_Args.time, ed);
    _edgeBlur->getValueAtTime(p_Args.time, eblur);
    _edgeSpread->getValueAtTime(p_Args.time, espread);
    _spreadRadius->getValueAtTime(p_Args.time, sradius);
    _edgeHighlight->getValueAtTime(p_Args.time, ehl);
    _bloomThreshold->getValueAtTime(p_Args.time, bthresh);

    int samplingMode = 0;
    int superSample  = 0;
    _samplingMode->getValueAtTime(p_Args.time, samplingMode);
    _superSample->getValueAtTime(p_Args.time, superSample);

    p_Proc.setParams((float)fov, (float)vrad,
                     (float)ew, (float)es, (float)er, (float)ed,
                     (float)eblur, (float)espread, (float)sradius,
                     (float)ehl, (float)bthresh,
                     samplingMode, superSample);
    p_Proc.setDstImg(dst.get());
    p_Proc.setSrcImg(src.get());
    p_Proc.setRenderWindow(p_Args.renderWindow);
    p_Proc.setGPURenderArgs(p_Args);   // populates _pCudaStream, _pOpenCLCmdQ, _isEnabledCudaRender, _isEnabledOpenCLRender
    p_Proc.process();
}

////////////////////////////////////////////////////////////////////////////////

using namespace OFX;

DomeLensFisheyeFactory::DomeLensFisheyeFactory()
    : OFX::PluginFactoryHelper<DomeLensFisheyeFactory>(kPluginIdentifier, kPluginVersionMajor, kPluginVersionMinor)
{
}

void DomeLensFisheyeFactory::describe(OFX::ImageEffectDescriptor& p_Desc)
{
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

    // GPU support
    p_Desc.setSupportsOpenCLRender(true);
#ifndef __APPLE__
    p_Desc.setSupportsCudaRender(true);
    p_Desc.setSupportsCudaStream(true);
#endif
    // Metal left for v2
    p_Desc.setNoSpatialAwareness(false);
}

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
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamEdgeSoftness);
        p->setLabels("Edge Softness", "Edge Softness", "Edge Softness");
        p->setHint("Width of the alpha falloff at the sphere edge.");
        p->setDefault(0.02);
        p->setRange(0.0, 0.5);
        p->setDisplayRange(0.0, 0.5);
        p->setIncrement(0.005);
        edgePage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamEdgeRefraction);
        p->setLabels("Edge Refraction", "Edge Refraction", "Edge Refraction");
        p->setHint("Strength of radial refraction inside the edge band.");
        p->setDefault(0.30);
        p->setRange(0.0, 1.0);
        p->setDisplayRange(0.0, 1.0);
        p->setIncrement(0.01);
        edgePage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamEdgeDispersion);
        p->setLabels("Edge Dispersion", "Edge Dispersion", "Edge Dispersion");
        p->setHint("Spectral chromatic aberration strength along the radial axis.");
        p->setDefault(1.0);
        p->setRange(0.0, 2.0);
        p->setDisplayRange(0.0, 2.0);
        p->setIncrement(0.01);
        edgePage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamEdgeBlur);
        p->setLabels("Edge Blur", "Edge Blur", "Edge Blur");
        p->setHint("Softens pixels in the edge band. Higher values increase the blur radius proportionally to the band gate.");
        p->setDefault(0.30);
        p->setRange(0.0, 4.0);
        p->setDisplayRange(0.0, 4.0);
        p->setIncrement(0.05);
        edgePage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamEdgeSpread);
        p->setLabels("Edge Spread", "Edge Spread", "Edge Spread");
        p->setHint("Strength of the halo spreading outside the sphere. 0 = off.");
        p->setDefault(0.0);
        p->setRange(0.0, 1.0);
        p->setDisplayRange(0.0, 1.0);
        p->setIncrement(0.01);
        edgePage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamSpreadRadius);
        p->setLabels("Spread Radius", "Spread Radius", "Spread Radius");
        p->setHint("Gaussian blur radius in pixels for the spread halo.");
        p->setDefault(15.0);
        p->setRange(0.0, 50.0);
        p->setDisplayRange(0.0, 50.0);
        p->setIncrement(1.0);
        edgePage->addChild(*p);
    }

    // ---- Page: Glow ----
    OFX::PageParamDescriptor* glowPage = p_Desc.definePageParam("Glow");
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamEdgeHighlight);
        p->setLabels("Edge Highlight", "Edge Highlight", "Edge Highlight");
        p->setHint("Strength of the bloom glow on bright pixels near the sphere edge.");
        p->setDefault(0.30);
        p->setRange(0.0, 2.0);
        p->setDisplayRange(0.0, 2.0);
        p->setIncrement(0.05);
        glowPage->addChild(*p);
    }
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamBloomThreshold);
        p->setLabels("Bloom Threshold", "Bloom Threshold", "Bloom Threshold");
        p->setHint("Luma threshold above which pixels contribute to the bloom. Uses soft knee to avoid flicker.");
        p->setDefault(0.70);
        p->setRange(0.0, 1.0);
        p->setDisplayRange(0.0, 1.0);
        p->setIncrement(0.01);
        glowPage->addChild(*p);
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

OFX::ImageEffect* DomeLensFisheyeFactory::createInstance(OfxImageEffectHandle p_Handle, OFX::ContextEnum /*p_Context*/)
{
    return new DomeLensFisheyePlugin(p_Handle);
}

void OFX::Plugin::getPluginIDs(PluginFactoryArray& p_FactoryArray)
{
    static DomeLensFisheyeFactory factory;
    p_FactoryArray.push_back(&factory);
}
