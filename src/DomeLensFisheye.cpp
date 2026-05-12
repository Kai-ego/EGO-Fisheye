#include "DomeLensFisheye.h"

#include <stdio.h>
#include <cmath>
#include <memory>

#include "ofxsImageEffect.h"
#include "ofxsInteract.h"
#include "ofxsMultiThread.h"
#include "ofxsProcessing.h"
#include "ofxsLog.h"
#include "kernels/shared_math.h"

extern "C" void RunDomeLensFisheyeCudaKernel(
    void* p_Stream, int W, int H,
    float fov, float vrad, float peep,
    float ew, float es, float er, float ed,
    int samplingMode, int superSample,
    const float* input, float* output);

extern "C" void RunDomeLensFisheyeOpenCLKernel(
    void* p_CmdQ, int W, int H,
    float fov, float vrad, float peep,
    float ew, float es, float er, float ed,
    int samplingMode, int superSample,
    const float* input, float* output);

#define kPluginName        "Dome Lens - Fisheye"
#define kPluginGrouping    "DomeLens"
#define kPluginDescription "Fisheye lens distortion with edge refraction, spectral chromatic aberration, and Lanczos4 sampling."
#define kPluginIdentifier  "com.vibecoding.domelens.fisheye"
#define kPluginVersionMajor 1
#define kPluginVersionMinor 0

#define kSupportsTiles false
#define kSupportsMultiResolution false
#define kSupportsMultipleClipPARs false

// Parameter IDs (stable, used by Resolve to identify keyframes/automation)
#define kParamFov            "fov"
#define kParamViewRadius     "viewRadius"
#define kParamPeephole       "peephole"
#define kParamEdgeWidth      "edgeWidth"
#define kParamEdgeSoftness   "edgeSoftness"
#define kParamEdgeRefraction "edgeRefraction"
#define kParamEdgeDispersion "edgeDispersion"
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

////////////////////////////////////////////////////////////////////////////////

void DomeLensFisheyeProcessor::multiThreadProcessImages(OfxRectI p_ProcWindow)
{
    OfxRectI bounds = _srcImg->getBounds();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;
    const float s1 = fmaxf((float)W / (float)H, 1.0f);
    const float s2 = fmaxf((float)H / (float)W, 1.0f);

    const float* src = static_cast<const float*>(_srcImg->getPixelData());

    const int jitterN = (_superSample == 0) ? 1 : (_superSample == 1 ? 2 : 4);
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

void DomeLensFisheyeProcessor::processImagesCUDA()
{
    OfxRectI bounds = _srcImg->getBounds();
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

void DomeLensFisheyeProcessor::processImagesOpenCL()
{
    OfxRectI bounds = _srcImg->getBounds();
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
    _edgeSoft    = fetchDoubleParam(kParamEdgeSoftness);
    _edgeRefr    = fetchDoubleParam(kParamEdgeRefraction);
    _edgeDisp    = fetchDoubleParam(kParamEdgeDispersion);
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
