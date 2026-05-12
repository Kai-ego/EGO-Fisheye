#include "DomeLensFisheye.h"

#include <stdio.h>
#include <cmath>

#include "ofxsImageEffect.h"
#include "ofxsInteract.h"
#include "ofxsMultiThread.h"
#include "ofxsProcessing.h"
#include "ofxsLog.h"

#define kPluginName        "Dome Lens - Fisheye"
#define kPluginGrouping    "DomeLens"
#define kPluginDescription "Fisheye lens distortion with edge refraction, spectral chromatic aberration, and Lanczos4 sampling."
#define kPluginIdentifier  "com.vibecoding.domelens.fisheye"
#define kPluginVersionMajor 1
#define kPluginVersionMinor 0

#define kSupportsTiles false
#define kSupportsMultiResolution false
#define kSupportsMultipleClipPARs false

////////////////////////////////////////////////////////////////////////////////
// CPU fallback math helpers (mirror the GPU kernels exactly)

static inline float cpuProjection(int mode, float i, float fov, float sphereStrength)
{
    if (mode == 0) {
        const float alpha = fov * (3.14159265358979323846f / 360.0f);
        const float A = alpha * alpha;
        const float B = i * i * A;
        const float NB = 945.0f - 105.0f * B + B * B;
        const float DA = 945.0f - 420.0f * A + 15.0f * A * A;
        const float NA = 945.0f - 105.0f * A + A * A;
        const float DB = 945.0f - 420.0f * B + 15.0f * B * B;
        return i * NB * DA / (NA * DB);
    } else {
        const float taylor = 0.5708f * i - 0.6460f * i*i*i + 0.0797f * i*i*i*i*i;
        const float r = i + sphereStrength * taylor;
        return r > 1.0f ? 1.0f : r;
    }
}

////////////////////////////////////////////////////////////////////////////////

class DomeLensProcessor : public OFX::ImageProcessor
{
public:
    explicit DomeLensProcessor(OFX::ImageEffect& p_Instance);

    virtual void processImagesCUDA();
    virtual void processImagesOpenCL();
    virtual void multiThreadProcessImages(OfxRectI p_ProcWindow);

    void setSrcImg(OFX::Image* p_SrcImg);
    void setParams(int projectionMode, float fov, float sphereStrength,
                   float sphereScale, float edgeWidth, float edgeRefraction,
                   float edgeDispersion, float edgeSoftness);

private:
    OFX::Image* _srcImg;
    int   _projectionMode;
    float _fov;
    float _sphereStrength;
    float _sphereScale;
    float _edgeWidth;
    float _edgeRefraction;
    float _edgeDispersion;
    float _edgeSoftness;
};

DomeLensProcessor::DomeLensProcessor(OFX::ImageEffect& p_Instance)
    : OFX::ImageProcessor(p_Instance),
      _srcImg(nullptr),
      _projectionMode(0),
      _fov(170.0f),
      _sphereStrength(1.0f),
      _sphereScale(0.85f),
      _edgeWidth(0.1f),
      _edgeRefraction(0.0f),
      _edgeDispersion(0.5f),
      _edgeSoftness(0.05f)
{
}

#ifndef __APPLE__
extern void RunCudaKernel(void* p_Stream, int p_Width, int p_Height,
                          int p_ProjectionMode, float p_FOV, float p_SphereStrength,
                          float p_SphereScale, float p_EdgeWidth, float p_EdgeRefraction,
                          float p_EdgeDispersion, float p_EdgeSoftness,
                          const float* p_Input, float* p_Output);
#endif

void DomeLensProcessor::processImagesCUDA()
{
#ifndef __APPLE__
    const OfxRectI& bounds = _srcImg->getBounds();
    const int width = bounds.x2 - bounds.x1;
    const int height = bounds.y2 - bounds.y1;
    float* input = static_cast<float*>(_srcImg->getPixelData());
    float* output = static_cast<float*>(_dstImg->getPixelData());
    RunCudaKernel(_pCudaStream, width, height,
                  _projectionMode, _fov, _sphereStrength,
                  _sphereScale, _edgeWidth, _edgeRefraction,
                  _edgeDispersion, _edgeSoftness,
                  input, output);
#endif
}

extern void RunOpenCLKernel(void* p_CmdQ, int p_Width, int p_Height,
                            int p_ProjectionMode, float p_FOV, float p_SphereStrength,
                            float p_SphereScale, float p_EdgeWidth, float p_EdgeRefraction,
                            float p_EdgeDispersion, float p_EdgeSoftness,
                            const float* p_Input, float* p_Output);

void DomeLensProcessor::processImagesOpenCL()
{
    const OfxRectI& bounds = _srcImg->getBounds();
    const int width = bounds.x2 - bounds.x1;
    const int height = bounds.y2 - bounds.y1;
    float* input = static_cast<float*>(_srcImg->getPixelData());
    float* output = static_cast<float*>(_dstImg->getPixelData());
    RunOpenCLKernel(_pOpenCLCmdQ, width, height,
                    _projectionMode, _fov, _sphereStrength,
                    _sphereScale, _edgeWidth, _edgeRefraction,
                    _edgeDispersion, _edgeSoftness,
                    input, output);
}

// CPU fallback. Mirrors the GPU kernel math.
void DomeLensProcessor::multiThreadProcessImages(OfxRectI p_ProcWindow)
{
    const OfxRectI& bounds = _srcImg->getBounds();
    const int W = bounds.x2 - bounds.x1;
    const int H = bounds.y2 - bounds.y1;
    const float Wf = (float)W;
    const float Hf = (float)H;
    const float s1 = (Wf > Hf) ? (Wf / Hf) : 1.0f;
    const float s2 = (Hf > Wf) ? (Hf / Wf) : 1.0f;
    const float sphereScale = std::max(_sphereScale, 0.0001f);
    const float ew = std::max(_edgeWidth, 0.0001f);
    const float es = std::max(_edgeSoftness, 0.0001f);

    for (int y = p_ProcWindow.y1; y < p_ProcWindow.y2; ++y)
    {
        if (_effect.abort()) break;
        float* dstPix = static_cast<float*>(_dstImg->getPixelAddress(p_ProcWindow.x1, y));

        for (int x = p_ProcWindow.x1; x < p_ProcWindow.x2; ++x)
        {
            const float u = ((float)x + 0.5f) / Wf;
            const float v = ((float)y + 0.5f) / Hf;
            const float cu = (u - 0.5f) * 2.0f * s1;
            const float cv = (v - 0.5f) * 2.0f * s2;
            const float i_norm = std::sqrt(cu * cu + cv * cv);
            const float i_sphere = i_norm / sphereScale;

            if (i_sphere > 1.0f) {
                dstPix[0] = dstPix[1] = dstPix[2] = dstPix[3] = 0.0f;
            } else {
                const float theta = std::atan2(cv, cu);
                const float band_t = std::max(0.0f, std::min(1.0f, (i_sphere + _edgeWidth - 1.0f) / ew));
                const float i_eff = i_sphere - band_t * _edgeRefraction * 0.05f;
                const float r_src = cpuProjection(_projectionMode, i_eff, _fov, _sphereStrength);
                const float ca_scale = _edgeDispersion * 0.01f * i_sphere;
                const float r_R = r_src * (1.0f + ca_scale);
                const float r_G = r_src;
                const float r_B = r_src * (1.0f - ca_scale);
                const float ct = std::cos(theta);
                const float st = std::sin(theta);

                auto sample = [&](float ru, float rv, int c) -> float {
                    float fx = ru * Wf - 0.5f;
                    float fy = rv * Hf - 0.5f;
                    int x0 = (int)std::floor(fx);
                    int y0 = (int)std::floor(fy);
                    int x1 = x0 + 1;
                    int y1 = y0 + 1;
                    if (x0 < 0 || x1 >= W || y0 < 0 || y1 >= H) return 0.0f;
                    float tx = fx - (float)x0;
                    float ty = fy - (float)y0;
                    float* p00 = static_cast<float*>(_srcImg->getPixelAddress(x0, y0));
                    float* p10 = static_cast<float*>(_srcImg->getPixelAddress(x1, y0));
                    float* p01 = static_cast<float*>(_srcImg->getPixelAddress(x0, y1));
                    float* p11 = static_cast<float*>(_srcImg->getPixelAddress(x1, y1));
                    return p00[c] * (1.0f - tx) * (1.0f - ty)
                         + p10[c] * tx * (1.0f - ty)
                         + p01[c] * (1.0f - tx) * ty
                         + p11[c] * tx * ty;
                };

                const float R = sample(0.5f + r_R * ct * 0.495f / s1, 0.5f + r_R * st * 0.495f / s2, 0);
                const float G = sample(0.5f + r_G * ct * 0.495f / s1, 0.5f + r_G * st * 0.495f / s2, 1);
                const float B = sample(0.5f + r_B * ct * 0.495f / s1, 0.5f + r_B * st * 0.495f / s2, 2);
                const float alpha = std::max(0.0f, std::min(1.0f, (1.0f - i_sphere) / es));

                dstPix[0] = R * alpha;
                dstPix[1] = G * alpha;
                dstPix[2] = B * alpha;
                dstPix[3] = alpha;
            }
            dstPix += 4;
        }
    }
}

void DomeLensProcessor::setSrcImg(OFX::Image* p_SrcImg) { _srcImg = p_SrcImg; }
void DomeLensProcessor::setParams(int projectionMode, float fov, float sphereStrength,
                                  float sphereScale, float edgeWidth, float edgeRefraction,
                                  float edgeDispersion, float edgeSoftness)
{
    _projectionMode = projectionMode;
    _fov = fov;
    _sphereStrength = sphereStrength;
    _sphereScale = sphereScale;
    _edgeWidth = edgeWidth;
    _edgeRefraction = edgeRefraction;
    _edgeDispersion = edgeDispersion;
    _edgeSoftness = edgeSoftness;
}

////////////////////////////////////////////////////////////////////////////////

class DomeLensFisheye : public OFX::ImageEffect
{
public:
    explicit DomeLensFisheye(OfxImageEffectHandle p_Handle);

    virtual void render(const OFX::RenderArguments& p_Args);
    virtual bool isIdentity(const OFX::IsIdentityArguments& p_Args, OFX::Clip*& p_IdentityClip, double& p_IdentityTime);

    void setupAndProcess(DomeLensProcessor& p_Processor, const OFX::RenderArguments& p_Args);

private:
    OFX::Clip* m_DstClip;
    OFX::Clip* m_SrcClip;

    OFX::ChoiceParam* m_ProjectionMode;
    OFX::DoubleParam* m_FOV;
    OFX::DoubleParam* m_SphereStrength;
    OFX::DoubleParam* m_SphereScale;
    OFX::DoubleParam* m_EdgeWidth;
    OFX::DoubleParam* m_EdgeRefraction;
    OFX::DoubleParam* m_EdgeDispersion;
    OFX::DoubleParam* m_EdgeSoftness;
};

DomeLensFisheye::DomeLensFisheye(OfxImageEffectHandle p_Handle)
    : ImageEffect(p_Handle)
{
    m_DstClip = fetchClip(kOfxImageEffectOutputClipName);
    m_SrcClip = fetchClip(kOfxImageEffectSimpleSourceClipName);

    m_ProjectionMode = fetchChoiceParam("projectionMode");
    m_FOV = fetchDoubleParam("fov");
    m_SphereStrength = fetchDoubleParam("sphereStrength");
    m_SphereScale = fetchDoubleParam("sphereScale");
    m_EdgeWidth = fetchDoubleParam("edgeWidth");
    m_EdgeRefraction = fetchDoubleParam("edgeRefraction");
    m_EdgeDispersion = fetchDoubleParam("edgeDispersion");
    m_EdgeSoftness = fetchDoubleParam("edgeSoftness");
}

void DomeLensFisheye::render(const OFX::RenderArguments& p_Args)
{
    if ((m_DstClip->getPixelDepth() == OFX::eBitDepthFloat) &&
        (m_DstClip->getPixelComponents() == OFX::ePixelComponentRGBA))
    {
        DomeLensProcessor proc(*this);
        setupAndProcess(proc, p_Args);
    }
    else
    {
        OFX::throwSuiteStatusException(kOfxStatErrUnsupported);
    }
}

bool DomeLensFisheye::isIdentity(const OFX::IsIdentityArguments&, OFX::Clip*&, double&)
{
    return false;
}

void DomeLensFisheye::setupAndProcess(DomeLensProcessor& p_Processor, const OFX::RenderArguments& p_Args)
{
    std::unique_ptr<OFX::Image> dst(m_DstClip->fetchImage(p_Args.time));
    OFX::BitDepthEnum dstBitDepth = dst->getPixelDepth();
    OFX::PixelComponentEnum dstComponents = dst->getPixelComponents();

    std::unique_ptr<OFX::Image> src(m_SrcClip->fetchImage(p_Args.time));
    OFX::BitDepthEnum srcBitDepth = src->getPixelDepth();
    OFX::PixelComponentEnum srcComponents = src->getPixelComponents();

    if ((srcBitDepth != dstBitDepth) || (srcComponents != dstComponents))
    {
        OFX::throwSuiteStatusException(kOfxStatErrValue);
    }

    int projectionMode = 0;
    m_ProjectionMode->getValueAtTime(p_Args.time, projectionMode);
    const double fov            = m_FOV->getValueAtTime(p_Args.time);
    const double sphereStrength = m_SphereStrength->getValueAtTime(p_Args.time);
    const double sphereScale    = m_SphereScale->getValueAtTime(p_Args.time);
    const double edgeWidth      = m_EdgeWidth->getValueAtTime(p_Args.time);
    const double edgeRefraction = m_EdgeRefraction->getValueAtTime(p_Args.time);
    const double edgeDispersion = m_EdgeDispersion->getValueAtTime(p_Args.time);
    const double edgeSoftness   = m_EdgeSoftness->getValueAtTime(p_Args.time);

    p_Processor.setDstImg(dst.get());
    p_Processor.setSrcImg(src.get());
    p_Processor.setGPURenderArgs(p_Args);
    p_Processor.setRenderWindow(p_Args.renderWindow);
    p_Processor.setParams(projectionMode,
                          (float)fov, (float)sphereStrength, (float)sphereScale,
                          (float)edgeWidth, (float)edgeRefraction,
                          (float)edgeDispersion, (float)edgeSoftness);
    p_Processor.process();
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

    p_Desc.addSupportedContext(eContextFilter);
    p_Desc.addSupportedContext(eContextGeneral);
    p_Desc.addSupportedBitDepth(eBitDepthFloat);

    p_Desc.setSingleInstance(false);
    p_Desc.setHostFrameThreading(false);
    p_Desc.setSupportsMultiResolution(kSupportsMultiResolution);
    p_Desc.setSupportsTiles(kSupportsTiles);
    p_Desc.setTemporalClipAccess(false);
    p_Desc.setRenderTwiceAlways(false);
    p_Desc.setSupportsMultipleClipPARs(kSupportsMultipleClipPARs);

    p_Desc.setSupportsOpenCLRender(true);
#ifndef __APPLE__
    p_Desc.setSupportsCudaRender(true);
    p_Desc.setSupportsCudaStream(true);
#endif

    p_Desc.setNoSpatialAwareness(false);
}

void DomeLensFisheyeFactory::describeInContext(OFX::ImageEffectDescriptor& p_Desc, OFX::ContextEnum /*p_Context*/)
{
    ClipDescriptor* srcClip = p_Desc.defineClip(kOfxImageEffectSimpleSourceClipName);
    srcClip->addSupportedComponent(ePixelComponentRGBA);
    srcClip->setTemporalClipAccess(false);
    srcClip->setSupportsTiles(kSupportsTiles);
    srcClip->setIsMask(false);

    ClipDescriptor* dstClip = p_Desc.defineClip(kOfxImageEffectOutputClipName);
    dstClip->addSupportedComponent(ePixelComponentRGBA);
    dstClip->setSupportsTiles(kSupportsTiles);

    PageParamDescriptor* page = p_Desc.definePageParam("Controls");

    // 1. Projection Mode (combo)
    {
        ChoiceParamDescriptor* p = p_Desc.defineChoiceParam("projectionMode");
        p->setLabels("Projection Mode", "Projection Mode", "Projection Mode");
        p->setHint("Fisheye uses equidistant lens projection (FOV parameter). Sphere uses orthographic mirror-ball projection (Strength parameter).");
        p->appendOption("Fisheye");
        p->appendOption("Sphere");
        p->setDefault(0);
        page->addChild(*p);
    }

    // 2. FOV
    {
        DoubleParamDescriptor* p = p_Desc.defineDoubleParam("fov");
        p->setLabels("FOV", "FOV", "FOV");
        p->setHint("Field of view in degrees. Fisheye projection only.");
        p->setDefault(170.0);
        p->setRange(90.0, 179.0);
        p->setDisplayRange(90.0, 179.0);
        p->setIncrement(1.0);
        p->setDoubleType(eDoubleTypeAngle);
        page->addChild(*p);
    }

    // 3. Sphere Strength
    {
        DoubleParamDescriptor* p = p_Desc.defineDoubleParam("sphereStrength");
        p->setLabels("Sphere Strength", "Sphere Strength", "Sphere Strength");
        p->setHint("Strength of orthographic sphere projection. Sphere mode only.");
        p->setDefault(1.0);
        p->setRange(0.0, 1.5);
        p->setDisplayRange(0.0, 1.5);
        p->setIncrement(0.05);
        page->addChild(*p);
    }

    // 4. Sphere Scale
    {
        DoubleParamDescriptor* p = p_Desc.defineDoubleParam("sphereScale");
        p->setLabels("Sphere Size", "Sphere Size", "Sphere Size");
        p->setHint("Sphere radius. 1.0 = sphere fills shortest edge. Smaller = sphere occupies less of the frame, leaving FX margin.");
        p->setDefault(0.85);
        p->setRange(0.5, 1.0);
        p->setDisplayRange(0.5, 1.0);
        p->setIncrement(0.01);
        page->addChild(*p);
    }

    // 5. Edge Width
    {
        DoubleParamDescriptor* p = p_Desc.defineDoubleParam("edgeWidth");
        p->setLabels("Edge Width", "Edge Width", "Edge Width");
        p->setHint("Width of the radial edge band where Refraction is applied.");
        p->setDefault(0.1);
        p->setRange(0.0, 0.2);
        p->setDisplayRange(0.0, 0.2);
        p->setIncrement(0.01);
        page->addChild(*p);
    }

    // 6. Edge Refraction
    {
        DoubleParamDescriptor* p = p_Desc.defineDoubleParam("edgeRefraction");
        p->setLabels("Edge Refraction", "Edge Refraction", "Edge Refraction");
        p->setHint("Extra inward refraction applied inside the edge band.");
        p->setDefault(0.0);
        p->setRange(0.0, 1.0);
        p->setDisplayRange(0.0, 1.0);
        p->setIncrement(0.01);
        page->addChild(*p);
    }

    // 7. Edge Dispersion (CA)
    {
        DoubleParamDescriptor* p = p_Desc.defineDoubleParam("edgeDispersion");
        p->setLabels("Edge Dispersion", "Edge Dispersion", "Edge Dispersion");
        p->setHint("Chromatic aberration. Red shifts outward, blue inward, scales with radius.");
        p->setDefault(0.5);
        p->setRange(0.0, 2.0);
        p->setDisplayRange(0.0, 2.0);
        p->setIncrement(0.01);
        page->addChild(*p);
    }

    // 8. Edge Softness
    {
        DoubleParamDescriptor* p = p_Desc.defineDoubleParam("edgeSoftness");
        p->setLabels("Edge Softness", "Edge Softness", "Edge Softness");
        p->setHint("Soft alpha falloff width at the sphere boundary.");
        p->setDefault(0.05);
        p->setRange(0.0, 0.5);
        p->setDisplayRange(0.0, 0.5);
        p->setIncrement(0.005);
        page->addChild(*p);
    }
}

ImageEffect* DomeLensFisheyeFactory::createInstance(OfxImageEffectHandle p_Handle, ContextEnum /*p_Context*/)
{
    return new DomeLensFisheye(p_Handle);
}

void OFX::Plugin::getPluginIDs(PluginFactoryArray& p_FactoryArray)
{
    static DomeLensFisheyeFactory factory;
    p_FactoryArray.push_back(&factory);
}
