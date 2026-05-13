#include "DomeLensCommon.h"

#include <stdio.h>
#include <cmath>
#include <memory>

#include "ofxsImageEffect.h"
#include "ofxsInteract.h"
#include "ofxsMultiThread.h"
#include "ofxsProcessing.h"
#include "ofxsLog.h"

////////////////////////////////////////////////////////////////////////////////
// Sphere-specific plugin descriptors
////////////////////////////////////////////////////////////////////////////////

#define kPluginName        "Dome Lens - Sphere"
#define kPluginGrouping    "DomeLens"
#define kPluginDescription "Glass-ball orthographic refraction with edge halo, spectral CA, and Lanczos4 sampling."
#define kPluginIdentifier  "com.vibecoding.domelens.sphere"
#define kPluginVersionMajor 1
#define kPluginVersionMinor 0

#define kSupportsTiles false
#define kSupportsMultiResolution false
#define kSupportsMultipleClipPARs false

// Sphere-specific parameter ID (shared param IDs live in DomeLensCommon.h).
#define kParamSphereStrength "sphereStrength"

////////////////////////////////////////////////////////////////////////////////
// DomeLensSpherePlugin — instance class. Uses the shared DomeLensProcessor
// with projectionMode = 1 (sphere/glass-ball).
////////////////////////////////////////////////////////////////////////////////

class DomeLensSpherePlugin : public OFX::ImageEffect
{
public:
    explicit DomeLensSpherePlugin(OfxImageEffectHandle p_Handle);
    virtual void render(const OFX::RenderArguments& p_Args) override;

private:
    void setupAndProcess(DomeLensProcessor& p_Proc, const OFX::RenderArguments& p_Args);

    OFX::Clip* _dstClip;
    OFX::Clip* _srcClip;
    OFX::DoubleParam* _sphereStrength;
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

DomeLensSpherePlugin::DomeLensSpherePlugin(OfxImageEffectHandle p_Handle)
    : OFX::ImageEffect(p_Handle)
{
    _dstClip = fetchClip(kOfxImageEffectOutputClipName);
    _srcClip = fetchClip(kOfxImageEffectSimpleSourceClipName);

    _sphereStrength  = fetchDoubleParam(kParamSphereStrength);
    _viewRadius      = fetchDoubleParam(kParamViewRadius);
    _edgeWidth       = fetchDoubleParam(kParamEdgeWidth);
    _edgeSoft        = fetchDoubleParam(kParamEdgeSoftness);
    _edgeRefr        = fetchDoubleParam(kParamEdgeRefraction);
    _edgeDisp        = fetchDoubleParam(kParamEdgeDispersion);
    _edgeBlur        = fetchDoubleParam(kParamEdgeBlur);
    _edgeSpread      = fetchDoubleParam(kParamEdgeSpread);
    _spreadRadius    = fetchDoubleParam(kParamSpreadRadius);
    _edgeHighlight   = fetchDoubleParam(kParamEdgeHighlight);
    _bloomThreshold  = fetchDoubleParam(kParamBloomThreshold);
    _samplingMode    = fetchChoiceParam(kParamSamplingMode);
    _superSample     = fetchChoiceParam(kParamSuperSample);
}

void DomeLensSpherePlugin::render(const OFX::RenderArguments& p_Args)
{
    if (_dstClip->getPixelDepth() != OFX::eBitDepthFloat ||
        _dstClip->getPixelComponents() != OFX::ePixelComponentRGBA) {
        OFX::throwSuiteStatusException(kOfxStatErrUnsupported);
    }
    DomeLensProcessor proc(*this);
    setupAndProcess(proc, p_Args);
}

void DomeLensSpherePlugin::setupAndProcess(DomeLensProcessor& p_Proc,
                                           const OFX::RenderArguments& p_Args)
{
    std::unique_ptr<OFX::Image> dst(_dstClip->fetchImage(p_Args.time));
    std::unique_ptr<OFX::Image> src(_srcClip->fetchImage(p_Args.time));

    double strength, vrad, ew, es, er, ed;
    double eblur, espread, sradius, ehl, bthresh;
    _sphereStrength->getValueAtTime(p_Args.time, strength);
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

    // Sphere is projectionMode = 1; SphereStrength is the projection amount.
    p_Proc.setParams(1, (float)strength, (float)vrad,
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
// DomeLensSphereFactory — describes the Sphere plugin to the host.
////////////////////////////////////////////////////////////////////////////////

using namespace OFX;

DomeLensSphereFactory::DomeLensSphereFactory()
    : OFX::PluginFactoryHelper<DomeLensSphereFactory>(kPluginIdentifier, kPluginVersionMajor, kPluginVersionMinor)
{
}

void DomeLensSphereFactory::describe(OFX::ImageEffectDescriptor& p_Desc)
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

void DomeLensSphereFactory::describeInContext(OFX::ImageEffectDescriptor& p_Desc, OFX::ContextEnum /*p_Context*/)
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

    // ---- Page: Lens (SphereStrength first, then describeCommonParams appends View Radius) ----
    OFX::PageParamDescriptor* lensPage = p_Desc.definePageParam("Lens");
    {
        OFX::DoubleParamDescriptor* p = p_Desc.defineDoubleParam(kParamSphereStrength);
        p->setLabels("Sphere Strength", "Sphere Strength", "Sphere Strength");
        p->setHint("Glass-ball refraction strength. 0 = no refraction, 1.0 = natural glass, 2-3 = exaggerated VFX wrap.");
        p->setDefault(1.0);
        p->setRange(0.0, 3.0);
        p->setDisplayRange(0.0, 3.0);
        p->setIncrement(0.05);
        lensPage->addChild(*p);
    }

    // Shared params: View Radius (Lens), Edge*, Glow*, Quality*.
    describeCommonParams(p_Desc, lensPage);
}

OFX::ImageEffect* DomeLensSphereFactory::createInstance(OfxImageEffectHandle p_Handle, OFX::ContextEnum /*p_Context*/)
{
    return new DomeLensSpherePlugin(p_Handle);
}
