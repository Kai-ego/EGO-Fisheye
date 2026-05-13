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
// Fisheye-specific plugin descriptors
////////////////////////////////////////////////////////////////////////////////

#define kPluginName        "Dome Lens - Fisheye"
#define kPluginGrouping    "DomeLens"
#define kPluginDescription "Fisheye lens distortion with edge refraction, spectral chromatic aberration, and Lanczos4 sampling."
#define kPluginIdentifier  "com.vibecoding.domelens.fisheye"
#define kPluginVersionMajor 1
#define kPluginVersionMinor 2

#define kSupportsTiles false
#define kSupportsMultiResolution false
#define kSupportsMultipleClipPARs false

// Fisheye-specific parameter ID (shared param IDs live in DomeLensCommon.h).
#define kParamFov "fov"

////////////////////////////////////////////////////////////////////////////////
// DomeLensFisheyePlugin — instance class. Uses the shared DomeLensProcessor
// with projectionMode = 0 (fisheye).
////////////////////////////////////////////////////////////////////////////////

class DomeLensFisheyePlugin : public OFX::ImageEffect
{
public:
    explicit DomeLensFisheyePlugin(OfxImageEffectHandle p_Handle);
    virtual void render(const OFX::RenderArguments& p_Args) override;

private:
    void setupAndProcess(DomeLensProcessor& p_Proc, const OFX::RenderArguments& p_Args);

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
    DomeLensProcessor proc(*this);
    setupAndProcess(proc, p_Args);
}

void DomeLensFisheyePlugin::setupAndProcess(DomeLensProcessor& p_Proc,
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

    // Fisheye is projectionMode = 0; FOV is the projection amount.
    p_Proc.setParams(0, (float)fov, (float)vrad,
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
// DomeLensFisheyeFactory — describes the Fisheye plugin to the host.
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

    // ---- Page: Lens (FOV first, then describeCommonParams appends View Radius) ----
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

    // Shared params: View Radius (Lens), Edge*, Glow*, Quality*.
    describeCommonParams(p_Desc, lensPage);
}

OFX::ImageEffect* DomeLensFisheyeFactory::createInstance(OfxImageEffectHandle p_Handle, OFX::ContextEnum /*p_Context*/)
{
    return new DomeLensFisheyePlugin(p_Handle);
}
