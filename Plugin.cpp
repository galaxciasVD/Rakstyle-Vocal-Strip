#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>

using APVTS = juce::AudioProcessorValueTreeState;
using Coefs = juce::dsp::IIR::ArrayCoefficients<float>;
using EQ = juce::dsp::ProcessorDuplicator<juce::dsp::IIR::Filter<float>, juce::dsp::IIR::Coefficients<float>>;

static APVTS::ParameterLayout layout()
{
    APVTS::ParameterLayout l;
    l.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{"magic", 1}, "Magic",
          juce::NormalisableRange<float>(0.0f, 100.0f, 1.0f), 50.0f));
    for (auto* id : {"warmth", "bright", "punch"})
        l.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{id, 1}, id,
              juce::NormalisableRange<float>(0.0f, 100.0f, 1.0f), 50.0f));
    l.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{"output", 1}, "output",
          juce::NormalisableRange<float>(-12.0f, 12.0f, 0.1f), 0.0f));
    return l;
}

class VocalStrip : public juce::AudioProcessor
{
public:
    VocalStrip() : AudioProcessor(BusesProperties()
        .withInput("In", juce::AudioChannelSet::stereo())
        .withOutput("Out", juce::AudioChannelSet::stereo())),
        params(*this, nullptr, "P", layout()) {}

    void prepareToPlay(double rate, int block) override
    {
        sr = rate;
        juce::dsp::ProcessSpec spec{rate, (juce::uint32) block, 2};
        for (auto* f : {&lowCut, &mud, &body, &pres, &air, &bump, &soft, &dc}) f->prepare(spec);
        os.initProcessing((size_t) block); os.reset();
        setLatencySamples(juce::roundToInt(os.getLatencyInSamples()));
        gate.prepare(spec); fast.prepare(spec); slow.prepare(spec); split.prepare(spec);
        split.setCutoffFrequency(5500.0f);
        gate.setRatio(3.0f); gate.setAttack(2.0f); gate.setRelease(150.0f);
        fast.setAttack(3.0f);  fast.setRelease(60.0f);
        slow.setAttack(25.0f); slow.setRelease(200.0f);
        essEnv[0] = essEnv[1] = 0.0f;
        limGain = 1.0f; autoDb = 0.0f; power = 0.0f; rideDb = 0.0f;
    }
    void releaseResources() override {}

    bool isBusesLayoutSupported(const BusesLayout& b) const override
    {
        auto out = b.getMainOutputChannelSet();
        return out == b.getMainInputChannelSet()
            && (out == juce::AudioChannelSet::mono() || out == juce::AudioChannelSet::stereo());
    }

    void processBlock(juce::AudioBuffer<float>& buf, juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;
        const float m = params.getRawParameterValue("magic")->load() / 100.0f;
        const float w = params.getRawParameterValue("warmth")->load() / 50.0f;
        const float br = params.getRawParameterValue("bright")->load() / 50.0f;
        const float pu = params.getRawParameterValue("punch")->load() / 50.0f;
        const float outDb = params.getRawParameterValue("output")->load();
        auto v = [=](const juce::String& id) -> float {
            if (id == "gate")   return -80.0f + 25.0f * juce::jmin(1.0f, 2.0f * m);
            if (id == "lowcut") return 20.0f + 70.0f * m;
            if (id == "mud")    return 3.5f * m;
            if (id == "deess")  return -12.0f - 20.0f * m;
            if (id == "comp")   return 50.0f * pu;
            if (id == "body")   return 1.5f * m * w;
            if (id == "pres")   return 3.0f * m * br;
            if (id == "air")    return 3.5f * m * br;
            if (id == "output") return outDb;
            return 0.0f;
        };
        auto db = [](float x) { return juce::Decibels::decibelsToGain(x); };
        const int ch = juce::jmin(2, buf.getNumChannels()), n = buf.getNumSamples();

        *lowCut.state = Coefs::makeHighPass(sr, v("lowcut"), 0.707f);
        *mud.state    = Coefs::makePeakFilter(sr, 320.0f, 1.1f, db(-v("mud")));
        *body.state   = Coefs::makeLowShelf(sr, 180.0f, 0.707f, db(v("body")));
        *pres.state   = Coefs::makePeakFilter(sr, 3800.0f, 0.8f, db(v("pres")));
        *air.state    = Coefs::makeHighShelf(sr, 11000.0f, 0.707f, db(v("air")));

        const float c = v("comp") / 100.0f;
        gate.setThreshold(v("gate"));
        fast.setThreshold(-10.0f - 14.0f * c); fast.setRatio(1.0f + 5.0f * c);
        slow.setThreshold(-14.0f - 12.0f * c); slow.setRatio(1.0f + 2.0f * c);

        // Auto level: arahkan vokal ke sekitar -18 dB RMS, diam saat hening
        float rms = 0.0f;
        for (int i = 0; i < ch; ++i) rms = juce::jmax(rms, buf.getRMSLevel(i, 0, n));
        const float level = juce::Decibels::gainToDecibels(rms), prev = autoDb;
        if (level > -45.0f)
            autoDb += (1.0f - std::exp(-n / float(sr))) * (juce::jlimit(-12.0f, 18.0f, -18.0f - level) - autoDb);
        const float amt = juce::jmin(1.0f, 4.0f * m);
        buf.applyGainRamp(0, n, db(prev * amt), db(autoDb * amt));
        juce::dsp::AudioBlock<float> block(buf);
        juce::dsp::ProcessContextReplacing<float> ctx(block);
        lowCut.process(ctx); gate.process(ctx); mud.process(ctx);

        // De-esser: hanya band di atas 5.5 kHz yang ditekan
        const float essT = db(v("deess"));
        const float att = std::exp(-1.0f / float(0.001 * sr)), rel = std::exp(-1.0f / float(0.05 * sr));
        for (int i = 0; i < ch; ++i)
        {
            auto* d = buf.getWritePointer(i);
            for (int s = 0; s < n; ++s)
            {
                float lo, hi;
                split.processSample(i, d[s], lo, hi);
                const float a = std::abs(hi), k = a > essEnv[i] ? att : rel;
                essEnv[i] = a + k * (essEnv[i] - a);
                const float g = essEnv[i] > essT ? juce::jmax(0.25f, std::pow(essT / essEnv[i], 0.75f)) : 1.0f;
                d[s] = lo + hi * g;
            }
        }

        fast.process(ctx); slow.process(ctx);
        buf.applyGain(db(8.0f * c));   // makeup gain
        // Leveler: yang pelan diangkat, yang keras diturunkan
        {
            const float amt = 0.5f * pu;   // 0..1
            const float envK = std::exp(-1.0f / float(0.08 * sr)), gainK = std::exp(-1.0f / float(0.12 * sr));
            for (int s = 0; s < n; ++s)
            {
                float p = 0.0f;
                for (int i = 0; i < ch; ++i) p = juce::jmax(p, buf.getSample(i, s) * buf.getSample(i, s));
                power = p + envK * (power - p);
                const float lvl = 10.0f * std::log10(power + 1.0e-12f);
                if (lvl > -45.0f)   // hening/noise tidak ikut diangkat
                    rideDb = (-18.0f - lvl) + gainK * (rideDb - (-18.0f - lvl));
                const float g = db(juce::jlimit(-12.0f, 12.0f, rideDb) * amt + 6.0f * amt);
                for (int i = 0; i < ch; ++i) buf.setSample(i, s, buf.getSample(i, s) * g);
            }
        }
        body.process(ctx); pres.process(ctx); air.process(ctx);

        // Tape: saturasi asimetris 4x oversampling, head bump, high yang lebih halus
        {
            const float k = 1.0f + 2.5f * m * w, bias = 0.15f * m * w, t0 = std::tanh(bias);
            const float norm = 1.0f / (k * (1.0f - t0 * t0));
            auto up = os.processSamplesUp(block);
            for (size_t i = 0; i < up.getNumChannels(); ++i)
            {
                auto* d = up.getChannelPointer(i);
                for (size_t s = 0; s < up.getNumSamples(); ++s)
                    d[s] = (std::tanh(k * d[s] + bias) - t0) * norm;
            }
            os.processSamplesDown(block);
        }
        *bump.state = Coefs::makePeakFilter(sr, 100.0f, 0.9f, db(1.5f * m * w));
        *soft.state = Coefs::makeHighShelf(sr, 14000.0f, 0.707f, db(-2.0f * m));
        *dc.state   = Coefs::makeHighPass(sr, 20.0f, 0.707f);
        bump.process(ctx); soft.process(ctx); dc.process(ctx);

        const float out = db(v("output"));
        const float ceiling = db(-1.0f), recover = 1.0f - std::exp(-1.0f / float(0.08 * sr));
        for (int s = 0; s < n; ++s)
        {
            float peak = 0.0f;
            for (int i = 0; i < ch; ++i)
            {
                float x = buf.getSample(i, s);
                x *= out;
                buf.setSample(i, s, x);
                peak = juce::jmax(peak, std::abs(x));
            }
            const float target = peak > ceiling ? ceiling / peak : 1.0f;
            limGain = target < limGain ? target : limGain + recover * (target - limGain);
            for (int i = 0; i < ch; ++i) buf.setSample(i, s, buf.getSample(i, s) * limGain);
        }
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "VocalStrip"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}
    void getStateInformation(juce::MemoryBlock& d) override
    {
        if (auto xml = params.copyState().createXml()) copyXmlToBinary(*xml, d);
    }
    void setStateInformation(const void* d, int size) override
    {
        if (auto xml = getXmlFromBinary(d, size)) params.replaceState(juce::ValueTree::fromXml(*xml));
    }

public:
    APVTS params;
private:
    double sr = 44100.0;
    EQ lowCut, mud, body, pres, air, bump, soft, dc;
    juce::dsp::Oversampling<float> os {2, 2, juce::dsp::Oversampling<float>::filterHalfBandPolyphaseIIR};
    juce::dsp::NoiseGate<float> gate;
    juce::dsp::Compressor<float> fast, slow;
    juce::dsp::LinkwitzRileyFilter<float> split;
    float essEnv[2] {}, limGain = 1.0f, autoDb = 0.0f, power = 0.0f, rideDb = 0.0f;
};

class Editor : public juce::AudioProcessorEditor
{
public:
    explicit Editor(VocalStrip& p) : AudioProcessorEditor(p)
    {
        const char* ids[]   = {"magic", "warmth", "bright", "punch", "output"};
        const char* names[] = {"MAGIC", "Warmth", "Brightness", "Level", "Output"};
        for (int i = 0; i < 5; ++i)
        {
            auto& k = knobs[i];
            k.setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);
            k.setTextBoxStyle(juce::Slider::TextBoxBelow, false, 60, 20);
            k.setColour(juce::Slider::rotarySliderFillColourId, juce::Colour(0xff8b5cf6));
            k.setColour(juce::Slider::textBoxOutlineColourId, juce::Colours::transparentBlack);
            addAndMakeVisible(k);
            attach[i] = std::make_unique<APVTS::SliderAttachment>(p.params, ids[i], k);
            labels[i].setText(names[i], juce::dontSendNotification);
            labels[i].setJustificationType(juce::Justification::centred);
            addAndMakeVisible(labels[i]);
        }
        setSize(440, 420);
    }
    void paint(juce::Graphics& g) override
    {
        g.fillAll(juce::Colour(0xff17151f));
        g.setColour(juce::Colours::white);
        g.setFont(24.0f);
        g.drawText("VOCAL TAPE", 0, 14, getWidth(), 30, juce::Justification::centred);
    }
    void resized() override
    {
        knobs[0].setBounds(120, 55, 200, 200);
        labels[0].setBounds(120, 255, 200, 20);
        for (int i = 1; i < 5; ++i)
        {
            knobs[i].setBounds(10 + (i - 1) * 105, 290, 105, 95);
            labels[i].setBounds(10 + (i - 1) * 105, 385, 105, 20);
        }
    }
private:
    juce::Slider knobs[5];
    juce::Label labels[5];
    std::unique_ptr<APVTS::SliderAttachment> attach[5];
};

juce::AudioProcessorEditor* VocalStrip::createEditor() { return new Editor(*this); }

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new VocalStrip(); }
