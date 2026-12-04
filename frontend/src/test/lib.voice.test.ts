import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import * as cueAudio from "../lib/cueAudio";
import { cancelSpeech, loadVoiceEnabled, pickVoice, saveVoiceEnabled, speak, speakCue, voiceSupported } from "../lib/voice";

class FakeUtterance {
  lang = "";
  rate = 1;
  voice: unknown = null;
  constructor(public text: string) {}
}

const voice = (name: string, lang: string, localService = true) =>
  ({ name, lang, localService, default: false, voiceURI: name }) as SpeechSynthesisVoice;

function installSynth(voices: SpeechSynthesisVoice[] = []) {
  const synth = { speak: vi.fn(), cancel: vi.fn(), getVoices: vi.fn(() => voices) };
  vi.stubGlobal("speechSynthesis", synth);
  vi.stubGlobal("SpeechSynthesisUtterance", FakeUtterance);
  return synth;
}

beforeEach(() => localStorage.clear());
afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("voice", () => {
  it("is a silent no-op where the browser has no synthesiser", () => {
    expect(voiceSupported()).toBe(false);
    expect(speak("hello", "en")).toBe(false);
    expect(() => cancelSpeech()).not.toThrow();
  });

  it("speaks in the app language's locale, interrupting what was being said", () => {
    const synth = installSynth();
    expect(speak("再蹲深一點", "zh-Hant")).toBe(true);
    expect(synth.cancel).toHaveBeenCalledTimes(1);
    const utterance = synth.speak.mock.calls[0][0] as FakeUtterance;
    expect(utterance.text).toBe("再蹲深一點");
    expect(utterance.lang).toBe("zh-TW");
    speak("deeper", "en");
    expect((synth.speak.mock.calls[1][0] as FakeUtterance).lang).toBe("en-US");
  });

  it("defaults to on, and says nothing once turned off", () => {
    const synth = installSynth();
    expect(loadVoiceEnabled()).toBe(true);
    saveVoiceEnabled(false);
    expect(loadVoiceEnabled()).toBe(false);
    expect(speak("hello", "en")).toBe(false);
    expect(synth.speak).not.toHaveBeenCalled();
    saveVoiceEnabled(true);
    expect(speak("hello", "en")).toBe(true);
  });

  it("does not speak empty text", () => {
    const synth = installSynth();
    expect(speak("  ", "en")).toBe(false);
    expect(synth.speak).not.toHaveBeenCalled();
  });

  it("cancels speech on request", () => {
    const synth = installSynth();
    cancelSpeech();
    expect(synth.cancel).toHaveBeenCalledTimes(1);
  });

  it("prefers a neural voice over the browser's robotic default", () => {
    const voices = [
      voice("Microsoft David - English (United States)", "en-US"),
      voice("Google US English", "en-US", false),
      voice("Microsoft Aria Online (Natural) - English (United States)", "en-US", false),
      voice("Microsoft Hanhan - Chinese (Traditional, Taiwan)", "zh-TW"),
      voice("Microsoft HsiaoChen Online (Natural) - Chinese (Taiwan)", "zh-TW", false),
      voice("Microsoft Xiaoxiao Online (Natural) - Chinese (Mainland)", "zh-CN", false),
    ];
    expect(pickVoice(voices, "en")?.name).toContain("Aria");
    expect(pickVoice(voices, "zh-Hant")?.name).toContain("HsiaoChen");
    // Offline, network voices fail silently — and no local voice here is known to be better.
    expect(pickVoice(voices, "en", false)).toBeNull();
    expect(pickVoice([voice("Google 國語（臺灣）", "cmn-Hant-TW", false)], "zh-Hant")?.lang).toBe("cmn-Hant-TW");
    expect(pickVoice([voice("Bad News", "en-US")], "en")).toBeNull();
  });

  it("hands the chosen voice to the synthesiser", () => {
    const natural = voice("Microsoft Ava Online (Natural) - English (United States)", "en-US", false);
    const synth = installSynth([voice("Microsoft David", "en-US"), natural]);
    speak("deeper", "en");
    expect((synth.speak.mock.calls[0][0] as FakeUtterance).voice).toBe(natural);
  });

  it("queues a long readout one sentence at a time", () => {
    const synth = installSynth();
    speak("Analysis complete. Found 1 issue: shallow depth. Fix this first: sit back.", "en");
    expect(synth.cancel).toHaveBeenCalledTimes(1);
    expect(synth.speak.mock.calls.map((c) => (c[0] as FakeUtterance).text)).toEqual([
      "Analysis complete.",
      "Found 1 issue: shallow depth.",
      "Fix this first: sit back.",
    ]);
  });

  it("plays a cue from its recording, and falls back to the synthesiser without one", () => {
    const synth = installSynth();
    const play = vi.spyOn(cueAudio, "playClips").mockReturnValueOnce(true).mockReturnValue(false);
    expect(speakCue(["2", "shallow_depth"], "2, squat deeper", "en")).toBe(true);
    expect(play).toHaveBeenCalledWith(["2", "shallow_depth"], "en");
    expect(synth.speak).not.toHaveBeenCalled();

    expect(speakCue([], "31", "en")).toBe(true);
    expect((synth.speak.mock.calls[0][0] as FakeUtterance).text).toBe("31");
  });

  it("plays no recording once voice feedback is off, and stops one on cancel", () => {
    installSynth();
    const play = vi.spyOn(cueAudio, "playClips");
    const stop = vi.spyOn(cueAudio, "stopClips");
    saveVoiceEnabled(false);
    expect(speakCue(["1"], "1", "en")).toBe(false);
    expect(play).not.toHaveBeenCalled();
    cancelSpeech();
    expect(stop).toHaveBeenCalled();
  });
});
