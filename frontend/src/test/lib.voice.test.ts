import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cancelSpeech, loadVoiceEnabled, saveVoiceEnabled, speak, voiceSupported } from "../lib/voice";

class FakeUtterance {
  lang = "";
  rate = 1;
  constructor(public text: string) {}
}

function installSynth() {
  const synth = { speak: vi.fn(), cancel: vi.fn() };
  vi.stubGlobal("speechSynthesis", synth);
  vi.stubGlobal("SpeechSynthesisUtterance", FakeUtterance);
  return synth;
}

beforeEach(() => localStorage.clear());
afterEach(() => vi.unstubAllGlobals());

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
});
