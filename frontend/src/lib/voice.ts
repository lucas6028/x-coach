// Spoken coaching cues, via the browser's own speech synthesis (Web Speech API): no network, no
// key, no backend. Two callers — the live per-rep cues in RecordPanel and the readout of a finished
// analysis in App — and one preference shared by both.
//
// Every function is a silent no-op where synthesis does not exist (jsdom, some in-app WebViews),
// so callers never branch on support themselves.

import type { Lang } from "./i18n";

const KEY = "xcoach.voiceFeedback";

/** BCP-47 tags the synthesiser picks a voice by. zh-TW, not zh-CN: the app's copy is Traditional. */
const SPEECH_LANG: Record<Lang, string> = { en: "en-US", "zh-Hant": "zh-TW" };

/** Slightly brisk: a cue has to finish before the next rep does. */
const RATE = 1.1;

export function voiceSupported(): boolean {
  return (
    typeof window !== "undefined" &&
    "speechSynthesis" in window &&
    typeof window.SpeechSynthesisUtterance === "function"
  );
}

/** On unless the user turned it off — the record screen carries a mute button beside the cue. */
export function loadVoiceEnabled(): boolean {
  return localStorage.getItem(KEY) !== "off";
}

export function saveVoiceEnabled(enabled: boolean): void {
  localStorage.setItem(KEY, enabled ? "on" : "off");
}

/**
 * Say `text` now, cutting off whatever is still being said.
 *
 * Interrupting rather than queueing is deliberate: a cue about rep 3 that plays during rep 5 is
 * worse than no cue. Returns whether anything was handed to the synthesiser.
 */
export function speak(text: string, lang: Lang): boolean {
  if (!text.trim() || !voiceSupported() || !loadVoiceEnabled()) return false;
  const utterance = new window.SpeechSynthesisUtterance(text);
  utterance.lang = SPEECH_LANG[lang];
  utterance.rate = RATE;
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(utterance);
  return true;
}

export function cancelSpeech(): void {
  if (voiceSupported()) window.speechSynthesis.cancel();
}
