// Spoken coaching cues for the record screen, and the one on/off preference for them.
//
// A cue is played from a pre-recorded neural-voice clip when there is one (lib/cueAudio.ts) and
// otherwise read by the browser's own speech synthesis (Web Speech API) — a count past the
// recorded range, clips that have not loaded, a browser without Web Audio.
//
// Every function is a silent no-op where neither exists (jsdom, some in-app WebViews), so callers
// never branch on support themselves.

import { playClips, stopClips } from "./cueAudio";
import type { Lang } from "./i18n";

const KEY = "xcoach.voiceFeedback";

/** BCP-47 tags the synthesiser picks a voice by. zh-TW, not zh-CN: the app's copy is Traditional. */
const SPEECH_LANG: Record<Lang, string> = { en: "en-US", "zh-Hant": "zh-TW" };

/** Which installed voices can read each language; Android reports Taiwan Mandarin as cmn-Hant-TW. */
const VOICE_LANG: Record<Lang, RegExp> = {
  en: /^en([-_]|$)/i,
  "zh-Hant": /^(zh|cmn)[-_](hant[-_])?tw/i,
};

/** Slightly brisk: a cue has to finish before the next rep does. */
const RATE = 1.1;

function synthSupported(): boolean {
  return (
    typeof window !== "undefined" &&
    "speechSynthesis" in window &&
    typeof window.SpeechSynthesisUtterance === "function"
  );
}

/** Whether this browser can make the cues heard at all — by clip or by synthesiser. */
export function voiceSupported(): boolean {
  return synthSupported() || (typeof window !== "undefined" && "AudioContext" in window);
}

/** On unless the user turned it off — the record screen carries a mute button beside the cue. */
export function loadVoiceEnabled(): boolean {
  return localStorage.getItem(KEY) !== "off";
}

export function saveVoiceEnabled(enabled: boolean): void {
  localStorage.setItem(KEY, enabled ? "on" : "off");
}

/**
 * How human a voice sounds, judged by its name — the API exposes no quality field. 0 means "not
 * known to beat the browser's default", so the default stands.
 */
function voiceQuality(voice: SpeechSynthesisVoice): number {
  const name = voice.name;
  let score = 0;
  if (/natural|neural/i.test(name)) score = 4; // Edge's neural voices
  else if (/^google|online|premium|enhanced|siri/i.test(name)) score = 3;
  if (score === 0) return 0;
  if (/\b(ava|andrew|emma|brian)/i.test(name)) score += 0.2; // the newest of Edge's en-US set
  if (/^en[-_]us$/i.test(voice.lang)) score += 0.1;
  return score;
}

/**
 * The most natural installed voice for `lang`, or null to leave the choice to the browser.
 *
 * The browser's default for a language is usually the oldest, most robotic local voice (Microsoft
 * Hanhan / David on Windows) even when a neural one is installed beside it. Network voices are
 * skipped offline, where they fail silently.
 */
export function pickVoice(voices: SpeechSynthesisVoice[], lang: Lang, online = true): SpeechSynthesisVoice | null {
  let best: SpeechSynthesisVoice | null = null;
  let bestScore = 0;
  for (const voice of voices) {
    if (!VOICE_LANG[lang].test(voice.lang)) continue;
    if (!online && !voice.localService) continue;
    const score = voiceQuality(voice);
    if (score > bestScore) {
      best = voice;
      bestScore = score;
    }
  }
  return best;
}

/**
 * Sentence-sized pieces. Chrome's network voices go silent about 15 s into a single utterance;
 * queued sentences each stay well under it.
 */
function sentences(text: string): string[] {
  return text.match(/[^.!?。！？]+[.!?。！？]*\s*/g)?.map((s) => s.trim()).filter(Boolean) ?? [text];
}

/**
 * Say `text` now, cutting off whatever is still being said.
 *
 * Interrupting rather than queueing is deliberate: a cue about rep 3 that plays during rep 5 is
 * worse than no cue. Returns whether anything was handed to the synthesiser.
 */
export function speak(text: string, lang: Lang): boolean {
  if (!text.trim() || !synthSupported() || !loadVoiceEnabled()) return false;
  stopClips();
  const synth = window.speechSynthesis;
  const voice = pickVoice(synth.getVoices?.() ?? [], lang, navigator.onLine !== false);
  synth.cancel();
  for (const part of sentences(text)) {
    const utterance = new window.SpeechSynthesisUtterance(part);
    utterance.lang = voice?.lang ?? SPEECH_LANG[lang];
    if (voice) utterance.voice = voice;
    utterance.rate = RATE;
    synth.speak(utterance);
  }
  return true;
}

/**
 * Say a cue: the recorded `clips` back to back if every one is ready, else `text` through the
 * synthesiser. Interrupts whatever is being said either way.
 */
export function speakCue(clips: string[], text: string, lang: Lang): boolean {
  if (!loadVoiceEnabled()) return false;
  if (playClips(clips, lang)) {
    if (synthSupported()) window.speechSynthesis.cancel();
    return true;
  }
  return speak(text, lang);
}

export function cancelSpeech(): void {
  stopClips();
  if (synthSupported()) window.speechSynthesis.cancel();
}

// Chrome fills its voice list asynchronously; asking once at load means it is ready by the first cue.
if (synthSupported()) window.speechSynthesis.getVoices?.();
