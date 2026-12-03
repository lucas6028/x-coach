// The live cues as pre-recorded neural-voice clips (public/voice/<lang>/<clip>.mp3, rendered by
// scripts/voice/make_live_cue_clips.py). The record screen says a tiny fixed vocabulary, so it is
// recorded once instead of left to the device's speech synthesiser — which on many browsers
// (Brave, most phones) only has a robotic voice.
//
// Web Audio rather than <audio> elements: one unlock in the "start" tap covers every later clip
// (mobile browsers otherwise want a gesture per element), and a count and its cue are scheduled
// back to back on the audio clock with no gap.
//
// Everything degrades to "not played": callers (lib/voice.ts) fall back to speech synthesis when
// playClips returns false — no AudioContext, clips still loading, a count past the recorded range.

import type { Lang } from "./i18n";

/** Rep counts with a recording; scripts/voice/make_live_cue_clips.py MAX_COUNT. */
export const MAX_CLIP_COUNT = 30;

export const PHRASE_CLIPS = ["start", "shallow_depth", "excessive_forward_lean", "praise"] as const;

/** A breath between the count and the cue that follows it. */
const GAP_S = 0.08;

type Ctor = typeof AudioContext;

let context: AudioContext | null = null;
const buffers = new Map<string, AudioBuffer>();
const loading = new Map<Lang, Promise<void>>();
let playing: AudioBufferSourceNode[] = [];
let resuming = false;

function audioContext(): AudioContext | null {
  if (context) return context;
  if (typeof window === "undefined") return null;
  const Ctx: Ctor | undefined =
    window.AudioContext ?? (window as unknown as { webkitAudioContext?: Ctor }).webkitAudioContext;
  if (!Ctx) return null;
  try {
    context = new Ctx();
  } catch {
    return null;
  }
  return context;
}

const key = (lang: Lang, clip: string) => `${lang}/${clip}`;

export function clipIds(): string[] {
  return [...PHRASE_CLIPS, ...Array.from({ length: MAX_CLIP_COUNT }, (_, i) => String(i + 1))];
}

/** Fetch and decode one language's clips. Safe to call repeatedly; a failed clip is just absent. */
export function preloadCueClips(lang: Lang): Promise<void> {
  const ctx = audioContext();
  if (!ctx) return Promise.resolve();
  let pending = loading.get(lang);
  if (!pending) {
    pending = Promise.all(
      clipIds().map(async (clip) => {
        try {
          const response = await fetch(`/voice/${lang}/${clip}.mp3`);
          if (!response.ok) return;
          buffers.set(key(lang, clip), await ctx.decodeAudioData(await response.arrayBuffer()));
        } catch {
          /* offline or undecodable: this clip falls back to speech synthesis */
        }
      }),
    ).then(() => undefined);
    loading.set(lang, pending);
  }
  return pending;
}

/** Call from inside a tap: browsers keep audio suspended until a user gesture resumes it. */
export function unlockCueAudio(): void {
  const ctx = audioContext();
  if (!ctx || ctx.state !== "suspended") return;
  // resume() settles a moment after the tap. Until then the context counts as playable: a clip
  // scheduled on a suspended context starts when it resumes, so the "start" call spoken in the
  // same tap is not pushed to the synthesiser.
  resuming = true;
  const settled = () => {
    resuming = false;
  };
  void ctx.resume().then(settled, settled);
}

export function stopClips(): void {
  for (const source of playing) {
    try {
      source.stop();
    } catch {
      /* already ended */
    }
  }
  playing = [];
}

/**
 * Play `clips` back to back, cutting off whatever was playing. All or nothing: returns false —
 * having played nothing — unless every clip is loaded and the context is running.
 */
export function playClips(clips: string[], lang: Lang): boolean {
  const ctx = audioContext();
  if (!ctx || !(ctx.state === "running" || resuming) || clips.length === 0) return false;
  const found = clips.map((clip) => buffers.get(key(lang, clip)));
  if (found.some((buffer) => !buffer)) return false;
  stopClips();
  let at = ctx.currentTime;
  for (const buffer of found as AudioBuffer[]) {
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);
    source.start(at);
    at += buffer.duration + GAP_S;
    playing.push(source);
  }
  return true;
}

/** Test seam: forget the context and everything decoded with it. */
export function resetCueAudio(): void {
  stopClips();
  context = null;
  resuming = false;
  buffers.clear();
  loading.clear();
}
