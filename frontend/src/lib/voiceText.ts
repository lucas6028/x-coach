// What the voice says for a finished rep. Pure assembly, kept apart from lib/voice.ts (playback)
// so the wording is testable without audio.

import { MAX_CLIP_COUNT } from "./cueAudio";
import type { TFunc } from "./i18n";
import type { LiveRepEvent } from "./liveCoach";

/** One finished rep: the count, then at most one thing — a cue, or praise for having fixed it. */
export function repSpeech(event: LiveRepEvent, t: TFunc): string {
  const count = String(event.rep);
  if (event.cue) return `${count}, ${t(`live.cue.${event.cue}`)}`;
  if (event.praise) return `${count}, ${t("live.praise")}`;
  return count;
}

/**
 * The same utterance as recorded clips (lib/cueAudio.ts), or [] when the count has no recording —
 * the whole line then goes to the synthesiser, rather than switching voice between count and cue.
 */
export function repClips(event: LiveRepEvent): string[] {
  if (event.rep > MAX_CLIP_COUNT) return [];
  const count = String(event.rep);
  if (event.cue) return [count, event.cue];
  return event.praise ? [count, "praise"] : [count];
}
