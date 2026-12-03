// What the voice says. Pure text assembly, kept apart from lib/voice.ts (the synthesiser) so the
// wording is testable without one.

import type { Analysis } from "../api";
import { faultLabel, type Lang, type TFunc } from "./i18n";
import type { LiveRepEvent } from "./liveCoach";
import { movementMistakes } from "./movementMistakes";

/** The most faults named in one readout; a longer list is not followed by ear. */
const MAX_SPOKEN_FAULTS = 3;

/** One finished rep: the count, then at most one thing — a cue, or praise for having fixed it. */
export function repSpeech(event: LiveRepEvent, t: TFunc): string {
  const count = String(event.rep);
  if (event.cue) return `${count}, ${t(`live.cue.${event.cue}`)}`;
  if (event.praise) return `${count}, ${t("live.praise")}`;
  return count;
}

/**
 * The spoken version of a finished analysis: how many faults, which (worst first), and the single
 * first correction for the worst — the same fix the movement page lists for that fault.
 */
export function analysisSpeech(analysis: Analysis, lang: Lang, t: TFunc): string {
  const mistakes = movementMistakes(analysis.movement ?? "Squat");
  // A name the listener's language can pronounce: the movement page's title for the fault, else
  // the fault.<id> label, else the detector's English name. (The on-screen cards key faultLabel on
  // fault_name, which has no zh-Hant entries — fine to read, not to hand a zh-TW voice.)
  const spokenName = (id: string, fallback: string) => {
    const label = faultLabel(t, id);
    return mistakes.find((m) => m.id === id)?.title[lang] ?? (t(`fault.${id}`) === label ? label : fallback);
  };
  const worst = new Map<string, { name: string; severity: number }>();
  for (const d of analysis.detections) {
    const seen = worst.get(d.fault_id);
    if (!seen || d.severity > seen.severity) {
      worst.set(d.fault_id, { name: spokenName(d.fault_id, d.fault_name), severity: d.severity });
    }
  }
  if (worst.size === 0) return t("voice.summary.none");

  const ranked = [...worst.entries()].sort((a, b) => b[1].severity - a[1].severity);
  const names = ranked.slice(0, MAX_SPOKEN_FAULTS).map(([, f]) => f.name).join(t("voice.summary.sep"));
  const parts = [
    t(worst.size === 1 ? "voice.summary.one" : "voice.summary.many", { n: worst.size, names }),
  ];
  const fix = mistakes.find((m) => m.id === ranked[0][0])?.fixes[lang][0];
  if (fix) parts.push(t("voice.summary.fix", { fix }));
  return parts.join(" ");
}
