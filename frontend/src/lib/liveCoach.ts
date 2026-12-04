// Per-rep coaching while the camera is still running: count each repetition the moment it ends
// and, for Squat, name the one thing to fix on the next one.
//
// THIS IS NOT THE ANALYZER, AND MUST NOT BE READ AS ONE. The report a user gets after recording
// comes from the Python rule detector over a Heavy-tier extraction. This runs on the live overlay's
// Lite landmarks, and notes/mediapipe_complexity_squat_verdicts.md measured Lite and Heavy
// agreeing on the squat verdict for only 20 of 40 clips. Hence two restrictions:
//   - only the two rules that reduce to a single per-rep number are ported (depth, trunk lean);
//     knees_inward / knees_forward / heel_rise stay report-only;
//   - the UI labels the cues as live hints and the report stays the verdict.
//
// Depth takes EITHER of the detector's two axes, exactly as the detector does. It first needed
// both, which went silent on the commonest shallow squat — knees past 105 degrees of bend but the
// hip still well above them — while the report for the same clip said "Shallow Depth".
//
// Thresholds are squat.py's own (rule_shallow_depth, rule_forward_lean) — change them there first.
//
// WHY NOT repSegmentation.segmentReps. That one needs the whole clip: its hysteresis band is the
// 5th/95th percentile of the finished signal. A rep that must be announced as it ends has no
// finished signal, so this is a streaming state machine over the same per-movement rep signal
// (repSignal.REP_SPECS), with a band measured from the rep's own top and valley.
//
// ONE SHAPE FOR EVERY MOVEMENT. Seven movements count live today (repSignal.RepSpec.live says
// which and why the rest wait); all of them run this one machine. The machine wants "high at rest,
// dips at the effort peak". Each movement's signal is oriented into that shape first (`liveOriented`): a `max`-polarity movement
// is negated, a rectified one is folded with |x| first, and a `flexed` movement (Deadlift, which
// rests on the floor) is flipped again — otherwise the counter would fire as the NEXT pull reaches
// lockout, and the last rep of every set would never be counted.

import { repSpec, VISIBILITY_THRESHOLD, type RepSpec, type SignalLandmark } from "./repSignal";

export type LiveCueId = "shallow_depth" | "excessive_forward_lean";

export interface LiveRepEvent {
  /** 1-based count of completed reps, this one included. */
  rep: number;
  /** The single most important thing to fix, or null for a rep with nothing to say. */
  cue: LiveCueId | null;
  /** A clean rep straight after a cued one: the correction landed, so say so. */
  praise: boolean;
}

export interface LiveCoach {
  /** Feed one frame's landmarks; returns an event on the frame a repetition completes. */
  push(landmarks: SignalLandmark[] | null | undefined, timeMs: number): LiveRepEvent | null;
}

/** Fraction of the excursion that must be recovered for the rep to count as finished
 *  (repSegmentation.EXIT_FRACTION, applied to this rep's own range). */
export const EXIT_FRACTION = 0.65;
/** A rep in progress is abandoned when the body has been out of frame this long. */
export const LOST_BODY_MS = 1500;
const SMOOTH_WINDOW = 5;

/** squat.py rule_shallow_depth. */
export const SHALLOW_KNEE_ANGLE_DEG = 105;
export const SHALLOW_HIP_MINUS_KNEE_Y = -0.02;
/** squat.py rule_forward_lean, and pose_rule_detector's min_frames (0.20 s) as a duration. */
export const FORWARD_LEAN_DEG = 35;
export const FORWARD_LEAN_MIN_MS = 200;

const LEFT_SHOULDER = 11;
const RIGHT_SHOULDER = 12;
const LEFT_HIP = 23;
const RIGHT_HIP = 24;
const LEFT_KNEE = 25;
const RIGHT_KNEE = 26;

/** geometry.midpoint (dims=2): null unless both points pass the visibility gate. */
function midpoint(lms: SignalLandmark[], a: number, b: number): [number, number] | null {
  const pa = lms[a];
  const pb = lms[b];
  for (const p of [pa, pb]) {
    if (!p || ![p.x, p.y, p.visibility].every(Number.isFinite)) return null;
    if (p.visibility < VISIBILITY_THRESHOLD) return null;
  }
  return [(pa.x + pb.x) / 2, (pa.y + pb.y) / 2];
}

/** raw_frame_metrics' hip_minus_knee_y: negative while the hip is above the knee. */
export function hipMinusKneeY(lms: SignalLandmark[]): number {
  const hip = midpoint(lms, LEFT_HIP, RIGHT_HIP);
  const knee = midpoint(lms, LEFT_KNEE, RIGHT_KNEE);
  return hip && knee ? hip[1] - knee[1] : NaN;
}

/** raw_frame_metrics' torso_lean_deg (geometry.line_angle_from_vertical), in the image plane. */
export function torsoLeanDeg(lms: SignalLandmark[]): number {
  const shoulder = midpoint(lms, LEFT_SHOULDER, RIGHT_SHOULDER);
  const hip = midpoint(lms, LEFT_HIP, RIGHT_HIP);
  if (!shoulder || !hip) return NaN;
  const dx = Math.abs(shoulder[0] - hip[0]);
  const dy = Math.abs(shoulder[1] - hip[1]) + 1e-8;
  return (Math.atan2(dx, dy) * 180) / Math.PI;
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/** Movements whose reps can be counted live (repSignal.RepSpec.live says why some cannot). */
export function liveCoachSupports(movement: string): boolean {
  return repSpec(movement)?.live === true;
}

/** The value the machine runs on: high at rest, low at the effort peak. */
export function liveOriented(spec: Pick<RepSpec, "polarity" | "rectify" | "repStart">, raw: number): number {
  const v = spec.rectify ? Math.abs(raw) : raw;
  return (spec.polarity === "max") !== (spec.repStart === "flexed") ? -v : v;
}

/** Movements that also get form cues, not just a count. */
export function liveCoachHasCues(movement: string): boolean {
  return movement === "Squat";
}

/**
 * The live counter for `movement`, or null when it does not count live. How far the signal must
 * leave the rep's rest end to start a rep is `spec.liveEnter`; anything shorter than
 * `spec.minRepSeconds` is a landmark blip, not a rep.
 *
 * `spec` defaults to the movement's own; tests pass a copy with `live: true` to exercise the
 * machine on a movement whose live count is held back.
 */
export function createLiveCoach(movement: string, spec: RepSpec | null = repSpec(movement)): LiveCoach | null {
  if (!spec || !spec.live) return null;
  const enterDrop = spec.liveEnter;
  const withCues = liveCoachHasCues(movement);

  const recent: number[] = [];
  let phase: "up" | "down" = "up";
  let top = -Infinity;
  let valley = Infinity;
  let downStartedAt = 0;
  let lastValidAt = 0;
  let reps = 0;
  let previousCue: LiveCueId | null = null;
  // Per-rep evidence, reset on every descent.
  let deepestHipMinusKnee = -Infinity;
  let leanSince: number | null = null;
  let leanSustained = false;

  const reset = () => {
    phase = "up";
    top = -Infinity;
    recent.length = 0;
  };

  const cueForRep = (): LiveCueId | null => {
    if (!withCues) return null;
    // Either axis, as rule_shallow_depth: the knees never bent past the angle, or the hip never
    // came down to knee height. A hip line that was never measurable says nothing either way.
    const hipStayedHigh = Number.isFinite(deepestHipMinusKnee) && deepestHipMinusKnee < SHALLOW_HIP_MINUS_KNEE_Y;
    if (valley > SHALLOW_KNEE_ANGLE_DEG || hipStayedHigh) return "shallow_depth";
    return leanSustained ? "excessive_forward_lean" : null;
  };

  return {
    push(landmarks, timeMs) {
      const raw = liveOriented(spec, spec.signal(landmarks));
      if (!landmarks || !Number.isFinite(raw)) {
        // Walking out of frame mid-rep must not leave a descent open forever, nor let the stale
        // top define the next rep.
        if (timeMs - lastValidAt > LOST_BODY_MS) reset();
        leanSince = null;
        return null;
      }
      lastValidAt = timeMs;
      recent.push(raw);
      if (recent.length > SMOOTH_WINDOW) recent.shift();
      const value = median(recent);

      if (phase === "up") {
        top = Math.max(top, value);
        if (top - value < enterDrop) return null;
        phase = "down";
        valley = value;
        downStartedAt = timeMs;
        deepestHipMinusKnee = -Infinity;
        leanSince = null;
        leanSustained = false;
      }

      valley = Math.min(valley, value);
      if (withCues) {
        const depth = hipMinusKneeY(landmarks);
        if (Number.isFinite(depth)) deepestHipMinusKnee = Math.max(deepestHipMinusKnee, depth);
        if (torsoLeanDeg(landmarks) > FORWARD_LEAN_DEG) {
          leanSince ??= timeMs;
          if (timeMs - leanSince >= FORWARD_LEAN_MIN_MS) leanSustained = true;
        } else {
          leanSince = null;
        }
      }

      if (value < valley + EXIT_FRACTION * (top - valley)) return null;
      phase = "up";
      top = value;
      if (timeMs - downStartedAt < spec.minRepSeconds * 1000) return null;

      reps += 1;
      const cue = cueForRep();
      const praise = cue === null && previousCue !== null;
      previousCue = cue;
      return { rep: reps, cue, praise };
    },
  };
}
