// Client-side pose extraction: decode a recorded/uploaded clip frame-by-frame, run MediaPipe,
// and emit pose JSON byte-compatible with src/pose/process_videos.py so the backend detector is
// untouched. The pure serializer (landmarksToFrame) is unit-tested; the <video>/WASM glue in
// extractPoseWithReps (and the sampleFrames helper it shares with the coarse pass) is impure and
// coverage-excluded like the other detector boundaries. Duration recovery moved out to
// ./mediaDuration (thumbnail capture needs it without the pose bundle) and per-frame inference
// runs through ./poseInference, which keeps MediaPipe off the main thread when the browser allows.
import { resolveDuration } from "./mediaDuration";
import { createPoseInferenceRunner, type PoseInferenceRunner } from "./poseInference";
import type { PoseTier } from "./poseTier";
import { LIVE_OVERLAY_TIER } from "./poseTier";
import { TS_REP_SIGNALS, centeredMedian, type SignalLandmark } from "./repSignal";
import { segmentReps, selectReps } from "./repSegmentation";
import {
  COARSE_SMOOTH_WINDOW, COARSE_STRIDE, CANONICAL_FPS, coarseBand, frameIndexAt, mergeSpans,
  refineWindow, spanForRep, spanFrameIndices, type FrameSpan, type Refinement,
} from "./repSpans";

const LANDMARK_COUNT = 33;
export const MAX_POSE_ANALYSIS_DURATION_SECONDS = 90;

export function assertPoseAnalysisDuration(duration: number): void {
  if (duration > MAX_POSE_ANALYSIS_DURATION_SECONDS) {
    throw new Error(`Videos longer than ${MAX_POSE_ANALYSIS_DURATION_SECONDS} seconds cannot be analyzed.`);
  }
}

// Worker structured-clone results from some WebViews can omit optional fields. Never serialize a
// partial landmark: JSON.stringify would drop that key and the server would reject the payload.
interface MpLandmark { x?: number; y?: number; z?: number; visibility?: number }
export interface PoseJsonLandmark { x: number; y: number; z: number; visibility: number }
export interface PoseJsonFrame {
  frame_index: number;
  landmarks: PoseJsonLandmark[] | null;
  world_landmarks: PoseJsonLandmark[] | null;
}
export interface PoseJson {
  metadata: { fps: number; width: number; height: number; total_frames: number };
  frames: PoseJsonFrame[];
}

const isFiniteCoordinate = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value);

const toPts = (lms?: MpLandmark[]): PoseJsonLandmark[] | null => {
  if (!lms || lms.length < LANDMARK_COUNT) return null;
  if (!lms.every((l) =>
    isFiniteCoordinate(l.x) &&
    isFiniteCoordinate(l.y) &&
    isFiniteCoordinate(l.z) &&
    (l.visibility === undefined || isFiniteCoordinate(l.visibility))
  )) return null;
  return lms.map((l) => ({ x: l.x!, y: l.y!, z: l.z!, visibility: l.visibility ?? 0 }));
};

export function landmarksToFrame(
  frameIndex: number,
  landmarks?: MpLandmark[],
  worldLandmarks?: MpLandmark[]
): PoseJsonFrame {
  return { frame_index: frameIndex, landmarks: toPts(landmarks), world_landmarks: toPts(worldLandmarks) };
}

export type RepsFallback =
  | "no_reps_detected" | "only_partial_reps" | "segmentation_disabled" | null;

export interface RepSegment {
  index: number;
  start_frame: number;
  end_frame: number;
  partial: boolean;
  analyzed: boolean;
  refined: Refinement;
}

export interface RepsPlan {
  max_reps: number;
  fallback: RepsFallback;
  segments: RepSegment[];
}

/**
 * Decide which frames to extract densely (spec §2.1, §4.1).
 *
 * EVERY fallback returns the WHOLE clip as one span. Sending a sparse frame list with no windows
 * would leave the backend to segment data that does not exist, and reporting a segmentation
 * failure as "no faults found" is the failure mode this codebase refuses (mediaDuration's
 * `resolveDuration` applies the same rule to decoding). Not saving time is the correct trade.
 */
export function planReps(
  coarseSignal: number[], maxReps: number, lastFrameIndex: number, movement: string
): { plan: RepsPlan; spans: FrameSpan[] } {
  const wholeClip: FrameSpan[] = [{ start: 0, end: lastFrameIndex }];
  const fallbackPlan = (fallback: RepsFallback, segments: RepSegment[] = []) =>
    ({ plan: { max_reps: maxReps, fallback, segments }, spans: wholeClip });

  // NOT `movement in TS_REP_SIGNALS`: `in` walks the prototype chain, so a movement named
  // "toString" or "constructor" would pass the guard and then be called as a signal function,
  // producing garbage instead of the segmentation_disabled fallback this guard exists to give it.
  if (!Object.prototype.hasOwnProperty.call(TS_REP_SIGNALS, movement)) {
    return fallbackPlan("segmentation_disabled");
  }

  const smoothed = centeredMedian(coarseSignal, COARSE_SMOOTH_WINDOW);
  const reps = segmentReps(smoothed, { fps: CANONICAL_FPS / COARSE_STRIDE });
  if (reps.length === 0) return fallbackPlan("no_reps_detected");
  if (reps.every((rep) => rep.partial)) {
    // A tightly-trimmed single-rep clip looks like this; analysing it whole is correct for it.
    return fallbackPlan("only_partial_reps");
  }

  const analyzed = new Set(selectReps(reps, maxReps).map((rep) => rep.index));
  const segments: RepSegment[] = reps.map((rep) => ({
    index: rep.index,
    start_frame: rep.start * COARSE_STRIDE,
    end_frame: Math.min(lastFrameIndex, rep.end * COARSE_STRIDE),
    partial: rep.partial,
    analyzed: analyzed.has(rep.index),
    refined: false, // upgraded by refineSegments once the dense signal exists
  }));

  const spans = mergeSpans(
    reps.filter((rep) => analyzed.has(rep.index))
        .map((rep) => spanForRep(smoothed, rep, lastFrameIndex))
  );
  return { plan: { max_reps: maxReps, fallback: null, segments }, spans };
}

/**
 * Replace each analyzed segment's coarse boundary with the one the dense signal gives (§2.1.1).
 *
 * `coarseSignal` is here for its BAND, not its samples: a span holds about one repetition's worth
 * of samples, and percentiles taken over that narrow a slice shift the hysteresis band and move
 * the boundary with it. Measured on 46 clips — per-span percentiles refine 92.9% of reps exactly
 * (p95 15.3 frames, max 46); the same spans given the coarse pass's whole-clip range refine 98.6%
 * exactly (p95 0, max 1). The coarse pass covers the whole clip, which is why that range exists to
 * be handed over at all.
 */
export function refineSegments(
  plan: RepsPlan, spans: FrameSpan[], denseSignal: (number | undefined)[],
  lastFrameIndex: number, coarseSignal: number[]
): RepsPlan {
  if (plan.fallback !== null) return plan;
  // Squat's defaults; a movement with rep knobs would pass its own, and coarseBand orients
  // internally so the band lands in the same space segmentReps compares against.
  //
  // SMOOTHED, not raw: `planReps` (above) derives every rep boundary — and REP_PADDING_FRAMES's
  // 98.6% coverage figure was measured — from `centeredMedian(coarseSignal, COARSE_SMOOTH_WINDOW)`,
  // not the raw decimated signal. tests/test_coarse_segmentation_corpus.py's `coarse_band` is built
  // the same smoothed way. Handing coarseBand the raw signal here would derive the refinement band
  // from a different array than the one the corpus test (and REP_PADDING_FRAMES) certify, even
  // though both are called `coarseSignal` — a certification gap, not (as measured) a numeric one.
  const band = coarseBand(centeredMedian(coarseSignal, COARSE_SMOOTH_WINDOW));
  const segments = plan.segments.map((segment) => {
    if (!segment.analyzed) return segment;
    const coarse = { start: segment.start_frame, end: segment.end_frame };
    const span = spans.find((s) => s.start <= coarse.start && coarse.end <= s.end)
      ?? spans.find((s) => s.start <= coarse.end && coarse.start <= s.end);
    if (!span) return segment;
    const { start, end, refined } =
      refineWindow(denseSignal, span, coarse, CANONICAL_FPS, lastFrameIndex, band);
    return { ...segment, start_frame: start, end_frame: end, refined };
  });
  return { ...plan, segments: clampAgainstNeighbours(segments) };
}

/**
 * Enforce non-overlap between adjacent segments after refinement (spec §2.1.1 clamps a rep's
 * boundary to its OWN span, but nothing upstream of this clamps it against its NEIGHBOURS).
 *
 * Analyzed reps get dense-accurate boundaries; unanalyzed reps keep the coarse ones, whose error
 * against the dense truth runs up to p95 15 / max 45 frames (repSpans.REP_PADDING_FRAMES). Nothing
 * stops a refined `end_frame` from reaching or passing the next segment's (possibly still-coarse)
 * `start_frame` — which would trip `_validate_reps`' overlap check on the backend and 400 the whole
 * analysis. Mirrors `finalize`'s rule inside repSegmentation.ts: when two windows would share
 * ground, the EARLIER one gives it up, computed left-to-right so a chain of overlaps resolves in
 * one pass regardless of which side moved.
 *
 * DELIBERATELY does not touch `refined` when a clamp fires: that field stays whatever
 * `refineWindow` reported (`true`/`false`/`"clipped"`) even though the boundary it describes has
 * since moved. It is a write-only diagnostic (`_validate_reps` never lets it affect scoring — see
 * the whole-branch review's item 8), and a clamp is expected to be rare and small (a handful of
 * frames at most against reps that are themselves tens of frames long), so a stale label there is
 * lower cost than adding a fourth `Refinement` value with no consumer.
 */
function clampAgainstNeighbours(segments: RepSegment[]): RepSegment[] {
  const clamped = segments.map((s) => ({ ...s }));
  for (let i = 0; i + 1 < clamped.length; i += 1) {
    if (clamped[i].end_frame >= clamped[i + 1].start_frame) {
      clamped[i].end_frame = Math.max(clamped[i].start_frame, clamped[i + 1].start_frame - 1);
    }
  }
  return clamped;
}

/* c8 ignore start — <video>/requestVideoFrameCallback/WASM glue, unrunnable under jsdom */

// T3 (spec §3, §2.4) needs real wall-clock numbers for the coarse pass, the dense pass, and each
// model load, to decide whether reusing the live overlay's landmarks is worth the complexity.
// Off by default and read once per call (not per frame): a normal analysis pays one localStorage
// read and zero console output. A developer opts in from devtools with
// `localStorage.setItem("xcoach.repSignalTiming", "1")` before recording/uploading a clip, then
// reads the five numbers straight out of the console — see notes/rep_segmentation_sp2_measurements.md.
const TIMING_STORAGE_KEY = "xcoach.repSignalTiming";

function timingEnabled(): boolean {
  return typeof localStorage !== "undefined" && localStorage.getItem(TIMING_STORAGE_KEY) === "1";
}

function logTiming(label: string, ms: number): void {
  // eslint-disable-next-line no-console -- the opt-in diagnostic path this whole block exists for.
  console.log(`[repSignalTiming] ${label}: ${ms.toFixed(1)}ms`);
}

/** Seek to each frame_index in turn and run the landmarker. Shared by both passes. */
async function sampleFrames(
  video: HTMLVideoElement,
  runner: PoseInferenceRunner,
  frameIndices: number[],
  onProgress?: (p: number) => void
): Promise<PoseJsonFrame[]> {
  const out: PoseJsonFrame[] = [];
  const timing = timingEnabled();
  let seekMs = 0, detectMs = 0;
  for (let n = 0; n < frameIndices.length; n += 1) {
    const index = frameIndices[n];
    const t = index / CANONICAL_FPS;
    const t0 = timing ? performance.now() : 0;
    video.currentTime = t;
    await new Promise<void>((r) => { video.onseeked = () => r(); });
    const t1 = timing ? performance.now() : 0;
    const result = await runner.detect(video, Math.round(t * 1000));
    if (timing) { seekMs += t1 - t0; detectMs += performance.now() - t1; }
    out.push(landmarksToFrame(index, result.landmarks ?? undefined, result.worldLandmarks ?? undefined));
    onProgress?.((n + 1) / frameIndices.length);
  }
  if (timing) {
    logTiming(`  ${frameIndices.length} frames, seek`, seekMs);
    logTiming(`  ${frameIndices.length} frames, detect`, detectMs);
  }
  return out;
}

// The coarse pass is a fixed fraction of reported progress; the dense pass gets what's left.
// Named and single-sourced so the two shares cannot drift apart under independent edits.
const COARSE_PROGRESS_SHARE = 0.3;
const DENSE_PROGRESS_SHARE = 1 - COARSE_PROGRESS_SHARE;

/**
 * Two-pass extraction: find the reps cheaply, then measure only the selected ones (spec §2.1).
 *
 * Two passes are FORCED, not chosen: selectReps takes first/middle/last, so the total rep count
 * must be known before selecting, and no single streaming pass can know it. "Just take the first
 * three" is the failure SP1 rejected by name — fatigue breakdown shows up in the LAST rep.
 *
 * The returned pose JSON is FULL LENGTH with `landmarks: null` outside the extracted spans, which
 * keeps RepWindow positions equal to frame_index and frame_metrics one row per frame (spec §2.2).
 */
export async function extractPoseWithReps(
  blob: Blob,
  tier: PoseTier,
  movement: string,
  maxReps: number,
  onProgress?: (p: number) => void
): Promise<{ pose: PoseJson; reps: RepsPlan }> {
  const timing = timingEnabled();
  const totalStart = timing ? performance.now() : 0;
  const url = URL.createObjectURL(blob);
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  const metadataReady = new Promise<void>((res, rej) => {
    video.onloadedmetadata = () => res();
    video.onerror = () => rej(new Error("Could not decode the video."));
  });
  metadataReady.catch(() => undefined);
  video.src = url;

  const coarseLoadStart = timing ? performance.now() : 0;
  // The dense model starts loading NOW, alongside the coarse one, instead of after the coarse pass:
  // its download, WASM start-up and graph build then overlap work that has to happen anyway rather
  // than adding to the wait. Both models were already alive at the same time before this (the
  // coarse runner is only closed in the outer `finally`), so peak memory is unchanged. Still its
  // own instance, for the timestamp reason spelled out at pass 2 below.
  const denseLoadStart = coarseLoadStart;
  const denseLoad = createPoseInferenceRunner(tier);
  if (timing) {
    void denseLoad.then(
      () => logTiming("dense model load (overlapped)", performance.now() - denseLoadStart),
      () => undefined
    );
  }
  // Every exit below closes whatever `denseLoad` produced, including the exits that never reach
  // pass 2 (an over-long clip, a decode error), so an early failure cannot leak a GPU context.
  const closeDense = () => { void denseLoad.then((runner) => runner.close(), () => undefined); };
  let coarseLandmarker: PoseInferenceRunner;
  try {
    coarseLandmarker = await createPoseInferenceRunner(LIVE_OVERLAY_TIER);
  } catch (e) {
    closeDense();
    URL.revokeObjectURL(url);
    throw e;
  }
  if (timing) logTiming("coarse model load", performance.now() - coarseLoadStart);
  try {
    await metadataReady;
    const duration = await resolveDuration(video);
    // Before either pass, not after: a clip over the cap is refused for free rather than after a
    // full coarse sweep the user waits through and then sees thrown away.
    assertPoseAnalysisDuration(duration);
    const lastFrameIndex = Math.max(0, frameIndexAt(duration) - 1);

    // Pass 1 — coarse. Lite, every COARSE_STRIDE-th frame, only to locate repetitions.
    const coarseIndices: number[] = [];
    for (let i = 0; i <= lastFrameIndex; i += COARSE_STRIDE) coarseIndices.push(i);
    const coarsePassStart = timing ? performance.now() : 0;
    const coarseFrames = await sampleFrames(video, coarseLandmarker, coarseIndices,
      (p) => onProgress?.(p * COARSE_PROGRESS_SHARE));
    if (timing) logTiming("coarse pass", performance.now() - coarsePassStart);
    const signal = TS_REP_SIGNALS[movement];
    const coarseSignal = coarseFrames.map((f) =>
      signal ? signal(f.landmarks as SignalLandmark[] | null) : NaN);
    const { plan, spans } = planReps(coarseSignal, maxReps, lastFrameIndex, movement);

    // Pass 2 — dense, at the user's tier, over the padded spans only. ALWAYS a fresh instance,
    // even when tier === LIVE_OVERLAY_TIER ("Lite" is a real user-selectable analysis tier, not
    // just the live-overlay default): the runner builds MediaPipe with runningMode: "VIDEO", and
    // MediaPipe requires the timestamp passed to detectForVideo to increase monotonically on a
    // given instance. The coarse pass runs the whole clip and its last call is near the final
    // frame; the dense pass then starts again at the first selected rep, an EARLIER frame — a
    // decrease on a shared instance. That is not a rare edge case: it fires on essentially every
    // Lite-tier clip where segmentation succeeds, because the selected reps almost never start at
    // frame 0. A shared incrementing counter would dodge the monotonicity error but is not the
    // fix — VIDEO mode can use the delta between calls, so a synthetic counter would change what
    // the model computes relative to the real milliseconds `sampleFrames` passes today; that
    // trades a loud failure for a silent divergence between the coarse and dense passes. Two real
    // instances keep both passes on real, ascending, per-instance timestamps. The cost is one
    // extra model load when the analysis tier happens to be Lite — see Task 12 for where that
    // gets quantified.
    const denseIndices = spanFrameIndices(spans);
    const denseWaitStart = timing ? performance.now() : 0;
    const denseLandmarker = await denseLoad;
    if (timing) logTiming("dense model wait after coarse pass", performance.now() - denseWaitStart);
    const densePassStart = timing ? performance.now() : 0;
    const denseFrames = await sampleFrames(video, denseLandmarker, denseIndices,
      (p) => onProgress?.(COARSE_PROGRESS_SHARE + p * DENSE_PROGRESS_SHARE));
    if (timing) logTiming("dense pass", performance.now() - densePassStart);

    // Full-length frame list: extracted frames in place, `null` landmarks everywhere else.
    const byIndex = new Map(denseFrames.map((f) => [f.frame_index, f]));
    const frames: PoseJsonFrame[] = [];
    for (let i = 0; i <= lastFrameIndex; i += 1) {
      frames.push(byIndex.get(i) ?? landmarksToFrame(i, undefined, undefined));
    }

    const denseSignal: (number | undefined)[] = new Array(lastFrameIndex + 1).fill(undefined);
    if (signal) {
      for (const frame of denseFrames) {
        denseSignal[frame.frame_index] = signal(frame.landmarks as SignalLandmark[] | null);
      }
    }
    onProgress?.(1);
    // Total covers both passes and both model loads, for comparison against the pre-SP2 single-pass
    // baseline (spec §2.4's "did this get faster overall" question) — checkout main for that side.
    if (timing) logTiming("total", performance.now() - totalStart);
    return {
      pose: {
        metadata: {
          fps: CANONICAL_FPS, width: video.videoWidth, height: video.videoHeight,
          total_frames: frames.length,
        },
        frames,
      },
      reps: refineSegments(plan, spans, denseSignal, lastFrameIndex, coarseSignal),
    };
  } finally {
    coarseLandmarker.close();
    closeDense();
    URL.revokeObjectURL(url);
    // Release the decoder, not just the URL: the thumbnail capture opens a second element on the
    // same clip right after this returns, and iOS caps how many video decoders a page may hold.
    video.removeAttribute("src");
    video.load();
  }
}
/* c8 ignore stop */
