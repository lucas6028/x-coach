// The 1-D signal a movement's repetitions are found in, computed in the browser (RS-SP2 spec §2.6).
//
// PORTED, NOT REINVENTED. Every function here mirrors a specific Python one, because the backend
// trusts the rep windows this signal produces and would never see a disagreement (spec §2.3, §2.7):
//   avgKneeAngle           <- pose_rule_detector.py:143-144,167
//   pushUpMinElbowAngle    <- pushup.py:473,498 (pushup_compute_raw)
//   lungeMinKneeAngle      <- lunge.py:241,263 (lunge_compute_raw)
//   rowMinElbowAngle       <- row.py:167,191 (row_compute_raw)
//   bicepCurlAvgElbowAngle <- bicep_curl.py:110,138 (bicep_curl_compute_raw); also Overhead Press's
//   sitUpHipAngle          <- situp.py:129,162 (situp_compute_raw); also Shoulder Bridge's
//   avgArmElevation        <- arm_abduction.py:169-174, arm_vw.py (avg_arm_elevation_deg)
//   legAbductionThighTrunk <- leg_abduction.py:234-303 (max_thigh_trunk_deg)
//   deadliftHipAngle       <- deadlift.py:142-191 (hip_angle_deg)
//   jumpingJacksStanceRatio, bandPullApartSpread, highKneeElevationDifference, torsoTwistOffset
//                          <- each module's compute_raw (see the function's own comment)
//   angleDegrees           <- geometry.py:60-73 (angle_degrees, 3-D)
//   visibility gate        <- geometry.py:42-49 (visible_point), threshold 0.50
//   centeredMedian         <- geometry.py:108-119
// The shared fixture pins signal->windows; it does NOT pin that both sides compute the same signal.
// tests/fixtures/rep_signal_golden.json (lib.repSignal.golden.test.ts) does, so change a function
// here only alongside its Python twin, and regenerate that file when you do.

import { DEFAULT_MIN_REP_SECONDS, type Polarity, type RepStart } from "./repSegmentation";

const LANDMARK_COUNT = 33;
/** geometry.py:7 — a landmark at or above this is trusted; below it the point does not exist. */
export const VISIBILITY_THRESHOLD = 0.5;

const LEFT_SHOULDER = 11;
const RIGHT_SHOULDER = 12;
const LEFT_ELBOW = 13;
const RIGHT_ELBOW = 14;
const LEFT_WRIST = 15;
const RIGHT_WRIST = 16;
const LEFT_HIP = 23;
const RIGHT_HIP = 24;
const LEFT_KNEE = 25;
const RIGHT_KNEE = 26;
const LEFT_ANKLE = 27;
const RIGHT_ANKLE = 28;
const LEFT_FOOT_INDEX = 31;
const RIGHT_FOOT_INDEX = 32;

export interface SignalLandmark { x: number; y: number; z: number; visibility: number }

type Point = [number, number, number];

/**
 * geometry.py:42-49. Returns null for an absent, non-finite, or insufficiently visible point.
 *
 * Only the first `dims` coordinates are checked. The validity gate (pose_rule_detector.py:134)
 * uses dims=2 to allow frames where z is missing; angle_degrees uses dims=3 for full 3-D
 * calculation. This separation is critical: a frame may be valid for segmentation but have
 * one ankle's z as NaN, and that frame's metric must come from the other side only.
 */
function visiblePoint(lms: SignalLandmark[], index: number, dims: number = 3): Point | null {
  const lm = lms[index];
  if (!lm) return null;
  const { x, y, z, visibility } = lm;
  // Only check the first `dims` coordinates plus visibility.
  const coords = [x, y, z].slice(0, dims);
  if (![...coords, visibility].every(Number.isFinite)) return null;
  if (visibility < VISIBILITY_THRESHOLD) return null;
  return [x, y, z];
}

/** geometry.py:60-73. The angle at `b` in degrees, in 3-D. NaN when any point is unusable. */
function angleDegrees(lms: SignalLandmark[], a: number, b: number, c: number): number {
  const pa = visiblePoint(lms, a);
  const pb = visiblePoint(lms, b);
  const pc = visiblePoint(lms, c);
  if (!pa || !pb || !pc) return NaN;
  const ba: Point = [pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]];
  const bc: Point = [pc[0] - pb[0], pc[1] - pb[1], pc[2] - pb[2]];
  const norm = (v: Point) => Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  const denominator = norm(ba) * norm(bc);
  if (denominator <= 1e-8) return NaN;
  const dot = ba[0] * bc[0] + ba[1] * bc[1] + ba[2] * bc[2];
  const cosine = Math.min(1, Math.max(-1, dot / denominator));
  return (Math.acos(cosine) * 180) / Math.PI;
}

/** geometry.py:101-105. Mean of the finite entries; NaN when there are none. */
function meanFinite(values: number[]): number {
  const finite = values.filter(Number.isFinite);
  if (finite.length === 0) return NaN;
  return finite.reduce((sum, v) => sum + v, 0) / finite.length;
}

/**
 * geometry.py:108-119. Median over a centred window, NON-FINITE ENTRIES SKIPPED.
 *
 * Skipping rather than propagating is what lets a padded span be smoothed at all: RS-SP2 leaves
 * holes in the frame sequence, and a NaN-propagating median would spread each hole by the window
 * radius. The window simply shrinks instead.
 */
export function centeredMedian(values: number[], window: number): number[] {
  if (values.length === 0) return [];
  const radius = Math.max(0, Math.floor(window / 2));
  return values.map((_, index) => {
    const start = Math.max(0, index - radius);
    const end = Math.min(values.length, index + radius + 1);
    const finite = values.slice(start, end).filter(Number.isFinite).sort((a, b) => a - b);
    if (finite.length === 0) return NaN;
    const mid = Math.floor(finite.length / 2);
    return finite.length % 2 === 1 ? finite[mid] : (finite[mid - 1] + finite[mid]) / 2;
  });
}

/** `min(finite)` as the movement modules write it; NaN when neither side was measurable. */
function minFinite(values: number[]): number {
  const finite = values.filter(Number.isFinite);
  if (finite.length === 0) return NaN;
  return Math.min(...finite);
}

/** One side's angle, as `[a, b, c]` with the angle measured at `b`. */
type Joint = [number, number, number];

const KNEES: Joint[] = [[LEFT_HIP, LEFT_KNEE, LEFT_ANKLE], [RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE]];
const ELBOWS: Joint[] = [
  [LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST], [RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST],
];
const HIPS: Joint[] = [[LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE], [RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE]];

/**
 * The shape every movement's compute_raw shares: if ANY `required` landmark fails the gate the
 * frame is `valid=False` and carries no metrics at all, otherwise the two sides' angles are
 * reduced to one value. The gate is per movement and is not just the joints the angle reads (Push-up
 * requires the ankles, Lunge the toes), so a port that gated on the angle's own landmarks alone
 * would measure frames Python refuses.
 *
 * The gate uses dims=2 (`visible_point(points, index, dims=2)` in every module) so a NaN z passes
 * it, while `angleDegrees` uses dims=3 — such a frame is valid but that side's angle is NaN, and
 * the value comes from the other side only.
 */
function gatedAngles(
  landmarks: SignalLandmark[] | null | undefined,
  required: number[],
  joints: Joint[],
  reduce: (values: number[]) => number
): number {
  if (!landmarks || landmarks.length < LANDMARK_COUNT) return NaN;
  if (required.some((index) => visiblePoint(landmarks, index, 2) === null)) return NaN;
  return reduce(joints.map(([a, b, c]) => angleDegrees(landmarks, a, b, c)));
}

/**
 * The squat rep signal: the mean of the two knee angles.
 *
 * Mirrors raw_frame_metrics' validity rule (pose_rule_detector.py:133-141) — hips, knees and
 * ankles must all be visible or the frame has no metrics at all — and then its
 * `mean_finite([left_knee_angle, right_knee_angle])`.
 */
export function avgKneeAngle(landmarks: SignalLandmark[] | null | undefined): number {
  return gatedAngles(
    landmarks, [LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE], KNEES, meanFinite
  );
}

/** Push-up `min_elbow_angle`: the more-flexed arm drives depth. Ankles are required — no plank line
 *  without them — so this is NOT interchangeable with `rowMinElbowAngle`. */
export function pushUpMinElbowAngle(landmarks: SignalLandmark[] | null | undefined): number {
  return gatedAngles(landmarks, [
    LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST,
    LEFT_HIP, RIGHT_HIP, LEFT_ANKLE, RIGHT_ANKLE,
  ], ELBOWS, minFinite);
}

/** Lunge `min_knee_angle`: the more-flexed knee. Toes are required for the knee-past-toes metric,
 *  so a frame without them has no rep signal either. */
export function lungeMinKneeAngle(landmarks: SignalLandmark[] | null | undefined): number {
  return gatedAngles(landmarks, [
    LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE,
    LEFT_ANKLE, RIGHT_ANKLE, LEFT_FOOT_INDEX, RIGHT_FOOT_INDEX,
  ], KNEES, minFinite);
}

/** Row `min_elbow_angle`. Push-up's formula under a different gate: shoulders to hips, no legs. */
export function rowMinElbowAngle(landmarks: SignalLandmark[] | null | undefined): number {
  return gatedAngles(landmarks, [
    LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST,
    LEFT_HIP, RIGHT_HIP,
  ], ELBOWS, minFinite);
}

/** Bicep Curl `avg_elbow_angle` — the MEAN, not the min: the arms move in phase. Row's gate. */
export function bicepCurlAvgElbowAngle(landmarks: SignalLandmark[] | null | undefined): number {
  return gatedAngles(landmarks, [
    LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST,
    LEFT_HIP, RIGHT_HIP,
  ], ELBOWS, meanFinite);
}

/** Sit-up `hip_angle_deg`: the mean shoulder-hip-knee angle, same side throughout. */
export function sitUpHipAngle(landmarks: SignalLandmark[] | null | undefined): number {
  return gatedAngles(landmarks, [
    LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE,
  ], HIPS, meanFinite);
}

// ---------------------------------------------------------------------------------------------
// The 2-D signals. Every one below is a pure function of ONE frame's landmarks, exactly like its
// Python twin (no clip baseline, no view gate, no world landmarks), which is what lets the coarse
// pass and the live counter compute it frame by frame. Python's `visible_point(..., dims=2)`,
// `midpoint(..., dims=2)` and `distance(...)` (geometry.py) are the helpers being mirrored.
// ---------------------------------------------------------------------------------------------

const LEFT_EAR = 7;
const RIGHT_EAR = 8;

type Vec2 = [number, number];

function point2(lms: SignalLandmark[], index: number): Vec2 | null {
  const p = visiblePoint(lms, index, 2);
  return p ? [p[0], p[1]] : null;
}

/** geometry.midpoint(dims=2). */
function mid2(lms: SignalLandmark[], a: number, b: number): Vec2 | null {
  const pa = point2(lms, a);
  const pb = point2(lms, b);
  return pa && pb ? [(pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2] : null;
}

/** geometry.distance (dims=2 default). NaN when either point is unusable. */
function dist2(lms: SignalLandmark[], a: number, b: number): number {
  const pa = point2(lms, a);
  const pb = point2(lms, b);
  return pa && pb ? Math.hypot(pa[0] - pb[0], pa[1] - pb[1]) : NaN;
}

const sub2 = (a: Vec2, b: Vec2): Vec2 => [a[0] - b[0], a[1] - b[1]];
const dot2 = (a: Vec2, b: Vec2): number => a[0] * b[0] + a[1] * b[1];

/** The modules' private `_unit`: null on a zero-length vector (`norm <= 0.0`). */
function unit2(v: Vec2): Vec2 | null {
  const norm = Math.hypot(v[0], v[1]);
  return norm <= 0 ? null : [v[0] / norm, v[1] / norm];
}

/** The modules' private `_angle_between(a, b)` (leg_abduction.py, torso_twist.py). */
function angleBetween2(a: Vec2, b: Vec2): number {
  const ua = unit2(a);
  const ub = unit2(b);
  if (!ua || !ub) return NaN;
  return (Math.acos(Math.min(1, Math.max(-1, dot2(ua, ub)))) * 180) / Math.PI;
}

/** Python's `max(finite)`; NaN when nothing was finite. */
function maxFinite(values: number[]): number {
  const finite = values.filter(Number.isFinite);
  return finite.length === 0 ? NaN : Math.max(...finite);
}

/** The per-movement gate (every required landmark at dims=2), then the movement's own formula. */
function gated(
  landmarks: SignalLandmark[] | null | undefined,
  required: number[],
  compute: (lms: SignalLandmark[]) => number
): number {
  if (!landmarks || landmarks.length < LANDMARK_COUNT) return NaN;
  if (required.some((index) => visiblePoint(landmarks, index, 2) === null)) return NaN;
  return compute(landmarks);
}

const ARM_ELEVATIONS: Joint[] = [
  [LEFT_HIP, LEFT_SHOULDER, LEFT_ELBOW], [RIGHT_HIP, RIGHT_SHOULDER, RIGHT_ELBOW],
];

/** Arm Abduction and Arm VW `avg_arm_elevation_deg` (arm_abduction.py:169-174, arm_vw.py): the
 *  3-D hip-shoulder-elbow angle per side, mean of the finite sides. Same gate in both modules. */
export function avgArmElevation(landmarks: SignalLandmark[] | null | undefined): number {
  return gatedAngles(landmarks, [
    LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW, LEFT_HIP, RIGHT_HIP,
  ], ARM_ELEVATIONS, meanFinite);
}

/** Leg Abduction `max_thigh_trunk_deg` (leg_abduction.py:234-303): the 2-D angle between each
 *  hip->knee vector and the trunk's downward direction, the LARGER side — which leg works is not
 *  known before segmentation, so the signal must not pick one. */
export function legAbductionThighTrunk(landmarks: SignalLandmark[] | null | undefined): number {
  return gated(landmarks, [
    LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE,
  ], (lms) => {
    const shoulder = mid2(lms, LEFT_SHOULDER, RIGHT_SHOULDER);
    const hip = mid2(lms, LEFT_HIP, RIGHT_HIP);
    if (!shoulder || !hip) return NaN;
    const trunkDown = sub2(hip, shoulder);
    return maxFinite([[LEFT_HIP, LEFT_KNEE], [RIGHT_HIP, RIGHT_KNEE]].map(([h, k]) => {
      const hp = point2(lms, h);
      const kp = point2(lms, k);
      return hp && kp ? angleBetween2(sub2(kp, hp), trunkDown) : NaN;
    }));
  });
}

/** Deadlift `hip_angle_deg` (deadlift.py:142-191): the 2-D angle at the hip MIDPOINT between the
 *  shoulder and knee midpoints; each arm under 1e-6 is degenerate. */
export function deadliftHipAngle(landmarks: SignalLandmark[] | null | undefined): number {
  return gated(landmarks, [
    LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE,
  ], (lms) => {
    const shoulder = mid2(lms, LEFT_SHOULDER, RIGHT_SHOULDER);
    const hip = mid2(lms, LEFT_HIP, RIGHT_HIP);
    const knee = mid2(lms, LEFT_KNEE, RIGHT_KNEE);
    if (!shoulder || !hip || !knee) return NaN;
    const ba = sub2(shoulder, hip);
    const bc = sub2(knee, hip);
    const na = Math.hypot(ba[0], ba[1]);
    const nc = Math.hypot(bc[0], bc[1]);
    if (na < 1e-6 || nc < 1e-6) return NaN;
    return (Math.acos(Math.min(1, Math.max(-1, dot2(ba, bc) / (na * nc)))) * 180) / Math.PI;
  });
}

/** Jumping Jacks `stance_width_ratio` (jumping_jacks.py:200-222): ankle distance over shoulder
 *  distance, both 2-D. */
export function jumpingJacksStanceRatio(landmarks: SignalLandmark[] | null | undefined): number {
  return gated(landmarks, [
    LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE,
  ], (lms) => {
    const shoulderWidth = dist2(lms, LEFT_SHOULDER, RIGHT_SHOULDER);
    const ankleWidth = dist2(lms, LEFT_ANKLE, RIGHT_ANKLE);
    return Number.isFinite(shoulderWidth) && shoulderWidth > 1e-8 ? ankleWidth / shoulderWidth : NaN;
  });
}

/** Band Pull-Apart `wrist_spread_shoulder_norm` (band_pull_apart.py:153-160). The gate requires
 *  the ears and elbows too, though the signal reads neither — Python refuses those frames. */
export function bandPullApartSpread(landmarks: SignalLandmark[] | null | undefined): number {
  return gated(landmarks, [
    LEFT_EAR, RIGHT_EAR, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW,
    LEFT_WRIST, RIGHT_WRIST, LEFT_HIP, RIGHT_HIP,
  ], (lms) => {
    const spread = dist2(lms, LEFT_WRIST, RIGHT_WRIST);
    const shoulderWidth = dist2(lms, LEFT_SHOULDER, RIGHT_SHOULDER);
    return Number.isFinite(spread) && Number.isFinite(shoulderWidth) && shoulderWidth > 1e-6
      ? spread / shoulderWidth : NaN;
  });
}

/** High Knee `thigh_elevation_difference` (high_knee.py:173-273): per side the cosine between
 *  the hip->knee unit vector and trunk-up, LEFT MINUS RIGHT. Signed; segmentation rectifies it. */
export function highKneeElevationDifference(landmarks: SignalLandmark[] | null | undefined): number {
  return gated(landmarks, [
    LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE,
  ], (lms) => {
    const shoulder = mid2(lms, LEFT_SHOULDER, RIGHT_SHOULDER);
    const hip = mid2(lms, LEFT_HIP, RIGHT_HIP);
    const trunkUp = shoulder && hip ? unit2(sub2(shoulder, hip)) : null;
    if (!trunkUp) return NaN;
    const elevation = (h: number, k: number) => {
      const hp = point2(lms, h);
      const kp = point2(lms, k);
      const thigh = hp && kp ? unit2(sub2(kp, hp)) : null;
      return thigh ? dot2(thigh, trunkUp) : NaN;
    };
    const left = elevation(LEFT_HIP, LEFT_KNEE);
    const right = elevation(RIGHT_HIP, RIGHT_KNEE);
    return Number.isFinite(left) && Number.isFinite(right) ? left - right : NaN;
  });
}

/** Torso Twist `twist_offset_ratio` (torso_twist.py:227-240): hip-mid -> wrist-mid projected on
 *  the right->left shoulder axis, over shoulder width. Signed; segmentation rectifies it. */
export function torsoTwistOffset(landmarks: SignalLandmark[] | null | undefined): number {
  return gated(landmarks, [
    LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_WRIST, RIGHT_WRIST, LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE,
  ], (lms) => {
    const hip = mid2(lms, LEFT_HIP, RIGHT_HIP);
    const wrist = mid2(lms, LEFT_WRIST, RIGHT_WRIST);
    const shoulder = mid2(lms, LEFT_SHOULDER, RIGHT_SHOULDER);
    const shoulderWidth = dist2(lms, LEFT_SHOULDER, RIGHT_SHOULDER);
    if (!hip || !wrist || !shoulder || !Number.isFinite(shoulderWidth) || shoulderWidth <= 0) return NaN;
    const axis = unit2(sub2(point2(lms, LEFT_SHOULDER)!, point2(lms, RIGHT_SHOULDER)!));
    return axis ? dot2(sub2(wrist, hip), axis) / shoulderWidth : NaN;
  });
}

/**
 * How one movement's repetitions are found in the browser — the Python detector's rep knobs
 * (base.py MovementDetector), plus two browser-only decisions.
 *
 * `polarity`/`rectify`/`repStart`/`minRepSeconds` MUST equal the Python detector's:
 * lib.repSignal.golden.test.ts checks them against tests/fixtures/rep_signal_golden.json, and
 * tests/test_rep_signal_golden.py checks that file against the detectors.
 *
 * `plan` — whether the analyzer extracts only the selected reps (first / middle / last) instead of
 * the whole clip. It is the speed-up, and it is NOT free: a plan makes the backend score rep by rep
 * instead of the clip as one window, which changes verdicts. Off, the movement takes the
 * `segmentation_disabled` fallback exactly as before (whole clip extracted and scored).
 *
 * `live` — whether the recorder counts this movement's reps while the camera runs.
 * `liveEnter` — the live counter's entry threshold, in the signal's OWN units after orientation
 * (see liveCoach.ts): how far the signal must move away from the rep's rest end before a rep counts
 * as started.
 *
 * WHERE THE NUMBERS COME FROM (2026-12-04, replaying real pose JSONs through planReps/refineSegments
 * and createLiveCoach; the shipped Squat reproduced its own corpus bar there, 100% exact, p95 0):
 *   - `plan` stays OFF for all ten movements added after the first six. The bar is the one Squat
 *     shipped on (>= 98% of analyzed reps refined to Python's full-rate boundary exactly, p95 0
 *     frames); none of the ten meets it: Leg Abduction 93.8% / p95 2.4 (REHAB24 Ex4, 24 clips),
 *     Arm Abduction 92.3% / p95 1.3 (Ex1, 26), Arm VW 77.8% / p95 57 (Ex2, 24); Jumping Jacks and
 *     High Knee also score per rep worse than whole-clip (jumping_jacks.py, high_knee.py).
 *     Unplanned movements skip the coarse pass instead, which is their only speed-up.
 *   - Only Squat was measured against that bar. The coarse-pass constants (COARSE_STRIDE,
 *     REP_PADDING_FRAMES) were measured on squat clips only; Push-up, Lunge, Row, Bicep Curl and
 *     Sit-up inherit them unmeasured, and a rep the padding is too narrow for surfaces as
 *     `refined: "clipped"`, which the backend logs.
 *
 * `live` is ON for the six original movements and Deadlift, and OFF for everything else:
 *   - Arm VW, Arm Abduction, Overhead Press, Shoulder Bridge, Jumping Jacks: OFF pending a
 *     settle gate (counting starts the moment the record tap lands, so a setup posture or a turn to
 *     face the camera can open a rep the movement never closes, or count a phantom one), a
 *     z-zeroed arm elevation (the thresholds below were tuned on 2-D replays, while the live signal
 *     uses MediaPipe z), and a min-rep floor scaled to the entry-to-exit slice it times (fast
 *     Jumping Jacks fall under the whole-rep 0.4 s and stop counting). PR #102 review, 2026-12-04.
 *     Their `liveEnter` values are kept for that follow-up and are dormant until then. They were
 *     chosen IN-SAMPLE by live-count error against the annotated rep counts (REHAB24
 *     Segmentation.csv): Arm Abduction 10 deg (MAE 0.69 reps front camera, 1.69 side), Arm VW 80
 *     deg (1.00 / 2.83), arm landmarks replayed in 2-D (z = 0, visibility = 1). Jumping Jacks 0.3
 *     has no annotated counts; against Python's own segmentation of 356 EgoExo clips it is within
 *     one rep on 94%.
 *   - Leg Abduction (best threshold still off by 2.9 reps per clip front-on, 8 from the side),
 *     High Knee (no threshold within 2.8 reps of Python even on side views), Torso Twist and Band
 *     Pull Apart (no footage on disk to choose a threshold from).
 *   - Deadlift is ON with the angle movements' 25 deg, UNMEASURED: no footage on disk; its
 *     documented excursion (lockout above 165 deg) is far larger than the threshold.
 *   - A spec must opt in with `live: true`; `liveEnter` defaults to 25, which is degrees and means
 *     nothing for a ratio or cosine signal, so such a spec must set its own.
 */
export interface RepSpec {
  signal: (landmarks: SignalLandmark[] | null | undefined) => number;
  polarity: Polarity;
  rectify: boolean;
  repStart: RepStart;
  minRepSeconds: number;
  plan: boolean;
  live: boolean;
  liveEnter: number;
}

const DEFAULTS = {
  polarity: "min", rectify: false, repStart: "extended", minRepSeconds: DEFAULT_MIN_REP_SECONDS,
  plan: false, live: false, liveEnter: 25,
} as const;

export const REP_SPECS: Record<string, RepSpec> = {
  Squat: { ...DEFAULTS, signal: avgKneeAngle, plan: true, live: true },
  "Push-up": { ...DEFAULTS, signal: pushUpMinElbowAngle, plan: true, live: true },
  Lunge: { ...DEFAULTS, signal: lungeMinKneeAngle, plan: true, live: true },
  Row: { ...DEFAULTS, signal: rowMinElbowAngle, plan: true, live: true },
  "Bicep Curl": { ...DEFAULTS, signal: bicepCurlAvgElbowAngle, plan: true, live: true },
  "Sit-up": { ...DEFAULTS, signal: sitUpHipAngle, plan: true, live: true },
  "Arm VW": { ...DEFAULTS, signal: avgArmElevation, liveEnter: 80 },
  // Same formula AND gate as Bicep Curl's (overhead_press.py ohp_compute_raw).
  "Overhead Press": { ...DEFAULTS, signal: bicepCurlAvgElbowAngle, polarity: "max" },
  "Arm Abduction": { ...DEFAULTS, signal: avgArmElevation, polarity: "max", liveEnter: 10 },
  "Leg Abduction": { ...DEFAULTS, signal: legAbductionThighTrunk, polarity: "max" },
  // Same formula AND gate as Sit-up's (shoulder_bridge.py:150-184).
  "Shoulder Bridge": { ...DEFAULTS, signal: sitUpHipAngle, polarity: "max" },
  "Band Pull Apart": { ...DEFAULTS, signal: bandPullApartSpread, polarity: "max" },
  Deadlift: { ...DEFAULTS, signal: deadliftHipAngle, repStart: "flexed", live: true },
  "Jumping Jacks": { ...DEFAULTS, signal: jumpingJacksStanceRatio, polarity: "max", liveEnter: 0.3 },
  "High Knee": {
    ...DEFAULTS, signal: highKneeElevationDifference, polarity: "max", rectify: true,
    minRepSeconds: 0.15,
  },
  "Torso Twist": {
    ...DEFAULTS, signal: torsoTwistOffset, polarity: "max", rectify: true,
  },
};

/** The movement's spec, or null. `hasOwnProperty`, not `in`: `in` walks the prototype chain, so
 *  "toString" would pass and then be called as a signal. */
export function repSpec(movement: string): RepSpec | null {
  return Object.prototype.hasOwnProperty.call(REP_SPECS, movement) ? REP_SPECS[movement] : null;
}

/** Every movement's rep signal alone, keyed by the registry's canonical name. */
export const TS_REP_SIGNALS: Record<string, RepSpec["signal"]> = Object.fromEntries(
  Object.entries(REP_SPECS).map(([movement, spec]) => [movement, spec.signal])
);
