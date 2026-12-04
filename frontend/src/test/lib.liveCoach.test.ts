import { describe, expect, it } from "vitest";
import {
  createLiveCoach,
  hipMinusKneeY,
  liveCoachHasCues,
  liveCoachSupports,
  liveOriented,
  torsoLeanDeg,
  type LiveRepEvent,
} from "../lib/liveCoach";
import { avgKneeAngle, repSpec, type SignalLandmark } from "../lib/repSignal";

const FRAME_MS = 1000 / 30;

/**
 * A side-on stick figure, in normalised image coordinates (y grows downward), posed from the two
 * numbers the squat rules read: the knee angle, and how far the trunk leans from vertical. Shank
 * and thigh are equal length and mirror each other about the knee's height, so the hip stays over
 * the ankle and the hip-above-knee offset follows from the knee angle alone.
 */
function squatPose(kneeAngleDeg: number, leanDeg = 0): SignalLandmark[] {
  const lms: SignalLandmark[] = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 0.9 }));
  // Side view, facing +x: the shin leans 10 degrees forward and the thigh swings about the knee,
  // level with it at an 80 degree knee angle (a parallel squat) and upright at 170.
  const rad = (deg: number) => (deg * Math.PI) / 180;
  const limb = 0.2;
  const ankle = { x: 0.5, y: 0.9 };
  const knee = { x: ankle.x + limb * Math.sin(rad(10)), y: ankle.y - limb * Math.cos(rad(10)) };
  const thigh = rad(80 - kneeAngleDeg);
  const hip = { x: knee.x - limb * Math.cos(thigh), y: knee.y + limb * Math.sin(thigh) };
  const lean = (leanDeg * Math.PI) / 180;
  const shoulder = { x: hip.x + 0.25 * Math.sin(lean), y: hip.y - 0.25 * Math.cos(lean) };
  const set = (indices: number[], p: { x: number; y: number }) =>
    indices.forEach((i) => { lms[i] = { x: p.x, y: p.y, z: 0, visibility: 0.9 }; });
  set([11, 12], shoulder);
  set([23, 24], hip);
  set([25, 26], knee);
  set([27, 28], ankle);
  return lms;
}

/** Feed frames at 30 fps and collect whatever the coach reports. */
function run(coach: NonNullable<ReturnType<typeof createLiveCoach>>, frames: (SignalLandmark[] | null)[], startMs = 0) {
  const events: LiveRepEvent[] = [];
  frames.forEach((lms, i) => {
    const event = coach.push(lms, startMs + i * FRAME_MS);
    if (event) events.push(event);
  });
  return events;
}

/** One squat: stand, lower to `bottom` degrees of knee angle over `halfFrames`, and come back up. */
function rep(bottom: number, { lean = 0, halfFrames = 20, top = 170 } = {}): SignalLandmark[][] {
  const frames: SignalLandmark[][] = [];
  for (let i = 0; i < 8; i += 1) frames.push(squatPose(top));
  for (let i = 0; i <= halfFrames; i += 1) {
    const f = i / halfFrames;
    frames.push(squatPose(top + (bottom - top) * f, lean * f));
  }
  for (let i = halfFrames; i >= 0; i -= 1) {
    const f = i / halfFrames;
    frames.push(squatPose(top + (bottom - top) * f, lean * f));
  }
  for (let i = 0; i < 8; i += 1) frames.push(squatPose(top));
  return frames;
}

describe("the pose fixture", () => {
  it("produces the knee angle and trunk lean it was asked for", () => {
    expect(avgKneeAngle(squatPose(120))).toBeCloseTo(120, 5);
    expect(torsoLeanDeg(squatPose(120, 40))).toBeCloseTo(40, 5);
    expect(hipMinusKneeY(squatPose(170))).toBeLessThan(-0.02);
    expect(hipMinusKneeY(squatPose(80))).toBeCloseTo(0, 5);
  });
});

describe("live metrics", () => {
  it("are NaN when a landmark they need is not visible", () => {
    const pose = squatPose(120);
    pose[23] = { ...pose[23], visibility: 0.1 };
    expect(hipMinusKneeY(pose)).toBeNaN();
    expect(torsoLeanDeg(pose)).toBeNaN();
  });
});

describe("liveCoach", () => {
  it("knows which movements it can count and which also get cues", () => {
    expect(liveCoachSupports("Squat")).toBe(true);
    expect(liveCoachHasCues("Squat")).toBe(true);
    expect(liveCoachSupports("Push-up")).toBe(true);
    expect(liveCoachHasCues("Push-up")).toBe(false);
    expect(liveCoachSupports("Deadlift")).toBe(true);
    expect(liveCoachHasCues("Deadlift")).toBe(false);
    // Specs whose live count is held back (repSignal.RepSpec.live), and a non-movement.
    for (const movement of [
      "Leg Abduction", "High Knee", "Torso Twist", "Band Pull Apart", "Arm VW", "Arm Abduction",
      "Overhead Press", "Shoulder Bridge", "Jumping Jacks", "toString",
    ]) {
      expect(liveCoachSupports(movement)).toBe(false);
      expect(createLiveCoach(movement)).toBeNull();
    }
  });

  it("counts each deep, upright rep as it finishes, with nothing to correct", () => {
    const coach = createLiveCoach("Squat")!;
    const events = run(coach, [...rep(80), ...rep(80), ...rep(80)]);
    expect(events).toEqual([
      { rep: 1, cue: null, praise: false },
      { rep: 2, cue: null, praise: false },
      { rep: 3, cue: null, praise: false },
    ]);
  });

  it("reports the rep on the way up, before the athlete is fully standing", () => {
    const coach = createLiveCoach("Squat")!;
    const frames = rep(80);
    const reportedAt = frames.findIndex((lms, i) => coach.push(lms, i * FRAME_MS) !== null);
    expect(reportedAt).toBeGreaterThan(0);
    expect(avgKneeAngle(frames[reportedAt])).toBeLessThan(165);
  });

  it("cues depth on a shallow rep, then praises the rep that fixes it", () => {
    const coach = createLiveCoach("Squat")!;
    const events = run(coach, [...rep(125), ...rep(80), ...rep(80)]);
    expect(events).toEqual([
      { rep: 1, cue: "shallow_depth", praise: false },
      { rep: 2, cue: null, praise: true },
      { rep: 3, cue: null, praise: false },
    ]);
  });

  it("cues depth when the knees bend enough but the hip stays above them, as the report does", () => {
    const coach = createLiveCoach("Squat")!;
    // 95 degrees passes the knee-angle axis (105); the hip is still 5% of the frame above the knee.
    expect(hipMinusKneeY(squatPose(95))).toBeLessThan(-0.02);
    expect(run(coach, rep(95)).map((e) => e.cue)).toEqual(["shallow_depth"]);
  });

  it("cues a sustained forward lean on an otherwise deep rep", () => {
    const coach = createLiveCoach("Squat")!;
    expect(run(coach, rep(80, { lean: 50 }))).toEqual([
      { rep: 1, cue: "excessive_forward_lean", praise: false },
    ]);
  });

  it("names depth first when a rep is both shallow and leaning", () => {
    const coach = createLiveCoach("Squat")!;
    expect(run(coach, rep(125, { lean: 50 }))[0].cue).toBe("shallow_depth");
  });

  it("does not cue a lean that only flickers past the threshold", () => {
    const coach = createLiveCoach("Squat")!;
    const frames = rep(80);
    const bottom = Math.floor(frames.length / 2);
    frames[bottom] = squatPose(80, 50);
    frames[bottom + 2] = squatPose(80, 50);
    expect(run(coach, frames)).toEqual([{ rep: 1, cue: null, praise: false }]);
  });

  it("ignores a dip too short to be a repetition", () => {
    const coach = createLiveCoach("Squat")!;
    expect(run(coach, rep(120, { halfFrames: 3 }))).toEqual([]);
  });

  it("ignores a knee bend too small to be a descent", () => {
    const coach = createLiveCoach("Squat")!;
    expect(run(coach, rep(155))).toEqual([]);
  });

  it("abandons a rep when the athlete leaves the frame, and counts cleanly afterwards", () => {
    const coach = createLiveCoach("Squat")!;
    const descent = rep(80).slice(0, 20);
    const gone: null[] = Array.from({ length: 60 }, () => null);
    const events = run(coach, [...descent, ...gone, ...rep(80)]);
    expect(events).toEqual([{ rep: 1, cue: null, praise: false }]);
  });

  it("rides out a few dropped frames mid-rep", () => {
    const coach = createLiveCoach("Squat")!;
    const frames: (SignalLandmark[] | null)[] = rep(80);
    frames[20] = null;
    frames[21] = null;
    expect(run(coach, frames)).toEqual([{ rep: 1, cue: null, praise: false }]);
  });

  it("counts reps without cues for a movement that has no live rules", () => {
    const coach = createLiveCoach("Sit-up")!;
    // Sit-up reads the shoulder-hip-knee angle; the squat figure flexes that too.
    const events = run(coach, [...rep(60), ...rep(60)]);
    expect(events.map((e) => e.rep)).toEqual([1, 2]);
    expect(events.every((e) => e.cue === null && !e.praise)).toBe(true);
  });
});

describe("liveOriented: every movement into the one shape the machine counts", () => {
  it("keeps a min-polarity extended signal as is (Squat: high standing, low at the bottom)", () => {
    expect(liveOriented({ polarity: "min", rectify: false, repStart: "extended" }, 170)).toBe(170);
  });

  it("negates a max-polarity signal, so its peak becomes the valley", () => {
    expect(liveOriented({ polarity: "max", rectify: false, repStart: "extended" }, 1.4)).toBe(-1.4);
  });

  it("folds a rectified signal before negating, so both swing directions are peaks", () => {
    const spec = { polarity: "max", rectify: true, repStart: "extended" } as const;
    expect(liveOriented(spec, -0.6)).toBe(-0.6);
    expect(liveOriented(spec, 0.6)).toBe(-0.6);
  });

  it("flips a flexed signal, so the floor is the rest end and lockout the effort peak", () => {
    expect(liveOriented({ polarity: "min", rectify: false, repStart: "flexed" }, 60)).toBe(-60);
  });
});

/** Shoulders, hips, knees and ankles front-on, the hip angle (deadliftHipAngle) set to `hipDeg`. */
function deadliftPose(hipDeg: number): SignalLandmark[] {
  const lms: SignalLandmark[] = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 0.9 }));
  const rad = (hipDeg * Math.PI) / 180;
  const set = (i: number, x: number, y: number) => { lms[i] = { x, y, z: 0, visibility: 0.9 }; };
  // The knee points straight down from the hip; the trunk sits `hipDeg` away from it.
  set(23, 0.45, 0.5); set(24, 0.55, 0.5);
  set(25, 0.45, 0.7); set(26, 0.55, 0.7);
  set(27, 0.45, 0.9); set(28, 0.55, 0.9);
  set(11, 0.45 + 0.25 * Math.sin(rad), 0.5 + 0.25 * Math.cos(rad));
  set(12, 0.55 + 0.25 * Math.sin(rad), 0.5 + 0.25 * Math.cos(rad));
  return lms;
}

/** Front-on jumping jack, ankle width over shoulder width = `ratio`. */
function jackPose(ratio: number): SignalLandmark[] {
  const lms: SignalLandmark[] = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 0.9 }));
  const set = (i: number, x: number, y: number) => { lms[i] = { x, y, z: 0, visibility: 0.9 }; };
  set(11, 0.4, 0.3); set(12, 0.6, 0.3);
  set(23, 0.42, 0.5); set(24, 0.58, 0.5);
  set(25, 0.5 - 0.05 * ratio, 0.7); set(26, 0.5 + 0.05 * ratio, 0.7);
  set(27, 0.5 - 0.1 * ratio, 0.9); set(28, 0.5 + 0.1 * ratio, 0.9);
  return lms;
}

/** A cosine excursion from `rest` to `peak` and back over `frames` frames. */
function cycle(rest: number, peak: number, frames: number): number[] {
  return Array.from({ length: frames }, (_, i) =>
    rest + (peak - rest) * (1 - Math.cos((2 * Math.PI * i) / frames)) / 2);
}

describe("liveCoach beyond Squat", () => {
  it("counts every Deadlift rep, the last one included, as the bar returns to the floor", () => {
    // floor (60 deg) -> lockout (175) -> floor, three times. Unflipped, the counter would fire on
    // the NEXT pull's lockout and the third rep would never count.
    const hips = [...cycle(60, 175, 45), ...cycle(60, 175, 45), ...cycle(60, 175, 45), 60, 60, 60];
    const events = run(createLiveCoach("Deadlift")!, hips.map(deadliftPose));
    expect(events.map((e) => e.rep)).toEqual([1, 2, 3]);
    expect(events.every((e) => e.cue === null)).toBe(true);
  });

  // The setup-posture trap that held Overhead Press and Shoulder Bridge back: standing tall (175)
  // before crouching to the bar must not leave a phantom descent open that swallows the set.
  it("counts Deadlift reps after the athlete stands, then crouches to the bar", () => {
    const setup = [...Array(30).fill(175), ...cycle(175, 60, 60).slice(0, 30), ...Array(30).fill(60)];
    const pulls = [...cycle(60, 175, 45), ...cycle(60, 175, 45), ...cycle(60, 175, 45), 60, 60, 60];
    const events = run(createLiveCoach("Deadlift")!, [...setup, ...pulls].map(deadliftPose));
    expect(events.map((e) => e.rep)).toEqual([1, 2, 3]);
  });

  // Jumping Jacks' live count is held back (repSignal.RepSpec.live); these exercise the machine on
  // its ratio signal and dormant threshold, so turning it on starts from a tested counter.
  const jacks = () => createLiveCoach("Jumping Jacks", { ...repSpec("Jumping Jacks")!, live: true })!;

  it("counts Jumping Jacks on their ratio signal, peak = widest stance", () => {
    const ratios = [...cycle(1, 2.2, 30), ...cycle(1, 2.2, 30), ...cycle(1, 2.2, 30), 1, 1];
    const events = run(jacks(), ratios.map(jackPose));
    expect(events.map((e) => e.rep)).toEqual([1, 2, 3]);
  });

  it("does not count a jumping-jack wobble smaller than the movement's own entry threshold", () => {
    const ratios = [...cycle(1, 1.2, 30), ...cycle(1, 1.2, 30)];
    expect(run(jacks(), ratios.map(jackPose))).toEqual([]);
  });
});
