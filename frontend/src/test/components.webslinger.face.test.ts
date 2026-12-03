import { describe, expect, it } from "vitest";
import type { NormalizedLandmark } from "@mediapipe/tasks-vision";
import { extractFaceLandmarks } from "../components/webslinger/webSlingerDetector";
import {
  cylinderStrips,
  estimateHeadPose,
  smoothFaceLandmarks,
  type FaceLandmarks,
} from "../lib/webslinger/headPose";

function faceFrame(): NormalizedLandmark[] {
  const landmarks = Array.from(
    { length: 9 },
    () => ({ x: 0.5, y: 0.5, z: 0, visibility: 1 }) as NormalizedLandmark
  );
  landmarks[0] = { x: 0.5, y: 0.44, z: 0, visibility: 1 };
  landmarks[2] = { x: 0.46, y: 0.4, z: 0, visibility: 1 };
  landmarks[5] = { x: 0.54, y: 0.4, z: 0, visibility: 1 };
  landmarks[7] = { x: 0.4, y: 0.44, z: 0, visibility: 1 };
  landmarks[8] = { x: 0.6, y: 0.44, z: 0, visibility: 1 };
  return landmarks;
}

describe("web-slinger face tracking", () => {
  it("extracts the five stable anchors used by the mask", () => {
    expect(extractFaceLandmarks(faceFrame())).toEqual({
      nose: { x: 0.5, y: 0.44 },
      leftEye: { x: 0.46, y: 0.4 },
      rightEye: { x: 0.54, y: 0.4 },
      leftEar: { x: 0.4, y: 0.44 },
      rightEar: { x: 0.6, y: 0.44 },
    });
  });

  it("keeps the mask on when a side view hides the far eye and ear", () => {
    const landmarks = faceFrame();
    landmarks[7] = { ...landmarks[7], visibility: 0.1 };
    landmarks[2] = { ...landmarks[2], visibility: 0.1 };
    expect(extractFaceLandmarks(landmarks)).not.toBeNull();
  });

  it("hides the mask when the face itself is unreliable", () => {
    const noEars = faceFrame();
    noEars[7] = { ...noEars[7], visibility: 0.1 };
    noEars[8] = { ...noEars[8], visibility: 0.1 };
    expect(extractFaceLandmarks(noEars)).toBeNull();
    const noEyes = faceFrame();
    noEyes[2] = { ...noEyes[2], visibility: 0.1 };
    noEyes[5] = { ...noEyes[5], visibility: 0.1 };
    expect(extractFaceLandmarks(noEyes)).toBeNull();
    const noNose = faceFrame();
    noNose[0] = { ...noNose[0], visibility: 0.1 };
    expect(extractFaceLandmarks(noNose)).toBeNull();
    expect(extractFaceLandmarks(faceFrame().slice(0, 8))).toBeNull();
    expect(extractFaceLandmarks(null)).toBeNull();
  });
});

// A level, front-on face as the camera reports it: the player's left ear is on the
// camera's right, so it lands on the left of the mirrored canvas.
function frontalFace(): FaceLandmarks {
  return {
    nose: { x: 0.5, y: 0.47 },
    leftEye: { x: 0.54, y: 0.42 },
    rightEye: { x: 0.46, y: 0.42 },
    leftEar: { x: 0.6, y: 0.44 },
    rightEar: { x: 0.4, y: 0.44 },
  };
}

function shiftFace(face: FaceLandmarks, dx: number, dy = 0): FaceLandmarks {
  const move = (point: { x: number; y: number }) => ({ x: point.x + dx, y: point.y + dy });
  return {
    nose: move(face.nose),
    leftEye: move(face.leftEye),
    rightEye: move(face.rightEye),
    leftEar: move(face.leftEar),
    rightEar: move(face.rightEar),
  };
}

describe("web-slinger head pose", () => {
  it("centres an unrotated hood on a level, front-on face", () => {
    const pose = estimateHeadPose(frontalFace(), 640, 480);
    expect(pose).not.toBeNull();
    expect(pose!.roll).toBeCloseTo(0, 5);
    expect(pose!.yaw).toBeCloseTo(0, 5);
    expect(pose!.x).toBeCloseTo(320, 5);
    // Ears are 128 px apart; the hood is half as wide again so it covers ears and hair.
    expect(pose!.width).toBeCloseTo(128 * 1.5, 5);
    expect(pose!.height).toBeGreaterThan(pose!.width);
    // The whole head is inside: crown well above the eyes, chin well below the nose.
    expect(pose!.y - pose!.height / 2).toBeLessThan(0.42 * 480 - 128);
    expect(pose!.y + pose!.height / 2).toBeGreaterThan(0.47 * 480 + 100);
    // The hood rides high to cover hair, and the fabric slides so the lenses stay on the eyes.
    expect(pose!.y).toBeLessThan(0.44 * 480);
    expect(pose!.y + pose!.textureShift).toBeCloseTo(0.42 * 480, 5);
  });

  it("turns the fabric the way the face turns and keeps the hood from shrinking", () => {
    const face = frontalFace();
    // Turning toward the player's own left: nose and eyes slide toward the left ear while
    // the ears close up on screen.
    const turned: FaceLandmarks = {
      nose: { x: 0.57, y: 0.47 },
      leftEye: { x: 0.59, y: 0.42 },
      rightEye: { x: 0.52, y: 0.42 },
      leftEar: { x: 0.585, y: 0.44 },
      rightEar: { x: 0.415, y: 0.44 },
    };
    const front = estimateHeadPose(face, 640, 480)!;
    const pose = estimateHeadPose(turned, 640, 480)!;
    // Mirrored canvas: the player's left is the canvas's left, so yaw is negative.
    expect(pose.yaw).toBeLessThan(-0.3);
    expect(pose.yaw).toBeGreaterThanOrEqual(-0.7);
    expect(pose.height).toBeCloseTo(front.height, -1);
    const flatWidth = (0.585 - 0.415) * 640 * 1.5;
    expect(pose.width).toBeGreaterThan(flatWidth);
    expect(pose.width).toBeLessThan(front.width * 1.25);
  });

  it("follows a tilted head and caps extreme turns", () => {
    const tilted: FaceLandmarks = { ...frontalFace(), leftEar: { x: 0.6, y: 0.4 }, rightEar: { x: 0.4, y: 0.48 } };
    // The left ear (canvas left) is higher than the right one.
    expect(estimateHeadPose(tilted, 640, 480)!.roll).toBeGreaterThan(0.2);

    const extreme: FaceLandmarks = { ...frontalFace(), nose: { x: 0.9, y: 0.47 } };
    expect(estimateHeadPose(extreme, 640, 480)!.yaw).toBeGreaterThanOrEqual(-1.35);

    const lookingUp: FaceLandmarks = {
      ...frontalFace(),
      leftEye: { x: 0.54, y: 0.1 },
      rightEye: { x: 0.46, y: 0.1 },
    };
    const pose = estimateHeadPose(lookingUp, 640, 480)!;
    expect(Math.abs(pose.textureShift)).toBeCloseTo(pose.height * 0.07, 5);
  });

  it("keeps a full-size, upright hood on a head seen side-on", () => {
    const front = estimateHeadPose(frontalFace(), 640, 480)!;
    // Full profile toward the player's left: both ears land on almost the same spot (and
    // the hidden one is predicted on the wrong side), nose and eyes swing far out.
    const profile: FaceLandmarks = {
      nose: { x: 0.64, y: 0.47 },
      leftEye: { x: 0.61, y: 0.42 },
      rightEye: { x: 0.6, y: 0.42 },
      leftEar: { x: 0.497, y: 0.45 },
      rightEar: { x: 0.503, y: 0.43 },
    };
    const pose = estimateHeadPose(profile, 640, 480)!;
    expect(pose).not.toBeNull();
    expect(pose.yaw).toBeLessThan(-1.2);
    // The swapped, stacked ears must not flip or tilt the hood.
    expect(Math.abs(pose.roll)).toBeLessThan(0.05);
    // Same head, same height; wider than face-on because a head is deeper than it is wide.
    expect(pose.height).toBeGreaterThan(front.height * 0.85);
    expect(pose.height).toBeLessThan(front.height * 1.2);
    expect(pose.width).toBeGreaterThan(front.width);
    // It reaches as far behind the ears as the nose sticks out in front of them.
    const earX = (1 - 0.5) * 640;
    const noseX = (1 - 0.64) * 640;
    expect(pose.x + pose.width / 2).toBeGreaterThan(earX + (earX - noseX));
    expect(pose.x - pose.width / 2).toBeLessThan(noseX);
  });

  it("draws nothing for a face too small to dress", () => {
    const tiny: FaceLandmarks = {
      nose: { x: 0.505, y: 0.442 },
      leftEye: { x: 0.507, y: 0.438 },
      rightEye: { x: 0.503, y: 0.438 },
      leftEar: { x: 0.51, y: 0.44 },
      rightEar: { x: 0.5, y: 0.44 },
    };
    expect(estimateHeadPose(tiny, 640, 480)).toBeNull();
  });
});

describe("web-slinger face smoothing", () => {
  it("starts from the first detection", () => {
    expect(smoothFaceLandmarks(null, frontalFace())).toEqual(frontalFace());
  });

  it("damps jitter on a still head", () => {
    const smoothed = smoothFaceLandmarks(frontalFace(), shiftFace(frontalFace(), 0.001));
    expect(smoothed.nose.x - 0.5).toBeGreaterThan(0);
    expect(smoothed.nose.x - 0.5).toBeLessThan(0.0005);
  });

  it("snaps to a fast head move instead of trailing it", () => {
    const moved = shiftFace(frontalFace(), 0.05, 0.02);
    expect(smoothFaceLandmarks(frontalFace(), moved)).toEqual(moved);
  });

  it("accepts a degenerate detection as-is", () => {
    const collapsed: FaceLandmarks = { ...frontalFace(), leftEar: { x: 0.5, y: 0.44 }, rightEar: { x: 0.5, y: 0.44 } };
    expect(smoothFaceLandmarks(frontalFace(), collapsed)).toEqual(collapsed);
  });
});

describe("web-slinger fabric wrap", () => {
  it("lays the texture flat on a front-on head", () => {
    const strips = cylinderStrips(0, 8);
    expect(strips).toHaveLength(8);
    expect(strips[0].x0).toBeCloseTo(-1, 5);
    expect(strips[7].x1).toBeCloseTo(1, 5);
    for (const strip of strips) {
      // Head width (x) and texture (u) stay in step: 1/3 of the texture per half head.
      expect(strip.u0).toBeCloseTo(0.5 + strip.x0 / 3, 5);
      expect(strip.u1).toBeCloseTo(0.5 + strip.x1 / 3, 5);
    }
  });

  it("slides the face of the mask toward the side the head turns to", () => {
    const strips = cylinderStrips(0.5, 36);
    // The texture's centre line now shows right of the head's centre.
    const centre = strips.find((strip) => strip.u0 <= 0.5 && strip.u1 >= 0.5)!;
    expect((centre.x0 + centre.x1) / 2).toBeCloseTo(Math.sin(0.5), 1);
    // The far side wraps past the photographed silhouette but stays inside the texture.
    expect(strips[0].u0).toBeLessThan(0.5 - 1 / 3);
    for (const strip of strips) {
      expect(strip.u0).toBeGreaterThanOrEqual(0);
      expect(strip.u1).toBeLessThanOrEqual(1);
      expect(strip.u1).toBeGreaterThanOrEqual(strip.u0);
    }
  });
});
