import type { Point } from "./engine";

export type FaceLandmarks = {
  nose: Point;
  leftEye: Point;
  rightEye: Point;
  leftEar: Point;
  rightEar: Point;
};

/** Where the hood sits on the mirrored canvas, in canvas pixels and radians. */
export type HeadPose = {
  x: number;
  y: number;
  roll: number;
  /** Positive when the face turns toward the right edge of the mirrored canvas. */
  yaw: number;
  width: number;
  height: number;
  /** How far the fabric slides along the head's own vertical axis to keep the lenses on the eyes. */
  textureShift: number;
};

export type CylinderStrip = { x0: number; x1: number; u0: number; u1: number };

// How far the nose tip and the eye line sit in front of the ear axis, as a share of the
// ear-to-ear distance. They turn a sideways shift of those points into a yaw angle.
const NOSE_DEPTH = 0.7;
const EYE_DEPTH = 0.53;
const MAX_YAW = 1.35;
// A head is deeper front-to-back than it is wide, so the hood widens as it turns side-on.
const PROFILE_WIDEN = 0.18;
// Wide and tall enough to swallow the ears, the hair and the chin, not just the face.
const HOOD_WIDTH = 1.5;
// Hair adds more above the skull than a chin adds below it, so the hood rides a little high.
const HOOD_LIFT = 0.04;
const HOOD_ASPECT = 1.51;
const MAX_TEXTURE_SHIFT = 0.07;
/** Half the head's width in the texture, as a share of the texture's width. */
export const TEXTURE_HALF_U = 1 / 3;
const MAX_WRAP = 1.4;

const clamp = (value: number, low: number, high: number) => Math.max(low, Math.min(high, value));

export function estimateHeadPose(
  face: FaceLandmarks,
  width: number,
  height: number
): HeadPose | null {
  const toCanvas = (point: Point): Point => ({ x: (1 - point.x) * width, y: point.y * height });
  const leftEar = toCanvas(face.leftEar);
  const rightEar = toCanvas(face.rightEar);
  const earDx = rightEar.x - leftEar.x;
  const earDy = rightEar.y - leftEar.y;
  const earDistance = Math.hypot(earDx, earDy);
  const middle = { x: (leftEar.x + rightEar.x) / 2, y: (leftEar.y + rightEar.y) / 2 };
  const noseOnCanvas = toCanvas(face.nose);
  // Side-on, the two ears nearly coincide on screen and the line between them stops saying
  // anything about tilt, so lean on it less the more the head has turned.
  const noseReach = Math.hypot(noseOnCanvas.x - middle.x, noseOnCanvas.y - middle.y) / NOSE_DEPTH;
  const facing = earDistance / Math.max(1e-6, Math.hypot(earDistance, noseReach));
  const rollTrust = clamp((facing - 0.2) / 0.3, 0, 1);
  const earRoll = Math.atan2(earDy, earDx);
  const roll = rollTrust < 1 && Math.abs(earRoll) > Math.PI / 2 ? 0 : earRoll * rollTrust;
  const cos = Math.cos(roll);
  const sin = Math.sin(roll);
  const toLocal = (point: Point): Point => {
    const dx = point.x - middle.x;
    const dy = point.y - middle.y;
    return { x: dx * cos + dy * sin, y: -dx * sin + dy * cos };
  };
  const nose = toLocal(noseOnCanvas);
  const leftEye = toLocal(toCanvas(face.leftEye));
  const rightEye = toLocal(toCanvas(face.rightEye));
  const eyes = { x: (leftEye.x + rightEye.x) / 2, y: (leftEye.y + rightEye.y) / 2 };

  const yaw = clamp(
    (Math.atan2(nose.x, NOSE_DEPTH * earDistance) + Math.atan2(eyes.x, EYE_DEPTH * earDistance)) / 2,
    -MAX_YAW,
    MAX_YAW
  );
  // The ears close up on screen as the head turns while the nose swings out sideways; the
  // two together give the head's real width at any angle, including full profile.
  const headWidth =
    (Math.hypot(earDistance, nose.x / NOSE_DEPTH) + Math.hypot(earDistance, eyes.x / EYE_DEPTH)) / 2;
  if (headWidth < height * 0.035) return null;
  const hoodHeight = headWidth * HOOD_WIDTH * HOOD_ASPECT;
  const hoodWidth = headWidth * HOOD_WIDTH * (1 + PROFILE_WIDEN * Math.sin(yaw) ** 2);
  // The silhouette follows the skull (ears); the fabric slides the rest of the way to the eyes.
  const centerOffset = eyes.y * 0.5 - hoodHeight * HOOD_LIFT;
  const textureShift = clamp(
    eyes.y - centerOffset,
    -hoodHeight * MAX_TEXTURE_SHIFT,
    hoodHeight * MAX_TEXTURE_SHIFT
  );

  return {
    x: middle.x - sin * centerOffset,
    y: middle.y + cos * centerOffset,
    roll,
    yaw,
    width: hoodWidth,
    height: hoodHeight,
    textureShift,
  };
}

/**
 * Follows fast head moves almost immediately and damps jitter when the head is still, so the
 * mask neither trails behind a turn nor shivers on a resting face.
 */
export function smoothFaceLandmarks(
  previous: FaceLandmarks | null,
  next: FaceLandmarks
): FaceLandmarks {
  if (!previous) return next;
  const scale = Math.hypot(next.rightEar.x - next.leftEar.x, next.rightEar.y - next.leftEar.y);
  const motion = Math.hypot(
    (next.leftEar.x + next.rightEar.x - previous.leftEar.x - previous.rightEar.x) / 2,
    (next.leftEar.y + next.rightEar.y - previous.leftEar.y - previous.rightEar.y) / 2
  );
  const alpha = scale > 0 ? clamp(0.35 + (4 * motion) / scale, 0.35, 1) : 1;
  const blend = (from: Point, to: Point): Point => ({
    x: from.x + (to.x - from.x) * alpha,
    y: from.y + (to.y - from.y) * alpha,
  });
  return {
    nose: blend(previous.nose, next.nose),
    leftEye: blend(previous.leftEye, next.leftEye),
    rightEye: blend(previous.rightEye, next.rightEye),
    leftEar: blend(previous.leftEar, next.leftEar),
    rightEar: blend(previous.rightEar, next.rightEar),
  };
}

/**
 * Wraps a front-on texture around a cylinder turned by `yaw`. Each strip maps a slice of the
 * head's width (x, -1..1) to a slice of the texture (u, 0..1); slices nearer the far edge
 * get more texture squeezed into them, which is what makes the fabric read as curved.
 */
export function cylinderStrips(yaw: number, count: number): CylinderStrip[] {
  const wrap = (longitude: number): number => {
    const magnitude = Math.abs(longitude);
    const reach =
      magnitude <= Math.PI / 2
        ? Math.sin(magnitude)
        : Math.min(MAX_WRAP, 1 + (magnitude - Math.PI / 2) * 0.5);
    return 0.5 + Math.sign(longitude) * reach * TEXTURE_HALF_U;
  };
  const strips: CylinderStrip[] = [];
  for (let index = 0; index < count; index += 1) {
    const from = -Math.PI / 2 + (index / count) * Math.PI;
    const to = -Math.PI / 2 + ((index + 1) / count) * Math.PI;
    strips.push({ x0: Math.sin(from), x1: Math.sin(to), u0: wrap(from - yaw), u1: wrap(to - yaw) });
  }
  return strips;
}
