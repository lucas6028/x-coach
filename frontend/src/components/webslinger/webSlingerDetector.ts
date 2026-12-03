import type { NormalizedLandmark } from "@mediapipe/tasks-vision";
import type { WebTarget, WebTrace, Point } from "../../lib/webslinger/engine";
import {
  cylinderStrips,
  estimateHeadPose,
  type FaceLandmarks,
  type HeadPose,
} from "../../lib/webslinger/headPose";

export { createPoseLandmarker } from "../poseLandmarker";
export type { FaceLandmarks } from "../../lib/webslinger/headPose";

export type WebSlingerScene = {
  targets: WebTarget[];
  traces: WebTrace[];
  wrists: (Point | null)[];
  face: FaceLandmarks | null;
  /** The live camera frame. The mask borrows its light and shadow so it sits in the room. */
  video?: HTMLVideoElement | null;
};

const mirrorX = (x: number, width: number) => (1 - x) * width;
const clamp01 = (value: number) => Math.max(0, Math.min(1, value));
const easeOutCubic = (value: number) => 1 - Math.pow(1 - clamp01(value), 3);

// An all-fabric head texture cut from a photographed mask (see ATTRIBUTION.md): the head is
// levelled and centred, and everything around it is filled with fabric so the texture can
// wrap past the silhouette when the head turns.
const MASK_TEXTURE_SRC = "/assets/web-slinger/spider-mask-texture.jpg";
const TEXTURE_CENTER_V = 0.4968;
const TEXTURE_HALF_V = 0.3878;
const TEXTURE_OVERSCAN = 1.2;
const STRIP_COUNT = 36;
const SHADE_SIZE = 12;

// The photographed head's outline, as shares of its half-width and half-height.
const HOOD_OUTLINE: ReadonlyArray<readonly [number, number]> = [
  [0, -1], [0.3, -0.95], [0.55, -0.835], [0.775, -0.669], [0.925, -0.488], [0.985, -0.322],
  [1, -0.157], [0.985, 0.041], [0.925, 0.24], [0.81, 0.471], [0.7, 0.736], [0.6, 0.868],
  [0.35, 0.974], [0, 1], [-0.35, 0.974], [-0.6, 0.868], [-0.7, 0.736], [-0.81, 0.471],
  [-0.925, 0.24], [-0.985, 0.041], [-1, -0.157], [-0.985, -0.322], [-0.925, -0.488],
  [-0.775, -0.669], [-0.55, -0.835], [-0.3, -0.95],
];

let maskTexture: HTMLImageElement | null = null;

function getMaskTexture(): HTMLImageElement | null {
  if (typeof Image === "undefined") return null;
  if (!maskTexture) {
    maskTexture = new Image();
    maskTexture.decoding = "async";
    maskTexture.src = MASK_TEXTURE_SRC;
  }
  return maskTexture.complete && maskTexture.naturalWidth > 0 ? maskTexture : null;
}

type MaskLayers = {
  head: HTMLCanvasElement;
  headCtx: CanvasRenderingContext2D;
  matte: HTMLCanvasElement;
  matteCtx: CanvasRenderingContext2D;
  shade: HTMLCanvasElement;
  shadeCtx: CanvasRenderingContext2D;
};

let maskLayers: MaskLayers | null = null;

function getMaskLayers(): MaskLayers | null {
  if (maskLayers) return maskLayers;
  if (typeof document === "undefined") return null;
  const head = document.createElement("canvas");
  const matte = document.createElement("canvas");
  const shade = document.createElement("canvas");
  shade.width = SHADE_SIZE;
  shade.height = SHADE_SIZE;
  const headCtx = head.getContext("2d");
  const matteCtx = matte.getContext("2d");
  const shadeCtx = shade.getContext("2d", { willReadFrequently: true });
  if (!headCtx || !matteCtx || !shadeCtx) return null;
  maskLayers = { head, headCtx, matte, matteCtx, shade, shadeCtx };
  return maskLayers;
}

type CanvasPoint = { x: number; y: number };

const FACE_INDICES = { nose: 0, leftEye: 2, rightEye: 5, leftEar: 7, rightEar: 8 } as const;

export function extractFaceLandmarks(
  landmarks: NormalizedLandmark[] | null
): FaceLandmarks | null {
  if (!landmarks) return null;
  const reliable = (index: number) => (landmarks[index]?.visibility ?? 1) >= 0.35;
  // Side-on, the far eye and ear are hidden but still predicted. Keep the hood on as long as
  // the nose and one eye and one ear are trustworthy, or the back of the head shows.
  if (
    !reliable(FACE_INDICES.nose) ||
    !(reliable(FACE_INDICES.leftEye) || reliable(FACE_INDICES.rightEye)) ||
    !(reliable(FACE_INDICES.leftEar) || reliable(FACE_INDICES.rightEar))
  ) {
    return null;
  }
  const points = Object.entries(FACE_INDICES).map(([key, index]) => {
    const landmark = landmarks[index];
    return [key, landmark ? { x: landmark.x, y: landmark.y } : null] as const;
  });
  if (points.some(([, point]) => point === null)) return null;
  return Object.fromEntries(points) as FaceLandmarks;
}

function hoodPath(halfWidth: number, halfHeight: number): Path2D {
  const path = new Path2D();
  const count = HOOD_OUTLINE.length;
  const at = (index: number): CanvasPoint => {
    const [x, y] = HOOD_OUTLINE[(index + count) % count];
    return { x: x * halfWidth, y: y * halfHeight };
  };
  const between = (a: CanvasPoint, b: CanvasPoint): CanvasPoint => ({
    x: (a.x + b.x) / 2,
    y: (a.y + b.y) / 2,
  });
  const start = between(at(-1), at(0));
  path.moveTo(start.x, start.y);
  for (let index = 0; index < count; index += 1) {
    const corner = at(index);
    const end = between(corner, at(index + 1));
    path.quadraticCurveTo(corner.x, corner.y, end.x, end.y);
  }
  path.closePath();
  return path;
}

/**
 * Reads the light on the player's real face into a tiny blurred greyscale map centred on
 * mid-grey, and returns how bright the room is (0..1). Null when the frame can't be read.
 */
function captureFaceShading(
  layers: MaskLayers,
  video: HTMLVideoElement,
  pose: HeadPose,
  size: number,
  width: number
): number | null {
  const ctx = layers.shadeCtx;
  try {
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = "#808080";
    ctx.fillRect(0, 0, SHADE_SIZE, SHADE_SIZE);
    // The canvas is mirrored relative to the camera frame, so sample the flipped region.
    ctx.setTransform(-1, 0, 0, 1, SHADE_SIZE, 0);
    ctx.drawImage(
      video,
      width - (pose.x + size / 2),
      pose.y - size / 2,
      size,
      size,
      0,
      0,
      SHADE_SIZE,
      SHADE_SIZE
    );
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    const image = ctx.getImageData(0, 0, SHADE_SIZE, SHADE_SIZE);
    const data = image.data;
    const luminance = new Float32Array(SHADE_SIZE * SHADE_SIZE);
    const middle = (SHADE_SIZE - 1) / 2;
    const faceX = (SHADE_SIZE * pose.width) / size / 2;
    const faceY = (SHADE_SIZE * pose.height) / size / 2;
    let sum = 0;
    let samples = 0;
    for (let index = 0; index < luminance.length; index += 1) {
      const value =
        (0.299 * data[index * 4] + 0.587 * data[index * 4 + 1] + 0.114 * data[index * 4 + 2]) / 255;
      luminance[index] = value;
      const x = ((index % SHADE_SIZE) - middle) / faceX;
      const y = (Math.floor(index / SHADE_SIZE) - middle) / faceY;
      if (Math.hypot(x, y) < 0.5) {
        sum += value;
        samples += 1;
      }
    }
    if (samples === 0) return null;
    const mean = sum / samples;
    for (let index = 0; index < luminance.length; index += 1) {
      const column = index % SHADE_SIZE;
      const row = Math.floor(index / SHADE_SIZE);
      // Average each cell with its neighbours: the fabric should pick up where the light
      // falls, not a ghost of the beard, brows and mouth underneath.
      let total = 0;
      let cells = 0;
      for (let dy = -1; dy <= 1; dy += 1) {
        for (let dx = -1; dx <= 1; dx += 1) {
          const c = column + dx;
          const r = row + dy;
          if (c < 0 || r < 0 || c >= SHADE_SIZE || r >= SHADE_SIZE) continue;
          total += luminance[r * SHADE_SIZE + c];
          cells += 1;
        }
      }
      const x = (column - middle) / faceX;
      const y = (row - middle) / faceY;
      // Trust the face fully and the hair/background around it less: dark hair under the
      // hood must not paint the fabric black.
      const trust = Math.max(0.3, Math.min(1, 1.35 - Math.hypot(x, y) * 0.9));
      const shade = Math.max(0.3, Math.min(0.72, 0.5 + (total / cells - mean) * trust));
      const level = Math.round(shade * 255);
      data[index * 4] = level;
      data[index * 4 + 1] = level;
      data[index * 4 + 2] = level;
      data[index * 4 + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
    return mean;
  } catch {
    return null;
  }
}

function drawTrackedMask(
  ctx: CanvasRenderingContext2D,
  face: FaceLandmarks,
  width: number,
  height: number,
  video: HTMLVideoElement | null
): void {
  const pose = estimateHeadPose(face, width, height);
  const texture = getMaskTexture();
  const layers = getMaskLayers();
  // Nothing is drawn until the fabric texture has loaded: no placeholder ever flashes.
  if (!pose || !texture || !layers) return;

  const halfWidth = pose.width / 2;
  const halfHeight = pose.height / 2;
  const feather = Math.max(1.5, pose.width * 0.014);
  const size = Math.min(1536, Math.ceil((pose.height * 1.12 + feather * 6) / 64) * 64);
  const { head, headCtx, matte, matteCtx } = layers;
  for (const layer of [head, matte]) {
    if (layer.width !== size || layer.height !== size) {
      layer.width = size;
      layer.height = size;
    }
  }

  // 1. Fabric, wrapped around the head so it turns with the player instead of sliding flat.
  headCtx.setTransform(1, 0, 0, 1, 0, 0);
  headCtx.globalCompositeOperation = "source-over";
  headCtx.globalAlpha = 1;
  headCtx.clearRect(0, 0, size, size);
  headCtx.translate(size / 2, size / 2);
  headCtx.rotate(pose.roll);
  headCtx.imageSmoothingEnabled = true;
  headCtx.imageSmoothingQuality = "high";
  const textureWidth = texture.naturalWidth;
  const textureHeight = texture.naturalHeight;
  const sourceY = (TEXTURE_CENTER_V - TEXTURE_HALF_V * TEXTURE_OVERSCAN) * textureHeight;
  const sourceHeight = TEXTURE_HALF_V * TEXTURE_OVERSCAN * 2 * textureHeight;
  const destY = -halfHeight * TEXTURE_OVERSCAN + pose.textureShift;
  const destHeight = halfHeight * TEXTURE_OVERSCAN * 2;
  const strips = cylinderStrips(pose.yaw, STRIP_COUNT);
  strips.forEach((strip, index) => {
    // Neighbours overlap a little to hide seams; the outer two run on under the soft edge.
    const left = strip.x0 * halfWidth - (index === 0 ? feather * 3 : 0.6);
    const right = strip.x1 * halfWidth + (index === strips.length - 1 ? feather * 3 : 0.6);
    headCtx.drawImage(
      texture,
      strip.u0 * textureWidth,
      sourceY,
      Math.max(0.5, (strip.u1 - strip.u0) * textureWidth),
      sourceHeight,
      left,
      destY,
      right - left,
      destHeight
    );
  });

  // 2. The real face's light and shadow, pressed into the fabric.
  headCtx.setTransform(1, 0, 0, 1, 0, 0);
  const roomLight = video ? captureFaceShading(layers, video, pose, size, width) : null;
  if (roomLight !== null) {
    headCtx.globalCompositeOperation = "hard-light";
    headCtx.globalAlpha = 0.72;
    headCtx.drawImage(layers.shade, 0, 0, size, size);
    headCtx.globalCompositeOperation = "source-over";
    // A studio-bright mask in a dim room is what reads as pasted on; match the exposure.
    headCtx.globalAlpha = Math.max(0, Math.min(0.55, 1 - roomLight / 0.5));
    headCtx.fillStyle = "#050104";
    headCtx.fillRect(0, 0, size, size);
    headCtx.globalAlpha = 1;
  }

  // 3. Roundness: the fabric falls away from the camera at the temples and under the jaw.
  headCtx.translate(size / 2, size / 2);
  headCtx.rotate(pose.roll);
  const temples = headCtx.createLinearGradient(-halfWidth, 0, halfWidth, 0);
  temples.addColorStop(0, "rgba(3,0,2,0.5)");
  temples.addColorStop(0.2, "rgba(3,0,2,0.06)");
  temples.addColorStop(0.5, "rgba(255,255,255,0.03)");
  temples.addColorStop(0.8, "rgba(3,0,2,0.06)");
  temples.addColorStop(1, "rgba(3,0,2,0.5)");
  headCtx.fillStyle = temples;
  headCtx.fillRect(-size, -size, size * 2, size * 2);
  const jaw = headCtx.createLinearGradient(0, halfHeight * 0.35, 0, halfHeight);
  jaw.addColorStop(0, "rgba(5,0,2,0)");
  jaw.addColorStop(1, "rgba(5,0,2,0.34)");
  headCtx.fillStyle = jaw;
  headCtx.fillRect(-size, halfHeight * 0.35, size * 2, size);

  // 4. Cut the hood out with a soft edge instead of a sticker outline.
  matteCtx.setTransform(1, 0, 0, 1, 0, 0);
  matteCtx.clearRect(0, 0, size, size);
  matteCtx.translate(size / 2, size / 2);
  matteCtx.rotate(pose.roll);
  matteCtx.shadowColor = "#000";
  matteCtx.shadowBlur = feather;
  matteCtx.fillStyle = "#000";
  matteCtx.fill(hoodPath(halfWidth - feather * 0.5, halfHeight - feather * 0.5));
  headCtx.setTransform(1, 0, 0, 1, 0, 0);
  headCtx.globalCompositeOperation = "destination-in";
  headCtx.drawImage(matte, 0, 0);
  headCtx.globalCompositeOperation = "source-over";

  // 5. A soft shadow on the neck grounds the hood on the body, then the hood itself.
  ctx.save();
  ctx.translate(pose.x, pose.y);
  ctx.rotate(pose.roll);
  ctx.scale(1, 0.34);
  const shadowY = (halfHeight * 0.97) / 0.34;
  const neckShadow = ctx.createRadialGradient(0, shadowY, 0, 0, shadowY, halfWidth * 0.86);
  neckShadow.addColorStop(0, "rgba(0,0,0,0.42)");
  neckShadow.addColorStop(0.55, "rgba(0,0,0,0.2)");
  neckShadow.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = neckShadow;
  ctx.fillRect(-halfWidth, shadowY - halfWidth, halfWidth * 2, halfWidth * 2);
  ctx.restore();
  ctx.drawImage(head, pose.x - size / 2, pose.y - size / 2);
}

function curvePoint(
  start: CanvasPoint,
  control: CanvasPoint,
  end: CanvasPoint,
  t: number
): CanvasPoint {
  const inv = 1 - t;
  return {
    x: inv * inv * start.x + 2 * inv * t * control.x + t * t * end.x,
    y: inv * inv * start.y + 2 * inv * t * control.y + t * t * end.y,
  };
}

function drawSilkBundle(
  ctx: CanvasRenderingContext2D,
  start: CanvasPoint,
  end: CanvasPoint,
  trace: WebTrace,
  height: number
): CanvasPoint {
  const travel = easeOutCubic(trace.progress);
  const tip = {
    x: start.x + (end.x - start.x) * travel,
    y: start.y + (end.y - start.y) * travel,
  };
  const dx = tip.x - start.x;
  const dy = tip.y - start.y;
  const length = Math.max(1, Math.hypot(dx, dy));
  const nx = -dy / length;
  const ny = dx / length;
  const snap = Math.sin(trace.seed * 18 + (1 - trace.life) * 16) * trace.life;
  const bend = Math.min(height * 0.026, length * 0.08) * snap;
  const gravity = Math.min(height * 0.022, length * 0.055) * travel;
  const midpoint = {
    x: (start.x + tip.x) / 2 + nx * bend,
    y: (start.y + tip.y) / 2 + ny * bend + gravity,
  };

  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  const fibers = [
    { offset: -2.2, width: 0.8, alpha: 0.42 },
    { offset: -0.7, width: 1.25, alpha: 0.72 },
    { offset: 0.7, width: 1.1, alpha: 0.62 },
    { offset: 2.1, width: 0.65, alpha: 0.34 },
  ];
  for (const fiber of fibers) {
    ctx.strokeStyle = `rgba(248,250,252,${fiber.alpha * trace.life})`;
    ctx.lineWidth = Math.max(0.75, fiber.width * (height / 480));
    ctx.beginPath();
    ctx.moveTo(start.x + nx * fiber.offset, start.y + ny * fiber.offset);
    ctx.quadraticCurveTo(
      midpoint.x + nx * fiber.offset * 1.8,
      midpoint.y + ny * fiber.offset * 1.8,
      tip.x + nx * fiber.offset * 0.35,
      tip.y + ny * fiber.offset * 0.35
    );
    ctx.stroke();
  }

  // Tiny cross-fibres make the strand read as spun webbing instead of a glowing beam.
  ctx.strokeStyle = `rgba(255,255,255,${0.32 * trace.life})`;
  ctx.lineWidth = Math.max(0.6, height * 0.0012);
  for (let t = 0.14; t < travel - 0.04; t += 0.13) {
    const point = curvePoint(start, midpoint, tip, t / Math.max(travel, 0.001));
    const half = 2.5 + 2 * Math.sin(trace.seed * 20 + t * 17);
    ctx.beginPath();
    ctx.moveTo(point.x - nx * half, point.y - ny * half);
    ctx.lineTo(point.x + nx * half, point.y + ny * half);
    ctx.stroke();
  }

  // The leading silk glob stretches forward while the shot is still airborne.
  if (trace.progress < 1) {
    const pulse = 1 + Math.sin(trace.progress * Math.PI) * 0.5;
    ctx.fillStyle = `rgba(255,255,255,${0.88 * trace.life})`;
    ctx.beginPath();
    ctx.ellipse(tip.x, tip.y, height * 0.006 * pulse, height * 0.0035, Math.atan2(dy, dx), 0, Math.PI * 2);
    ctx.fill();
    for (let i = 0; i < 5; i += 1) {
      const angle = trace.seed * 9 + (i / 5) * Math.PI * 2;
      ctx.strokeStyle = `rgba(248,250,252,${0.48 * trace.life})`;
      ctx.beginPath();
      ctx.moveTo(tip.x, tip.y);
      ctx.lineTo(tip.x + Math.cos(angle) * height * 0.012, tip.y + Math.sin(angle) * height * 0.012);
      ctx.stroke();
    }
  }
  return tip;
}

function drawStickyImpact(
  ctx: CanvasRenderingContext2D,
  center: CanvasPoint,
  trace: WebTrace,
  height: number
): void {
  if (!trace.hit || trace.progress < 0.78) return;
  const spread = easeOutCubic((trace.progress - 0.78) / 0.22);
  const radius = Math.max(height * 0.042, trace.impactRadius * height * 1.35) * spread;
  const points: CanvasPoint[] = [];
  const spokes = 10;
  for (let i = 0; i < spokes; i += 1) {
    const angle = (i / spokes) * Math.PI * 2 + trace.seed * 0.7;
    const irregular = 0.76 + 0.22 * Math.sin(i * 4.71 + trace.seed * 19);
    points.push({
      x: center.x + Math.cos(angle) * radius * irregular,
      y: center.y + Math.sin(angle) * radius * irregular,
    });
  }

  ctx.strokeStyle = `rgba(248,250,252,${0.76 * trace.life * spread})`;
  ctx.lineWidth = Math.max(0.8, height * 0.0022);
  for (const point of points) {
    ctx.beginPath();
    ctx.moveTo(center.x, center.y);
    ctx.quadraticCurveTo(
      (center.x + point.x) / 2 + Math.sin(point.y) * 2,
      (center.y + point.y) / 2 + Math.cos(point.x) * 2,
      point.x,
      point.y
    );
    ctx.stroke();
  }

  // Two irregular rings bind the radial strands into a sticky, expanding web patch.
  for (const ring of [0.48, 0.82]) {
    ctx.beginPath();
    points.forEach((point, index) => {
      const x = center.x + (point.x - center.x) * ring;
      const y = center.y + (point.y - center.y) * ring;
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.stroke();
  }

  ctx.fillStyle = `rgba(255,255,255,${0.9 * trace.life * spread})`;
  ctx.beginPath();
  ctx.arc(center.x, center.y, Math.max(2, height * 0.006), 0, Math.PI * 2);
  ctx.fill();
}

export function drawWebSlingerScene(
  ctx: CanvasRenderingContext2D,
  scene: WebSlingerScene,
  width: number,
  height: number
): void {
  ctx.clearRect(0, 0, width, height);

  if (scene.face) drawTrackedMask(ctx, scene.face, width, height, scene.video ?? null);

  for (const target of scene.targets) {
    const x = mirrorX(target.x, width);
    const y = target.y * height;
    const r = target.radius * height;
    ctx.save();
    ctx.translate(x, y);
    ctx.strokeStyle = "rgba(248,250,252,0.92)";
    ctx.fillStyle = "rgba(190,24,45,0.58)";
    ctx.lineWidth = Math.max(3, height * 0.006);
    ctx.beginPath();
    ctx.arc(0, 0, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.strokeStyle = "rgba(248,250,252,0.72)";
    ctx.lineWidth = Math.max(2, height * 0.003);
    ctx.beginPath();
    ctx.moveTo(-r * 0.62, 0);
    ctx.lineTo(r * 0.62, 0);
    ctx.moveTo(0, -r * 0.62);
    ctx.lineTo(0, r * 0.62);
    ctx.stroke();
    ctx.restore();
  }

  for (const trace of scene.traces) {
    const liveWrist = scene.wrists[trace.hand];
    const start = {
      x: mirrorX(liveWrist?.x ?? trace.x, width),
      y: (liveWrist?.y ?? trace.y) * height,
    };
    const end = { x: mirrorX(trace.x2, width), y: trace.y2 * height };
    ctx.save();
    const tip = drawSilkBundle(ctx, start, end, trace, height);
    drawStickyImpact(ctx, end, trace, height);

    // A brief spray at the palm sells the pressure release from the web shooter.
    if (trace.progress < 0.34) {
      const burst = 1 - trace.progress / 0.34;
      for (let i = 0; i < 6; i += 1) {
        const angle = trace.seed * 13 + i * 1.31;
        const distance = height * 0.018 * burst;
        ctx.fillStyle = `rgba(248,250,252,${0.65 * burst})`;
        ctx.beginPath();
        ctx.arc(
          start.x + Math.cos(angle) * distance,
          start.y + Math.sin(angle) * distance,
          Math.max(0.8, height * 0.0025 * burst),
          0,
          Math.PI * 2
        );
        ctx.fill();
      }
    }

    // Keep the hit point bright while tension travels down the attached strand.
    if (trace.hit && trace.progress >= 1) {
      ctx.fillStyle = `rgba(255,255,255,${0.55 * trace.life})`;
      ctx.beginPath();
      ctx.arc(tip.x, tip.y, Math.max(1.5, height * 0.004), 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  for (const wrist of scene.wrists) {
    if (!wrist) continue;
    ctx.fillStyle = "#f8fafc";
    ctx.strokeStyle = "#be123c";
    ctx.lineWidth = Math.max(3, height * 0.005);
    ctx.beginPath();
    ctx.arc(mirrorX(wrist.x, width), wrist.y * height, height * 0.016, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
}
