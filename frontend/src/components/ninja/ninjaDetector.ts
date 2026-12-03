// The MediaPipe + canvas boundary for Fruit Ninja. Isolated here (and excluded from coverage)
// because it needs WASM + WebGL + a real camera, none of which exist under jsdom. All the game
// reasoning lives in ../../lib/ninja/* and is unit-tested there.
import { type NormalizedLandmark } from "@mediapipe/tasks-vision";
import type { Entity } from "../../lib/ninja/physics";
import type { Piece } from "../../lib/ninja/pieces";

export type { NormalizedLandmark };
export { createPoseLandmarker } from "../poseLandmarker";

export type Point = { x: number; y: number };

export type Scene = {
  entities: Entity[];
  // Flying halves of just-sliced fruit.
  pieces: Piece[];
  // Recent wrist positions per hand (oldest→newest), for the blade trail.
  trails: Point[][];
  // Fleeting bomb flash (0..1 life) when a bomb just went off, or null.
  bombFlash: number | null;
  // Where the struck bomb was (life 1→0), so the blast is drawn on the spot instead of the bomb
  // just vanishing.
  blast?: { x: number; y: number; radius: number; life: number } | null;
  // Where a fruit just fell uncut (x only; life 1→0) — the "that cost a heart" marker.
  misses?: { x: number; life: number }[];
};

// Mirror horizontally so the selfie view feels natural.
const mx = (x: number, w: number) => (1 - x) * w;

const BLADE_COLORS = ["#22d3ee", "#f59e0b"];

export function drawScene(
  ctx: CanvasRenderingContext2D,
  scene: Scene,
  width: number,
  height: number
): void {
  ctx.clearRect(0, 0, width, height);

  // Fruits + bombs as big emoji. Mirror the *position* (like the selfie video and the blade
  // trail) so a fruit lines up with the hand the player sees; the glyph itself isn't flipped, so
  // it stays readable.
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const e of scene.entities) {
    ctx.font = `${Math.round(e.radius * 2 * height)}px serif`;
    ctx.fillText(e.emoji, mx(e.x, width), e.y * height);
  }

  // Sliced-fruit halves: draw the emoji clipped to one side in the piece's spinning, fading frame,
  // nudged outward along the cut so the two halves read as pulling apart.
  for (const p of scene.pieces) {
    const size = p.radius * 2 * height;
    ctx.save();
    ctx.translate(mx(p.x, width), p.y * height);
    ctx.rotate(p.rot);
    ctx.globalAlpha = Math.max(0, Math.min(1, p.life));
    ctx.beginPath();
    const gap = size * 0.06 * (1 - p.life); // seam opens as the halves drift apart
    if (p.half === "left") ctx.rect(-size, -size, size - gap, size * 2);
    else ctx.rect(gap, -size, size, size * 2);
    ctx.clip();
    ctx.font = `${Math.round(size)}px serif`;
    ctx.fillText(p.emoji, 0, 0);
    ctx.restore();
  }
  ctx.globalAlpha = 1;

  // Blade trails: a fading, thickening stroke through each hand's recent positions.
  scene.trails.forEach((trail, i) => {
    if (trail.length < 2) return;
    const color = BLADE_COLORS[i % BLADE_COLORS.length];
    for (let k = 1; k < trail.length; k += 1) {
      const a = trail[k - 1];
      const b = trail[k];
      const life = k / trail.length;
      ctx.strokeStyle = color;
      ctx.globalAlpha = life * 0.85;
      ctx.lineWidth = 2 + life * 10;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(mx(a.x, width), a.y * height);
      ctx.lineTo(mx(b.x, width), b.y * height);
      ctx.stroke();
    }
    // Bright blade tip.
    const tip = trail[trail.length - 1];
    ctx.globalAlpha = 1;
    ctx.fillStyle = "#f8fafc";
    ctx.beginPath();
    ctx.arc(mx(tip.x, width), tip.y * height, height * 0.012, 0, Math.PI * 2);
    ctx.fill();
  });
  ctx.globalAlpha = 1;

  // Missed fruit: a red ✕ on the bottom edge where it fell, fading out.
  for (const m of scene.misses ?? []) {
    const cx = mx(Math.max(0.06, Math.min(0.94, m.x)), width);
    const cy = height * 0.92;
    const arm = height * 0.045;
    ctx.globalAlpha = Math.max(0, Math.min(1, m.life));
    ctx.strokeStyle = "#ef4444";
    ctx.lineWidth = height * 0.016;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(cx - arm, cy - arm);
    ctx.lineTo(cx + arm, cy + arm);
    ctx.moveTo(cx + arm, cy - arm);
    ctx.lineTo(cx - arm, cy + arm);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;

  // Bomb blast: a red full-screen flash that fades out.
  if (scene.bombFlash != null) {
    ctx.fillStyle = `rgba(239,68,68,${0.5 * scene.bombFlash})`;
    ctx.fillRect(0, 0, width, height);
  }

  // ...and the explosion itself, on top of the flash, where the bomb was: a 💥 that swells plus
  // an expanding shock ring, so it's unmistakable which bomb the blade caught.
  if (scene.blast) {
    const b = scene.blast;
    const grow = 1 - Math.max(0, Math.min(1, b.life));
    const cx = mx(b.x, width);
    const cy = b.y * height;
    const size = b.radius * 2 * height * (1.6 + 1.8 * grow);
    ctx.globalAlpha = 1;
    ctx.font = `${Math.round(size)}px serif`;
    ctx.fillText("💥", cx, cy);
    ctx.globalAlpha = 1 - grow;
    ctx.strokeStyle = "#fde047";
    ctx.lineWidth = height * 0.012;
    ctx.beginPath();
    ctx.arc(cx, cy, size * (0.6 + grow), 0, Math.PI * 2);
    ctx.stroke();
    ctx.globalAlpha = 1;
  }
}
