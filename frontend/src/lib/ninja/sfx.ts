// Sound effects for Fruit Ninja, synthesised on the fly with Web Audio — no audio files to ship or
// license, and nothing to download before the first swing. Each effect is a few oscillators and a
// burst of filtered noise with a short envelope.
//
// Everything degrades to silence: no AudioContext, a context the browser has not unlocked yet, or
// the player's mute switch all make playSfx a no-op, so the game loop never has to care.

export type Sfx = "swoosh" | "slice" | "miss" | "bomb" | "over" | "tick" | "go";

const MUTE_KEY = "xcoach.ninja.sfxMuted";
// Overall level, so the effects sit under (not on top of) whatever else the device is playing.
const MASTER = 0.5;
// Each cut in a combo raises the slice blip by a semitone, up to an octave.
const MAX_COMBO_STEPS = 12;

type Ctor = typeof AudioContext;

let context: AudioContext | null = null;
let noise: AudioBuffer | null = null;
let muted: boolean | null = null;

function audioContext(): AudioContext | null {
  if (context) return context;
  if (typeof window === "undefined") return null;
  const Ctx: Ctor | undefined =
    window.AudioContext ?? (window as unknown as { webkitAudioContext?: Ctor }).webkitAudioContext;
  if (!Ctx) return null;
  try {
    context = new Ctx();
  } catch {
    return null;
  }
  return context;
}

export function isSfxMuted(): boolean {
  if (muted === null) {
    try {
      muted = window.localStorage.getItem(MUTE_KEY) === "1";
    } catch {
      muted = false;
    }
  }
  return muted;
}

export function setSfxMuted(next: boolean): void {
  muted = next;
  try {
    window.localStorage.setItem(MUTE_KEY, next ? "1" : "0");
  } catch {
    /* private mode: the choice just lasts for this visit */
  }
}

/** Call from inside a tap: browsers keep audio suspended until a user gesture resumes it. */
export function unlockSfx(): void {
  const ctx = audioContext();
  if (!ctx || ctx.state !== "suspended") return;
  void ctx.resume().catch(() => {});
}

// One second of white noise, generated once and replayed (filtered) by every noisy effect.
function noiseBuffer(ctx: AudioContext): AudioBuffer {
  if (!noise) {
    noise = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate);
    const data = noise.getChannelData(0);
    for (let i = 0; i < data.length; i += 1) data[i] = Math.random() * 2 - 1;
  }
  return noise;
}

type Sweep = { from: number; to: number };

// A burst of noise through a swept filter, with an attack/decay envelope.
function noiseBurst(
  ctx: AudioContext,
  at: number,
  opts: { type: BiquadFilterType; freq: Sweep; q?: number; peak: number; attack: number; dur: number }
): void {
  const src = ctx.createBufferSource();
  src.buffer = noiseBuffer(ctx);
  const filter = ctx.createBiquadFilter();
  filter.type = opts.type;
  filter.Q.setValueAtTime(opts.q ?? 1, at);
  filter.frequency.setValueAtTime(opts.freq.from, at);
  filter.frequency.exponentialRampToValueAtTime(opts.freq.to, at + opts.dur);
  const gain = ctx.createGain();
  gain.gain.setValueAtTime(0.0001, at);
  gain.gain.linearRampToValueAtTime(opts.peak * MASTER, at + opts.attack);
  gain.gain.exponentialRampToValueAtTime(0.0001, at + opts.dur);
  src.connect(filter);
  filter.connect(gain);
  gain.connect(ctx.destination);
  src.start(at);
  src.stop(at + opts.dur + 0.02);
}

// A pitched tone gliding between two frequencies, with a fast attack and an exponential tail.
function tone(
  ctx: AudioContext,
  at: number,
  opts: { type: OscillatorType; freq: Sweep; peak: number; dur: number }
): void {
  const osc = ctx.createOscillator();
  osc.type = opts.type;
  osc.frequency.setValueAtTime(opts.freq.from, at);
  osc.frequency.exponentialRampToValueAtTime(opts.freq.to, at + opts.dur);
  const gain = ctx.createGain();
  gain.gain.setValueAtTime(0.0001, at);
  gain.gain.linearRampToValueAtTime(opts.peak * MASTER, at + 0.008);
  gain.gain.exponentialRampToValueAtTime(0.0001, at + opts.dur);
  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.start(at);
  osc.stop(at + opts.dur + 0.02);
}

/**
 * Play one effect now. `combo` (slice only) pitches the blip up as a combo builds. Returns whether
 * anything was scheduled — false when muted, unsupported, or the context is still locked.
 */
export function playSfx(name: Sfx, opts: { combo?: number } = {}): boolean {
  if (isSfxMuted()) return false;
  const ctx = audioContext();
  if (!ctx || ctx.state !== "running") return false;
  const t = ctx.currentTime;

  switch (name) {
    case "swoosh":
      // Air off the blade: a band of noise sweeping upward.
      noiseBurst(ctx, t, {
        type: "bandpass",
        freq: { from: 500, to: 2600 },
        q: 1.2,
        peak: 0.35,
        attack: 0.05,
        dur: 0.2,
      });
      break;
    case "slice": {
      // A wet "thwip": a bright noise snap plus a blip that drops, a semitone higher per combo cut.
      const steps = Math.max(0, Math.min(MAX_COMBO_STEPS, (opts.combo ?? 1) - 1));
      const base = 620 * 2 ** (steps / 12);
      noiseBurst(ctx, t, {
        type: "highpass",
        freq: { from: 3200, to: 900 },
        peak: 0.5,
        attack: 0.004,
        dur: 0.1,
      });
      tone(ctx, t, { type: "triangle", freq: { from: base, to: base * 0.5 }, peak: 0.55, dur: 0.14 });
      break;
    }
    case "miss":
      // A dull thud as the fruit hits the floor.
      tone(ctx, t, { type: "sine", freq: { from: 190, to: 60 }, peak: 0.8, dur: 0.32 });
      break;
    case "bomb":
      // A boom: a low rumble of noise closing down, over a sub drop.
      noiseBurst(ctx, t, {
        type: "lowpass",
        freq: { from: 1400, to: 70 },
        peak: 1.6,
        attack: 0.006,
        dur: 1.0,
      });
      tone(ctx, t, { type: "sine", freq: { from: 130, to: 32 }, peak: 1.4, dur: 0.8 });
      break;
    case "over":
      // Three falling notes for running out of lives.
      [440, 349, 262].forEach((f, i) => {
        tone(ctx, t + i * 0.16, { type: "triangle", freq: { from: f, to: f * 0.97 }, peak: 0.5, dur: 0.22 });
      });
      break;
    case "tick":
      tone(ctx, t, { type: "square", freq: { from: 660, to: 660 }, peak: 0.25, dur: 0.08 });
      break;
    case "go":
      tone(ctx, t, { type: "square", freq: { from: 990, to: 990 }, peak: 0.3, dur: 0.22 });
      break;
  }
  return true;
}

/** Test seam: forget the context, the cached noise, and the remembered mute choice. */
export function resetSfx(): void {
  context = null;
  noise = null;
  muted = null;
}
