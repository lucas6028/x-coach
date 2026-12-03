import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  isSfxMuted,
  playSfx,
  resetSfx,
  setSfxMuted,
  unlockSfx,
  type Sfx,
} from "../lib/ninja/sfx";

const param = () => ({
  setValueAtTime: vi.fn(),
  linearRampToValueAtTime: vi.fn(),
  exponentialRampToValueAtTime: vi.fn(),
});

class FakeNode {
  connect = vi.fn();
  start = vi.fn();
  stop = vi.fn();
  buffer: unknown = null;
  type = "";
  frequency = param();
  Q = param();
  gain = param();
}

class FakeContext {
  static last: FakeContext;
  static made = 0;
  state = "suspended";
  currentTime = 5;
  sampleRate = 100;
  destination = {};
  oscillators: FakeNode[] = [];
  noises: FakeNode[] = [];
  constructor() {
    FakeContext.last = this;
    FakeContext.made += 1;
  }
  resume = vi.fn(async () => {
    this.state = "running";
  });
  createBuffer = vi.fn((_ch: number, length: number) => ({
    getChannelData: () => new Float32Array(length),
  }));
  createBufferSource = () => {
    const n = new FakeNode();
    this.noises.push(n);
    return n;
  };
  createOscillator = () => {
    const n = new FakeNode();
    this.oscillators.push(n);
    return n;
  };
  createBiquadFilter = () => new FakeNode();
  createGain = () => new FakeNode();
}

async function running(): Promise<FakeContext> {
  vi.stubGlobal("AudioContext", FakeContext);
  unlockSfx();
  await Promise.resolve();
  return FakeContext.last;
}

beforeEach(() => {
  resetSfx();
  window.localStorage.clear();
  FakeContext.made = 0;
});
afterEach(() => vi.unstubAllGlobals());

describe("ninja sfx", () => {
  it("is silent, without throwing, when Web Audio is missing", () => {
    vi.stubGlobal("AudioContext", undefined);
    expect(() => unlockSfx()).not.toThrow();
    expect(playSfx("slice")).toBe(false);
  });

  it("is silent when the context cannot be constructed", () => {
    vi.stubGlobal(
      "AudioContext",
      class {
        constructor() {
          throw new Error("no audio device");
        }
      }
    );
    expect(playSfx("bomb")).toBe(false);
  });

  it("stays silent until a tap unlocks the context, then plays", async () => {
    vi.stubGlobal("AudioContext", FakeContext);
    expect(playSfx("slice")).toBe(false);
    unlockSfx();
    expect(FakeContext.last.resume).toHaveBeenCalledOnce();
    await Promise.resolve();
    expect(playSfx("slice")).toBe(true);
    // A second unlock on a running context is a no-op, and the context is reused.
    unlockSfx();
    expect(FakeContext.last.resume).toHaveBeenCalledOnce();
    expect(FakeContext.made).toBe(1);
  });

  it("schedules every effect on the audio clock", async () => {
    const ctx = await running();
    const all: Sfx[] = ["swoosh", "slice", "miss", "bomb", "over", "tick", "go"];
    for (const name of all) expect(playSfx(name)).toBe(true);
    const started = [...ctx.oscillators, ...ctx.noises];
    expect(started.length).toBeGreaterThan(all.length);
    for (const node of started) {
      expect(node.start).toHaveBeenCalledOnce();
      expect(node.start.mock.calls[0][0]).toBeGreaterThanOrEqual(ctx.currentTime);
      expect(node.stop).toHaveBeenCalledOnce();
    }
    // The noise is generated once and shared.
    expect(ctx.createBuffer).toHaveBeenCalledOnce();
  });

  it("raises the slice pitch a semitone per combo cut, capped at an octave", async () => {
    const ctx = await running();
    const pitch = (combo?: number) => {
      playSfx("slice", { combo });
      const osc = ctx.oscillators[ctx.oscillators.length - 1];
      return osc.frequency.setValueAtTime.mock.calls[0][0] as number;
    };
    const base = pitch();
    expect(pitch(1)).toBeCloseTo(base, 6);
    expect(pitch(2)).toBeCloseTo(base * 2 ** (1 / 12), 6);
    expect(pitch(13)).toBeCloseTo(base * 2, 6);
    expect(pitch(99)).toBeCloseTo(base * 2, 6);
  });

  it("plays nothing while muted, and remembers the choice", async () => {
    const ctx = await running();
    expect(isSfxMuted()).toBe(false);
    setSfxMuted(true);
    expect(playSfx("bomb")).toBe(false);
    expect(ctx.oscillators).toHaveLength(0);
    // A fresh page load reads the stored choice back.
    resetSfx();
    expect(isSfxMuted()).toBe(true);
    setSfxMuted(false);
    resetSfx();
    expect(isSfxMuted()).toBe(false);
  });

  it("survives storage being unavailable", () => {
    const get = vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("denied");
    });
    const set = vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("denied");
    });
    expect(isSfxMuted()).toBe(false);
    expect(() => setSfxMuted(true)).not.toThrow();
    expect(isSfxMuted()).toBe(true);
    get.mockRestore();
    set.mockRestore();
  });
});
