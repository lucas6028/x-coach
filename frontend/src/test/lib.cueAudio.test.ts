import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  clipIds,
  MAX_CLIP_COUNT,
  playClips,
  preloadCueClips,
  resetCueAudio,
  stopClips,
  unlockCueAudio,
} from "../lib/cueAudio";

class FakeSource {
  buffer: unknown = null;
  connect = vi.fn();
  start = vi.fn();
  stop = vi.fn();
}

class FakeContext {
  static last: FakeContext;
  state = "suspended";
  currentTime = 10;
  destination = {};
  sources: FakeSource[] = [];
  constructor() {
    FakeContext.last = this;
  }
  resume = vi.fn(async () => {
    this.state = "running";
  });
  decodeAudioData = vi.fn(async (data: ArrayBuffer) => ({ duration: data.byteLength }));
  createBufferSource = () => {
    const source = new FakeSource();
    this.sources.push(source);
    return source;
  };
}

/** Every clip is `seconds` bytes long, which FakeContext reports as its duration. */
function installAudio(missing: string[] = []) {
  vi.stubGlobal("AudioContext", FakeContext);
  const fetchMock = vi.fn(async (url: string) => {
    const ok = !missing.some((clip) => url.endsWith(`/${clip}.mp3`));
    return { ok, arrayBuffer: async () => new ArrayBuffer(2) };
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

beforeEach(() => resetCueAudio());
afterEach(() => vi.unstubAllGlobals());

describe("cueAudio", () => {
  it("does nothing without Web Audio", async () => {
    await preloadCueClips("en");
    expect(() => unlockCueAudio()).not.toThrow();
    expect(playClips(["1"], "en")).toBe(false);
  });

  it("has a recording for every count and phrase the live coach can say", () => {
    expect(clipIds()).toContain("1");
    expect(clipIds()).toContain(String(MAX_CLIP_COUNT));
    expect(clipIds()).toEqual(expect.arrayContaining(["start", "shallow_depth", "excessive_forward_lean", "praise"]));
  });

  it("loads one language's clips once", async () => {
    const fetchMock = installAudio();
    await preloadCueClips("zh-Hant");
    await preloadCueClips("zh-Hant");
    expect(fetchMock).toHaveBeenCalledTimes(clipIds().length);
    expect(fetchMock).toHaveBeenCalledWith("/voice/zh-Hant/start.mp3");
  });

  it("stays silent until a gesture has unlocked audio", async () => {
    installAudio();
    await preloadCueClips("en");
    expect(playClips(["1"], "en")).toBe(false);
    unlockCueAudio();
    // Playable in the same tap, before resume() has settled — that is when "start" is spoken.
    expect(playClips(["start"], "en")).toBe(true);
    await Promise.resolve();
    expect(playClips(["1"], "en")).toBe(true);
  });

  it("goes back to silent if the browser refuses to resume", async () => {
    installAudio();
    await preloadCueClips("en");
    FakeContext.last.resume.mockRejectedValueOnce(new Error("no gesture"));
    unlockCueAudio();
    await Promise.resolve();
    await Promise.resolve();
    expect(playClips(["1"], "en")).toBe(false);
  });

  it("schedules a count and its cue back to back, cutting off the previous cue", async () => {
    installAudio();
    await preloadCueClips("en");
    unlockCueAudio();
    await Promise.resolve();
    const ctx = FakeContext.last;

    expect(playClips(["2", "shallow_depth"], "en")).toBe(true);
    const [count, cue] = ctx.sources;
    expect(count.start).toHaveBeenCalledWith(10);
    expect(cue.start.mock.calls[0][0]).toBeGreaterThan(12);

    playClips(["3"], "en");
    expect(count.stop).toHaveBeenCalled();
    expect(cue.stop).toHaveBeenCalled();
    stopClips();
    expect(ctx.sources[2].stop).toHaveBeenCalled();
  });

  it("plays nothing when any clip of the line is missing, or is another language's", async () => {
    installAudio(["praise"]);
    await preloadCueClips("en");
    unlockCueAudio();
    await Promise.resolve();
    expect(playClips(["3", "praise"], "en")).toBe(false);
    expect(playClips(["3"], "zh-Hant")).toBe(false);
    expect(playClips([], "en")).toBe(false);
    expect(FakeContext.last.sources).toHaveLength(0);
  });
});
