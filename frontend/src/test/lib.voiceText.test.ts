import { describe, expect, it } from "vitest";
import { MAX_CLIP_COUNT } from "../lib/cueAudio";
import { DICTS, type Lang, type TFunc } from "../lib/i18n";
import { repClips, repSpeech } from "../lib/voiceText";

const tFor = (lang: Lang): TFunc => (key, vars) => {
  let s = DICTS[lang][key] ?? DICTS.en[key] ?? key;
  for (const [k, v] of Object.entries(vars ?? {})) s = s.replace(`{${k}}`, String(v));
  return s;
};

describe("repSpeech", () => {
  const t = tFor("zh-Hant");
  it("says only the count for an unremarkable rep", () => {
    expect(repSpeech({ rep: 4, cue: null, praise: false }, t)).toBe("4");
  });
  it("adds the cue, in the app language", () => {
    expect(repSpeech({ rep: 2, cue: "shallow_depth", praise: false }, t)).toBe("2, 再蹲深一點");
    expect(repSpeech({ rep: 2, cue: "excessive_forward_lean", praise: false }, tFor("en")))
      .toBe("2, chest up, less forward lean");
  });
  it("adds praise for a corrected rep", () => {
    expect(repSpeech({ rep: 3, cue: null, praise: true }, t)).toBe("3, 很好");
  });
});

describe("repClips", () => {
  it("names the recordings for the same utterance", () => {
    expect(repClips({ rep: 4, cue: null, praise: false })).toEqual(["4"]);
    expect(repClips({ rep: 2, cue: "shallow_depth", praise: false })).toEqual(["2", "shallow_depth"]);
    expect(repClips({ rep: 3, cue: null, praise: true })).toEqual(["3", "praise"]);
  });
  it("leaves a count past the recorded range wholly to the synthesiser", () => {
    expect(repClips({ rep: MAX_CLIP_COUNT, cue: null, praise: false })).toEqual([String(MAX_CLIP_COUNT)]);
    expect(repClips({ rep: MAX_CLIP_COUNT + 1, cue: "shallow_depth", praise: false })).toEqual([]);
  });
});
