import { describe, expect, it } from "vitest";
import type { Analysis, Detection } from "../api";
import { DICTS, type Lang, type TFunc } from "../lib/i18n";
import { movementMistakes } from "../lib/movementMistakes";
import { analysisSpeech, repSpeech } from "../lib/voiceText";

const tFor = (lang: Lang): TFunc => (key, vars) => {
  let s = DICTS[lang][key] ?? DICTS.en[key] ?? key;
  for (const [k, v] of Object.entries(vars ?? {})) s = s.replace(`{${k}}`, String(v));
  return s;
};

const detection = (fault_id: string, fault_name: string, severity: number) =>
  ({ fault_id, fault_name, severity }) as Detection;
const analysis = (detections: Detection[], movement?: string) => ({ detections, movement }) as Analysis;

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

describe("analysisSpeech", () => {
  it("says so when nothing was detected", () => {
    expect(analysisSpeech(analysis([], "Squat"), "en", tFor("en")))
      .toBe("Analysis complete. No clear form faults detected.");
  });

  it("names each fault once, worst first, then the first fix for the worst", () => {
    const text = analysisSpeech(
      analysis([
        detection("shallow_depth", "Shallow Depth", 0.3),
        detection("excessive_forward_lean", "Excessive Forward Lean", 0.9),
        detection("shallow_depth", "Shallow Depth", 0.5),
      ], "Squat"),
      "zh-Hant",
      tFor("zh-Hant"),
    );
    const squat = (id: string) => movementMistakes("Squat").find((m) => m.id === id)!;
    const lean = squat("excessive_forward_lean");
    expect(text).toBe(
      `分析完成，發現 2 個問題：${lean.title["zh-Hant"]}、${squat("shallow_depth").title["zh-Hant"]}。 ` +
        `先改這一點：${lean.fixes["zh-Hant"][0]}`
    );
  });

  it("uses the singular wording for one fault and defaults the movement to Squat", () => {
    const text = analysisSpeech(analysis([detection("shallow_depth", "Shallow Depth", 0.5)]), "en", tFor("en"));
    const title = movementMistakes("Squat").find((m) => m.id === "shallow_depth")!.title.en;
    expect(text.startsWith(`Analysis complete. Found 1 issue: ${title}. Fix this first: `)).toBe(true);
  });

  it("falls back to the fault label, then the detector's name, for a fault the page does not list", () => {
    const text = analysisSpeech(
      analysis([detection("butt_wink", "Butt Wink", 0.9), detection("mystery", "Mystery Fault", 0.5)], "Squat"),
      "zh-Hant",
      tFor("zh-Hant"),
    );
    expect(text).toBe(`分析完成，發現 2 個問題：${DICTS["zh-Hant"]["fault.butt_wink"]}、Mystery Fault。`);
  });

  it("reads out at most three faults but counts them all", () => {
    const text = analysisSpeech(
      analysis([
        detection("a", "Fault A", 0.9), detection("b", "Fault B", 0.8),
        detection("c", "Fault C", 0.7), detection("d", "Fault D", 0.6),
      ], "Squat"),
      "en",
      tFor("en"),
    );
    expect(text).toBe("Analysis complete. Found 4 issues: Fault A, Fault B, Fault C.");
  });
});
