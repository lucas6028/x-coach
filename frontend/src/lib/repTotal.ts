import type { Analysis } from "../api";

/**
 * How many repetitions the clip held, or undefined when the analysis found none to count.
 *
 * NOT `detections[].rep_count`: that is how many reps ONE FAULT occurred in, so a 10-rep set with
 * one shallow rep read "1" and a clean set read nothing. `reps.detected` is the same number the
 * timeline caption prints ("6 reps found, analyzed #1, #3, #6") and the one the rep indices run up
 * to, so the tile can never disagree with them. A movement the browser does not segment
 * (`segmentation_disabled`) reports `detected: 0`, so its tile hides.
 */
export function repTotal(analysis: Analysis): number | undefined {
  const detected = analysis.reps?.detected ?? 0;
  return detected > 0 ? detected : undefined;
}
