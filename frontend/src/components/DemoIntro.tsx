import { WarningCircle } from "@phosphor-icons/react";
import { motion, useReducedMotion } from "motion/react";
import { movementLabel, useI18n } from "../lib/i18n";
import CaptureStudio from "./CaptureStudio";
import type { AnalysisProgress } from "../lib/analysisProgress";
import type { PoseTier } from "../lib/poseTier";
import { LumenLoader } from "./LumenLoader";
import WhileYouWait, { hasMovementGuide } from "./WhileYouWait";

interface Props {
  onBlob: (blob: Blob, tier: PoseTier) => void;
  onError: (msg: string) => void;
  loading: boolean;
  statusMsg: string;
  /** Measured progress of an upload analysis; null/omitted for waits with nothing to measure, which
   *  keep the plain `statusMsg` caption. */
  progress?: AnalysisProgress | null;
  error: string;
  movement: string;
  /** Non-empty when the requested movement is KNOWN not to be analyzable; the dropzone stays
   *  hidden. Empty while the catalog is still in flight. */
  movementError: string;
  /** False until GET /api/movements settles. The dropzone waits, so a slow network cannot let
   *  someone upload against a movement we have not confirmed. */
  movementsLoaded: boolean;
  /** The extraction tier, owned by the studio header (StudioTitleBar) since the reference design
   *  moved every analysis control up into the page header. */
  tier: PoseTier;
  /** True when the studio was opened with `?capture=record` — the movement detail page's "Start
   *  recording" card. Opens the capture panel on the camera instead of the dropzone. */
  record?: boolean;
}

// The studio's pre-analysis state, in the reference palette: actions on the left, the movement's
// own guide (steps + common mistakes) on the right. The movement selector that used to
// sit above the dropzone now lives in the page header, so there is exactly one of it.
export default function DemoIntro({
  onBlob,
  onError,
  loading,
  statusMsg,
  progress,
  error,
  movement,
  movementError,
  movementsLoaded,
  tier,
  record,
}: Props) {
  const { t } = useI18n();
  const reduce = useReducedMotion();
  // Phase-named so the wait says what it is doing, with seconds only where they were measured —
  // the server phase reports none (see lib/analysisProgress).
  let caption = statusMsg;
  if (loading && progress) {
    caption = t(`app.progress.${progress.phase}`, { pct: Math.round(progress.fraction * 100) });
    if (progress.remainingSec !== null) {
      caption += ` · ${t("app.progress.eta", { sec: progress.remainingSec })}`;
    }
  }
  // The right column is the movement's guide — the same panel before, during and after an upload
  // (it used to be a generic "what comes back" promise until an analysis started). It waits for the
  // catalog to confirm the movement, since naming steps before that could describe a movement the
  // backend will reject, and stays out entirely for a movement with no authored guide.
  const showGuide = movementsLoaded && !movementError && hasMovementGuide(movement);

  return (
    <div className="mt-2 flex-1 overflow-y-auto scrollbar-thin">
      <motion.div
        initial={reduce ? false : { opacity: 0, y: 14 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5, ease: [0.16, 1, 0.3, 1] }}
        // px-4 below `lg` because that is where the phone shell renders (useIsMobile is the same
        // 1023px query) and its <main> carries no padding of its own — 16px is what every other
        // phone page inset uses. From `lg` up this sits inside the shell's already-padded card,
        // where the old 4px is all that's wanted.
        className="mx-auto flex min-h-full max-w-5xl flex-col justify-start gap-8 px-4 py-6 sm:gap-12 sm:py-10 lg:flex-row lg:items-center lg:justify-center lg:gap-16 lg:px-1"
      >
        {/* Left: message + actions */}
        <div className="lg:flex-1">
          <h2 className="font-display text-3xl font-bold leading-tight tracking-tight text-[#1e2142] md:text-4xl">
            {t("demo.heading", { movement: movementLabel(t, movement) })}
          </h2>
          <p className="mt-4 max-w-md leading-relaxed text-[#59648f]">{t("demo.sub")}</p>

          <div className="mt-8 max-w-md">
            {movementError ? (
              <p className="rounded-2xl border border-warning/40 bg-warning/10 px-3 py-2 text-sm text-[#1e2142]">
                {movementError}
              </p>
            ) : loading || !movementsLoaded ? (
              // Analysis waiting state: Lumen takes over the upload target and narrates the
              // pipeline (read pose → check mechanics → surface the reason) while it runs. The
              // loader carries its own navy stage, so no wrapper card is needed. The same loader
              // also covers the brief window before GET /api/movements settles, so the dropzone
              // never appears against an unconfirmed movement.
              <LumenLoader
                variant="scan"
                caption={caption}
                label={statusMsg}
                progress={loading && progress ? progress.fraction : undefined}
              />
            ) : (
              // The studio is never busy here — DemoIntro's own `loading` branch above already
              // covers the whole waiting state with Lumen, progress bar included.
              // `movement` is forwarded so the dropzone inside names what is being uploaded
              // ("Drop a Push-up video…") rather than a hardcoded squat.
              <CaptureStudio
                onBlob={onBlob}
                busy={false}
                progress={0}
                onError={onError}
                movement={movement}
                tier={tier}
                initialMode={record ? "record" : "upload"}
              />
            )}

            {error && (
              <div className="mt-4 flex items-start gap-2.5 rounded-2xl border border-[#ffe0e0] bg-[#fff5f5] p-3.5 text-sm text-[#e05252]">
                <WarningCircle size={18} className="shrink-0" />
                <div className="min-w-0">
                  <p className="font-medium">{t("demo.errorTitle")}</p>
                  <p className="mt-0.5 break-words opacity-80">{error}</p>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Right: the movement's steps and common mistakes (see `showGuide`). */}
        {showGuide && (
          <div className="lg:w-[26rem] lg:shrink-0">
            <WhileYouWait movement={movement} />
          </div>
        )}
      </motion.div>
    </div>
  );
}
