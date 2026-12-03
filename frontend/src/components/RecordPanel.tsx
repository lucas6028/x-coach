/* c8 ignore start — camera + MediaRecorder + WASM overlay glue, unrunnable under jsdom */
import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { SpeakerHigh, SpeakerSlash, X } from "@phosphor-icons/react";
import { CameraError, getCameraStream } from "../lib/camera";
import { LIVE_OVERLAY_TIER } from "../lib/poseTier";
import { POSE_CONNECTIONS } from "../lib/pose";
import { waitForVideoFrame } from "../lib/videoFrame";
import { createLivePoseSchedule, shouldRunLivePoseInference } from "../lib/livePoseScheduler";
import { useI18n } from "../lib/i18n";
import { createLiveCoach, liveCoachHasCues, liveCoachSupports, type LiveCoach } from "../lib/liveCoach";
import type { SignalLandmark } from "../lib/repSignal";
import { preloadCueClips, unlockCueAudio } from "../lib/cueAudio";
import { cancelSpeech, loadVoiceEnabled, saveVoiceEnabled, speakCue, voiceSupported } from "../lib/voice";
import { repClips, repSpeech } from "../lib/voiceText";

function pickMime(): string {
  const prefs = ["video/webm;codecs=vp9", "video/webm", "video/mp4"];
  return prefs.find((m) => MediaRecorder.isTypeSupported(m)) ?? "";
}

// A keyframe at least this often in the recording. The analysis reads the clip by SEEKING to each
// frame (lib/poseExtract's sampleFrames), and a seek decodes forward from the previous keyframe —
// so its cost grows with the distance to that keyframe. Left alone, Chrome's recorder emits about
// one keyframe per 100 frames. Measured on a 20 s squat recording (Heavy tier, desktop Edge):
// 6 → 39 keyframes, ~293 → ~80 ms per seek, whole analysis 107 s → 45 s, file 29% larger
// (PR #99). Chromium 113+;
// browsers that do not know the option ignore it (it is an unknown dictionary member to them).
const KEYFRAME_INTERVAL_MS = 500;

export default function RecordPanel({
  onRecorded,
  onError,
  fullscreen = false,
  onClose,
  movement,
}: {
  /** The movement being recorded: picks the live rep signal and whether form cues exist for it. */
  movement: string;
  onRecorded: (blob: Blob) => void;
  onError: (msg: string) => void;
  /** Phone layout: the camera covers the whole viewport instead of sitting in the page flow.
   *  Read once per mount — the two layouts are different trees, so the caller must remount
   *  (key) this panel when it flips, or the new <video> never gets the stream. */
  fullscreen?: boolean;
  /** Fullscreen only: leave the camera without recording. */
  onClose?: () => void;
}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunks = useRef<Blob[]>([]);
  const [recording, setRecording] = useState(false);
  const { t, lang } = useI18n();
  // Live coaching exists only between "start" and "stop": the walk to and from the camera would
  // otherwise be counted. The draw loop below is created once, so it reads these through refs.
  const coachRef = useRef<LiveCoach | null>(null);
  const speechRef = useRef({ t, lang });
  speechRef.current = { t, lang };
  const [reps, setReps] = useState(0);
  const [caption, setCaption] = useState("");
  const [voiceOn, setVoiceOn] = useState(loadVoiceEnabled);
  // Fetched while the user is still walking into frame, so the first count is already a clip.
  useEffect(() => {
    void preloadCueClips(lang);
  }, [lang]);
  const onErrorRef = useRef(onError);
  onErrorRef.current = onError;
  const onRecordedRef = useRef(onRecorded);
  onRecordedRef.current = onRecorded;

  useEffect(() => {
    let cancelled = false;
    let raf = 0;
    let ctx: CanvasRenderingContext2D | null = null;
    const poseSchedule = createLivePoseSchedule();
    let landmarker: { detectForVideo(v: HTMLVideoElement, t: number): { landmarks?: SignalLandmark[][] }; close(): void } | null = null;

    (async () => {
      try {
        // This stream is also recorded for later Heavy analysis and replay, so do not trade away
        // stored-video detail for the lighter live-overlay model.
        const stream = await getCameraStream({
          video: {
            facingMode: "user",
            width: { ideal: 1280 },
            height: { ideal: 720 },
            frameRate: { ideal: 30 },
          },
          audio: false,
        });
        if (cancelled) { stream.getTracks().forEach((t) => t.stop()); return; }
        streamRef.current = stream;
        const video = videoRef.current!;
        video.srcObject = stream;
        await video.play().catch(() => {});
        await waitForVideoFrame(video);
        const { createPoseLandmarker } = await import("./poseLandmarker");
        landmarker = await createPoseLandmarker(LIVE_OVERLAY_TIER);
        if (cancelled) { landmarker.close(); return; }
        const draw = () => {
          if (cancelled) return;
          const canvas = canvasRef.current!;
          ctx ??= canvas.getContext("2d");
          if (!ctx) {
            raf = requestAnimationFrame(draw);
            return;
          }
          if (!shouldRunLivePoseInference(poseSchedule, video.currentTime, performance.now())) {
            raf = requestAnimationFrame(draw);
            return;
          }
          // A canvas resize clears and reallocates the backing store, so resize only after a
          // genuine camera renegotiation rather than on every animation frame.
          if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
          }
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          const res = landmarker!.detectForVideo(video, performance.now());
          const pts = res.landmarks?.[0];
          const event = coachRef.current?.push(pts, performance.now());
          if (event) {
            const { t: say, lang: sayLang } = speechRef.current;
            setReps(event.rep);
            setCaption(event.cue ? say(`live.cue.${event.cue}`) : event.praise ? say("live.praise") : "");
            speakCue(repClips(event), repSpeech(event, say), sayLang);
          }
          if (pts) {
            ctx.strokeStyle = "#f97316";
            ctx.lineWidth = 3;
            for (const [a, b] of POSE_CONNECTIONS) {
              ctx.beginPath();
              ctx.moveTo(pts[a].x * canvas.width, pts[a].y * canvas.height);
              ctx.lineTo(pts[b].x * canvas.width, pts[b].y * canvas.height);
              ctx.stroke();
            }
          }
          raf = requestAnimationFrame(draw);
        };
        draw();
      } catch (err) {
        if (cancelled) return; // unmounted mid-init: cleanup already stopped the stream
        streamRef.current?.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
        const reason = err instanceof CameraError ? err.reason : "error";
        onErrorRef.current(reason === "unsupported" || reason === "timeout"
          ? "此裝置無法在瀏覽器內開啟相機，請改用上傳。"
          : "相機啟動失敗，請改用上傳。");
      }
    })();

    return () => {
      cancelled = true;
      cancelAnimationFrame(raf);
      cancelSpeech();
      streamRef.current?.getTracks().forEach((t) => t.stop());
      try { landmarker?.close(); } catch { /* noop */ }
      if (recorderRef.current && recorderRef.current.state !== "inactive") {
        recorderRef.current.onstop = null;
        recorderRef.current.stop();
      }
    };
  }, []);

  const start = () => {
    const stream = streamRef.current;
    if (!stream) return;
    chunks.current = [];
    const rec = new MediaRecorder(stream, {
      mimeType: pickMime(),
      videoKeyFrameIntervalDuration: KEYFRAME_INTERVAL_MS,
    } as MediaRecorderOptions);
    rec.ondataavailable = (e) => e.data.size && chunks.current.push(e.data);
    rec.onstop = () => onRecordedRef.current(new Blob(chunks.current, { type: rec.mimeType }));
    rec.start();
    recorderRef.current = rec;
    coachRef.current = createLiveCoach(movement);
    setReps(0);
    setCaption("");
    // Unlocked and spoken from inside the tap: mobile browsers only let a page make sound once a
    // user gesture has, and every later cue comes from the animation loop, not from a gesture.
    unlockCueAudio();
    speakCue(["start"], t("live.start"), lang);
    setRecording(true);
  };

  const stop = () => {
    recorderRef.current?.stop();
    coachRef.current = null;
    cancelSpeech();
    setRecording(false);
  };

  const recordButton = (
    <button
      onClick={recording ? stop : start}
      className="rounded-full bg-primary px-6 py-3 font-medium text-white active:translate-y-px"
    >
      {recording ? "停止並分析" : "開始錄影"}
    </button>
  );

  const toggleVoice = () => {
    const next = !voiceOn;
    saveVoiceEnabled(next);
    if (!next) cancelSpeech();
    setVoiceOn(next);
  };
  const counts = liveCoachSupports(movement);
  const hint = t(
    liveCoachHasCues(movement) ? "live.hint.cues" : counts ? "live.hint.countOnly" : "live.hint.none"
  );
  // The cue is also drawn, not only spoken: the phone may be muted, and the synthesiser may be
  // missing entirely (voiceSupported), in which case this is the whole feature.
  const liveHud = recording && counts && (
    <div className="pointer-events-none absolute inset-x-0 top-[max(env(safe-area-inset-top),1rem)] flex flex-col items-center gap-2">
      <div className="rounded-full bg-black/60 px-4 py-1 text-white" aria-live="polite">
        <span className="text-xs opacity-80">{t("live.reps")}</span>{" "}
        <span className="text-2xl font-semibold tabular-nums">{reps}</span>
      </div>
      {caption && (
        <div className="rounded-full bg-primary px-4 py-1 text-sm font-medium text-white">{caption}</div>
      )}
    </div>
  );
  const voiceButton = voiceSupported() && (
    <button
      onClick={toggleVoice}
      aria-label={t(voiceOn ? "voice.mute" : "voice.unmute")}
      aria-pressed={voiceOn}
      className="flex h-10 w-10 items-center justify-center rounded-full bg-black/50 text-white active:scale-95"
    >
      {voiceOn ? <SpeakerHigh size={20} weight="bold" /> : <SpeakerSlash size={20} weight="bold" />}
    </button>
  );

  if (fullscreen) {
    // Phone: the page header, the studio copy and the bottom nav together push the preview below
    // the fold, so the camera takes the whole viewport instead. Portalled to <body> because the
    // studio sits inside a motion-transformed (and glass, i.e. backdrop-filtered) ancestor, either
    // of which would turn `fixed` into "fixed to that ancestor". `object-contain` on BOTH the video
    // and the canvas keeps the skeleton registered to the letterboxed picture — they share one
    // intrinsic size, so they letterbox identically. 100dvh, not inset-0's 100vh, so the record
    // button is not hidden under a mobile browser's URL bar.
    return createPortal(
      <div className="fixed inset-x-0 top-0 z-[60] h-[100dvh] touch-none bg-black">
        <video ref={videoRef} className="h-full w-full object-contain" muted playsInline />
        <canvas
          ref={canvasRef}
          className="pointer-events-none absolute inset-0 h-full w-full object-contain"
        />
        <button
          onClick={onClose}
          aria-label="關閉相機"
          className="absolute left-4 top-[max(env(safe-area-inset-top),1rem)] flex h-10 w-10 items-center justify-center rounded-full bg-black/50 text-white active:scale-95"
        >
          <X size={20} weight="bold" />
        </button>
        <div className="absolute right-4 top-[max(env(safe-area-inset-top),1rem)]">{voiceButton}</div>
        {liveHud}
        <div className="absolute inset-x-0 bottom-[max(env(safe-area-inset-bottom),1.5rem)] flex flex-col items-center gap-2 px-4">
          {!recording && <p className="text-center text-xs text-white/80">{hint}</p>}
          {recordButton}
        </div>
      </div>,
      document.body,
    );
  }

  return (
    <div className="flex flex-col items-center gap-4">
      <div className="relative w-full max-w-md overflow-hidden rounded-xl bg-black">
        <video ref={videoRef} className="w-full" muted playsInline />
        <canvas ref={canvasRef} className="pointer-events-none absolute inset-0 h-full w-full" />
        <div className="absolute right-3 top-3">{voiceButton}</div>
        {liveHud}
      </div>
      <p className="text-center text-xs text-muted">{hint}</p>
      {recordButton}
    </div>
  );
}
/* c8 ignore stop */
