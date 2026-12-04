import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { titleCase } from "./format";

export type Lang = "en" | "zh-Hant";

const STORAGE_KEY = "lang";

// <html lang="…"> value per language (helps the browser pick fonts / hyphenation).
const HTML_LANG: Record<Lang, string> = {
  en: "en",
  "zh-Hant": "zh-Hant",
};

type Dict = Record<string, string>;

// English is the source/fallback dictionary; every key here should have a zh-Hant counterpart.
const en: Dict = {
  // Sidebar
  "nav.newAnalysis": "New analysis",
  "nav.analyse": "Analyse",
  "nav.games": "Games",
  "nav.hide": "Hide navigation",
  "nav.show": "Show navigation",
  // The desktop rail's own width toggle. Deliberately NOT worded "hide/show navigation" — that
  // pair names the tablet drawer's ✕ and the navbar's ☰, and two controls sharing an accessible
  // name makes every by-name query in the layout tests ambiguous.
  "nav.collapse": "Collapse navigation",
  "nav.expand": "Expand navigation",
  "nav.tabBar": "Primary navigation",

  // Games hub — the App-Store-style catalog of the pose mini-games
  "games.title": "Games",
  "games.badge": "Move to play",
  "games.heading": "Pose Arcade",
  "games.sub":
    "Camera mini-games powered by the same MediaPipe pose engine behind x-coach. Get up and move — we'll estimate the calories you burn.",
  "games.totalTitle": "Calories burned",
  "games.kcalUnit": "kcal",
  "games.totalSub": "Estimated across {n} rounds",
  "games.totalSubOne": "Estimated across 1 round",
  "games.totalEmpty": "Play a round to start burning.",
  "games.liffCameraHint":
    "The live camera may not work inside LINE. If a game won't start, tap ⋮ at the top right and choose \"Open in browser\".",
  "games.play": "Play",
  "games.stat.bestScore": "best",
  "games.stat.bestCount": "best 67s",
  "games.ninja.desc": "Your hands are the blades — slice the flying fruit, dodge the bombs.",
  "games.six.desc": "Do the 6-7 bob: raise one hand then the other and rack up as many as you can.",
  "games.match.desc": "Strike each target pose before time runs out — the closer your joint angles, the bigger the points.",

  // Per-round calorie estimate (shown on each game's over screen)
  "game.kcal.est": "≈ {n} kcal",
  "game.kcal.note": "estimated",

  // Header

  // Camera views
  "view.front": "Front",
  "view.side": "Side",
  "view.rear": "Rear",
  "view.left": "Left",
  "view.right": "Right",
  "view.unknown": "Unknown",

  // Video panel
  "video.faultOne": "1 fault detected",
  "video.faultMany": "{count} faults detected",
  "video.noFaults": "No faults detected",
  "a11y.play": "Play",
  "a11y.pause": "Pause",
  "a11y.fullscreen": "Toggle fullscreen",

  // Timeline
  "timeline.fault": "Fault",
  "timeline.neutral": "Neutral",
  "timeline.unanalyzed": "Not analyzed",
  "timeline.repsSummary": "{detected} reps found, analyzed #{list}",
  // The separator joining `timeline.repsSummary`'s rep-number list. Lives beside the two string
  // tables (not hardcoded at the `.join()` call site in Timeline.tsx) so it is translated data,
  // not layout — a third locale picks up its own separator automatically. zh-Hant uses the
  // full-width enumeration comma "、"; an ASCII list inside a Latin sentence should not.
  "timeline.repsListSeparator": ", ",
  "timeline.wholeClip": "Whole clip analyzed",

  // Metrics
  "metric.cameraView": "Camera View",
  "metric.faults": "Faults",
  "metric.lowerBodyVis": "Lower-body Vis.",
  "metric.validFrames": "Valid Frames",
  "metric.conf": "conf {v}",
  "metric.peakSeverity": "peak severity {v}",
  "metric.cleanRep": "clean rep",
  // Shown instead of "clean rep" when zero frames were measurable: an empty detection list then
  // means "never measured", not "nothing wrong". See MetricsCards.
  "metric.notMeasured": "not measured",
  "metric.landmarkConf": "landmark confidence",
  "metric.framesRatio": "{valid}/{total} frames",
  "metric.framesRatioExtracted": "{valid} / {extracted} extracted",

  // Chat input — disabled fallback (auth/LLM not configured) + the working grounded chat.
  "chat.placeholder": "Ask Lumen… (LLM layer coming soon)",
  "chat.title": "Conversational coaching arrives with the LLM layer.",
  "chat.heading": "Lumen",
  "chat.grounded": "grounded in your analysis",
  "chat.groundedShort": "grounded",
  "chat.intro": "Ask a follow-up about your squat. Answers stay grounded in the detected faults and retrieved cues.",
  "chat.suggestFix": "What should I fix first?",
  "chat.suggestDrill": "Show me a drill for this",
  "chat.suggestWhy": "Why does this matter?",
  "chat.placeholderActive": "Ask a follow-up…",
  "chat.send": "Send message",
  "chat.thinking": "Lumen is thinking…",
  "chat.tool.get_analysis": "Re-reading the analysis",
  "chat.tool.kg_query": "Searching the knowledge graph",
  "chat.tool.rag_search": "Searching the literature",
  // Lumen's plan tools (POST /api/plans/chat). Same renderer as the three above — a plan tool
  // without a label here would draw its raw key into the thread.
  "chat.tool.get_plan": "Reading the plan",
  "chat.tool.create_plan": "Building the plan",
  "chat.tool.add_item": "Adding an exercise",
  "chat.tool.update_item": "Adjusting an exercise",
  "chat.tool.remove_item": "Removing an exercise",
  "chat.tool.update_plan": "Updating the plan",
  "chat.tool.generic": "Looking something up",
  // The separator between the tool label and its query subject ("Searching the knowledge graph{sep}knee
  // valgus"). Localised because zh-Hant wants the fullwidth "：" — the only user-facing string on this
  // branch that isn't already routed through t(), before this fix.
  "chat.tool.sep": ": ",
  "chat.tool.sourcesN": "Sources · {n}",
  "chat.tool.conceptsN": "Knowledge-graph concepts · {n}",
  "chat.signIn": "Sign in to chat with Lumen about this analysis.",
  "chat.error": "Couldn't reach Lumen. Please try again.",
  "chat.sessionExpired": "Your session expired. Please sign in again to keep chatting.",
  "chat.you": "You",
  "chat.coach": "Lumen",
  "coach.followUp": "Follow-up",
  "loader.aria": "Lumen is working",
  "loader.step1": "Reading pose",
  "loader.step2": "Checking mechanics",
  "loader.step3": "Lighting the why",
  "loader.neutral": "Loading…",

  "a11y.close": "Close",

  // Reasoning / coaching feedback
  "feedback.title": "Coaching Feedback",
  "feedback.badge": "rule + GraphRAG",
  // Names the movement because it is USER-ASSERTED: the studio lets the user pick, so a clip can
  // be measured by rules that do not describe it. Naming it makes the claim true relative to the
  // user's own assertion and puts that assertion in front of them at the verdict.
  "feedback.noFaults": "No {movement} faults detected. Clean rep.",
  // Shown instead of the clean-rep banner when no frame was measurable: an empty fault list then
  // means "never measured", not "nothing wrong". See lib/quality.ts.
  "feedback.notMeasured":
    "No frame in this clip could be measured, so no form verdict was produced. Re-record with your whole body in frame.",
  "feedback.graphragContext": "GraphRAG Context",
  "feedback.likelyCause": "Likely cause:",
  "feedback.injuryRisk": "Injury risk:",
  "feedback.cause": "Cause",
  "feedback.risk": "Risk",
  "feedback.cue": "Cue",
  "feedback.citation": "Evidence",
  "feedback.phaseTag": "during {phase} phase",

  // Severity
  "severity.high": "High",
  "severity.moderate": "Moderate",
  "severity.mild": "Mild",

  // Squat phases
  "phase.descent": "Descent",
  "phase.ascent": "Ascent",
  "phase.bottom": "Bottom",
  "phase.top": "Top",
  "phase.eccentric": "Eccentric",
  "phase.concentric": "Concentric",
  "phase.hold": "Hold",
  "phase.transition": "Transition",
  "phase.setup": "Setup",
  "phase.full": "Full",

  // Fault names
  "fault.knees_inward": "Knee Valgus",
  "fault.knees_forward": "Knees Forward",
  "fault.shallow_depth": "Shallow Depth",
  "fault.excessive_forward_lean": "Excessive Forward Lean",
  "fault.heel_rise": "Heel Rise",
  "fault.butt_wink": "Butt Wink",
  "fault.asymmetric_shift": "Asymmetric Shift",

  // Knowledge graph
  "kg.title": "Knowledge Graph",
  "kg.chain": "Fault → cause → fix",
  "kg.nodes": "{count} nodes",
  "kg.empty": "No graph context for this clip.",
  "kg.focus": "Showing",
  "kg.expand": "Expand to full screen",
  "kg.collapse": "Close full screen",
  "kg.cause": "Cause",
  "kg.risk": "Risk",
  "kg.correction": "Fix",
  "kg.evidence": "Evidence",

  // Knowledge graph — /graph browse-everything page
  "kg.pageTitle": "Knowledge graph",
  "kg.pageSubtitle":
    "Every fault, cause, cue, and evidence signal in the knowledge graph — filter and explore the whole thing.",
  "kg.nodesShown": "{shown} / {total} nodes",
  "kg.edgesShown": "{shown} / {total} edges",
  "kg.pageLoading": "Loading the knowledge graph…",
  "kg.pageError": "Could not load the knowledge graph.",
  "kg.pageRetry": "Try again",
  "kg.filterMovement": "Movement",
  "kg.allMovements": "All",
  "kg.filterLabel": "Label",
  "kg.filterRelation": "Relation",
  "kg.searchPlaceholder": "Search by id or name",
  "kg.tabNodes": "Nodes",
  "kg.tabEdges": "Edges",
  "kg.tabGraph": "Graph",
  "kg.colId": "ID",
  "kg.colName": "Name",
  "kg.colLabel": "Label",
  "kg.colMovement": "Movement",
  "kg.colSource": "Source",
  "kg.colRelation": "Relation",
  "kg.colTarget": "Target",
  "kg.rangeOfTotal": "{from}–{to} of {total}",
  "kg.prevPage": "Previous",
  "kg.nextPage": "Next",
  "kg.noResults": "No nodes match the current filters.",
  "kg.noEdges": "No edges match the current filters.",
  "kg.tooManyNodes": "Narrow the filters to ≤300 nodes to draw the graph.",
  "kg.legendTitle": "Legend",

  // App shell
  "app.loading": "Loading {id}…",
  "app.analysing": "Extracting pose & analysing…",
  "app.progress.extract": "Reading your pose… {pct}%",
  "app.progress.upload": "Uploading video… {pct}%",
  "app.progress.server": "Almost done… {pct}%",
  "app.progress.eta": "about {sec}s left",
  "tab.coaching": "Coaching",
  "tab.graph": "Knowledge Graph",

  // Background analysis pill — shown on every page but /app while a job started there keeps
  // running (or has finished) after the user has navigated away.
  "job.running": "Analysing {movement}…",
  "job.ready": "Analysis ready",
  "job.view": "View result",
  "job.dismiss": "Dismiss",
  "job.failed": "Analysis failed",
  "job.backToStudio": "Back to studio",
  // Shown in DemoIntro itself (not the pill) when the user supplies a clip while a DIFFERENT job —
  // a different plan item or movement — is still running in the background. There is no cancel, so
  // this is a wait, not a retry.
  "job.busy":
    "Another analysis is still running. Wait for it to finish (see the progress card at the top).",

  // Upload dropzone
  "upload.analysing": "Analysing…",
  "upload.prompt": "Drop a {movement} video or tap to upload",
  "upload.hint": "MP4 / MOV · single athlete · side or rear view",
  "upload.tooLarge": "That clip is too large — the limit is {limit} MB. Try a shorter recording.",
  "upload.quotaFull": "Your storage is full ({used} MB of {limit} MB). Delete a saved analysis to make room.",

  // Capture studio — input mode + the MediaPipe model-tier picker
  "capture.upload": "Upload video",
  "capture.record": "Record live",
  "capture.progress": "Analysing… {pct}%",

  // Voice feedback — live per-rep cues while recording, and the readout of a finished analysis.
  // The live.cue.* keys are the detector's fault_id (lib/liveCoach.ts LiveCueId).
  "live.start": "Recording. Go.",
  "live.cue.shallow_depth": "squat deeper",
  "live.cue.excessive_forward_lean": "chest up, less forward lean",
  "live.praise": "good",
  "live.reps": "Reps",
  "live.hint.cues": "Live voice hints (beta). The report after you stop is the full verdict.",
  "live.hint.countOnly": "Counting reps aloud. Form feedback comes with the report.",
  "live.hint.none": "No live voice cues for this movement yet — the report comes after you stop.",
  "voice.mute": "Mute voice feedback",
  "voice.unmute": "Unmute voice feedback",
  "settings.voice": "Voice feedback",
  "settings.voiceDesc":
    "Speak rep counts and form cues while you record, so you can adjust on the next rep.",
  "settings.voiceUnsupported": "This browser cannot play audio cues, so voice feedback is unavailable.",
  "tier.label": "Precision",
  "tier.aria": "Analysis precision: {name}",
  "tier.default": "Default",
  "tier.lite.hint": "Fastest. Agrees with Heavy on only about half of squat verdicts.",
  "tier.full.hint": "Middle ground between speed and accuracy.",
  "tier.heavy.hint": "Most accurate — what the fault thresholds were validated against.",
  "tier.note": "Applies to the analysis only; the live skeleton overlay always runs Lite.",

  // Demo onboarding (empty state)
  "demo.heading": "Analyze your {movement} in about 20 seconds.",
  "demo.sub": "Upload or record a clip. You get a skeleton overlay, a fault timeline, and coaching feedback x-coach can trace to the cause.",
  "demo.getTitle": "What comes back",
  "demo.get1.title": "Skeleton and faults",
  "demo.get1.body": "Pose overlay with every detected fault marked on the timeline.",
  "demo.get2.title": "Grounded feedback",
  "demo.get2.body": "An observation, a likely cause, and a corrective cue per fault.",
  "demo.get3.title": "Knowledge graph",
  "demo.get3.body": "The retrieval path that links each symptom to its cause.",
  "demo.errorTitle": "That clip did not go through",

  // The panel that replaces "what comes back" while an analysis runs (components/WhileYouWait.tsx).
  // Only the chrome is here — the steps and mistakes themselves come from lib/movementDetail.ts and
  // lib/movementMistakes.ts, and the two tab labels are reused from the detail page's own tabs.
  "wait.title": "While you wait",
  "wait.sub": "{movement} — the pattern and what usually goes wrong",
  "wait.full": "Full guide",

  // Studio movement selector
  "studio.movement": "Movement",
  "studio.movementUnavailable":
    "\"{movement}\" cannot be analysed yet. Pick one of the available movements.",

  // Studio page header
  "studio.crumbHome": "Home",
  "studio.crumbWorkout": "Workout",
  "studio.crumbCurrent": "{movement} Analysis",
  "studio.title": "{movement} Motion Analysis",
  "studio.subtitle": "Get grounded feedback and improve your form",
  "studio.newSession": "Start / upload video",

  // Studio dashboard cards
  "studio.previous": "Your previous sessions",
  "studio.viewAll": "View all",
  "studio.previousEmpty": "No earlier sessions yet — this is your first.",
  "studio.previousSignIn": "Sign in to keep a history of your sessions.",
  "studio.previousError": "Couldn't load your earlier sessions.",
  "studio.sessionClean": "Clean",
  "studio.sessionFaults": "{n} faults",
  "studio.keyMetrics": "Key metrics",
  "studio.metricLimit": "(limit {op} {v})",
  "studio.tips": "Tips for improvement",
  "studio.tipsNone": "The knowledge graph returned no corrective cue for these faults.",
  "studio.tipsClean": "Nothing to correct on this rep.",
  "studio.detectedErrors": "Detected errors",
  "studio.moreFaults": "+{n} more in the coach panel",

  // Derived form score (client-side, see lib/formScore.ts)
  "studio.formScore": "Form score",
  "studio.formScoreFrom": "From detected faults",
  "studio.formScoreNote":
    "Derived on this device from the detected faults and their severities — not a backend measurement.",
  "studio.formScoreUnknown": "Nothing measurable in this clip",
  "studio.band.excellent": "Excellent",
  "studio.band.good": "Good",
  "studio.band.fair": "Fair",
  "studio.band.poor": "Needs work",

  // Phone layout (motion_analysis_mobile)
  "mobile.back": "Back",
  "mobile.analyze": "Analyze",
  "mobile.reps": "Reps",
  "mobile.duration": "Duration",
  "mobile.topIssues": "Top issues",
  "mobile.issuesN": "{n} detected",
  "mobile.research": "Based on research",
  "mobile.researchSub": "Evidence-backed suggestions",
  "mobile.pastSessions": "Past sessions",
  "mobile.pastSessionsSub": "Your progress over time",
  "mobile.detailedMetrics": "Detailed metrics",
  "mobile.detailedMetricsSub": "Clip quality & measurements",
  "mobile.evidence": "Measured",

  // Language
  "lang.label": "Language",
  "lang.en": "English",
  "lang.zh-Hant": "繁體中文",

  // Landing — nav
  "landing.nav.how": "How it works",
  "landing.nav.pipeline": "The pipeline",
  "landing.nav.eval": "Evaluation",
  "landing.cta.open": "Open the demo",

  // Landing — hero
  "landing.hero.titlePre": "Understand your movement. ",
  "landing.hero.titleAccent": "Improve with evidence",
  "landing.hero.titlePost": ".",
  "landing.hero.sub":
    "x-coach reads a squat, push-up or overhead-press video, locates the fault, traces its cause in a biomechanics knowledge graph spanning 16 movements, and explains the fix.",
  "landing.hero.readMethod": "Read the method",

  // Landing — problem
  "landing.problem.title": "Scores don't coach. Generic models guess.",
  "landing.problem.sub":
    "Action-quality models hand back a number with no instruction. Ask a general language model and it sounds confident while inventing the biomechanics.",
  "landing.problem.aqs.label": "Action quality scoring",
  "landing.problem.aqs.body":
    "Returns a 0 to 100 rating. The lifter learns they scored a 71, not what to change or why.",
  "landing.problem.llm.label": "General language models",
  "landing.problem.llm.body":
    "Produce fluent advice untethered from the video, and hallucinate causes that the footage never showed.",
  "landing.problem.xcoach.title": "Grounded by construction",
  "landing.problem.point1": "Sees the fault in the actual frames",
  "landing.problem.point2": "Retrieves the cause from a sourced knowledge graph",
  "landing.problem.point3": "Explains the fix it can point back to",

  // Landing — pipeline
  "landing.pipeline.kicker": "The system",
  "landing.pipeline.title": "Four modules, one closed loop from pixels to prescription.",
  "landing.stage.perceive.title": "Perceive",
  "landing.stage.perceive.body":
    "Pose landmarks and VideoMAE motion features extract geometry, then localize the fault in time.",
  "landing.stage.retrieve.title": "Retrieve",
  "landing.stage.retrieve.body":
    "GraphRAG walks the fitness knowledge graph from the visible symptom to its deeper cause.",
  "landing.stage.reason.title": "Reason",
  "landing.stage.reason.body":
    "A chain of thought moves from observation to attribution to prescription, grounded in the retrieved evidence.",
  "landing.stage.coach.title": "Coach",
  "landing.stage.coach.body":
    "A diagnosis report and corrective cues come back, with the exact frames highlighted.",

  // Landing — diagnosis
  "landing.diagnosis.title": "Every cue carries its reasoning.",
  "landing.diagnosis.sub":
    "One detected fault, walked from what the camera saw to the exercise you should do about it.",
  "landing.step.observation.tag": "Perception",
  "landing.step.observation.title": "Observation",
  "landing.step.observation.body":
    "The left knee crosses inward of the foot through the bottom of the rep, flagged across frames 96 to 118.",
  "landing.step.attribution.tag": "Knowledge graph",
  "landing.step.attribution.title": "Attribution",
  "landing.step.attribution.body":
    "Multi-hop retrieval links medial knee travel to weak hip abductors, with glute medius as the primary node.",
  "landing.step.prescription.tag": "Reasoning",
  "landing.step.prescription.title": "Prescription",
  "landing.step.prescription.body":
    "Cue the lifter to drive the knees out over the toes, and program banded goblet squats as the accessory.",
  "landing.frame.alt": "Sampled video frame under analysis",

  // Landing — bento
  "landing.bento.kicker": "Under the hood",
  "landing.bento.title": "Four signals, read locally and fused.",
  "landing.bento.pose.title": "Pose perception",
  "landing.bento.pose.body":
    "MediaPipe and RTMPose landmarks on 33 keypoints. Joint geometry like knee valgus maps straight into language the graph understands.",
  "landing.bento.kg.title": "Knowledge graph",
  "landing.bento.kg.body":
    "A fitness knowledge graph links fault to cause to fix, with multi-hop retrieval over sourced biomechanics.",
  "landing.bento.rules.title": "Interpretable rules",
  "landing.bento.videomae.title": "VideoMAE motion",
  "landing.bento.videomae.body":
    "Spatio-temporal features tell a clean rep from a subtle error.",

  // Landing — evaluation
  "landing.eval.title": "Held to a measurable bar.",
  "landing.eval.sub":
    "Explainability only counts if it is checkable. x-coach is validated on agreement, grounding, and whether lifters actually act on it.",
  "landing.eval.m1.label": "Score agreement",
  "landing.eval.m1.body":
    "Spearman correlation against expert ranking, so the model's ordering tracks a human judge.",
  "landing.eval.m2.label": "Grounding and hallucination",
  "landing.eval.m2.body":
    "RAGAS faithfulness checks that every claim stays anchored to the retrieved evidence.",
  "landing.eval.m3.label": "Usefulness",
  "landing.eval.m3.body":
    "A user study with lifters across experience levels rates the skeleton overlay and the written advice.",

  // Landing — closing CTA
  "landing.cta.title": "See it analyze a real squat.",
  "landing.cta.sub":
    "Upload or record a clip, and watch the skeleton, the faults, and the grounded feedback come back together.",

  // Landing — footer
  "landing.footer.pipeline": "Pipeline",
  "landing.footer.tagline": "Explainable movement coaching, research prototype.",

  // Landing — movement showcase
  "landing.showcase.title": "One pipeline, the whole movement library.",
  "landing.showcase.sub":
    "The same perceive, retrieve, reason loop that reads a squat reads the rest of the library, on real footage.",
  "landing.showcase.analyzing": "Analyzing",
  "landing.showcase.squat.name": "Squat",
  "landing.showcase.squat.note": "Depth, knee tracking, and torso angle at the bottom of the rep.",
  "landing.showcase.pushups.name": "Push-ups",
  "landing.showcase.pushups.note": "Elbow path and hip line, tracked through every press.",
  "landing.showcase.highknee.name": "High Knees",
  "landing.showcase.highknee.note": "Knee-drive height and left-right landing symmetry.",
  "landing.showcase.situps.name": "Sit-ups",
  "landing.showcase.situps.note": "Trunk flexion and neck compensation, rep by rep.",

  // Auth — login + session
  "auth.checking": "Checking your session…",
  "auth.signInTitle": "Sign in",
  "auth.signInSub": "Welcome back — pick up your saved analyses.",
  "auth.signUpTitle": "Create your account",
  "auth.signUpSub": "Save every analysis to your history.",
  "auth.email": "Email",
  "auth.password": "Password",
  "auth.signInBtn": "Sign in",
  "auth.signUpBtn": "Create account",
  "auth.orContinue": "or continue with",
  "auth.google": "Continue with Google",
  "auth.lineBtn": "Continue with LINE",

  // Camera-in-LIFF fallback + the /liff/diag device check page
  "camera.liffHint":
    "The LINE in-app browser couldn't open the camera on this device. Tap the ⋯ menu and choose \"Open in browser\" to play with the camera.",
  "diag.title": "LIFF device check",
  "diag.subtitle":
    "Open this page inside LINE on your phone to verify login and camera support before rolling out the LIFF app.",
  "diag.env": "Environment",
  "diag.session": "Login session",
  "diag.signedIn": "Signed in",
  "diag.signedOut": "Not signed in",
  "diag.camera": "Live camera (getUserMedia)",
  "diag.probeBtn": "Test camera",
  "diag.probing": "Testing…",
  "diag.cameraOk": "Camera works in this browser.",
  "diag.pose": "Live pose (camera + MediaPipe)",
  "diag.poseBtn": "Test camera + pose",
  "diag.poseGood": "Smooth — the live-camera games should be playable here.",
  "diag.poseMarginal": "Runs, but slowly — expect a degraded game experience.",
  "diag.poseBad": "Too slow — keep live-camera features out of LIFF on this device.",
  "diag.poseNoLandmarks":
    "Camera and model both ran, but no person was detected — aim the camera at yourself and retest.",
  "diag.capture": "Video file capture (tap to confirm the camera recorder opens)",
  "auth.noAccount": "New here?",
  "auth.toSignup": "Create an account",
  "auth.haveAccount": "Already have an account?",
  "auth.toSignin": "Sign in",
  "auth.demoLink": "Continue without an account",
  "auth.errorTitle": "Couldn't sign you in",
  "auth.confirmEmail": "Check your inbox to confirm your email, then sign in.",
  "auth.notConfigured": "Sign-in isn't set up on this server yet. You can still use the demo.",
  // Login's brand stage. The headline is split across three keys rather than one string with
  // markup in it: the second line highlights its last phrase in violet, and which words carry
  // that emphasis is a per-language decision (English accents the noun "results", Chinese the
  // noun 成果) that a single interpolated key could not express.
  "auth.brandHome": "X-Coach home",
  "auth.heroLine1": "Smarter training.",
  "auth.heroLine2Lead": "Stronger",
  "auth.heroLine2Accent": "results.",
  "auth.heroSub":
    "AI-powered motion analysis and coaching feedback to help you move better and perform your best.",
  "auth.card1Title": "AI Motion Analysis",
  "auth.card1Body": "Detects faults and finds opportunities to improve.",
  "auth.card2Title": "Train Smarter",
  "auth.card2Body": "Personalized feedback for every rep.",
  "auth.card3Title": "Track Progress",
  "auth.card3Body": "See your improvements and stay consistent.",
  "auth.scoreTitle": "Form score",
  "auth.scoreVerdict": "Excellent",
  "auth.scoreNote": "No faults detected",
  "auth.showPassword": "Show password",
  "auth.hidePassword": "Hide password",
  "auth.footer": "© {year} X-Coach. All rights reserved.",

  // Account / nav
  "nav.history": "My records",
  "nav.movements": "Movements",
  "nav.graph": "Knowledge graph",
  "nav.settings": "Settings",
  "account.signin": "Sign in",
  "account.signout": "Sign out",
  "account.menu": "Account menu",
  "account.settings": "Settings",
  "account.lineSigningIn": "Signing in with LINE…",

  // Movements menu
  "movements.title": "Movement library",
  // Names no movements on purpose: the analyzable set comes from the detector registry and has
  // grown past the three this line used to list, which the cards (and each movement's detail page)
  // would then contradict on the same screen.
  "movements.subtitle":
    "Every movement the coach knows. The ones with an Analyze button can be analysed today; open any of them for how it is performed and what it trains.",
  "movements.groupLower": "Lower body",
  "movements.groupUpper": "Upper body",
  "movements.groupCore": "Core",
  "movements.groupFullBody": "Full body",
  "movements.filterAll": "All",
  "movements.searchPlaceholder": "Search movements",
  "movements.noMatch": "No movements match your search.",
  "movements.uploadCta": "Upload a video",
  // Bare verb, not "Analyze a video": it is one half of a two-button row on a card, where the
  // object is the movement the card is already named after.
  "movements.analyze": "Analyze",
  "movements.soon": "Soon",
  "movements.beta": "Beta",
  "movements.betaNote":
    "Rules for this movement are literature-derived and have not yet been validated against labeled data.",
  "movements.viewDetails": "View details",

  // Movement detail page. The per-movement prose (descriptions, steps) is NOT here — it lives in
  // lib/movementDetail.ts, which holds both languages side by side.
  "detail.crumbLibrary": "Library",
  "detail.back": "Back to library",
  "detail.tabOverview": "Overview",
  "detail.tabHowTo": "How to perform",
  "detail.tabMistakes": "Common mistakes",
  "detail.tabMuscles": "Muscles worked",
  "detail.tabRecords": "My records",
  "detail.unknown": "That movement isn't in the library.",

  "detail.howTo": "How to perform",
  "detail.stepOf": "Step {n} of {total}",
  "detail.muscles": "Muscles worked",
  "detail.primary": "Primary",
  "detail.secondary": "Secondary",
  "detail.anterior": "Anterior",
  "detail.posterior": "Posterior",
  "detail.mapNote":
    "The map is schematic: it shows which regions the movement trains, not the exact border of each muscle.",

  "detail.analyse": "Analyse your form",
  "detail.analyseSub": "Send a clip through the pipeline and get the faults with their evidence.",
  "detail.recordLive": "Record live",
  "detail.recordLiveSub": "Use your camera and record the set in the browser.",
  "detail.startRecording": "Start recording",
  "detail.uploadVideo": "Upload video",
  "detail.uploadVideoSub": "Analyse a clip you have already recorded.",
  "detail.notAnalyzable":
    "No detector is registered for this movement yet, so it can be read about here but not analysed.",

  "detail.whatWeAnalyse": "What we analyse",
  "detail.wa1.title": "Joint angles",
  "detail.wa1.text": "Per-frame angles from the pose skeleton, with the limit each rule checks.",
  "detail.wa2.title": "Symmetry",
  "detail.wa2.text": "Left-right differences across the rep, where the movement is bilateral.",
  "detail.wa3.title": "Tempo & phases",
  "detail.wa3.text": "The rep is split into phases, so a fault is reported where it happened.",
  "detail.wa4.title": "Depth & range",
  "detail.wa4.text": "How far the movement travelled against the range the rules expect.",
  "detail.wa5.title": "Traceable feedback",
  "detail.wa5.text": "Each fault carries the cue and the source it was retrieved from.",

  "detail.details": "Movement details",
  "detail.difficulty": "Difficulty",
  "detail.equipment": "Equipment",
  "detail.type": "Type",
  "detail.mechanic": "Mechanic",
  "detail.force": "Force",
  "detail.analysis": "Analysis",
  "detail.analysisLive": "Live",
  "detail.analysisBeta": "Live · Beta",
  "detail.analysisNone": "Not yet",

  "detail.demo": "Demo clip",
  "detail.demoSub": "The reference clip this movement's overlay is demonstrated with.",
  "detail.related": "Related movements",

  "detail.mistakesSub":
    "The faults this movement's analysis actually checks for. Open one for the causes, risks and cues the knowledge graph links to it.",
  "detail.mistakesEmpty":
    "This movement has no fault checks yet, so there is nothing to watch out for here.",
  "detail.mistakesError": "Couldn't load the linked concepts.",
  "detail.mistakesNoLinks": "No linked concepts yet",
  "detail.mistakesLoading": "Loading…",
  "detail.mistakeWhy": "Why it's a problem",
  "detail.mistakeFix": "How to fix it",
  "detail.mistakeWrong": "Common mistake",
  "detail.mistakeCorrect": "Correct form",
  "detail.mistakeWrongAlt": "{fault} — what it looks like",
  "detail.mistakeCorrectAlt": "{fault} — corrected",
  "detail.mistakeMore": "Show causes, risks and cues for {fault}",
  "detail.mistakeTipTitle": "Pro tip",
  "detail.mistakeTip":
    "Quality beats quantity. Fix one of these at a time and re-record — the analysis will tell you whether it stuck.",

  "detail.recordsTitle": "{movement} history",
  "detail.recordsSub": "Your own saved analyses of this movement.",
  "detail.recordsSignIn": "Sign in to keep a history of your sessions.",
  "detail.recordsEmpty": "No saved analyses of this movement yet.",
  "detail.recordsError": "Couldn't load your history.",
  "detail.recordsAll": "View all history",
  "detail.recordsPartial":
    "Filtered from your {n} most recent sessions — you have {total} saved in all.",
  "detail.recordsClean": "Clean",
  "detail.recordsFaults": "{n} faults",

  // Muscle-group names, used by the body map's legend.
  "muscle.shoulders": "Shoulders",
  "muscle.chest": "Chest",
  "muscle.biceps": "Biceps",
  "muscle.triceps": "Triceps",
  "muscle.forearms": "Forearms",
  "muscle.abs": "Abdominals",
  "muscle.obliques": "Obliques",
  "muscle.upperBack": "Upper back",
  "muscle.lats": "Lats",
  "muscle.lowerBack": "Lower back",
  "muscle.glutes": "Glutes",
  "muscle.quads": "Quadriceps",
  "muscle.hamstrings": "Hamstrings",
  "muscle.hipFlexors": "Hip flexors",
  "muscle.adductors": "Adductors",
  "muscle.calves": "Calves",

  "difficulty.beginner": "Beginner",
  "difficulty.intermediate": "Intermediate",
  "difficulty.advanced": "Advanced",
  "equipment.bodyweight": "Bodyweight",
  "equipment.dumbbell": "Dumbbells",
  "equipment.barbell": "Barbell",
  "equipment.band": "Resistance band",
  "equipment.mat": "Mat",
  "exerciseType.strength": "Strength",
  "exerciseType.mobility": "Mobility",
  "exerciseType.stability": "Stability",
  "exerciseType.conditioning": "Conditioning",
  "mechanic.compound": "Compound",
  "mechanic.isolation": "Isolation",
  "force.push": "Push",
  "force.pull": "Pull",
  "force.static": "Static",
  "force.rotation": "Rotation",
  "force.dynamic": "Dynamic",

  // Movement display names. Only the ones titleCase() would mangle need an entry here; the rest
  // fall back to their canonical spelling.
  "movement.Push-up": "Push-up",
  "movement.Sit-up": "Sit-up",

  // Training plans ("訓練菜單")
  "nav.plans": "Plans",
  "plans.title": "Training plans",
  "plans.subtitle":
    "Build a day or a week from the movement library, then train it with the coach watching.",
  "plans.new": "New plan",
  "plans.empty": "No plans yet. Start from a template below, or build your own.",
  "plans.loadFailed": "Could not load your plans.",
  "plans.retry": "Try again",
  "plans.progress": "{done} of {total} done",
  "plans.daysCount": "{n} days",
  "plans.dayCountOne": "1 day",
  "plans.notStarted": "Not started",
  "plans.startedOn": "Started {date}",
  "plans.finished": "Complete",
  "plans.onDay": "On day {n}",
  "plans.open": "Open",
  "plans.templatesTitle": "Start from a template",
  "plans.templatesSubtitle": "A copy is made — edit it however you like afterwards.",
  "plans.useTemplate": "Use this",
  "plans.templateItems": "{n} exercises over {days} days",
  // The one-day templates ("Quick core session") otherwise read "over 1 days". Same
  // singular-key idiom as plans.daysCount / plans.dayCountOne; this i18n layer has no
  // plural engine, so a second key IS the plural rule.
  "plans.templateItemsOneDay": "{n} exercises in one day",

  // Create dialog
  "plans.createTitle": "New training plan",
  "plans.nameLabel": "Plan name",
  "plans.namePlaceholder": "e.g. Upper-body week",
  "plans.notesLabel": "Notes (optional)",
  "plans.notesPlaceholder": "Anything you want to remember about this plan",
  "plans.blank": "Start blank",
  "plans.create": "Create",
  "plans.cancel": "Cancel",
  "plans.creating": "Creating…",

  // Plan detail
  "plans.back": "All plans",
  "plans.notFound": "This plan no longer exists.",
  "plans.start": "Start this plan",
  "plans.restart": "Start again",
  "plans.starting": "Starting…",
  "plans.restartTitle": "Start this plan again?",
  "plans.restartBody":
    "Every exercise is unticked and its link to the recorded analysis is cleared. The analyses themselves stay in My records.",
  "plans.deletePlan": "Delete plan",
  "plans.deletePlanTitle": "Delete this plan?",
  "plans.deletePlanBody": "The plan and all of its exercises are removed. This cannot be undone.",
  "plans.delete": "Delete",
  "plans.rename": "Rename",
  "plans.save": "Save",
  "plans.day": "Day {n}",
  "plans.rest": "Rest day",
  "plans.restRange": "Day {from}–{to} · Rest",
  // The week strip: seven day tiles, then one focused day.
  "plans.weekLabel": "Days in this plan",
  "plans.restShort": "Rest",
  "plans.todayMarker": "Today",
  "plans.dayDone": "All done",
  "plans.exerciseCount": "{n} exercises",
  "plans.exerciseCountOne": "1 exercise",
  "plans.restEmptyBody": "Nothing planned for this day. Add an exercise to make it a training day.",
  "plans.addExercise": "Add exercise",
  "plans.setsReps": "{sets} × {reps}",
  "plans.setsLabel": "Sets",
  "plans.repsLabel": "Reps",
  "plans.movementLabel": "Movement",
  "plans.dayLabel": "Day",
  "plans.add": "Add",
  "plans.adding": "Adding…",
  "plans.removeItem": "Remove {movement}",
  "plans.markDone": "Mark {movement} as done",
  "plans.markUndone": "Mark {movement} as not done",
  "plans.analyze": "Record & analyse",
  "plans.viewReport": "View report",
  // Drawn on the row; the keys above are their accessible names. A row is as narrow as a phone's
  // width, and a full-phrase chip there leaves no room for the movement it belongs to.
  "plans.analyzeShort": "Analyse",
  "plans.viewReportShort": "Report",
  "plans.analysedNote": "Analysed",
  "plans.tickOnly": "Tick off manually — video analysis for this movement isn't available yet.",
  // The visible chip on such a row. Distinct from `movements.soon`: that one means the MOVEMENT is
  // unavailable, this one means only its analysis is.
  "plans.tickOnlyLabel": "No analysis",
  "plans.itemFailed": "That change didn't save.",

  // Built-in template names/descriptions. Keyed by the `key` the backend sends; a template added
  // to backend/app/routers/plans.py without an entry here falls back to the English string the API
  // itself carries (see lib/plans.ts `templateText`), so it renders rather than showing a raw key.
  "plans.template.full_body_starter.name": "Full-body starter",
  "plans.template.full_body_starter.desc":
    "Three sessions a week covering the whole body. A good first plan.",
  "plans.template.upper_body.name": "Upper-body focus",
  "plans.template.upper_body.desc": "Two pushing and pulling sessions for chest, back and shoulders.",
  "plans.template.lower_body.name": "Lower-body focus",
  "plans.template.lower_body.desc": "Two leg sessions built around the squat and the hinge.",
  "plans.template.mobility.name": "Mobility & rehab",
  "plans.template.mobility.desc": "Low-load shoulder and hip work, three short sessions a week.",
  "plans.template.quick_core.name": "Quick core session",
  "plans.template.quick_core.desc": "One 15-minute session you can drop into any week.",

  // Rehab templates (WP4): `category: "rehab"`, listed first by GET /api/plans/templates and
  // grouped under `clinic.rehabTemplates` on both the clinician's picker and the patient's own
  // Plans page.
  "plans.template.knee_rehab.name": "Knee rehab",
  "plans.template.knee_rehab.desc":
    "Low-load knee and hip strengthening, three short sessions a week.",
  "plans.template.shoulder_rehab.name": "Shoulder rehab",
  "plans.template.shoulder_rehab.desc":
    "Scapular control and shoulder mobility, three short sessions a week.",
  "plans.template.low_back_core.name": "Low back & core",
  "plans.template.low_back_core.desc":
    "Trunk control and a light hip hinge, three short sessions a week.",

  // Studio banner when the studio was entered from a plan item
  "plans.studioBanner": "From {plan} · Day {day}",
  "plans.studioLinked": "Ticked off in your plan.",
  "plans.studioBackToPlan": "Back to plan",
  // WP4: the fixed safety line at the bottom of a result opened from a THERAPIST-assigned plan —
  // never shown for a self-made plan. See App.tsx's `assignedByTherapist`.
  "plans.studioRehabDisclaimer":
    "This analysis is exercise feedback, not a medical diagnosis. If you feel pain or discomfort, stop and contact your therapist.",

  // Care loop (WP2): the patient-side badge, red-flag banner, and per-item check-in button.
  "plans.assignedByTherapist": "Assigned by your therapist",
  "plans.checkin": "Report today's status",
  "plans.redflag.title": "Your last check-in needs attention.",
  "plans.redflag.body": "Please pause training and contact your therapist before continuing.",

  // Lumen's plan coach (shared by the builder page and the plan detail panel). The analysis tray's
  // chat.* copy is deliberately NOT reused where it names the analysis — this conversation is about
  // a plan, and telling someone to "sign in to chat about this analysis" on the builder is wrong.
  "plans.coach.role": "Builds and edits your plan",
  "plans.coach.placeholder": "Tell Lumen what you want to train…",
  "plans.coach.inputLabel": "Message Lumen",
  "plans.coach.signIn": "Sign in to plan with Lumen.",

  // Builder page (/plans/new)
  "plans.builder.title": "Plan with Lumen",
  "plans.builder.subtitle":
    "Say what you are training for and Lumen drafts a week. You can edit every exercise afterwards.",
  "plans.builder.previewTitle": "Plan preview",
  "plans.builder.empty": "Tell me your goal and the plan will appear here.",
  "plans.builder.openPlan": "Open the plan",
  "plans.builder.showPreview": "Preview plan",
  "plans.builder.hidePreview": "Close preview",
  "plans.builder.greeting":
    "Hi, I'm Lumen. What are you training for, how many days a week can you train, and is there anything you need to avoid?",
  "plans.builder.chipFullBody": "Three full-body days a week",
  "plans.builder.chipUpper": "Mostly upper body",
  "plans.builder.chipRehab": "Rehab, low load",

  // Plans list: the two ways in, and the "continue" card for a run already under way.
  "plans.planWithLumen": "Plan with Lumen",
  "plans.buildMyself": "Build it myself",
  "plans.mineTitle": "Your plans",
  "plans.continueTitle": "Pick up where you left off",
  "plans.dayOf": "Day {n} of {total}",
  "plans.todayExercises": "Today's exercises",
  // Deliberately NOT the header CTA's wording: both render together on an empty list, and two
  // links with one accessible name is an ambiguity for anyone navigating by name.
  "plans.emptyTitle": "Nothing planned yet",
  "plans.emptyCta": "Start with Lumen",
  "plans.customiseWithLumen": "Customise with Lumen",

  // Plan detail: Lumen's panel
  "plans.coach.open": "Ask Lumen to adjust",
  "plans.coach.close": "Close Lumen",
  "plans.coach.chipFourDays": "Make it four days a week",
  "plans.coach.chipFewerSets": "Use fewer sets",
  "plans.coach.chipSwap": "Swap one exercise out",
  "plans.coach.chipCore": "Add some core work",

  // Add to plan, from a movement's own page
  "plans.addTo": "Add to a plan",
  "plans.addToPlan": "Choose a plan",
  "plans.addToDay": "Which day",
  "plans.addToEmpty": "You have no plans yet.",
  "plans.addToCreate": "Create one with Lumen",
  "plans.addedTo": "Added to {plan} · Day {n}",
  "plans.addFailed": "Could not add that exercise.",

  // Studio banner: what this plan asks for next, once the current item is ticked off
  "plans.studioNext": "Next: {movement} · Day {day}",
  "plans.studioPlanDone": "This plan is complete.",

  // What a plan trains. The group NAMES come from the shared `muscle.*` labels above — the same
  // ones the movement detail page's body map uses — so a plan and a movement never disagree about
  // what "upperBack" is called.
  "plans.muscles.title": "What this plan trains",
  "plans.muscles.trains": "Trains",
  "plans.muscles.gaps": "Not trained this week: {muscles}",
  "plans.muscles.balanced": "This week covers every major muscle group.",
  "plans.muscles.more": "+{n}",

  // Settings popup
  "settings.title": "Settings",
  "settings.nav": "Settings sections",
  "settings.close": "Close settings",
  "settings.search": "Search",
  "settings.searchEmpty": "No matching settings.",
  "settings.groupSettings": "Settings",
  "settings.groupCustomize": "Customize",
  "settings.general": "General",
  "settings.preferences": "Preferences",
  "settings.account": "Account",
  "settings.avatar": "Avatar",
  "settings.language": "Language",
  "settings.profile": "Profile",
  "settings.name": "Name",
  "settings.email": "Email",
  "settings.provider": "Signed in with",
  "settings.provider.google": "Google",
  "settings.provider.line": "LINE",
  "settings.provider.email": "Email & password",
  "settings.model": "Coach model",
  "settings.modelDesc": "Choose which LLM answers your follow-up questions. Applies to new messages.",
  "settings.modelDefault": "Default",
  "settings.modelLoading": "Loading models…",
  "settings.storage": "Storage",
  "settings.storageUsage": "{used} of {quota} used",
  "settings.storageFree": "{free} free",
  "settings.storageFull": "You've used all your storage. Clear saved analyses to upload new videos.",
  "settings.storageLoading": "Checking your storage…",
  "settings.storageError": "Couldn't load your storage usage.",
  "settings.clearTitle": "Clear saved analyses",
  "settings.clearDesc": "Permanently delete all of your saved analyses. This cannot be undone.",
  "settings.clearCta": "Clear all",
  "settings.clearConfirm": "Yes, delete everything",
  "settings.clearCancel": "Cancel",
  "settings.clearing": "Clearing…",
  "settings.clearedNone": "You had no saved analyses to clear.",
  "settings.clearedOne": "Deleted 1 saved analysis.",
  "settings.clearedMany": "Deleted {count} saved analyses.",
  "settings.clearError": "Couldn't clear your analyses. Please try again.",
  "settings.deleteAccount": "Delete account",
  "settings.deleteAccountDesc":
    "Removing the login itself isn't available here yet — contact support to delete your account.",

  // My therapist (WP2 care loop) — link a therapist by invite code, and manage existing links.
  "settings.therapist": "My therapist",
  "settings.therapist.privacy":
    "Once linked, your therapist can see your training plans, analysis results and check-ins — but not your videos or your coach conversations. You can unlink at any time.",
  "settings.therapist.codeLabel": "Invite code",
  "settings.therapist.codePlaceholder": "Enter the code your therapist gave you",
  "settings.therapist.link": "Link",
  "settings.therapist.linking": "Linking…",
  "settings.therapist.linked": "Linked successfully.",
  "settings.therapist.invalidCode": "Invite code is invalid or expired.",
  "settings.therapist.ownCode": "You can't use your own invite code.",
  "settings.therapist.genericError": "Couldn't link that code. Please try again.",
  "settings.therapist.listTitle": "Linked therapists",
  "settings.therapist.empty": "No linked therapists yet.",
  "settings.therapist.fallbackName": "Therapist",
  "settings.therapist.linkedOn": "Linked {date}",
  "settings.therapist.unlink": "Unlink",
  "settings.therapist.unlinking": "Unlinking…",
  "settings.therapist.unlinkTitle": "Unlink this therapist?",
  "settings.therapist.unlinkBody":
    "They will no longer be able to see your plans, analyses or check-ins.",
  "settings.therapist.unlinkError": "Couldn't unlink that therapist. Please try again.",

  // Check-in dialog (WP2 care loop) — pain NRS / RPE / note, prompted after a ticked-off plan item.
  "checkin.title": "Report today's status",
  "checkin.movementIntro": "How did {movement} feel today?",
  "checkin.painLabel": "Pain (0–10)",
  "checkin.painAnchorNone": "0 = No pain",
  "checkin.painAnchorWorst": "10 = Worst pain",
  "checkin.painRequired": "Please rate your pain before submitting.",
  "checkin.rpeLabel": "Perceived effort (RPE, optional)",
  "checkin.noteLabel": "Note (optional)",
  "checkin.notePlaceholder": "Anything you want your therapist to know",
  "checkin.disclaimer":
    "This check-in is only for you and your therapist to track your status — it isn't a medical diagnosis.",
  "checkin.skip": "Skip",
  "checkin.submit": "Submit",
  "checkin.submitting": "Submitting…",
  "checkin.error": "Couldn't submit that check-in. Please try again.",
  "checkin.flaggedTitle": "This check-in needs attention.",
  "checkin.flaggedBody": "Please pause training and contact your therapist.",
  "checkin.close": "Close",
  "checkin.reason.pain_high": "Pain score is high",
  "checkin.reason.pain_rise": "Pain rose sharply since last time",
  "checkin.reason.form_drop": "Form score dropped sharply",

  // History page (我的紀錄)
  "history.title": "My records",
  "history.subtitle": "Saved analyses for {email}.",
  "history.subtitleAnon": "Your saved analyses.",
  "history.newAnalysis": "New analysis",
  "history.empty": "No saved analyses yet.",
  "history.emptyHint": "Analyze a squat while signed in and it lands here.",
  "history.startCta": "Analyze a squat",
  "history.errorTitle": "Couldn't load your history",
  "history.retry": "Retry",
  "history.rowTitle": "{view} {movement}",
  "history.clean": "clean rep",
  "history.faultOne": "1 fault",
  "history.faultMany": "{count} faults",
  "history.deleteAria": "Delete this record",
  "history.deleteCta": "Delete",
  "history.deleteTitle": "Delete this record?",
  "history.deleteDesc": "This can't be undone.",
  "history.deleteConfirm": "Delete",
  "history.deleteCancel": "Cancel",
  "history.deleting": "Deleting…",
  "history.deleteError": "Couldn't delete this record. Please try again.",
  // Summary strip. Only `statTotal` is a true all-time figure (the API returns it alongside the
  // page); the rest are derived from the rows actually loaded, which `statsScope` says out loud.
  // The header CTA. Distinct from `startCta` ("Analyze a squat"), which the empty state uses to
  // pitch the one movement a newcomer can try; once there are records the button is just the way
  // to add another, and naming a movement there would read as a filter.
  "history.uploadCta": "Upload a video",
  "history.statTotal": "Total analyses",
  "history.statCleanRate": "Clean-rep rate",
  "history.statTopMovement": "Most trained",
  "history.statLatest": "Latest analysis",
  "history.statTimes": "{count} analyses",
  "history.statNone": "—",
  "history.statsScope": "Rates below are from the {loaded} most recent of {total} analyses.",
  // Filter bar
  "history.searchPlaceholder": "Search movements",
  "history.filterMovement": "Movement",
  "history.filterStatus": "Result",
  "history.filterRange": "Period",
  // Each menu's "no filter" entry. Worded as a value ("All movements"), not repeated as the
  // caption — the caption is already above it on the control.
  "history.filterAllMovements": "All movements",
  "history.filterAllResults": "All results",
  // The phone layout's disclosure for the three menus. `{count}` is how many are set, so the
  // button says whether anything is hidden behind it.
  "history.filterToggle": "Filters",
  "history.filterToggleActive": "Filters ({count} active)",
  "history.filterClean": "Clean reps",
  "history.filterFaults": "Needs work",
  "history.rangeAll": "All time",
  "history.rangeToday": "Today",
  "history.range7": "Last 7 days",
  "history.range30": "Last 30 days",
  "history.clearFilters": "Clear filters",
  "history.noMatch": "No records match these filters.",
  // Day separators
  "history.today": "Today",
  "history.yesterday": "Yesterday",

  // Clinician dashboard (WP3 — role-gated the same way as Admin below)
  "clinic.nav": "Patients",
  "clinic.title": "Patients",
  "clinic.loading": "Checking your access…",
  "clinic.error": "Couldn't verify your clinician access. Please try again.",
  "clinic.retry": "Retry",
  "clinic.denied": "You don't have access to the clinician dashboard.",
  "clinic.patientsTitle": "Patients",
  "clinic.patientsSubtitle": "Everyone linked to you, sorted so anyone needing attention leads.",
  "clinic.invitePatient": "Invite a patient",
  "clinic.loadFailed": "Couldn't load this. Please try again.",
  "clinic.emptyTitle": "No patients yet",
  "clinic.emptyBody": "Invite a patient with a code, and they'll appear here once they accept it.",
  "clinic.unnamed": "Unnamed patient",
  "clinic.never": "—",
  "clinic.colPatient": "Patient",
  "clinic.colLastCheckin": "Last check-in",
  "clinic.colAdherence": "7-day adherence",
  "clinic.colFlags": "Open flags",
  "clinic.colAssign": "Assign",
  "clinic.flagCount": "{n} flags",
  "clinic.inactiveBadge": "7 days quiet",
  "clinic.disclaimer":
    "This system supports exercise coaching and health promotion — it is not a medical diagnosis. Red flags are rule-based reminders; please use your own clinical judgement.",
  "clinic.assignPlan": "Assign a plan",
  "clinic.pickTemplate": "Pick a template",
  "clinic.loadingTemplates": "Loading templates…",
  "clinic.noTemplates": "No templates available right now.",
  "clinic.rehabTemplates": "Rehab plans",
  "clinic.fitnessTemplates": "General training",
  "clinic.assignTitle": "Assign to {name}",
  "clinic.backToPatients": "← Back to patients",
  "clinic.inviteTitle": "Invite a patient",
  "clinic.inviteInstructions": "Ask the patient to enter this code under {settings} → {therapist}.",
  "clinic.generateCode": "Generate an invite code",
  "clinic.generating": "Generating…",
  "clinic.newCodeLabel": "New invite code",
  "clinic.copyCode": "Copy code",
  "clinic.copied": "Copied",
  "clinic.expiresOn": "Expires {date}",
  "clinic.pendingInvitesTitle": "Pending invites",
  "clinic.loadingInvites": "Loading invites…",
  "clinic.noPendingInvites": "No pending invites.",
  "clinic.revoke": "Revoke",
  "clinic.loadingPatient": "Loading…",
  "clinic.patientNotFound": "This patient isn't linked to you.",
  "clinic.plansTitle": "Assigned plans",
  "clinic.noPlans": "No plans assigned yet.",
  "clinic.trendTitle": "Form score & pain trend",
  "clinic.checkinsTitle": "Check-ins",
  "clinic.noCheckins": "No check-ins yet.",
  "clinic.acknowledge": "Acknowledge",
  "clinic.acknowledgedOn": "Acknowledged {date}",
  "clinic.viewAnalysis": "View analysis",
  "clinic.unlink": "Unlink",
  "clinic.unlinkConfirmTitle": "Unlink this patient?",
  "clinic.unlinkConfirmBody": "You'll lose access to their plans and check-ins until they invite you again.",
  "clinic.trendEmpty": "Not enough check-ins yet to chart a trend.",
  "clinic.formScoreAxis": "Form score (0–100)",
  "clinic.painAxis": "Pain (0–10)",
  "clinic.formChartLabel": "Form score over the last 30 days",
  "clinic.painChartLabel": "Pain over the last 30 days",
  "clinic.trendTableCaption": "Form score and pain by check-in date",
  "clinic.colDate": "Date",
  "clinic.colFlagged": "Flagged",
  "clinic.flaggedYes": "Flagged",
  "clinic.flaggedNo": "Not flagged",

  // Admin panel (P1 shell — role-gated; sections arrive in later phases)
  "admin.nav": "Admin",
  "admin.title": "Admin",
  "admin.subtitle": "Manage users, LLM settings, and pipeline parameters. More sections coming soon.",
  "admin.denied": "You don't have access to the admin panel.",
  "admin.loading": "Checking your access…",
  "admin.error": "Couldn't verify your admin access. Please try again.",
  "admin.retry": "Retry",

  // Admin console standalone shell (nav + section titles)
  "admin.console.title": "Admin console",
  "admin.nav.overview": "Overview",
  "admin.nav.users": "Users",
  "admin.nav.line": "LINE",
  "admin.nav.settingsLlm": "LLM chat",
  "admin.nav.settingsRag": "RAG / KG",
  "admin.nav.settingsAnalyze": "Analyze pipeline",
  "admin.nav.backToApp": "Back to app",

  // Dedicated admin console sign-in (email + password only; no OAuth)
  "adminLogin.title": "Admin console",
  "adminLogin.subtitle": "Sign in with your admin account to continue.",
  "adminLogin.submit": "Sign in",
  "adminLogin.submitting": "Signing in…",
  "adminLogin.error": "Couldn't sign you in. Check your email and password.",
  "adminLogin.switchAccount": "Sign in as admin",
  "adminLogin.notConfigured": "Sign-in isn't set up on this server yet.",

  // Admin panel P2 — runtime settings
  "admin.settings.loading": "Loading settings…",
  "admin.settings.loadError": "Couldn't load the current settings.",
  "admin.settings.save": "Save changes",
  "admin.settings.saving": "Saving…",
  "admin.settings.saved": "Settings saved.",
  "admin.settings.saveError": "Couldn't save the settings.",
  "admin.settings.defaultLabel": "Default: {value}",
  "admin.settings.llm": "LLM chat settings",
  "admin.settings.llmDesc": "Tune the conversational-coaching model list and request behaviour.",
  "admin.settings.models": "Selectable models",
  "admin.settings.modelsHint": "One id per line or comma-separated. The first is the default.",
  "admin.settings.followupModel": "Follow-up model",
  "admin.settings.baseUrl": "Provider base URL",
  "admin.settings.temperature": "Temperature",
  "admin.settings.temperatureHint": "Leave blank to omit (0–2).",
  "admin.settings.chatTimeout": "Answer timeout (s)",
  "admin.settings.followupTimeout": "Follow-up timeout (s)",
  "admin.settings.ragkg": "RAG / KG",
  "admin.settings.ragkgDesc": "Default retrieval breadth (endpoint query params still override).",
  "admin.settings.ragTopK": "RAG top-k",
  "admin.settings.kgHops": "KG hops",
  "admin.settings.kgSeeds": "KG seed nodes",
  "admin.settings.analyze": "Analysis pipeline",
  "admin.settings.analyzeDesc": "Upload constraints and concurrency.",
  "admin.settings.uploadFormats": "Allowed upload formats",
  "admin.settings.uploadFormatsHint": "Comma-separated .ext values.",
  "admin.settings.maxUploadBytes": "Max upload size (bytes)",
  "admin.settings.userStorageQuotaBytes": "Per-user storage quota (bytes)",
  "admin.settings.maxConcurrent": "Max concurrent analyses",
  "admin.settings.restartRequired": "Restart required to take effect",
  "admin.settings.maxConcurrentReadonly": "Read-only: set via the XCOACH_MAX_CONCURRENT_ANALYSES environment variable; requires a restart to change.",
  "admin.settings.invalidNumber": "Please enter a valid number for every field.",
  "admin.settings.modelAvailability": "Model availability",
  "admin.settings.modelAvailabilityDesc": "Live status of each configured model against the provider's catalog.",
  "admin.settings.modelCheckNow": "Check now",
  "admin.settings.modelChecking": "Checking…",
  "admin.settings.modelLoadError": "Couldn't load model availability.",
  "admin.settings.modelCatalogOk": "Catalog loaded: {count} models (checked {when})",
  "admin.settings.modelCatalogError": "Couldn't load the provider catalog: {error}",
  "admin.settings.modelCatalogUnknown": "Catalog status unknown (not yet checked).",
  "admin.settings.modelRoleDefault": "Default",
  "admin.settings.modelRoleOption": "Option",
  "admin.settings.modelRoleFollowup": "Follow-up",
  "admin.settings.modelStatusAvailable": "Available",
  "admin.settings.modelStatusNotListed": "Not listed",
  "admin.settings.modelStatusUnavailable": "Unavailable",
  "admin.settings.modelStatusUnknown": "Unknown",
  "admin.settings.modelExpires": "Retires {date}",
  "admin.settings.modelDefaultFallback": "Configured default model \"{configured}\" is unavailable — the app is currently using \"{effective}\" instead.",
  "admin.settings.modelFollowupFallback": "Configured follow-up model \"{configured}\" is unavailable — the app is currently using \"{effective}\" instead.",

  // Admin panel P3 — system overview dashboard
  "admin.overview.title": "System overview",
  "admin.overview.desc": "Live health of the deployment and how much it's being used.",
  "admin.overview.loadError": "Couldn't load the system overview.",
  "admin.overview.auth": "Authentication",
  "admin.overview.chat": "LLM chat",
  "admin.overview.configured": "Configured",
  "admin.overview.notConfigured": "Not configured",
  "admin.overview.stores": "Data stores",
  "admin.overview.storesReady": "{ready}/{total} ready",
  "admin.overview.totalUsers": "Total users",
  "admin.overview.totalAnalyses": "Total analyses",
  "admin.line.title": "LINE",
  "admin.line.desc": "LINE Messaging status — connection, push quota, webhook health, and delivery counts.",
  "admin.line.loadError": "Couldn't load the LINE status.",
  "admin.line.loginBridge": "LINE login bridge",
  "admin.line.bot": "LINE bot",
  "admin.line.pushUsed": "Push used this month",
  "admin.line.remaining": "Free remaining",
  "admin.line.unreachable": "Couldn't reach LINE for quota.",
  "admin.line.noCapNote":
    "No monthly limit set in LINE Official Account Manager, so remaining can't be shown. Set a monthly message limit there to track your free allowance.",
  "admin.line.oaName": "Official account",
  "admin.line.chatModeWarn": "Chat mode — the webhook won't receive message events",
  "admin.line.webhook": "Webhook",
  "admin.line.webhookActive": "Active",
  "admin.line.webhookInactive": "Inactive",
  "admin.line.webhookTest": "Test webhook",
  "admin.line.webhookTesting": "Testing…",
  "admin.line.webhookReachable": "Reachable ({code})",
  "admin.line.webhookFailed": "Failed ({code}: {reason})",
  "admin.line.webhookTestError": "Couldn't reach LINE.",
  "admin.line.webhookTestUnauthorized": "LINE rejected the channel access token — check or reissue it.",
  "admin.line.webhookTestRateLimited": "LINE rate-limited the test. Wait a minute and try again.",
  "admin.line.webhookTestNoEndpoint": "No webhook endpoint is set on this channel yet.",
  "admin.line.webhookTestNotConfigured": "LINE messaging isn't configured on this server.",
  "admin.line.botInfoUnavailable": "Couldn't read the official-account info.",
  "admin.line.webhookUnavailable": "Couldn't read the webhook setting — run the test to find out why.",
  "admin.line.deliveryUnavailable": "Couldn't read yesterday's delivery counts.",
  "admin.line.replyYesterday": "Replies yesterday",
  "admin.line.pushYesterday": "Pushes yesterday",
  "admin.line.deliveryUnready": "Not ready yet",
  "admin.line.deliveryDate": "Counts for {date}",
  // Header state pill. "Partly configured" is its own state on purpose: login and messaging are two
  // separate LINE channels, and a green "Enabled" on a server where only one of them is wired up
  // would be the panel telling a comfortable lie about the exact thing it exists to report.
  // Distinct wording from the per-card `admin.overview.notConfigured` on purpose: this pill
  // summarises BOTH channels, and reusing the card's exact words would make an unconfigured server
  // read as three copies of one verdict rather than a summary over two.
  "admin.line.stateEnabled": "Enabled",
  "admin.line.statePartial": "Partly configured",
  "admin.line.stateDisabled": "Not set up",
  "admin.line.loginBridgeDesc": "Lets people sign in to the app with their LINE account.",
  "admin.line.botDesc": "Receives messages from users and sends push notifications.",
  "admin.line.quotaFree": "Free allowance: {limit} messages / month",
  "admin.line.quotaNoCap": "No monthly limit set",
  "admin.line.webhookUrl": "Webhook URL",
  "admin.line.webhookUrlNote": "Where LINE delivers events (messages, follows, unfollows).",
  "admin.line.webhookStatus": "Status",
  // Must NOT say "the URL above": the test button outlives a failed endpoint read, and in that
  // state there is no URL above to point at.
  "admin.line.webhookTestNote": "Ask LINE to send a test event to this channel's webhook URL.",
  "admin.line.webhookTestResult": "Webhook test",
  "admin.line.copy": "Copy webhook URL",
  "admin.line.copied": "Copied",
  "admin.line.copyFailed": "Couldn't copy — select the URL and copy it manually.",
  "admin.line.oaManager": "Open LINE Official Account Manager",
  "admin.line.deliveryTitle": "Message delivery",

  // Admin panel P3 — user oversight
  "admin.users.title": "Users",
  "admin.users.desc":
    "Read-only activity overview. Assign or revoke admin, clinician, and 3D-view access per user.",
  "admin.users.loading": "Loading users…",
  "admin.users.loadError": "Couldn't load the users list.",
  "admin.users.empty": "No users yet.",
  "admin.users.email": "Email",
  "admin.users.created": "Registered",
  "admin.users.lastSignIn": "Last sign-in",
  "admin.users.analyses": "Analyses",
  "admin.users.conversations": "Conversations",
  "admin.users.role": "Roles",
  "admin.users.makeAdmin": "Make admin",
  "admin.users.revokeAdmin": "Revoke admin",
  "admin.users.makeClinician": "Make clinician",
  "admin.users.revokeClinician": "Revoke clinician",
  "admin.users.enable3d": "Enable 3D view",
  "admin.users.disable3d": "Disable 3D view",
  "admin.users.you": "You",
  "admin.users.never": "Never",
  "admin.users.updateError": "Couldn't update this user's role.",

  // Pose Match game
  "nav.play": "Pose game",
  "game.title": "Pose Match Rush",
  "game.badge": "Live · MediaPipe",
  "game.heading": "Strike the pose. Beat the clock.",
  "game.sub":
    "Your camera reads your body in real time with the same pose engine that powers X-Coach's squat analysis. Match each target shape to score — the closer your joint angles, the bigger the points.",
  "game.how1": "Stand back so your whole body is in frame.",
  "game.how2": "Copy the target pose shown at the top and hold it steady.",
  "game.how3": "Chain poses without missing to build a combo multiplier.",
  "game.startBtn": "Enable camera & play",
  "game.starting": "Starting camera…",
  "game.cameraNote": "{s}-second round · runs on-device, nothing is uploaded.",
  "game.error": "Couldn't start the camera. Grant camera access and try again.",
  "game.posesTitle": "Poses in the deck",
  "game.pose.tPose": "T-Pose",
  "game.pose.cactus": "Cactus",
  "game.pose.cheer": "Cheer",
  "game.pose.flex": "Flex",
  "game.pose.stand": "Stand tall",
  "game.pose.squat": "Squat hold",
  "game.hud.score": "Score",
  "game.hud.strike": "Strike this",
  "game.hud.time": "Time",
  "game.hud.combo": "{n}× combo",
  "game.hud.holding": "Hold it…",
  "game.hud.matchPrompt": "Match the pose",
  "game.grade.perfect": "Perfect!",
  "game.grade.great": "Great!",
  "game.grade.good": "Good",
  "game.grade.miss": "Miss",
  "game.board.title": "Local leaderboard",
  "game.board.empty": "No scores yet — be the first!",
  "game.board.you": "You",
  "game.over.title": "Round over",
  "game.over.poses": "poses",
  "game.over.combo": "best combo",
  "game.over.nameLabel": "Add your name to the board",
  "game.over.namePlaceholder": "Your name",
  "game.over.save": "Save",
  "game.over.anon": "Anonymous",
  "game.over.ranked": "You're #{rank} on the local board!",
  "game.over.notRanked": "Saved — keep practising to crack the top 10.",
  "game.over.replay": "Play again",

  // 67 (mini-game) — the "six seven" meme gesture counter
  "nav.six": "67",
  "six.title": "67",
  "six.badge": "Brainrot · one camera",
  "six.heading": "How many 67s can you hit?",
  "six.sub":
    "The 6-7 bob, counted. Hold both hands out and bounce them up and down, one at a time — six… seven… — and rack up as many as you can. Same MediaPipe pose tracking x-coach uses, pointed at the meme.",
  "six.how1": "Stand back so both hands and shoulders are in frame.",
  "six.how2": "Raise one hand, then the other — every switch is one 67.",
  "six.how3": "Keep the rhythm going for a combo. {s} seconds on the clock.",
  "six.leftHand": "left hand up",
  "six.rightHand": "right hand up",
  "six.startBtn": "Enable camera & go",
  "six.starting": "Starting camera…",
  "six.cameraNote": "Runs on-device. {s}-second sprint.",
  "six.error": "Couldn't start the camera.",

  // In-round HUD
  "six.hud.time": "Time",
  "six.hud.label": "sixty-sevens",
  "six.hud.combo": "{n}× rhythm",

  // Over screen
  "six.over.title": "Time! You hit",
  "six.over.combo": "Best rhythm streak: {n}",
  "six.over.nameLabel": "Add your name to the board",
  "six.over.namePlaceholder": "Your name",
  "six.over.save": "Save",
  "six.over.anon": "Anonymous",
  "six.over.ranked": "You're #{rank} on the local board!",
  "six.over.notRanked": "Saved — keep bobbing to crack the top 10.",
  "six.over.replay": "Go again",

  // Leaderboard
  "six.board.title": "Top 67s",
  "six.board.empty": "No scores yet — be the first!",
  "six.board.you": "You",
  "six.board.count": "{n} × 67",

  // Fruit Ninja (mini-game)
  "nav.ninja": "Fruit Ninja",
  "ninja.title": "Fruit Ninja",
  "ninja.badge": "Slice · MediaPipe",
  "ninja.heading": "Your hands are the blades.",
  "ninja.sub":
    "Fruit flies up, you slice it with your bare hands. MediaPipe tracks both wrists in real time — the same pose engine behind x-coach's squat analysis — and turns every swipe into a blade.",
  "ninja.how1": "Stand back so your hands and shoulders are in frame.",
  "ninja.how2": "Swipe a hand through the flying fruit to slice it. Fast swipes cut.",
  "ninja.how3": "Dodge the 💣, and don't drop {lives} fruits — chain cuts for a combo.",
  "ninja.startBtn": "Enable camera & slice",
  "ninja.starting": "Starting camera…",
  "ninja.cameraNote": "Runs on-device. Two-handed play works great.",
  "ninja.deckTitle": "On the board",
  "ninja.error": "Couldn't start the camera.",

  // In-round HUD
  "ninja.hud.score": "Score",
  "ninja.hud.lives": "Lives",
  "ninja.hud.combo": "{n} combo!",
  "ninja.hud.boom": "💥 BOOM",
  "ninja.hud.missed": "Fruit dropped!",
  "ninja.hud.mute": "Mute sound effects",
  "ninja.hud.unmute": "Turn sound effects on",
  "ninja.hud.slice": "Swipe to slice",

  // Over screen
  "ninja.over.title": "Round over",
  "ninja.over.bombed": "You hit a bomb!",
  "ninja.over.combo": "Best combo: {n}",
  "ninja.over.nameLabel": "Add your name to the board",
  "ninja.over.namePlaceholder": "Your name",
  "ninja.over.save": "Save",
  "ninja.over.anon": "Anonymous",
  "ninja.over.ranked": "You're #{rank} on the local board!",
  "ninja.over.notRanked": "Saved — keep slicing to crack the top 10.",
  "ninja.over.replay": "Play again",

  // Leaderboard
  "ninja.board.title": "Top slicers",
  "ninja.board.empty": "No scores yet — be the first!",
  "ninja.board.you": "You",

  // Spider-Man Web Slinger (mini-game)
  "games.web.desc": "Play as Spider-Man and fire web silk from your hands to tag moving drones.",
  "web.title": "Spider-Man Web Slinger",
  "web.badge": "Web shots · MediaPipe",
  "web.heading": "Your hands shoot the webs.",
  "web.sub":
    "Aim with either arm, snap your wrist outward, and web every drone before time runs out.",
  "web.how1": "Stand back so both wrists and elbows stay in frame.",
  "web.how2": "Point your forearm at a target, then flick your wrist outward to fire.",
  "web.how3": "Web targets in a row to build a combo. You have {s} seconds.",
  "web.startBtn": "Enable camera & swing",
  "web.starting": "Starting camera...",
  "web.cameraNote": "Runs on-device. Use either hand or alternate both.",
  "web.error": "Couldn't start the camera.",
  "web.hud.score": "Score",
  "web.hud.time": "Time",
  "web.hud.combo": "{n}x web combo",
  "web.hud.hint": "Point, then snap your wrist outward",
  "web.over.title": "City secured",
  "web.over.stats": "{hits} drones webbed · best combo {combo}",
  "web.over.nameLabel": "Add your name to the board",
  "web.over.namePlaceholder": "Your name",
  "web.over.save": "Save",
  "web.over.anon": "Anonymous",
  "web.over.ranked": "You're #{rank} on the local board!",
  "web.over.saved": "Score saved. Keep swinging for the top 10.",
  "web.over.replay": "Play again",
  "web.board.title": "Top web slingers",
  "web.board.empty": "No scores yet. Be the first hero on the board.",

  // NLF "3D view" panel — a pre-rendered turntable of the analysed clip, produced later by a home
  // GPU worker (see components/nlf/).
  "nlf.title": "3D view",
  "nlf.loading": "Loading 3D view…",
  "nlf.get": "Get 3D view",
  "nlf.privacy": "Your clip is sent to the research team's processing PC; the copy there is deleted after processing.",
  "nlf.queued": "Waiting for the processing PC",
  "nlf.workerOffline": "The processing PC is offline — this will start when it comes back on.",
  "nlf.claimed": "Processing…",
  "nlf.failedGeneric": "The 3D render failed.",
  "nlf.tryAgain": "Try again",
  "nlf.refresh": "Refresh",
  "nlf.apiError": "Couldn't reach the 3D view service ({detail}).",
  "nlf.sideView": "Side view",
  "nlf.frontView": "Front view",
  "nlf.viewerAlt": "3D turntable view — drag, or use the left/right arrow keys, to rotate",
  "nlf.caption": "The two faint lines mark the hip and knee joint-centre heights.",
  "nlf.keyframe.repBottom": "Rep {n} · lowest point",
  "nlf.keyframe.repBottomUnknown": "Lowest point",
  "nlf.keyframe.faultPeak": "{fault} · peak",
  "nlf.keyframe.faultUnknown": "Fault peak",
};

const zhHant: Dict = {
  "games.web.desc": "化身蜘蛛人，從雙手射出蛛絲，擊中移動中的無人機。",
  "web.title": "蜘蛛人蛛絲射手",
  "web.badge": "蛛絲射擊 · MediaPipe",
  "web.heading": "你的雙手就是蛛絲發射器。",
  "web.sub": "用任一手臂瞄準，手腕向外甩動，在時間結束前纏住所有無人機。",
  "web.how1": "站遠一點，讓雙手腕與手肘都留在畫面中。",
  "web.how2": "前臂對準目標，手腕快速向外甩動即可射出蛛絲。",
  "web.how3": "連續命中可累積連擊。你有 {s} 秒。",
  "web.startBtn": "開啟鏡頭開始射擊",
  "web.starting": "啟動鏡頭中...",
  "web.cameraNote": "全程在裝置端運算，可用任一手或雙手交替。",
  "web.error": "無法啟動鏡頭。",
  "web.hud.score": "分數",
  "web.hud.time": "時間",
  "web.hud.combo": "{n}x 蛛絲連擊",
  "web.hud.hint": "先瞄準，再將手腕向外甩動",
  "web.over.title": "城市安全了",
  "web.over.stats": "纏住 {hits} 架無人機 · 最佳連擊 {combo}",
  "web.over.nameLabel": "把名字加進排行榜",
  "web.over.namePlaceholder": "你的名字",
  "web.over.save": "儲存",
  "web.over.anon": "匿名",
  "web.over.ranked": "你在本地排行榜第 {rank} 名！",
  "web.over.saved": "分數已儲存。繼續擺盪，挑戰前 10 名。",
  "web.over.replay": "再玩一次",
  "web.board.title": "蛛絲射手排行榜",
  "web.board.empty": "還沒有分數，成為排行榜上的第一位英雄。",
  // Sidebar
  "nav.newAnalysis": "新增分析",
  "nav.analyse": "分析",
  "nav.games": "小遊戲",
  "nav.hide": "隱藏導覽列",
  "nav.show": "顯示導覽列",
  "nav.collapse": "收合導覽列",
  "nav.expand": "展開導覽列",
  "nav.tabBar": "主要導覽",

  // 小遊戲中心 — App Store 風格的姿態小遊戲總覽
  "games.title": "小遊戲",
  "games.badge": "動起來就能玩",
  "games.heading": "姿態遊戲場",
  "games.sub":
    "用與 x-coach 同一套 MediaPipe 姿態引擎打造的鏡頭小遊戲。站起來動一動——我們會估算你消耗的卡路里。",
  "games.totalTitle": "累計消耗",
  "games.kcalUnit": "大卡",
  "games.totalSub": "估計自 {n} 場遊戲",
  "games.totalSubOne": "估計自 1 場遊戲",
  "games.totalEmpty": "玩一場開始燃燒吧。",
  "games.liffCameraHint":
    "在 LINE 內即時相機可能無法使用。若遊戲開不起來，請點右上角 ⋮ 選「用其他瀏覽器開啟」。",
  "games.play": "開始遊玩",
  "games.stat.bestScore": "最高分",
  "games.stat.bestCount": "最多 67",
  "games.ninja.desc": "你的雙手就是刀——切開飛來的水果，閃避炸彈。",
  "games.six.desc": "做「6-7」抖手：一手上一手下輪流擺動，盡量累積次數。",
  "games.match.desc": "在時間結束前擺出每個目標姿勢——關節角度越接近，分數越高。",

  // 每回合卡路里估計（顯示於各遊戲的結算畫面）
  "game.kcal.est": "≈ {n} 大卡",
  "game.kcal.note": "估計值",

  // Header

  // Camera views
  "view.front": "正面",
  "view.side": "側面",
  "view.rear": "背面",
  "view.left": "左側",
  "view.right": "右側",
  "view.unknown": "未知",

  // Video panel
  "video.faultOne": "偵測到 1 個動作問題",
  "video.faultMany": "偵測到 {count} 個動作問題",
  "video.noFaults": "未偵測到動作問題",
  "a11y.play": "播放",
  "a11y.pause": "暫停",
  "a11y.fullscreen": "切換全螢幕",

  // Timeline
  "timeline.fault": "動作問題",
  "timeline.neutral": "正常",
  "timeline.unanalyzed": "未分析",
  "timeline.repsSummary": "共 {detected} 下，分析了第 {list} 下",
  "timeline.repsListSeparator": "、",
  "timeline.wholeClip": "整段分析",

  // Metrics
  "metric.cameraView": "拍攝視角",
  "metric.faults": "問題數",
  "metric.lowerBodyVis": "下肢可見度",
  "metric.validFrames": "有效影格",
  "metric.conf": "可信度 {v}",
  "metric.peakSeverity": "最高問題程度 {v}",
  "metric.cleanRep": "動作穩定",
  "metric.notMeasured": "無法判讀",
  "metric.landmarkConf": "關鍵點可信度",
  "metric.framesRatio": "{valid}/{total} 影格",
  "metric.framesRatioExtracted": "{valid} / {extracted} 已抽取",

  // Chat input — disabled fallback (auth/LLM not configured) + the working grounded chat.
  "chat.placeholder": "詢問 Lumen…（LLM 功能即將推出）",
  "chat.title": "對話式教練功能將隨 LLM 層推出。",
  "chat.heading": "Lumen",
  "chat.grounded": "根據你的分析",
  "chat.groundedShort": "有依據",
  "chat.intro": "針對這次深蹲繼續提問；回答只會根據偵測到的動作問題和找到的建議。",
  "chat.suggestFix": "我該先修正什麼？",
  "chat.suggestDrill": "給我一個矯正動作",
  "chat.suggestWhy": "這為什麼重要？",
  "chat.placeholderActive": "追問後續問題…",
  "chat.send": "傳送訊息",
  "chat.thinking": "Lumen 思考中…",
  "chat.tool.get_analysis": "重讀分析細節",
  "chat.tool.kg_query": "搜尋知識圖譜",
  "chat.tool.rag_search": "查詢文獻",
  "chat.tool.get_plan": "讀取菜單",
  "chat.tool.create_plan": "建立菜單",
  "chat.tool.add_item": "加入動作",
  "chat.tool.update_item": "調整動作",
  "chat.tool.remove_item": "移除動作",
  "chat.tool.update_plan": "更新菜單",
  "chat.tool.generic": "查詢中",
  "chat.tool.sep": "：",
  "chat.tool.sourcesN": "引用來源 {n} 筆",
  "chat.tool.conceptsN": "知識圖譜概念 {n} 筆",
  "chat.signIn": "登入即可就本次分析與 Lumen 對話。",
  "chat.error": "無法連線至 Lumen，請再試一次。",
  "chat.sessionExpired": "登入階段已過期，請重新登入以繼續對話。",
  "chat.you": "你",
  "chat.coach": "Lumen",
  "coach.followUp": "後續追問",
  "loader.aria": "Lumen 分析中",
  "loader.step1": "讀取動作",
  "loader.step2": "檢查動作細節",
  "loader.step3": "找出可能原因",
  "loader.neutral": "載入中…",

  "a11y.close": "關閉",

  // Reasoning / coaching feedback
  "feedback.title": "教練回饋",
  "feedback.badge": "規則 + GraphRAG",
  "feedback.noFaults": "這次{movement}沒有偵測到明顯的動作問題，做得很穩。",
  "feedback.notMeasured":
    "這支影片沒有可判讀的畫面，所以暫時無法評估動作。請確認全身都入鏡後再錄一次。",
  "feedback.graphragContext": "建議依據",
  "feedback.likelyCause": "可能原因：",
  "feedback.injuryRisk": "受傷風險：",
  "feedback.cause": "原因",
  "feedback.risk": "風險",
  "feedback.cue": "提示",
  "feedback.citation": "文獻依據",
  "feedback.phaseTag": "（{phase}階段）",

  // Severity
  "severity.high": "高",
  "severity.moderate": "中",
  "severity.mild": "低",

  // Squat phases
  "phase.descent": "下蹲",
  "phase.ascent": "起身",
  "phase.bottom": "最低點",
  "phase.top": "頂點",
  "phase.eccentric": "下放",
  "phase.concentric": "發力起身",
  "phase.hold": "停頓",
  "phase.transition": "轉換",
  "phase.setup": "準備",
  "phase.full": "完整",

  // Fault names
  "fault.knees_inward": "膝蓋內夾",
  "fault.knees_forward": "膝蓋前移",
  "fault.shallow_depth": "深度不足",
  "fault.excessive_forward_lean": "軀幹過度前傾",
  "fault.heel_rise": "腳跟離地",
  "fault.butt_wink": "骨盆捲起",
  "fault.asymmetric_shift": "左右不對稱",

  // Knowledge graph
  "kg.title": "知識圖譜",
  "kg.chain": "動作問題 → 原因 → 改善方式",
  "kg.nodes": "{count} 個節點",
  "kg.empty": "這段影片沒有相關的圖譜資訊。",
  "kg.focus": "顯示",
  "kg.expand": "全螢幕檢視",
  "kg.collapse": "關閉全螢幕",
  "kg.cause": "成因",
  "kg.risk": "風險",
  "kg.correction": "修正",
  "kg.evidence": "證據",

  // Knowledge graph — /graph 全圖瀏覽頁
  "kg.pageTitle": "知識圖譜",
  "kg.pageSubtitle": "知識圖譜中的每一個動作問題、成因、修正提示與證據訊號——篩選並瀏覽整張圖。",
  "kg.nodesShown": "{shown} / {total} 個節點",
  "kg.edgesShown": "{shown} / {total} 條邊",
  "kg.pageLoading": "正在載入知識圖譜…",
  "kg.pageError": "無法載入知識圖譜。",
  "kg.pageRetry": "重試",
  "kg.filterMovement": "動作",
  "kg.allMovements": "全部",
  "kg.filterLabel": "節點類型",
  "kg.filterRelation": "關係",
  "kg.searchPlaceholder": "以 ID 或名稱搜尋",
  "kg.tabNodes": "節點",
  "kg.tabEdges": "邊",
  "kg.tabGraph": "圖形",
  "kg.colId": "ID",
  "kg.colName": "名稱",
  "kg.colLabel": "類型",
  "kg.colMovement": "動作",
  "kg.colSource": "來源",
  "kg.colRelation": "關係",
  "kg.colTarget": "目標",
  "kg.rangeOfTotal": "第 {from}–{to} 筆,共 {total} 筆",
  "kg.prevPage": "上一頁",
  "kg.nextPage": "下一頁",
  "kg.noResults": "沒有符合目前篩選條件的節點。",
  "kg.noEdges": "沒有符合目前篩選條件的邊。",
  "kg.tooManyNodes": "請縮小篩選範圍至 300 個節點以內以繪製圖形。",
  "kg.legendTitle": "圖例",

  // App shell
  "app.loading": "載入 {id} 中…",
  "app.analysing": "擷取姿態並分析中…",
  "app.progress.extract": "擷取姿態中… {pct}%",
  "app.progress.upload": "上傳影片中… {pct}%",
  "app.progress.server": "即將完成… {pct}%",
  "app.progress.eta": "約剩 {sec} 秒",
  "tab.coaching": "教練回饋",
  "tab.graph": "知識圖譜",

  // Background analysis pill
  "job.running": "正在分析{movement}…",
  "job.ready": "分析已完成",
  "job.view": "查看結果",
  "job.dismiss": "關閉",
  "job.failed": "分析失敗",
  "job.backToStudio": "回到工作室",
  "job.busy": "另一項分析仍在進行中，請等待它完成（可在畫面頂端的進度卡片查看）。",

  // Upload dropzone
  "upload.analysing": "分析中…",
  "upload.prompt": "拖放 {movement} 影片，或點一下上傳",
  "upload.hint": "MP4 / MOV · 單一運動員 · 側面或背面視角",
  "upload.tooLarge": "這支影片太大了，上限是 {limit} MB。請改用較短的片段。",
  "upload.quotaFull": "儲存空間已滿（{used} MB / {limit} MB）。請先刪除部分已存分析來騰出空間。",

  // Capture studio — input mode + the MediaPipe model-tier picker
  "capture.upload": "上傳影片",
  "capture.record": "即時錄影",
  "capture.progress": "分析中… {pct}%",

  // Voice feedback — live per-rep cues while recording, and the readout of a finished analysis.
  "live.start": "開始錄影",
  "live.cue.shallow_depth": "再蹲深一點",
  "live.cue.excessive_forward_lean": "胸口抬高，上身不要前傾",
  "live.praise": "很好",
  "live.reps": "次數",
  "live.hint.cues": "即時語音提示（Beta）。完整判定以停止錄影後的報告為準。",
  "live.hint.countOnly": "即時語音只報次數，動作問題請看錄完後的報告。",
  "live.hint.none": "這個動作還沒有即時語音提示，停止錄影後會產生報告。",
  "voice.mute": "關閉語音回饋",
  "voice.unmute": "開啟語音回饋",
  "settings.voice": "語音回饋",
  "settings.voiceDesc": "錄影時用語音報次數與動作提示，讓你下一下就能調整。",
  "settings.voiceUnsupported": "這個瀏覽器無法播放語音提示，無法使用語音回饋。",
  "tier.label": "分析精度",
  "tier.aria": "分析精度：{name}",
  "tier.default": "預設",
  "tier.lite.hint": "最快，但深蹲判定僅約半數與 Heavy 一致。",
  "tier.full.hint": "速度和準確度之間的平衡。",
  "tier.heavy.hint": "最準確；目前的問題判定標準就是用它驗證的。",
  "tier.note": "僅影響分析；即時骨架疊圖一律使用 Lite。",

  // Demo onboarding (empty state)
  "demo.heading": "約 20 秒，分析一段 {movement}。",
  "demo.sub": "上傳影片或直接錄一段。你會看到骨架疊圖、問題時間軸，以及附上原因的教練建議。",
  "demo.getTitle": "你會得到",
  "demo.get1.title": "骨架與動作問題",
  "demo.get1.body": "骨架疊圖會在時間軸上標出每個偵測到的動作問題。",
  "demo.get2.title": "有據回饋",
  "demo.get2.body": "每個動作問題都有觀察結果、可能原因和改善提示。",
  "demo.get3.title": "知識圖譜",
  "demo.get3.body": "帶你看系統怎麼從動作問題找到可能原因。",
  "demo.errorTitle": "這段影片處理失敗",

  "wait.title": "等待分析的時候",
  "wait.sub": "{movement}：正確做法，以及常見的錯誤",
  "wait.full": "完整說明",

  // Studio movement selector
  "studio.movement": "動作",
  "studio.movementUnavailable": "「{movement}」尚未支援分析，請選擇其他已開放的動作。",

  // Studio page header
  "studio.crumbHome": "首頁",
  "studio.crumbWorkout": "訓練",
  "studio.crumbCurrent": "{movement} 分析",
  "studio.title": "{movement} 動作分析",
  "studio.subtitle": "看懂動作問題，把每一下做得更好",
  "studio.newSession": "開始／上傳影片",

  // Studio dashboard cards
  "studio.previous": "先前的紀錄",
  "studio.viewAll": "查看全部",
  "studio.previousEmpty": "還沒有更早的紀錄，這是第一次。",
  "studio.previousSignIn": "登入後即可保留每次分析的紀錄。",
  "studio.previousError": "無法載入先前的紀錄。",
  "studio.sessionClean": "動作穩定",
  "studio.sessionFaults": "{n} 個動作問題",
  "studio.keyMetrics": "關鍵指標",
  "studio.metricLimit": "（門檻 {op} {v}）",
  "studio.tips": "改善建議",
  "studio.tipsNone": "目前找不到能對應這些動作問題的改善提示。",
  "studio.tipsClean": "這一下沒有需要修正的地方。",
  "studio.detectedErrors": "偵測到的動作問題",
  "studio.moreFaults": "教練面板還有 {n} 項",

  // Derived form score (client-side, see lib/formScore.ts)
  "studio.formScore": "動作分數",
  "studio.formScoreFrom": "依偵測到的動作問題計算",
  "studio.formScoreNote": "這個分數會依偵測到的動作問題和程度在你的裝置上計算，不是後端直接量出來的數值。",
  "studio.formScoreUnknown": "這段影片沒有可量測的畫面",
  "studio.band.excellent": "優秀",
  "studio.band.good": "良好",
  "studio.band.fair": "尚可",
  "studio.band.poor": "需加強",

  // Phone layout (motion_analysis_mobile)
  "mobile.back": "返回",
  "mobile.analyze": "分析",
  "mobile.reps": "次數",
  "mobile.duration": "時長",
  "mobile.topIssues": "主要問題",
  "mobile.issuesN": "偵測到 {n} 項",
  "mobile.research": "文獻依據",
  "mobile.researchSub": "有實證支持的建議",
  "mobile.pastSessions": "先前的紀錄",
  "mobile.pastSessionsSub": "看看這段時間的進步",
  "mobile.detailedMetrics": "詳細指標",
  "mobile.detailedMetricsSub": "影片品質與量測值",
  "mobile.evidence": "量測值",

  // Language
  "lang.label": "語言",
  "lang.en": "English",
  "lang.zh-Hant": "繁體中文",

  // Landing — nav
  "landing.nav.how": "運作方式",
  "landing.nav.pipeline": "處理流程",
  "landing.nav.eval": "評估",
  "landing.cta.open": "開啟示範",

  // Landing — hero
  "landing.hero.titlePre": "看懂動作，",
  "landing.hero.titleAccent": "讓改善有依據",
  "landing.hero.titlePost": "。",
  "landing.hero.sub":
    "x-coach 會分析深蹲、伏地挺身和肩上推舉影片，找出動作問題，從涵蓋 16 種動作的知識圖譜找原因，再告訴你怎麼改善。",
  "landing.hero.readMethod": "了解方法",

  // Landing — problem
  "landing.problem.title": "分數不會告訴你怎麼練，通用模型也只能猜。",
  "landing.problem.sub":
    "只會打分的動作模型只給你一個數字，沒有改善方向。通用語言模型聽起來很有把握，卻可能把原因講錯。",
  "landing.problem.aqs.label": "只會打分的模型",
  "landing.problem.aqs.body":
    "它回傳 0 到 100 分。你只知道自己拿了 71 分，卻不知道哪裡要改、為什麼要改。",
  "landing.problem.llm.label": "通用語言模型",
  "landing.problem.llm.body":
    "它能給出流暢的建議，卻不一定真的看懂你的影片，還可能猜錯原因。",
  "landing.problem.xcoach.title": "每個建議都有根據",
  "landing.problem.point1": "從實際畫面找出動作問題",
  "landing.problem.point2": "從有來源的知識圖譜找可能原因",
  "landing.problem.point3": "每個改善方式都說得出依據",

  // Landing — pipeline
  "landing.pipeline.kicker": "系統架構",
  "landing.pipeline.title": "四個步驟，從畫面一路帶你找到改善方式。",
  "landing.stage.perceive.title": "看動作",
  "landing.stage.perceive.body":
    "姿態關鍵點和 VideoMAE 動作特徵讀取身體位置，再找出問題發生的時間點。",
  "landing.stage.retrieve.title": "找資料",
  "landing.stage.retrieve.body":
    "GraphRAG 會在健身知識圖譜中，從看得到的動作問題找出可能原因。",
  "landing.stage.reason.title": "判斷原因",
  "landing.stage.reason.body":
    "系統把看到的情況、可能原因和改善方式串起來，並以找到的資料為依據。",
  "landing.stage.coach.title": "給建議",
  "landing.stage.coach.body":
    "提供改善建議，並標出問題出現的畫面。",

  // Landing — diagnosis
  "landing.diagnosis.title": "每個建議都看得到原因。",
  "landing.diagnosis.sub":
    "從鏡頭看到的動作問題，一路帶到你可以怎麼練。",
  "landing.step.observation.tag": "看動作",
  "landing.step.observation.title": "觀察",
  "landing.step.observation.body":
    "在動作最低點，左膝向內越過腳掌，於第 96 到 118 影格被標記。",
  "landing.step.attribution.tag": "知識圖譜",
  "landing.step.attribution.title": "找原因",
  "landing.step.attribution.body":
    "系統把膝蓋內夾連結到髖部外側力量不足，並指出臀中肌可能是關鍵。",
  "landing.step.prescription.tag": "給建議",
  "landing.step.prescription.title": "怎麼改善",
  "landing.step.prescription.body":
    "讓膝蓋跟著腳尖方向往外推，並加上彈力帶高腳杯深蹲輔助練習。",
  "landing.frame.alt": "分析中的取樣影格",

  // Landing — bento
  "landing.bento.kicker": "技術細節",
  "landing.bento.title": "四種訊號都在裝置上分析，再整合成結果。",
  "landing.bento.pose.title": "姿態感知",
  "landing.bento.pose.body":
    "MediaPipe 和 RTMPose 追蹤 33 個身體關鍵點，像膝蓋內夾這類問題都能轉成系統看得懂的資訊。",
  "landing.bento.kg.title": "知識圖譜",
  "landing.bento.kg.body":
    "健身知識圖譜把動作問題、原因和改善方式串起來，讓建議有資料可追溯。",
  "landing.bento.rules.title": "看得懂的判定規則",
  "landing.bento.videomae.title": "VideoMAE 動作",
  "landing.bento.videomae.body":
    "影片中的動作變化能幫系統分辨穩定動作和細微問題。",

  // Landing — evaluation
  "landing.eval.title": "不只說得好聽，也要經得起檢驗。",
  "landing.eval.sub":
    "建議能不能解釋不夠，還要能驗證。x-coach 會檢查結果是否一致、建議是否有根據，以及使用者是否真的覺得有幫助。",
  "landing.eval.m1.label": "評分一致性",
  "landing.eval.m1.body":
    "和專家的排序比對，確認模型的判斷是否接近真人教練。",
  "landing.eval.m2.label": "建議是否有根據",
  "landing.eval.m2.body":
    "用 RAGAS 檢查每個說法是否都對得上找到的資料。",
  "landing.eval.m3.label": "實用性",
  "landing.eval.m3.body":
    "邀請不同程度的訓練者實際使用，評估骨架疊圖和文字建議是否好懂、有幫助。",

  // Landing — closing CTA
  "landing.cta.title": "看它分析一段真實深蹲。",
  "landing.cta.sub":
    "上傳或直接錄一段影片，看著骨架、錯誤與有據回饋一同呈現。",

  // Landing — footer
  "landing.footer.pipeline": "處理流程",
  "landing.footer.tagline": "看得懂原因的動作教練，研究原型。",

  // Landing — movement showcase
  "landing.showcase.title": "同一套流程，能看懂各種動作。",
  "landing.showcase.sub":
    "分析深蹲的感知、檢索與推理流程，也能用在其他動作上，而且都以真實影片為準。",
  "landing.showcase.analyzing": "分析中",
  "landing.showcase.squat.name": "深蹲",
  "landing.showcase.squat.note": "檢視最低點的深度、膝蓋軌跡與軀幹角度。",
  "landing.showcase.pushups.name": "伏地挺身",
  "landing.showcase.pushups.note": "逐次追蹤手肘軌跡與髖部直線。",
  "landing.showcase.highknee.name": "高抬腿",
  "landing.showcase.highknee.note": "抬膝高度與左右落地的對稱性。",
  "landing.showcase.situps.name": "仰臥起坐",
  "landing.showcase.situps.note": "逐下檢視軀幹屈曲與頸部代償。",

  // Auth — login + session
  "auth.checking": "確認登入狀態中…",
  "auth.signInTitle": "登入",
  "auth.signInSub": "歡迎回來，繼續查看你儲存的分析。",
  "auth.signUpTitle": "建立帳號",
  "auth.signUpSub": "把每一次分析都存進你的紀錄。",
  "auth.email": "電子郵件",
  "auth.password": "密碼",
  "auth.signInBtn": "登入",
  "auth.signUpBtn": "建立帳號",
  "auth.orContinue": "或使用以下方式",
  "auth.google": "使用 Google 繼續",
  "auth.lineBtn": "使用 LINE 繼續",

  // LIFF 內相機的備援提示 + /liff/diag 裝置檢測頁
  "camera.liffHint":
    "LINE 內建瀏覽器在此裝置無法開啟相機。請點右上角「⋯」選單,選擇「用瀏覽器開啟」再使用相機功能。",
  "diag.title": "LIFF 裝置檢測",
  "diag.subtitle": "請在手機的 LINE 內開啟本頁,以在正式導入 LIFF 前確認登入與相機支援程度。",
  "diag.env": "執行環境",
  "diag.session": "登入 Session",
  "diag.signedIn": "已登入",
  "diag.signedOut": "未登入",
  "diag.camera": "即時相機 (getUserMedia)",
  "diag.probeBtn": "測試相機",
  "diag.probing": "測試中…",
  "diag.cameraOk": "此瀏覽器可正常使用相機。",
  "diag.pose": "即時姿態(相機 + MediaPipe)",
  "diag.poseBtn": "測試相機＋姿態",
  "diag.poseGood": "流暢——此裝置可在 LIFF 內玩即時相機遊戲。",
  "diag.poseMarginal": "跑得動但偏慢——遊戲體驗會打折。",
  "diag.poseBad": "太慢——此裝置的即時相機功能建議留在外部瀏覽器。",
  "diag.poseNoLandmarks": "相機與模型都正常,但未偵測到人——請將相機對準自己再測一次。",
  "diag.capture": "影片檔案拍攝(點擊確認能否開啟相機錄影)",
  "auth.noAccount": "還沒有帳號？",
  "auth.toSignup": "建立帳號",
  "auth.haveAccount": "已經有帳號了？",
  "auth.toSignin": "登入",
  "auth.demoLink": "不登入，直接試用",
  "auth.errorTitle": "無法登入",
  "auth.confirmEmail": "請至信箱點擊確認連結，再回來登入。",
  "auth.notConfigured": "此伺服器尚未設定登入功能，你仍可使用示範。",
  "auth.brandHome": "X-Coach 首頁",
  "auth.heroLine1": "更聰明地練",
  "auth.heroLine2Lead": "換來更強的",
  "auth.heroLine2Accent": "成果。",
  "auth.heroSub": "用 AI 動作分析與教練回饋，幫你動得更漂亮，也表現得更好。",
  "auth.card1Title": "AI 動作分析",
  "auth.card1Body": "找出動作上的錯誤，也找出還能再進步的地方。",
  "auth.card2Title": "練得更聰明",
  "auth.card2Body": "每一下都給你專屬的回饋。",
  "auth.card3Title": "追蹤進步",
  "auth.card3Body": "看見自己的改變，才練得下去。",
  "auth.scoreTitle": "動作評分",
  "auth.scoreVerdict": "很好",
  "auth.scoreNote": "沒有偵測到錯誤",
  "auth.showPassword": "顯示密碼",
  "auth.hidePassword": "隱藏密碼",
  "auth.footer": "© {year} X-Coach. 保留一切權利。",

  // Account / nav
  "nav.history": "我的紀錄",
  "nav.movements": "動作總覽",
  "nav.graph": "知識圖譜",
  "nav.settings": "設定",
  "account.signin": "登入",
  "account.signout": "登出",
  "account.menu": "帳號選單",
  "account.settings": "設定",
  "account.lineSigningIn": "LINE 登入中…",

  // Movements menu
  "movements.title": "動作總覽",
  "movements.subtitle":
    "這裡收錄教練目前支援的動作。有「分析」按鈕的動作現在就能分析；點任一個動作可以看它怎麼做、練到哪裡。",
  "movements.groupLower": "下肢",
  "movements.groupUpper": "上肢",
  "movements.groupCore": "核心",
  "movements.groupFullBody": "全身",
  "movements.filterAll": "全部",
  "movements.searchPlaceholder": "搜尋動作",
  "movements.noMatch": "找不到符合的動作。",
  "movements.uploadCta": "上傳影片",
  "movements.analyze": "分析",
  "movements.soon": "即將開放",
  "movements.beta": "Beta",
  "movements.betaNote": "此動作的規則來自文獻推導，尚未以標註資料驗證。",
  "movements.viewDetails": "查看細節",

  "detail.crumbLibrary": "動作總覽",
  "detail.back": "回到動作總覽",
  "detail.tabOverview": "總覽",
  "detail.tabHowTo": "動作步驟",
  "detail.tabMistakes": "常見錯誤",
  "detail.tabMuscles": "訓練部位",
  "detail.tabRecords": "我的紀錄",
  "detail.unknown": "找不到這個動作。",

  "detail.howTo": "動作步驟",
  "detail.stepOf": "第 {n} 步，共 {total} 步",
  "detail.muscles": "訓練部位",
  "detail.primary": "主要",
  "detail.secondary": "次要",
  "detail.anterior": "正面",
  "detail.posterior": "背面",
  "detail.mapNote": "此圖為示意：標示訓練到的區域，而非各條肌肉的精確範圍。",

  "detail.analyse": "分析你的動作",
  "detail.analyseSub": "上傳一段影片，取得偵測到的問題和對應依據。",
  "detail.recordLive": "即時錄影",
  "detail.recordLiveSub": "直接用瀏覽器裡的相機，錄下這一組。",
  "detail.startRecording": "開始錄影",
  "detail.uploadVideo": "上傳影片",
  "detail.uploadVideoSub": "分析你已經錄好的片段。",
  "detail.notAnalyzable": "這個動作目前還沒有對應的偵測器；你可以在這裡查看介紹，但還不能分析。",

  "detail.whatWeAnalyse": "我們會分析什麼",
  "detail.wa1.title": "關節角度",
  "detail.wa1.text": "從骨架逐幀計算角度，並附上每條規則檢查的門檻。",
  "detail.wa2.title": "左右對稱",
  "detail.wa2.text": "在雙側動作中比較整組動作的左右差異。",
  "detail.wa3.title": "節奏與分期",
  "detail.wa3.text": "把每一下切成階段，錯誤會標在真正發生的位置。",
  "detail.wa4.title": "深度與活動範圍",
  "detail.wa4.text": "比對動作實際走到的範圍與規則預期的範圍。",
  "detail.wa5.title": "可追溯的回饋",
  "detail.wa5.text": "每個錯誤都附上修正提示，以及它引用的來源。",

  "detail.details": "動作資訊",
  "detail.difficulty": "難度",
  "detail.equipment": "器材",
  "detail.type": "類型",
  "detail.mechanic": "動作型態",
  "detail.force": "施力方向",
  "detail.analysis": "分析支援",
  "detail.analysisLive": "已上線",
  "detail.analysisBeta": "已上線 · Beta",
  "detail.analysisNone": "尚未支援",

  "detail.demo": "示範影片",
  "detail.demoSub": "示範這個動作骨架疊圖所使用的參考片段。",
  "detail.related": "相關動作",

  "detail.mistakesSub": "這個動作的分析實際會檢查的錯誤。展開任一項可查看知識圖譜連結的成因、風險與修正提示。",
  "detail.mistakesEmpty": "這個動作目前還沒有任何錯誤檢查項目，所以這裡沒有需要注意的內容。",
  "detail.mistakesError": "無法載入關聯概念。",
  "detail.mistakesNoLinks": "尚無關聯概念",
  "detail.mistakesLoading": "載入中…",
  "detail.mistakeWhy": "為什麼是問題",
  "detail.mistakeFix": "怎麼修正",
  "detail.mistakeWrong": "常見錯誤",
  "detail.mistakeCorrect": "正確姿勢",
  "detail.mistakeWrongAlt": "{fault}——錯誤示範",
  "detail.mistakeCorrectAlt": "{fault}——正確示範",
  "detail.mistakeMore": "查看「{fault}」的成因、風險與提示",
  "detail.mistakeTipTitle": "小提醒",
  "detail.mistakeTip": "品質比數量重要。一次只修正一個問題，再錄一次，讓分析告訴你有沒有改過來。",

  "detail.recordsTitle": "{movement} 紀錄",
  "detail.recordsSub": "這個動作的歷次分析紀錄。",
  "detail.recordsSignIn": "登入後就能保留你的訓練紀錄。",
  "detail.recordsEmpty": "還沒有這個動作的分析紀錄。",
  "detail.recordsError": "無法載入你的紀錄。",
  "detail.recordsAll": "查看全部紀錄",
  "detail.recordsPartial": "這份清單只篩選你最近的 {n} 次訓練，你總共有 {total} 筆紀錄。",
  "detail.recordsClean": "無錯誤",
  "detail.recordsFaults": "{n} 個錯誤",

  "muscle.shoulders": "肩部",
  "muscle.chest": "胸大肌",
  "muscle.biceps": "肱二頭肌",
  "muscle.triceps": "肱三頭肌",
  "muscle.forearms": "前臂",
  "muscle.abs": "腹直肌",
  "muscle.obliques": "腹斜肌",
  "muscle.upperBack": "上背",
  "muscle.lats": "闊背肌",
  "muscle.lowerBack": "下背",
  "muscle.glutes": "臀肌",
  "muscle.quads": "股四頭肌",
  "muscle.hamstrings": "腿後肌",
  "muscle.hipFlexors": "髖屈肌",
  "muscle.adductors": "內收肌",
  "muscle.calves": "小腿",

  "difficulty.beginner": "入門",
  "difficulty.intermediate": "進階",
  "difficulty.advanced": "高階",
  "equipment.bodyweight": "徒手",
  "equipment.dumbbell": "啞鈴",
  "equipment.barbell": "槓鈴",
  "equipment.band": "彈力帶",
  "equipment.mat": "瑜伽墊",
  "exerciseType.strength": "肌力",
  "exerciseType.mobility": "活動度",
  "exerciseType.stability": "穩定性",
  "exerciseType.conditioning": "體能",
  "mechanic.compound": "多關節",
  "mechanic.isolation": "單關節",
  "force.push": "推",
  "force.pull": "拉",
  "force.static": "等長",
  "force.rotation": "旋轉",
  "force.dynamic": "動態",

  // Movement display names.
  "movement.Squat": "深蹲",
  "movement.Lunge": "弓步蹲",
  "movement.Deadlift": "硬舉",
  "movement.Leg Abduction": "腿部外展",
  "movement.Shoulder Bridge": "臀橋",
  "movement.Push-up": "伏地挺身",
  "movement.Overhead Press": "肩上推舉",
  "movement.Row": "划船",
  "movement.Bicep Curl": "二頭彎舉",
  "movement.Band Pull Apart": "彈力帶擴胸",
  "movement.Arm Abduction": "手臂外展",
  "movement.Arm VW": "手臂 VW 開合",
  "movement.Sit-up": "仰臥起坐",
  "movement.Torso Twist": "軀幹旋轉",
  "movement.Jumping Jacks": "開合跳",
  "movement.High Knee": "高抬腿",

  // 訓練菜單
  "nav.plans": "訓練菜單",
  "plans.title": "訓練菜單",
  "plans.subtitle": "從動作總覽挑選動作，排出一天或一週的課表，訓練時讓教練幫你看動作。",
  "plans.new": "新增菜單",
  "plans.empty": "還沒有任何菜單。可以先從下面的範本開始，或自己排一份。",
  "plans.loadFailed": "無法載入你的菜單。",
  "plans.retry": "重試",
  "plans.progress": "已完成 {done} / {total}",
  "plans.daysCount": "{n} 天",
  "plans.dayCountOne": "1 天",
  "plans.notStarted": "尚未開始",
  "plans.startedOn": "{date} 開始",
  "plans.finished": "已完成",
  "plans.onDay": "進行到第 {n} 天",
  "plans.open": "開啟",
  "plans.templatesTitle": "從範本開始",
  "plans.templatesSubtitle": "範本會複製一份給你，之後想怎麼改都可以。",
  "plans.useTemplate": "直接使用",
  "plans.templateItems": "{days} 天、共 {n} 個動作",
  "plans.templateItemsOneDay": "一天、共 {n} 個動作",

  // 建立菜單
  "plans.createTitle": "新增訓練菜單",
  "plans.nameLabel": "菜單名稱",
  "plans.namePlaceholder": "例如：上肢訓練週",
  "plans.notesLabel": "備註（選填）",
  "plans.notesPlaceholder": "想記下來的事情，例如這份菜單的目標",
  "plans.blank": "從空白開始",
  "plans.create": "建立",
  "plans.cancel": "取消",
  "plans.creating": "建立中…",

  // 菜單內容
  "plans.back": "所有菜單",
  "plans.notFound": "這份菜單已經不存在了。",
  "plans.start": "開始這份菜單",
  "plans.restart": "重新開始",
  "plans.starting": "開始中…",
  "plans.restartTitle": "要重新開始這份菜單嗎？",
  "plans.restartBody":
    "所有動作會恢復成未完成，並解除與已錄影分析的連結。分析紀錄本身仍然保留在「我的紀錄」裡。",
  "plans.deletePlan": "刪除菜單",
  "plans.deletePlanTitle": "要刪除這份菜單嗎？",
  "plans.deletePlanBody": "菜單與其中所有動作都會被移除，且無法復原。",
  "plans.delete": "刪除",
  "plans.rename": "重新命名",
  "plans.save": "儲存",
  "plans.day": "第 {n} 天",
  "plans.rest": "休息日",
  "plans.restRange": "第 {from}–{to} 天 · 休息日",
  // 一週七天的日期列，加上一天的內容
  "plans.weekLabel": "這份菜單的每一天",
  "plans.restShort": "休息",
  "plans.todayMarker": "今天",
  "plans.dayDone": "全部完成",
  "plans.exerciseCount": "{n} 個動作",
  "plans.exerciseCountOne": "1 個動作",
  "plans.restEmptyBody": "這天還沒有安排。加入一個動作，就會變成訓練日。",
  "plans.addExercise": "加入動作",
  "plans.setsReps": "{sets} 組 × {reps} 下",
  "plans.setsLabel": "組數",
  "plans.repsLabel": "次數",
  "plans.movementLabel": "動作",
  "plans.dayLabel": "第幾天",
  "plans.add": "加入",
  "plans.adding": "加入中…",
  "plans.removeItem": "移除{movement}",
  "plans.markDone": "把{movement}標記為完成",
  "plans.markUndone": "把{movement}標記為未完成",
  "plans.analyze": "錄影並分析",
  "plans.viewReport": "看報告",
  "plans.analyzeShort": "分析",
  "plans.viewReportShort": "報告",
  "plans.analysedNote": "已分析",
  "plans.tickOnly": "此動作目前還不能做影片分析，請自行打勾。",
  "plans.tickOnlyLabel": "無分析",
  "plans.itemFailed": "這項變更沒有儲存成功。",

  // 內建範本
  "plans.template.full_body_starter.name": "全身入門",
  "plans.template.full_body_starter.desc": "一週三次、練到全身的課表，適合當作第一份菜單。",
  "plans.template.upper_body.name": "上肢強化",
  "plans.template.upper_body.desc": "一推一拉兩次訓練，練胸、背與肩膀。",
  "plans.template.lower_body.name": "下肢強化",
  "plans.template.lower_body.desc": "以深蹲與髖屈伸為主的兩次腿部訓練。",
  "plans.template.mobility.name": "活動度與復健",
  "plans.template.mobility.desc": "低負荷的肩、髖訓練，一週三次、每次都不長。",
  "plans.template.quick_core.name": "快速核心",
  "plans.template.quick_core.desc": "一次 15 分鐘的核心訓練，可以插進任何一週。",

  // 復健菜單範本（WP4）：`category: "rehab"`，GET /api/plans/templates 排在最前面，在治療師的
  // 範本選單和患者自己的菜單頁都會歸在「復健菜單」底下。
  "plans.template.knee_rehab.name": "膝關節復健",
  "plans.template.knee_rehab.desc": "低負荷的膝、髖肌力訓練，每週三次短時段。",
  "plans.template.shoulder_rehab.name": "肩關節復健",
  "plans.template.shoulder_rehab.desc": "肩胛控制與肩關節活動度，每週三次短時段。",
  "plans.template.low_back_core.name": "下背與核心",
  "plans.template.low_back_core.desc": "軀幹控制與輕量髖關節鉸鏈，每週三次短時段。",

  // 從菜單進入分析工作區時的提示列
  "plans.studioBanner": "來自「{plan}」· 第 {day} 天",
  "plans.studioLinked": "已在菜單中打勾。",
  "plans.studioBackToPlan": "回到菜單",
  // WP4：從治療師指派的菜單開啟分析結果時，底部固定顯示的安全提示——自己建立的菜單不顯示。
  "plans.studioRehabDisclaimer":
    "此分析為動作輔助回饋，不構成醫療診斷；若有疼痛或不適，請暫停並聯絡你的治療師。",

  // 照護回饋迴圈（WP2）：患者端徽章、紅旗橫幅、單項回報按鈕
  "plans.assignedByTherapist": "治療師指派",
  "plans.checkin": "回報今天狀況",
  "plans.redflag.title": "你上次回報的狀況需要留意。",
  "plans.redflag.body": "請先暫停訓練並聯絡你的治療師，再繼續訓練。",

  // Lumen 排菜單的對話介面（建立頁與菜單詳情共用）
  "plans.coach.role": "幫你排課表、也幫你改",
  "plans.coach.placeholder": "跟 Lumen 說你想怎麼練…",
  "plans.coach.inputLabel": "傳訊息給 Lumen",
  "plans.coach.signIn": "登入後就可以請 Lumen 幫你排菜單。",

  // 建立菜單頁（/plans/new）
  "plans.builder.title": "和 Lumen 一起規劃",
  "plans.builder.subtitle": "說說你想練什麼，Lumen 會先排一份出來，每個動作之後都還能自己改。",
  "plans.builder.previewTitle": "菜單預覽",
  "plans.builder.empty": "告訴我你的目標，菜單會出現在這裡。",
  "plans.builder.openPlan": "打開菜單",
  "plans.builder.showPreview": "預覽菜單",
  "plans.builder.hidePreview": "關閉預覽",
  "plans.builder.greeting":
    "嗨，我是 Lumen。你想練什麼目標？一週大概能練幾天？有沒有想避開的部位或動作？",
  "plans.builder.chipFullBody": "一週三天全身",
  "plans.builder.chipUpper": "上半身為主",
  "plans.builder.chipRehab": "復健 / 低負荷",

  // 菜單列表：兩種建立方式，以及進行中的「接續」卡片
  "plans.planWithLumen": "和 Lumen 一起規劃",
  "plans.buildMyself": "自己建立",
  "plans.mineTitle": "我的菜單",
  "plans.continueTitle": "接著上次繼續",
  "plans.dayOf": "第 {n} 天 / 共 {total} 天",
  "plans.todayExercises": "今天的動作",
  "plans.emptyTitle": "還沒有排任何訓練",
  "plans.emptyCta": "讓 Lumen 幫你排",
  "plans.customiseWithLumen": "請 Lumen 客製",

  // 菜單詳情：Lumen 面板
  "plans.coach.open": "找 Lumen 調整",
  "plans.coach.close": "關閉 Lumen",
  "plans.coach.chipFourDays": "改成一週四天",
  "plans.coach.chipFewerSets": "減少組數",
  "plans.coach.chipSwap": "換掉一個動作",
  "plans.coach.chipCore": "加一點核心",

  // 從動作頁加入菜單
  "plans.addTo": "加入菜單",
  "plans.addToPlan": "選擇菜單",
  "plans.addToDay": "加到第幾天",
  "plans.addToEmpty": "你還沒有任何菜單。",
  "plans.addToCreate": "請 Lumen 幫你排一份",
  "plans.addedTo": "已加入「{plan}」· 第 {n} 天",
  "plans.addFailed": "沒辦法加入這個動作。",

  // 分析工作區提示列：這份菜單接下來要練什麼
  "plans.studioNext": "下一個：{movement} · 第 {day} 天",
  "plans.studioPlanDone": "這份菜單完成了。",

  // 這份菜單練到哪些部位。
  "plans.muscles.title": "這份菜單練到的部位",
  "plans.muscles.trains": "訓練",
  "plans.muscles.gaps": "這週還沒練到：{muscles}",
  "plans.muscles.balanced": "這週各大肌群都有練到。",
  "plans.muscles.more": "+{n}",

  // Settings popup
  "settings.title": "設定",
  "settings.nav": "設定分類",
  "settings.close": "關閉設定",
  "settings.search": "搜尋",
  "settings.searchEmpty": "找不到符合的設定。",
  "settings.groupSettings": "設定",
  "settings.groupCustomize": "自訂",
  "settings.general": "一般",
  "settings.preferences": "偏好設定",
  "settings.account": "帳號",
  "settings.avatar": "頭像",
  "settings.language": "語言",
  "settings.profile": "個人資料",
  "settings.name": "名稱",
  "settings.email": "電子郵件",
  "settings.provider": "登入方式",
  "settings.provider.google": "Google",
  "settings.provider.line": "LINE",
  "settings.provider.email": "電子郵件與密碼",
  "settings.model": "教練模型",
  "settings.modelDesc": "選擇回答你追問的 LLM 模型，套用於之後的新訊息。",
  "settings.modelDefault": "預設",
  "settings.modelLoading": "載入模型中…",
  "settings.storage": "儲存空間",
  "settings.storageUsage": "已使用 {used}，共 {quota}",
  "settings.storageFree": "剩餘 {free}",
  "settings.storageFull": "儲存空間已用完，請先清除已存分析再上傳新影片。",
  "settings.storageLoading": "正在讀取儲存空間…",
  "settings.storageError": "無法讀取儲存空間用量。",
  "settings.clearTitle": "清除已存分析",
  "settings.clearDesc": "永久刪除你所有已存的分析，此操作無法復原。",
  "settings.clearCta": "全部清除",
  "settings.clearConfirm": "是的，全部刪除",
  "settings.clearCancel": "取消",
  "settings.clearing": "清除中…",
  "settings.clearedNone": "沒有可清除的已存分析。",
  "settings.clearedOne": "已刪除 1 筆已存分析。",
  "settings.clearedMany": "已刪除 {count} 筆已存分析。",
  "settings.clearError": "無法清除你的分析，請再試一次。",
  "settings.deleteAccount": "刪除帳號",
  "settings.deleteAccountDesc": "目前無法在此移除登入帳號本身，如需刪除帳號請聯絡客服。",

  // 我的治療師（WP2 照護回饋迴圈）—— 用邀請碼連結治療師，並管理已連結的對象
  "settings.therapist": "我的治療師",
  "settings.therapist.privacy":
    "連結後，治療師可以看到你的訓練菜單、分析結果與狀況回報，看不到你的影片與教練對話；你可以隨時解除連結。",
  "settings.therapist.codeLabel": "邀請碼",
  "settings.therapist.codePlaceholder": "輸入治療師提供的邀請碼",
  "settings.therapist.link": "連結",
  "settings.therapist.linking": "連結中…",
  "settings.therapist.linked": "連結成功。",
  "settings.therapist.invalidCode": "邀請碼無效或已過期。",
  "settings.therapist.ownCode": "不能使用自己的邀請碼。",
  "settings.therapist.genericError": "沒辦法完成連結，請再試一次。",
  "settings.therapist.listTitle": "已連結的治療師",
  "settings.therapist.empty": "尚未連結任何治療師。",
  "settings.therapist.fallbackName": "治療師",
  "settings.therapist.linkedOn": "{date} 連結",
  "settings.therapist.unlink": "解除連結",
  "settings.therapist.unlinking": "解除連結中…",
  "settings.therapist.unlinkTitle": "要解除連結這位治療師嗎？",
  "settings.therapist.unlinkBody": "對方將不再能看到你的訓練菜單、分析結果與狀況回報。",
  "settings.therapist.unlinkError": "沒辦法解除連結，請再試一次。",

  // 回報對話框（WP2 照護回饋迴圈）—— 疼痛 NRS／RPE／備註，在打勾一項訓練後提示
  "checkin.title": "回報今天狀況",
  "checkin.movementIntro": "今天做「{movement}」感覺如何？",
  "checkin.painLabel": "疼痛程度（0–10）",
  "checkin.painAnchorNone": "0 = 不痛",
  "checkin.painAnchorWorst": "10 = 最痛",
  "checkin.painRequired": "送出前請先評估疼痛程度。",
  "checkin.rpeLabel": "自覺費力程度（RPE，選填）",
  "checkin.noteLabel": "備註（選填）",
  "checkin.notePlaceholder": "任何想讓治療師知道的事",
  "checkin.disclaimer": "此回報僅供你與治療師追蹤狀況，不是醫療診斷。",
  "checkin.skip": "略過",
  "checkin.submit": "送出",
  "checkin.submitting": "送出中…",
  "checkin.error": "沒辦法送出這次回報，請再試一次。",
  "checkin.flaggedTitle": "這次回報的狀況需要留意。",
  "checkin.flaggedBody": "請先暫停訓練並聯絡你的治療師。",
  "checkin.close": "關閉",
  "checkin.reason.pain_high": "疼痛分數偏高",
  "checkin.reason.pain_rise": "疼痛比上次明顯增加",
  "checkin.reason.form_drop": "動作分數明顯下降",

  // History page (我的紀錄)
  "history.title": "我的紀錄",
  "history.subtitle": "{email} 的已存分析。",
  "history.subtitleAnon": "你的已存分析。",
  "history.newAnalysis": "新分析",
  "history.empty": "還沒有已存的分析。",
  "history.emptyHint": "登入後完成的分析，都會出現在這裡。",
  "history.startCta": "開始分析",
  "history.errorTitle": "無法載入你的紀錄",
  "history.retry": "重試",
  "history.rowTitle": "{view} {movement}",
  "history.clean": "標準動作",
  "history.faultOne": "1 個錯誤",
  "history.faultMany": "{count} 個錯誤",
  "history.deleteAria": "刪除這筆紀錄",
  "history.deleteCta": "刪除",
  "history.deleteTitle": "刪除這筆紀錄？",
  "history.deleteDesc": "此操作無法復原。",
  "history.deleteConfirm": "刪除",
  "history.deleteCancel": "取消",
  "history.deleting": "刪除中…",
  "history.deleteError": "無法刪除這筆紀錄，請再試一次。",
  "history.uploadCta": "上傳影片",
  "history.statTotal": "總分析次數",
  "history.statCleanRate": "動作正確率",
  "history.statTopMovement": "最常訓練動作",
  "history.statLatest": "最近分析",
  "history.statTimes": "共 {count} 次分析",
  "history.statNone": "—",
  "history.statsScope": "下方比率取自最近 {loaded} 次分析（共 {total} 次）。",
  "history.searchPlaceholder": "搜尋動作",
  "history.filterMovement": "動作類型",
  "history.filterStatus": "分析結果",
  "history.filterRange": "時間範圍",
  "history.filterAllMovements": "全部動作",
  "history.filterAllResults": "全部結果",
  "history.filterToggle": "篩選",
  "history.filterToggleActive": "篩選（已套用 {count} 項）",
  "history.filterClean": "動作正確",
  "history.filterFaults": "需要調整",
  "history.rangeAll": "全部時間",
  "history.rangeToday": "今天",
  "history.range7": "近 7 天",
  "history.range30": "近 30 天",
  "history.clearFilters": "清除篩選",
  "history.noMatch": "沒有符合篩選的紀錄。",
  "history.today": "今天",
  "history.yesterday": "昨天",

  // 治療師主控台（WP3——與下方後台管理相同的角色授權方式）
  "clinic.nav": "個案管理",
  "clinic.title": "個案管理",
  "clinic.loading": "確認你的存取權限中…",
  "clinic.error": "無法確認你的治療師權限，請再試一次。",
  "clinic.retry": "重試",
  "clinic.denied": "你沒有存取個案管理的權限。",
  "clinic.patientsTitle": "個案管理",
  "clinic.patientsSubtitle": "所有已連結的個案，需要留意的排在最前面。",
  "clinic.invitePatient": "邀請個案",
  "clinic.loadFailed": "載入失敗，請再試一次。",
  "clinic.emptyTitle": "目前沒有個案",
  "clinic.emptyBody": "用邀請碼邀請個案，個案接受後就會出現在這裡。",
  "clinic.unnamed": "未命名個案",
  "clinic.never": "—",
  "clinic.colPatient": "個案",
  "clinic.colLastCheckin": "最近回報",
  "clinic.colAdherence": "7 天配合度",
  "clinic.colFlags": "未處理紅旗",
  "clinic.colAssign": "指派",
  "clinic.flagCount": "{n} 個紅旗",
  "clinic.inactiveBadge": "7 天未回報",
  "clinic.disclaimer":
    "本系統為運動輔助與健康促進工具，不提供醫療診斷；紅旗為規則式提醒，請依你的專業判斷處理。",
  "clinic.assignPlan": "指派菜單",
  "clinic.pickTemplate": "選擇菜單範本",
  "clinic.loadingTemplates": "載入範本中…",
  "clinic.noTemplates": "目前沒有可用的範本。",
  "clinic.rehabTemplates": "復健菜單",
  "clinic.fitnessTemplates": "一般訓練",
  "clinic.assignTitle": "指派給 {name}",
  "clinic.backToPatients": "← 返回個案列表",
  "clinic.inviteTitle": "邀請個案",
  "clinic.inviteInstructions": "請個案至「{settings}」→「{therapist}」輸入這組代碼。",
  "clinic.generateCode": "產生邀請碼",
  "clinic.generating": "產生中…",
  "clinic.newCodeLabel": "新邀請碼",
  "clinic.copyCode": "複製代碼",
  "clinic.copied": "已複製",
  "clinic.expiresOn": "到期日 {date}",
  "clinic.pendingInvitesTitle": "待接受的邀請",
  "clinic.loadingInvites": "載入邀請中…",
  "clinic.noPendingInvites": "目前沒有待接受的邀請。",
  "clinic.revoke": "撤回",
  "clinic.loadingPatient": "載入中…",
  "clinic.patientNotFound": "這位個案尚未與你連結。",
  "clinic.plansTitle": "已指派菜單",
  "clinic.noPlans": "尚未指派任何菜單。",
  "clinic.trendTitle": "動作分數與疼痛趨勢",
  "clinic.checkinsTitle": "回報紀錄",
  "clinic.noCheckins": "尚無回報紀錄。",
  "clinic.acknowledge": "已處理",
  "clinic.acknowledgedOn": "已於 {date} 處理",
  "clinic.viewAnalysis": "看分析",
  "clinic.unlink": "解除連結",
  "clinic.unlinkConfirmTitle": "確定要解除與這位個案的連結嗎？",
  "clinic.unlinkConfirmBody": "解除後你將無法查看他的菜單與回報，除非對方重新邀請你。",
  "clinic.trendEmpty": "回報次數還太少，暫時無法畫出趨勢。",
  "clinic.formScoreAxis": "動作分數（0–100）",
  "clinic.painAxis": "疼痛程度（0–10）",
  "clinic.formChartLabel": "近 30 天動作分數趨勢",
  "clinic.painChartLabel": "近 30 天疼痛趨勢",
  "clinic.trendTableCaption": "各次回報的動作分數與疼痛程度",
  "clinic.colDate": "日期",
  "clinic.colFlagged": "是否紅旗",
  "clinic.flaggedYes": "紅旗",
  "clinic.flaggedNo": "無",

  // 後台管理面板（P1 空殼——依角色授權；其餘分頁於後續階段推出）
  "admin.nav": "後台管理",
  "admin.title": "後台管理",
  "admin.subtitle": "管理使用者、LLM 設定與分析管線參數。更多功能即將推出。",
  "admin.denied": "你沒有存取後台管理面板的權限。",
  "admin.loading": "確認你的存取權限中…",
  "admin.error": "無法確認你的後台權限，請再試一次。",
  "admin.retry": "重試",

  // 後台管理獨立主控台外框（導覽＋分頁標題）
  "admin.console.title": "後台管理主控台",
  "admin.nav.overview": "總覽",
  "admin.nav.users": "使用者",
  "admin.nav.line": "LINE",
  "admin.nav.settingsLlm": "LLM 對話",
  "admin.nav.settingsRag": "RAG / KG",
  "admin.nav.settingsAnalyze": "分析管線",
  "admin.nav.backToApp": "返回 app",

  // 後台管理專用登入（僅電子郵件 + 密碼，無 OAuth）
  "adminLogin.title": "後台管理主控台",
  "adminLogin.subtitle": "請以你的管理員帳號登入以繼續。",
  "adminLogin.submit": "登入",
  "adminLogin.submitting": "登入中…",
  "adminLogin.error": "無法登入，請確認電子郵件與密碼。",
  "adminLogin.switchAccount": "以其他帳號登入",
  "adminLogin.notConfigured": "此伺服器尚未設定登入功能。",

  // 後台管理 P2 — 執行階段設定
  "admin.settings.loading": "載入設定中…",
  "admin.settings.loadError": "無法載入目前的設定。",
  "admin.settings.save": "儲存變更",
  "admin.settings.saving": "儲存中…",
  "admin.settings.saved": "設定已儲存。",
  "admin.settings.saveError": "無法儲存設定。",
  "admin.settings.defaultLabel": "預設值：{value}",
  "admin.settings.llm": "LLM 對話設定",
  "admin.settings.llmDesc": "調整對話式教練的模型清單與請求行為。",
  "admin.settings.models": "可選模型",
  "admin.settings.modelsHint": "每行一個 id 或以逗號分隔，第一個為預設值。",
  "admin.settings.followupModel": "追問模型",
  "admin.settings.baseUrl": "供應商 Base URL",
  "admin.settings.temperature": "Temperature",
  "admin.settings.temperatureHint": "留白則不送出（0–2）。",
  "admin.settings.chatTimeout": "回覆逾時（秒）",
  "admin.settings.followupTimeout": "追問逾時（秒）",
  "admin.settings.ragkg": "RAG / KG",
  "admin.settings.ragkgDesc": "檢索預設廣度（端點 query 參數仍可覆寫）。",
  "admin.settings.ragTopK": "RAG top-k",
  "admin.settings.kgHops": "KG 跳數",
  "admin.settings.kgSeeds": "KG 種子節點數",
  "admin.settings.analyze": "分析管線",
  "admin.settings.analyzeDesc": "上傳限制與並發數。",
  "admin.settings.uploadFormats": "允許的上傳格式",
  "admin.settings.uploadFormatsHint": "以逗號分隔的 .ext 值。",
  "admin.settings.maxUploadBytes": "單檔上傳上限（位元組）",
  "admin.settings.userStorageQuotaBytes": "每位使用者的儲存配額（位元組）",
  "admin.settings.maxConcurrent": "最大同時分析數",
  "admin.settings.restartRequired": "需重啟才生效",
  "admin.settings.maxConcurrentReadonly": "唯讀：透過 XCOACH_MAX_CONCURRENT_ANALYSES 環境變數設定，需重啟才能變更。",
  "admin.settings.invalidNumber": "請為每個欄位輸入有效的數字。",
  "admin.settings.modelAvailability": "模型可用性",
  "admin.settings.modelAvailabilityDesc": "每個已設定模型對照供應商目錄的即時狀態。",
  "admin.settings.modelCheckNow": "立即檢查",
  "admin.settings.modelChecking": "檢查中…",
  "admin.settings.modelLoadError": "無法載入模型可用性。",
  "admin.settings.modelCatalogOk": "目錄已載入：{count} 個模型（檢查於 {when}）",
  "admin.settings.modelCatalogError": "無法載入供應商目錄：{error}",
  "admin.settings.modelCatalogUnknown": "目錄狀態未知（尚未檢查）。",
  "admin.settings.modelRoleDefault": "預設",
  "admin.settings.modelRoleOption": "備選",
  "admin.settings.modelRoleFollowup": "追問",
  "admin.settings.modelStatusAvailable": "可用",
  "admin.settings.modelStatusNotListed": "未列於目錄",
  "admin.settings.modelStatusUnavailable": "不可用",
  "admin.settings.modelStatusUnknown": "未知",
  "admin.settings.modelExpires": "將於 {date} 停用",
  "admin.settings.modelDefaultFallback": "已設定的預設模型「{configured}」目前不可用——系統目前改用「{effective}」。",
  "admin.settings.modelFollowupFallback": "已設定的追問模型「{configured}」目前不可用——系統目前改用「{effective}」。",

  // 後台管理 P3 — 系統狀態總覽
  "admin.overview.title": "系統總覽",
  "admin.overview.desc": "部署的即時健康狀態與使用量。",
  "admin.overview.loadError": "無法載入系統總覽。",
  "admin.overview.auth": "身分驗證",
  "admin.overview.chat": "LLM 對話",
  "admin.overview.configured": "已設定",
  "admin.overview.notConfigured": "未設定",
  "admin.overview.stores": "資料儲存",
  "admin.overview.storesReady": "{ready}/{total} 就緒",
  "admin.overview.totalUsers": "使用者總數",
  "admin.overview.totalAnalyses": "分析總數",
  "admin.line.title": "LINE",
  "admin.line.desc": "LINE 整合狀態:連線、推播額度、Webhook 健康度與訊息發送統計。",
  "admin.line.loadError": "無法載入 LINE 狀態。",
  "admin.line.loginBridge": "LINE 登入橋接",
  "admin.line.bot": "LINE Bot",
  "admin.line.pushUsed": "本月推播已用",
  "admin.line.remaining": "剩餘免費額度",
  "admin.line.unreachable": "無法取得 LINE 額度。",
  "admin.line.noCapNote":
    "未在 LINE Official Account Manager 設定每月上限,無法計算剩餘。請在該後台設定每月訊息上限,即可追蹤免費額度。",
  "admin.line.oaName": "官方帳號",
  "admin.line.chatModeWarn": "聊天模式 — webhook 不會收到訊息事件",
  "admin.line.webhook": "Webhook",
  "admin.line.webhookActive": "運作中",
  "admin.line.webhookInactive": "未啟用",
  "admin.line.webhookTest": "測試 webhook",
  "admin.line.webhookTesting": "測試中…",
  "admin.line.webhookReachable": "連得到（{code}）",
  "admin.line.webhookFailed": "失敗（{code}：{reason}）",
  "admin.line.webhookTestError": "無法連到 LINE。",
  "admin.line.webhookTestUnauthorized": "LINE 不接受這組 access token，請確認或重新發行。",
  "admin.line.webhookTestRateLimited": "測試被 LINE 限流，請稍候再試。",
  "admin.line.webhookTestNoEndpoint": "這個 channel 還沒設定 webhook 網址。",
  "admin.line.webhookTestNotConfigured": "這台伺服器沒有設定 LINE Messaging。",
  "admin.line.botInfoUnavailable": "無法讀取官方帳號資訊。",
  "admin.line.webhookUnavailable": "無法讀取 webhook 設定 — 執行測試可以看出原因。",
  "admin.line.deliveryUnavailable": "無法讀取昨日發送統計。",
  "admin.line.replyYesterday": "昨日回覆",
  "admin.line.pushYesterday": "昨日推播",
  "admin.line.deliveryUnready": "資料尚未就緒",
  "admin.line.deliveryDate": "統計日期 {date}",
  "admin.line.stateEnabled": "已啟用",
  "admin.line.statePartial": "部分設定",
  "admin.line.stateDisabled": "尚未接上",
  "admin.line.loginBridgeDesc": "讓使用者可以用 LINE 帳號登入網站。",
  "admin.line.botDesc": "接收使用者訊息、發送推播通知。",
  "admin.line.quotaFree": "免費額度：每月 {limit} 則",
  "admin.line.quotaNoCap": "未設定每月上限",
  "admin.line.webhookUrl": "Webhook 網址",
  "admin.line.webhookUrlNote": "LINE 事件（訊息、加入好友、封鎖）送達的位址。",
  "admin.line.webhookStatus": "狀態",
  "admin.line.webhookTestNote": "請 LINE 送一個測試事件到這個 channel 的 webhook 網址。",
  "admin.line.webhookTestResult": "Webhook 測試結果",
  "admin.line.copy": "複製 webhook 網址",
  "admin.line.copied": "已複製",
  "admin.line.copyFailed": "無法複製，請手動選取網址複製。",
  "admin.line.oaManager": "前往 LINE 官方帳號管理後台",
  "admin.line.deliveryTitle": "訊息發送量",

  // 後台管理 P3 — 使用者監看
  "admin.users.title": "使用者",
  "admin.users.desc": "唯讀活動總覽。可逐一指派或取消管理員、治療師與 3D 檢視權限。",
  "admin.users.loading": "載入使用者中…",
  "admin.users.loadError": "無法載入使用者清單。",
  "admin.users.empty": "尚無使用者。",
  "admin.users.email": "電子郵件",
  "admin.users.created": "註冊時間",
  "admin.users.lastSignIn": "最後登入",
  "admin.users.analyses": "分析數",
  "admin.users.conversations": "對話數",
  "admin.users.role": "角色",
  "admin.users.makeAdmin": "設為管理員",
  "admin.users.revokeAdmin": "取消管理員",
  "admin.users.makeClinician": "設為治療師",
  "admin.users.revokeClinician": "取消治療師",
  "admin.users.enable3d": "啟用 3D 檢視",
  "admin.users.disable3d": "停用 3D 檢視",
  "admin.users.you": "你",
  "admin.users.never": "從未",
  "admin.users.updateError": "無法更新這位使用者的角色。",

  // 體感對招遊戲
  "nav.play": "體感遊戲",
  "game.title": "體感對招",
  "game.badge": "即時 · MediaPipe",
  "game.heading": "擺出動作，跟時間賽跑。",
  "game.sub":
    "鏡頭即時讀取你的身體，使用與 X-Coach 深蹲分析相同的姿態引擎。模仿每個目標動作即可得分——關節角度越接近，分數越高。",
  "game.how1": "往後站，讓全身入鏡。",
  "game.how2": "模仿上方顯示的目標動作並穩定維持。",
  "game.how3": "連續命中不失誤，累積連擊倍率。",
  "game.startBtn": "開啟鏡頭並開始",
  "game.starting": "啟動鏡頭中…",
  "game.cameraNote": "{s} 秒一回合 · 全程在裝置端運算，不會上傳。",
  "game.error": "無法啟動鏡頭，請允許鏡頭權限後再試一次。",
  "game.posesTitle": "動作牌組",
  "game.pose.tPose": "大字",
  "game.pose.cactus": "仙人掌",
  "game.pose.cheer": "歡呼",
  "game.pose.flex": "健美",
  "game.pose.stand": "立正",
  "game.pose.squat": "深蹲維持",
  "game.hud.score": "分數",
  "game.hud.strike": "擺出這個",
  "game.hud.time": "時間",
  "game.hud.combo": "{n} 連擊",
  "game.hud.holding": "維持住…",
  "game.hud.matchPrompt": "模仿動作",
  "game.grade.perfect": "完美！",
  "game.grade.great": "很棒！",
  "game.grade.good": "不錯",
  "game.grade.miss": "失誤",
  "game.board.title": "本地排行榜",
  "game.board.empty": "還沒有紀錄——來當第一名吧！",
  "game.board.you": "你",
  "game.over.title": "回合結束",
  "game.over.poses": "個動作",
  "game.over.combo": "最高連擊",
  "game.over.nameLabel": "把名字加入排行榜",
  "game.over.namePlaceholder": "你的名字",
  "game.over.save": "儲存",
  "game.over.anon": "匿名玩家",
  "game.over.ranked": "你在本地排行榜排名第 {rank}！",
  "game.over.notRanked": "已儲存——繼續練習擠進前十名。",
  "game.over.replay": "再玩一次",

  // 67（小遊戲）— 「six seven」迷因手勢計數
  "nav.six": "67",
  "six.title": "67",
  "six.badge": "迷因 · 一台鏡頭",
  "six.heading": "你能做出幾次 67？",
  "six.sub":
    "把「6-7」抖手動作變成計數遊戲。雙手往前伸，一上一下輪流擺動——six… seven…——盡量累積次數。用的正是 x-coach 分析姿態的同一套 MediaPipe 追蹤，對準了這個迷因。",
  "six.how1": "站遠一點，讓雙手與肩膀都進到畫面。",
  "six.how2": "先舉一隻手，再換另一隻——每次交替算一個 67。",
  "six.how3": "保持節奏就能累積連擊。限時 {s} 秒。",
  "six.leftHand": "左手在上",
  "six.rightHand": "右手在上",
  "six.startBtn": "開啟鏡頭開始",
  "six.starting": "啟動鏡頭中…",
  "six.cameraNote": "全程裝置端運算。{s} 秒衝刺。",
  "six.error": "無法啟動鏡頭。",

  // 回合中 HUD
  "six.hud.time": "時間",
  "six.hud.label": "六七次數",
  "six.hud.combo": "{n}× 節奏",

  // 結算畫面
  "six.over.title": "時間到！你完成了",
  "six.over.combo": "最佳節奏連擊：{n}",
  "six.over.nameLabel": "把名字加進排行榜",
  "six.over.namePlaceholder": "你的名字",
  "six.over.save": "儲存",
  "six.over.anon": "匿名",
  "six.over.ranked": "你在本地排行榜第 {rank} 名！",
  "six.over.notRanked": "已儲存——繼續抖手擠進前 10 名。",
  "six.over.replay": "再玩一次",

  // 排行榜
  "six.board.title": "67 排行榜",
  "six.board.empty": "還沒有紀錄——搶第一個吧！",
  "six.board.you": "你",
  "six.board.count": "{n} × 67",

  // 水果忍者（小遊戲）
  "nav.ninja": "水果忍者",
  "ninja.title": "水果忍者",
  "ninja.badge": "切水果 · MediaPipe",
  "ninja.heading": "你的雙手就是刀。",
  "ninja.sub":
    "水果往上飛，用你的雙手把它切開。MediaPipe 即時追蹤雙手手腕——與 x-coach 深蹲分析同一套姿態引擎——把每一次揮動變成一把刀。",
  "ninja.how1": "站遠一點，讓雙手與肩膀都進到畫面。",
  "ninja.how2": "揮手劃過飛來的水果就能切開，要夠快才切得動。",
  "ninja.how3": "閃避 💣，別漏接 {lives} 顆水果——連續切開累積連擊。",
  "ninja.startBtn": "開啟鏡頭開切",
  "ninja.starting": "啟動鏡頭中…",
  "ninja.cameraNote": "全程裝置端運算。雙手一起玩最過癮。",
  "ninja.deckTitle": "會出現的東西",
  "ninja.error": "無法啟動鏡頭。",

  // 回合中 HUD
  "ninja.hud.score": "分數",
  "ninja.hud.lives": "生命",
  "ninja.hud.combo": "{n} 連擊！",
  "ninja.hud.boom": "💥 爆炸",
  "ninja.hud.missed": "漏接水果！",
  "ninja.hud.mute": "關閉音效",
  "ninja.hud.unmute": "開啟音效",
  "ninja.hud.slice": "揮手切開",

  // 結算畫面
  "ninja.over.title": "回合結束",
  "ninja.over.bombed": "你切到炸彈了！",
  "ninja.over.combo": "最高連擊：{n}",
  "ninja.over.nameLabel": "把名字加進排行榜",
  "ninja.over.namePlaceholder": "你的名字",
  "ninja.over.save": "儲存",
  "ninja.over.anon": "匿名",
  "ninja.over.ranked": "你在本地排行榜第 {rank} 名！",
  "ninja.over.notRanked": "已儲存——繼續切擠進前 10 名。",
  "ninja.over.replay": "再玩一次",

  // 排行榜
  "ninja.board.title": "切水果排行榜",
  "ninja.board.empty": "還沒有紀錄——搶第一個吧！",
  "ninja.board.you": "你",

  // NLF「3D 檢視」面板
  "nlf.title": "3D 檢視",
  "nlf.loading": "3D 檢視載入中…",
  "nlf.get": "取得 3D 檢視",
  "nlf.privacy": "影片會傳送到研究團隊的處理電腦，處理完成後即刪除該電腦上的副本。",
  "nlf.queued": "正在等待處理用電腦",
  "nlf.workerOffline": "處理用電腦目前離線——電腦重新上線後才會開始處理。",
  "nlf.claimed": "處理中…",
  "nlf.failedGeneric": "3D 渲染失敗。",
  "nlf.tryAgain": "重試",
  "nlf.refresh": "重新整理",
  "nlf.apiError": "無法連線到 3D 檢視服務（{detail}）。",
  "nlf.sideView": "側面",
  "nlf.frontView": "正面",
  "nlf.viewerAlt": "3D 旋轉檢視——可拖曳，或按左右方向鍵旋轉",
  "nlf.caption": "圖中兩條淡線分別標示髖關節與膝關節中心的高度。",
  "nlf.keyframe.repBottom": "第 {n} 次 · 最低點",
  "nlf.keyframe.repBottomUnknown": "最低點",
  "nlf.keyframe.faultPeak": "{fault} · 高峰時刻",
  "nlf.keyframe.faultUnknown": "錯誤高峰時刻",
};

// Exported so the suite can enforce key-set PARITY between the locales. Both dicts are typed
// `Record<string, string>`, so TypeScript cannot catch a key added to one locale and forgotten in
// the other: `t()` falls back to returning the raw key, and the zh UI silently renders
// "metric.notMeasured" as literal text. That failure is invisible in review and in every
// English-locale test — see `lib.i18n.test.ts`.
export const DICTS: Record<Lang, Dict> = { en, "zh-Hant": zhHant };

export const LANGS: { value: Lang; short: string }[] = [
  { value: "en", short: "EN" },
  { value: "zh-Hant", short: "中" },
];

export function getStoredLang(): Lang {
  const l = (typeof localStorage !== "undefined" && localStorage.getItem(STORAGE_KEY)) as Lang | null;
  if (l === "en" || l === "zh-Hant") return l;
  // First visit: honour the browser preference (any Chinese locale -> Traditional Chinese).
  if (typeof navigator !== "undefined" && /^zh/i.test(navigator.language)) return "zh-Hant";
  return "en";
}

export type TFunc = (key: string, vars?: Record<string, string | number>) => string;

interface I18nValue {
  lang: Lang;
  setLang: (l: Lang) => void;
  t: TFunc;
}

const I18nContext = createContext<I18nValue | null>(null);

export function I18nProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<Lang>(getStoredLang);

  useEffect(() => {
    document.documentElement.lang = HTML_LANG[lang];
  }, [lang]);

  const setLang = (l: Lang) => {
    localStorage.setItem(STORAGE_KEY, l);
    setLangState(l);
  };

  const t: TFunc = (key, vars) => {
    let s = DICTS[lang][key] ?? en[key] ?? key;
    if (vars) {
      for (const [k, v] of Object.entries(vars)) {
        s = s.replace(new RegExp(`\\{${k}\\}`, "g"), String(v));
      }
    }
    return s;
  };

  return <I18nContext.Provider value={{ lang, setLang, t }}>{children}</I18nContext.Provider>;
}

export function useI18n(): I18nValue {
  const ctx = useContext(I18nContext);
  if (!ctx) throw new Error("useI18n must be used within an I18nProvider");
  return ctx;
}

// Data-driven labels: look up a namespaced key, else fall back to humanised raw text.
function dataLabel(t: TFunc, prefix: string, raw: string): string {
  if (!raw) return titleCase(raw);
  const key = `${prefix}.${raw}`;
  const v = t(key);
  return v === key ? titleCase(raw) : v;
}

export const faultLabel = (t: TFunc, raw: string) => dataLabel(t, "fault", raw);
// Canonical movement names ("Squat", "Overhead Press", ...) title-case cleanly, so movement.* keys
// are optional; the fallback renders the display text.
export const movementLabel = (t: TFunc, raw: string) => dataLabel(t, "movement", raw);
export const viewLabel = (t: TFunc, raw: string) => dataLabel(t, "view", raw);
export const phaseLabel = (t: TFunc, raw: string) => dataLabel(t, "phase", raw);

export function severityText(t: TFunc, sev: number): string {
  if (sev >= 0.75) return t("severity.high");
  if (sev >= 0.4) return t("severity.moderate");
  return t("severity.mild");
}
