"""Pre-render the live coaching cues as neural-voice clips for the frontend.

The record screen speaks a tiny fixed vocabulary (rep counts, two squat cues, praise, a start
call). Browsers' built-in speech synthesis reads it in whatever voice the device has — on
Brave/Windows that is a robotic SAPI voice — so these lines are synthesised once with Gemini TTS
and shipped as static audio under ``frontend/public/voice/<lang>/<clip>.mp3``
(played by ``frontend/src/lib/cueAudio.ts``).

The free tier allows 10 requests per day per TTS model (a full build of both languages is 8; pass
``--model gemini-3.8-flash-lite-tts`` for a second allowance), so the lines of a group go out as ONE request and the
returned audio is cut at the pauses between lines. A group whose pause count does not match its
line count is rejected rather than guessed at. Raw audio is cached under ``output/voice_raw/``
so re-cutting costs no request.

    .venv\\Scripts\\python.exe scripts/voice/make_live_cue_clips.py            # synthesise + cut
    .venv\\Scripts\\python.exe scripts/voice/make_live_cue_clips.py --verify   # transcribe the clips back

Needs GOOGLE_API_KEY or GEMINI_API_KEY (.env) and ffmpeg on PATH. The cue wording must match ``live.*`` in
``frontend/src/lib/i18n.tsx``; change it there and here together.
"""

from __future__ import annotations

import argparse
import array
import base64
import io
import json
import math
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "frontend" / "public" / "voice"
RAW_DIR = REPO / "output" / "voice_raw"

TTS_MODEL = "gemini-3.8-flash-tts"
ASR_MODEL = "gemini-3.5-flash-lite"
VOICE = "Achird"
RATE = 24000  # Gemini TTS returns 16-bit mono PCM at 24 kHz
MAX_COUNT = 30  # frontend/src/lib/cueAudio.ts MAX_CLIP_COUNT

ZH_DIGITS = "零一二三四五六七八九"


def zh_number(n: int) -> str:
    """1..99 as spoken Mandarin (十二, 二十, 二十五), so the model cannot read digits in English."""
    tens, ones = divmod(n, 10)
    if tens == 0:
        return ZH_DIGITS[ones]
    head = "十" if tens == 1 else ZH_DIGITS[tens] + "十"
    return head + (ZH_DIGITS[ones] if ones else "")


EN_WORDS = (
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty twenty-one twenty-two twenty-three twenty-four "
    "twenty-five twenty-six twenty-seven twenty-eight twenty-nine thirty"
).split()

PHRASES = {
    "en": {
        "start": "Recording. Go!",
        "shallow_depth": "Squat deeper.",
        "excessive_forward_lean": "Chest up, less forward lean.",
        "praise": "Good!",
    },
    "zh-Hant": {
        "start": "開始錄影！",
        "shallow_depth": "再蹲深一點。",
        "excessive_forward_lean": "胸口抬高，上身不要前傾。",
        "praise": "很好！",
    },
}

# Delivery direction, sent as a speech_metadata annotation. It must NOT go in the text: this model
# reads the text verbatim, any "say it like this:" lead-in included.
STYLE = {
    "en": "warm, encouraging personal trainer talking to a client mid-set",
    "zh-Hant": "warm, encouraging personal trainer talking to a client mid-set, Taiwanese Mandarin accent",
}
# The model's own pause tag. Lines come back about 1.1 s apart, pauses inside a line 0.2-0.3 s.
PAUSE = " <long pause> "
MIN_GAP_S = 0.7


def groups(lang: str) -> dict[str, dict[str, str]]:
    """Request groups: {group name: {clip id: text}}. Counts are split so no request runs long."""
    spoken = (lambda n: EN_WORDS[n - 1].capitalize() + ".") if lang == "en" else (lambda n: zh_number(n) + "。")
    out: dict[str, dict[str, str]] = {"phrases": PHRASES[lang]}
    for lo in range(1, MAX_COUNT + 1, 10):
        out[f"counts_{lo:02d}"] = {str(n): spoken(n) for n in range(lo, lo + 10)}
    return out


def api_key() -> str:
    key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not key and (REPO / ".env").exists():
        env = (REPO / ".env").read_text(encoding="utf-8")
        match = re.search(r"^(?:GOOGLE|GEMINI)_API_KEY\s*=\s*['\"]?([^'\"\r\n]+)", env, re.M)
        key = match.group(1) if match else None
    if not key:
        sys.exit("GOOGLE_API_KEY / GEMINI_API_KEY is not set (environment or .env)")
    return key


API = "https://generativelanguage.googleapis.com/v1beta"


def post(url: str, body: dict) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"x-goog-api-key": api_key(), "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.load(response)
    except urllib.error.HTTPError as err:
        sys.exit(f"{url}: HTTP {err.code}: {err.read().decode('utf-8', 'replace')[:600]}")


def synthesise(lang: str, lines: list[str], model: str) -> bytes:
    """One request for all `lines`; returns 16-bit mono PCM at RATE."""
    reply = post(f"{API}/interactions", {
        "model": model,
        "input": [{
            "type": "text",
            "text": PAUSE.join(lines),
            "annotations": [{"type": "speech_metadata", "style": STYLE[lang]}],
        }],
        "response_format": {"type": "audio"},
        "generation_config": {"speech_config": [{"voice": VOICE}]},
    })
    audio = next(c for step in reply["steps"] for c in step.get("content", []) if c.get("type") == "audio")
    data = base64.b64decode(audio["data"])
    if not data.startswith(b"RIFF"):
        return data  # the older preview models return headerless PCM in the same format
    with wave.open(io.BytesIO(data)) as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
            sys.exit(f"unexpected audio format: {wav.getparams()}")
        return wav.readframes(wav.getnframes())


def split_at_pauses(pcm: bytes, min_gap_s: float = MIN_GAP_S) -> list[array.array]:
    """Cut 16-bit mono PCM into the stretches of sound separated by >= min_gap_s of silence."""
    samples = array.array("h")
    samples.frombytes(pcm[: len(pcm) // 2 * 2])
    frame = RATE // 100  # 10 ms
    levels = []
    for start in range(0, len(samples) - frame + 1, frame):
        chunk = samples[start:start + frame]
        levels.append(math.sqrt(sum(s * s for s in chunk) / frame))
    if not levels:
        return []
    threshold = max(levels) * 0.02
    loud = [level > threshold for level in levels]
    min_gap = int(min_gap_s * 100)
    segments: list[tuple[int, int]] = []
    begin = None
    quiet = 0
    for i, is_loud in enumerate(loud):
        if is_loud:
            if begin is None:
                begin = i
            quiet = 0
        elif begin is not None:
            quiet += 1
            if quiet >= min_gap:
                segments.append((begin, i - quiet + 1))
                begin = None
    if begin is not None:
        segments.append((begin, len(loud) - quiet))
    pad = 4  # 40 ms of the surrounding near-silence keeps consonant onsets and tails intact
    return [
        samples[max(0, a - pad) * frame:min(len(loud), b + pad) * frame]
        for a, b in segments
        if b - a >= 8  # < 80 ms is a click, not a word
    ]


def write_mp3(clip: array.array, path: Path) -> None:
    """Peak-normalise, fade the edges, encode. Every clip lands at the same level."""
    peak = max(1, max(abs(s) for s in clip))
    gain = min(8.0, 0.89 * 32767 / peak)
    fade = RATE // 100
    out = array.array("h", clip)
    for i, s in enumerate(out):
        edge = min(1.0, i / fade, (len(out) - 1 - i) / fade)
        out[i] = int(max(-32767, min(32767, s * gain * edge)))
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-i", "-",
         "-codec:a", "libmp3lame", "-b:a", "48k", str(path)],
        input=out.tobytes(), check=True,
    )


def build(langs: list[str], only: str | None, refresh: bool, model: str) -> bool:
    ok = True
    for lang in langs:
        for name, clips in groups(lang).items():
            if only and name != only:
                continue
            raw = RAW_DIR / lang / f"{name}.pcm"
            if refresh or not raw.exists():
                print(f"[{lang}/{name}] requesting {len(clips)} lines", flush=True)
                raw.parent.mkdir(parents=True, exist_ok=True)
                raw.write_bytes(synthesise(lang, list(clips.values()), model))
            pieces = split_at_pauses(raw.read_bytes())
            if len(pieces) != len(clips):
                print(f"[{lang}/{name}] REJECTED: {len(pieces)} pieces for {len(clips)} lines "
                      f"(re-run with --refresh --only {name} --lang {lang})")
                ok = False
                continue
            for clip_id, piece in zip(clips, pieces):
                write_mp3(piece, OUT_DIR / lang / f"{clip_id}.mp3")
            seconds = ", ".join(f"{len(p) / RATE:.2f}" for p in pieces)
            print(f"[{lang}/{name}] wrote {len(pieces)} clips ({seconds} s)")
    return ok


def normalise(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).lower()


def verify(langs: list[str], model: str) -> bool:
    """Transcribe every clip back and compare with the text it was cut for.

    A DIFF is a prompt to listen, not proof of a bad cut: the transcriber confuses near-homophones
    (錄影/錄音, 上身/上升) and sometimes runs a group's short phrases together.
    """
    ok = True
    for lang in langs:
        for name, clips in groups(lang).items():
            parts: list[dict] = [{"text": (
                f"Transcribe each of the {len(clips)} audio clips below, in order. Reply with a JSON "
                "array of strings only, one per clip. Write numbers as words"
                + (" in Traditional Chinese characters." if lang != "en" else ".")
            )}]
            for index, clip_id in enumerate(clips, 1):
                parts.append({"text": f"Clip {index}:"})  # unlabelled, clips get merged into one line
                data = (OUT_DIR / lang / f"{clip_id}.mp3").read_bytes()
                parts.append({"inlineData": {"mimeType": "audio/mp3", "data": base64.b64encode(data).decode()}})
            reply = post(f"{API}/models/{model}:generateContent", {
                "contents": [{"parts": parts}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0},
            })
            heard = json.loads(reply["candidates"][0]["content"]["parts"][0]["text"])
            for (clip_id, want), got in zip(clips.items(), list(heard) + [""] * len(clips)):
                match = normalise(want) == normalise(str(got))
                ok &= match
                print(f"[{lang}/{name}] {clip_id:>24}  {'ok ' if match else 'DIFF'}  {want!r} <- {got!r}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--lang", choices=sorted(PHRASES), action="append")
    parser.add_argument("--only", help="one group name, e.g. phrases or counts_11")
    parser.add_argument("--refresh", action="store_true", help="re-request even if raw audio is cached")
    parser.add_argument("--model", default=TTS_MODEL,
                        help="TTS model; the free tier's daily request cap is per model")
    parser.add_argument("--asr-model", default=ASR_MODEL, help="model that transcribes for --verify")
    parser.add_argument("--verify", action="store_true", help="transcribe the shipped clips instead of building")
    args = parser.parse_args()
    langs = args.lang or sorted(PHRASES)
    sys.stdout.reconfigure(encoding="utf-8")
    ok = verify(langs, args.asr_model) if args.verify else build(langs, args.only, args.refresh, args.model)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
