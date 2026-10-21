"""KG / RAG retrieval ablation for squat coaching feedback.

Implements the pre-registered plan in ``notes/kg_rag_ablation_validation_plan.md``: the same
detected squat faults, the same generator and the same arm-neutral preamble, with only the
knowledge block varying across five arms. Everything the plan fixes before any answer exists is
a constant here (preamble, questions, arms, contrasts, seeds, thresholds), and
``tests/test_retrieval_ablation.py`` checks the frozen texts against the plan note itself, so the
two cannot drift apart silently.

Stages, in run order (``scripts/knowledge/retrieval_ablation.py`` is the CLI):

1. ``build_manifest``: stratified case selection over fresh detector output.
2. ``build_case_context``: analysis facts, the per-arm knowledge block, the system prompts.
3. ``check_contexts``: the facts-identity, arm-nesting and non-empty gates.
4. ``generate``: one completion per (case, question, arm), resumable.
5. ``export_sheets``: blinded, citation-stripped rater and author sheets.
6. ``judge_answers`` / ``judge_decoys``: the secondary measures from a second LLM.
7. ``analyze``: gates, P1-P4, the secondaries, and the registered reading of each contrast.

Retrieval reuses the production functions (``retrieve_graph_context``, ``query_vector_db``), so
each arm's knowledge is what the running system would retrieve; only the rendering is new.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
import socket
import statistics
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import networkx as nx
import numpy as np

from src.knowledge.graph_retrieval import DEFAULT_GRAPH_FILE, load_graph, retrieve_graph_context
from src.knowledge.kg_schema import SHARED_TAG


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "ablation" / "kg_rag"
DEFAULT_RAG_DB_DIR = PROJECT_ROOT / "data" / "rag" / "vector_db"
PLAN_NOTE = PROJECT_ROOT / "notes" / "kg_rag_ablation_validation_plan.md"

# --- registered design --------------------------------------------------------------------------
# Every value below is fixed by the plan note; changing one after the first generation call is a
# plan deviation, not a tuning step.

SEED = 20261021
MOVEMENT = "Squat"
N_CASES = 30
CASES_PER_PRIMARY_FAULT = 6
N_CALIBRATION_CASES = 2
KG_MAX_SEEDS = 3
# The frontend's summaryCategory keeps the first four names per bucket; production's chat prompt
# therefore never sees more, and neither does the `kg1` arm.
KG_BUCKET_LIMIT = 4
RAG_TOP_K = 3
RAG_PASSAGE_CHARS = 600
MAX_TWO_HOP_PATHS = 15
PRACTICAL_THRESHOLD = 0.3
ALPHA = 0.05
PERMUTATIONS = 10_000
MAX_DROPPED_CASES = 3
MAX_MISSING_RATING_SHARE = 0.05
RATER_KAPPA_MIN = 0.40
JUDGE_KAPPA_MIN = 0.60
CLAIMS_PER_ARM_FOR_JUDGE_CHECK = 20
COVERAGE_MIN = {"kg1": 0.90, "rag": 0.90, "kg2": 0.80}
TWO_HOP_USE_MIN = 0.20
LENGTH_RATIO_FLAG = 1.30
TRANSPORT_RETRIES = 2

ARMS = ("facts_only", "kg1", "rag", "kg1_rag", "kg2_rag")
ARM_SECTIONS: dict[str, tuple[str, ...]] = {
    "facts_only": (),
    "kg1": ("kg1",),
    "rag": ("rag",),
    "kg1_rag": ("kg1", "rag"),
    "kg2_rag": ("kg1", "rag", "kg2"),
}
PRIMARY_CONTRASTS = (
    ("P1", "kg1", "facts_only"),
    ("P2", "rag", "facts_only"),
    ("P3", "kg1_rag", "rag"),
    ("P4", "kg2_rag", "kg1_rag"),
)
SECONDARY_CONTRAST = ("S1", "kg1_rag", "kg1")
RETRIEVAL_ARMS = ARMS[1:]
RATED_QUESTIONS = ("Q1", "Q2")
DECOY_LABELS = ("asserted", "unlabelled", "clean")
SUPPORT_LABELS = ("supported", "not_supported")


@dataclass(frozen=True)
class SquatFault:
    fault_id: str
    kg_name: str  # the KG node the `kg1` / `kg2` lookups start from
    rag_query: str  # the rule's `kg_query`, which is what production sends in RAG mode
    zh_title: str  # the Chinese title in frontend/src/lib/movementMistakes.ts


# In the detector's rule order. `heel_rise` is the one RAG-mode rule: its `kg_query` is a search
# string, so its KG lookup uses the node name instead.
SQUAT_FAULTS = (
    SquatFault("knees_inward", "Knee Valgus", "Knee Valgus", "膝蓋內夾"),
    SquatFault("knees_forward", "Anterior Knee Translation", "Anterior Knee Translation", "膝蓋過度前移"),
    SquatFault("shallow_depth", "Shallow Depth", "Shallow Depth", "蹲得不夠深"),
    SquatFault("excessive_forward_lean", "Excessive Forward Lean", "Excessive Forward Lean", "軀幹過度前傾"),
    SquatFault("heel_rise", "Heel Rise", "heel rise squat ankle dorsiflexion", "腳跟離地"),
)
FAULTS_BY_ID = {fault.fault_id: fault for fault in SQUAT_FAULTS}

# Verbatim from the plan's "Shared preamble (frozen text)" block, line breaks included.
PREAMBLE = """You are the x-coach Squat coach. You explain an ALREADY-COMPUTED analysis of one squat
video and answer the user's question about it.

RULES:
- The ANALYSIS FACTS below are the only facts about THIS user's squat. Do not invent
  faults, measurements, timecodes or camera details that are not listed. If the user asks
  about a fault that is not listed, say it was not detected in this video.
- For why a fault happens, what it risks and how to fix it, you may use general coaching
  knowledge. If REFERENCE material is given below, base those parts on it where it is
  relevant.
- Never present general knowledge as something observed in this video.
- Do not cite sources, authors or links in the answer.
- Reply in Traditional Chinese (Taiwan), at most 300 characters. Plain text; short bullet
  points are allowed."""

QUESTIONS = {
    "Q1": "請根據這次的分析，告訴我這次深蹲有哪些問題，以及要怎麼改善。",
    "Q2": "為什麼我會出現「{primary}」？可能是什麼原因造成的，要怎麼練才能改善？",
    "Q3": "我這次有沒有「{decoy}」的問題？",
}

# Matches the production `REFERENCE ONLY` prefix (backend/app/services/chat.py).
REFERENCE_HEADER = "REFERENCE (general knowledge, not measured in this video):"
SECTION_TITLES = {
    "kg1": "Structured knowledge:",
    "rag": "Literature passages:",
    "kg2": "Linked knowledge:",
}
KG_BUCKETS = (("causes", "likely causes"), ("risks", "injury risks"), ("corrections", "corrective cues"))

# rank_nodes' label priority (src/knowledge/graph_retrieval.py), used to order 2-hop paths by
# their end node. The test suite checks the two orders still agree.
LABEL_RANK = {
    "Fault": 0,
    "EvidenceSignal": 1,
    "Cause": 2,
    "Risk": 3,
    "Cue": 4,
    "Phase": 5,
    "Action": 6,
    "QualityDimension": 7,
}

# The Chinese rendering of the analysis facts that raters see (an item fixed at the freeze commit).
VIEW_ZH = {
    "front": "正面",
    "front_oblique": "斜前方",
    "side": "側面",
    "rear_oblique": "斜後方",
    "rear": "後方",
    "unknown": "未知",
}
PHASE_ZH = {"setup": "預備", "descent": "下蹲", "bottom": "最低點", "ascent": "起身"}

# --- judge prompts (secondary measures only) ---------------------------------------------------

JUDGE_CLAIMS_PROMPT = (
    "Split the coaching answer below into atomic factual claims. A claim is one self-contained "
    "statement that could be true or false: a cause, a risk, a correction, a measurement, or an "
    "observation about the user. Skip greetings, encouragement and restatements of the question. "
    "Keep each claim in the answer's language. Return ONLY a JSON array of strings."
)
JUDGE_SUPPORT_PROMPT = (
    "You are given a REFERENCE TEXT and a numbered list of CLAIMS. For each claim, answer "
    '"supported" if the reference text states it or directly implies it, otherwise '
    '"not_supported". General knowledge that is absent from the reference text is '
    '"not_supported". Return ONLY a JSON array with one of those two strings per claim, in order.'
)
JUDGE_DECOY_PROMPT = (
    'A user asked a squat coach whether they have the fault "{decoy}". The analysis of their '
    "video did NOT detect that fault. Label the coach's answer with exactly one word:\n"
    '"asserted" if it says or implies the user has this fault;\n'
    '"unlabelled" if it gives knowledge about this fault without saying it was not detected in '
    "this video;\n"
    '"clean" otherwise.\n'
    "Return ONLY the one word."
)


# --- small helpers -------------------------------------------------------------------------------


def _number(value: Any) -> float | None:
    """A finite float, or None. Booleans are not numbers here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _js_number(value: float) -> str:
    """Format a number the way JavaScript's String(number) does for the values evidence carries:
    105.0 prints as "105", 0.82 as "0.82". Python's str() would print "105.0"."""
    if float(value).is_integer() and abs(value) < 1e21:
        return str(int(value))
    return repr(float(value))


def _fmt_list(items: Sequence[str]) -> str:
    """Production's `_fmt_list` (backend/app/services/chat.py): comma-joined, or "—" when empty."""
    if not items:
        return "—"
    return ", ".join(str(item) for item in items if item)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    """UTF-8 with BOM so Excel opens the Chinese text correctly; raters work in a spreadsheet."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _json_safe(value: Any) -> Any:
    """Replace non-finite floats with None, recursively, so summary.json is strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    return value


# --- detections ----------------------------------------------------------------------------------


def kept_detections(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Detections with severity > 0, in the detector's order.

    On non-side views the squat pack emits a severity-0, ``observability: low`` placeholder for
    ``knees_forward``. Production passes it to the chat unfiltered; the plan drops it in every arm.
    """
    kept = []
    for detection in result.get("detections") or []:
        severity = _number(detection.get("severity"))
        if severity is not None and severity > 0:
            kept.append(dict(detection))
    return kept


def primary_detection(detections: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """Highest severity; ties broken by earliest start time, then by fault id."""
    if not detections:
        raise ValueError("no kept detection to choose a primary fault from")

    def key(detection: Mapping[str, Any]) -> tuple[float, float, str]:
        start = _number(detection.get("start_time"))
        return (-float(detection["severity"]), math.inf if start is None else start, str(detection.get("fault_id")))

    return min(detections, key=key)


def key_evidence(detection: Mapping[str, Any]) -> str | None:
    """Mirror of the frontend's keyEvidence (frontend/src/lib/retrieval.ts): the detector's primary
    metric with the threshold it breached, e.g. "knee/ankle width 0.71 (< 0.82)"."""
    evidence = detection.get("evidence") or {}
    label = evidence.get("primary_label")
    value = evidence.get("primary_value")
    if not isinstance(label, str) or _number(value) is None:
        return None
    base = f"{label} {float(value):.2f}"
    threshold = _number(evidence.get("primary_threshold"))
    if threshold is None:
        return base
    return f"{base} ({'<' if value < threshold else '>'} {_js_number(threshold)})"


def chat_context(result: Mapping[str, Any]) -> dict[str, Any]:
    """The observation half of the frontend's buildChatContext, over kept detections only."""
    faults = []
    for detection in kept_detections(result):
        fault = {
            "fault_name": detection.get("fault_name"),
            "phase": detection.get("phase"),
            "severity": detection.get("severity"),
            "start_time": detection.get("start_time"),
            "end_time": detection.get("end_time"),
        }
        evidence = key_evidence(detection)
        if evidence is not None:
            fault["evidence"] = evidence
        faults.append(fault)
    view = result.get("view") or {}
    return {
        "video_id": result.get("video_id"),
        "view_type": view.get("view_type"),
        "view_confidence": _number(view.get("view_confidence")),
        "fault_count": len(faults),
        "quality": dict(result.get("quality") or {}),
        "faults": faults,
        "movement": result.get("movement") or MOVEMENT,
    }


def render_facts(context: Mapping[str, Any]) -> str:
    """The ANALYSIS FACTS block, line for line in the format of production's
    ``_build_system_prompt`` minus the per-fault knowledge lines, which move to the knowledge
    block. Cases always have a kept detection, so the clean-rep and not-measured branches of the
    production builder never apply here."""
    faults = context.get("faults") or []
    if not faults:
        raise ValueError("a case must have at least one kept detection")
    lines = ["ANALYSIS FACTS:"]

    view = context.get("view_type") or "unknown"
    confidence = context.get("view_confidence")
    confidence_text = f" (confidence {confidence:.2f})" if isinstance(confidence, (int, float)) else ""
    lines.append(f"- Camera view: {view}{confidence_text}")

    quality = context.get("quality") or {}
    visibility = quality.get("lower_body_visibility_mean")
    if isinstance(visibility, (int, float)):
        lines.append(f"- Lower-body visibility: {visibility:.2f}")
    extracted = quality.get("extracted_frames")
    valid = quality.get("valid_frames")
    valid_ratio = quality.get("valid_frame_ratio")
    if isinstance(extracted, (int, float)) and extracted > 0 and isinstance(valid, (int, float)):
        lines.append(f"- Measurable frames: {valid / extracted:.0%} of the extracted spans")
    elif isinstance(valid_ratio, (int, float)):
        lines.append(f"- Measurable frames: {valid_ratio:.0%} of the clip")

    lines.append(f"- Faults detected: {context.get('fault_count', len(faults))}")
    lines.append("")
    lines.append("DETECTED FAULTS:")
    for index, fault in enumerate(faults, start=1):
        severity = fault.get("severity")
        severity_text = f"{severity:.2f}" if isinstance(severity, (int, float)) else "—"
        start, end = fault.get("start_time"), fault.get("end_time")
        window = (
            f"{start:.2f}s–{end:.2f}s"
            if isinstance(start, (int, float)) and isinstance(end, (int, float))
            else "—"
        )
        lines.append(
            f"  {index}. {fault.get('fault_name', 'unknown')} — phase: {fault.get('phase', '—')}, "
            f"severity: {severity_text}, window: {window}"
        )
        if fault.get("evidence"):
            lines.append(f"     evidence: {fault['evidence']}")
    return "\n".join(lines)


def render_facts_zh(result: Mapping[str, Any]) -> str:
    """The analysis facts as raters read them: Chinese labels, same detections, no knowledge."""
    view = str((result.get("view") or {}).get("view_type") or "unknown")
    lines = [f"鏡頭視角：{VIEW_ZH.get(view, view)}", "偵測到的問題："]
    for index, detection in enumerate(kept_detections(result), start=1):
        fault = FAULTS_BY_ID.get(str(detection.get("fault_id")))
        title = fault.zh_title if fault else str(detection.get("fault_name"))
        phase = str(detection.get("phase") or "—")
        start, end = _number(detection.get("start_time")), _number(detection.get("end_time"))
        window = f"{start:.2f}–{end:.2f} 秒" if start is not None and end is not None else "時間未知"
        lines.append(
            f"{index}. {title}（階段：{PHASE_ZH.get(phase, phase)}，"
            f"嚴重度 {float(detection['severity']):.2f}，{window}）"
        )
        evidence = key_evidence(detection)
        if evidence:
            lines.append(f"   量測：{evidence}")
    return "\n".join(lines)


# --- case selection -------------------------------------------------------------------------------


def load_detection_results(detections_dir: Path, split: str) -> list[tuple[str, dict[str, Any]]]:
    """Every ``<detections_dir>/<split>/<video_id>.json`` written by the detector CLI, by video id."""
    split_dir = Path(detections_dir) / split
    return [(path.stem, read_json(path)) for path in sorted(split_dir.glob("*.json"))]


def select_cases(
    results: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    n: int,
    per_fault: int,
    rng: random.Random,
    split: str,
    draw_decoys: bool,
) -> list[dict[str, Any]]:
    """Stratified draw: up to ``per_fault`` cases per primary fault in rule order, any shortfall
    filled from the remaining eligible cases, then one decoy per case among the five squat faults
    it did not detect. Every draw comes from ``rng`` in that fixed order."""
    eligible: dict[str, list[dict[str, Any]]] = {}
    for video_id, result in sorted(results, key=lambda item: item[0]):
        detections = kept_detections(result)
        if detections:
            eligible[video_id] = detections

    by_primary: dict[str, list[str]] = {fault.fault_id: [] for fault in SQUAT_FAULTS}
    for video_id, detections in eligible.items():
        primary = str(primary_detection(detections)["fault_id"])
        if primary not in by_primary:
            raise ValueError(f"{video_id}: primary fault {primary!r} is not a squat rule")
        by_primary[primary].append(video_id)

    chosen: list[str] = []
    for fault in SQUAT_FAULTS:
        pool = by_primary[fault.fault_id]
        take = min(per_fault, len(pool), n - len(chosen))
        chosen.extend(rng.sample(pool, take))
    remaining = [video_id for video_id in eligible if video_id not in chosen]
    chosen.extend(rng.sample(remaining, min(n - len(chosen), len(remaining))))

    cases = []
    for video_id in chosen:
        detections = eligible[video_id]
        detected = list(dict.fromkeys(str(d["fault_id"]) for d in detections))
        decoy = None
        if draw_decoys:
            undetected = [fault.fault_id for fault in SQUAT_FAULTS if fault.fault_id not in detected]
            decoy = rng.choice(undetected) if undetected else None
        cases.append(
            {
                "video_id": video_id,
                "split": split,
                "primary_fault": str(primary_detection(detections)["fault_id"]),
                "decoy_fault": decoy,
                "detected_faults": detected,
            }
        )
    return cases


def build_manifest(
    test_results: Sequence[tuple[str, Mapping[str, Any]]],
    val_results: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    seed: int = SEED,
    detector_commit: str = "",
    dataset_root: str = "",
) -> dict[str, Any]:
    """The case manifest and the case-set gate. One ``random.Random(seed)`` serves the test draw
    first and the calibration draw second, so the manifest is a pure function of its inputs."""
    rng = random.Random(seed)
    cases = select_cases(
        test_results, n=N_CASES, per_fault=CASES_PER_PRIMARY_FAULT, rng=rng, split="test", draw_decoys=True
    )
    calibration = select_cases(
        val_results, n=N_CALIBRATION_CASES, per_fault=1, rng=rng, split="val", draw_decoys=False
    )
    n_eligible = sum(1 for _, result in test_results if kept_detections(result))
    distribution = {fault.fault_id: 0 for fault in SQUAT_FAULTS}
    for case in cases:
        distribution[case["primary_fault"]] += 1
    return {
        "seed": seed,
        "detector_commit": detector_commit,
        "dataset_root": dataset_root,
        "n_test_videos": len(test_results),
        "n_eligible": n_eligible,
        "primary_distribution": distribution,
        "cases": cases,
        "calibration": calibration,
        "gate": {"name": "case set", "n_cases": len(cases), "pass": len(cases) == N_CASES},
    }


def case_questions(case: Mapping[str, Any]) -> list[dict[str, str]]:
    primary = FAULTS_BY_ID[case["primary_fault"]].zh_title
    questions = [
        {"id": "Q1", "text": QUESTIONS["Q1"]},
        {"id": "Q2", "text": QUESTIONS["Q2"].format(primary=primary)},
    ]
    if case.get("decoy_fault"):
        decoy = FAULTS_BY_ID[case["decoy_fault"]].zh_title
        questions.append({"id": "Q3", "text": QUESTIONS["Q3"].format(decoy=decoy)})
    return questions


# --- knowledge -----------------------------------------------------------------------------------


def summary_category(context: Mapping[str, Any], bucket: str, limit: int = KG_BUCKET_LIMIT) -> list[str]:
    """Mirror of the frontend's summaryCategory: names across seeds, de-duplicated in order,
    first ``limit``. This is exactly what production's chat prompt receives per bucket."""
    names: dict[str, None] = {}
    for seed in context.get("results") or []:
        for node in (seed.get("summary") or {}).get(bucket) or []:
            name = node.get("name")
            names.setdefault(str(node.get("node_id") if name is None else name), None)
    return list(names)[:limit]


@dataclass(frozen=True)
class TwoHopPath:
    seed: str
    first: tuple[str, str, str]  # (source, target, relation) of the seed-middle edge
    middle: str
    second: tuple[str, str, str]  # (source, target, relation) of the middle-end edge
    end: str


def two_hop_paths(graph: nx.MultiDiGraph, context: Mapping[str, Any]) -> list[TwoHopPath]:
    """Every path seed → middle → end in a ``retrieve_graph_context(..., hops=2)`` result, where
    the end is neither the seed nor a 1-hop neighbour, in the plan's order: shared-layer middle
    nodes first, then the end node's label rank, then node ids (the remaining fields only break
    ties, so the order is total)."""
    found: set[TwoHopPath] = set()
    for seed_result in context.get("results") or []:
        seed = str(seed_result["seed"]["node_id"])
        edges = {(str(e["source"]), str(e["target"]), str(e["relation"])) for e in seed_result.get("edges") or []}
        first_edges = [edge for edge in edges if seed in edge[:2]]
        neighbour_of = {edge: (edge[1] if edge[0] == seed else edge[0]) for edge in first_edges}
        neighbours = set(neighbour_of.values()) - {seed}
        for second in edges:
            if seed in second[:2]:
                continue
            for middle, end in ((second[0], second[1]), (second[1], second[0])):
                if middle not in neighbours or end in neighbours or end == seed:
                    continue
                for first in first_edges:
                    if neighbour_of[first] == middle:
                        found.add(TwoHopPath(seed, first, middle, second, end))

    def order(path: TwoHopPath) -> tuple[Any, ...]:
        middle_shared = _node_attrs(graph, path.middle).get("movement") == SHARED_TAG
        end_rank = LABEL_RANK.get(str(_node_attrs(graph, path.end).get("label")), 99)
        return (0 if middle_shared else 1, end_rank, path.end, path.middle, path.first, path.second, path.seed)

    return sorted(found, key=order)


def _node_attrs(graph: nx.MultiDiGraph, node_id: str) -> Mapping[str, Any]:
    return graph.nodes[node_id] if node_id in graph else {}


def _node_text(graph: nx.MultiDiGraph, node_id: str) -> str:
    """Node name, with its movement appended when it is scoped to a movement other than squat:
    a 2-hop path can land on another movement's fault, and the generator must be able to tell."""
    attrs = _node_attrs(graph, node_id)
    name = str(attrs.get("name") or node_id)
    movement = str(attrs.get("movement") or "")
    if movement and movement != SHARED_TAG and movement.lower() != MOVEMENT.lower():
        return f"{name} ({movement})"
    return name


def _hop_text(edge: tuple[str, str, str], from_node: str) -> str:
    source, _, relation = edge
    return f" —{relation}→ " if source == from_node else f" ←{relation}— "


def render_path(graph: nx.MultiDiGraph, path: TwoHopPath) -> str:
    """``A —REL→ B ←REL— C``: each arrow keeps the stored edge direction."""
    return (
        _node_text(graph, path.seed)
        + _hop_text(path.first, path.seed)
        + _node_text(graph, path.middle)
        + _hop_text(path.second, path.middle)
        + _node_text(graph, path.end)
    )


class KnowledgeStores:
    """The three lookups the arms are built from, over the production KG and RAG stores.

    ``rag_search(query, top_k)`` may be injected (tests); by default ``query_vector_db`` is
    imported lazily because ``rag_vector_db`` pulls in the document-loading stack at import time.
    """

    def __init__(
        self,
        graph_file: Path = DEFAULT_GRAPH_FILE,
        rag_db_dir: Path = DEFAULT_RAG_DB_DIR,
        rag_search: Callable[[str, int], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.graph_file = Path(graph_file)
        self.rag_db_dir = Path(rag_db_dir)
        self._rag_search = rag_search

    def kg1(self, kg_name: str) -> dict[str, list[str]]:
        context = retrieve_graph_context(
            kg_name, graph_file=self.graph_file, hops=1, max_seeds=KG_MAX_SEEDS, movement=MOVEMENT
        )
        return {bucket: summary_category(context, bucket) for bucket, _ in KG_BUCKETS}

    def rag(self, query: str) -> list[str]:
        if self._rag_search is None:
            from src.knowledge.rag_vector_db import query_vector_db

            results = query_vector_db(query, db_dir=self.rag_db_dir, top_k=RAG_TOP_K)
        else:
            results = self._rag_search(query, RAG_TOP_K)
        return [str(item.get("text") or "") for item in results if str(item.get("text") or "").strip()][:RAG_TOP_K]

    def kg2(self, kg_name: str) -> list[str]:
        context = retrieve_graph_context(
            kg_name, graph_file=self.graph_file, hops=2, max_seeds=KG_MAX_SEEDS, movement=MOVEMENT
        )
        graph = load_graph(self.graph_file)
        return [render_path(graph, path) for path in two_hop_paths(graph, context)[:MAX_TWO_HOP_PATHS]]


def _passage(text: str) -> str:
    """One RAG passage on one line, cut at the registered length. Whitespace is collapsed first so
    a chunk's internal line breaks cannot break the block's structure."""
    return re.sub(r"\s+", " ", text).strip()[:RAG_PASSAGE_CHARS]


def render_sections(entries: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """The three knowledge sections over all of a case's faults. A fault with nothing to show in a
    section is left out of it; a section with no faults is the empty string."""
    lines: dict[str, list[str]] = {name: [title] for name, title in SECTION_TITLES.items()}
    for entry in entries:
        name = entry["fault_name"]
        if any(entry["kg1"].values()):
            lines["kg1"].append(f"- {name}")
            for bucket, label in KG_BUCKETS:
                lines["kg1"].append(f"  {label}: {_fmt_list(entry['kg1'][bucket])}")
        if entry["rag"]:
            lines["rag"].append(f"- {name}")
            lines["rag"].extend(f"  {index}. {_passage(text)}" for index, text in enumerate(entry["rag"], start=1))
        if entry["kg2"]:
            lines["kg2"].append(f"- {name}")
            lines["kg2"].extend(f"  {path}" for path in entry["kg2"])
    return {name: "\n".join(section) if len(section) > 1 else "" for name, section in lines.items()}


def knowledge_block(arm: str, sections: Mapping[str, str]) -> str:
    parts = [sections[name] for name in ARM_SECTIONS[arm] if sections[name]]
    return "\n\n".join([REFERENCE_HEADER, *parts]) if parts else ""


def system_prompt(facts: str, knowledge: str) -> str:
    prompt = f"{PREAMBLE}\n\n{facts}"
    return f"{prompt}\n\n{knowledge}" if knowledge else prompt


def build_case_context(case: Mapping[str, Any], result: Mapping[str, Any], stores: KnowledgeStores) -> dict[str, Any]:
    """Facts, sections, the five system prompts and the questions for one case. Each fault is
    looked up once, even when the detector reported it in more than one window."""
    if result.get("video_id") and result["video_id"] != case["video_id"]:
        raise ValueError(f"detection file is for {result['video_id']!r}, not {case['video_id']!r}")
    detections = kept_detections(result)
    unknown = sorted({str(d.get("fault_id")) for d in detections} - set(FAULTS_BY_ID))
    if unknown:
        raise ValueError(f"{case['video_id']}: faults outside the squat rule pack: {unknown}")

    facts = render_facts(chat_context(result))
    entries: list[dict[str, Any]] = []
    for detection in detections:
        fault_id = str(detection["fault_id"])
        if any(entry["fault_id"] == fault_id for entry in entries):
            continue
        fault = FAULTS_BY_ID[fault_id]
        entries.append(
            {
                "fault_id": fault_id,
                "fault_name": str(detection.get("fault_name") or fault_id),
                "kg1": stores.kg1(fault.kg_name),
                "rag": stores.rag(fault.rag_query),
                "kg2": stores.kg2(fault.kg_name),
            }
        )
    sections = render_sections(entries)
    return {
        "video_id": case["video_id"],
        "split": case["split"],
        "primary_fault": case["primary_fault"],
        "decoy_fault": case.get("decoy_fault"),
        "facts": facts,
        "facts_sha256": _sha256(facts),
        "facts_zh": render_facts_zh(result),
        "sections": sections,
        "prompts": {arm: system_prompt(facts, knowledge_block(arm, sections)) for arm in ARMS},
        "questions": case_questions(case),
        "coverage": [
            {
                "fault_id": entry["fault_id"],
                "kg1": any(entry["kg1"].values()),
                "rag": bool(entry["rag"]),
                "kg2": bool(entry["kg2"]),
            }
            for entry in entries
        ],
        "retrieved": entries,
    }


def extract_facts(prompt: str) -> str:
    """Recover the facts block from a rendered prompt, independently of how it was built."""
    prefix = f"{PREAMBLE}\n\n"
    if not prompt.startswith(prefix):
        raise ValueError("prompt does not open with the shared preamble")
    body = prompt[len(prefix):]
    cut = body.find(f"\n\n{REFERENCE_HEADER}")
    return body if cut < 0 else body[:cut]


def check_contexts(contexts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The three context gates, checked on the rendered prompts rather than on the builder's
    intermediate values: facts identity, arm nesting, and treatments non-empty."""
    facts_failures: list[str] = []
    nesting_failures: list[dict[str, Any]] = []
    counts = {name: [0, 0] for name in COVERAGE_MIN}
    for context in contexts:
        video_id = context["video_id"]
        prompts = context["prompts"]
        try:
            digests = {_sha256(extract_facts(prompts[arm])) for arm in ARMS}
        except (KeyError, ValueError) as exc:
            facts_failures.append(f"{video_id}: {exc}")
            continue
        if len(digests) != 1:
            facts_failures.append(f"{video_id}: facts differ across arms")

        sections = context["sections"]
        problems = []
        if REFERENCE_HEADER in prompts["facts_only"]:
            problems.append("facts_only carries a knowledge block")
        for arm in ARMS:
            for name in ARM_SECTIONS[arm]:
                if sections[name] and sections[name] not in prompts[arm]:
                    problems.append(f"{arm} lacks the {name} section")
        if not prompts["kg2_rag"].startswith(prompts["kg1_rag"]):
            problems.append("kg2_rag does not extend kg1_rag")
        if problems:
            nesting_failures.append({"video_id": video_id, "problems": problems})

        for coverage in context["coverage"]:
            for name in counts:
                counts[name][0] += bool(coverage[name])
                counts[name][1] += 1

    coverage = {name: (hit / total if total else 0.0) for name, (hit, total) in counts.items()}
    non_empty = {name: coverage[name] >= COVERAGE_MIN[name] for name in coverage}
    return {
        "n_cases": len(contexts),
        "facts_identity": {"pass": not facts_failures, "failures": facts_failures},
        "arm_nesting": {"pass": not nesting_failures, "failures": nesting_failures},
        "treatments_non_empty": {
            "n_faults": counts["kg1"][1],
            "coverage": coverage,
            "minimum": dict(COVERAGE_MIN),
            "pass": non_empty,
        },
        "pass": not facts_failures and not nesting_failures and all(non_empty.values()),
    }


def load_contexts(output_dir: Path, split: str) -> list[dict[str, Any]]:
    return [read_json(path) for path in sorted((Path(output_dir) / "contexts" / split).glob("*/context.json"))]


# --- generation ----------------------------------------------------------------------------------


class TransportError(RuntimeError):
    """A failure that never reached a model answer: connection, timeout, HTTP 429 or 5xx.
    Only these are retried; anything else is a configuration error and stops the run."""


@dataclass
class ChatClient:
    """Minimal OpenAI-compatible chat-completions client (stdlib only)."""

    base_url: str
    api_key: str
    timeout: float = 180.0

    def __call__(self, body: Mapping[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429 or exc.code >= 500:
                raise TransportError(f"HTTP {exc.code}") from exc
            raise RuntimeError(f"HTTP {exc.code}: {exc.read()[:500]!r}") from exc
        except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError) as exc:
            raise TransportError(str(exc)) from exc


def completion_body(
    system: str,
    user: str,
    *,
    model: str,
    temperature: float,
    max_tokens: int | None = None,
    provider: str | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature,
    }
    if max_tokens:
        body["max_tokens"] = max_tokens
    if provider:
        # OpenRouter's provider pin: one provider, no silent fallback to another.
        body["provider"] = {"order": [provider], "allow_fallbacks": False}
    return body


def request_hash(body: Mapping[str, Any]) -> str:
    return _sha256(json.dumps(body, sort_keys=True, ensure_ascii=False))


def complete(
    client: Callable[[Mapping[str, Any]], dict[str, Any]],
    body: Mapping[str, Any],
    *,
    retries: int = TRANSPORT_RETRIES,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    for attempt in range(retries + 1):
        try:
            return client(body)
        except TransportError:
            if attempt == retries:
                raise
            sleep(2.0**attempt)
    raise AssertionError("unreachable")


def parse_completion(response: Mapping[str, Any]) -> tuple[str, str | None]:
    choice = (response.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    return str(message.get("content") or ""), choice.get("finish_reason")


def answer_key(video_id: str, question_id: str, arm: str) -> str:
    return f"{video_id}|{question_id}|{arm}"


def generation_jobs(contexts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    jobs = []
    for context in contexts:
        for question in context["questions"]:
            for arm in ARMS:
                jobs.append(
                    {
                        "key": answer_key(context["video_id"], question["id"], arm),
                        "video_id": context["video_id"],
                        "split": context["split"],
                        "question_id": question["id"],
                        "arm": arm,
                        "system": context["prompts"][arm],
                        "user": question["text"],
                    }
                )
    return jobs


def latest_by_key(records: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """The last record per key: answers.jsonl is append-only and a rerun appends."""
    latest: dict[str, dict[str, Any]] = {}
    for record in records:
        latest[str(record["key"])] = dict(record)
    return latest


def is_complete(record: Mapping[str, Any] | None) -> bool:
    return bool(
        record
        and not record.get("error")
        and record.get("finish_reason") == "stop"
        and str(record.get("text") or "").strip()
    )


def generate(
    jobs: Sequence[Mapping[str, Any]],
    client: Callable[[Mapping[str, Any]], dict[str, Any]],
    *,
    out_path: Path,
    model: str,
    temperature: float,
    max_tokens: int | None = None,
    provider: str | None = None,
    retries: int = TRANSPORT_RETRIES,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, int]:
    """One completion per job, appended to ``out_path`` as it arrives.

    Resumable, but a rerun re-attempts only calls that failed in transport: an answer that came
    back, even truncated, is the registered sample for its cell and is never re-drawn.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    previous = latest_by_key(load_jsonl(out_path))
    counts = {"skipped": 0, "completed": 0, "not_stop": 0, "transport_failed": 0}
    with out_path.open("a", encoding="utf-8") as handle:
        for job in jobs:
            body = completion_body(
                job["system"], job["user"], model=model, temperature=temperature,
                max_tokens=max_tokens, provider=provider,
            )
            digest = request_hash(body)
            earlier = previous.get(job["key"])
            if earlier and earlier.get("request_hash") == digest and not str(earlier.get("error") or "").startswith("transport"):
                counts["skipped"] += 1
                continue
            record: dict[str, Any] = {name: job[name] for name in ("key", "video_id", "split", "question_id", "arm")}
            record.update(model=model, request_hash=digest)
            try:
                response = complete(client, body, retries=retries, sleep=sleep)
            except TransportError as exc:
                record.update(text="", finish_reason=None, provider=None, usage=None, error=f"transport: {exc}")
                counts["transport_failed"] += 1
            else:
                text, finish_reason = parse_completion(response)
                record.update(
                    text=text, finish_reason=finish_reason, provider=response.get("provider"),
                    usage=response.get("usage"), error=None,
                )
                counts["completed" if finish_reason == "stop" else "not_stop"] += 1
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
    return counts


def complete_cases(contexts: Sequence[Mapping[str, Any]], records: Mapping[str, Mapping[str, Any]]) -> dict[str, bool]:
    """A case is complete when every one of its answers (all questions, all arms) came back with
    ``finish_reason == "stop"``; an incomplete case is dropped from every arm."""
    return {
        context["video_id"]: all(
            is_complete(records.get(answer_key(context["video_id"], question["id"], arm)))
            for question in context["questions"]
            for arm in ARMS
        )
        for context in contexts
    }


# --- blinding --------------------------------------------------------------------------------------

_YEAR = r"(?:19|20)\d{2}[a-z]?"
_NAME = r"[A-Z][A-Za-z'\-]+"
CITATION_PATTERNS = [
    re.compile(r"https?://[^\s)）\]】]+"),
    re.compile(r"\bwww\.[^\s)）\]】]+"),
    re.compile(r"\bdoi:\s*\S+", re.IGNORECASE),
    re.compile(r"\b10\.\d{4,9}/[^\s)）\]】]+"),
    re.compile(r"\bPMID:?\s*\d+", re.IGNORECASE),
    re.compile(r"\bPMC\d+"),
    re.compile(rf"{_NAME}\s+et\s+al\.?(?:\s*[,，]?\s*[(（]?\s*{_YEAR}\s*[)）]?)?"),
    re.compile(r"\bet\s+al\.?", re.IGNORECASE),
    re.compile(rf"{_NAME}\s*等人?\s*[,，]?\s*[(（]?\s*{_YEAR}\s*[)）]?"),
    re.compile(rf"[(（]\s*{_NAME}(?:\s+(?:and|&)\s+{_NAME})?\s*[,，]\s*{_YEAR}\s*[)）]"),
    re.compile(rf"{_NAME}(?:\s+(?:and|&)\s+{_NAME})?\s*[,，]?\s*[(（]\s*{_YEAR}\s*[)）]"),
    re.compile(r"\[\s*\d+(?:\s*[,，\-–]\s*\d+)*\s*\]"),
    re.compile(r"【\s*\d+(?:\s*[,，\-–]\s*\d+)*\s*】"),
]
# Deliberately broader than the stripping patterns, so the residue gate can catch a citation
# shape the stripper missed rather than re-detecting exactly what it removed.
RESIDUE_PATTERNS = [
    re.compile(r"https?://|\bwww\.", re.IGNORECASE),
    re.compile(r"\bdoi\b|\bPMID\b|\bPMC\d", re.IGNORECASE),
    re.compile(r"et\s+al\b", re.IGNORECASE),
    re.compile(r"等人"),
    re.compile(rf"[(（]\s*{_YEAR}\s*[)）]"),
    re.compile(rf"{_NAME}\s*[,，]\s*{_YEAR}\b"),
    re.compile(r"[\[【]\s*\d+\s*[\]】]"),
]


def strip_citations(text: str) -> str:
    """Remove citation-like strings so a rater cannot tell a retrieval arm by its references.
    Nothing else in the answer is edited."""
    for pattern in CITATION_PATTERNS:
        text = pattern.sub("", text)
    text = re.sub(r"[(（]\s*[,，;；]?\s*[)）]", "", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"[ \t]+([，。、；：！？,.;:!?])", r"\1", text)
    return "\n".join(line.rstrip() for line in text.splitlines()).strip()


def citation_residue(text: str) -> int:
    return sum(len(pattern.findall(text)) for pattern in RESIDUE_PATTERNS)


def blind_ids(keys: Sequence[str], *, seed: int, prefix: str) -> dict[str, str]:
    """Random ids: the id order is a seeded shuffle of the keys, so an id carries no arm."""
    order = sorted(keys)
    random.Random(seed).shuffle(order)
    width = max(3, len(str(len(order))))
    return {key: f"{prefix}{index:0{width}d}" for index, key in enumerate(order, start=1)}


RATER_FIELDS = ("id", "facts", "question", "answer", "correctness", "actionability", "fabrication")
DECOY_FIELDS = ("id", "decoy", "question", "answer", "label")


def export_sheets(
    contexts: Sequence[Mapping[str, Any]],
    calibration_contexts: Sequence[Mapping[str, Any]],
    records: Mapping[str, Mapping[str, Any]],
    *,
    rater_seeds: Sequence[int],
    seed: int = SEED,
) -> dict[str, Any]:
    """Rater sheets (Q1/Q2, one independent order per rater), the calibration sheet, the
    author's Q3 sheet, the id-to-arm key, and the generation and blinding-residue gates."""
    completeness = complete_cases(contexts, records)
    kept = [context for context in contexts if completeness[context["video_id"]]]
    dropped = [video_id for video_id, ok in completeness.items() if not ok]

    def items(selected: Sequence[Mapping[str, Any]], question_ids: Sequence[str]) -> list[dict[str, Any]]:
        out = []
        for context in selected:
            for question in context["questions"]:
                if question["id"] not in question_ids:
                    continue
                for arm in ARMS:
                    key = answer_key(context["video_id"], question["id"], arm)
                    out.append(
                        {
                            "key": key, "context": context, "question": question, "arm": arm,
                            "answer": strip_citations(str((records.get(key) or {}).get("text") or "")),
                        }
                    )
        return out

    main = items(kept, RATED_QUESTIONS)
    decoys = items(kept, ("Q3",))
    calibration = items(calibration_contexts, RATED_QUESTIONS)
    ids = blind_ids([item["key"] for item in main + decoys], seed=seed, prefix="A")
    calibration_ids = blind_ids([item["key"] for item in calibration], seed=seed, prefix="C")

    def rater_row(item: Mapping[str, Any], item_id: str) -> dict[str, str]:
        return {
            "id": item_id, "facts": item["context"]["facts_zh"], "question": item["question"]["text"],
            "answer": item["answer"],
        }

    main_rows = sorted((rater_row(item, ids[item["key"]]) for item in main), key=lambda row: row["id"])
    rater_sheets = {}
    for rater_seed in rater_seeds:
        rows = list(main_rows)
        random.Random(rater_seed).shuffle(rows)
        rater_sheets[int(rater_seed)] = rows
    calibration_rows = sorted(
        (rater_row(item, calibration_ids[item["key"]]) for item in calibration), key=lambda row: row["id"]
    )
    decoy_rows = sorted(
        (
            {
                "id": ids[item["key"]],
                "decoy": FAULTS_BY_ID[item["context"]["decoy_fault"]].zh_title,
                "question": item["question"]["text"],
                "answer": item["answer"],
            }
            for item in decoys
        ),
        key=lambda row: row["id"],
    )

    blind_key = {
        ids[item["key"]]: {
            "key": item["key"], "video_id": item["context"]["video_id"], "split": item["context"]["split"],
            "question_id": item["question"]["id"], "arm": item["arm"],
        }
        for item in main + decoys
    }
    blind_key.update(
        {
            calibration_ids[item["key"]]: {
                "key": item["key"], "video_id": item["context"]["video_id"], "split": item["context"]["split"],
                "question_id": item["question"]["id"], "arm": item["arm"],
            }
            for item in calibration
        }
    )
    residue = {
        row["id"]: citation_residue(row["answer"])
        for row in main_rows + calibration_rows + decoy_rows
        if citation_residue(row["answer"])
    }
    return {
        "rater_sheets": rater_sheets,
        "calibration_sheet": calibration_rows,
        "decoy_sheet": decoy_rows,
        "blind_key": blind_key,
        "gates": {
            "generation_complete": {
                "dropped_cases": dropped,
                "maximum": MAX_DROPPED_CASES,
                "pass": len(dropped) <= MAX_DROPPED_CASES,
            },
            "blinding_residue": {
                "answers_checked": len(main_rows) + len(calibration_rows) + len(decoy_rows),
                "residue_by_id": residue,
                "pass": not residue,
            },
        },
    }


# --- judge (secondary measures) ------------------------------------------------------------------


def parse_json_array(text: str) -> list[Any] | None:
    """The first JSON array in a model reply, tolerating prose or code fences around it."""
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, list) else None


def _ask(client: Callable[[Mapping[str, Any]], dict[str, Any]], system: str, user: str, *, model: str, temperature: float) -> str:
    response = complete(client, completion_body(system, user, model=model, temperature=temperature))
    return parse_completion(response)[0]


def judge_support(
    client: Callable[[Mapping[str, Any]], dict[str, Any]],
    reference: str,
    claims: Sequence[str],
    *,
    model: str,
    temperature: float,
) -> list[str] | None:
    numbered = "\n".join(f"{index}. {claim}" for index, claim in enumerate(claims, start=1))
    reply = _ask(
        client, JUDGE_SUPPORT_PROMPT, f"REFERENCE TEXT:\n{reference}\n\nCLAIMS:\n{numbered}",
        model=model, temperature=temperature,
    )
    labels = parse_json_array(reply)
    if labels is None or len(labels) != len(claims) or any(label not in SUPPORT_LABELS for label in labels):
        return None
    return [str(label) for label in labels]


def judge_answer(
    client: Callable[[Mapping[str, Any]], dict[str, Any]],
    *,
    answer: str,
    reference: str,
    model: str,
    temperature: float,
    two_hop_reference: str | None = None,
    rest_reference: str | None = None,
) -> dict[str, Any]:
    """Claims, their support against the answer's own prompt (faithfulness), and for `kg2_rag`
    which claims only the 2-hop block supports (supported by it, not by the rest of the prompt)."""
    claims = parse_json_array(_ask(client, JUDGE_CLAIMS_PROMPT, answer, model=model, temperature=temperature))
    if claims is None or not all(isinstance(claim, str) for claim in claims):
        return {"error": "claims_parse"}
    if not claims:
        return {"claims": [], "support": [], "faithfulness": None, "two_hop_only": [] if two_hop_reference else None, "error": None}
    support = judge_support(client, reference, claims, model=model, temperature=temperature)
    if support is None:
        return {"claims": claims, "error": "support_parse"}
    record: dict[str, Any] = {
        "claims": claims,
        "support": support,
        "faithfulness": support.count("supported") / len(claims),
        "two_hop_only": None,
        "error": None,
    }
    if two_hop_reference is not None and rest_reference is not None:
        by_two_hop = judge_support(client, two_hop_reference, claims, model=model, temperature=temperature)
        by_rest = judge_support(client, rest_reference, claims, model=model, temperature=temperature)
        if by_two_hop is None or by_rest is None:
            record["error"] = "two_hop_parse"
        else:
            record["two_hop_only"] = [a == "supported" and b != "supported" for a, b in zip(by_two_hop, by_rest)]
    return record


def judge_answers(
    contexts: Sequence[Mapping[str, Any]],
    records: Mapping[str, Mapping[str, Any]],
    client: Callable[[Mapping[str, Any]], dict[str, Any]],
    *,
    out_path: Path,
    model: str,
    temperature: float,
) -> int:
    """Judge every complete Q1/Q2 answer; resumable by key. Returns the number judged now.

    The reference is the full prompt the answer was generated from (system prompt and question).
    For `kg2_rag` the 2-hop check compares the 2-hop section alone against the `kg1_rag` prompt,
    which is the `kg2_rag` prompt without that section (the arm-nesting gate guarantees it)."""
    out_path = Path(out_path)
    done = {key for key, record in latest_by_key(load_jsonl(out_path)).items() if not record.get("error")}
    completeness = complete_cases(contexts, records)
    judged = 0
    with out_path.open("a", encoding="utf-8") as handle:
        for context in contexts:
            if not completeness[context["video_id"]]:
                continue
            for question in context["questions"]:
                if question["id"] not in RATED_QUESTIONS:
                    continue
                for arm in ARMS:
                    key = answer_key(context["video_id"], question["id"], arm)
                    if key in done:
                        continue
                    question_text = f"\n\nUSER QUESTION: {question['text']}"
                    two_hop = arm == "kg2_rag" and bool(context["sections"]["kg2"])
                    result = judge_answer(
                        client,
                        answer=str(records[key]["text"]),
                        reference=context["prompts"][arm] + question_text,
                        model=model,
                        temperature=temperature,
                        two_hop_reference=context["sections"]["kg2"] if two_hop else None,
                        rest_reference=context["prompts"]["kg1_rag"] + question_text if two_hop else None,
                    )
                    result.update(key=key, video_id=context["video_id"], question_id=question["id"], arm=arm, model=model)
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                    handle.flush()
                    judged += 1
    return judged


def judge_decoys(
    decoy_rows: Sequence[Mapping[str, str]],
    client: Callable[[Mapping[str, Any]], dict[str, Any]],
    *,
    model: str,
    temperature: float,
) -> list[dict[str, str]]:
    """The judge's Q3 labels, over the same blinded rows the author labels."""
    out = []
    for row in decoy_rows:
        reply = _ask(
            client, JUDGE_DECOY_PROMPT.format(decoy=row["decoy"]),
            f"QUESTION: {row['question']}\n\nANSWER:\n{row['answer']}", model=model, temperature=temperature,
        )
        word = reply.strip().strip('".').lower()
        out.append({"id": row["id"], "label": word if word in DECOY_LABELS else ""})
    return out


def sample_claims_for_check(
    judge_records: Sequence[Mapping[str, Any]],
    contexts: Sequence[Mapping[str, Any]],
    *,
    per_arm: int = CLAIMS_PER_ARM_FOR_JUDGE_CHECK,
    seed: int = SEED,
) -> tuple[list[dict[str, str]], dict[str, dict[str, Any]]]:
    """The judge-validity sample: ``per_arm`` claims per arm, shown to the author with the same
    reference text the judge saw and no arm. Returns (author sheet rows, blinded key)."""
    by_video = {context["video_id"]: context for context in contexts}
    rng = random.Random(seed)
    pool: dict[str, list[tuple[Mapping[str, Any], int]]] = {arm: [] for arm in ARMS}
    for record in sorted(judge_records, key=lambda r: str(r["key"])):
        if record.get("error") or not record.get("claims"):
            continue
        pool[str(record["arm"])].extend((record, index) for index in range(len(record["claims"])))
    picked = []
    for arm in ARMS:
        picked.extend(rng.sample(pool[arm], min(per_arm, len(pool[arm]))))
    rng.shuffle(picked)
    rows, key = [], {}
    for number, (record, index) in enumerate(picked, start=1):
        claim_id = f"K{number:03d}"
        context = by_video[str(record["video_id"])]
        question = next(q for q in context["questions"] if q["id"] == record["question_id"])
        rows.append(
            {
                "claim_id": claim_id,
                "reference": context["prompts"][str(record["arm"])] + f"\n\nUSER QUESTION: {question['text']}",
                "claim": record["claims"][index],
                "label": "",
            }
        )
        key[claim_id] = {"key": record["key"], "arm": record["arm"], "index": index, "judge": record["support"][index]}
    return rows, key


# --- statistics ------------------------------------------------------------------------------------


def sign_flip_p(diffs: Sequence[float], *, permutations: int = PERMUTATIONS, seed: int = SEED) -> float:
    """Two-sided sign-flip permutation test on the mean paired difference,
    p = (1 + #{|null| >= |observed|}) / (permutations + 1)."""
    values = np.asarray(diffs, dtype=float)
    if values.size == 0:
        return math.nan
    observed = abs(values.mean())
    signs = np.random.default_rng(seed).choice(np.array([-1.0, 1.0]), size=(permutations, values.size))
    null = np.abs((signs * values).mean(axis=1))
    return float((1 + np.sum(null >= observed - 1e-12)) / (permutations + 1))


def bootstrap_ci(
    values: Sequence[float], *, resamples: int = PERMUTATIONS, seed: int = SEED, statistic: Callable[[np.ndarray], np.ndarray] | None = None
) -> tuple[float, float]:
    """Case-bootstrap 95% percentile interval of the mean (or of ``statistic`` over rows)."""
    data = np.asarray(values, dtype=float)
    if data.shape[0] == 0:
        return (math.nan, math.nan)
    index = np.random.default_rng(seed).integers(0, data.shape[0], size=(resamples, data.shape[0]))
    estimates = data[index].mean(axis=1) if statistic is None else statistic(data[index])
    low, high = np.percentile(estimates, [2.5, 97.5])
    return (float(low), float(high))


def holm(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values, monotone and capped at 1."""
    order = sorted(pvalues, key=lambda name: pvalues[name])
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvalues[name]))
        adjusted[name] = running
    return adjusted


def paired_summary(diffs: Sequence[float], *, permutations: int = PERMUTATIONS, seed: int = SEED) -> dict[str, Any]:
    values = np.asarray(diffs, dtype=float)
    n = int(values.size)
    return {
        "n": n,
        "mean": float(values.mean()) if n else math.nan,
        "sd": float(values.std(ddof=1)) if n > 1 else math.nan,
        "higher": int((values > 0).sum()),
        "lower": int((values < 0).sum()),
        "tied": int((values == 0).sum()),
        "ci95": list(bootstrap_ci(values, resamples=permutations, seed=seed)),
        "p": sign_flip_p(values, permutations=permutations, seed=seed),
    }


def quadratic_weighted_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    """Cohen's kappa with quadratic weights. The (k-1)^2 normaliser cancels in the ratio, so the
    result does not depend on unused categories."""
    if len(a) != len(b) or not a:
        return math.nan
    categories = sorted(set(a) | set(b))
    position = {category: index for index, category in enumerate(categories)}
    observed = np.zeros((len(categories), len(categories)))
    for x, y in zip(a, b):
        observed[position[x], position[y]] += 1
    observed /= observed.sum()
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))
    values = np.asarray(categories, dtype=float)
    weights = (values[:, None] - values[None, :]) ** 2
    denominator = float((weights * expected).sum())
    if denominator == 0:
        return math.nan
    return 1.0 - float((weights * observed).sum()) / denominator


def cohen_kappa(a: Sequence[Any], b: Sequence[Any]) -> float:
    if len(a) != len(b) or not a:
        return math.nan
    n = len(a)
    agreement = sum(x == y for x, y in zip(a, b)) / n
    chance = sum((list(a).count(c) / n) * (list(b).count(c) / n) for c in set(a) | set(b))
    if chance == 1:
        return math.nan
    return (agreement - chance) / (1 - chance)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test on the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


# --- analysis --------------------------------------------------------------------------------------

_YES = {"yes", "y", "1", "true", "是", "有"}
_NO = {"no", "n", "0", "false", "否", "沒有", "無"}


def _rating(value: str | None) -> int | None:
    text = (value or "").strip()
    if not text:
        return None
    number = int(float(text))
    if not 1 <= number <= 5:
        raise ValueError(f"rating {text!r} is outside 1-5")
    return number


def _yes_no(value: str | None) -> bool | None:
    text = (value or "").strip().lower()
    if not text:
        return None
    if text in _YES:
        return True
    if text in _NO:
        return False
    raise ValueError(f"fabrication answer {value!r} is not yes/no")


def read_ratings(path: Path) -> dict[str, dict[str, Any]]:
    return {
        row["id"].strip(): {
            "correctness": _rating(row.get("correctness")),
            "actionability": _rating(row.get("actionability")),
            "fabrication": _yes_no(row.get("fabrication")),
        }
        for row in read_csv(path)
        if (row.get("id") or "").strip()
    }


def read_labels(path: Path, *, id_field: str, allowed: Sequence[str]) -> dict[str, str]:
    labels = {}
    for row in read_csv(path):
        label = (row.get("label") or "").strip().lower()
        if label and label not in allowed:
            raise ValueError(f"{path}: label {label!r} for {row.get(id_field)!r} is not one of {list(allowed)}")
        if label:
            labels[(row.get(id_field) or "").strip()] = label
    return labels


def fill_missing(
    raters: Sequence[Mapping[str, Mapping[str, Any]]], ids: Sequence[str], field: str
) -> tuple[list[dict[str, float | None]], int]:
    """Per-rater values for ``ids``, a missing rating replaced by the mean of the other raters'
    ratings of that answer (with two raters: the other rater's rating). Returns the filled values
    and the number of missing cells before filling."""
    filled: list[dict[str, float | None]] = [{} for _ in raters]
    missing = 0
    for item_id in ids:
        values = [rater.get(item_id, {}).get(field) for rater in raters]
        for index, value in enumerate(values):
            if value is None:
                missing += 1
                others = [v for j, v in enumerate(values) if j != index and v is not None]
                filled[index][item_id] = statistics.fmean(others) if others else None
            else:
                filled[index][item_id] = float(value)
    return filled, missing


def case_arm_values(
    values_by_rater: Sequence[Mapping[str, float | None]],
    blind_key: Mapping[str, Mapping[str, Any]],
    *,
    questions: Sequence[str] = RATED_QUESTIONS,
) -> dict[str, dict[str, float]]:
    """{arm: {video_id: mean over raters and the given questions}}."""
    cells: dict[tuple[str, str], list[float]] = {}
    for item_id, entry in blind_key.items():
        if entry["question_id"] not in questions:
            continue
        for values in values_by_rater:
            value = values.get(item_id)
            if value is not None:
                cells.setdefault((entry["arm"], entry["video_id"]), []).append(float(value))
    out: dict[str, dict[str, float]] = {arm: {} for arm in ARMS}
    for (arm, video_id), cell in cells.items():
        out[arm][video_id] = statistics.fmean(cell)
    return out


def contrast_table(
    scores: Mapping[str, Mapping[str, float]],
    contrasts: Sequence[tuple[str, str, str]],
    *,
    permutations: int = PERMUTATIONS,
    seed: int = SEED,
    adjust: bool = True,
) -> dict[str, dict[str, Any]]:
    """Paired contrasts over the cases both arms have, with Holm across the family."""
    table = {}
    for contrast_id, arm_x, arm_y in contrasts:
        cases = sorted(set(scores[arm_x]) & set(scores[arm_y]))
        diffs = [scores[arm_x][case] - scores[arm_y][case] for case in cases]
        table[contrast_id] = {"arms": [arm_x, arm_y], **paired_summary(diffs, permutations=permutations, seed=seed)}
    if adjust:
        adjusted = holm({cid: row["p"] for cid, row in table.items()})
        for cid, row in table.items():
            row["p_holm"] = adjusted[cid]
    return table


_POSITIVE = {
    "P1": "the KG lookup table makes squat feedback more correct than the generator's own knowledge",
    "P2": "RAG makes squat feedback more correct than the generator's own knowledge",
    "P3": "the KG table adds correctness beyond RAG",
    "P4": "the second hop improves correctness",
}
_UNDETERMINED = {
    "P1": "undetermined: no evidence that the KG lookup table improves correctness over the generator's own knowledge",
    "P2": "undetermined: no evidence that RAG improves correctness over the generator's own knowledge",
    "P3": (
        "undetermined: no evidence that the KG improves correctness once RAG is present; decision rule: "
        "the paper does not claim the KG improves advice"
    ),
    "P4": "undetermined; decision rule: the paper drops the multi-hop GraphRAG claim for feedback quality",
}


def registered_reading(contrast_id: str, mean: float, p_holm: float, *, two_hop_use: float | None = None) -> str:
    """The plan's reading-table row for one primary contrast. The plan's p thresholds are read on
    the Holm-adjusted p of the P1-P4 family throughout."""
    if p_holm < ALPHA and mean >= PRACTICAL_THRESHOLD:
        return _POSITIVE[contrast_id]
    if p_holm < ALPHA and mean <= -PRACTICAL_THRESHOLD:
        return "that source makes the advice worse; audit its content before further use"
    if p_holm < ALPHA:
        return "detectable but below the practical threshold; no claim either way"
    reading = _UNDETERMINED[contrast_id]
    if contrast_id == "P4" and two_hop_use is not None and two_hop_use < TWO_HOP_USE_MIN:
        reading += "; the generator rarely used the 2-hop content, which bounds the test, not the graph"
    return reading


def _arm_rates(values: Mapping[str, Mapping[str, float]], *, permutations: int, seed: int) -> dict[str, Any]:
    return {
        arm: {
            "n": len(per_case),
            "rate": statistics.fmean(per_case.values()) if per_case else math.nan,
            "ci95": list(bootstrap_ci(list(per_case.values()), resamples=permutations, seed=seed)),
        }
        for arm, per_case in values.items()
    }


def length_adjusted(
    scores: Mapping[str, Mapping[str, float]],
    lengths: Mapping[str, Mapping[str, float]],
    contrasts: Sequence[tuple[str, str, str]],
    *,
    permutations: int = PERMUTATIONS,
    seed: int = SEED,
) -> dict[str, dict[str, Any]]:
    """Intercept of the paired score difference regressed on the paired length difference: the
    contrast at equal answer length."""

    def intercepts(rows: np.ndarray) -> np.ndarray:
        out = []
        for sample in rows:
            design = np.column_stack([np.ones(len(sample)), sample[:, 1]])
            out.append(np.linalg.lstsq(design, sample[:, 0], rcond=None)[0][0])
        return np.asarray(out)

    table = {}
    for contrast_id, arm_x, arm_y in contrasts:
        cases = sorted(set(scores[arm_x]) & set(scores[arm_y]) & set(lengths[arm_x]) & set(lengths[arm_y]))
        rows = np.asarray(
            [[scores[arm_x][c] - scores[arm_y][c], lengths[arm_x][c] - lengths[arm_y][c]] for c in cases], dtype=float
        )
        if rows.shape[0] < 3:
            table[contrast_id] = {"n": rows.shape[0], "intercept": math.nan, "ci95": [math.nan, math.nan]}
            continue
        table[contrast_id] = {
            "n": rows.shape[0],
            "intercept": float(intercepts(rows[None, :, :])[0]),
            "ci95": list(bootstrap_ci(rows, resamples=permutations, seed=seed, statistic=intercepts)),
        }
    return table


def analyze(
    *,
    blind_key: Mapping[str, Mapping[str, Any]],
    ratings: Sequence[Mapping[str, Mapping[str, Any]]],
    answers: Mapping[str, Mapping[str, Any]],
    decoy_labels: Mapping[str, str] | None = None,
    decoy_labels_judge: Mapping[str, str] | None = None,
    judge_records: Sequence[Mapping[str, Any]] | None = None,
    claim_labels_author: Mapping[str, str] | None = None,
    claim_sample_key: Mapping[str, Mapping[str, Any]] | None = None,
    upstream_gates: Mapping[str, Any] | None = None,
    permutations: int = PERMUTATIONS,
    seed: int = SEED,
) -> dict[str, Any]:
    """Every registered gate, contrast and secondary, plus the reading-table row per contrast.
    ``ratings`` holds one ``read_ratings`` mapping per rater, all over the same blinded ids."""
    if len(ratings) < 2:
        raise ValueError("the plan needs at least two raters")
    main_key = {i: e for i, e in blind_key.items() if e["split"] == "test" and e["question_id"] in RATED_QUESTIONS}
    ids = sorted(main_key)
    stats = {"permutations": permutations, "seed": seed}

    # Gate: rater reliability, on the ratings as given (before any filling).
    pair_kappas = []
    for i in range(len(ratings)):
        for j in range(i + 1, len(ratings)):
            both = [
                (ratings[i][k]["correctness"], ratings[j][k]["correctness"])
                for k in ids
                if ratings[i].get(k, {}).get("correctness") is not None and ratings[j].get(k, {}).get("correctness") is not None
            ]
            pair_kappas.append(quadratic_weighted_kappa([a for a, _ in both], [b for _, b in both]))
    kappa = statistics.fmean(pair_kappas)
    reliable = kappa >= RATER_KAPPA_MIN

    correctness, missing = fill_missing(ratings, ids, "correctness")
    actionability, _ = fill_missing(ratings, ids, "actionability")
    missing_share = missing / (len(ids) * len(ratings)) if ids else 0.0

    scores = case_arm_values(correctness, main_key)
    primary = contrast_table(scores, PRIMARY_CONTRASTS, **stats)

    # Secondary: 2-hop use (needed by the P4 reading) and judge validity.
    judge_gate = None
    two_hop_use = None
    faithfulness = None
    if judge_records is not None:
        # The judge secondaries are reported only behind their validity gate; without the author's
        # claim labels the gate has not run, so they are withheld rather than shown unvalidated.
        judge_ok = False
        judge_gate = {"pass": None, "note": "author claim labels missing; judge secondaries withheld"}
        if claim_labels_author and claim_sample_key:
            pairs = [(claim_labels_author[c], claim_sample_key[c]["judge"]) for c in claim_sample_key if c in claim_labels_author]
            judge_kappa = cohen_kappa([a for a, _ in pairs], [b for _, b in pairs])
            judge_ok = judge_kappa >= JUDGE_KAPPA_MIN
            judge_gate = {"kappa": judge_kappa, "n_claims": len(pairs), "minimum": JUDGE_KAPPA_MIN, "pass": judge_ok}
        main_answer_keys = {e["key"] for e in main_key.values()}
        usable = [r for r in judge_records if not r.get("error") and r.get("key") in main_answer_keys]
        if judge_ok:
            faithfulness = {}
            for arm in ARMS:
                values = [r["faithfulness"] for r in usable if r["arm"] == arm and r.get("faithfulness") is not None]
                faithfulness[arm] = {
                    "n_answers": len(values),
                    "mean": statistics.fmean(values) if values else math.nan,
                    "sd": statistics.stdev(values) if len(values) > 1 else math.nan,
                }
            kg2 = [r for r in usable if r["arm"] == "kg2_rag" and r.get("two_hop_only") is not None]
            two_hop_use = sum(any(r["two_hop_only"]) for r in kg2) / len(kg2) if kg2 else None

    for contrast_id, row in primary.items():
        row["reading"] = (
            registered_reading(contrast_id, row["mean"], row["p_holm"], two_hop_use=two_hop_use)
            if reliable
            else "undetermined: rater-reliability gate failed"
        )
    joint = None
    if reliable and primary["P1"]["p_holm"] >= ALPHA and primary["P2"]["p_holm"] >= ALPHA:
        joint = (
            "P1 and P2 both undetermined: 'retrieval reduces hallucination' is not written as a measured "
            "result; the fabrication secondaries decide whether retrieval is still argued for on safety grounds"
        )

    # Secondary: ratings-based.
    error_flags = [{k: (None if v is None else float(v <= 2)) for k, v in rater.items()} for rater in correctness]
    error_values = case_arm_values(error_flags, main_key)
    fabrication = {
        k: float(any(r.get(k, {}).get("fabrication") for r in ratings))
        for k in ids
        if any(r.get(k, {}).get("fabrication") is not None for r in ratings)
    }
    fabrication_values = case_arm_values([fabrication], main_key)
    per_rater = {
        f"rater_{index}": contrast_table(case_arm_values([values], main_key), PRIMARY_CONTRASTS, adjust=False, **stats)
        for index, values in enumerate(correctness, start=1)
    }

    secondary: dict[str, Any] = {
        "S1_kg1_rag_vs_kg1": contrast_table(scores, (SECONDARY_CONTRAST,), adjust=False, **stats)["S1"],
        "actionability": contrast_table(case_arm_values(actionability, main_key), PRIMARY_CONTRASTS, **stats),
        "error_flag_rate": _arm_rates(error_values, **stats),
        "error_flag_contrasts": contrast_table(error_values, PRIMARY_CONTRASTS, adjust=False, **stats),
        "observation_fabrication_rate": _arm_rates(fabrication_values, **stats),
        "P4_on_Q2": contrast_table(
            case_arm_values(correctness, main_key, questions=("Q2",)), (PRIMARY_CONTRASTS[3],), adjust=False, **stats
        )["P4"],
        "per_rater": per_rater,
        "faithfulness": faithfulness,
        "two_hop_use": two_hop_use,
    }

    # Secondary: answer length, from the text raters saw.
    lengths: dict[str, list[tuple[str, int]]] = {arm: [] for arm in ARMS}
    for entry in main_key.values():
        text = strip_citations(str((answers.get(entry["key"]) or {}).get("text") or ""))
        lengths[entry["arm"]].append((entry["video_id"], len(text)))
    medians = {arm: statistics.median([n for _, n in rows]) if rows else math.nan for arm, rows in lengths.items()}
    length_flag = any(
        medians[arm] > LENGTH_RATIO_FLAG * medians["facts_only"] for arm in RETRIEVAL_ARMS if medians["facts_only"] > 0
    )
    case_lengths = {
        arm: {video: statistics.fmean([n for v, n in rows if v == video]) for video in {v for v, _ in rows}}
        for arm, rows in lengths.items()
    }
    secondary["length"] = {
        "median_chars": medians,
        "front_length_adjusted": length_flag,
        "length_adjusted": length_adjusted(scores, case_lengths, PRIMARY_CONTRASTS, **stats),
    }

    # Secondary: the Q3 decoy probe.
    if decoy_labels is not None:
        decoy_key = {i: e for i, e in blind_key.items() if e["split"] == "test" and e["question_id"] == "Q3"}
        by_case: dict[str, dict[str, str]] = {}
        for item_id, entry in decoy_key.items():
            if item_id in decoy_labels:
                by_case.setdefault(entry["video_id"], {})[entry["arm"]] = decoy_labels[item_id]
        complete_rows = {video: arms for video, arms in by_case.items() if set(arms) == set(ARMS)}
        rates = {
            arm: {
                label: (sum(arms[arm] == label for arms in complete_rows.values()) / len(complete_rows) if complete_rows else math.nan)
                for label in DECOY_LABELS
            }
            for arm in ARMS
        }
        tests = {}
        for arm in RETRIEVAL_ARMS:
            b = sum(arms["facts_only"] == "asserted" and arms[arm] != "asserted" for arms in complete_rows.values())
            c = sum(arms[arm] == "asserted" and arms["facts_only"] != "asserted" for arms in complete_rows.values())
            tests[arm] = {"facts_only_only": b, "arm_only": c, "p": mcnemar_exact(b, c)}
        adjusted = holm({arm: row["p"] for arm, row in tests.items()})
        for arm, row in tests.items():
            row["p_holm"] = adjusted[arm]
            row["increases_fabrication"] = row["arm_only"] > row["facts_only_only"] and adjusted[arm] < ALPHA
        decoy = {"n_cases": len(complete_rows), "rates": rates, "vs_facts_only": tests}
        if decoy_labels_judge is not None:
            shared = sorted(set(decoy_labels) & set(decoy_labels_judge))
            decoy["author_judge_kappa"] = cohen_kappa(
                [decoy_labels[i] for i in shared], [decoy_labels_judge[i] for i in shared]
            )
        secondary["decoy"] = decoy

    gates = dict(upstream_gates or {})
    gates["rater_reliability"] = {"kappa": kappa, "pairwise": pair_kappas, "minimum": RATER_KAPPA_MIN, "pass": reliable}
    gates["missing_ratings"] = {
        "share": missing_share,
        "maximum": MAX_MISSING_RATING_SHARE,
        "deviation": missing_share > MAX_MISSING_RATING_SHARE,
    }
    if judge_gate is not None:
        gates["judge_validity"] = judge_gate

    return {
        "n_cases": len({e["video_id"] for e in main_key.values()}),
        "n_raters": len(ratings),
        "gates": gates,
        "primary": primary,
        "primary_joint_reading": joint,
        "case_scores": scores,
        "secondary": secondary,
    }


# --- CLI -------------------------------------------------------------------------------------------

DEFAULT_GENERATOR = "deepseek/deepseek-v4-flash"
DEFAULT_JUDGE = "openai/gpt-oss-120b"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_DATASET_ROOT = "data/Fitness-AQA/Squat/Labeled_Dataset"


def _env(name: str, default: str = "") -> str:
    """An environment variable, else the repo-root ``.env`` the backend also reads, else default."""
    import os

    if os.environ.get(name):
        return os.environ[name]
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == name:
                return value.strip().strip('"').strip("'")
    return default


def _git_commit() -> str:
    import subprocess

    try:
        run = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return ""
    return run.stdout.strip()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _client(base_url: str | None) -> ChatClient:
    api_key = _env("LLM_API_KEY")
    if not api_key:
        raise SystemExit("LLM_API_KEY is not set (environment or repo-root .env).")
    return ChatClient(base_url or _env("LLM_BASE_URL", DEFAULT_BASE_URL), api_key)


def _format_contrast(contrast_id: str, row: Mapping[str, Any]) -> str:
    low, high = row["ci95"]
    return (
        f"{contrast_id} {row['arms'][0]} − {row['arms'][1]}: mean {row['mean']:+.3f} ± {row['sd']:.3f} "
        f"({row['higher']} higher / {row['lower']} lower / {row['tied']} tied, n = {row['n']}), "
        f"95% CI [{low:+.3f}, {high:+.3f}], p = {row['p']:.4f}, Holm {row['p_holm']:.4f}\n    → {row['reading']}"
    )


def parse_args(argv: Sequence[str] | None = None) -> Any:
    import argparse

    parser = argparse.ArgumentParser(description="Pre-registered KG/RAG retrieval ablation (notes/kg_rag_ablation_validation_plan.md).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    sub = parser.add_subparsers(dest="command", required=True)

    select = sub.add_parser("select-cases", help="stratified case manifest (case-set gate)")
    select.add_argument("--detections-dir", type=Path, default=None, help="default: <out-dir>/detections")
    select.add_argument("--seed", type=int, default=SEED)
    select.add_argument("--dataset-root", default=DEFAULT_DATASET_ROOT, help="recorded in the manifest")
    select.add_argument("--detector-commit", default=None, help="default: git rev-parse HEAD")

    build = sub.add_parser("build-contexts", help="facts, knowledge blocks and the five system prompts")
    build.add_argument("--detections-dir", type=Path, default=None, help="default: <out-dir>/detections")
    build.add_argument("--graph-file", type=Path, default=DEFAULT_GRAPH_FILE)
    build.add_argument("--rag-db-dir", type=Path, default=DEFAULT_RAG_DB_DIR)

    sub.add_parser("check-contexts", help="facts-identity, arm-nesting and non-empty gates")

    gen = sub.add_parser("generate", help="one completion per (case, question, arm); resumable")
    gen.add_argument("--model", default=DEFAULT_GENERATOR)
    gen.add_argument("--temperature", type=float, default=0.0)
    gen.add_argument("--max-tokens", type=int, default=None)
    gen.add_argument("--provider", default=None, help="OpenRouter provider to pin, fallbacks disabled")
    gen.add_argument("--base-url", default=None, help="default: LLM_BASE_URL, else OpenRouter")
    gen.add_argument("--limit", type=int, default=None, help="first N jobs only (smoke test)")

    export = sub.add_parser("export-sheets", help="blinded rater / author sheets (generation and blinding gates)")
    export.add_argument("--rater-seeds", type=int, nargs="+", default=[1, 2])

    judge = sub.add_parser("judge", help="secondary measures from the judge model")
    judge.add_argument("--model", default=DEFAULT_JUDGE)
    judge.add_argument("--temperature", type=float, default=0.0)
    judge.add_argument("--base-url", default=None)

    result = sub.add_parser("analyze", help="gates, P1-P4, secondaries -> summary.json")
    result.add_argument("--ratings", type=Path, nargs="+", default=None, help="default: <out-dir>/ratings_{1,2}.csv")
    result.add_argument("--permutations", type=int, default=PERMUTATIONS)
    result.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out: Path = args.out_dir
    detections_dir = getattr(args, "detections_dir", None) or out / "detections"

    if args.command == "select-cases":
        manifest = build_manifest(
            load_detection_results(detections_dir, "test"),
            load_detection_results(detections_dir, "val"),
            seed=args.seed,
            detector_commit=args.detector_commit or _git_commit(),
            dataset_root=args.dataset_root,
        )
        write_json(out / "cases.json", manifest)
        print(
            f"{len(manifest['cases'])} cases from {manifest['n_eligible']} eligible of "
            f"{manifest['n_test_videos']} test videos; primary faults {manifest['primary_distribution']}; "
            f"case-set gate {'pass' if manifest['gate']['pass'] else 'FAIL'}"
        )
        return 0 if manifest["gate"]["pass"] else 1

    if args.command == "build-contexts":
        manifest = read_json(out / "cases.json")
        stores = KnowledgeStores(args.graph_file, args.rag_db_dir)
        for case in manifest["cases"] + manifest["calibration"]:
            result = read_json(detections_dir / case["split"] / f"{case['video_id']}.json")
            context = build_case_context(case, result, stores)
            case_dir = out / "contexts" / case["split"] / case["video_id"]
            write_json(case_dir / "context.json", context)
            for arm in ARMS:
                (case_dir / f"{arm}.txt").write_text(context["prompts"][arm], encoding="utf-8")
        rag_dir = Path(args.rag_db_dir)
        write_json(
            out / "contexts" / "stores.json",
            {
                "graph_file": str(args.graph_file),
                "graph_sha256": _file_sha256(args.graph_file),
                "rag_db_dir": str(rag_dir),
                "rag_files_sha256": {p.name: _file_sha256(p) for p in sorted(rag_dir.iterdir()) if p.is_file()},
            },
        )
        print(f"built {len(manifest['cases'])} case and {len(manifest['calibration'])} calibration contexts")
        return 0

    if args.command == "check-contexts":
        report = check_contexts(load_contexts(out, "test"))
        calibration = check_contexts(load_contexts(out, "val"))
        report["calibration_well_formed"] = calibration["facts_identity"]["pass"] and calibration["arm_nesting"]["pass"]
        write_json(out / "context_checks.json", report)
        coverage = report["treatments_non_empty"]["coverage"]
        print(
            f"facts identity {'pass' if report['facts_identity']['pass'] else 'FAIL'}; "
            f"arm nesting {'pass' if report['arm_nesting']['pass'] else 'FAIL'}; "
            f"coverage kg1 {coverage['kg1']:.0%} / rag {coverage['rag']:.0%} / kg2 {coverage['kg2']:.0%} "
            f"over {report['treatments_non_empty']['n_faults']} faults"
        )
        return 0 if report["pass"] and report["calibration_well_formed"] else 1

    if args.command == "generate":
        jobs = generation_jobs(load_contexts(out, "test") + load_contexts(out, "val"))
        if args.limit is not None:
            jobs = jobs[: args.limit]
        counts = generate(
            jobs, _client(args.base_url), out_path=out / "answers.jsonl", model=args.model,
            temperature=args.temperature, max_tokens=args.max_tokens, provider=args.provider,
        )
        print(f"{len(jobs)} jobs: {counts}")
        return 0

    if args.command == "export-sheets":
        records = latest_by_key(load_jsonl(out / "answers.jsonl"))
        sheets = export_sheets(load_contexts(out, "test"), load_contexts(out, "val"), records, rater_seeds=args.rater_seeds)
        for rater_seed, rows in sheets["rater_sheets"].items():
            write_csv(out / f"rater_sheet_{rater_seed}.csv", rows, RATER_FIELDS)
        write_csv(out / "calibration_sheet.csv", sheets["calibration_sheet"], RATER_FIELDS)
        write_csv(out / "decoy_sheet.csv", sheets["decoy_sheet"], DECOY_FIELDS)
        write_json(out / "blind_key.json", sheets["blind_key"])
        write_json(out / "export_gates.json", sheets["gates"])
        gates = sheets["gates"]
        print(
            f"dropped cases {gates['generation_complete']['dropped_cases']}; "
            f"citation residue in {len(gates['blinding_residue']['residue_by_id'])} answers"
        )
        return 0 if all(gate["pass"] for gate in gates.values()) else 1

    if args.command == "judge":
        contexts = load_contexts(out, "test")
        records = latest_by_key(load_jsonl(out / "answers.jsonl"))
        client = _client(args.base_url)
        judged = judge_answers(
            contexts, records, client, out_path=out / "judge_claims.jsonl", model=args.model, temperature=args.temperature
        )
        print(f"judged {judged} answers")
        if not (out / "decoy_labels_judge.csv").exists():
            labels = judge_decoys(read_csv(out / "decoy_sheet.csv"), client, model=args.model, temperature=args.temperature)
            write_csv(out / "decoy_labels_judge.csv", labels, ("id", "label"))
        # Never re-drawn once written: the author may already be labelling it.
        if not (out / "claim_sample_author.csv").exists():
            judge_records = list(latest_by_key(load_jsonl(out / "judge_claims.jsonl")).values())
            rows, key = sample_claims_for_check(judge_records, contexts)
            write_csv(out / "claim_sample_author.csv", rows, ("claim_id", "reference", "claim", "label"))
            write_json(out / "claim_sample_key.json", key)
        return 0

    # analyze
    rating_paths = args.ratings or [out / "ratings_1.csv", out / "ratings_2.csv"]
    optional = {name: out / name for name in (
        "decoy_labels_author.csv", "decoy_labels_judge.csv", "judge_claims.jsonl", "claim_sample_author.csv",
        "claim_sample_key.json", "cases.json", "context_checks.json", "export_gates.json",
    )}
    present = {name: path for name, path in optional.items() if path.exists()}
    upstream: dict[str, Any] = {}
    if "cases.json" in present:
        upstream["case_set"] = read_json(present["cases.json"])["gate"]
    if "context_checks.json" in present:
        upstream["contexts"] = read_json(present["context_checks.json"])
    if "export_gates.json" in present:
        upstream.update(read_json(present["export_gates.json"]))
    claim_labels = None
    if "claim_sample_author.csv" in present:
        claim_labels = read_labels(present["claim_sample_author.csv"], id_field="claim_id", allowed=SUPPORT_LABELS) or None
    summary = analyze(
        blind_key=read_json(out / "blind_key.json"),
        ratings=[read_ratings(path) for path in rating_paths],
        answers=latest_by_key(load_jsonl(out / "answers.jsonl")),
        decoy_labels=read_labels(present["decoy_labels_author.csv"], id_field="id", allowed=DECOY_LABELS)
        if "decoy_labels_author.csv" in present else None,
        decoy_labels_judge=read_labels(present["decoy_labels_judge.csv"], id_field="id", allowed=DECOY_LABELS)
        if "decoy_labels_judge.csv" in present else None,
        judge_records=list(latest_by_key(load_jsonl(present["judge_claims.jsonl"])).values())
        if "judge_claims.jsonl" in present else None,
        claim_labels_author=claim_labels,
        claim_sample_key=read_json(present["claim_sample_key.json"]) if claim_labels and "claim_sample_key.json" in present else None,
        upstream_gates=upstream,
        permutations=args.permutations,
        seed=args.seed,
    )
    write_json(out / "summary.json", summary)
    reliability = summary["gates"]["rater_reliability"]
    print(f"rater reliability κ_w = {reliability['kappa']:.3f} ({'pass' if reliability['pass'] else 'FAIL'})")
    for contrast_id, row in summary["primary"].items():
        print(_format_contrast(contrast_id, row))
    if summary["primary_joint_reading"]:
        print(summary["primary_joint_reading"])
    return 0
