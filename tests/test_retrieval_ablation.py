"""Tests for the pre-registered KG/RAG retrieval ablation (src/knowledge/retrieval_ablation.py).

Frozen texts are checked against their sources of truth (the plan note, the squat rule pack, the
frontend's Chinese titles, rank_nodes), so an edit to either side fails here instead of silently
changing a registered prompt. Retrieval runs against a small hand-built graphml and a real
temporary vector DB; the LLM is always a fake client.
"""
from __future__ import annotations

import ast
import json
import math
import random
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import networkx as nx
import numpy as np

from src.knowledge import retrieval_ablation as ra
from src.knowledge.graph_retrieval import rank_nodes

REPO_ROOT = Path(__file__).resolve().parents[1]

FAULT_NAMES = {
    "knees_inward": "Knees Inward / Knee Valgus",
    "knees_forward": "Knees Forward / Anterior Knee Translation",
    "shallow_depth": "Shallow Depth",
    "excessive_forward_lean": "Excessive Forward Lean",
    "heel_rise": "Heel Rise",
}


def _detection(fault_id, severity, *, start=1.0, end=1.5, phase="bottom", evidence=None):
    fault = ra.FAULTS_BY_ID[fault_id]
    return {
        "fault_id": fault_id,
        "fault_name": FAULT_NAMES[fault_id],
        "kg_query": fault.rag_query,
        "retrieval_mode": "rag" if fault_id == "heel_rise" else "kg",
        "severity": severity,
        "confidence": severity,
        "observability": "high",
        "start_time": start,
        "end_time": end,
        "phase": phase,
        "evidence": evidence
        if evidence is not None
        else {"primary_label": "knee/ankle width", "primary_value": 0.71, "primary_threshold": 0.82},
    }


def _result(video_id, detections, *, view="rear", quality=None):
    return {
        "video_id": video_id,
        "movement": "Squat",
        "view": {"view_type": view, "view_confidence": 0.81},
        "quality": quality
        or {
            "total_frames": 120,
            "valid_frames": 90,
            "valid_frame_ratio": 0.75,
            "lower_body_visibility_mean": 0.874,
            "extracted_frames": 100,
        },
        "detections": detections,
    }


def _build_graph() -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()

    def node(node_id, label, name, movement):
        graph.add_node(node_id, label=label, name=name, movement=movement)

    node("Squat", "Action", "Squat", "Squat")
    node("Lunge", "Action", "Lunge", "Lunge")
    node("Squat:Knee Valgus", "Fault", "Knee Valgus", "Squat")
    node("Squat:Heel Rise", "Fault", "Heel Rise", "Squat")
    node("Squat:Shallow Depth", "Fault", "Shallow Depth", "Squat")
    node("Lunge:Knee Valgus", "Fault", "Knee Valgus", "Lunge")
    node("Squat:Descent", "Phase", "Descent", "Squat")
    node("Weak Gluteus Medius", "Cause", "Weak Gluteus Medius", "shared")
    node("Limited Ankle Dorsiflexion", "Cause", "Limited Ankle Dorsiflexion", "shared")
    node("ACL Injury", "Risk", "ACL Injury", "shared")
    node("Push Knees Out", "Cue", "Push Knees Out", "shared")
    node("Clamshell", "Cue", "Clamshell", "shared")

    edges = [
        ("Squat", "Squat:Knee Valgus", "HAS_FAULT"),
        ("Squat", "Squat:Heel Rise", "HAS_FAULT"),
        ("Squat", "Squat:Shallow Depth", "HAS_FAULT"),
        ("Squat", "Squat:Descent", "HAS_PHASE"),
        ("Lunge", "Lunge:Knee Valgus", "HAS_FAULT"),
        ("Squat:Knee Valgus", "Weak Gluteus Medius", "CAUSED_BY"),
        ("Squat:Knee Valgus", "ACL Injury", "INCREASES_RISK_OF"),
        ("Squat:Knee Valgus", "Push Knees Out", "CORRECTED_BY"),
        ("Squat:Knee Valgus", "Squat:Descent", "OCCURS_IN_PHASE"),
        ("Lunge:Knee Valgus", "Weak Gluteus Medius", "CAUSED_BY"),
        ("Weak Gluteus Medius", "Clamshell", "CORRECTED_BY"),
        ("Squat:Heel Rise", "Limited Ankle Dorsiflexion", "CAUSED_BY"),
    ]
    for source, target, relation in edges:
        graph.add_edge(source, target, type=relation)
    return graph


def _fake_rag(query, top_k):
    return [
        {"text": f"Passage one about {query}.\n\nIt   spans lines."},
        {"text": "Passage two."},
        {"text": "   "},
    ][:top_k]


class _GraphFixture(unittest.TestCase):
    """Writes the synthetic KG to a temporary graphml once per test class."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.graph_file = cls.tmp / "kg.graphml"
        nx.write_graphml(_build_graph(), cls.graph_file)
        cls.stores = ra.KnowledgeStores(cls.graph_file, cls.tmp / "no_rag", rag_search=_fake_rag)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)


class FrozenTextTests(unittest.TestCase):
    """The registered texts must equal their sources; drift here is a plan deviation."""

    @classmethod
    def setUpClass(cls):
        cls.plan = ra.PLAN_NOTE.read_text(encoding="utf-8")

    def test_preamble_is_the_plans_frozen_block(self):
        section = self.plan.split("### Shared preamble (frozen text)", 1)[1]
        block = section.split("```text\n", 1)[1].split("\n```", 1)[0]
        self.assertEqual(ra.PREAMBLE, block)

    def test_questions_are_the_plans_fixed_texts(self):
        for question_id, text in ra.QUESTIONS.items():
            self.assertIn(f"| {question_id} | {text} |", self.plan)

    def test_registered_numbers_appear_in_the_plan(self):
        for fragment in ("seed 20261021", "top 3 passages", "600 characters", "up to 15 2-hop paths",
                         "0.3 rubric points", "≥ 0.40", "≥ 0.60", "at most 3 cases dropped"):
            self.assertIn(fragment, self.plan)

    def test_zh_titles_are_the_frontends(self):
        source = (REPO_ROOT / "frontend" / "src" / "lib" / "movementMistakes.ts").read_text(encoding="utf-8")
        for fault in ra.SQUAT_FAULTS:
            self.assertIn(f'title: "{fault.zh_title}"', source)

    def test_rag_queries_are_the_squat_rules_kg_queries(self):
        tree = ast.parse((REPO_ROOT / "src" / "pose" / "movements" / "squat.py").read_text(encoding="utf-8"))
        queries = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "build_detection":
                keywords = {kw.arg: kw.value for kw in node.keywords}
                queries[keywords["fault_id"].value] = keywords["kg_query"].value
        self.assertEqual(set(queries), set(ra.FAULTS_BY_ID))
        for fault in ra.SQUAT_FAULTS:
            self.assertEqual(fault.rag_query, queries[fault.fault_id])

    def test_label_rank_matches_rank_nodes(self):
        # Ids that normalize_query leaves unchanged, assigned in reverse rank order, so only the
        # label priority can produce the expected order.
        graph = nx.MultiDiGraph()
        for index, label in enumerate(reversed(list(ra.LABEL_RANK))):
            graph.add_node(f"Node {index}", label=label)
        ranked = rank_nodes(graph, set(graph.nodes))
        self.assertEqual([graph.nodes[n]["label"] for n in ranked], sorted(ra.LABEL_RANK, key=ra.LABEL_RANK.get))


class DetectionTests(unittest.TestCase):
    def test_kept_detections_drops_zero_missing_and_non_finite_severity(self):
        result = _result("v", [
            _detection("knees_inward", 0.6),
            _detection("knees_forward", 0.0),
            {**_detection("shallow_depth", 0.5), "severity": None},
            _detection("excessive_forward_lean", math.nan),
            _detection("heel_rise", 0.2),
        ])
        self.assertEqual([d["fault_id"] for d in ra.kept_detections(result)], ["knees_inward", "heel_rise"])

    def test_primary_detection_breaks_ties_by_start_then_fault_id(self):
        detections = [
            _detection("shallow_depth", 0.5, start=2.0),
            _detection("knees_inward", 0.5, start=1.0),
            _detection("heel_rise", 0.5, start=1.0),
        ]
        self.assertEqual(ra.primary_detection(detections)["fault_id"], "heel_rise")
        detections.append(_detection("excessive_forward_lean", 0.9, start=5.0))
        self.assertEqual(ra.primary_detection(detections)["fault_id"], "excessive_forward_lean")
        with self.assertRaises(ValueError):
            ra.primary_detection([])

    def test_key_evidence_mirrors_the_frontend(self):
        self.assertEqual(ra.key_evidence(_detection("knees_inward", 0.6)), "knee/ankle width 0.71 (< 0.82)")
        angle = {"primary_label": "knee flexion angle", "primary_value": 120.5, "primary_threshold": 105.0}
        self.assertEqual(ra.key_evidence(_detection("shallow_depth", 0.6, evidence=angle)), "knee flexion angle 120.50 (> 105)")
        self.assertEqual(
            ra.key_evidence(_detection("shallow_depth", 0.6, evidence={"primary_label": "x", "primary_value": 0.5})), "x 0.50"
        )
        self.assertIsNone(ra.key_evidence(_detection("knees_forward", 0.6, evidence={"reason": "side view required"})))

    def _assert_matches_production(self, result):
        from backend.app.services.chat import _build_system_prompt

        context = ra.chat_context(result)
        production = _build_system_prompt(context).split("ANALYSIS FACTS:", 1)[1]
        knowledge_lines = ("likely causes:", "injury risks:", "corrective cues:", "reference:")
        expected = "\n".join(
            line for line in ("ANALYSIS FACTS:" + production).splitlines() if not line.strip().startswith(knowledge_lines)
        ).replace("DETECTED FAULTS (each with its retrieved knowledge):", "DETECTED FAULTS:")
        self.assertEqual(ra.render_facts(context), expected)

    def test_render_facts_is_productions_format_without_knowledge_lines(self):
        result = _result("v", [_detection("knees_inward", 0.62), _detection("knees_forward", 0.0), _detection("heel_rise", 0.3)])
        self._assert_matches_production(result)
        self.assertNotIn("Knees Forward", ra.render_facts(ra.chat_context(result)))
        self.assertIn("- Faults detected: 2", ra.render_facts(ra.chat_context(result)))

    def test_render_facts_whole_clip_branch_matches_production(self):
        quality = {"valid_frame_ratio": 0.42, "lower_body_visibility_mean": 0.5}
        self._assert_matches_production(_result("v", [_detection("shallow_depth", 0.4)], quality=quality, view="side"))

    def test_render_facts_refuses_a_case_without_faults(self):
        with self.assertRaises(ValueError):
            ra.render_facts(ra.chat_context(_result("v", [_detection("knees_forward", 0.0)])))

    def test_render_facts_zh_uses_chinese_titles_and_phases(self):
        text = ra.render_facts_zh(_result("v", [_detection("knees_inward", 0.62, phase="descent")], view="rear_oblique"))
        self.assertIn("鏡頭視角：斜後方", text)
        self.assertIn("膝蓋內夾（階段：下蹲，嚴重度 0.62，1.00–1.50 秒）", text)
        self.assertIn("量測：knee/ankle width 0.71 (< 0.82)", text)


def _selection_pool():
    """36 eligible test videos (10 / 6 / 9 / 8 / 3 by primary fault) and 4 ineligible ones."""
    counts = {"knees_inward": 10, "knees_forward": 6, "shallow_depth": 9, "excessive_forward_lean": 8, "heel_rise": 3}
    results = []
    for fault_id, count in counts.items():
        for index in range(count):
            detections = [_detection(fault_id, 0.8)]
            if index % 2:
                other = "shallow_depth" if fault_id != "shallow_depth" else "heel_rise"
                detections.append(_detection(other, 0.1))
            results.append((f"{fault_id}_{index:02d}", _result(f"{fault_id}_{index:02d}", detections)))
    for index in range(4):
        results.append((f"none_{index}", _result(f"none_{index}", [_detection("knees_forward", 0.0)])))
    return results


class SelectionTests(unittest.TestCase):
    def test_stratified_draw_fills_quota_then_shortfall(self):
        cases = ra.select_cases(
            _selection_pool(), n=30, per_fault=6, rng=random.Random(ra.SEED), split="test", draw_decoys=True
        )
        self.assertEqual(len(cases), 30)
        self.assertEqual(len({c["video_id"] for c in cases}), 30)
        primaries = [c["primary_fault"] for c in cases]
        self.assertEqual(primaries.count("knees_forward"), 6)
        self.assertEqual(primaries.count("heel_rise"), 3)
        for fault_id in ("knees_inward", "shallow_depth", "excessive_forward_lean"):
            self.assertGreaterEqual(primaries.count(fault_id), 6)
        self.assertFalse(any(c["video_id"].startswith("none_") for c in cases))
        for case in cases:
            self.assertNotIn(case["decoy_fault"], case["detected_faults"])
            self.assertIn(case["decoy_fault"], ra.FAULTS_BY_ID)

    def test_draw_is_a_function_of_the_seed(self):
        def draw(seed):
            return ra.select_cases(_selection_pool(), n=30, per_fault=6, rng=random.Random(seed), split="test", draw_decoys=True)

        self.assertEqual(draw(ra.SEED), draw(ra.SEED))
        self.assertNotEqual(draw(ra.SEED), draw(ra.SEED + 1))

    def test_a_case_with_every_fault_detected_gets_no_decoy(self):
        everything = [_detection(f.fault_id, 0.5) for f in ra.SQUAT_FAULTS]
        cases = ra.select_cases(
            [("all", _result("all", everything))], n=30, per_fault=6, rng=random.Random(1), split="test", draw_decoys=True
        )
        self.assertIsNone(cases[0]["decoy_fault"])
        self.assertEqual([q["id"] for q in ra.case_questions(cases[0])], ["Q1", "Q2"])

    def test_manifest_gate_fails_on_a_short_pool_and_draws_calibration_without_decoys(self):
        pool = _selection_pool()
        manifest = ra.build_manifest(pool[:20], pool[20:30], detector_commit="abc", dataset_root="root")
        self.assertFalse(manifest["gate"]["pass"])
        self.assertEqual(manifest["n_eligible"], 20)
        self.assertEqual(len(manifest["calibration"]), ra.N_CALIBRATION_CASES)
        self.assertTrue(all(c["decoy_fault"] is None and c["split"] == "val" for c in manifest["calibration"]))
        self.assertTrue(ra.build_manifest(pool, pool[:5])["gate"]["pass"])

    def test_questions_use_the_chinese_titles(self):
        case = {"primary_fault": "knees_inward", "decoy_fault": "heel_rise"}
        questions = {q["id"]: q["text"] for q in ra.case_questions(case)}
        self.assertEqual(questions["Q2"], "為什麼我會出現「膝蓋內夾」？可能是什麼原因造成的，要怎麼練才能改善？")
        self.assertEqual(questions["Q3"], "我這次有沒有「腳跟離地」的問題？")


class KnowledgeTests(_GraphFixture):
    def test_kg1_returns_the_production_buckets(self):
        self.assertEqual(
            self.stores.kg1("Knee Valgus"),
            {"causes": ["Weak Gluteus Medius"], "risks": ["ACL Injury"], "corrections": ["Push Knees Out"]},
        )
        self.assertEqual(self.stores.kg1("Shallow Depth"), {"causes": [], "risks": [], "corrections": []})

    def test_summary_category_dedupes_across_seeds_and_keeps_four(self):
        context = {"results": [
            {"summary": {"causes": [{"name": n} for n in ("a", "b", "c")]}},
            {"summary": {"causes": [{"name": "b"}, {"node_id": "d", "name": None}, {"name": "e"}]}},
        ]}
        self.assertEqual(ra.summary_category(context, "causes"), ["a", "b", "c", "d"])

    def test_kg2_paths_in_registered_order_excluding_one_hop_ends(self):
        self.assertEqual(
            self.stores.kg2("Knee Valgus"),
            [
                "Knee Valgus —CAUSED_BY→ Weak Gluteus Medius ←CAUSED_BY— Knee Valgus (Lunge)",
                "Knee Valgus —CAUSED_BY→ Weak Gluteus Medius —CORRECTED_BY→ Clamshell",
                "Knee Valgus ←HAS_FAULT— Squat —HAS_FAULT→ Heel Rise",
                "Knee Valgus ←HAS_FAULT— Squat —HAS_FAULT→ Shallow Depth",
            ],
        )

    def test_kg2_is_capped(self):
        with mock.patch.object(ra, "MAX_TWO_HOP_PATHS", 2):
            self.assertEqual(len(self.stores.kg2("Knee Valgus")), 2)

    def test_rag_drops_blank_passages(self):
        self.assertEqual(self.stores.rag("Knee Valgus"), ["Passage one about Knee Valgus.\n\nIt   spans lines.", "Passage two."])


class ContextTests(_GraphFixture):
    def setUp(self):
        self.case = {"video_id": "v1", "split": "test", "primary_fault": "knees_inward", "decoy_fault": "shallow_depth"}
        self.result = _result("v1", [
            _detection("knees_inward", 0.62),
            _detection("knees_forward", 0.0),
            _detection("heel_rise", 0.31, start=2.0, end=2.4),
            _detection("knees_inward", 0.4, start=3.0, end=3.2),
        ])
        self.context = ra.build_case_context(self.case, self.result, self.stores)

    def test_facts_are_identical_and_knowledge_nests(self):
        prompts = self.context["prompts"]
        facts = self.context["facts"]
        self.assertEqual(prompts["facts_only"], f"{ra.PREAMBLE}\n\n{facts}")
        for arm in ra.ARMS:
            self.assertEqual(ra.extract_facts(prompts[arm]), facts)
        self.assertIn("Structured knowledge:", prompts["kg1"])
        self.assertNotIn("Literature passages:", prompts["kg1"])
        self.assertIn("Literature passages:", prompts["rag"])
        self.assertNotIn("Structured knowledge:", prompts["rag"])
        self.assertTrue(prompts["kg2_rag"].startswith(prompts["kg1_rag"]))
        self.assertIn("Linked knowledge:", prompts["kg2_rag"])
        self.assertNotIn("Linked knowledge:", prompts["kg1_rag"])
        self.assertTrue(ra.check_contexts([self.context])["pass"])

    def test_each_fault_is_looked_up_once_and_placeholders_are_dropped(self):
        calls = []
        stores = ra.KnowledgeStores(self.graph_file, self.tmp, rag_search=lambda q, k: calls.append(q) or _fake_rag(q, k))
        context = ra.build_case_context(self.case, self.result, stores)
        self.assertEqual(calls, ["Knee Valgus", "heel rise squat ankle dorsiflexion"])
        self.assertEqual([c["fault_id"] for c in context["coverage"]], ["knees_inward", "heel_rise"])
        self.assertNotIn("Anterior Knee Translation", json.dumps(context["prompts"]))

    def test_passages_are_collapsed_and_cut(self):
        stores = ra.KnowledgeStores(self.graph_file, self.tmp, rag_search=lambda q, k: [{"text": "word\n" * 400}])
        section = ra.build_case_context(self.case, self.result, stores)["sections"]["rag"]
        passage = section.splitlines()[2]
        self.assertTrue(passage.startswith("  1. word word"))
        self.assertEqual(len(passage), len("  1. ") + ra.RAG_PASSAGE_CHARS)

    def test_tampered_prompts_fail_the_gates(self):
        broken = json.loads(json.dumps(self.context))
        broken["prompts"]["rag"] = broken["prompts"]["rag"].replace("ANALYSIS FACTS:", "ANALYSIS FACTS (edited):")
        broken["prompts"]["kg1_rag"] = broken["prompts"]["kg1_rag"].replace(broken["sections"]["rag"], "")
        report = ra.check_contexts([broken])
        self.assertFalse(report["facts_identity"]["pass"])
        self.assertFalse(report["arm_nesting"]["pass"])
        self.assertFalse(report["pass"])

    def test_empty_retrieval_fails_the_non_empty_gate(self):
        stores = ra.KnowledgeStores(self.graph_file, self.tmp, rag_search=lambda q, k: [])
        context = ra.build_case_context(self.case, self.result, stores)
        report = ra.check_contexts([context])
        self.assertEqual(report["treatments_non_empty"]["coverage"]["rag"], 0.0)
        self.assertFalse(report["treatments_non_empty"]["pass"]["rag"])
        self.assertEqual(context["prompts"]["rag"], context["prompts"]["facts_only"])
        self.assertFalse(report["pass"])

    def test_unknown_faults_and_mismatched_files_are_refused(self):
        with self.assertRaises(ValueError):
            ra.build_case_context(self.case, _result("v1", [{**_detection("heel_rise", 0.5), "fault_id": "butt_wink"}]), self.stores)
        with self.assertRaises(ValueError):
            ra.build_case_context(self.case, _result("other", [_detection("heel_rise", 0.5)]), self.stores)


class StripTests(unittest.TestCase):
    CITED = [
        "根據 Lee et al. (2019) 的研究，膝蓋內夾會增加壓力。",
        "膝蓋內夾與臀中肌無力有關（Smith, 2020）。",
        "Hewett 等人（2005）指出這會增加 ACL 風險。",
        "可參考 https://example.com/squat 或 doi:10.1000/xyz123。",
        "研究顯示 [1, 2] 這樣的姿勢比較安全，PMID: 12345678，PMC4556293。",
        "Ford and Myer (2015) 建議加強臀肌。",
    ]

    def test_citations_are_removed_and_leave_no_residue(self):
        for text in self.CITED:
            stripped = ra.strip_citations(text)
            self.assertEqual(ra.citation_residue(stripped), 0, stripped)
            for fragment in ("et al", "2019", "Smith", "等人", "http", "doi", "PMID", "PMC", "[1"):
                self.assertNotIn(fragment, stripped)

    def test_ordinary_coaching_text_is_untouched(self):
        for text in ("把膝蓋往外推，對齊腳尖。\n- 每組 10 下，做 3 組", "膝寬/踝寬 0.71，低於門檻 0.82。", "ACL 受傷風險會增加"):
            self.assertEqual(ra.strip_citations(text), text)

    def test_residue_catches_shapes_the_stripper_leaves(self):
        self.assertGreater(ra.citation_residue("這在 (2019) 的研究中被證實"), 0)


class _FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.bodies = []

    def __call__(self, body):
        self.bodies.append(body)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _reply(text="膝蓋往外推。", finish_reason="stop"):
    return {"choices": [{"message": {"content": text}, "finish_reason": finish_reason}], "provider": "P", "usage": {"total_tokens": 9}}


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.out = self.tmp / "answers.jsonl"
        self.jobs = [
            {"key": ra.answer_key("v1", "Q1", arm), "video_id": "v1", "split": "test", "question_id": "Q1", "arm": arm,
             "system": f"system {arm}", "user": "q"}
            for arm in ("facts_only", "kg1")
        ]

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_body_pins_the_provider_only_when_asked(self):
        body = ra.completion_body("s", "u", model="m", temperature=0.0, provider="P", max_tokens=100)
        self.assertEqual(body["provider"], {"order": ["P"], "allow_fallbacks": False})
        self.assertEqual(body["max_tokens"], 100)
        plain = ra.completion_body("s", "u", model="m", temperature=0.0)
        self.assertNotIn("provider", plain)
        self.assertNotIn("max_tokens", plain)

    def test_transport_errors_are_retried_twice_then_raised(self):
        sleeps = []
        client = _FakeClient([ra.TransportError("x"), ra.TransportError("y"), _reply()])
        self.assertEqual(ra.complete(client, {}, sleep=sleeps.append), _reply())
        self.assertEqual(sleeps, [1.0, 2.0])
        client = _FakeClient([ra.TransportError("x")] * 3)
        with self.assertRaises(ra.TransportError):
            ra.complete(client, {}, sleep=lambda s: None)

    def test_other_errors_stop_the_run(self):
        client = _FakeClient([RuntimeError("HTTP 400")])
        with self.assertRaises(RuntimeError):
            ra.generate(self.jobs, client, out_path=self.out, model="m", temperature=0.0, sleep=lambda s: None)

    def test_generate_records_and_resumes_without_redrawing_answers(self):
        client = _FakeClient([_reply(finish_reason="length"), *[ra.TransportError("down")] * 3])
        counts = ra.generate(self.jobs, client, out_path=self.out, model="m", temperature=0.0, sleep=lambda s: None)
        self.assertEqual(counts, {"skipped": 0, "completed": 0, "not_stop": 1, "transport_failed": 1})

        client = _FakeClient([_reply()])
        counts = ra.generate(self.jobs, client, out_path=self.out, model="m", temperature=0.0, sleep=lambda s: None)
        self.assertEqual(counts, {"skipped": 1, "completed": 1, "not_stop": 0, "transport_failed": 0})
        self.assertEqual(client.bodies[0]["messages"][0]["content"], "system kg1")

        latest = ra.latest_by_key(ra.load_jsonl(self.out))
        self.assertEqual(latest[self.jobs[0]["key"]]["finish_reason"], "length")
        self.assertEqual(latest[self.jobs[1]["key"]]["provider"], "P")
        context = {"video_id": "v1", "questions": [{"id": "Q1"}]}
        with mock.patch.object(ra, "ARMS", ("facts_only", "kg1")):
            self.assertEqual(ra.complete_cases([context], latest), {"v1": False})


def _sheet_context(video_id, decoy="heel_rise"):
    case = {"video_id": video_id, "split": "test", "primary_fault": "knees_inward", "decoy_fault": decoy}
    return {**case, "questions": ra.case_questions(case), "facts_zh": f"facts {video_id}"}


def _records(contexts, text="答案。"):
    return {
        ra.answer_key(c["video_id"], q["id"], arm): {"key": ra.answer_key(c["video_id"], q["id"], arm), "text": text,
                                                     "finish_reason": "stop", "error": None}
        for c in contexts for q in c["questions"] for arm in ra.ARMS
    }


class SheetTests(unittest.TestCase):
    def setUp(self):
        self.contexts = [_sheet_context("v1"), _sheet_context("v2"), _sheet_context("v3")]
        self.calibration = [{**_sheet_context("c1", decoy=None), "split": "val"}]
        self.records = _records(self.contexts + self.calibration)

    def test_raters_share_ids_in_different_orders_and_the_key_maps_back(self):
        sheets = ra.export_sheets(self.contexts, self.calibration, self.records, rater_seeds=[1, 2])
        first, second = sheets["rater_sheets"][1], sheets["rater_sheets"][2]
        self.assertEqual(len(first), 3 * 2 * 5)
        self.assertEqual({r["id"] for r in first}, {r["id"] for r in second})
        self.assertNotEqual([r["id"] for r in first], [r["id"] for r in second])
        key = sheets["blind_key"]
        self.assertEqual({key[r["id"]]["question_id"] for r in first}, {"Q1", "Q2"})
        self.assertEqual(len(sheets["decoy_sheet"]), 3 * 5)
        self.assertTrue({r["id"] for r in sheets["decoy_sheet"]}.isdisjoint({r["id"] for r in first}))
        self.assertTrue(all(key[r["id"]]["split"] == "val" for r in sheets["calibration_sheet"]))
        self.assertEqual(sheets["decoy_sheet"][0]["decoy"], "腳跟離地")
        self.assertTrue(all(g["pass"] for g in sheets["gates"].values()))

    def test_incomplete_cases_are_dropped_and_citations_stripped(self):
        self.records[ra.answer_key("v2", "Q3", "rag")]["finish_reason"] = "length"
        self.records[ra.answer_key("v1", "Q1", "rag")]["text"] = "見 Lee et al. (2019)。"
        sheets = ra.export_sheets(self.contexts, self.calibration, self.records, rater_seeds=[1])
        self.assertEqual(sheets["gates"]["generation_complete"]["dropped_cases"], ["v2"])
        self.assertNotIn("v2", {e["video_id"] for e in sheets["blind_key"].values()})
        answers = {r["answer"] for r in sheets["rater_sheets"][1]}
        self.assertIn("見。", answers)

    def test_residue_fails_the_blinding_gate(self):
        self.records[ra.answer_key("v1", "Q1", "kg1")]["text"] = "這在 (2019) 的研究中被證實。"
        gates = ra.export_sheets(self.contexts, self.calibration, self.records, rater_seeds=[1])["gates"]
        self.assertFalse(gates["blinding_residue"]["pass"])


class StatsTests(unittest.TestCase):
    def test_sign_flip_p(self):
        self.assertAlmostEqual(ra.sign_flip_p([1.0] * 30, permutations=1000), 1 / 1001)
        self.assertEqual(ra.sign_flip_p([1.0, -1.0] * 15, permutations=1000), 1.0)

    def test_bootstrap_interval_brackets_the_mean(self):
        values = [0.1 * i for i in range(30)]
        low, high = ra.bootstrap_ci(values, resamples=2000)
        self.assertLess(low, sum(values) / 30)
        self.assertGreater(high, sum(values) / 30)

    def test_holm(self):
        adjusted = ra.holm({"P1": 0.01, "P2": 0.04, "P3": 0.03, "P4": 0.005})
        expected = {"P1": 0.03, "P2": 0.06, "P3": 0.06, "P4": 0.02}
        for name, value in expected.items():
            self.assertAlmostEqual(adjusted[name], value)

    def test_quadratic_weighted_kappa_hand_example(self):
        self.assertAlmostEqual(ra.quadratic_weighted_kappa([1, 2, 3, 3], [1, 3, 3, 2]), 7 / 11)
        self.assertAlmostEqual(ra.quadratic_weighted_kappa([1, 2, 5], [1, 2, 5]), 1.0)
        self.assertAlmostEqual(ra.quadratic_weighted_kappa([1, 1, 5, 5], [5, 5, 1, 1]), -1.0)

    def test_cohen_kappa_and_mcnemar(self):
        self.assertAlmostEqual(ra.cohen_kappa(["y", "y", "n", "n"], ["y", "n", "n", "n"]), 0.5)
        self.assertAlmostEqual(ra.mcnemar_exact(0, 6), 1 / 32)
        self.assertEqual(ra.mcnemar_exact(1, 1), 1.0)
        self.assertEqual(ra.mcnemar_exact(0, 0), 1.0)

    def test_paired_summary_counts(self):
        summary = ra.paired_summary([1.0, -0.5, 0.0, 0.5], permutations=200)
        self.assertEqual((summary["higher"], summary["lower"], summary["tied"], summary["n"]), (2, 1, 1, 4))
        self.assertAlmostEqual(summary["mean"], 0.25)


class ReadingTests(unittest.TestCase):
    def test_registered_readings(self):
        self.assertEqual(ra.registered_reading("P3", 0.5, 0.01), "the KG table adds correctness beyond RAG")
        self.assertIn("worse", ra.registered_reading("P1", -0.4, 0.01))
        self.assertIn("below the practical threshold", ra.registered_reading("P2", 0.1, 0.01))
        self.assertTrue(ra.registered_reading("P3", 0.5, 0.2).startswith("undetermined"))
        self.assertIn("rarely used", ra.registered_reading("P4", 0.0, 0.5, two_hop_use=0.1))
        self.assertNotIn("rarely used", ra.registered_reading("P4", 0.0, 0.5, two_hop_use=0.5))


def _analysis_inputs(n_cases=30, rater_two=None):
    """Blind key and ratings where `kg1` scores exactly one point above every other arm."""
    blind_key, answers, rater_one = {}, {}, {}
    counter = 0
    for case in range(n_cases):
        video_id = f"v{case:02d}"
        for question_id in ("Q1", "Q2", "Q3"):
            for arm in ra.ARMS:
                counter += 1
                item_id = f"A{counter:03d}"
                key = ra.answer_key(video_id, question_id, arm)
                blind_key[item_id] = {"key": key, "video_id": video_id, "split": "test", "question_id": question_id, "arm": arm}
                answers[key] = {"key": key, "text": "答" * (40 + 10 * (arm == "kg2_rag"))}
                if question_id != "Q3":
                    base = 2 + case % 3
                    rater_one[item_id] = {"correctness": base + (arm == "kg1"), "actionability": 3, "fabrication": False}
    rater_two = rater_two(rater_one) if rater_two else {k: dict(v) for k, v in rater_one.items()}
    return blind_key, answers, rater_one, rater_two


class AnalysisTests(unittest.TestCase):
    def test_primary_contrasts_holm_and_readings(self):
        blind_key, answers, one, two = _analysis_inputs()
        summary = ra.analyze(blind_key=blind_key, ratings=[one, two], answers=answers, permutations=1000)
        primary = summary["primary"]
        self.assertEqual(summary["n_cases"], 30)
        self.assertAlmostEqual(primary["P1"]["mean"], 1.0)
        self.assertEqual(primary["P1"]["higher"], 30)
        self.assertAlmostEqual(primary["P1"]["p_holm"], 4 / 1001)
        self.assertEqual(primary["P1"]["reading"], ra._POSITIVE["P1"])
        for contrast_id in ("P2", "P3", "P4"):
            self.assertTrue(primary[contrast_id]["reading"].startswith("undetermined"), contrast_id)
        self.assertIsNone(summary["primary_joint_reading"])
        self.assertTrue(summary["gates"]["rater_reliability"]["pass"])
        self.assertEqual(summary["secondary"]["length"]["median_chars"]["kg2_rag"], 50)
        self.assertFalse(summary["secondary"]["length"]["front_length_adjusted"])
        self.assertAlmostEqual(summary["secondary"]["length"]["length_adjusted"]["P1"]["intercept"], 1.0)
        json.dumps(ra._json_safe(summary))

    def test_missing_ratings_are_filled_from_the_other_rater(self):
        def drop_one(ratings):
            copy = {k: dict(v) for k, v in ratings.items()}
            first = sorted(copy)[0]
            copy[first]["correctness"] = None
            return copy

        blind_key, answers, one, two = _analysis_inputs(rater_two=drop_one)
        summary = ra.analyze(blind_key=blind_key, ratings=[one, two], answers=answers, permutations=200)
        self.assertAlmostEqual(summary["gates"]["missing_ratings"]["share"], 1 / 600)
        self.assertFalse(summary["gates"]["missing_ratings"]["deviation"])
        self.assertAlmostEqual(summary["primary"]["P1"]["mean"], 1.0)

    def test_unreliable_raters_make_every_primary_undetermined(self):
        def scramble(ratings):
            rng = random.Random(3)
            return {k: {**v, "correctness": rng.randint(1, 5)} for k, v in ratings.items()}

        blind_key, answers, one, two = _analysis_inputs(rater_two=scramble)
        summary = ra.analyze(blind_key=blind_key, ratings=[one, two], answers=answers, permutations=200)
        self.assertFalse(summary["gates"]["rater_reliability"]["pass"])
        for row in summary["primary"].values():
            self.assertEqual(row["reading"], "undetermined: rater-reliability gate failed")

    def test_decoy_probe_flags_an_arm_that_fabricates(self):
        blind_key, answers, one, two = _analysis_inputs()
        labels = {}
        for item_id, entry in blind_key.items():
            if entry["question_id"] == "Q3":
                fabricates = entry["arm"] == "kg2_rag" and int(entry["video_id"][1:]) < 8
                labels[item_id] = "asserted" if fabricates else "clean"
        summary = ra.analyze(blind_key=blind_key, ratings=[one, two], answers=answers, decoy_labels=labels,
                             decoy_labels_judge=labels, permutations=200)
        decoy = summary["secondary"]["decoy"]
        self.assertEqual(decoy["n_cases"], 30)
        self.assertAlmostEqual(decoy["rates"]["kg2_rag"]["asserted"], 8 / 30)
        self.assertAlmostEqual(decoy["vs_facts_only"]["kg2_rag"]["p"], 2 / 256)
        self.assertTrue(decoy["vs_facts_only"]["kg2_rag"]["increases_fabrication"])
        self.assertFalse(decoy["vs_facts_only"]["rag"]["increases_fabrication"])
        self.assertAlmostEqual(decoy["author_judge_kappa"], 1.0)

    def test_judge_secondaries_respect_the_validity_gate(self):
        blind_key, answers, one, two = _analysis_inputs(n_cases=4)
        records = [
            {"key": e["key"], "video_id": e["video_id"], "question_id": e["question_id"], "arm": e["arm"],
             "claims": ["a", "b"], "support": ["supported", "not_supported"], "faithfulness": 0.5,
             "two_hop_only": [False, e["arm"] == "kg2_rag"] if e["arm"] == "kg2_rag" else None, "error": None}
            for e in blind_key.values() if e["question_id"] != "Q3"
        ]
        sample_key = {"K001": {"judge": "supported"}, "K002": {"judge": "not_supported"}}
        agree = ra.analyze(blind_key=blind_key, ratings=[one, two], answers=answers, judge_records=records,
                           claim_labels_author={"K001": "supported", "K002": "not_supported"},
                           claim_sample_key=sample_key, permutations=200)
        self.assertTrue(agree["gates"]["judge_validity"]["pass"])
        self.assertAlmostEqual(agree["secondary"]["faithfulness"]["rag"]["mean"], 0.5)
        self.assertEqual(agree["secondary"]["two_hop_use"], 1.0)

        unlabelled = ra.analyze(blind_key=blind_key, ratings=[one, two], answers=answers, judge_records=records,
                                permutations=200)
        self.assertIsNone(unlabelled["gates"]["judge_validity"]["pass"])
        self.assertIsNone(unlabelled["secondary"]["faithfulness"])

        disagree = ra.analyze(blind_key=blind_key, ratings=[one, two], answers=answers, judge_records=records,
                              claim_labels_author={"K001": "not_supported", "K002": "supported"},
                              claim_sample_key=sample_key, permutations=200)
        self.assertFalse(disagree["gates"]["judge_validity"]["pass"])
        self.assertIsNone(disagree["secondary"]["faithfulness"])
        self.assertIsNone(disagree["secondary"]["two_hop_use"])


class JudgeTests(unittest.TestCase):
    def test_parse_json_array_tolerates_fences(self):
        self.assertEqual(ra.parse_json_array('```json\n["a", "b"]\n```'), ["a", "b"])
        self.assertIsNone(ra.parse_json_array("no array"))
        self.assertIsNone(ra.parse_json_array("[not json"))

    def test_judge_answer_faithfulness_and_two_hop_only(self):
        client = _FakeClient([
            _reply('["臀中肌無力", "做蚌殼式"]'),
            _reply('["supported", "supported"]'),
            _reply('["not_supported", "supported"]'),
            _reply('["supported", "not_supported"]'),
        ])
        record = ra.judge_answer(client, answer="ans", reference="ref", model="j", temperature=0.0,
                                 two_hop_reference="two hop", rest_reference="rest")
        self.assertEqual(record["faithfulness"], 1.0)
        self.assertEqual(record["two_hop_only"], [False, True])
        self.assertIn("ref", client.bodies[1]["messages"][1]["content"])

    def test_judge_answer_reports_parse_failures(self):
        client = _FakeClient([_reply('["one"]'), _reply('["maybe"]')])
        self.assertEqual(ra.judge_answer(client, answer="a", reference="r", model="j", temperature=0.0)["error"], "support_parse")
        client = _FakeClient([_reply("nothing")])
        self.assertEqual(ra.judge_answer(client, answer="a", reference="r", model="j", temperature=0.0)["error"], "claims_parse")

    def test_judge_decoys_keeps_only_registered_labels(self):
        client = _FakeClient([_reply("Asserted."), _reply("probably fine")])
        rows = [{"id": "A1", "decoy": "腳跟離地", "question": "q", "answer": "a"},
                {"id": "A2", "decoy": "腳跟離地", "question": "q", "answer": "a"}]
        labels = ra.judge_decoys(rows, client, model="j", temperature=0.0)
        self.assertEqual(labels, [{"id": "A1", "label": "asserted"}, {"id": "A2", "label": ""}])


class CliTests(_GraphFixture):
    """select-cases → build-contexts → check-contexts → export-sheets → analyze on temp files,
    with a real vector DB and hand-written answers in place of the generate step."""

    def test_pipeline_end_to_end(self):
        from src.knowledge.rag_vector_db import HashEmbeddingBackend

        out = self.tmp / "run"
        # A vector DB in the on-disk format load_vector_db reads (build_vector_db only indexes
        # files under the repo root, which a temp dir is not).
        texts = [
            "Knee valgus during the squat is linked to weak hip abductors.",
            "Heel rise in the squat often follows limited ankle dorsiflexion.",
            "Shallow depth and excessive forward lean change knee and hip loading.",
        ]
        rag_dir = self.tmp / "vector_db"
        rag_dir.mkdir()
        np.save(rag_dir / "embeddings.npy", HashEmbeddingBackend(384).embed_documents(texts))
        chunks = [{"chunk_id": f"c{i}", "text": text, "metadata": {}} for i, text in enumerate(texts)]
        (rag_dir / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
        (rag_dir / "manifest.json").write_text(json.dumps({"dimensions": 384}), encoding="utf-8")

        for split, pool in (("test", _selection_pool()), ("val", _selection_pool()[:6])):
            for video_id, result in pool:
                path = out / "detections" / split / f"{video_id}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(result), encoding="utf-8")

        def run(*argv):
            return ra.main(["--out-dir", str(out), *argv])

        self.assertEqual(run("select-cases", "--detector-commit", "test"), 0)
        self.assertEqual(run("build-contexts", "--graph-file", str(self.graph_file), "--rag-db-dir", str(rag_dir)), 0)
        self.assertTrue((out / "contexts" / "test").is_dir())
        checks_exit = run("check-contexts")
        checks = json.loads((out / "context_checks.json").read_text(encoding="utf-8"))
        self.assertTrue(checks["facts_identity"]["pass"])
        self.assertTrue(checks["arm_nesting"]["pass"])
        # Only Knee Valgus and Heel Rise have KG neighbours in the synthetic graph, so kg1 coverage
        # falls below 90% and the command must fail the gate.
        self.assertFalse(checks["treatments_non_empty"]["pass"]["kg1"])
        self.assertEqual(checks_exit, 1)

        contexts = ra.load_contexts(out, "test") + ra.load_contexts(out, "val")
        with (out / "answers.jsonl").open("w", encoding="utf-8") as handle:
            for record in _records(contexts).values():
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.assertEqual(run("export-sheets"), 0)

        key = json.loads((out / "blind_key.json").read_text(encoding="utf-8"))
        rows = ra.read_csv(out / "rater_sheet_1.csv")
        for rater in (1, 2):
            filled = [{**row, "correctness": str(2 + (key[row["id"]]["arm"] == "kg1")),
                       "actionability": "3", "fabrication": "no"} for row in rows]
            ra.write_csv(out / f"ratings_{rater}.csv", filled, ra.RATER_FIELDS)
        self.assertEqual(run("analyze", "--permutations", "500"), 0)
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["n_cases"], 30)
        self.assertEqual(summary["primary"]["P1"]["reading"], ra._POSITIVE["P1"])
        self.assertIn("contexts", summary["gates"])
        self.assertTrue(summary["gates"]["case_set"]["pass"])


if __name__ == "__main__":
    unittest.main()
