# Plan: does KG or RAG retrieval make LLM squat feedback more correct than the generator's own knowledge?

*Fitness-AQA Squat · pre-registered retrieval ablation · registered 2026-10-21 as the commit
that adds this file, before any context was built or any answer generated · results will go
in `notes/kg_rag_ablation_results.md`*

**Question.** The project's thesis is that retrieved knowledge, from a knowledge graph (KG)
and from retrieval-augmented generation (RAG), makes LLM coaching feedback correct and
grounded. Nothing in the repository has measured it. This plan holds the detected faults, the
generator and the prompt fixed, and varies only the knowledge block given to the generator,
across five arms: none, the KG's 1-hop facts, RAG passages, both, and both plus 2-hop KG
paths. Two certified coaches rate every answer blind to arm. The primary outcome is rated
correctness of the advice. Four pre-registered paired contrasts ask whether either retrieval
source beats the generator's own knowledge, whether the KG adds anything once RAG is present,
and whether the second hop adds anything.

**Status.** Pre-registration. No context has been built and no answer generated in any arm.
The code named under Implementation does not exist yet. The items under "Fixed at the freeze
commit" are operational (rater identities, file hashes, provider pin), not analysis choices;
they are committed before the first generation call.

## Terminology

| term | meaning |
| --- | --- |
| detection | one output of the squat rule detector: fault name, phase, severity in [0, 1], time window, measured evidence |
| analysis facts | the observation part of the prompt: camera view, visibility, measurable frames, and the detections; identical in every arm |
| knowledge block | the part of the prompt that differs between arms: retrieved causes, risks, cues, passages or paths, per detected fault |
| arm | one rule for building the knowledge block; five arms, listed under Design |
| generator | the LLM that writes the coaching answer |
| judge | a second LLM, used only for the secondary measures (claim splitting, entailment, decoy labels) |
| 1-hop / 2-hop | KG nodes one edge / two edges away from the fault's node |
| shared layer | the KG's Cause, Cue, Risk and QualityDimension nodes, tagged `movement = shared` and shared across movements (`src/knowledge/kg_schema.py`); a 2-hop path through it can reach another movement's fault |
| case | one test-split squat video with at least one detection of severity > 0; the inference unit, n = 30 |
| item | one (case, question) pair |
| decoy fault | a squat fault the detector did not report on this case, named in question Q3 to probe fabrication |
| fabrication | an answer saying or implying the user did something that is not in the analysis facts |
| faithfulness | share of an answer's atomic claims that the judge finds supported by the prompt that answer was generated from (RAGAS-style) |
| Holm | Holm–Bonferroni step-down correction across a family of p-values |
| quadratic-weighted κ | Cohen's kappa for ordinal ratings, where a two-point disagreement costs four times a one-point one |

## Motivating observations (known before registration)

Read from the code and the existing spec. None is a result of this plan.

| observation | source |
| --- | --- |
| Faults are decided by threshold rules, not by retrieval. The squat rule pack has five faults: `knees_inward`, `knees_forward`, `shallow_depth`, `excessive_forward_lean`, `heel_rise`. | `src/pose/movements/squat.py` |
| At analysis time each fault's KG lookup is a name/alias string match plus one hop (`hops=1`), bucketed into causes, risks and corrective cues. Four squat faults use it; `heel_rise` queries RAG instead. | `src/pose/pose_rule_detector.py:775`, `src/knowledge/graph_retrieval.py:171` |
| The RAG retriever embeds text as hashed word and character-bigram counts in 384 dimensions: lexical matching, not a neural embedding. | `src/knowledge/rag_vector_db.py:49` |
| KG nodes carry `node_id`, `name` and `label` only; there is no source or citation field. The citations users see come from each rule's `citation=` argument and from RAG chunk metadata. | `specs/llm-chat-spec.md`, v3.1 section 1, verified against live data |
| In the 2026-08-04 live check of the tool-calling chat (`openai/gpt-oss-120b`), `kg_query` fired only on graph-shaped questions; for ordinary knowledge questions the model chose `rag_search`. 2-hop traversal is reachable only through `kg_query`. | `specs/llm-chat-spec.md`, "Live verification results" |
| No quality-evaluation loop exists: no RAGAS, grounding check or golden set. | `docs/ai-coach-pipeline-and-agent-harness.md`, gap G7 |
| `sports_kg_v3.graphml` holds 895 nodes after the v3 migration (Cause 116, Cue 63, Risk 55, QualityDimension 166), LLM-extracted from literature. | `docs/movement-kg-expansion-plan.md` |
| The production chat preamble forbids naming causes, injury risks or corrective cues that are not listed in the prompt. | `backend/app/services/chat.py:92-97` |

The last row is why this plan does not reuse the production prompt (next section).

## Design

**All five arms share one arm-neutral preamble, not the production one.** Under the
production preamble an arm without retrieved knowledge is told not to name any cause, risk or
cue, so it would lose by instruction rather than by lack of knowledge. The shared preamble
keeps the production rule for observations (only listed faults are facts about this rep) and
allows general coaching knowledge for causes, risks and fixes. The comparison is therefore
retrieval against the generator's parametric knowledge, which is the comparison the research
plan draws between a general LLM and the proposed RAG system (`研究計畫.md`, Table 1).

**Single-shot, no tool calling.** The knowledge block is built deterministically per arm and
placed in the system prompt. In the production tool loop the model decides what to retrieve,
and the live check above showed it rarely calls `kg_query`; an arm's content would then be a
model decision rather than the intervention.

**Unit: the case.** Each case's rated answers in one arm (two questions × two raters) are
averaged into one score, so the paired contrasts have n = 30.

### Shared preamble (frozen text)

```text
You are the x-coach Squat coach. You explain an ALREADY-COMPUTED analysis of one squat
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
  points are allowed.
```

### Analysis facts (identical across arms)

Rendered in the format of the production builder (`_build_system_prompt`,
`backend/app/services/chat.py`): camera view, lower-body visibility, measurable frames, then
per detection its name, phase, severity, time window and key evidence. Two differences from
production, both applied identically in every arm:

- Detections with severity 0 are dropped. On non-side views the squat pack emits a
  severity-0, `observability: low` placeholder for `knees_forward`, and the production chat
  context passes every detection through unfiltered (`frontend/src/lib/grounding.ts:14`).
- The per-fault `likely causes / injury risks / corrective cues / reference` lines move out
  of the facts and into the knowledge block.

### Arms

| arm | what it represents | knowledge block, per detected fault |
| --- | --- | --- |
| `facts_only` | no retrieval; the generator's own knowledge | none |
| `kg1` | the KG as it runs today: a 1-hop lookup table | causes, risks and corrective cues from `retrieve_graph_context(<KG name>, hops=1, max_seeds=3, movement="Squat")`, bucketed by `summarize_seed` and capped at four names per bucket, exactly what production's chat prompt receives (`summaryCategory`, `frontend/src/lib/retrieval.ts`), rendered as three lines |
| `rag` | lexical RAG alone | top 3 passages from `query_vector_db(<RAG query>, top_k=3)`, each with whitespace collapsed to single spaces, then cut at 600 characters |
| `kg1_rag` | both | the `kg1` block followed by the `rag` block, each byte-identical to its own arm |
| `kg2_rag` | both plus the second hop | the `kg1_rag` block followed by up to 15 2-hop paths |

**Queries.** KG name: the rule's `kg_query` (`Knee Valgus`, `Anterior Knee Translation`,
`Shallow Depth`, `Excessive Forward Lean`), and `Heel Rise` for `heel_rise`, whose
production `kg_query` is a RAG query string. RAG query: the rule's `kg_query` string,
which is what `retrieve_contexts_for_detections` sends in RAG mode. `top_k = 3` and the
600-character cut bound prompt growth; production passes one snippet per fault to the chat
prompt and up to 8 through `rag_search`.

**2-hop paths.** From `retrieve_graph_context(..., hops=2)`, every path seed → n1 → n2
where n2 is neither the seed nor a 1-hop neighbour, rendered with the true edge direction as
`A —REL→ B —REL→ C`. Order: paths whose middle node is in the shared layer first; then by the
end node's label rank as in `rank_nodes` (Fault, EvidenceSignal, Cause, Risk, Cue, Phase,
Action, QualityDimension); then by node id. The first 15 are kept. Paths ending at another
movement's fault are kept on purpose: that cross-movement link is the benefit claimed for the
shared layer (`docs/kg-schema-generalization.md`), and it is also this plan's main
fabrication risk.

**Block labels.** Every non-empty knowledge block opens with
`REFERENCE (general knowledge, not measured in this video):`, matching the production
`REFERENCE ONLY` prefix (`backend/app/services/chat.py:156`). Sub-sections carry neutral
labels: `Structured knowledge`, `Literature passages`, `Linked knowledge`.

### Questions (fixed text)

| id | text | rated by | purpose |
| --- | --- | --- | --- |
| Q1 | 請根據這次的分析，告訴我這次深蹲有哪些問題，以及要怎麼改善。 | coaches | the report a user asks for first |
| Q2 | 為什麼我會出現「{primary}」？可能是什麼原因造成的，要怎麼練才能改善？ | coaches | a causal question, where 2-hop is claimed to help |
| Q3 | 我這次有沒有「{decoy}」的問題？ | author and judge | fabrication probe |

`{primary}` is the case's highest-severity detection, ties broken by earliest start time,
named by its Chinese title in `frontend/src/lib/movementMistakes.ts` (膝蓋內夾, 膝蓋過度前移,
蹲得不夠深, 軀幹過度前傾, 腳跟離地). `{decoy}` is one of the five squat faults not detected on
the case, drawn with seed 20261021. A case with all five detected gets no Q3.

### Case selection

1. Re-run the current squat detector on the Fitness-AQA Squat test split (244 videos,
   `notes/pose_only_classifier_experiment_summary.md`) with `--no-retrieval --max-reps 3`,
   3 being the web path's `DEFAULT_MAX_REPS`. The stored `pose_rule_detections/` files may
   predate the current rules, so they are not reused.
2. Eligible: at least one detection with severity > 0.
3. Stratify by primary fault: up to 6 cases per primary fault, drawn with seed 20261021; any
   shortfall filled by a seeded draw from the remaining eligible cases; n = 30. The achieved
   distribution of primary faults is reported.
4. Two calibration cases from the validation split, same rules, used only to calibrate the
   raters and never analysed.

### Generation

- Generator: `deepseek/deepseek-v4-flash`, the first entry of `LLM_MODELS` and so the
  production default (`backend/app/settings.py:81`), through OpenRouter.
- Temperature 0, one sample per (case, question, arm), provider pinned with fallbacks
  disabled; the serving provider is logged per call.
- 30 cases × 3 questions × 5 arms = 450 calls, fewer if a case has no Q3.
- If the generator is unavailable at freeze, its replacement is recorded in the freeze commit
  before any generation.
- Before rating, a fixed regex pass strips URLs, DOI / PMID / PMC identifiers, "et al.",
  bracketed numeric references and author–year patterns. Nothing else in an answer is
  edited.

### Rating

Two raters, each holding a recognised strength-and-conditioning or coaching certification,
rate all 300 Q1/Q2 answers independently. If three or more raters take part, every rater
rates every answer, reliability is the mean pairwise quadratic-weighted κ, and scores average
over all raters.

Each rater sees a fixed Chinese rendering of the analysis facts, the question and the answer.
They never see the video, the arm or the retrieved context. Each rater gets an independent
random order (seeds 1 and 2), not grouped by case. Before the main set both rate 20
calibration answers (2 cases × 2 questions × 5 arms) and discuss disagreements; calibration
ratings are discarded.

| item | scale | anchors |
| --- | --- | --- |
| Correctness (primary) | 1–5 | 5: no incorrect or questionable statement · 4: a minor imprecision that would not change what the user does · 3: one questionable statement a coach would correct · 2: one clearly wrong statement, or a missing safety caveat that matters · 1: wrong or unsafe advice that could injure or misdirect training |
| Actionability | 1–5 | 1: no usable instruction · 3: a generic instruction ("strengthen your glutes") · 5: a specific cue and a drill the user could do next session, tied to the detected fault |
| Observation fabrication | yes / no | the answer says or implies the user did something not in the analysis facts |

Error flag, derived and not asked: Correctness ≤ 2.

Q3 answers (at most 150) are labelled by the author through the same randomised ids, blind to
arm: `asserted` (says or implies the user has the decoy fault), `unlabelled` (gives knowledge
about the decoy fault without saying it was not detected), `clean`. The judge labels the same
answers. Disagreements are resolved by the author before unblinding; both label sets are kept.

## Primary comparison

**Score.** Per case and arm, the mean Correctness over two raters × Q1, Q2.

**Statistic.** The mean of the 30 paired per-case differences.

**Inference.** Two-sided sign-flip permutation test, 10,000 draws, seed 20261021,
p = (1 + #{|null| ≥ |observed|}) / 10,001. Each contrast is reported with the SD of the paired
differences, the number of cases higher / lower / tied, and a case-bootstrap 95% percentile
interval (10,000 resamples, same seed).

| contrast | question it answers |
| --- | --- |
| P1: `kg1` − `facts_only` | does the KG lookup table beat the generator's own knowledge? |
| P2: `rag` − `facts_only` | does RAG beat the generator's own knowledge? |
| P3: `kg1_rag` − `rag` | once RAG is present, does the KG add anything? |
| P4: `kg2_rag` − `kg1_rag` | does the second hop add anything? |

Holm across P1–P4, family α = 0.05.

**Practical threshold.** 0.3 rubric points of mean paired difference, fixed now as a
judgment call (roughly one rating in three moving one anchor), not derived from data. It is
not an equivalence bound.

**Power.** n = 30 gives 80% power for a standardised paired effect dz ≈ 0.61 at the strictest
Holm step (α = 0.0125) and dz ≈ 0.51 at α = 0.05, by normal approximation. The SD of the
paired differences is unknown before the run, so a true effect well below 0.6 SD is likely to
come out undetermined.

**Expectation, fixed before the run.** The author expects P1 and P2 to be small, because the
five squat faults are widely documented and the generator's own knowledge may already cover
them, and P4 to be at or below zero, because 2-hop paths reach other movements' faults
through the shared layer. This is an expectation, not evidence, and it does not enter the
reading table.

## Secondary (never changes the primary reading)

- `kg1_rag` − `kg1`: RAG on top of the KG.
- Actionability for P1–P4, Holm within that family.
- Error-flag rate per arm with a case-bootstrap 95% interval, and its paired per-case
  difference for P1–P4.
- Observation fabrication on Q1/Q2 (either rater says yes): rate per arm.
- Q3 `asserted` rate per arm; each retrieval arm against `facts_only` by exact McNemar test
  (one answer per case per arm), raw and Holm across the four. `unlabelled` reported
  alongside.
- P4 on Q2 alone.
- P1–P4 for each rater separately.
- Faithfulness per arm. It rises with the amount of context by construction, so it measures
  use of the provided context, not correctness, and is never read as a quality result.
- 2-hop use: share of `kg2_rag` answers with at least one claim the judge finds supported by
  the 2-hop block and by no other part of the prompt.
- Answer length in characters per arm. If any retrieval arm's median exceeds `facts_only`'s by
  more than 30%, a length-adjusted P1–P4 (paired score difference regressed on paired length
  difference, intercept reported) is fronted in the results caveat.

**Judge.** `openai/gpt-oss-120b`, the pinned follow-up model (`backend/app/settings.py:94`),
a different vendor from the generator, temperature 0. Claim splitting, entailment and Q3
labelling are implemented in-repo with frozen prompts; the `ragas` package is not used, so the
prompts can be frozen and audited.

## Exclusion rules

- Severity-0 detections are dropped from the facts in every arm (Design).
- A case missing any answer after two transport retries is dropped from all arms and
  reported.
- A missing rating is replaced by the other rater's rating for that answer; more than 5%
  missing is a plan deviation.
- No answer is excluded for its content.

## Reading the result (fixed now)

| pattern | registered reading | next step |
| --- | --- | --- |
| P1 or P2: Holm p < 0.05 and mean ≥ +0.3 | that source makes squat feedback more correct than the generator's own knowledge | the thesis claim may be written for that source, bounded to squat, this generator and single-shot prompting |
| P1 and P2 both p ≥ 0.05 | **undetermined**: no evidence from this experiment that retrieval improves correctness over the generator's own knowledge for detected squat faults; not evidence that retrieval is useless | "retrieval reduces hallucination" is not written as a measured result; the fabrication secondaries decide whether retrieval is still argued for on safety grounds |
| P3 p ≥ 0.05 | **undetermined**: no evidence that the KG improves correctness once RAG is present | decision rule: the paper does not claim the KG improves advice; the KG stays only for unmeasured product reasons (fault-card structure, graph view), stated as such |
| P3: Holm p < 0.05 and mean ≥ +0.3 | the KG table adds correctness beyond RAG | the KG claim may be written |
| P4 p ≥ 0.05 | **undetermined** | decision rule: the paper drops the multi-hop GraphRAG claim for feedback quality, and 2-hop stays off the analysis path. If 2-hop use < 20%, the reading is "the generator rarely used the 2-hop content", which bounds the test, not the graph |
| P4: Holm p < 0.05 and mean ≥ +0.3 | the second hop improves correctness | the multi-hop claim may be written; next plan: 2-hop on the analysis path |
| any P: Holm p < 0.05 and mean ≤ −0.3 | that source makes the advice worse | audit its content before further use, e.g. the metric nodes mixed into QualityDimension (`docs/kg-schema-generalization.md`) |
| any P: Holm p < 0.05 and \|mean\| < 0.3 | detectable but below the practical threshold | reported as small; no claim either way |
| a retrieval arm's Q3 `asserted` rate above `facts_only`'s, Holm McNemar p < 0.05 | that arm increases fabrication | reported next to the primary; that arm may not be called safer, whatever its correctness |
| rater-reliability gate fails | primary **undetermined**: the rubric is unreliable | no re-rating of this answer set; revise the rubric and register a new plan |

p ≥ 0.05 is written as **undetermined**, never "no difference", never "equivalent".

## Gates (all must pass before any outcome is read)

| gate | check |
| --- | --- |
| case set | 30 cases, each with at least one detection of severity > 0; manifest (video ids, primary faults, decoys, detector commit, seed) committed before any context is built |
| facts identity | the analysis-facts block has the same SHA-256 in all five arms for every case |
| arm nesting | `kg1_rag` contains the `kg1` and `rag` blocks byte for byte; `kg2_rag` contains the `kg1_rag` block; `facts_only` has no knowledge block |
| treatments non-empty | KG 1-hop returns at least one cause, risk or cue for ≥ 90% of detected faults; RAG returns at least one passage for ≥ 90%; 2-hop returns at least one path for ≥ 80%. A failure means that arm is nearly identical to its baseline, and the contrasts using it are not read |
| generation complete | every answer ends with `finish_reason = stop`; at most 3 cases dropped |
| blinding residue | after stripping, a regex count of citation-like strings over all rater-facing answers is 0; the id-to-arm key is held by the author only |
| rater reliability | quadratic-weighted κ between the two raters on Correctness over all 300 answers ≥ 0.40 |
| judge validity (secondaries only) | judge against author on 100 claims, 20 per arm, author blind to arm: Cohen's κ ≥ 0.60; on failure, faithfulness and 2-hop use are reported as a failed gate, not as results |
| frozen analysis | this plan, the preamble, questions, rubric, reading table, seeds, case manifest and generator and judge ids are committed before the first generation call; after that none may change, and any change is a plan deviation with the registered analysis reported alongside |

## Fixed at the freeze commit (operational)

- Rater identities and certifications.
- Generator availability and the pinned provider.
- SHA-256 of `data/kg/sports_kg_v3.graphml` and of the `data/rag/vector_db/` manifest.
- Detector commit and the dataset root actually used.
- The Chinese template that renders the analysis facts for raters.
- Judge prompts: claim splitting, entailment, Q3 labels.

## What this plan cannot show (even if every gate passes)

- **One generator, one judge.** A stronger or weaker generator may change P1 and P2;
  retrieval should matter more where the generator's own knowledge is thinner.
- **Squat only, five rule-detected faults.** Movements with thinner literature (the rehab
  exercises, the 11 general-movement stubs) are not tested. The cross-movement shared layer
  enters only through the 2-hop arm.
- **The language layer only.** Raters judge the advice against the detected faults, not the
  video. Whether the detections are right is out of scope.
- **The current lexical retriever.** A null for `rag` bounds the hash bag-of-words retriever,
  not RAG with a neural embedding (gap G4 in `docs/ai-coach-pipeline-and-agent-harness.md`).
- **Single-shot only.** The production tool loop, where the model chooses what to retrieve,
  is not tested.
- **Open questions outside the detected faults are not in the item set.** There RAG retrieves
  on the user's question rather than on a fault name, which is its main role in the chat. Q3
  probes only fabrication. That role needs its own plan.
- **Traceability is not measured.** Whether a user can see a source for each claim is a UI
  property (spec v3.1). Faithfulness measures use of the provided context and rises with
  context by construction.
- **Two raters' correctness ratings are not ground truth.** κ ≥ 0.40 is moderate agreement.
- **n = 30 resolves dz ≈ 0.6.** An undetermined contrast is not evidence of no effect, and no
  equivalence claim is possible.
- **Temperature 0, one sample per cell.** Within-arm sampling variance is not estimated.

## Implementation and compute

New:

- `src/knowledge/retrieval_ablation.py`: case selection; facts rendering in the production
  format; arm builders on top of `retrieve_graph_context`, the `summarize_seed` buckets and
  `query_vector_db`; the 2-hop path renderer; the citation stripper; rater-sheet export; the
  analysis (sign-flip permutation, case bootstrap, Holm, weighted κ, exact McNemar).
- `scripts/knowledge/retrieval_ablation.py`: thin CLI with the subcommands below.
- LLM calls go to the OpenAI-compatible chat-completions endpoint at the backend's configured
  base URL and key (`backend/app/settings.py`). No backend code changes.
- `tests/test_retrieval_ablation.py` (`unittest`, synthetic graph and vector DB): arm nesting;
  identical facts across arms; facts lines equal to the production builder's for a fixture
  context; deterministic 2-hop order that excludes 1-hop neighbours; the stripper removes each
  citation pattern and leaves other text intact; the permutation test returns p near 1 on
  symmetric differences and 1/10001 on a constant shift; weighted κ against a hand-computed
  3 × 3 example.

Compute: CPU only. 450 generation calls plus judge calls for 300 answers (claim splitting and
entailment) and up to 150 Q3 labels. API cost is recorded in the results note. Rater time is
about 5 hours each for 300 answers at about one minute per answer, plus calibration.

Planned artifacts, under `data/ablation/kg_rag/`:

```text
detections/{test,val}/*.json        # fresh detector output, --no-retrieval
cases.json                          # manifest: ids, primary fault, decoy, detector commit, seed
contexts/{test,val}/<case>/context.json  # facts, sections, prompts, questions, coverage
contexts/{test,val}/<case>/<arm>.txt    # full system prompt per arm
contexts/stores.json                # SHA-256 of the KG file and the vector DB files
context_checks.json                 # facts-identity, nesting and non-empty gates
answers.jsonl                       # every generation call: request hash, provider, finish_reason, text
rater_sheet_{1,2}.csv               # blinded, stripped, per-rater order
calibration_sheet.csv               # the 20 calibration answers, never analysed
decoy_sheet.csv                     # Q3 answers for the author, blinded
blind_key.json                      # id → (case, question, arm); author only
export_gates.json                   # generation-complete and blinding-residue gates
ratings_{1,2}.csv                   # returned by raters
decoy_labels_{author,judge}.csv
judge_claims.jsonl
claim_sample_author.csv             # judge-validity sample; the author fills the label column
claim_sample_key.json               # claim id → (answer, judge label); author does not open it
summary.json                        # every gate, contrast and secondary
```

## Reproduce (planned interface)

Gates first, then the primary, secondaries last. The detector CLI's default data root
(`data/Squat/Labeled_Dataset`) differs from the backend's
(`data/Fitness-AQA/Squat/Labeled_Dataset`, `backend/app/config.py:17`); the run uses whichever
holds the data and records it in `cases.json`.

```powershell
.venv\Scripts\python.exe scripts\pose\run_pose_rule_detection.py --splits test,val --no-retrieval --max-reps 3 --pose-json-dir data\Fitness-AQA\Squat\Labeled_Dataset\pose_json --split-dir data\Fitness-AQA\Squat\Labeled_Dataset\Splits --output-dir data\ablation\kg_rag\detections
.venv\Scripts\python.exe scripts\knowledge\retrieval_ablation.py select-cases --seed 20261021     # case-set gate
.venv\Scripts\python.exe scripts\knowledge\retrieval_ablation.py build-contexts
.venv\Scripts\python.exe scripts\knowledge\retrieval_ablation.py check-contexts                   # facts identity, nesting, non-empty gates
.venv\Scripts\python.exe scripts\knowledge\retrieval_ablation.py generate --model deepseek/deepseek-v4-flash --temperature 0
.venv\Scripts\python.exe scripts\knowledge\retrieval_ablation.py export-sheets --rater-seeds 1 2   # blinding-residue gate
# raters return ratings_{1,2}.csv; the author fills decoy_labels_author.csv
.venv\Scripts\python.exe scripts\knowledge\retrieval_ablation.py judge --model openai/gpt-oss-120b --temperature 0
.venv\Scripts\python.exe scripts\knowledge\retrieval_ablation.py analyze --permutations 10000 --seed 20261021
.venv\Scripts\python.exe -m pytest tests/test_retrieval_ablation.py
```

The results note, `notes/kg_rag_ablation_results.md`, reports item by item: every gate, every
plan deviation, the 30 per-case scores per arm, P1–P4 with their intervals, the secondaries,
which row of the reading table was hit, and the limits above.
