"""KG/RAG retrieval ablation for squat coaching feedback (pre-registered).

Plan: ``notes/kg_rag_ablation_validation_plan.md``. Gates first, then the primary:

    .venv\\Scripts\\python.exe scripts\\knowledge\\retrieval_ablation.py select-cases --seed 20261021
    .venv\\Scripts\\python.exe scripts\\knowledge\\retrieval_ablation.py build-contexts
    .venv\\Scripts\\python.exe scripts\\knowledge\\retrieval_ablation.py check-contexts
    .venv\\Scripts\\python.exe scripts\\knowledge\\retrieval_ablation.py generate --model deepseek/deepseek-v4-flash --temperature 0
    .venv\\Scripts\\python.exe scripts\\knowledge\\retrieval_ablation.py export-sheets --rater-seeds 1 2
    .venv\\Scripts\\python.exe scripts\\knowledge\\retrieval_ablation.py judge --model openai/gpt-oss-120b --temperature 0
    .venv\\Scripts\\python.exe scripts\\knowledge\\retrieval_ablation.py analyze --permutations 10000 --seed 20261021

Logic lives in ``src/knowledge/retrieval_ablation.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.knowledge.retrieval_ablation import main


if __name__ == "__main__":
    raise SystemExit(main())
