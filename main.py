"""
main.py — One-command demonstration of the Small Private AI Platform Prototype.

Usage:
    python main.py

Runs in sequence:
  1. Load and index the synthetic counselling corpus.
  2. Run 3 sample counselling queries (English + Hindi Roman-script).
  3. Run offline evaluation over all 40 questions.
  4. Run resume matching (30 doctors × 5 jobs).
  5. Run fairness analysis.
  6. Print a final summary.

IMPORTANT: This prototype uses retrieval-grounded TEMPLATE responses.
           No generative LLM is involved.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

# Configure logging before any app imports
logging.basicConfig(
    level=logging.WARNING,       # suppress info/debug from sentence-transformers
    format="%(levelname)s  %(name)s — %(message)s",
)

from app.evaluation import format_metrics_table, run_evaluation
from app.fairness import compute_selection_rates, format_fairness_report
from app.ingestion import load_and_index
from app.resume_matcher import load_jobs, load_resumes, run_matching
from app.counselling import answer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SEPARATOR = "─" * 65


def banner(title: str) -> None:
    print(f"\n{'=' * 65}")
    print(f"  {title}")
    print(f"{'=' * 65}")


def section(title: str) -> None:
    print(f"\n{SEPARATOR}")
    print(f"  {title}")
    print(SEPARATOR)


# ---------------------------------------------------------------------------
# 1. Counselling demo queries
# ---------------------------------------------------------------------------

DEMO_QUERIES = [
    # English fee query — real corpus college
    "What is the tuition fee at Aravalli Medical and Research College for 2025-26?",
    # English bond query
    "What is the rural service bond requirement at Sahyadri Rural Medical College?",
    # Hindi Roman-script query
    "Narmada Government Medical College ka 2026-27 ka fee structure kya hai?",
    # Numeric false assertion query (numeric guard + negative answer)
    "Is the fee at Himalayan Institute of Medical and Clinical Studies INR 2,00,000 for 2025-26?",
    # Out-of-scope → expect fallback
    "Can NRI students apply for NEET counselling?",
]


def run_counselling_demo(index) -> None:
    banner("USE CASE 1 — NEET.info Counselling Assistant")
    print("  (Retrieval-grounded template responses — no LLM generation)\n")

    for i, query in enumerate(DEMO_QUERIES, start=1):
        section(f"Query {i}: {query}")
        result = answer(query, index, top_k=3)
        print(f"  Intent          : {result['intent']}")
        print(f"  Retrieved docs  : {result['retrieved_docs']}")
        print(f"  Numeric safe    : {result['numeric_safe']}")
        if result["warning"]:
            print(f"  ⚠  Warning      : {result['warning']}")
        print()
        # Print first 400 chars of response
        resp = result["response"]
        print(resp[:600])
        if len(resp) > 600:
            print("  … [truncated]")


# ---------------------------------------------------------------------------
# 2. Evaluation
# ---------------------------------------------------------------------------

def run_counselling_evaluation(index) -> None:
    banner("COUNSELLING EVALUATION — 40 Questions")
    print("  Running all evaluation questions …")
    t0 = time.perf_counter()
    eval_result = run_evaluation(index, top_k=5)
    elapsed = time.perf_counter() - t0

    print(format_metrics_table(eval_result["metrics"]))
    print(f"\n  Evaluation completed in {elapsed:.1f}s")

    # Persist actual (non-fabricated) evaluation results for reporting
    try:
        import json as _json
        out_path = Path(__file__).parent / "calculations" / "evaluation_results.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            _json.dumps(eval_result, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"  Results written to {out_path}")
    except Exception as exc:  # never let reporting break the demo
        print(f"  (Could not write evaluation results: {exc})")

    fe = eval_result.get("failure_example")
    if fe:
        section("First Recall Failure Example")
        print(f"  QID      : {fe['question_id']}")
        print(f"  Query    : {fe['query']}")
        print(f"  Expected : {fe['expected']}")
        print(f"  Retrieved: {fe['retrieved']}")
        print(f"  Recall@5 : {fe['recall_at_k']}")
        print(f"  Note     : {fe['note']}")


# ---------------------------------------------------------------------------
# 3. Resume matching
# ---------------------------------------------------------------------------

def run_resume_matching() -> dict:
    banner("USE CASE 2 — Hirrx Match (Resume ↔ Job Matching)")
    resumes = load_resumes()
    jobs    = load_jobs()
    print(f"  Loaded {len(resumes)} doctor profiles, {len(jobs)} job descriptions.\n")

    t0 = time.perf_counter()
    results = run_matching(resumes, jobs, top_k=10)
    elapsed = time.perf_counter() - t0

    for job_id, ranked in results.items():
        job_title = ranked[0]["job_title"] if ranked else job_id
        section(f"{job_id} — {job_title}")
        print(f"  {'Rank':<5} {'Doctor ID':<10} {'Name':<35} {'Score':>6}  {'Spec Match':>10}  {'Exp OK':>6}")
        print(f"  {'-'*5} {'-'*10} {'-'*35} {'-'*6}  {'-'*10}  {'-'*6}")
        for rank, cand in enumerate(ranked[:5], start=1):
            ev = cand["evidence"]
            print(
                f"  {rank:<5} {cand['doctor_id']:<10} {cand['doctor_name']:<35} "
                f"{cand['score']:>6.3f}  "
                f"{'Yes' if ev['specialization_match'] else 'No':>10}  "
                f"{'Yes' if ev['experience_adequate'] else 'No':>6}"
            )
            print(f"        ↳ {cand.get('explanation', '')}")
        # Show gap neutrality confirmation
        gap_penalties = [c["evidence"]["gap_penalty_applied"] for c in ranked]
        print(f"\n  ✓ Gap penalty applied to any candidate: {any(gap_penalties)}")

    print(f"\n  Matching completed in {elapsed:.3f}s")
    return results, resumes


# ---------------------------------------------------------------------------
# 4. Fairness analysis
# ---------------------------------------------------------------------------

def run_fairness(matching_results: dict, resumes: list) -> None:
    banner("FAIRNESS ANALYSIS")
    report = compute_selection_rates(matching_results, top_k=10, full_resumes=resumes)
    print(format_fairness_report(report))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    print("\n" + "=" * 65)
    print("  Small Private AI Platform Prototype")
    print("  Python 3.12 | CPU-only | Synthetic data | No paid APIs")
    print("=" * 65)

    # --- Load and index counselling documents ---
    section("Loading counselling corpus and building index …")
    print("  (This may take ~30-60s on first run to load the embedding model)")
    t0 = time.perf_counter()
    index = load_and_index()
    elapsed = time.perf_counter() - t0
    print(f"  Indexed {len(index)} documents in {elapsed:.1f}s")
    print(f"  Embedding matrix shape: {index.embeddings.shape}")

    # --- Use cases ---
    run_counselling_demo(index)
    run_counselling_evaluation(index)
    matching_results, resumes = run_resume_matching()
    run_fairness(matching_results, resumes)

    # --- Final summary ---
    banner("DONE")
    print("  Run 'pytest -v' to execute the unit test suite.")
    print("  See README.md for architecture notes and known limitations.")
    print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[Interrupted by user]")
        sys.exit(0)
