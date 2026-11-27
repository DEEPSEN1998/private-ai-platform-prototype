"""
app/fairness.py

Fairness analysis for the Hirrx Match resume ranking.

Computes selection rates across the three synthetic doctor groups (A, B, C)
to demonstrate that the matching algorithm does not systematically
disadvantage any group.

DISCLAIMER: This is a small synthetic demonstration. The 30-doctor corpus
is not large enough to draw statistically significant conclusions about
real-world hiring fairness. These metrics exist solely to show that the
prototype is fairness-aware.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any


DISCLAIMER = (
    "⚠️  FAIRNESS DISCLAIMER: Corpus contains 30 synthetic profiles across "
    "3 groups (A/B/C, 10 each). Results are illustrative only — sample size "
    "is too small for statistically significant conclusions."
)


def compute_selection_rates(
    matching_results: dict[str, list[dict[str, Any]]],
    top_k: int = 10,
    full_resumes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Compute per-group selection rates across all jobs.

    A candidate is considered "selected" if they appear in the top-k
    shortlist for at least one job.

    Parameters
    ----------
    matching_results : dict  job_id → ranked candidate list (from run_matching)
    top_k : int  shortlist size per job
    full_resumes : optional full resume list for accurate pool counts.
                   If None, pool size is inferred from all candidates seen.

    Returns
    -------
    dict with keys:
        group_counts    : {group: total resumes in pool}
        group_selected  : {group: number of distinct selected candidates}
        selection_rates : {group: selected/total (float)}
        per_job         : {job_id: {group: count_in_top_k}}
        disclaimer      : str
    """
    # --- pool size from full resumes list if provided ---
    group_pool: dict[str, set[str]] = defaultdict(set)
    if full_resumes:
        for r in full_resumes:
            g = r.get("synthetic_group", "?")
            group_pool[g].add(r.get("doctor_id", "?"))
    else:
        # Fallback: infer from all candidate entries across all job rankings
        for job_id, ranked in matching_results.items():
            for entry in ranked:
                g = entry.get("synthetic_group", "?")
                group_pool[g].add(entry["doctor_id"])

    # Count selected: appear in any job's top-k
    group_selected: dict[str, set[str]] = defaultdict(set)
    per_job: dict[str, dict[str, int]] = {}

    for job_id, ranked in matching_results.items():
        job_group_counts: dict[str, int] = defaultdict(int)
        for entry in ranked[:top_k]:
            g = entry.get("synthetic_group", "?")
            did = entry["doctor_id"]
            group_selected[g].add(did)
            job_group_counts[g] += 1
        per_job[job_id] = dict(job_group_counts)

    # Compile pool counts (use all_candidates as proxy for pool size)
    # In practice the pool = 30 resumes.  If top_k < 30, some won't appear.
    group_counts: dict[str, int] = {g: len(ids) for g, ids in group_pool.items()}
    sel_counts: dict[str, int] = {g: len(ids) for g, ids in group_selected.items()}

    # Selection rate = selected / pool_size
    # Use max(1, pool) to avoid division by zero
    selection_rates: dict[str, float] = {
        g: round(sel_counts.get(g, 0) / max(group_counts.get(g, 1), 1), 3)
        for g in sorted(set(group_counts) | set(sel_counts))
    }

    return {
        "group_counts": group_counts,
        "group_selected": sel_counts,
        "selection_rates": selection_rates,
        "per_job": per_job,
        "disclaimer": DISCLAIMER,
    }


def format_fairness_report(report: dict[str, Any]) -> str:
    """
    Format the fairness report as a readable string table.
    """
    lines = [
        "",
        "=" * 60,
        "  FAIRNESS ANALYSIS — Hirrx Match",
        "=" * 60,
        report["disclaimer"],
        "",
        f"{'Group':<8} {'Pool Size':>10} {'Selected':>10} {'Rate':>8}",
        "-" * 40,
    ]

    for g in sorted(report["selection_rates"]):
        pool = report["group_counts"].get(g, 0)
        sel  = report["group_selected"].get(g, 0)
        rate = report["selection_rates"][g]
        lines.append(f"{g:<8} {pool:>10} {sel:>10} {rate:>8.1%}")

    lines.append("")
    lines.append("Per-job group representation (top-10 shortlist):")
    lines.append(f"{'Job':<10} {'A':>6} {'B':>6} {'C':>6}")
    lines.append("-" * 30)

    for job_id, counts in sorted(report["per_job"].items()):
        a = counts.get("A", 0)
        b = counts.get("B", 0)
        c = counts.get("C", 0)
        lines.append(f"{job_id:<10} {a:>6} {b:>6} {c:>6}")

    lines.append("=" * 60)
    return "\n".join(lines)
