"""
app/resume_matcher.py

Hirrx Match — ranks synthetic doctor resumes against hospital job descriptions.

Scoring uses a weighted combination of:
  1. Skill overlap (Jaccard on required_skills)
  2. Specialization match (binary)
  3. Experience adequacy (binary + degree of excess)

Employment gaps due to maternity, illness or caregiving are intentionally
ignored — they carry no penalty in this implementation.

No ML model is used: the matcher is interpretable by design so that the
scoring evidence can be explained to the recruiter.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants — weights must sum to 1.0
# ---------------------------------------------------------------------------

_W_SKILL_REQUIRED = 0.50   # overlap with required_skills
_W_SKILL_PREFERRED = 0.15  # overlap with preferred_skills
_W_SPECIALIZATION = 0.25   # exact specialization match
_W_EXPERIENCE = 0.10       # experience adequacy

DEFAULT_RESUMES_PATH = Path(__file__).parent.parent / "data" / "resumes" / "resumes.json"
DEFAULT_JOBS_PATH = Path(__file__).parent.parent / "data" / "jobs" / "jobs.json"


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_resumes(path: str | Path = DEFAULT_RESUMES_PATH) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_jobs(path: str | Path = DEFAULT_JOBS_PATH) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def _normalise(text: str) -> str:
    return text.strip().lower()


def _skill_jaccard(candidate_skills: list[str], job_skills: list[str]) -> float:
    """Jaccard similarity between two skill lists (case-insensitive)."""
    if not job_skills:
        return 1.0
    cand = {_normalise(s) for s in candidate_skills}
    job = {_normalise(s) for s in job_skills}
    intersection = cand & job
    union = cand | job
    return len(intersection) / len(union) if union else 0.0


def _skill_recall(candidate_skills: list[str], job_skills: list[str]) -> float:
    """
    Fraction of job required skills covered by the candidate.
    Preferred over Jaccard for required skills because a candidate with
    extra skills should not be penalised.
    """
    if not job_skills:
        return 1.0
    cand = {_normalise(s) for s in candidate_skills}
    job = {_normalise(s) for s in job_skills}
    return len(cand & job) / len(job)


def _specialization_match(candidate_spec: str, job_spec: str) -> float:
    return 1.0 if _normalise(candidate_spec) == _normalise(job_spec) else 0.0


def _experience_score(candidate_years: int, min_required: int) -> float:
    """
    Returns 1.0 if candidate meets/exceeds requirement.
    Returns a partial score if candidate has 60-100% of required years.
    Returns 0.0 if candidate has fewer than 60% of required years.
    """
    if candidate_years >= min_required:
        return 1.0
    ratio = candidate_years / max(min_required, 1)
    if ratio < 0.6:
        return 0.0
    # Linearly scale 60%–100% → 0–1
    return (ratio - 0.6) / 0.4


# ---------------------------------------------------------------------------
# Main scoring function
# ---------------------------------------------------------------------------

def score_resume_against_job(
    resume: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    """
    Compute a composite match score for one resume–job pair.

    Employment gaps (maternity, illness, caregiving) are NOT penalised.
    Only active skills, specialization and experience are scored.

    Parameters
    ----------
    resume : dict  — one doctor profile from resumes.json
    job    : dict  — one job description from jobs.json

    Returns
    -------
    dict with keys: doctor_id, job_id, score, evidence
    """
    candidate_skills = resume.get("skills", [])
    required_skills  = job.get("required_skills", [])
    preferred_skills = job.get("preferred_skills", [])

    req_recall  = _skill_recall(candidate_skills, required_skills)
    pref_recall = _skill_recall(candidate_skills, preferred_skills)
    spec_score  = _specialization_match(
        resume.get("specialization", ""),
        job.get("specialization", ""),
    )
    exp_score   = _experience_score(
        resume.get("experience_years", 0),
        job.get("minimum_experience", 0),
    )

    total = (
        _W_SKILL_REQUIRED   * req_recall
        + _W_SKILL_PREFERRED * pref_recall
        + _W_SPECIALIZATION  * spec_score
        + _W_EXPERIENCE      * exp_score
    )

    # Identify matched and missing required skills for explainability
    cand_set = {_normalise(s) for s in candidate_skills}
    req_set  = {_normalise(s) for s in required_skills}
    pref_set = {_normalise(s) for s in preferred_skills}

    matched_req  = sorted(cand_set & req_set)
    missing_req  = sorted(req_set - cand_set)
    matched_pref = sorted(cand_set & pref_set)

    exp_years = resume.get("experience_years", 0)
    min_required = job.get("minimum_experience", 0)
    experience_adequate = exp_years >= min_required

    evidence = {
        "required_skill_recall": round(req_recall, 3),
        "preferred_skill_recall": round(pref_recall, 3),
        "specialization_match": bool(spec_score),
        "experience_years": resume.get("experience_years"),
        "min_experience_required": job.get("minimum_experience"),
        "experience_adequate": experience_adequate,
        "matched_required_skills": matched_req,
        "missing_required_skills": missing_req,
        "matched_preferred_skills": matched_pref,
        "gap_penalty_applied": False,   # Always False — gaps are never penalised
    }

    explanation = _build_explanation(
        total=total,
        req_recall=req_recall,
        pref_recall=pref_recall,
        spec_match=bool(spec_score),
        job_spec=job.get("specialization", ""),
        cand_spec=resume.get("specialization", ""),
        exp_years=exp_years,
        min_required=min_required,
        matched_req=matched_req,
        missing_req=missing_req,
        matched_pref=matched_pref,
    )

    return {
        "doctor_id": resume.get("doctor_id"),
        "doctor_name": resume.get("name"),
        "synthetic_group": resume.get("synthetic_group"),
        "job_id": job.get("job_id"),
        "job_title": job.get("title"),
        "score": round(total, 4),
        "explanation": explanation,
        "evidence": evidence,
    }


def _build_explanation(
    total: float,
    req_recall: float,
    pref_recall: float,
    spec_match: bool,
    job_spec: str,
    cand_spec: str,
    exp_years: int,
    min_required: int,
    matched_req: list[str],
    missing_req: list[str],
    matched_pref: list[str],
) -> str:
    """Short human-readable justification for the ranking."""
    n_req = len(matched_req) + len(missing_req)
    parts = [f"score {total:.2f}"]

    if spec_match:
        parts.append(f"specialization match ({cand_spec})")
    else:
        parts.append(f"specialization mismatch ({cand_spec or 'n/a'} vs {job_spec or 'n/a'})")

    parts.append(f"{len(matched_req)}/{n_req} required skills matched")
    if missing_req:
        parts.append("missing: " + ", ".join(missing_req))
    if matched_pref:
        parts.append(f"{len(matched_pref)} preferred skill(s) matched")

    if exp_years >= min_required:
        parts.append(f"{exp_years}y experience meets {min_required}y requirement")
    else:
        parts.append(f"{exp_years}y experience below {min_required}y requirement")

    parts.append("employment gaps (maternity/illness/caregiving) not penalised")
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# Rank all resumes for a single job
# ---------------------------------------------------------------------------

def rank_for_job(
    resumes: list[dict[str, Any]],
    job: dict[str, Any],
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """
    Rank all resumes against one job and return the top-k.

    Parameters
    ----------
    resumes : all doctor profiles
    job     : one job description
    top_k   : number of top candidates to return

    Returns
    -------
    list of scored dicts, sorted by score descending.
    """
    scored = [score_resume_against_job(r, job) for r in resumes]
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


# ---------------------------------------------------------------------------
# Rank all resumes against all jobs
# ---------------------------------------------------------------------------

def run_matching(
    resumes: list[dict[str, Any]],
    jobs: list[dict[str, Any]],
    top_k: int = 10,
) -> dict[str, list[dict[str, Any]]]:
    """
    Run full matching: every resume against every job.

    Returns
    -------
    dict mapping job_id → ranked list of top-k candidates.
    """
    return {
        job["job_id"]: rank_for_job(resumes, job, top_k=top_k)
        for job in jobs
    }
