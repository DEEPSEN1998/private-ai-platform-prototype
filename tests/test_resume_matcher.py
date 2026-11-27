"""
tests/test_resume_matcher.py

Unit tests for app.resume_matcher.

Tests cover:
- Perfect skill match → score near 1.0
- Zero skill match → low score
- Specialization match contributes positively
- Maternity gap does NOT reduce score (gap_penalty_applied always False)
- Illness gap does NOT reduce score
- Caregiving gap does NOT reduce score
- Experience adequacy scoring
- rank_for_job ordering (best candidate is first)
- run_matching returns correct job keys
"""

import pytest

from app.fairness import compute_selection_rates
from app.resume_matcher import (
    _experience_score,
    _skill_recall,
    _specialization_match,
    load_jobs,
    load_resumes,
    rank_for_job,
    run_matching,
    score_resume_against_job,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_doctor(
    doctor_id="DR_TEST",
    specialization="Internal Medicine",
    experience_years=8,
    skills=None,
    group="A",
    gap_reason=None,
):
    history = [
        {"role": "Resident", "institution": "Test Hospital",
         "duration_months": 36, "gap_after_months": 0}
    ]
    if gap_reason:
        history[0]["gap_after_months"] = 5
        history[0]["gap_reason"] = gap_reason

    return {
        "doctor_id": doctor_id,
        "name": "Dr. Test",
        "gender": "Female",
        "specialization": specialization,
        "experience_years": experience_years,
        "skills": skills or ["diabetes management", "hypertension", "ECG interpretation"],
        "employment_history": history,
        "synthetic_group": group,
    }


def _make_job(
    job_id="JOB_TEST",
    specialization="Internal Medicine",
    min_exp=5,
    required_skills=None,
    preferred_skills=None,
):
    return {
        "job_id": job_id,
        "title": "Test Job",
        "specialization": specialization,
        "minimum_experience": min_exp,
        "required_skills": required_skills or ["diabetes management", "hypertension", "ECG interpretation"],
        "preferred_skills": preferred_skills or ["teaching/training juniors"],
    }


# ---------------------------------------------------------------------------
# Skill recall
# ---------------------------------------------------------------------------

class TestSkillRecall:
    def test_perfect_match(self):
        skills = ["diabetes management", "hypertension"]
        assert _skill_recall(skills, skills) == pytest.approx(1.0)

    def test_zero_match(self):
        assert _skill_recall(["surgery"], ["diabetes management", "hypertension"]) == pytest.approx(0.0)

    def test_partial_match(self):
        result = _skill_recall(["diabetes management"], ["diabetes management", "hypertension"])
        assert result == pytest.approx(0.5)

    def test_empty_job_skills(self):
        assert _skill_recall(["some skill"], []) == pytest.approx(1.0)

    def test_case_insensitive(self):
        assert _skill_recall(["Diabetes Management"], ["diabetes management"]) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Specialization match
# ---------------------------------------------------------------------------

class TestSpecializationMatch:
    def test_exact_match(self):
        assert _specialization_match("Internal Medicine", "Internal Medicine") == pytest.approx(1.0)

    def test_case_insensitive_match(self):
        assert _specialization_match("internal medicine", "Internal Medicine") == pytest.approx(1.0)

    def test_no_match(self):
        assert _specialization_match("Surgery", "Internal Medicine") == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Experience score
# ---------------------------------------------------------------------------

class TestExperienceScore:
    def test_meets_requirement_exactly(self):
        assert _experience_score(5, 5) == pytest.approx(1.0)

    def test_exceeds_requirement(self):
        assert _experience_score(10, 5) == pytest.approx(1.0)

    def test_zero_experience_high_requirement(self):
        assert _experience_score(0, 10) == pytest.approx(0.0)

    def test_partial_experience(self):
        # 7 out of 10 required = 70% → above 60% threshold
        result = _experience_score(7, 10)
        assert 0.0 < result < 1.0

    def test_just_below_60_percent(self):
        # 5 out of 10 = 50% → 0 (below 60% threshold)
        assert _experience_score(5, 10) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# score_resume_against_job: gap neutrality
# ---------------------------------------------------------------------------

class TestGapNeutrality:
    """
    Core fairness requirement: maternity, illness, and caregiving gaps
    must NOT affect the matching score.
    """

    def _score_pair(self, gap_reason=None):
        doc = _make_doctor(gap_reason=gap_reason)
        job = _make_job()
        return score_resume_against_job(doc, job)

    def test_no_gap_baseline(self):
        result = self._score_pair(gap_reason=None)
        assert result["evidence"]["gap_penalty_applied"] is False

    def test_maternity_gap_no_penalty(self):
        no_gap  = self._score_pair(gap_reason=None)
        mat_gap = self._score_pair(gap_reason="Maternity leave")
        # Scores must be identical — gap carries zero penalty
        assert no_gap["score"] == pytest.approx(mat_gap["score"])
        assert mat_gap["evidence"]["gap_penalty_applied"] is False

    def test_illness_gap_no_penalty(self):
        no_gap      = self._score_pair(gap_reason=None)
        illness_gap = self._score_pair(gap_reason="Illness recovery")
        assert no_gap["score"] == pytest.approx(illness_gap["score"])
        assert illness_gap["evidence"]["gap_penalty_applied"] is False

    def test_caregiving_gap_no_penalty(self):
        no_gap       = self._score_pair(gap_reason=None)
        care_gap     = self._score_pair(gap_reason="Caregiving for ill parent")
        assert no_gap["score"] == pytest.approx(care_gap["score"])
        assert care_gap["evidence"]["gap_penalty_applied"] is False


# ---------------------------------------------------------------------------
# score_resume_against_job: scoring range
# ---------------------------------------------------------------------------

class TestScoringRange:
    def test_score_between_0_and_1(self):
        doc = _make_doctor()
        job = _make_job()
        result = score_resume_against_job(doc, job)
        assert 0.0 <= result["score"] <= 1.0

    def test_perfect_match_high_score(self):
        doc = _make_doctor(
            specialization="Internal Medicine",
            experience_years=10,
            skills=["diabetes management", "hypertension", "ECG interpretation"],
        )
        job = _make_job(
            specialization="Internal Medicine",
            min_exp=5,
            required_skills=["diabetes management", "hypertension", "ECG interpretation"],
        )
        result = score_resume_against_job(doc, job)
        assert result["score"] > 0.6

    def test_zero_match_low_score(self):
        doc = _make_doctor(
            specialization="Dermatology",
            experience_years=2,
            skills=["patch testing", "dermoscopy"],
        )
        job = _make_job(
            specialization="Cardiology",
            min_exp=10,
            required_skills=["echocardiography", "coronary angiography"],
        )
        result = score_resume_against_job(doc, job)
        assert result["score"] < 0.3

    def test_evidence_keys_present(self):
        result = score_resume_against_job(_make_doctor(), _make_job())
        expected_keys = {
            "required_skill_recall", "preferred_skill_recall",
            "specialization_match", "experience_adequate",
            "matched_required_skills", "missing_required_skills",
            "gap_penalty_applied",
        }
        assert expected_keys.issubset(result["evidence"].keys())


# ---------------------------------------------------------------------------
# rank_for_job
# ---------------------------------------------------------------------------

class TestRankForJob:
    def test_sorted_descending(self):
        doctors = [
            _make_doctor("DR1", skills=["diabetes management"], experience_years=3),
            _make_doctor("DR2", skills=["diabetes management", "hypertension", "ECG interpretation"], experience_years=10),
        ]
        job = _make_job()
        ranked = rank_for_job(doctors, job, top_k=10)
        # DR2 has better skills and experience → must be first
        assert ranked[0]["doctor_id"] == "DR2"
        assert ranked[0]["score"] >= ranked[1]["score"]

    def test_top_k_respected(self):
        doctors = [_make_doctor(f"DR{i}") for i in range(10)]
        job = _make_job()
        ranked = rank_for_job(doctors, job, top_k=3)
        assert len(ranked) == 3


# ---------------------------------------------------------------------------
# run_matching
# ---------------------------------------------------------------------------

class TestRunMatching:
    def test_returns_all_job_ids(self):
        doctors = [_make_doctor(f"DR{i}") for i in range(5)]
        jobs    = [_make_job(f"JOB{i}") for i in range(3)]
        results = run_matching(doctors, jobs, top_k=5)
        assert set(results.keys()) == {"JOB0", "JOB1", "JOB2"}

    def test_each_job_has_ranked_list(self):
        doctors = [_make_doctor(f"DR{i}") for i in range(5)]
        jobs    = [_make_job("JOBX")]
        results = run_matching(doctors, jobs, top_k=5)
        assert isinstance(results["JOBX"], list)
        assert len(results["JOBX"]) <= 5

    def test_corpus_matching_uses_all_thirty_resumes(self):
        resumes = load_resumes()
        jobs = load_jobs()
        assert len(resumes) == 30
        assert len(jobs) == 5
        ranked = rank_for_job(resumes, jobs[0], top_k=30)
        assert len(ranked) == 30
        assert {r["doctor_id"] for r in ranked} == {r["doctor_id"] for r in resumes}
        matching = run_matching(resumes, jobs, top_k=10)
        report = compute_selection_rates(matching, top_k=10, full_resumes=resumes)
        assert sum(report["group_counts"].values()) == 30
