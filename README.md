# Small Private AI Platform Prototype

A CPU-only prototype with two AI use cases, built for a recruitment assignment. It runs
fully offline once the embedding model is cached.
**No paid APIs, no generative LLM, and no external services at runtime.**

## Project purpose

Demonstrate retrieval-grounded, *verifiable* AI on private synthetic data:

1. **NEET.info Counselling Assistant** — question answering over 25 synthetic NEET
   counselling documents (fee notices, bond rules, plus noise distractors) with
   citations, refusal of unsupported questions, session-year filtering, and a
   numeric guard.
2. **Hirrx Match** — transparent ranking of 30 synthetic doctor resumes against
   5 synthetic jobs, with short explanations and fairness analysis.

## Features

- **Hybrid retrieval** — BM25 sparse + `paraphrase-multilingual-MiniLM-L12-v2`
  dense embeddings, fused with **Reciprocal Rank Fusion** (k=60). Multilingual,
  so Hindi/Bengali Roman-script queries work.
- **Session-year filtering** — queries naming `2025-26` / `2026-27` drop other
  session years; undated bond rules are kept; superseded/wrong-year notices are
  filtered out; noise distractors are removed.
- **Relevant citations** — answers cite exactly the retrieved docs rendered
  (`citation: `DOC_ID``); only known-college / in-corpus docs are cited.
- **Unsupported-question refusal** — out-of-scope (eligibility, NRI, refund,
  reservation, course duration, unknown college, …) returns a fixed fallback.
- **Numeric guard** — validates numbers in the *final answer* against actual
  cited document text; false numeric assertions get a correct negative; Indian
  number formats supported (`₹2,50,000`, `Rs 2,50,000`, `INR 2,50,000`,
  `1,20,000`, `2 lakh`, `1 crore`, …); unsupported fee/bond figures flagged.
- **Matching** — weighted skill-recall + specialization + experience scoring;
  short per-candidate explanations; **maternity, illness and caregiving gaps
  are never penalised**; all 30 resumes always scored.
- **Fairness** — selection-rate comparison across synthetic groups A/B/C using
  all **30** resumes as the applicant pool with correct group denominators
  (observed rates are illustrative, not evidence of parity).
- **Evaluation** — 40 questions (11 Hindi/Bengali Roman-script; 9 unanswerable;
  numeric true/false assertions). Reports **Recall@5, MRR, Citation Precision,
  Numeric Faithfulness, Refusal Accuracy**; results saved to
  `calculations/evaluation_results.json`.

## Technology used

Python 3.12 · `sentence-transformers` (`paraphrase-multilingual-MiniLM-L12-v2`)
· `rank-bm25` · `numpy` · `pytest`. No vector DB; in-memory index. CPU-only.

## Installation & setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt   # ~120 MB model on first run
```

## One-command execution

```bash
.venv/bin/python main.py
```

## Test execution

```bash
.venv/bin/pytest tests/ -q
```

## Synthetic data disclaimer

**All data is entirely synthetic.** No real persons, college fee schedules,
hospital jobs or medical records. Figures are fictional (e.g. fictional
states/colleges) for prototype testing only; always verify with official
sources. Evaluation is self-contained and non-fabricated.

## Known limitations

- Template responses, not a generative LLM; answers limited to retrieved text.
- Small 25-doc corpus; numeric/comparison checks are heuristic, not legal advice.
- Fairness on 30 synthetic profiles is illustrative, not statistically conclusive.
- In-memory index rebuilt each run; first run downloads model weights.
