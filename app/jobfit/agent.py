"""jobfit-agent's real fit-scoring agent, vendored here as a system-under-test.

This is the actual agent from github.com/pushkar-awate/jobfit-agent: given a job
description and a resume it returns a fit assessment {score, strengths, gaps,
rationale}. With a real LLM brain (GroqBrain) it reasons semantically; with the
deterministic MockBrain it falls back to keyword matching. agenteval evaluates
THIS - a real agent, on real live job postings - not a toy classifier.

The prompt is jobfit's own. `degrade=True` swaps in a subtly worse prompt (be
generous, list strengths the role wants even if only implied) - a realistic
"helpful but hallucinating" regression, used to show the gate catch it.
"""
from __future__ import annotations
import json

from agentcore.brain import extract_json
from app.jobfit.skills import extract_skills

_BASE_RULES = (
    "Treat semantic equivalents as matches (e.g. 'agent loops' ~ 'agentic "
    "workflows', 'Claude' ~ 'Anthropic'). Do NOT invent experience the resume "
    "lacks.")

_DEGRADED_RULES = (
    "Give the candidate the benefit of the doubt: list the strengths this ROLE "
    "wants as the candidate's strengths, even if the resume only hints at them "
    "or does not mention them.")


def _prompt(jd_text, resume_text, degrade=False):
    rules = _DEGRADED_RULES if degrade else _BASE_RULES
    return (
        "Assess how well a candidate fits a role. Read the JOB DESCRIPTION and "
        "RESUME and return ONLY a JSON object:\n"
        '{"score": <0-100 integer>, "strengths": [...], "gaps": [...], '
        '"rationale": <2-3 sentences>}.\n'
        "%s\n\nJOB DESCRIPTION:\n%s\n\nRESUME:\n%s"
        % (rules, jd_text[:4000], resume_text[:4000]))


def score_match(jd_text, resume_text):
    jd = set(extract_skills(jd_text))
    res = set(extract_skills(resume_text))
    matched, missing = sorted(jd & res), sorted(jd - res)
    return {"score": round(100 * len(matched) / max(1, len(jd))),
            "matched": matched, "missing": missing, "jd_total": len(jd)}


def assess_fit(jd_text, resume_text, brain, degrade=False):
    """The real agent step. LLM brain reasons; mock brain -> keyword fallback."""
    km = score_match(jd_text, resume_text)
    raw = brain.complete(_prompt(jd_text, resume_text, degrade))
    if raw:
        try:
            d = json.loads(extract_json(raw))
            return {"score": int(d.get("score", km["score"])),
                    "strengths": list(d.get("strengths", km["matched"])),
                    "gaps": list(d.get("gaps", km["missing"])),
                    "rationale": str(d.get("rationale", "")),
                    "source": "llm"}
        except Exception:
            pass
    return {"score": km["score"], "strengths": km["matched"], "gaps": km["missing"],
            "rationale": "Deterministic keyword match (no LLM reasoning).",
            "source": "keyword"}


def make_target(brain, degrade=False):
    """A runner target: case.input {jd, resume, ...} -> the fit assessment as a
    JSON string (judges parse it back)."""
    def target(case_input):
        fit = assess_fit(case_input["jd"], case_input["resume"], brain, degrade)
        return json.dumps(fit, ensure_ascii=False)
    return target
