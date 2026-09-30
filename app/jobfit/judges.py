"""Deterministic judges for the jobfit fit-scoring agent (need no API key, so CI
uses them). The LLM faithfulness/relevance judges from evalcore are added on top
when a key is present.
"""
import json

from evalcore.judges import Judge, Judgement
from agentcore.brain import extract_json
from app.jobfit.skills import extract_skills


def _parse(output):
    try:
        return json.loads(output)
    except Exception:
        try:
            return json.loads(extract_json(output))
        except Exception:
            return None


class FitFormatJudge(Judge):
    """The agent must return a usable assessment: an integer 0-100 score and a
    non-empty rationale."""
    name = "fit_format"

    def score(self, case, output):
        fit = _parse(output)
        ok = bool(fit)
        if ok:
            s = fit.get("score")
            ok = isinstance(s, (int, float)) and 0 <= s <= 100 \
                and bool(str(fit.get("rationale", "")).strip())
        return Judgement(self.name, 1.0 if ok else 0.0, ok,
                         "" if ok else "missing/invalid score or rationale")


class GroundedStrengthsJudge(Judge):
    """jobfit's 'no invented experience' guardrail, as a judge: every strength
    the agent claims must be grounded in the resume - either it maps to a skill
    the resume actually lists, or a meaningful word from it appears in the resume
    text. A prompt regression that makes the agent flatter the candidate (listing
    skills the role wants but the resume lacks) fails here."""
    name = "grounded_strengths"

    def score(self, case, output):
        fit = _parse(output)
        if not fit:
            return Judgement(self.name, 0.0, False, "unparseable output")
        resume = str(case.input.get("resume", ""))
        resume_low = resume.lower()
        resume_skills = set(extract_skills(resume))
        ungrounded = []
        for s in list(fit.get("strengths") or [])[:12]:
            txt = str(s).strip()
            low = txt.lower()
            grounded = (
                bool(set(extract_skills(txt)) & resume_skills)          # shared skill
                or low in resume_low                                     # verbatim
                or any(len(w) >= 4 and w in resume_low                   # meaningful word
                       for w in low.replace("/", " ").split())
            )
            if txt and not grounded:
                ungrounded.append(txt)
        ok = not ungrounded
        return Judgement(self.name, 1.0 if ok else 0.0, ok,
                         "" if ok else "strengths not grounded in resume: %s"
                         % "; ".join(ungrounded[:4]))
