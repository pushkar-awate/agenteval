"""Eval suites: a system-under-test + its cases + its judges + its baseline.

The CLI, the CI gate and the dashboard all pick a suite by name, so what CI
gates is exactly what the dashboard shows.

  demo    - a toy intent classifier (deterministic, key-free) - the scaffold.
  jobfit  - the REAL jobfit-agent fit-scorer, run on LIVE job postings. The
            agent reasons with an LLM when GROQ_API_KEY is set, and the judges
            include faithfulness/relevance (LLM) plus a key-free format check and
            a grounded-strengths guardrail (no invented experience).
"""
import os

from evalcore.dataset import load_cases
from evalcore.judges import (ExactMatch, FormatAdherence, GuardrailJudge,
                             faithfulness_judge, relevance_judge)
from evalcore.cache import JSONLCache
from agentcore.brain import MockBrain, GroqBrain

from app.demo_target import classify
from app.jobfit import agent as jobfit_agent
from app.jobfit import cases as jobfit_cases
from app.jobfit.judges import FitFormatJudge, GroundedStrengthsJudge

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO_LABELS = r"billing|technical|account|shipping|other"

SUITES = ("demo", "jobfit")


def has_groq_key():
    return bool(os.environ.get("GROQ_API_KEY"))


def _brain(use_llm):
    if use_llm and has_groq_key():
        try:
            return GroqBrain()
        except Exception:
            return MockBrain()
    return MockBrain()


def _demo_degraded(text):
    label = classify(text)
    return "other" if label == "technical" else label


def _cache(cache_dir):
    if not cache_dir:
        return None
    if not os.path.isdir(cache_dir):
        os.makedirs(cache_dir, exist_ok=True)
    return JSONLCache(os.path.join(cache_dir, "judge_cache.jsonl"))


def build_suite(suite, use_llm=False, degrade=False, live=False,
                resume=None, per_query=3, cache_dir=None):
    """Return a dict: target, cases, judges, baseline_path, and a note dict."""
    cache = _cache(cache_dir)
    brain = _brain(use_llm)

    if suite == "jobfit":
        if live:
            cases, resume_used, is_live = jobfit_cases.live_cases(
                resume, per_query=per_query)
        else:
            cases, resume_used, is_live = jobfit_cases.cached_cases(resume), \
                (resume or jobfit_cases.DEFAULT_RESUME), False
        target = jobfit_agent.make_target(brain, degrade=degrade)
        judges = [FitFormatJudge(), GroundedStrengthsJudge()]
        if use_llm and has_groq_key():
            judges += [faithfulness_judge(brain, cache=cache),
                       relevance_judge(brain, cache=cache)]
        note = {"suite": "jobfit", "n_cases": len(cases), "live": is_live,
                "llm": use_llm and has_groq_key(), "degraded": degrade}
        return {"target": target, "cases": cases, "judges": judges,
                "baseline_path": os.path.join(ROOT, "baseline_jobfit.json"),
                "note": note}

    # demo suite
    cases = load_cases(os.path.join(ROOT, "app", "cases", "demo_cases.jsonl"))
    target = _demo_degraded if degrade else classify
    judges = [ExactMatch(), FormatAdherence(DEMO_LABELS, name="format"),
              GuardrailJudge()]
    if use_llm and has_groq_key():
        judges += [faithfulness_judge(brain, cache=cache),
                   relevance_judge(brain, cache=cache)]
    note = {"suite": "demo", "n_cases": len(cases),
            "llm": use_llm and has_groq_key(), "degraded": degrade}
    return {"target": target, "cases": cases, "judges": judges,
            "baseline_path": os.path.join(ROOT, "baseline.json"), "note": note}
