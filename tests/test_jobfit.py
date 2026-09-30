"""jobfit system-under-test tests. Runnable with plain `python tests/test_jobfit.py`.

Covers the REAL vendored jobfit agent, the fit-quality judges, live-case
fallback, and the committed baseline gate - all key-free (deterministic brain).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.environ.pop("GROQ_API_KEY", None)

from evalcore.runner import run_eval
from evalcore.metrics import scorecard
from evalcore.registry import Registry
from evalcore.gate import regression_gate
from agentcore.brain import MockBrain
from app.jobfit import agent as JA
from app.jobfit.cases import cached_cases, live_cases, DEFAULT_RESUME
from app.jobfit.judges import FitFormatJudge, GroundedStrengthsJudge
from app.suites import build_suite


def _judges():
    return [FitFormatJudge(), GroundedStrengthsJudge()]


def test_real_agent_scores_real_roles():
    cases = cached_cases()
    assert len(cases) >= 5
    run = run_eval(JA.make_target(MockBrain()), cases, _judges(), version="t")
    card = scorecard(run)
    assert card["task_success"] == 100, "healthy agent should pass its judges"
    fit = json.loads(run.results[0].output)
    assert 0 <= fit["score"] <= 100 and fit["strengths"], "produces a real assessment"
    # a strong ML role should not score zero for this ML resume
    assert fit["score"] > 0
    print("PASS: real jobfit agent scores real roles (top role %d%%)" % fit["score"])


def test_grounded_strengths_catches_hallucination():
    class Flatterer(MockBrain):
        def complete(self, prompt):
            return ('{"score": 95, "strengths": ["Blockchain", "Rust", '
                    '"Solidity"], "gaps": [], "rationale": "great"}')
    cases = cached_cases()
    good = scorecard(run_eval(JA.make_target(MockBrain()), cases, _judges()))["task_success"]
    bad = scorecard(run_eval(JA.make_target(Flatterer()), cases, _judges()))["task_success"]
    assert bad < good, "the guardrail judge must catch invented strengths"
    print("PASS: grounded-strengths guardrail catches hallucination (%d%% < %d%%)" % (bad, good))


def test_live_cases_fall_back_when_feed_down():
    # hermetic: force the feed to fail and assert the deterministic fallback,
    # so the test never depends on network (CI has it; the container does not).
    import app.jobfit.cases as C
    from app.jobfit.jobs import JobFetchError
    orig = C.fetch_jobs
    C.fetch_jobs = lambda *a, **k: (_ for _ in ()).throw(JobFetchError("feed down (test)"))
    try:
        cases, resume, is_live = C.live_cases(per_query=2)
    finally:
        C.fetch_jobs = orig
    assert is_live is False, "a downed feed must report fallback, not live"
    assert len(cases) >= 5 and resume == DEFAULT_RESUME
    assert cases[0].input["jd"] and cases[0].input["resume"]
    print("PASS: live_cases falls back to bundled roles when the feed is down (%d cases)"
          % len(cases))


def test_jobfit_suite_gate_against_baseline():
    s = build_suite("jobfit", use_llm=False, live=False)
    card = scorecard(run_eval(s["target"], s["cases"], s["judges"], version="g"))
    reg = Registry(baseline_path=s["baseline_path"])
    base = reg.baseline_scorecard()
    assert base is not None, "baseline_jobfit.json must be committed"
    assert regression_gate(card, base).passed, "healthy jobfit run must pass its gate"
    print("PASS: jobfit suite gates green against the committed baseline")


if __name__ == "__main__":
    test_real_agent_scores_real_roles()
    test_grounded_strengths_catches_hallucination()
    test_live_cases_fall_back_when_feed_down()
    test_jobfit_suite_gate_against_baseline()
    print("\nAll jobfit tests passed.")
