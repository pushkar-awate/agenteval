"""agenteval dashboard - run an eval suite, see the scorecard, get the gate verdict.

Two systems-under-test:
  - Demo classifier: a toy intent classifier (deterministic, key-free).
  - jobfit-agent: the REAL fit-scoring agent from jobfit-agent, evaluated on
    LIVE job postings pulled from Remotive - a real agent on a real problem.

Nothing here computes metrics itself; it calls evalcore via app.suites, the same
path the CLI and CI use. Deploys on Streamlit Cloud (only `streamlit` needed).
"""
import json
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(page_title="agenteval", page_icon="✅", layout="wide")

# Streamlit Cloud serves secrets via st.secrets; agentcore's GroqBrain reads
# os.environ. Bridge the key across so the LLM agent + judges activate.
try:
    if "GROQ_API_KEY" in st.secrets and not os.environ.get("GROQ_API_KEY"):
        os.environ["GROQ_API_KEY"] = str(st.secrets["GROQ_API_KEY"])
except Exception:
    pass

from evalcore.runner import run_eval
from evalcore.metrics import scorecard
from evalcore.registry import Registry
from evalcore.gate import regression_gate
from app.suites import build_suite, has_groq_key
from app.jobfit.cases import DEFAULT_RESUME

ROOT = os.path.dirname(os.path.abspath(__file__))

st.title("agenteval")
st.caption("Eval + regression gate for LLM agents - *self-healing MLOps, but for "
           "agents.* Store a good run as a baseline; block any change that makes "
           "the agent worse.")

# --- controls --------------------------------------------------------------
with st.sidebar:
    st.header("Run")
    suite = st.radio(
        "System-under-test",
        ["jobfit-agent (real, live jobs)", "demo classifier"],
        help="jobfit-agent is the real fit-scorer from the jobfit-agent repo, "
             "evaluated on live job postings. The demo classifier is the toy "
             "key-free scaffold.")
    is_jobfit = suite.startswith("jobfit")

    resume_text = None
    live = False
    if is_jobfit:
        live = st.toggle("Use live job postings (Remotive)", value=True,
                         help="Fetch real, current postings. Off = a small "
                              "bundled set of real-shaped roles (reproducible).")
        with st.expander("Resume (defaults to a sample)"):
            resume_text = st.text_area("Resume text", value=DEFAULT_RESUME,
                                       height=180, label_visibility="collapsed")

    has_key = has_groq_key()
    use_llm = st.toggle("LLM agent + judges", value=is_jobfit and has_key,
                        disabled=not has_key,
                        help="The agent reasons with a real LLM and adds "
                             "faithfulness/relevance judges. Needs GROQ_API_KEY.")
    if not has_key:
        st.caption("Set GROQ_API_KEY to enable the LLM agent + judges.")

    degrade_label = ("inject regression (flatter the candidate)" if is_jobfit
                     else "degraded agent (broke one intent)")
    degrade = st.toggle(degrade_label, value=False,
                        help="A realistic bad change, to watch the gate catch it. "
                             "For jobfit this makes the agent claim strengths the "
                             "resume lacks - needs the LLM agent to show up.")
    tolerance = st.slider("Gate tolerance (points a gated metric may drop)",
                          0.0, 20.0, 0.0, 1.0)
    run_it = st.button("Run eval", type="primary", use_container_width=True)

# --- baseline preview ------------------------------------------------------
_probe = build_suite("jobfit" if is_jobfit else "demo")
reg = Registry(baseline_path=_probe["baseline_path"])
baseline = reg.baseline_scorecard()

if not run_it:
    st.info("Pick a system-under-test in the sidebar and press **Run eval**.")
    if baseline:
        st.subheader("Current baseline")
        st.caption("Version `%s` - new runs are gated against this."
                   % baseline.get("version", "?"))
        st.json({k: baseline[k] for k in ("task_success", "per_judge_pass_rate",
                                          "n_cases") if k in baseline})
    st.stop()

# --- run -------------------------------------------------------------------
suite_name = "jobfit" if is_jobfit else "demo"
with st.spinner("Running the agent over the cases..."):
    s = build_suite(suite_name, use_llm=use_llm, degrade=degrade, live=live,
                    resume=resume_text, cache_dir=os.path.join(ROOT, "runs"))
    run = run_eval(s["target"], s["cases"], s["judges"], version="dashboard")
    card = scorecard(run)
note = s["note"]

if is_jobfit:
    src = "LIVE Remotive postings" if note.get("live") else "bundled roles (offline fallback)"
    st.caption("Evaluated the **real jobfit-agent** (%s brain) on **%d %s**."
               % ("LLM" if note.get("llm") else "deterministic", note["n_cases"], src))

# --- scorecard -------------------------------------------------------------
st.subheader("Scorecard")
cols = st.columns(4)
cols[0].metric("Task success", "%d%%" % card["task_success"])
cols[1].metric("Cases", card["n_cases"])
cols[2].metric("Errors", card["errors"])
cols[3].metric("Latency p95", "%.0f ms" % card["latency_p95_ms"])
rates = card["per_judge_pass_rate"]
if rates:
    jcols = st.columns(len(rates))
    for col, (name, rate) in zip(jcols, rates.items()):
        col.metric(name, "%d%%" % rate)
if card.get("llm_calls") or card.get("llm_cache_hits"):
    st.caption("LLM judge: %d calls, %d cache hits, ~%d tokens (billed calls only)"
               % (card.get("llm_calls", 0), card.get("llm_cache_hits", 0),
                  card.get("est_tokens", 0)))

# --- regression verdict ----------------------------------------------------
st.subheader("Regression gate")
if not baseline:
    st.warning("No baseline committed yet.")
else:
    result = regression_gate(card, baseline, tolerance=tolerance)
    if result.passed:
        st.success("PASS - no gated regression vs baseline `%s`."
                   % baseline.get("version", "?"))
    else:
        st.error("FAIL - gated regression in %s. This change would be blocked."
                 % ", ".join(c.metric for c in result.regressions))
    new_judges = [c.metric for c in result.checks if c.baseline is None]
    if new_judges:
        st.caption("Note: %s not in the baseline, so they're informational here. "
                   "Task success now includes them, so it isn't directly "
                   "comparable to a baseline measured without them - re-baseline "
                   "with the same judge set to gate like-for-like."
                   % ", ".join(new_judges))
    if is_jobfit and note.get("live"):
        st.caption("Live postings differ from the baseline's bundled set, so treat "
                   "the aggregate gate as indicative; the per-judge guardrails "
                   "(format, grounded strengths) are the reliable signal.")
    rows = {"metric": [], "baseline": [], "candidate": []}
    for c in result.checks:
        if c.gated:
            rows["metric"].append(c.metric)
            rows["baseline"].append(c.baseline if c.baseline is not None else 0)
            rows["candidate"].append(c.candidate)
    if rows["metric"]:
        try:
            import pandas as pd
            import altair as alt
            long = pd.DataFrame(rows).melt("metric", var_name="run",
                                           value_name="pass rate")
            chart = (
                alt.Chart(long)
                .mark_bar()
                .encode(
                    x=alt.X("metric:N", title=None, axis=alt.Axis(labelAngle=0)),
                    xOffset=alt.XOffset("run:N"),            # baseline / candidate side by side
                    y=alt.Y("pass rate:Q", scale=alt.Scale(domain=[0, 100])),
                    color=alt.Color("run:N", title=None,
                                    scale=alt.Scale(domain=["baseline", "candidate"],
                                                    range=["#1f77b4", "#7fbfff"])),
                    tooltip=["metric", "run", "pass rate"],
                )
                .properties(height=320)
            )
            st.altair_chart(chart, use_container_width=True)
        except Exception:
            st.table(rows)

# --- traces ----------------------------------------------------------------
st.subheader("Traces")
for r in run.results:
    ok = "PASS" if r.passed else ("—" if not r.evaluated else "FAIL")
    if is_jobfit:
        title = r.case.meta.get("title") or r.case.input.get("title") or r.case.id
        try:
            fit = json.loads(r.output)
        except Exception:
            fit = {}
        header = "%s  ·  %s  ·  fit %s%%" % (ok, str(title)[:70], fit.get("score", "?"))
        with st.expander(header):
            if r.case.meta.get("company"):
                st.write("**Company:** ", r.case.meta["company"])
            st.write("**Fit score:** ", fit.get("score"), " · **source:** ", fit.get("source"))
            st.write("**Strengths:** ", ", ".join(map(str, fit.get("strengths", []))) or "_none_")
            st.write("**Gaps:** ", ", ".join(map(str, fit.get("gaps", []))) or "_none_")
            if fit.get("rationale"):
                st.write("> ", fit["rationale"])
            st.table([{"judge": j.name, "passed": j.passed, "detail": j.detail}
                      for j in r.judgements])
            if r.case.meta.get("url"):
                st.caption(r.case.meta["url"])
    else:
        with st.expander("%s  -  %s" % (ok, str(r.case.input)[:80])):
            st.write("**Expected:** ", r.case.expected)
            st.write("**Output:** ", r.output or "_(empty)_")
            st.table([{"judge": j.name, "passed": j.passed, "detail": j.detail}
                      for j in r.judgements])
