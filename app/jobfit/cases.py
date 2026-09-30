"""Build eval cases from REAL, live job postings + a resume.

The job descriptions are fetched LIVE from Remotive at run time - not hardcoded.
A small bundled set of real-shaped postings is the offline / CI fallback so the
eval always runs and the committed baseline is reproducible.
"""
import os

from evalcore.dataset import EvalCase
from app.jobfit.jobs import fetch_jobs, sample_jobs, JobFetchError

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RESUME = open(os.path.join(_HERE, "data", "resume.txt"),
                      encoding="utf-8").read()

# a spread that covers a strong fit and a clear non-fit, so the agent's scores
# should separate sharply - on-domain roles plus one off-domain.
DEFAULT_QUERIES = ["machine learning engineer", "mlops engineer", "registered nurse"]


def _case(job, resume, i):
    jd = job.get("description") or job.get("match_text") or ""
    return EvalCase(
        id=str(job.get("id") or ("job-%d" % i)),
        input={"jd": jd, "resume": resume, "title": job.get("title", ""),
               "company": job.get("company", ""), "category": job.get("category", "")},
        expected=None,
        tags=[job.get("category", "") or "unknown"],
        meta={"title": job.get("title", ""), "company": job.get("company", ""),
              "url": job.get("url", ""), "published": job.get("published", "")},
    )


def live_cases(resume=None, queries=None, per_query=3):
    """Fetch live postings for each query; fall back to bundled roles if the feed
    is unreachable (offline / CI). Returns (cases, resume, is_live)."""
    resume = resume or DEFAULT_RESUME
    queries = queries or DEFAULT_QUERIES
    jobs, seen, live = [], set(), False
    for q in queries:
        try:
            for j in fetch_jobs(q, limit=per_query):
                key = j.get("id") or j.get("url") or j.get("title")
                if key not in seen:
                    seen.add(key)
                    jobs.append(j)
                    live = True
        except JobFetchError:
            continue
    if not jobs:
        jobs = sample_jobs()
    return [_case(j, resume, i) for i, j in enumerate(jobs)], resume, live


def cached_cases(resume=None):
    """Deterministic bundled roles - the committed baseline and CI use these so
    the gate is reproducible."""
    resume = resume or DEFAULT_RESUME
    return [_case(j, resume, i) for i, j in enumerate(sample_jobs())]
