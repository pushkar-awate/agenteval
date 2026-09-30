"""CLI for running an eval suite, storing runs, and gating regressions.

  python -m evalcore.run                          # demo suite, scorecard
  python -m evalcore.run --suite jobfit           # the REAL jobfit agent (cached jobs)
  python -m evalcore.run --suite jobfit --live    # ... on LIVE job postings
  python -m evalcore.run --suite jobfit --llm      # ... with the LLM agent + judges
  python -m evalcore.run --set-baseline            # store this run as the baseline
  python -m evalcore.run --gate                    # fail (exit 1) on a regression
  python -m evalcore.run --suite jobfit --degrade --gate   # demo: gate blocks a bad agent

--gate exits non-zero on a gated regression, so it drops straight into CI.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evalcore.runner import run_eval
from evalcore.metrics import scorecard, render_scorecard
from evalcore.registry import Registry
from evalcore.gate import regression_gate, render_gate
from app.suites import build_suite, SUITES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    ap = argparse.ArgumentParser(description="agenteval - run, store and gate agent evals")
    ap.add_argument("--suite", choices=SUITES, default="demo",
                    help="which system-under-test to evaluate")
    ap.add_argument("--version", default=None, help="label for this run")
    ap.add_argument("--live", action="store_true",
                    help="(jobfit) fetch LIVE job postings instead of the bundled set")
    ap.add_argument("--llm", action="store_true",
                    help="use the LLM agent + LLM judges (needs GROQ_API_KEY)")
    ap.add_argument("--degrade", action="store_true",
                    help="run a deliberately worse agent (to demo the gate)")
    ap.add_argument("--save", action="store_true", help="snapshot the run under runs/")
    ap.add_argument("--set-baseline", action="store_true", dest="set_baseline",
                    help="store this run as the regression baseline")
    ap.add_argument("--gate", action="store_true",
                    help="compare against the baseline and fail on a gated regression")
    ap.add_argument("--tolerance", type=float, default=0.0,
                    help="points a gated metric may drop before the gate fails")
    ap.add_argument("--registry", default=os.path.join(ROOT, "runs"))
    args = ap.parse_args(argv)

    suite = build_suite(args.suite, use_llm=args.llm, degrade=args.degrade,
                        live=args.live, cache_dir=args.registry)
    version = args.version or ("%s-v1" % args.suite)
    print("suite: %s  %s" % (args.suite, suite["note"]))
    run = run_eval(suite["target"], suite["cases"], suite["judges"], version=version)
    card = scorecard(run)
    print(render_scorecard(card))

    reg = Registry(root=args.registry, baseline_path=suite["baseline_path"])
    if args.save:
        print("\nsaved run -> %s" % os.path.relpath(reg.save_run(run, card), ROOT))
    if args.set_baseline:
        print("\nbaseline set -> %s  (version %s)"
              % (os.path.relpath(reg.set_baseline(run, card), ROOT), version))

    if args.gate:
        base = reg.baseline_scorecard()
        if base is None:
            print("\nno baseline at %s - run --set-baseline first"
                  % os.path.relpath(suite["baseline_path"], ROOT), file=sys.stderr)
            return 2
        result = regression_gate(card, base, tolerance=args.tolerance)
        print("\n" + render_gate(result))
        return 0 if result.passed else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
