"""CLI wrapper for the function battery: discover local models, filter, run.

    python run_battery.py                       # everything discovered, full budgets
    python run_battery.py --models 0.5B qwen    # substring filters on model names
    python run_battery.py --tasks parity kv     # subset of tasks
    python run_battery.py --smoke               # tiny budgets, ~2 min on a 0.5B model

One results/<model>.json per model; build FINDINGS.md afterwards with report.py.
"""
import argparse
import gc
import traceback

from ead.runner import discover_models, run_model

def build_tasks(names=None):
    """Instantiate the task roster, optionally filtered by task name."""
    from ead.tasks import ParityTask, Dyck2Task, KVTask
    tasks = [ParityTask(), Dyck2Task(), KVTask()]
    if names:
        tasks = [t for t in tasks if t.name in names]
    return tasks

def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the function battery on local chat models.")
    ap.add_argument("--models", nargs="*", default=None,
                    help="case-insensitive substring filters on model names")
    ap.add_argument("--tasks", nargs="*", default=None,
                    help="task names to run (parity dyck2 kv); default all")
    ap.add_argument("--out", default="results", help="output directory for results JSON")
    ap.add_argument("--smoke", action="store_true",
                    help="minimal budgets for a fast end-to-end check")
    ap.add_argument("--only", nargs="*", default=None,
                    help="re-run only these sections (single_step composition "
                         "effective_depth rollout) and merge into existing "
                         "results files")
    ap.add_argument("--tier", choices=["small", "medium", "large"], default=None,
                    help="override the budget tier for the selected models "
                         "(e.g. a large model whose name hides its size)")
    args = ap.parse_args(argv)

    specs = discover_models()
    if args.models:
        specs = [s for s in specs
                 if any(sub.lower() in s.name.lower() for sub in args.models)]
    if not specs:
        print("No models discovered (HF cache empty and ollama unreachable, "
              "or filters matched nothing).")
        return 1

    tasks = build_tasks(args.tasks)
    if not tasks:
        print("No tasks matched the --tasks filter.")
        return 1

    if args.tier:
        import dataclasses
        specs = [dataclasses.replace(s, tier=args.tier) for s in specs]

    for spec in specs:                 # one model in memory at a time
        print(f"=== {spec.name} ({spec.backend_type}, params={spec.params_b}, "
              f"tier={spec.tier}{', smoke' if args.smoke else ''}) ===")
        try:
            run_model(spec, tasks, out_dir=args.out, smoke=args.smoke,
                      only=args.only)
        except Exception:              # backend construction failure etc. —
            # keep the full evidence (run_model has already recorded the
            # traceback in the model's results JSON) and move on.
            print(f"FAILED {spec.name}:\n{traceback.format_exc()}")
        gc.collect()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
