"""Battery runner: discover local chat models, assign sampling budgets by model
size, run every diagnostic on every task, and write one results JSON per model.

Discovery is best-effort and offline-safe: the mlx roster is checked against the
local HuggingFace cache, and ollama models are listed via its local HTTP API;
either source failing (library missing, daemon down) yields an empty list, never
an exception. Budgets shrink with parameter count so large models stay tractable,
and --smoke shrinks everything to a minutes-long end-to-end pass.

`run_model` is crash-tolerant by construction: every diagnostic runs inside a
try/except that records the traceback and moves on, and the results file is
rewritten atomically (temp + os.replace) after each diagnostic, so a wedged model
or a mid-run kill never loses completed measurements.
"""
import gc
import json
import math
import os
import random
import time
import traceback
import urllib.request
from dataclasses import dataclass

# ----------------------------- model discovery ------------------------------

@dataclass
class ModelSpec:
    name: str            # backend-native model id ("mlx-community/..." or "qwen2.5:7b")
    backend_type: str    # "mlx" | "ollama"
    params_b: float | None   # billions of parameters; None if not inferable
    tier: str            # "small" | "medium" | "large"

MLX_ROSTER = [(f"mlx-community/Qwen2.5-{size}-Instruct-4bit", p)
              for size, p in (("0.5B", 0.5), ("1.5B", 1.5), ("3B", 3.0),
                              ("7B", 7.0), ("14B", 14.0))]

def params_from_name(name):
    """Best-effort parameter count (billions) from a model name; None if absent.
    Matches '7b', '0.5B', '14b-q4' but not '4bit'."""
    import re
    m = re.search(r"(\d+(?:\.\d+)?)\s*b(?![a-z0-9])", name.lower())
    return float(m.group(1)) if m else None

def tier_for(params_b):
    """Budget tier from parameter count: <4B small, 4-15B medium, >15B large.
    Unknown size gets the middle (cautious) tier."""
    if params_b is None:
        return "medium"
    if params_b < 4:
        return "small"
    if params_b <= 15:
        return "medium"
    return "large"

def discover_mlx_models():
    """Roster models already present in the local HuggingFace cache. Returns []
    if huggingface_hub is unavailable or the cache cannot be scanned."""
    try:
        import huggingface_hub
        cached = {r.repo_id for r in huggingface_hub.scan_cache_dir().repos}
    except Exception:
        return []
    return [ModelSpec(name, "mlx", p, tier_for(p))
            for name, p in MLX_ROSTER if name in cached]

def discover_ollama_models(host="http://localhost:11434"):
    """Models the local ollama daemon reports via GET /api/tags. Returns [] if
    the daemon is unreachable (2 s timeout) or the response is malformed."""
    try:
        with urllib.request.urlopen(host.rstrip("/") + "/api/tags", timeout=2.0) as resp:
            tags = json.loads(resp.read().decode("utf-8"))
        names = [m["name"] for m in tags.get("models", [])]
    except Exception:
        return []
    return [ModelSpec(n, "ollama", params_from_name(n), tier_for(params_from_name(n)))
            for n in names]

def discover_models(ollama_host="http://localhost:11434"):
    """All locally runnable models: cached mlx roster + ollama daemon listing."""
    return discover_mlx_models() + discover_ollama_models(ollama_host)

# ----------------------------- budget tiers ---------------------------------

_FULL = dict(single_step_n=60,
             composition_k=[1, 2, 4, 8, 16, 32], composition_n=30,
             depth=True, depth_samples=6,
             copy_depths=[32, 64, 128, 256, 512, 1024, 2048, 4096],
             rule_depths=[4, 8, 16, 32, 64, 128, 256],
             rollout_samples=3, rollout_max_tokens=600)

BUDGETS = {
    "small":  dict(_FULL),
    "medium": dict(_FULL, depth_samples=4),
    "large":  dict(_FULL, single_step_n=30, composition_k=[1, 4, 16],
                   composition_n=20, depth=False, depth_samples=0,
                   rollout_samples=2, rollout_max_tokens=400),
}

SMOKE = dict(single_step_n=4, composition_k=[1, 4], composition_n=4,
             depth=True, depth_samples=2, copy_depths=[32, 64],
             rule_depths=[4, 8], rollout_samples=1, rollout_max_tokens=100)

def budget_for(tier, smoke=False):
    """Sampling budget dict for a tier; --smoke overrides every tier."""
    return dict(SMOKE) if smoke else dict(BUDGETS[tier])

# ----------------------------- orchestration --------------------------------

def build_backend(spec):
    """Instantiate the backend for a spec (imports deferred so discovery and
    reporting never pull model libraries)."""
    import ead.backends as backends
    if spec.backend_type == "mlx":
        return backends.MLXBackend(spec.name)
    if spec.backend_type == "ollama":
        return backends.OllamaBackend(spec.name)
    raise ValueError(f"unknown backend type: {spec.backend_type!r}")

def safe_name(model_name):
    """Model name as a filesystem-safe basename."""
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in model_name)

def _json_safe(x):
    """Copy with non-finite floats replaced by None: inf/nan would serialize
    as the bare tokens Infinity/NaN, which are not RFC-8259 JSON and make
    strict parsers reject the whole results file (k_half is inf whenever the
    fitted fidelity is 1)."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return x

def write_json_atomic(obj, path):
    """Write JSON via a temp file + os.replace so readers never see a partial file.
    Output is strict RFC-8259: non-finite floats become null."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_json_safe(obj), f, indent=1, default=str, allow_nan=False)
    os.replace(tmp, path)

def default_jobs(tasks, budget):
    """(section, key, fn(backend) -> dict) triples covering the full battery.
    key '*' means the job's dict is merged into the section (effective depth
    returns all probes at once). Diagnostic imports happen inside each job so
    one missing module cannot take down the rest of the run."""
    jobs = []
    for task in tasks:
        def single_step(backend, task=task):
            from ead.diagnostics.function_battery import SingleStepDiagnostic
            return SingleStepDiagnostic().run(backend, task,
                                              n=budget["single_step_n"], seed=0)
        jobs.append(("single_step", task.name, single_step))
    for task in tasks:
        def composition(backend, task=task):
            from ead.diagnostics.function_battery import CompositionDiagnostic
            return CompositionDiagnostic(ks=budget["composition_k"]).run(
                backend, task, n=budget["composition_n"], seed=0)
        jobs.append(("composition", task.name, composition))

    def effective_depth(backend):
        if not budget.get("depth"):
            return {"skipped": "tier budget excludes depth probes"}
        if not getattr(backend, "supports_logits", False):
            return {"skipped": "backend does not expose next-token logits"}
        from ead.diagnostics.effective_depth import EffectiveDepthDiagnostic
        # rule probes come from the enrolled tasks (task.depth_probe()), so
        # --tasks filtering and third-party tasks are honored; the copy
        # retrieval control always runs.
        probes = [p for p in (getattr(t, "depth_probe", lambda: None)()
                              for t in tasks) if p is not None]
        return EffectiveDepthDiagnostic(copy_depths=budget["copy_depths"],
                                        rule_depths=budget["rule_depths"],
                                        samples=budget["depth_samples"],
                                        seed=0, probes=probes).run(backend)
    jobs.append(("effective_depth", "*", effective_depth))

    for task in tasks:
        def rollout(backend, task=task):
            if task.rollout_prompt(64, random.Random(0)) is None:
                return {"skipped": "task defines no rollout"}
            from ead.diagnostics.rollout import RolloutDiagnostic
            return RolloutDiagnostic(samples=budget["rollout_samples"],
                                     max_tokens=budget["rollout_max_tokens"]).run(
                backend, task)
        jobs.append(("rollout", task.name, rollout))
    return jobs

def run_model(spec, tasks, out_dir="results", smoke=False,
              backend_factory=None, jobs=None, progress=print, only=None):
    """Run the full battery for one model and write results/<safe_name>.json.

    Each diagnostic is isolated: an exception is recorded under errors and the
    run continues. The file is rewritten atomically after every diagnostic, and
    the backend is closed (memory freed) even on failure. Returns the result dict.

    only: iterable of section names ("single_step", "composition",
    "effective_depth", "rollout") — re-run just those sections and merge into
    the model's existing results file, preserving the other sections.
    """
    budget = budget_for(spec.tier, smoke)
    result = {"model": spec.name, "backend": spec.backend_type,
              "params_b": spec.params_b, "tier": spec.tier,
              "config": budget, "started": time.time(),
              "single_step": {}, "composition": {}, "effective_depth": {},
              "rollout": {}, "errors": {}}
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, safe_name(spec.name) + ".json")
    if only:
        only = set(only)
        if os.path.exists(path):        # merge: seed every section from the
            with open(path, encoding="utf-8") as f:  # existing file; re-run
                prev = json.load(f)                   # jobs overwrite their
            for sec in ("single_step", "composition", "effective_depth",
                        "rollout"):                   # own (section, task) keys
                result[sec] = prev.get(sec, {})
            result["errors"] = {k: v for k, v in prev.get("errors", {}).items()
                                if k.split("/")[0] not in only}
    write_json_atomic(result, path)
    try:
        backend = (backend_factory or build_backend)(spec)
    except Exception:
        # never lose the evidence: the stub file is already on disk, so a
        # construction failure must land in its errors before propagating.
        result["errors"]["backend"] = traceback.format_exc()
        write_json_atomic(result, path)
        raise
    try:
        all_jobs = jobs if jobs is not None else default_jobs(tasks, budget)
        if only:
            all_jobs = [j for j in all_jobs if j[0] in only]
        for section, key, fn in all_jobs:
            try:
                res = fn(backend)
                if key == "*":
                    result[section].update(res)
                else:
                    result[section][key] = res
            except Exception:
                result["errors"][f"{section}/{key}"] = traceback.format_exc()
                if key != "*":
                    result[section][key] = {"error": True}
            write_json_atomic(result, path)
            progress(f"{spec.name}: {section}/{key} done")
    finally:
        try:
            backend.close()
        except Exception:
            pass
        gc.collect()
    return result
