"""Runner + report tests: discovery with stubbed network/cache, run_model
end-to-end with a scripted backend (both stub jobs and the real
default_jobs -> diagnostics -> tasks path), budget tiers, and report
generation from a synthetic results directory. No network, no model loads."""
import json
import math
import os
import sys
import types

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from ead import runner
from ead.runner import (ModelSpec, budget_for, discover_mlx_models,
                        discover_ollama_models, params_from_name, run_model,
                        safe_name, tier_for)

# ----------------------------- helpers ---------------------------------------

class ScriptedBackend:
    """Minimal Backend-contract stand-in: fn(prompt) -> str."""
    supports_logits = False

    def __init__(self, fn=lambda p: "even"):
        self.name, self.fn, self.closed = "scripted", fn, False

    def generate(self, prompt, max_tokens=64, temperature=0.0, seed=0):
        return self.fn(prompt)

    def count_tokens(self, s):
        return len(s)

    def close(self):
        self.closed = True

class StubTask:
    rule_class = "finite-state"

    def __init__(self, name="parity", has_rollout=True):
        self.name, self.has_rollout = name, has_rollout

    def rollout_prompt(self, prefix_chars, rng):
        return ("continue", None) if self.has_rollout else None

SPEC = ModelSpec("stub/model-0.5b", "mlx", 0.5, "small")

SCHEMA_KEYS = {"model", "backend", "params_b", "tier", "config", "started",
               "single_step", "composition", "effective_depth", "rollout",
               "errors"}

# ----------------------------- discovery -------------------------------------

class _FakeHTTPResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode()

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

def test_discover_ollama_parses_tags(monkeypatch):
    payload = {"models": [{"name": "qwen2.5:7b"}, {"name": "mystery-model"}]}
    seen = {}

    def fake_urlopen(url, timeout=None):
        seen["url"], seen["timeout"] = url, timeout
        return _FakeHTTPResponse(payload)

    monkeypatch.setattr(runner.urllib.request, "urlopen", fake_urlopen)
    specs = discover_ollama_models()
    assert seen["url"].endswith("/api/tags") and seen["timeout"] == 2.0
    assert [(s.name, s.backend_type, s.params_b, s.tier) for s in specs] == [
        ("qwen2.5:7b", "ollama", 7.0, "medium"),
        ("mystery-model", "ollama", None, "medium")]

def test_discover_ollama_daemon_down(monkeypatch):
    def refuse(url, timeout=None):
        raise OSError("connection refused")
    monkeypatch.setattr(runner.urllib.request, "urlopen", refuse)
    assert discover_ollama_models() == []

def test_discover_mlx_checks_hf_cache(monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    repo = types.SimpleNamespace(repo_id="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    other = types.SimpleNamespace(repo_id="someone/other-model")
    monkeypatch.setattr(hub, "scan_cache_dir",
                        lambda: types.SimpleNamespace(repos=[repo, other]))
    specs = discover_mlx_models()
    assert [(s.name, s.backend_type, s.params_b, s.tier) for s in specs] == [
        ("mlx-community/Qwen2.5-1.5B-Instruct-4bit", "mlx", 1.5, "small")]

def test_discover_mlx_cache_scan_failure(monkeypatch):
    hub = pytest.importorskip("huggingface_hub")

    def boom():
        raise RuntimeError("no cache")
    monkeypatch.setattr(hub, "scan_cache_dir", boom)
    assert discover_mlx_models() == []

def test_params_from_name_heuristic():
    assert params_from_name("qwen2.5:7b") == 7.0
    assert params_from_name("Qwen2.5-0.5B-Instruct-4bit") == 0.5
    assert params_from_name("llama3:14b-q4") == 14.0
    assert params_from_name("mystery") is None       # '4bit' must not match

# ----------------------------- budget tiers -----------------------------------

def test_tier_boundaries():
    assert tier_for(0.5) == "small" and tier_for(3.9) == "small"
    assert tier_for(4.0) == "medium" and tier_for(15.0) == "medium"
    assert tier_for(15.1) == "large"
    assert tier_for(None) == "medium"

def test_budgets_per_tier_and_smoke():
    small, large = budget_for("small"), budget_for("large")
    assert small["single_step_n"] == 60 and small["composition_k"] == [1, 2, 4, 8, 16, 32]
    assert small["depth"] and small["depth_samples"] == 6
    assert budget_for("medium")["depth_samples"] == 4
    assert large == dict(large, single_step_n=30, composition_k=[1, 4, 16],
                         composition_n=20, depth=False,
                         rollout_samples=2, rollout_max_tokens=400)
    smoke = budget_for("large", smoke=True)
    assert smoke["single_step_n"] == 4 and smoke["composition_k"] == [1, 4]
    assert smoke["rollout_samples"] == 1 and smoke["rollout_max_tokens"] == 100
    # budgets are copies: mutating one must not leak into the table
    smoke["single_step_n"] = 999
    assert budget_for("small", smoke=True)["single_step_n"] == 4

# ----------------------------- run_model --------------------------------------

def test_run_model_writes_schema_json(tmp_path):
    backend = ScriptedBackend()
    out = str(tmp_path / "results")
    path = os.path.join(out, safe_name(SPEC.name) + ".json")

    def dep_job(b):
        # incremental persistence: earlier jobs' results are already on disk
        with open(path) as f:
            partial = json.load(f)
        assert partial["single_step"]["parity"] == {"accuracy": 1.0, "n": 4}
        return {"copy": {"w_eff": 64}, "parity": {"w_eff": 8}}

    jobs = [("single_step", "parity", lambda b: {"accuracy": 1.0, "n": 4}),
            ("composition", "parity",
             lambda b: {"k": [1, 4], "accuracy": [1.0, 0.5],
                        "fidelity": 0.9, "k_half": 6.0}),
            ("effective_depth", "*", dep_job),
            ("rollout", "parity",
             lambda b: {"rate_per_char": 0.01, "chars_checked": 100,
                        "violations": 1, "median_clean_length": 50,
                        "compliance": 1.0}),
            ("rollout", "dyck2", lambda b: 1 / 0)]      # must not kill the run

    res = run_model(SPEC, [StubTask()], out_dir=out, smoke=True,
                    backend_factory=lambda spec: backend, jobs=jobs,
                    progress=lambda *_: None)

    on_disk = json.load(open(path))
    assert set(on_disk) == SCHEMA_KEYS
    assert on_disk["model"] == SPEC.name and on_disk["backend"] == "mlx"
    assert on_disk["params_b"] == 0.5 and on_disk["tier"] == "small"
    assert on_disk["config"]["single_step_n"] == 4          # smoke budget applied
    assert on_disk["single_step"]["parity"]["accuracy"] == 1.0
    assert on_disk["composition"]["parity"]["fidelity"] == 0.9
    assert on_disk["effective_depth"]["copy"]["w_eff"] == 64
    assert on_disk["rollout"]["parity"]["rate_per_char"] == 0.01
    assert on_disk["rollout"]["dyck2"] == {"error": True}
    assert "ZeroDivisionError" in on_disk["errors"]["rollout/dyck2"]
    assert res["errors"] == on_disk["errors"]
    assert backend.closed                                    # close() in finally
    assert not os.path.exists(path + ".tmp")                 # atomic replace

def test_run_model_closes_backend_on_crash(tmp_path):
    backend = ScriptedBackend()
    calls = []

    def poisoned_jobs():
        def good(b):
            calls.append("good")
            return {"accuracy": 1.0}
        return [("single_step", "parity", good),
                ("single_step", "kv", lambda b: 1 / 0),
                ("composition", "parity", good)]

    res = run_model(SPEC, [StubTask()], out_dir=str(tmp_path), smoke=True,
                    backend_factory=lambda spec: backend, jobs=poisoned_jobs(),
                    progress=lambda *_: None)
    assert calls == ["good", "good"]                 # ran past the failure
    assert res["single_step"]["kv"] == {"error": True}
    assert backend.closed

def test_default_jobs_skip_markers():
    """Depth and rollout jobs emit skip markers without importing diagnostics."""
    budget = budget_for("large")                     # depth=False
    jobs = runner.default_jobs([StubTask("kv", has_rollout=False)], budget)
    by_key = {(s, k): fn for s, k, fn in jobs}
    backend = ScriptedBackend()                      # supports_logits=False
    assert "skipped" in by_key[("effective_depth", "*")](backend)
    assert "skipped" in by_key[("rollout", "kv")](backend)
    small = runner.default_jobs([StubTask("kv", has_rollout=False)],
                                budget_for("small"))
    depth = {(s, k): fn for s, k, fn in small}[("effective_depth", "*")]
    assert "logits" in depth(backend)["skipped"]     # budget allows, backend doesn't

def test_safe_name():
    assert safe_name("mlx-community/Qwen2.5-0.5B-Instruct-4bit") == \
        "mlx-community_Qwen2.5-0.5B-Instruct-4bit"
    assert safe_name("qwen2.5:7b") == "qwen2.5_7b"

def test_write_json_atomic_is_strict_rfc8259(tmp_path):
    """Regression: k_half = inf serialized as the bare token Infinity, which
    strict JSON parsers reject for the whole results file."""
    path = str(tmp_path / "r.json")
    runner.write_json_atomic({"k_half": math.inf, "curve": [1.0, float("nan"),
                                                            -math.inf],
                              "fidelity": 1.0}, path)
    raw = open(path).read()
    assert "Infinity" not in raw and "NaN" not in raw

    def reject(tok):                          # strict RFC-8259 parse
        raise AssertionError(f"non-standard JSON constant {tok}")
    data = json.loads(raw, parse_constant=reject)
    assert data["k_half"] is None
    assert data["curve"] == [1.0, None, None]
    assert data["fidelity"] == 1.0

def test_run_model_records_backend_construction_failure(tmp_path):
    """Regression: a backend that failed to construct left results/<model>.json
    with empty sections and errors == {} — no trace of why anywhere."""
    def broken_factory(spec):
        raise OSError("corrupt cache snapshot")

    with pytest.raises(OSError):
        run_model(SPEC, [StubTask()], out_dir=str(tmp_path), smoke=True,
                  backend_factory=broken_factory, progress=lambda *_: None)
    on_disk = json.load(open(os.path.join(str(tmp_path),
                                          safe_name(SPEC.name) + ".json")))
    assert "Traceback" in on_disk["errors"]["backend"]
    assert "corrupt cache snapshot" in on_disk["errors"]["backend"]

# --------------------- default_jobs integration (DESIGN bar) -------------------

def test_run_model_smoke_through_real_default_jobs(tmp_path):
    """DESIGN testing bar: --smoke through the REAL default_jobs ->
    diagnostics -> tasks path (jobs=None, real Task roster) writes valid
    schema JSON with errors == {} — stub jobs cannot catch budget-key or
    diagnostic-signature drift."""
    from run_battery import build_tasks
    backend = ScriptedBackend(fn=lambda p: "even")
    out = str(tmp_path / "results")
    res = run_model(SPEC, build_tasks(), out_dir=out, smoke=True,
                    backend_factory=lambda spec: backend,
                    progress=lambda *_: None)
    assert res["errors"] == {}                       # nothing silently crashed
    for t in ("parity", "dyck2", "kv"):
        assert 0.0 <= res["single_step"][t]["accuracy"] <= 1.0
        comp = res["composition"][t]
        assert comp["k"] == [1, 4]                   # smoke budget reached the diagnostic
        assert 0.0 <= comp["fidelity"] <= 1.0
    assert "skipped" in res["effective_depth"]       # scripted backend: no logits
    assert "violation_rate" in res["rollout"]["parity"]
    assert "violation_rate" in res["rollout"]["dyck2"]
    assert "skipped" in res["rollout"]["kv"]         # kv is battery-only
    on_disk = json.load(open(os.path.join(out, safe_name(SPEC.name) + ".json")))
    assert set(on_disk) == SCHEMA_KEYS

class UniformLogitBackend(ScriptedBackend):
    """Scripted backend with (uniform) logit access, enough to drive the
    depth probes end-to-end."""
    supports_logits = True

    def next_token_probs(self, prompt, candidates):
        return np.full(len(candidates), 1.0 / len(candidates))

def test_default_jobs_depth_probes_follow_task_roster():
    """Regression: the effective-depth job hardcoded the parity+dyck2 probes;
    task.depth_probe() was dead code, --tasks filtering was ignored, and a
    third-party task's probe never ran."""
    from ead.tasks import ParityTask
    budget = budget_for("small", smoke=True)

    calls = []

    class NewProbe:
        name, chance = "newtask", 0.0

        def score(self, backend, d, rng):
            calls.append(d)
            return 0.0

    class NewTask(StubTask):
        def __init__(self):
            super().__init__(name="newtask", has_rollout=False)

        def depth_probe(self):
            return NewProbe()

    jobs = runner.default_jobs([ParityTask(), NewTask()], budget)
    depth_fn = {(s, k): fn for s, k, fn in jobs}[("effective_depth", "*")]
    out = depth_fn(UniformLogitBackend())
    assert "copy" in out and "parity" in out         # control + enrolled task
    assert "dyck2" not in out                        # excluded task: no probe run
    assert "newtask" in out and calls                # third-party probe consumed
    assert set(out["ratio"]) == {"parity", "newtask"}

def test_task_depth_probe_returns_wired_probe_type():
    """Task.depth_probe() must return the DepthProbe type the diagnostic
    consumes (it is part of the public Task contract, not dead code)."""
    from ead import DepthProbe, ParityDepthProbe, Dyck2DepthProbe, RolloutItem
    from ead.tasks import ParityTask, Dyck2Task
    assert isinstance(ParityTask().depth_probe(), ParityDepthProbe)
    assert isinstance(Dyck2Task().depth_probe(), Dyck2DepthProbe)
    for probe in (ParityTask().depth_probe(), Dyck2Task().depth_probe()):
        assert isinstance(probe, DepthProbe)
    assert RolloutItem is not None                   # public contract export

# ----------------------------- run_battery CLI ---------------------------------

def test_run_battery_no_models(monkeypatch, capsys):
    import run_battery
    monkeypatch.setattr(run_battery, "discover_models", lambda: [])
    assert run_battery.main([]) == 1
    assert "No models discovered" in capsys.readouterr().out

def test_run_battery_filters_and_runs(monkeypatch, tmp_path):
    import run_battery
    specs = [ModelSpec("stub/tiny-0.5b", "mlx", 0.5, "small"),
             ModelSpec("stub/huge-70b", "ollama", 70.0, "large")]
    ran = []
    monkeypatch.setattr(run_battery, "discover_models", lambda: specs)
    monkeypatch.setattr(run_battery, "build_tasks",
                        lambda names=None: [StubTask()])
    monkeypatch.setattr(run_battery, "run_model",
                        lambda spec, tasks, out_dir, smoke, only=None:
                        ran.append((spec.name, out_dir, smoke)))
    rc = run_battery.main(["--models", "tiny", "--out", str(tmp_path), "--smoke"])
    assert rc == 0
    assert ran == [("stub/tiny-0.5b", str(tmp_path), True)]

def test_run_battery_keeps_traceback_and_continues_on_failure(monkeypatch,
                                                              tmp_path, capsys):
    """Regression: a backend-construction failure was reduced to repr(e) —
    the traceback existed nowhere and the roster stopped being evidence."""
    import run_battery
    specs = [ModelSpec("stub/broken-0.5b", "mlx", 0.5, "small"),
             ModelSpec("stub/ok-0.5b", "mlx", 0.5, "small")]
    ran = []

    def fake_run_model(spec, tasks, out_dir, smoke, only=None):
        if "broken" in spec.name:
            raise OSError("corrupt cache snapshot")
        ran.append(spec.name)

    monkeypatch.setattr(run_battery, "discover_models", lambda: specs)
    monkeypatch.setattr(run_battery, "build_tasks",
                        lambda names=None: [StubTask()])
    monkeypatch.setattr(run_battery, "run_model", fake_run_model)
    rc = run_battery.main(["--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0 and ran == ["stub/ok-0.5b"]       # roster continued
    assert "FAILED stub/broken-0.5b" in out
    assert "Traceback" in out and "corrupt cache snapshot" in out

# ----------------------------- report.py --------------------------------------

def _full_result(name, params):
    # Section shapes MUST mirror what the pipeline actually writes (the keys
    # RolloutDiagnostic.score / CompositionDiagnostic.score emit): an earlier
    # version used invented rollout keys ("rate_per_char"), so the report was
    # only ever tested against its alias fallbacks and real-schema drift was
    # invisible to the suite.
    ks = [1, 2, 4, 8, 16, 32]
    return {
        "model": name, "backend": "mlx", "params_b": params, "tier": "small",
        "config": {}, "started": 0.0,
        # both rollout tasks sit squarely in the capped regime (single-step
        # pass + nonzero rollout floor) so the Reading-section regime filter
        # has an unambiguous expected outcome.
        "single_step": {"parity": {"accuracy": 0.95, "n": 60,
                                   "by_difficulty": {"1": 0.95}},
                        "dyck2": {"accuracy": 0.92, "n": 60},
                        "kv": {"accuracy": 0.99, "n": 60}},
        "composition": {t: {"k": ks,
                            "accuracy": [0.5 + 0.5 * 0.9 ** k for k in ks],
                            "fidelity": 0.9, "k_half": 6.6}
                        for t in ("parity", "dyck2", "kv")},
        "effective_depth": {"copy": {"depths": [32, 64, 128], "scores": [0.9, 0.9, 0.2],
                                     "w_eff": 64, "chance": 0.1},
                            "parity": {"depths": [4, 8, 16], "scores": [0.8, 0.4, 0.0],
                                       "w_eff": 8, "chance": 0.0},
                            "dyck2": {"depths": [4, 8, 16], "scores": [0.7, 0.1, 0.0],
                                      "w_eff": 4, "chance": 0.0}},
        "rollout": {"parity": {"violation_rate": 0.02, "total_chars": 1500,
                               "violations": 30, "median_clean_prefix": 40.0,
                               "compliance": 1.0, "n_samples": 3},
                    "dyck2": {"violation_rate": 0.05, "total_chars": 900,
                              "violations": 45, "median_clean_prefix": 15.0,
                              "compliance": 0.67, "n_samples": 3}},
        "errors": {}}

def _partial_result(name):
    return {
        "model": name, "backend": "ollama", "params_b": None, "tier": "medium",
        "config": {}, "started": 0.0,
        "single_step": {"parity": {"accuracy": 0.5, "n": 30}},   # dyck2/kv missing
        "composition": {"parity": {"error": True}},
        "effective_depth": {"skipped": "backend does not expose next-token logits"},
        "rollout": {"parity": {"skipped": "non-compliant"}},
        "errors": {"composition/parity": "Traceback ..."}}

def test_report_on_synthetic_results(tmp_path):
    rdir = tmp_path / "results"
    rdir.mkdir()
    (rdir / "a.json").write_text(json.dumps(_full_result("stub/tiny-0.5b", 0.5)))
    (rdir / "b.json").write_text(json.dumps(_full_result("stub/mid-3b", 3.0)))
    (rdir / "c.json").write_text(json.dumps(_partial_result("mystery:latest")))
    (rdir / "junk.json").write_text("{not json")                 # tolerated
    (rdir / "list.json").write_text("[1, 2, 3]")     # valid JSON, non-dict: tolerated
    import report
    findings = tmp_path / "FINDINGS.md"
    figdir = tmp_path / "figures"
    made = report.main(results_dir=str(rdir), findings=str(findings),
                       fig_dir=str(figdir))
    assert all(made.values())
    for fig in ("fig_single_step.png", "fig_composition.png",
                "fig_depth_spectrum.png", "fig_rollout.png"):
        assert (figdir / fig).stat().st_size > 0
    text = findings.read_text()
    for heading in ("## Single-step execution", "## Composition fidelity",
                    "## Effective depth", "## Rollout violation rate", "## Reading"):
        assert heading in text
    assert "tiny-0.5b" in text and "mystery:latest" in text
    assert "f=0.90" in text and "capped by context" in text
    # the REAL rollout keys must render as numbers, not em-dash gaps
    assert "0.0200/char" in text and "clean=40" in text
    # the capped-regime detection must actually fire on the planted models
    # (the "capped by context" phrase alone is in the bullet unconditionally)
    assert "Models in that regime here: tiny-0.5b, mid-3b." in text
    assert "composition/parity" in text                          # error surfaced

def test_report_empty_results_dir(tmp_path):
    rdir = tmp_path / "results"
    rdir.mkdir()
    import report
    made = report.main(results_dir=str(rdir),
                       findings=str(tmp_path / "FINDINGS.md"),
                       fig_dir=str(tmp_path / "figures"))
    assert not any(made.values())                                # no figures, no crash
    assert (tmp_path / "FINDINGS.md").exists()
