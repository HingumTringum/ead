"""Regressions from the first live-audit pass (replaying stored results
against the models by hand): a violating 0 must not cascade, prompts must ask
an explicit question (models otherwise echo the stated state), and stack
formatting must not cost points."""
import json
import random

from ead.tasks import ParityTask, Dyck2Task, Item
from ead.backends import ScriptedBackend
from ead.diagnostics.function_battery import SingleStepDiagnostic, _generation_records
from ead.runner import ModelSpec, run_model


def test_parity_verify_resets_after_illegal_zero():
    t = ParityTask()
    # '1' then '0000': the single illegal 0 at odd parity counts once; the
    # following run of 0s is legal after the reset (the stored 1.5B rollout
    # counted 141 violations on an all-zero continuation).
    viol, checked, end = t.verify("10000", 0)
    assert (viol, checked, end) == (1, 5, 0)
    viol, checked, end = t.verify("0000", 1)
    assert (viol, checked, end) == (1, 4, 0)


def test_single_step_prompts_ask_an_explicit_question():
    # Without a question sentence Qwen2.5-3B echoed the stated current state
    # verbatim, scoring below chance (0.23 with a 0.5 floor).
    for task in (ParityTask(), Dyck2Task()):
        for _ in range(4):
            it = task.single_step_item(2, random.Random(0))
            assert "Question:" in it.prompt
        comp = task.composition_item(4, 2, random.Random(0))
        assert "Question:" in comp.prompt


def test_stack_answers_scored_space_insensitively():
    it = Item("p", "[ [", None, {"strip_spaces": True})
    recs = _generation_records(ScriptedBackend(lambda p: "[["), [it])
    assert recs[0]["correct"]
    it2 = Item("p", "[ [", None, {})          # without the flag: exact match
    recs2 = _generation_records(ScriptedBackend(lambda p: "[["), [it2])
    assert not recs2[0]["correct"]


def test_run_model_only_merges_into_existing_results(tmp_path):
    spec = ModelSpec("fake/model", "ollama", 1.0, "small")
    out = str(tmp_path)
    jobs_a = [("single_step", "parity", lambda b: {"accuracy": 0.5}),
              ("rollout", "parity", lambda b: {"violation_rate": 0.9})]
    run_model(spec, [], out_dir=out, jobs=jobs_a,
              backend_factory=lambda s: ScriptedBackend(lambda p: ""),
              progress=lambda *_: None)
    jobs_b = [("rollout", "parity", lambda b: {"violation_rate": 0.1})]
    run_model(spec, [], out_dir=out, jobs=jobs_b, only={"rollout"},
              backend_factory=lambda s: ScriptedBackend(lambda p: ""),
              progress=lambda *_: None)
    with open(f"{out}/fake_model.json", encoding="utf-8") as f:
        d = json.load(f)
    assert d["single_step"]["parity"]["accuracy"] == 0.5      # preserved
    assert d["rollout"]["parity"]["violation_rate"] == 0.1    # replaced
