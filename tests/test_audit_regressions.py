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


def test_lenient_scoring_credits_prose_reasoners():
    # The 0.8B reasoning distill answers in plain prose (no think tags) and
    # never emits a format-compliant line; strict accuracy measures format
    # compliance, lenient measures the update rule.
    from ead.diagnostics.function_battery import _lenient_correct
    par = Item("p", "even", ["even", "odd"], {})
    prose = ("Let me analyze. The run is odd, reading 1 flips it, "
             "so the answer is even")
    assert _lenient_correct(prose, par) is True
    assert _lenient_correct("clearly it ends up odd", par) is False
    assert _lenient_correct("no answer words here", par) is None
    kv = Item("p", "6", None, {})
    assert _lenient_correct("b=5 then 2 then 6. Final value: 6", kv) is True
    assert _lenient_correct("the value is 9", kv) is False
    dyck = Item("p", "[ [", None, {})
    assert _lenient_correct("anything", dyck) is None  # not scorable leniently
    # 'even' inside a longer word must not match
    assert _lenient_correct("we are evening things out", par) is None


def test_rollout_drops_prefix_echo():
    from ead.diagnostics.rollout import RolloutDiagnostic
    prefix = "0011110011110011111100011"
    prompt = f"Rule text.\nHere is a valid prefix:\n{prefix}\nContinue."
    echoed = f"Here is the continuation:\n`{prefix}`\nand then 0011"
    text, dropped = RolloutDiagnostic._drop_prefix_echo(echoed, prompt)
    assert dropped and prefix not in text and "0011" in text
    # short alphabet-ish lines in the prompt must not trigger dropping
    text2, dropped2 = RolloutDiagnostic._drop_prefix_echo("0011", "Rule.\n0011\nGo.")
    assert not dropped2 and text2 == "0011"
