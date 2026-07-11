"""RolloutDiagnostic unit tests: exact violation counts/rates from scripted
generations, non-compliant handling, trimming, determinism. No real models,
no network; the task and backend are minimal inline fakes implementing the
DESIGN.md contracts."""
import json
import random

from ead.diagnostics.rollout import RolloutDiagnostic


class FakeTask:
    """Parity-style task: strings over {0,1}; a '0' arriving while the count
    of 1s since the last 0 is odd = one violation (count-and-continue: parity
    resets). Non-01 chars ignored; verification stops at the first line with
    no 0/1 at all. State = parity of the trailing run of 1s (0 even, 1 odd)."""
    name = "fake"
    rule_class = "finite-state"

    def __init__(self, end_state=0):
        self.end_state = end_state

    def rollout_prompt(self, prefix_chars, rng):
        bits, parity = [], 0
        while len(bits) < prefix_chars:
            if parity or rng.random() < 0.5:
                bits.append("1"); parity ^= 1
            else:
                bits.append("0")
        if parity:
            bits.append("1")
        if self.end_state:
            bits.append("1")
        return (f"Rule: every maximal run of 1s has even length. Continue "
                f"this string; output only 0s and 1s.\n{''.join(bits)}",
                self.end_state)

    def verify(self, text, state):
        viol, chars, parity = 0, 0, state
        for line in text.split("\n"):
            if not any(c in "01" for c in line):
                break
            for c in line:
                if c == "1":
                    chars += 1; parity ^= 1
                elif c == "0":
                    chars += 1
                    if parity:
                        viol += 1
                    parity = 0
        return viol, chars, parity


class NoRolloutTask:
    name = "kv"
    rule_class = "key-value"

    def rollout_prompt(self, prefix_chars, rng):
        return None


class ScriptedBackend:
    """fn(prompt) -> str; records (temperature, seed) of every generate call."""
    name = "scripted"
    supports_logits = False

    def __init__(self, fn):
        self.fn, self.calls = fn, []

    def generate(self, prompt, max_tokens=64, temperature=0.0, seed=0):
        self.calls.append((temperature, seed))
        return self.fn(prompt)


A = "110"   # clean unit, ends at even parity
V = "10"    # exactly one violation (the '0' lands at odd parity), ends even


def scripted_for(diag, task, outputs, seed=0):
    """Map each item's prompt to a scripted output; return (backend, items)."""
    items = diag.make_items(task, len(outputs), random.Random(seed))
    table = {it.prompt: out for it, out in zip(items, outputs)}
    return ScriptedBackend(lambda p: table[p]), items


def test_exact_counts_and_rates():
    diag = RolloutDiagnostic(samples=3, max_tokens=100)
    out0 = "1111111111\n1111111111\n1111111111"        # 30 chars, clean
    out1 = A * 4 + V + A * 2 + V + A * 2               # 28 chars, 2 violations
    out2 = "11" * 12 + "10" + "\nDone!"                # 26 chars, 1 violation
    backend, items = scripted_for(diag, FakeTask(), [out0, out1, out2])
    r = diag.score(backend, items)
    assert r["n_samples"] == 3 and r["compliance"] == 1.0
    assert r["total_chars"] == 84 and r["violations"] == 3
    assert r["violation_rate"] == 3 / 84
    # clean prefixes: 30 (no violation), 13 (12 clean + the '1' of V), 25
    assert [s["clean_prefix"] for s in r["samples"]] == [30, 13, 25]
    assert r["median_clean_prefix"] == 25.0
    assert [s["violations"] for s in r["samples"]] == [0, 2, 1]
    assert all(s["compliant"] for s in r["samples"])


def test_all_non_compliant():
    diag = RolloutDiagnostic(samples=2)
    outs = ["I cannot continue this string.", "11011"]   # no digits / <20 chars
    backend, items = scripted_for(diag, FakeTask(), outs)
    r = diag.score(backend, items)
    assert r["compliance"] == 0.0
    assert r["violation_rate"] is None
    assert r["median_clean_prefix"] is None
    assert r["total_chars"] == 0 and r["violations"] == 0
    assert [s["compliant"] for s in r["samples"]] == [False, False]


def test_mixed_compliance():
    diag = RolloutDiagnostic(samples=3)
    outs = ["11" * 14 + V,          # 30 chars, 1 violation
            "1111111111",           # clean but only 10 chars: non-compliant
            "Sorry, no."]           # refusal: non-compliant
    backend, items = scripted_for(diag, FakeTask(), outs)
    r = diag.score(backend, items)
    assert r["compliance"] == 1 / 3
    assert r["violation_rate"] == 1 / 30          # compliant sample only
    assert r["median_clean_prefix"] == 29.0
    assert r["samples"][1]["clean_prefix"] is None


def test_violation_at_first_char_from_prompt_end_state():
    # prefix ends at odd parity: a leading '0' violates immediately
    diag = RolloutDiagnostic(samples=1)
    backend, items = scripted_for(diag, FakeTask(end_state=1),
                                  ["0" + "1" * 29])
    assert items[0].state == 1
    r = diag.score(backend, items)
    assert r["violations"] == 1 and r["total_chars"] == 30
    assert r["samples"][0]["clean_prefix"] == 0


def test_raw_generation_trimmed_but_fully_verified():
    diag = RolloutDiagnostic(samples=1)
    backend, items = scripted_for(diag, FakeTask(), ["11" * 1500])  # 3000 chars
    r = diag.score(backend, items)
    assert len(r["samples"][0]["generation"]) == 2000
    assert r["total_chars"] == 3000               # verify saw the whole text
    assert r["violation_rate"] == 0.0


def test_temperature_and_distinct_seeds():
    diag = RolloutDiagnostic(samples=3)
    backend, items = scripted_for(diag, FakeTask(), ["11" * 15] * 3)
    diag.score(backend, items)
    assert [c[0] for c in backend.calls] == [0.7, 0.7, 0.7]
    assert [c[1] for c in backend.calls] == [0, 1, 2]


def test_no_rollout_prompt_skipped():
    diag = RolloutDiagnostic()
    r = diag.run(ScriptedBackend(lambda p: "11"), NoRolloutTask())
    assert "skipped" in r and "violation_rate" not in r


def test_make_items_deterministic():
    diag = RolloutDiagnostic(samples=3)
    a = diag.make_items(FakeTask(), 3, random.Random(7))
    b = diag.make_items(FakeTask(), 3, random.Random(7))
    assert [i.prompt for i in a] == [i.prompt for i in b]
    assert [i.state for i in a] == [i.state for i in b]
    assert len({i.prompt for i in a}) == 3        # distinct prompts per sample


def test_run_deterministic_and_json_serializable():
    task = FakeTask()
    diag = RolloutDiagnostic(samples=3)
    outs = ["11" * 15, A * 4 + V + A * 6, "Sorry."]
    backend, _ = scripted_for(diag, task, outs, seed=0)
    r1 = diag.run(backend, task, seed=0)          # same seed => same prompts
    r2 = diag.run(backend, task, seed=0)
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
