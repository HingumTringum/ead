"""Tests for ead/diagnostics/function_battery.py.

ead.tasks and ead.backends are being written in parallel; when they are not
importable yet, minimal in-file stubs mirroring the DESIGN.md contracts are
installed in sys.modules BEFORE function_battery is imported. The real
modules are preferred whenever present. No model loads, no network, fully
deterministic.
"""
import math
import random
import re
import sys
import types
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

# --------------- contract stubs (only if the real modules are absent) --------

try:
    from ead.tasks import Item
except (ImportError, ModuleNotFoundError):
    @dataclass
    class Item:
        prompt: str
        answer: str
        candidates: list | None = None
        meta: dict = field(default_factory=dict)

    _tasks_mod = types.ModuleType("ead.tasks")
    _tasks_mod.Item = Item
    sys.modules["ead.tasks"] = _tasks_mod

try:
    from ead.backends import normalize_answer, OracleBackend, NoisyOracleBackend
except (ImportError, ModuleNotFoundError):
    def normalize_answer(text):
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
        text = re.sub(r"<think>.*\Z", "", text, flags=re.S)
        for line in text.splitlines():
            line = line.strip()
            if line:
                return re.sub(r" +", " ", line.strip("\"'`"))
        return ""

    class OracleBackend:
        """Perfect model: prompt -> its Item.answer (dict lookup)."""
        name, supports_logits = "oracle", False

        def __init__(self, items):
            self.answers = {it.prompt: it.answer for it in items}

        def generate(self, prompt, max_tokens=64, temperature=0.0, seed=0):
            return self.answers[prompt]

        def count_tokens(self, s):
            return len(s)

        def close(self):
            pass

    class NoisyOracleBackend(OracleBackend):
        """Wrong-but-plausible answer with fixed probability."""
        name = "noisy-oracle"

        def __init__(self, items, error_rate, rng):
            super().__init__(items)
            self.items = {it.prompt: it for it in items}
            self.error_rate, self.rng = error_rate, rng

        def generate(self, prompt, max_tokens=64, temperature=0.0, seed=0):
            it = self.items[prompt]
            if self.rng.random() >= self.error_rate:
                return it.answer
            if it.candidates:
                return self.rng.choice([c for c in it.candidates if c != it.answer])
            return it.answer + "0"

    _backends_mod = types.ModuleType("ead.backends")
    _backends_mod.normalize_answer = normalize_answer
    _backends_mod.OracleBackend = OracleBackend
    _backends_mod.NoisyOracleBackend = NoisyOracleBackend
    sys.modules["ead.backends"] = _backends_mod

from ead.diagnostics.function_battery import (  # noqa: E402
    CompositionDiagnostic, SingleStepDiagnostic, fit_per_step_fidelity)

# --------------------------- toy tasks ---------------------------------------

class ToyParityTask:
    """Parity of a trailing run of 1s; answers in {even, odd}."""
    name, rule_class = "parity", "finite-state"

    def chance_level(self, difficulty):
        return 0.5

    def single_step_item(self, difficulty, rng):
        parity = rng.choice(["even", "odd"])
        symbol = "1" if parity == "odd" else rng.choice(["0", "1"])
        answer = parity if symbol == "0" else ("odd" if parity == "even" else "even")
        prompt = (f"Rule: runs of 1s have even length. Current run parity: "
                  f"{parity.upper()}. Next symbol: {symbol}. [{rng.random():.12f}] "
                  f"Answer with only even or odd, nothing else.")
        return Item(prompt, answer, ["even", "odd"], {})

    def composition_item(self, k, difficulty, rng):
        parity, syms = 0, []
        for _ in range(k):
            s = "1" if parity else rng.choice(["0", "1"])
            parity = (parity + 1) % 2 if s == "1" else 0
            syms.append(s)
        answer = "odd" if parity else "even"
        prompt = (f"Starting parity EVEN, apply these {k} symbols: "
                  f"{''.join(syms)}. [k={k}] [{rng.random():.12f}] "
                  f"Answer with only the final parity, nothing else.")
        return Item(prompt, answer, None, {"k": k})


class ToyKVTask:
    """Key-value state; answer is a small int as string."""
    name, rule_class = "kv", "key-value"

    def chance_level(self, difficulty):
        return 0.1

    def single_step_item(self, difficulty, rng):
        key, val = rng.choice("xyz"), rng.randrange(10)
        prompt = (f"State with {difficulty} keys. Set {key}={val}. "
                  f"[{rng.random():.12f}] What is {key}? Answer with only the "
                  f"number, nothing else.")
        return Item(prompt, str(val), None, {"difficulty": difficulty})

    def composition_item(self, k, difficulty, rng):
        val = rng.randrange(10)
        prompt = (f"Apply {k} updates ending with x={val}. [k={k}] "
                  f"[{rng.random():.12f}] Answer with only the number.")
        return Item(prompt, str(val), None, {})

# --------------------------- local backends ----------------------------------

class LogitOracleBackend:
    """Oracle exposing one-hot logits over candidates (self-contained so it
    works identically against the real or stubbed backend module)."""
    name, supports_logits = "logit-oracle", True

    def __init__(self, items):
        self.answers = {it.prompt: it.answer for it in items}

    def generate(self, prompt, max_tokens=64, temperature=0.0, seed=0):
        return self.answers[prompt]

    def next_token_probs(self, prompt, candidates):
        a = self.answers[prompt]
        p = np.array([1.0 if c == a else 0.0 for c in candidates])
        return p / p.sum()


class CurveBackend:
    """Deterministic backend realizing accuracy(k) = (1-b) f^k + b exactly:
    for each k it answers the first round(target * n_k) items correctly and
    the rest wrongly (items arrive grouped by k)."""
    name, supports_logits = "curve", False

    def __init__(self, items, f, chance):
        self.lookup = {it.prompt: (it.answer, it.meta["k"]) for it in items}
        self.n_per_k = Counter(k for _, k in self.lookup.values())
        self.seen = Counter()
        self.f, self.chance = f, chance

    def generate(self, prompt, max_tokens=64, temperature=0.0, seed=0):
        answer, k = self.lookup[prompt]
        i = self.seen[k]
        self.seen[k] += 1
        target = (1 - self.chance) * self.f ** k + self.chance
        return answer if i < round(target * self.n_per_k[k]) else answer + "0"

# --------------------------- fidelity fit ------------------------------------

def _curve(ks, f, b):
    return [(1 - b) * f ** k + b for k in ks]

KS = (1, 2, 4, 8, 16, 32)


def test_fit_recovers_f_noise_free():
    for f in (0.7, 0.9, 0.98):
        for b in (0.5, 0.1):
            f_hat, k_half = fit_per_step_fidelity(KS, _curve(KS, f, b), b)
            assert abs(f_hat - f) < 1e-9, (f, b, f_hat)
            assert abs(k_half - math.log(0.5) / math.log(f)) < 1e-6


def test_fit_recovers_f_with_small_noise():
    rng = random.Random(42)
    for f in (0.7, 0.9, 0.98):
        for b in (0.5, 0.1):
            accs = [min(1.0, max(0.0, a + rng.uniform(-0.01, 0.01)))
                    for a in _curve(KS, f, b)]
            f_hat, _ = fit_per_step_fidelity(KS, accs, b)
            assert abs(f_hat - f) < 0.05, (f, b, f_hat)


def test_fit_at_chance_gives_zero():
    f, k_half = fit_per_step_fidelity(KS, [0.5] * len(KS), 0.5)
    assert f == 0.0 and k_half == 0.0
    f, _ = fit_per_step_fidelity(KS, [0.49, 0.51, 0.5, 0.48, 0.52, 0.5], 0.5)
    assert f == 0.0


def test_fit_single_usable_point_gives_zero():
    f, k_half = fit_per_step_fidelity(KS, [0.9, 0.5, 0.5, 0.5, 0.5, 0.5], 0.5)
    assert f == 0.0 and k_half == 0.0


def test_fit_perfect_accuracy_gives_f_one():
    f, k_half = fit_per_step_fidelity(KS, [1.0] * len(KS), 0.5)
    assert f == 1.0 and k_half == math.inf


def test_fit_not_inflated_by_sampling_noise_at_chance():
    """Regression: the old log-space fit dropped below-chance points, so only
    the UPWARD fluctuations of an at-chance curve survived and a model with
    no composition ability was fitted with median f ~ 0.9 (n=30 per k). The
    full-curve fit must keep an at-chance model near f = 0."""
    rng = random.Random(0)
    fits = []
    for _ in range(200):                     # binomial noise, n=30 per k
        accs = [sum(rng.random() < 0.5 for _ in range(30)) / 30 for _ in KS]
        fits.append(fit_per_step_fidelity(KS, accs, 0.5)[0])
    fits.sort()
    assert fits[len(fits) // 2] < 0.3        # median far from a competent f
    assert sum(f > 0.8 for f in fits) / len(fits) < 0.05


def test_fit_still_recovers_f_under_sampling_noise():
    """Counterpart: the same noise must not destroy a genuine f = 0.9."""
    rng = random.Random(1)
    fits = []
    for _ in range(50):
        accs = [sum(rng.random() < 0.5 + 0.5 * 0.9 ** k
                    for _ in range(30)) / 30 for k in KS]
        fits.append(fit_per_step_fidelity(KS, accs, 0.5)[0])
    fits.sort()
    assert abs(fits[len(fits) // 2] - 0.9) < 0.05

# --------------------------- single-step -------------------------------------

def test_single_step_oracle_scores_one():
    diag, task = SingleStepDiagnostic(), ToyParityTask()
    items = diag.make_items(task, 20, random.Random(0))
    result = diag.run(OracleBackend(items), task, n=20, seed=0)
    assert result["accuracy"] == 1.0
    assert result["n"] == 20                      # parity: one tier
    assert result["logit_accuracy"] in (None, 1.0)  # 1.0 if oracle has logits
    assert all(r["correct"] for r in result["items"])
    assert set(result["items"][0]) >= {"prompt_hash", "correct", "difficulty"}


def test_single_step_noisy_oracle_matches_error_rate():
    diag, task = SingleStepDiagnostic(), ToyParityTask()
    items = diag.make_items(task, 200, random.Random(0))
    backend = NoisyOracleBackend(items, 0.3, random.Random(1))
    result = diag.run(backend, task, n=200, seed=0)
    assert abs(result["accuracy"] - 0.7) < 0.1


def test_single_step_logit_accuracy_recorded():
    diag, task = SingleStepDiagnostic(), ToyParityTask()
    items = diag.make_items(task, 10, random.Random(3))
    result = diag.run(LogitOracleBackend(items), task, n=10, seed=3)
    assert result["logit_accuracy"] == 1.0
    assert all(r["logit_correct"] for r in result["items"])


def test_single_step_by_difficulty_bookkeeping():
    diag, task = SingleStepDiagnostic(), ToyKVTask()   # kv tiers: (3, 6)
    items = diag.make_items(task, 15, random.Random(0))
    assert len(items) == 30                            # 15 items PER tier
    result = diag.run(OracleBackend(items), task, n=15, seed=0)
    assert sorted(result["by_difficulty"]) == [3, 6]
    for d in (3, 6):
        assert result["by_difficulty"][d] == {"accuracy": 1.0, "n": 15}
    assert result["logit_accuracy"] is None       # kv items list no candidates


def test_single_step_difficulty_override():
    diag = SingleStepDiagnostic(difficulties=(2, 4))
    items = diag.make_items(ToyKVTask(), 5, random.Random(0))
    assert Counter(it.meta["difficulty"] for it in items) == {2: 5, 4: 5}


def test_single_step_items_deterministic():
    diag, task = SingleStepDiagnostic(), ToyParityTask()
    a = diag.make_items(task, 12, random.Random(7))
    b = diag.make_items(task, 12, random.Random(7))
    assert [(i.prompt, i.answer) for i in a] == [(i.prompt, i.answer) for i in b]

# --------------------------- composition -------------------------------------

def test_composition_oracle_scores_one():
    diag, task = CompositionDiagnostic(), ToyParityTask()
    items = diag.make_items(task, 10, random.Random(0))
    result = diag.run(OracleBackend(items), task, n=10, seed=0)
    assert result["k"] == [1, 2, 4, 8, 16, 32]
    assert result["accuracy"] == [1.0] * 6
    assert result["fidelity"] == 1.0 and result["k_half"] == math.inf
    assert result["chance"] == 0.5 and result["n"] == 60


def test_composition_noisy_oracle_accuracy():
    diag, task = CompositionDiagnostic(ks=(1, 2)), ToyKVTask()
    items = diag.make_items(task, 200, random.Random(0))
    backend = NoisyOracleBackend(items, 0.3, random.Random(2))
    result = diag.run(backend, task, n=200, seed=0)
    for acc in result["accuracy"]:
        assert abs(acc - 0.7) < 0.1


def test_composition_fit_recovery_end_to_end():
    for f, task in ((0.9, ToyParityTask()), (0.95, ToyKVTask())):
        diag = CompositionDiagnostic()
        items = diag.make_items(task, 200, random.Random(0))
        b = task.chance_level(diag.task_difficulty(task))
        result = diag.run(CurveBackend(items, f, b), task, n=200, seed=0)
        assert abs(result["fidelity"] - f) < 0.02, (task.name, result["fidelity"])
        assert abs(result["k_half"] - math.log(0.5) / math.log(f)) < 2.0


def test_composition_items_deterministic_and_stamped():
    diag, task = CompositionDiagnostic(ks=(1, 4)), ToyParityTask()
    a = diag.make_items(task, 8, random.Random(5))
    b = diag.make_items(task, 8, random.Random(5))
    assert [(i.prompt, i.answer) for i in a] == [(i.prompt, i.answer) for i in b]
    assert Counter(it.meta["k"] for it in a) == {1: 8, 4: 8}
    assert all(it.meta["chance"] == 0.5 for it in a)


def test_composition_score_uses_stamped_chance():
    diag, task = CompositionDiagnostic(ks=(1, 2, 4)), ToyKVTask()
    items = diag.make_items(task, 5, random.Random(0))
    result = diag.score(OracleBackend(items), items)   # no explicit chance
    assert result["chance"] == 0.1

# --------------------------- generation budget --------------------------------

class ThinkingOracleBackend:
    """Oracle that reasons inline: emits a long <think>...</think> block
    before the answer and honors max_tokens by truncating its output
    (~4 chars/token), the way a real thinking model is cut off."""
    name, supports_logits = "thinking-oracle", False

    def __init__(self, items):
        self.answers = {it.prompt: it.answer for it in items}
        self.max_tokens_seen = []

    def generate(self, prompt, max_tokens=64, temperature=0.0, seed=0):
        self.max_tokens_seen.append(max_tokens)
        full = "<think>" + "let me check the rule. " * 40 + "</think>\n" \
               + self.answers[prompt]
        return full[:max_tokens * 4]


def test_generation_budget_lets_think_blocks_close():
    """Regression: a hardcoded max_tokens=64 truncated inline <think>
    reasoning mid-block, normalize_answer stripped it to "", and every item
    scored wrong — a truncation artifact reported as genuine incapacity."""
    diag, task = SingleStepDiagnostic(), ToyParityTask()
    items = diag.make_items(task, 8, random.Random(0))
    backend = ThinkingOracleBackend(items)
    assert diag.run(backend, task, n=8, seed=0)["accuracy"] == 1.0
    # the budget itself must be generous enough for the block to close
    assert min(backend.max_tokens_seen) * 4 > 940

    diag = CompositionDiagnostic(ks=(1, 4))
    items = diag.make_items(task, 6, random.Random(0))
    result = diag.run(ThinkingOracleBackend(items), task, n=6, seed=0)
    assert result["accuracy"] == [1.0, 1.0]


def test_generation_budget_configurable():
    diag = SingleStepDiagnostic(max_tokens=2048)
    task = ToyParityTask()
    items = diag.make_items(task, 3, random.Random(0))
    backend = ThinkingOracleBackend(items)
    diag.score(backend, items)
    assert backend.max_tokens_seen == [2048] * 3
