"""Function battery: single-step execution and composition fidelity.

Two prompt-based measurements of a task's state-update rule on a chat model:

  SingleStepDiagnostic  — apply the rule ONCE, with the state given
      explicitly. Measures whether the update function exists in the model
      at all, per difficulty tier.
  CompositionDiagnostic — fold k updates with no intermediate output, ask
      only for the final state. Accuracy-vs-k is modeled as
      accuracy(k) ~= (1 - b) * f**k + b with b the task's chance floor;
      the per-step fidelity f is fit in closed form and reported together
      with k_half, the number of steps until accuracy falls halfway to
      chance.

Item generation is pure (seeded rng, no backend, no wall clock); scoring
consumes the backend. Generation scoring is exact string match after
normalize_answer at temperature 0; when the backend exposes logits and an
item lists candidates, logit-argmax accuracy is recorded alongside
(generation accuracy is primary).
"""
import hashlib
import math
import random
import re

import numpy as np

from ead.tasks import Item
from ead.backends import normalize_answer

# Task-appropriate difficulty tiers for single-step items (n items PER tier)
# and the fixed difficulty used for composition items.
DIFFICULTY_TIERS = {"parity": (1,), "dyck2": (1, 3, 6), "kv": (3, 6)}
COMPOSITION_DIFFICULTY = {"parity": 1, "dyck2": 2, "kv": 4}

# Generation budget per battery item. Generous on purpose: thinking models
# emit their chain of thought inline as a <think>...</think> block, and the
# block must be able to CLOSE within the budget — a truncated open block
# normalizes to "" and every item scores wrong, reporting a truncation
# artifact as genuine incapacity. Non-thinking models stop at EOS long
# before this cap, so the extra headroom costs nothing.
GEN_MAX_TOKENS = 1024


def _prompt_hash(prompt):
    """Short stable hash of a prompt, for item-level audit records."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def fit_per_step_fidelity(ks, accs, chance, eps=0.02):
    """Fit per-step fidelity f in accuracy(k) ~= (1 - chance) * f**k + chance.

    The fit is least squares over the FULL curve (grid + local refinement
    of f on [0, 1]). Every point participates: an earlier version fit in
    log space and dropped points with acc <= chance + eps, but that
    one-sided filter kept only the UPWARD sampling fluctuations of an
    at-chance curve, so a model with no composition ability was routinely
    fitted with f near 1. With fewer than 2 points above chance + eps the
    curve carries no composition signal and f = 0. Returns (f, k_half)
    where k_half = log(1/2)/log(f) is the step count at which accuracy has
    fallen halfway to chance (0.0 when f = 0, inf when f = 1).
    """
    if sum(a > chance + eps for a in accs) < 2:
        return 0.0, 0.0
    k = np.asarray(ks, dtype=float)
    a = np.asarray(accs, dtype=float)

    def sse(f):
        return float((((1.0 - chance) * f ** k + chance - a) ** 2).sum())

    best, step = min(np.linspace(0.0, 1.0, 1001), key=sse), 1e-3
    for _ in range(12):                      # refine: step shrinks 10x/round
        lo, hi = max(0.0, best - step), min(1.0, best + step)
        best = min(np.linspace(lo, hi, 21), key=sse)
        step /= 10.0
    f = float(best)
    if f >= 1.0:
        return 1.0, math.inf
    if f <= 0.0:
        return 0.0, 0.0
    return f, math.log(0.5) / math.log(f)


def _lenient_correct(text, item):
    """Format-forgiving score: did the answer appear as the LAST plausible
    mention anywhere in the output? Models that reason in plain prose (no
    think tags) exhaust the token budget without a format-compliant final
    line; strict accuracy then measures format compliance, not the update
    rule. This secondary score separates the two. Candidate items: last
    whole-word candidate mention wins; integer answers: last integer in the
    text; otherwise fall back to None (not scorable leniently)."""
    low = text.lower()
    if item.candidates:
        best = None
        for c in item.candidates:
            for m in re.finditer(rf"\b{re.escape(c.lower())}\b", low):
                if best is None or m.start() > best[0]:
                    best = (m.start(), c)
        return None if best is None else bool(best[1] == item.answer)
    if re.fullmatch(r"\d+", item.answer):
        nums = re.findall(r"\d+", low)
        return bool(nums and nums[-1] == item.answer)
    return None


def _generation_records(backend, items, extra_keys=(), max_tokens=GEN_MAX_TOKENS,
                        raw_chars=400):
    """Score items by generation at temperature 0: exact match after
    normalization (primary), plus the format-forgiving score and the raw
    output head, so audits and rescoring never need a re-run."""
    records = []
    for it in items:
        text = backend.generate(it.prompt, max_tokens=max_tokens,
                                temperature=0.0, seed=0)
        got, want = normalize_answer(text), it.answer
        if it.meta.get("strip_spaces"):     # formatting must not cost points
            got, want = got.replace(" ", ""), want.replace(" ", "")
        rec = {"prompt_hash": _prompt_hash(it.prompt),
               "correct": bool(got == want),
               "lenient_correct": _lenient_correct(text, it),
               "raw": text[:raw_chars]}
        for key in extra_keys:
            rec[key] = it.meta.get(key)
        records.append(rec)
    return records


def _lenient_accuracy(records):
    """Accuracy over records that are leniently scorable; None if none are."""
    scored = [r["lenient_correct"] for r in records
              if r.get("lenient_correct") is not None]
    return (sum(scored) / len(scored)) if scored else None


def _group_accuracy(records, key):
    """Per-group {'accuracy', 'n'} over audit records, grouped by rec[key]."""
    by = {}
    for r in records:
        g = by.setdefault(r[key], {"n": 0, "correct": 0})
        g["n"] += 1
        g["correct"] += r["correct"]
    return {g: {"accuracy": v["correct"] / v["n"], "n": v["n"]}
            for g, v in sorted(by.items())}


class SingleStepDiagnostic:
    """Can the model apply the state-update rule once, state given explicitly?

    make_items draws n items per difficulty tier (task-appropriate defaults,
    overridable via `difficulties`); score reports overall and by-difficulty
    generation accuracy, plus logit-argmax accuracy where available.
    """
    name = "single_step"

    def __init__(self, difficulties=None, max_tokens=GEN_MAX_TOKENS):
        self.difficulties = difficulties
        self.max_tokens = max_tokens

    def tiers(self, task):
        if self.difficulties is not None:
            return tuple(self.difficulties)
        return DIFFICULTY_TIERS.get(task.name, (1,))

    def make_items(self, task, n, rng) -> list[Item]:
        """PURE: n single-step items per difficulty tier, seeded rng only."""
        items = []
        for d in self.tiers(task):
            for _ in range(n):
                it = task.single_step_item(d, rng)
                it.meta.setdefault("difficulty", d)
                items.append(it)
        return items

    def score(self, backend, items) -> dict:
        records = _generation_records(backend, items, extra_keys=("difficulty",),
                                      max_tokens=self.max_tokens)
        logit_hits = logit_n = 0
        if getattr(backend, "supports_logits", False):
            for it, rec in zip(items, records):
                if not it.candidates:
                    continue
                probs = backend.next_token_probs(it.prompt, it.candidates)
                ok = it.candidates[int(np.argmax(probs))] == it.answer
                rec["logit_correct"] = bool(ok)
                logit_hits += ok
                logit_n += 1
        n = len(records)
        return {"accuracy": (sum(r["correct"] for r in records) / n) if n else 0.0,
                "lenient_accuracy": _lenient_accuracy(records),
                "logit_accuracy": (logit_hits / logit_n) if logit_n else None,
                "n": n,
                "by_difficulty": _group_accuracy(records, "difficulty"),
                "items": records}

    def run(self, backend, task, n=60, seed=0) -> dict:
        return self.score(backend, self.make_items(task, n, random.Random(seed)))


class CompositionDiagnostic:
    """Accuracy of k folded updates with no intermediate output.

    make_items draws n items for each k on the k-grid at a fixed task
    difficulty; score reports the accuracy-vs-k curve, the fitted per-step
    fidelity f, and k_half. The chance floor b comes from
    task.chance_level(difficulty) and is stamped into item meta so scoring
    stays a pure function of (backend, items).
    """
    name = "composition"

    def __init__(self, ks=(1, 2, 4, 8, 16, 32), difficulty=None,
                 max_tokens=GEN_MAX_TOKENS):
        self.ks = tuple(ks)
        self.difficulty = difficulty
        self.max_tokens = max_tokens

    def task_difficulty(self, task):
        if self.difficulty is not None:
            return self.difficulty
        return COMPOSITION_DIFFICULTY.get(task.name, 1)

    def make_items(self, task, n, rng) -> list[Item]:
        """PURE: n composition items per k, seeded rng only."""
        d = self.task_difficulty(task)
        chance = task.chance_level(d)
        items = []
        for k in self.ks:
            for _ in range(n):
                it = task.composition_item(k, d, rng)
                it.meta.setdefault("k", k)
                it.meta.setdefault("difficulty", d)
                it.meta.setdefault("chance", chance)
                items.append(it)
        return items

    def score(self, backend, items, chance=None) -> dict:
        if chance is None:
            chance = items[0].meta.get("chance", 0.0) if items else 0.0
        records = _generation_records(backend, items, extra_keys=("k",),
                                      max_tokens=self.max_tokens)
        by_k = _group_accuracy(records, "k")
        ks = sorted(by_k)
        accs = [by_k[k]["accuracy"] for k in ks]
        f, k_half = fit_per_step_fidelity(ks, accs, chance)
        return {"k": ks, "accuracy": accs, "fidelity": f, "k_half": k_half,
                "lenient_accuracy": _lenient_accuracy(records),
                "chance": chance, "n": len(records), "items": records}

    def run(self, backend, task, n=30, seed=0) -> dict:
        return self.score(backend, self.make_items(task, n, random.Random(seed)))
