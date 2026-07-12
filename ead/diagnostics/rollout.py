"""Diagnostic: does the ability survive free generation?

A model can pass single-step and short-composition probes yet still violate
the same constraint when it generates freely: iterating its own output at
sampling temperature is the regime deployment actually runs in. This
diagnostic samples s continuations of a valid prefix at temperature 0.7
(distinct seeds), scans each with the task's ground-truth verifier starting
from the state implied by the prefix, and reports the violation rate per
constrained character plus the median clean prefix length (constrained
characters before the first violation).

A sample producing fewer than min_chars constrained characters (the model
refuses, chats, or drifts off the alphabet) is recorded as NON-COMPLIANT:
it is excluded from the rate but counted in the compliance fraction — a
model that won't play is a finding, not a crash.

Item generation is pure (seeded rng, no backend); scoring consumes the
backend, so the diagnostic is unit-testable with a scripted backend.
"""
import random
import statistics
from dataclasses import dataclass, field


@dataclass
class RolloutItem:
    """One free-generation sample: the prompt, the ground-truth state at the
    prompt's end (verification resumes from it), the generation seed, and the
    task whose verifier scores the continuation."""
    prompt: str
    state: object
    seed: int
    task: object
    meta: dict = field(default_factory=dict)


class RolloutDiagnostic:
    """Free generation under the task's hard constraint.

    samples x max_tokens at the given temperature, generation seeds
    {0..samples-1}. Result dict: total constrained chars checked, total
    violations, violation rate per char (None if no sample complied),
    compliance fraction, median clean prefix length over compliant samples,
    and per-sample records with the raw generation trimmed to raw_chars
    for audit.
    """

    def __init__(self, samples=3, max_tokens=600, temperature=0.7,
                 prefix_chars=48, min_chars=20, raw_chars=2000):
        self.samples = samples
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.prefix_chars = prefix_chars
        self.min_chars = min_chars
        self.raw_chars = raw_chars

    # ------------------------------------------------------------- items --
    def make_items(self, task, n, rng):
        """PURE: n (prompt, end-state) samples from the task's machine.
        Returns [] if the task defines no rollout prompt."""
        items = []
        for i in range(n):
            out = task.rollout_prompt(self.prefix_chars, rng)
            if out is None:
                return []
            prompt, state = out
            items.append(RolloutItem(prompt, state, i, task,
                                     {"task": task.name}))
        return items

    # ----------------------------------------------------------- scoring --
    @staticmethod
    def _clean_prefix(task, text, state):
        """Constrained chars before the first violation. Binary search on the
        text prefix: under count-and-continue verification the violation
        count is monotone in prefix length, so the smallest prefix with a
        violation ends exactly at the offending character."""
        lo, hi = 1, len(text)
        while lo < hi:
            mid = (lo + hi) // 2
            if task.verify(text[:mid], state)[0] >= 1:
                hi = mid
            else:
                lo = mid + 1
        return task.verify(text[:lo - 1], state)[1]

    @staticmethod
    def _drop_prefix_echo(text, prompt):
        """Remove verbatim repeats of the prompt's given prefix from the
        generation. Models that restate the prefix before (or instead of)
        continuing would otherwise have the echo scored as their own output —
        from the wrong state, since verification resumes at the prefix's end."""
        prefix = max((l.strip() for l in prompt.splitlines()
                      if l.strip() and set(l.strip()) <= set("01()[]")),
                     key=len, default=None)
        if prefix and len(prefix) >= 16:
            return text.replace(prefix, ""), prefix in text
        return text, False

    def score(self, backend, items):
        """Generate each sample, verify from the prompt's end state, and
        aggregate. Non-compliant samples are excluded from the rate."""
        samples = []
        for it in items:
            text = backend.generate(it.prompt, max_tokens=self.max_tokens,
                                    temperature=self.temperature,
                                    seed=it.seed)
            text, echoed = self._drop_prefix_echo(text, it.prompt)
            violations, chars, _ = it.task.verify(text, it.state)
            compliant = chars >= self.min_chars
            clean = None
            if compliant:
                clean = (chars if violations == 0
                         else self._clean_prefix(it.task, text, it.state))
            samples.append({"seed": it.seed, "compliant": compliant,
                            "chars": chars, "violations": violations,
                            "clean_prefix": clean, "echo_dropped": echoed,
                            "generation": text[:self.raw_chars]})
        good = [s for s in samples if s["compliant"]]
        chars = sum(s["chars"] for s in good)
        violations = sum(s["violations"] for s in good)
        return {"n_samples": len(samples),
                "compliance": (len(good) / len(samples)) if samples else 0.0,
                "total_chars": chars,
                "violations": violations,
                "violation_rate": (violations / chars) if chars else None,
                "median_clean_prefix": (float(statistics.median(
                    s["clean_prefix"] for s in good)) if good else None),
                "samples": samples,
                "config": {"samples": len(items),
                           "max_tokens": self.max_tokens,
                           "temperature": self.temperature,
                           "prefix_chars": self.prefix_chars,
                           "min_chars": self.min_chars}}

    def run(self, backend, task, n=None, seed=0):
        """make_items + score. n defaults to the configured sample count;
        seed drives prompt sampling (generation seeds are the sample
        indices {0..n-1})."""
        n = self.samples if n is None else n
        items = self.make_items(task, n, random.Random(seed))
        if not items:
            return {"skipped": "task defines no rollout prompt"}
        return self.score(backend, items)
