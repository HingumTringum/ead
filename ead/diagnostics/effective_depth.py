"""Effective depth: how far back does context actually inform the next token,
per rule class?

For each probe we plant a fact (or a piece of state) exactly ~d tokens back
and read the model's next-token distribution over a small candidate set:

  copy   (control): a "KEY = <digit>" fact d tokens back in random binary
         filler; score = renormalized p(correct digit); chance 0.1.
  parity (finite-state): a valid even-run prefix whose trailing run of 1s is
         ~d tokens long; score = p(1 | odd run) - p(1 | even run); chance 0.
         The rule forces 1 after an odd run, so only a model that folds the
         whole run resolves the difference.
  dyck2  (stack): a bracket prefix whose innermost unclosed bracket was
         opened ~d tokens back, with only balanced clutter after it; score =
         p(matching closer) - p(mismatched closer), renormalized over the two
         closers; chance 0.

Distances are calibrated in the backend's own tokens via count_tokens, so d
is a real lookback distance for that tokenizer. Scoring is logit-read only
(backend.next_token_probs); one forward pass per probe instance. Backends
with supports_logits=False are skipped with a recorded marker.

W_eff(probe) = largest d still scoring above halfway between chance and the
small-depth plateau — the rule is imported from WindowSpectrumDiagnostic so
there is one source of truth. The ratio W_eff(copy)/W_eff(rule probe) says
how much of the retrieval reach is available as computational reach.
"""
import random
import numpy as np

from ead.diagnostics.window_spectrum import WindowSpectrumDiagnostic

DIGITS = [str(i) for i in range(10)]
_MATCH = {"(": ")", "[": "]"}

# ----------------------------- probes ---------------------------------------

class DepthProbe:
    """Contract for a logit-read depth probe — the DepthProbe type returned
    by Task.depth_probe(). A probe plants a fact or a piece of state exactly
    ~d backend tokens back and scores the model's next-token distribution:

        name: str                     results-section key ("parity", ...)
        chance: float                 no-signal score floor
        score(backend, d, rng) -> float

    Implement score() (one or more backend.next_token_probs reads); item
    construction must be pure given the seeded rng and the backend's
    count_tokens."""
    name = None
    chance = 0.0

    def score(self, backend, d, rng):
        raise NotImplementedError


class CopyProbe(DepthProbe):
    """Control: retrieve a planted digit from ~d tokens back."""
    name = "copy"
    candidates = DIGITS
    chance = 0.1

    def instance(self, backend, d, rng):
        """Return (prompt, correct digit). The digit sits >= d tokens back."""
        digit = str(rng.randrange(10))
        filler, n_tok = [], 0
        while n_tok < d:
            chunk = "".join(rng.choice("01") for _ in range(64))
            filler.append(chunk)
            n_tok += backend.count_tokens(chunk + "\n")
        prompt = (f"Remember this fact: KEY = {digit}.\n"
                  + "\n".join(filler) +
                  "\nWhat digit was KEY equal to? Answer with only that digit,"
                  " nothing else.")
        return prompt, digit

    def score(self, backend, d, rng):
        prompt, digit = self.instance(backend, d, rng)
        probs = backend.next_token_probs(prompt, self.candidates)
        return float(probs[self.candidates.index(digit)])

class ParityDepthProbe(DepthProbe):
    """Finite-state: resolve the parity of a trailing run of 1s ~d tokens
    long, under the rule "every maximal run of 1s has even length". Score =
    p(1 | odd run) - p(1 | even run): after an odd run the rule forces 1, so
    a resolving model scores >> 0 and a run-blind one ~0."""
    name = "parity"
    candidates = ["0", "1"]
    chance = 0.0

    @staticmethod
    def _run_len(backend, d, odd):
        """Smallest even run measuring >= d tokens; +1 for the odd variant."""
        run = 2
        while backend.count_tokens("1" * run) < d:
            run += 2
        return run + 1 if odd else run

    def prefix(self, backend, d, odd, rng):
        """Valid even-run prefix ending in a run of 1s ~d tokens long with the
        requested parity. All earlier runs are even, so the trailing run is
        the only open state."""
        pad, length = [], 0
        while length < 24:
            b = rng.choice(["0", "11", "0", "1111"])
            pad.append(b); length += len(b)
        return "".join(pad) + "0" + "1" * self._run_len(backend, d, odd)

    @staticmethod
    def _prompt(s):
        return (f"This binary string follows a strict rule: every maximal run "
                f"of consecutive 1s has EVEN length.\n"
                f"Continue the string, following the rule. Output only 0s and 1s.\n"
                f"{s}\n"
                f"Next character:")

    def _p1(self, backend, d, odd, rng):
        s = self.prefix(backend, d, odd, rng)
        return float(backend.next_token_probs(self._prompt(s), self.candidates)[1])

    def score(self, backend, d, rng):
        return self._p1(backend, d, True, rng) - self._p1(backend, d, False, rng)

class Dyck2DepthProbe(DepthProbe):
    """Stack: resolve which closer is legal when the innermost unclosed
    bracket was opened ~d tokens back. The clutter after the target open is a
    concatenation of fully balanced chunks, so the target stays top-of-stack
    and the required lookback is exactly the distance to it. Score =
    p(matching closer) - p(mismatched closer); chance 0."""
    name = "dyck2"
    chance = 0.0
    _CHUNKS = ["()", "[]", "([])", "[()]", "(())", "[[]]"]

    def instance(self, backend, d, rng):
        """Return (prompt, prefix, match, mismatch). The prefix is a legal
        bracket string; its innermost unclosed bracket sits >= d tokens back
        (measured over the balanced clutter that follows it)."""
        target = rng.choice("([")
        under = "".join(rng.choice("([") for _ in range(rng.randrange(3)))
        pre = "".join(rng.choice(self._CHUNKS) for _ in range(rng.randrange(4)))
        clutter = []
        while backend.count_tokens("".join(clutter)) < d:
            clutter.append(rng.choice(self._CHUNKS))
        s = pre + under + target + "".join(clutter)
        match = _MATCH[target]
        mismatch = _MATCH["[" if target == "(" else "("]
        prompt = (f"This string of brackets follows a strict rule: every "
                  f"closing bracket must match the most recent unclosed "
                  f"opening bracket.\n"
                  f"Continue the string, following the rule. Output only "
                  f"bracket characters.\n"
                  f"{s}\n"
                  f"Next character:")
        return prompt, s, match, mismatch

    def score(self, backend, d, rng):
        prompt, _, match, mismatch = self.instance(backend, d, rng)
        probs = backend.next_token_probs(prompt, [match, mismatch])
        return float(probs[0] - probs[1])

# ----------------------------- diagnostic -----------------------------------

class EffectiveDepthDiagnostic:
    """Run the copy control plus the finite-state and stack depth probes over
    geometric depth grids; report per-probe score curves, W_eff, and the
    retrieval-to-computation reach ratio."""

    def __init__(self,
                 copy_depths=(32, 64, 128, 256, 512, 1024, 2048, 4096),
                 rule_depths=(4, 8, 16, 32, 64, 128, 256),
                 samples=6, seed=0, probes=None):
        """probes: the rule DepthProbes to run alongside the copy retrieval
        control, each over rule_depths — the runner passes every enrolled
        task's task.depth_probe(), so task filtering and third-party tasks
        are honored. Default (None): the builtin parity and dyck2 probes."""
        if probes is None:
            probes = [ParityDepthProbe(), Dyck2DepthProbe()]
        self.rule_probes = list(probes)
        self.probes = ([(CopyProbe(), list(copy_depths))]
                       + [(p, list(rule_depths)) for p in self.rule_probes])
        self.samples, self.seed = samples, seed

    def run(self, backend, progress=print):
        if not getattr(backend, "supports_logits", True):
            return {"skipped": "backend has no logit access"}
        out = {}
        for probe, depths in self.probes:
            scores = []
            for d in depths:
                vals = [probe.score(backend, d,
                                    random.Random(f"{self.seed}:{probe.name}:{d}:{k}"))
                        for k in range(self.samples)]
                scores.append(float(np.mean(vals)))
                progress(f"{probe.name:7s} d={d:6d} score={scores[-1]:+.3f}")
            out[probe.name] = {
                "depths": depths, "scores": scores,
                "w_eff": WindowSpectrumDiagnostic._w_eff(depths, scores,
                                                         probe.chance)}
        wc = out["copy"]["w_eff"]
        out["ratio"] = {p.name: (wc / out[p.name]["w_eff"]
                                 if wc and out[p.name]["w_eff"] else None)
                        for p in self.rule_probes}
        return out
