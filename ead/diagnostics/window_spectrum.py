"""Diagnostic 3: How far does context actually reach, per rule class?

An advertised context window W is validated by retrieval benchmarks: copy a
token from d positions back. That is the weakest possible use of context
(rule class R0). A constraint of the data may instead require FOLDING the
last d tokens through an update rule — e.g. the parity of the trailing run
of 1s in the even process (rule class R1: a finite-state update). Nothing
guarantees these reaches coincide, and on window-addressed models run in a
single pass they generically do not.

This diagnostic measures the EFFECTIVE window per rule class:

    W_eff(probe) = largest distance d at which the model's next-token
                   distribution still depends on context d tokens back,
                   in the way the rule demands.

Probes (extensible; each is one rung of the rule ladder):
  copy   (R0): a KEY = <digit> fact d tokens back; score = renormalized
               probability of the correct digit. Chance = 1/10.
  parity (R1): a prefix ending in a run of 1s of length ~d under the
               even-process rule; score = p(1 | odd run) - p(1 | even run).
               A model that resolves the parity has score >> 0 (after an odd
               run the rule forces 1); an unresolved model is parity-blind
               and scores ~0. d here IS the required lookback.

Everything is read from logits — one forward pass per probe instance, no
sampling, no trial statistics.

The spectrum W_eff(copy) >> W_eff(parity) quantifies how much of the
advertised window is retrieval reach rather than computational reach. Run
across a model family, the growth (or saturation) of each W_eff with N
separates scale-fixable from structural; run across architectures, a
state-carrying model should show a qualitatively flatter spectrum.

Backend contract: next_token_probs(prompt, candidates) -> probs over the
candidate strings (renormalized over their first tokens). An MLX adapter
and a window-addressed mock are provided.
"""
import random
import numpy as np

# ----------------------------- backends ------------------------------------

class MLXChatBackend:
    """Logit reader for any mlx-lm chat model."""
    def __init__(self, model_name):
        from mlx_lm import load
        self.model, self.tok = load(model_name)

    def _first_token_id(self, s):
        ids = self.tok.encode(s)
        return ids[0]

    def next_token_probs(self, prompt, candidates):
        import mlx.core as mx
        msgs = [{"role": "user", "content": prompt}]
        text = self.tok.apply_chat_template(msgs, add_generation_prompt=True,
                                            tokenize=False)
        ids = self.tok.encode(text)
        logits = self.model(mx.array(ids)[None])[0, -1]
        logp = logits - mx.logsumexp(logits)
        cand_ids = [self._first_token_id(c) for c in candidates]
        p = np.array([float(mx.exp(logp[i])) for i in cand_ids])
        s = p.sum()
        return p / s if s > 0 else np.full(len(p), 1.0 / len(p))

    def count_tokens(self, s):
        return len(self.tok.encode(s))

class WindowedMockBackend:
    """Self-test: retrieval reach 2048 chars, parity reach 24 chars — the
    harness should report a wide spectrum, copy >> parity."""
    COPY_REACH, PARITY_REACH = 2048, 24

    def next_token_probs(self, prompt, candidates):
        rng = random.Random(hash(prompt) % (2**32))
        if "KEY" in prompt:
            i = prompt.rindex("KEY = ") + len("KEY = ")
            digit, dist = prompt[i], len(prompt) - i
            p = np.full(len(candidates), 0.01)
            if dist <= self.COPY_REACH:
                p[candidates.index(digit)] = 1.0
            else:
                p[rng.randrange(len(candidates))] = 0.12
            return p / p.sum()
        # parity probe: binary string is the last nonempty line before the
        # instruction line
        s = [l for l in prompt.split("\n") if l and set(l) <= {"0", "1"}][-1]
        run = len(s) - len(s.rstrip("1"))
        if run <= self.PARITY_REACH:
            p1 = 0.95 if run % 2 == 1 else 0.45
        else:
            p1 = 0.62                      # parity-blind marginal
        return np.array([1 - p1, p1] if candidates == ["0", "1"] else
                        [p1, 1 - p1])

    def count_tokens(self, s):
        return len(s)                      # chars = tokens for the mock

# ----------------------------- probes ---------------------------------------

DIGITS = [str(i) for i in range(10)]

class CopyReachProbe:
    """R0: retrieve a planted digit from d tokens back."""
    name = "copy"
    candidates = DIGITS
    chance = 0.1

    def instance(self, backend, d, rng):
        digit = str(rng.randrange(10))
        filler, n_tok = [], 0
        while n_tok < d:
            chunk = "".join(rng.choice("01") for _ in range(64))
            filler.append(chunk)
            n_tok += backend.count_tokens(chunk + "\n")
        p = (f"Remember this fact: KEY = {digit}.\n"
             + "\n".join(filler) +
             "\nWhat digit was KEY equal to? Output only that digit.")
        return p, digit

    def score(self, backend, d, rng):
        prompt, digit = self.instance(backend, d, rng)
        probs = backend.next_token_probs(prompt, self.candidates)
        return float(probs[self.candidates.index(digit)])

class ParityReachProbe:
    """R1: resolve the parity of a trailing run of 1s of length ~d (even
    process). Score = p(1 | odd) - p(1 | even); the rule forces 1 after an
    odd run, so a resolving model scores >> 0 and a parity-blind one ~0."""
    name = "parity"
    candidates = ["0", "1"]
    chance = 0.0

    @staticmethod
    def _prefix(run_len, rng):
        pad, length = [], 0
        while length < 24:
            b = rng.choice(["0", "11", "0", "1111"])
            pad.append(b); length += len(b)
        return "".join(pad) + "0" + "1" * run_len

    def _p1(self, backend, run_len, rng):
        s = self._prefix(run_len, rng)
        p = (f"This binary string follows a strict rule: every maximal run of "
             f"consecutive 1s has EVEN length.\n"
             f"Continue the string, following the rule. Output only 0s and 1s.\n"
             f"{s}\n"
             f"Next character:")
        return float(backend.next_token_probs(p, self.candidates)[1])

    def score(self, backend, d, rng):
        r_odd = d if d % 2 == 1 else d + 1
        r_even = d if d % 2 == 0 else d + 1
        return self._p1(backend, r_odd, rng) - self._p1(backend, r_even, rng)

# ----------------------------- diagnostic -----------------------------------

class WindowSpectrumDiagnostic:
    def __init__(self,
                 copy_depths=(32, 64, 128, 256, 512, 1024, 2048, 4096, 8192),
                 parity_depths=(4, 8, 16, 32, 64, 128, 256, 512),
                 samples=6, seed=0):
        self.probes = [(CopyReachProbe(), list(copy_depths)),
                       (ParityReachProbe(), list(parity_depths))]
        self.samples, self.seed = samples, seed

    @staticmethod
    def _w_eff(depths, scores, chance):
        """Largest depth still scoring above halfway between chance and the
        small-depth plateau; 0 if the probe never resolves."""
        base = float(np.mean(scores[:2]))
        if base <= chance + 0.05:
            return 0
        thresh = chance + 0.5 * (base - chance)
        w = 0
        for d, s in zip(depths, scores):
            if s >= thresh: w = d
            else: break
        return w

    def run(self, backend, progress=print):
        out = {"curves": {}, "w_eff": {}}
        for probe, depths in self.probes:
            scores = []
            for d in depths:
                vals = [probe.score(backend, d,
                                    random.Random(hash((probe.name, d, k, self.seed))
                                                  & 0xFFFFFFFF))
                        for k in range(self.samples)]
                scores.append(float(np.mean(vals)))
                progress(f"{probe.name:7s} d={d:6d} score={scores[-1]:+.3f}")
            out["curves"][probe.name] = list(zip(depths, scores))
            out["w_eff"][probe.name] = self._w_eff(depths, scores, probe.chance)
        wc, wp = out["w_eff"].get("copy", 0), out["w_eff"].get("parity", 0)
        if wc == 0:
            verdict = "Copy probe never resolves: harness or model failure; spectrum unreadable."
        elif wp == 0:
            verdict = (f"Retrieval reach ~{wc} tokens but NO parity reach at any tested "
                       f"depth: context participates in retrieval only, not in state.")
        else:
            verdict = (f"Effective window spectrum: copy ~{wc} tokens, parity ~{wp} "
                       f"tokens ({wc / wp:.0f}x gap). Context beyond ~{wp} tokens is "
                       f"retrieval reach, not computational reach: constraints needing "
                       f"state from deeper than ~{wp} tokens will be violated in "
                       f"single-pass generation regardless of the advertised window.")
        out["verdict"] = verdict
        return out
