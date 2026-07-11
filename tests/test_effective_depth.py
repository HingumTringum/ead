"""Tests for the effective-depth diagnostic: probe instances are valid per
the ground-truth machines, and a deterministic mock backend with planted
copy/parity/dyck reaches yields the planted W_eff values. No real models,
no network."""
import random
import numpy as np

from ead.diagnostics.effective_depth import (
    CopyProbe, ParityDepthProbe, Dyck2DepthProbe, EffectiveDepthDiagnostic,
    _MATCH)

# ----------------------------- mock backend ---------------------------------

class DepthMockBackend:
    """WindowedMockBackend pattern extended for dyck: copy reach 1500,
    parity reach 24, dyck reach 24 (chars = tokens). Fully deterministic:
    an unresolved copy probe returns the uniform (chance) distribution."""
    COPY_REACH, PARITY_REACH, DYCK_REACH = 1500, 24, 24
    supports_logits = True

    def next_token_probs(self, prompt, candidates):
        if "KEY = " in prompt:
            i = prompt.rindex("KEY = ") + len("KEY = ")
            digit, dist = prompt[i], len(prompt) - i
            p = np.full(len(candidates), 0.01)
            if dist <= self.COPY_REACH:
                p[candidates.index(digit)] = 1.0
            return p / p.sum()
        lines = [l for l in prompt.split("\n") if l]
        brack = [l for l in lines if set(l) <= set("()[]")]
        if brack:
            stack = []
            s = brack[-1]
            for i, c in enumerate(s):
                if c in "([":
                    stack.append((c, i))
                else:
                    stack.pop()
            c, i = stack[-1]
            match, dist = _MATCH[c], len(s) - 1 - i
            if dist <= self.DYCK_REACH:
                p = 0.9 if candidates[0] == match else 0.1
            else:
                p = 0.5
            return np.array([p, 1.0 - p])
        s = [l for l in lines if set(l) <= {"0", "1"}][-1]
        run = len(s) - len(s.rstrip("1"))
        if run <= self.PARITY_REACH:
            p1 = 0.95 if run % 2 == 1 else 0.45
        else:
            p1 = 0.62                       # run-blind marginal
        return np.array([1 - p1, p1] if candidates == ["0", "1"] else
                        [p1, 1 - p1])

    def count_tokens(self, s):
        return len(s)

# ------------------------- ground-truth machines ----------------------------

def parity_scan(s):
    """Simulate the even-run machine; assert every completed run of 1s is
    even; return the trailing (open) run length."""
    run = 0
    for ch in s:
        assert ch in "01"
        if ch == "1":
            run += 1
        else:
            assert run % 2 == 0, "completed odd run: prefix is invalid"
            run = 0
    return run

def dyck_scan(s):
    """Simulate the bracket stack; assert every close matches top-of-stack;
    return the final stack as (char, index) pairs."""
    stack = []
    for i, ch in enumerate(s):
        assert ch in "()[]"
        if ch in "([":
            stack.append((ch, i))
        else:
            assert stack and _MATCH[stack[-1][0]] == ch, "illegal close"
            stack.pop()
    return stack

# ----------------------------- probe validity -------------------------------

def test_copy_probe_instance_valid():
    be, probe = DepthMockBackend(), CopyProbe()
    for d in (32, 256, 1024):
        prompt, digit = probe.instance(be, d, random.Random(d))
        assert f"KEY = {digit}." in prompt
        i = prompt.index("KEY = ") + len("KEY = ")
        assert be.count_tokens(prompt[i:]) >= d       # planted >= d tokens back

def test_parity_prefix_valid():
    be, probe = DepthMockBackend(), ParityDepthProbe()
    for d in (4, 16, 64):
        for odd in (True, False):
            s = probe.prefix(be, d, odd, random.Random((d, odd).__str__()))
            run = parity_scan(s)                      # valid prefix, open run
            assert run % 2 == (1 if odd else 0)       # requested parity
            assert be.count_tokens("1" * run) >= d    # lookback >= d tokens
            # ground truth: after an odd run only "1" is legal, so the score
            # direction p(1|odd) - p(1|even) is the right read of the rule.

def test_dyck_instance_valid():
    be, probe = DepthMockBackend(), Dyck2DepthProbe()
    for d in (4, 16, 64, 256):
        for k in range(4):
            prompt, s, match, mismatch = probe.instance(be, d,
                                                        random.Random(f"{d}:{k}"))
            assert s in prompt
            stack = dyck_scan(s)                      # all closes were legal
            assert stack, "no unclosed bracket"
            ch, i = stack[-1]                         # innermost unclosed
            assert _MATCH[ch] == match                # match really closes it
            assert mismatch in ")]" and mismatch != match
            tail = s[i + 1:]
            assert dyck_scan(tail) == []              # only balanced clutter
            assert d <= be.count_tokens(tail) <= d + 4   # exactly ~d back

# ------------------------- recovered W_eff values ---------------------------

def _run(samples=4):
    diag = EffectiveDepthDiagnostic(samples=samples, seed=0)
    return diag.run(DepthMockBackend(), progress=lambda s: None)

def test_recovers_planted_w_eff():
    out = _run()
    # copy reach 1500 sits between grid points 1024 and 2048
    assert out["copy"]["w_eff"] == 1024
    # parity/dyck reach 24 sits between grid points 16 and 32
    assert out["parity"]["w_eff"] == 16
    assert out["dyck2"]["w_eff"] == 16
    assert out["ratio"]["parity"] == 64.0
    assert out["ratio"]["dyck2"] == 64.0
    for name, n_depths in (("copy", 8), ("parity", 7), ("dyck2", 7)):
        assert len(out[name]["depths"]) == len(out[name]["scores"]) == n_depths

def test_resolved_and_unresolved_scores():
    out = _run()
    assert out["copy"]["scores"][0] > 0.9             # 1.0 / 1.09
    assert abs(out["copy"]["scores"][-1] - 0.1) < 1e-9   # chance when out of reach
    assert abs(out["parity"]["scores"][0] - 0.5) < 1e-9  # 0.95 - 0.45
    assert abs(out["parity"]["scores"][-1]) < 1e-9
    assert abs(out["dyck2"]["scores"][0] - 0.8) < 1e-9   # 0.9 - 0.1
    assert abs(out["dyck2"]["scores"][-1]) < 1e-9

def test_deterministic():
    assert _run() == _run()

def test_zero_reach_ratio_is_none():
    class ParityBlind(DepthMockBackend):
        PARITY_REACH = DYCK_REACH = 0                 # rule probes never resolve
    out = EffectiveDepthDiagnostic(samples=2, seed=0).run(
        ParityBlind(), progress=lambda s: None)
    assert out["parity"]["w_eff"] == 0 and out["dyck2"]["w_eff"] == 0
    assert out["ratio"] == {"parity": None, "dyck2": None}

def test_skip_without_logits():
    class NoLogits:
        supports_logits = False
    out = EffectiveDepthDiagnostic().run(NoLogits(), progress=lambda s: None)
    assert out == {"skipped": "backend has no logit access"}
