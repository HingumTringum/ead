"""Data processes with known predictive structure. Any process usable by the
diagnostics implements: sample(n, seed) -> int64 tokens; vocab_size;
entropy_rate (bits/token); and a verifier(tokens) -> list of violation
positions for its hard constraint. To use the diagnostics on your own data,
provide the same interface (entropy_rate may be a strong reference model's
loss; verifier any automatic checker: bracket balance, JSON validity, ...)."""
import numpy as np

class EvenProcess:
    """Binary process: maximal runs of 1s have even length. Minimal machine has
    2 states; h = 2/3 bits. Constraint: no odd-length maximal run."""
    vocab_size = 2
    entropy_rate = 2/3

    def sample(self, n, seed=0):
        rng = np.random.default_rng(seed)
        toks = np.empty(n, dtype=np.int64); s = 0
        for i in range(n):
            if s == 0:
                if rng.random() < 0.5: toks[i] = 1; s = 1
                else: toks[i] = 0; s = 0
            else: toks[i] = 1; s = 0
        return toks

    @staticmethod
    def verifier(tokens):
        """Positions where a maximal run of 1s ends with odd length."""
        viol, run = [], 0
        for i, x in enumerate(tokens):
            if x == 1: run += 1
            else:
                if run % 2 == 1: viol.append(i)
                run = 0
        return viol
