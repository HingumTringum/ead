"""Diagnostic 1: Is the model memorizing (tabulating) or modeling (hosting)?

Formula. If the probability that a length-m context fails to determine the
process's predictive state decays as 2^(-beta*m) (the memory tail), then the
optimal order-m table has excess risk Theta(2^(-beta*m)); on the parameter
axis N = |V|^m this is the TABLE LAW
        eps_table(N) = c * N^(-beta / log2 |V|).
A class that can express the generating state machine (a HOSTING class) is
worse than same-size tables below a capacity threshold, then crosses below the
table envelope and saturates at an estimation floor no table reaches.

Verdict logic. Fit beta from the n-gram ladder (measured, not assumed). Then:
  - model curve parallel to the table law       -> TABULATING: gains are
    forecastable, structure is not being modeled; scaling buys log-linear.
  - above the envelope at small N, below at big -> HOSTING with threshold;
    report the crossing size.
  - flat at the bottom                          -> AT FLOOR: parameters buy
    nothing on this slice; spend on data, context, or state.
"""
import numpy as np

def excess_bits(model, ctxs, targets, entropy_rate):
    p = model.next_dist(ctxs)
    nll = -np.log2(np.maximum(p[np.arange(len(targets)), targets], 1e-12)).mean()
    return nll - entropy_rate

class ScalingShapeDiagnostic:
    def __init__(self, process, train_tokens=200_000, eval_tokens=50_000, w=16):
        self.proc, self.w = process, w
        self.train = process.sample(train_tokens + w + 1, seed=0)
        ev = process.sample(eval_tokens + w, seed=1)
        n = len(ev) - w
        self.ctxs = np.lib.stride_tricks.sliding_window_view(ev, w)[:n].copy()
        self.targets = ev[w:w+n].copy()

    def table_ladder(self, orders=(1, 3, 5, 7, 9)):
        from ..models import NGramTable
        pts = []
        for k in orders:
            t = NGramTable(self.train, k, self.proc.vocab_size)
            pts.append((t.n_params, excess_bits(t, self.ctxs, self.targets, self.proc.entropy_rate)))
        N = np.array([p[0] for p in pts]); E = np.array([p[1] for p in pts])
        slope, logc = np.polyfit(np.log2(N), np.log2(np.maximum(E, 1e-9)), 1)
        beta = -slope * np.log2(self.proc.vocab_size)
        return pts, beta, 2.0**logc

    def model_curve(self, models):
        return [(m.n_params, excess_bits(m, self.ctxs, self.targets, self.proc.entropy_rate))
                for m in models]

    def run(self, models):
        ladder, beta, c = self.table_ladder()
        curve = self.model_curve(models)
        envelope = lambda N: c * N**(-beta / np.log2(self.proc.vocab_size))
        verdicts = []
        for N, e in curve:
            env = envelope(N)
            if e > 2 * env: verdicts.append("below threshold (worse than table)")
            elif e < 0.5 * env: verdicts.append("hosting (below table envelope)")
            else: verdicts.append("tabulating regime")
        return dict(ladder=ladder, beta=float(beta), c=float(c),
                    envelope=envelope, curve=curve, verdicts=verdicts)
