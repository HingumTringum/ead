"""Diagnostic 2: Do we need an architectural change, or just more scale?

Formula. A fixed-context model's next-token law is a function of its last W
tokens (window-addressed). For any hard constraint resolved only beyond the
window, the per-token violation rate under generation is bounded below:
        rate(N, W)  >=  floor(W)  ~  c * 2^(-beta * W),
for EVERY parameter count N. A state-carrying system (recurrence, scratchpad,
explicit state) has rate -> 0. Hence:
  - rate falls with N but SATURATES at floor(W) -> window-addressed: scaling
    parameters cannot fix this; buy context (moves the floor) or buy state
    (removes it). ARCHITECTURAL CHANGE REQUIRED for this constraint.
  - rate ~ 0 at finite N                        -> state is being carried.
The floor is estimated by extrapolating the measured table ladder to depth W.
"""
import numpy as np
import torch

def violation_rate_transformer(model, w, steps=20_000, batch=50, seed=7):
    g = torch.Generator().manual_seed(seed)
    ctx = torch.zeros(batch, w, dtype=torch.long)
    run = torch.zeros(batch, dtype=torch.long)
    viol = 0
    with torch.no_grad():
        for _ in range(steps):
            p = torch.from_numpy(model.next_dist(ctx))
            x = (torch.rand(batch, generator=g) < p[:, 1]).long()
            viol += int(((x == 0) & (run % 2 == 1)).sum())
            run = torch.where(x == 1, run + 1, torch.zeros_like(run))
            ctx = torch.cat([ctx[:, 1:], x[:, None]], 1)
    return viol / (steps * batch)

def violation_rate_table(table, steps=200_000, seed=7):
    rng = np.random.default_rng(seed)
    k = table.k; ctx = np.zeros(k, dtype=np.int64); run = 0; viol = 0
    for _ in range(steps):
        p1 = table.next_dist(ctx[None, :])[0, 1]
        x = 1 if rng.random() < p1 else 0
        if x == 1: run += 1
        else:
            if run % 2 == 1: viol += 1
            run = 0
        ctx = np.roll(ctx, -1); ctx[-1] = x
    return viol / steps

class TypeTestDiagnostic:
    def __init__(self, process, w=16, train_tokens=200_000):
        self.proc, self.w = process, w
        self.train = process.sample(train_tokens + w + 1, seed=0)

    def floor_from_ladder(self, orders=(1, 3, 5, 7, 9)):
        from ..models import NGramTable
        rates = [(k, violation_rate_table(NGramTable(self.train, k, self.proc.vocab_size),
                                          steps=60_000)) for k in orders]
        ks = np.array([r[0] for r in rates]); rs = np.array([r[1] for r in rates])
        slope, logc = np.polyfit(ks, np.log2(np.maximum(rs, 1e-9)), 1)
        beta = -slope
        floor = 2.0**(logc) * 2.0**(-beta * self.w)
        return rates, float(beta), float(floor)

    def run(self, models):
        ladder, beta, floor = self.floor_from_ladder()
        ks = np.array([r[0] for r in ladder]); rs = np.array([r[1] for r in ladder])
        logc = np.polyfit(ks, np.log2(np.maximum(rs, 1e-9)), 1)[1]
        curve, m_star = [], []
        for m in models:
            rate = violation_rate_transformer(m, self.w)
            curve.append((int(m.n_params), float(rate)))
            m_star.append(float((logc - np.log2(max(rate, 1e-9))) / beta))
        last = curve[-1][1]
        if last > 0.3 * floor:
            verdict = (f"WINDOW-ADDRESSED. Largest model violates at {last:.1e}/token, "
                       f"i.e. it resolves only ~{m_star[-1]:.1f} of its {self.w} context "
                       f"tokens; even fully resolved, the floor is {floor:.1e}/token and no "
                       "parameter count reaches zero. Scaling cannot remove this failure "
                       "mode: buy context (moves the floor) or carried state / scratchpad "
                       "(removes it).")
        else:
            verdict = ("STATE-CARRYING signature: violation rate is far below the window "
                       "floor, which window-addressed systems cannot achieve.")
        return dict(ladder=ladder, beta=float(beta), floor=float(floor),
                    curve=curve, m_star=m_star, verdict=verdict)
