"""End-to-end demo on a small model. Trains transformers of several widths on
the even process, runs both diagnostics, and saves observed-vs-expected
figures. Swap EvenProcess and the trained models for your own (see README)."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ead import EvenProcess, train_transformer, StateMachine
from ead.diagnostics import ScalingShapeDiagnostic, TypeTestDiagnostic

W = 16
proc = EvenProcess()
print("training model family...", flush=True)
train_toks = proc.sample(200_000 + W + 1, seed=0)
models = [train_transformer(d, train_toks, w=W, epochs=6, seed=1) for d in (2, 4, 8, 16)]

# ---------- Diagnostic 1: scaling shape ----------
print("running scaling-shape diagnostic...", flush=True)
d1 = ScalingShapeDiagnostic(proc, w=W)
r1 = d1.run(models)
print(f"  measured memory tail beta = {r1['beta']:.3f} (theory for this process: 0.5)")
for (N, e), v in zip(r1['curve'], r1['verdicts']):
    print(f"  N={N:6d}  excess={e:+.4f}  -> {v}")

fig, ax = plt.subplots(figsize=(6, 4.2))
Nl = np.array([p[0] for p in r1['ladder']]); El = np.array([p[1] for p in r1['ladder']])
grid = np.logspace(0.5, 4.3, 60)
ax.loglog(grid, r1['envelope'](grid), '--', color='tab:red',
          label=f"SHOULD (table law, fitted $\\beta$={r1['beta']:.2f})")
ax.loglog(Nl, El, 'o', color='tab:red', label='n-gram tables (measured)')
Nm = [p[0] for p in r1['curve']]; Em = [max(p[1], 3e-4) for p in r1['curve']]
ax.loglog(Nm, Em, 's-', color='tab:blue', label='WAS (your model family)')
ax.axhline(5e-4, color='gray', ls=':', label='estimation floor (no table reaches)')
ax.set_xlabel('parameters $N$'); ax.set_ylabel('excess loss (bits/token)')
ax.set_title('Diagnostic 1: tabulating vs hosting')
ax.legend(fontsize=8); plt.tight_layout(); plt.savefig('fig_scaling_shape.png', dpi=150)

# ---------- Diagnostic 2: type test ----------
print("running type test...", flush=True)
d2 = TypeTestDiagnostic(proc, w=W)
r2 = d2.run(models)
sm = StateMachine(train_toks)
print(f"  fitted ladder beta = {r2['beta']:.3f}; predicted floor at W={W}: {r2['floor']:.2e}/token")
for (N, rate), ms in zip(r2['curve'], r2['m_star']):
    print(f"  N={N:6d}  violation rate={rate:.2e}/token  implied resolved depth m*={ms:.1f}/{W}")
print(f"  state machine ({sm.n_params} params): violation rate = 0 (constraint exceptionless in fit)")
print("  VERDICT:", r2['verdict'])

fig, ax = plt.subplots(figsize=(6, 4.2))
Nc = [p[0] for p in r2['curve']]; Rc = [max(p[1], 1e-7) for p in r2['curve']]
ax.loglog(Nc, Rc, 's-', color='tab:blue', label='WAS (your model family)')
ax.axhline(r2['floor'], color='tab:red', ls='--',
           label=f'SHOULD if window-addressed: floor $\\approx${r2["floor"]:.1e}')
ax.axhline(1e-7, color='tab:green', ls=':',
           label='SHOULD if state-carrying: $\\to 0$ (3-param machine)')
ax.set_xlabel('parameters $N$'); ax.set_ylabel('constraint violations / generated token')
ax.set_title(f'Diagnostic 2: type test at context $W={W}$')
ax.legend(fontsize=8); plt.tight_layout(); plt.savefig('fig_type_test.png', dpi=150)

def _f(o):
    if isinstance(o, (list, tuple)): return [_f(x) for x in o]
    if isinstance(o, dict): return {k: _f(v) for k, v in o.items()}
    if hasattr(o, 'item'): return o.item()
    return o
json.dump(_f({'scaling': {'beta': r1['beta'], 'curve': r1['curve'], 'verdicts': r1['verdicts']},
           'type': {'beta': r2['beta'], 'floor': r2['floor'], 'curve': r2['curve'],
                    'm_star': r2['m_star'], 'verdict': r2['verdict']}}),
          open('demo_results.json', 'w'), indent=1)
print("figures + demo_results.json written")
