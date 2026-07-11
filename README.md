# ead — Embedded-Agent Diagnostics

A small library answering two questions practitioners actually ask, with theory-derived
expectations, runnable code, and observed-vs-expected plots. Demonstrated on a tiny
model; every interface is designed to wrap any causal LM.

```
pip install torch numpy matplotlib   # CPU is fine for the demo
python demo.py                       # trains a 4-size model family, runs both
                                     # diagnostics, writes figures + verdicts
```

---

## Diagnostic 1 — Is the model memorizing or modeling? (`ScalingShapeDiagnostic`)

**The question.** Loss is going down as we scale. Is the model learning the structure
of the data, or compressing a lookup table of it? The answer decides whether further
scale keeps paying.

**The formula.** Let `beta` be the data's *memory tail*: the probability that a length-m
context fails to determine the predictive state decays as `2^(-beta*m)`. Then the
optimal order-m table has excess loss `Theta(2^(-beta*m))`, i.e. on the parameter axis

```
eps_table(N) = c * N^(-beta / log2 |V|)        (the TABLE LAW)
```

**The expectation.** A memorizing family rides this power law forever; a modeling
(state-expressing) family is *worse* than same-size tables below a capacity threshold,
then crosses below the envelope and saturates at an estimation floor **no table of any
size reaches**. `beta` is *measured* from an n-gram ladder on your data, not assumed,
so the envelope is a prediction with no free shape parameters.

**Run.**
```python
from ead import EvenProcess, train_transformer
from ead.diagnostics import ScalingShapeDiagnostic
proc = EvenProcess()                              # or your process / data slice
diag = ScalingShapeDiagnostic(proc)
models = [train_transformer(d, diag.train) for d in (2, 4, 8, 16)]
result = diag.run(models)                         # beta, envelope, curve, verdicts
```

**Read the output** (`fig_scaling_shape.png`): the red dashed line is what a memorizer
*should* trace; the blue line is what your family *was*. Three outcomes:

| Observed | Meaning | Decision |
|---|---|---|
| parallel to envelope | tabulating: structure not modeled | scale buys forecastable log-linear gains only |
| above envelope, all sizes | below threshold or undertrained | check optimization before buying capacity |
| crosses below, flattens | hosting; floor reached | stop scaling parameters on this slice |

Demo calibration: measured `beta = 0.495` against the process's exact value `0.5`. The
demo family (deliberately trained for only 6 epochs) sits *above* the envelope at all
sizes: the diagnostic correctly flags an optimization-limited family rather than a
capacity-limited one, which is precisely the confusion it exists to resolve.

---

## Diagnostic 2 — Do we need an architectural change? (`TypeTestDiagnostic`)

**The question.** A capability keeps failing. Will more parameters fix it, or is the
failure architectural?

**The formula.** A fixed-context model's next-token law is a function of its last W
tokens (it is *window-addressed*). For any hard constraint of the data resolved only
beyond the window, the per-generated-token violation rate is bounded below for **every**
parameter count:

```
rate(N, W)  >=  floor(W)  ~  c * 2^(-beta * W)
```

A system carrying the generating state (recurrence, scratchpad, explicit state) has
rate -> 0. "Violation" means any automatically checkable hard constraint: bracket
balance, JSON validity, tag nesting, chess legality, closed quotations, stable entity
attributes over long text. The library's contract is just `verifier(tokens) -> positions`.

**The expectation.** Plotted against N at fixed W, the rate falls and then saturates at
`floor(W)`; only changing W moves it, only carrying state removes it. The diagnostic
also inverts the rate into the model's **implied resolved depth** `m* = log2(c/rate)/beta`,
the number of context tokens it actually uses for this constraint.

**Run.**
```python
from ead.diagnostics import TypeTestDiagnostic
diag = TypeTestDiagnostic(proc, w=16)
result = diag.run(models)
print(result['verdict'])
```

**Read the output** (`fig_type_test.png`): blue is your family; the red dashed line is
the floor a window-addressed system cannot cross; the green dotted line is where a
state-carrying system sits. Demo verdict, verbatim:

> WINDOW-ADDRESSED. Largest model violates at 6.1e-02/token, i.e. it resolves only
> ~2.3 of its 16 context tokens; even fully resolved, the floor is 5.4e-04/token and no
> parameter count reaches zero. Scaling cannot remove this failure mode: buy context
> (moves the floor) or carried state / scratchpad (removes it).

The state-machine baseline (3 parameters) produced zero violations: the gap between the
red and green lines *is* the type distinction, measured.

---

## Using your own model and data

A model is anything with `next_dist(ctx_batch) -> (B, vocab) probs` and `n_params`.
A HuggingFace causal LM adapter:

```python
class HFAdapter:
    def __init__(self, model, tok): self.m, self.tok = model.eval(), tok
    @torch.no_grad()
    def next_dist(self, ctx):
        out = self.m(torch.as_tensor(ctx)).logits[:, -1, :]
        return out.softmax(-1).cpu().numpy()
    @property
    def n_params(self): return sum(p.numel() for p in self.m.parameters())
```

A process is anything with `sample(n, seed)`, `vocab_size`, `entropy_rate` (a strong
reference model's loss serves as the entropy-rate proxy on natural data), and
`verifier(tokens)`. For natural corpora, define the slice (e.g. Python files), the
verifier (e.g. bracket balance), and measure `beta` from the n-gram ladder on the slice;
everything downstream is unchanged.

## Roadmap (interfaces reserved, implementations welcome)

- `ProbeFloorDiagnostic`: probe-accuracy floor `1 - 2ln2*eps/gamma^2` plus the
  injected-null negative control for probe-pipeline QA.
- `GaugeFuzz`: apply random exact weight symmetries and re-run an interpretability
  pipeline; flag non-invariant outputs as frame artifacts.
- `HolonomyAudit`: compose alignment maps around loops of fine-tunes; non-identity
  composition certifies that no single merged model is consistent with the set.
- `DriftDecomposer`: periodic + secular decomposition of deployment loss; expiry-curve
  exponent fit; retraining calendar.
