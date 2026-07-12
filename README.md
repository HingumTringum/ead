# ead — measuring the functions behind long-horizon abilities

Most benchmarks report *whether* a model passes a task. `ead` measures the
**specific state-update function** a task depends on — does the model contain
it, how reliably can it execute it, how many times can it compose it, how far
back in the context it actually works, and whether it survives free
generation. Five numbers per (model, task) that separate four failure modes a
flat benchmark score can't distinguish:

| the ability is capped because… | signature | remedy |
|---|---|---|
| the update rule isn't in the model | single-step execution fails even with the state given | train / scale |
| the rule is there but composes badly | single-step passes, accuracy decays fast with k updates | train for iteration |
| the rule only reaches part of the context | composition fine, effective depth ≪ context length | more context, or externalize state |
| nothing left to learn on this task | all curves flat at ceiling | stop spending here |

Same flat score, four different next actions.

## The four measurements

1. **Single-step execution** — the state is given explicitly in the prompt;
   the model applies the update rule once. Item classes are answer-balanced so
   a majority-class guesser scores exactly the chance floor.
2. **Composition fidelity** — initial state + k updates, answer only the final
   state (no intermediate steps). Per-step fidelity `f` is fitted from the
   accuracy-vs-k curve, plus `k_half`, the horizon at which accuracy falls
   halfway to chance.
3. **Effective depth** — logit-read probes for how far back the model's
   next-token distribution actually tracks task state, with a copy/retrieval
   probe as the control. The gap between retrieval reach and rule reach is
   usually the headline number.
4. **Rollout violation rate** — the model free-generates under the task's hard
   constraint; a mechanical verifier counts violations per generated character
   and the median clean-run length. This is the number that does not saturate
   with scale for fixed-context models.

## Tasks

Each task bundles a ground-truth machine (used to generate items and verify
rollouts — never an LLM judge) with careful prompt renderings:

| task | update rule | rule class |
|---|---|---|
| `parity` | 1-bit flip (runs of 1s must have even length) | finite-state |
| `dyck2`  | stack push/pop over `( ) [ ]` | stack |
| `kv`     | key-value overwrite (entity consistency) | key-value |

## Quickstart

```bash
pip install -e ".[mlx,plots,dev]"     # macOS/Apple Silicon; ollama needs no extra
python -m pytest tests/ -q            # 122 tests, no model loads, ~1s
python run_battery.py                 # discovers local mlx + ollama models, runs all
python run_battery.py --models 7B --tasks parity dyck2
python run_battery.py --smoke         # ~2 min end-to-end sanity check
python report.py                      # results/*.json -> FINDINGS.md + figures/
```

Results land in `results/<model>.json` (one file per model, rewritten
atomically after every diagnostic, so a crashed run keeps its evidence). Each
diagnostic also stores item-level audit records and raw rollout generations so
every aggregate number can be recomputed from the file.

## Using your own model

Anything satisfying the backend contract works:

```python
class Backend:
    supports_logits: bool
    def generate(self, prompt, max_tokens=64, temperature=0.0, seed=0) -> str
    def next_token_probs(self, prompt, candidates) -> np.ndarray  # logit backends only
    def count_tokens(self, s) -> int
    def close(self): ...
```

`MLXBackend` (Apple Silicon, full battery including effective depth) and
`OllamaBackend` (any local ollama model; generation-scored battery + rollout,
depth skipped without logit access) ship in `ead/backends.py`. A HuggingFace
adapter is ~15 lines against the same contract.

## Adding a task

Subclass `Task` in your own module: define the machine (`init_state`,
`update`, `random_symbol`), the text renderings (`single_step_item`,
`composition_item`, `rollout_prompt`), the verifier (`verify`, count-and-reset
semantics), and `chance_level`. The runner and report pick it up unchanged;
`depth_probe()` optionally contributes a logit probe. Prompt-writing rules
that the shipped tasks follow (learned the hard way — each was a measured bug):

- always end with an explicit **question sentence**; without one, models echo
  the stated current state and score below chance,
- balance answer classes exactly to `chance_level`,
- never let formatting cost points (stack answers are scored space-insensitively).

## Scoring notes

- Battery scoring is greedy generation + exact match after normalization
  (`<think>…</think>` blocks stripped, first non-empty line, quotes/backticks
  removed). Logit-argmax accuracy is recorded alongside where available.
- Rollout verifiers are count-and-continue: one illegal character costs one
  violation and the machine resynchronizes, so a single early slip cannot
  cascade into a saturated rate. Prose preambles are excluded by a
  majority-alphabet line filter; models that refuse to emit constrained text
  are reported as non-compliant rather than penalized.
- Item generation is pure and deterministic (seeded); scoring is the only
  stage that touches a model. Every diagnostic is unit-tested against scripted
  oracles with known accuracy.

## Toy-process diagnostics (theory calibration)

`ead/diagnostics/` also contains the original small-model diagnostics that
calibrate the measurements against a process whose structure is exactly known
(the even process, entropy rate 2/3, memory-tail exponent 1/2):

- `ScalingShapeDiagnostic` — is a model family memorizing or modeling? Loss
  vs parameters against the measured n-gram table envelope: memorizers ride
  the table power law; modelers cross below it and flatten at a floor no table
  reaches.
- `TypeTestDiagnostic` — will scale fix a failing constraint? Violation rate
  vs parameters against the fixed-context floor `~2^(-beta*W)`; only more
  context moves the floor, only carried state removes it.
- `WindowSpectrumDiagnostic` — retrieval reach vs computational reach on any
  chat model (the ancestor of the effective-depth measurement).

`python demo.py` (needs `.[toy]`) trains a four-size transformer family and
reproduces the observed-vs-expected figures. Measured calibration on the toy
process: memory-tail exponent 0.495 vs the exact 0.5.

## License

MIT.
