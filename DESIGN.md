# ead v2 — Function Battery & Rollout Suite: Design Contract

Goal: extend `ead` from toy-process diagnostics into a benchmark framework that measures,
on **real chat models**, the specific functions behind long-horizon abilities — in stock ML
terms. Four measurements per (model, task):

1. **Single-step execution** — can the model apply the task's state-update rule once, with
   the state given explicitly? (Does the function exist inside the model at all?)
2. **Composition fidelity** — accuracy of k folded updates with no intermediate output;
   fit per-step fidelity from the accuracy-vs-k curve. (How well can it iterate the function?)
3. **Effective depth** — largest lookback distance d at which the model's next-token
   distribution still tracks the state implied by the last d symbols (logit-read, per rule
   class; copy/retrieval is the control probe). (How far does the function reach in-context?)
4. **Rollout violation rate** — free-generation under the task's hard constraint; violations
   per generated character + median clean-run length. (Does the ability survive iteration?)

Language rule: all public names, docstrings, and report text use ML vocabulary only —
"state-update rule", "fixed-context", "memorizing/modeling", "violation rate". No theory
jargon (no "access map", "window-addressed", "hosting", "quotient").

## Environment

- Python: `/Users/arbaazmahmood/Downloads/ead/.venv/bin/python` (3.12; has mlx-lm 0.31.3,
  transformers, numpy, matplotlib, pytest). **No torch** — do not import torch in new code.
  Existing `ead/models.py` imports torch; leave it and its try/except import guards intact.
- Repo root: `/Users/arbaazmahmood/Downloads/ead` (git). Run tests as:
  `cd /Users/arbaazmahmood/Downloads/ead && .venv/bin/python -m pytest tests/ -x -q`
- Apple M4 Max, 36 GB RAM: load at most ONE mlx model at a time; `del` + `gc.collect()`
  between models in the runner.

## File layout (each module owned by exactly one implementer; do not edit others' files)

```
ead/tasks.py                       Task base + ParityTask, Dyck2Task, KVTask
ead/backends.py                    Backend base + MLXBackend, OllamaBackend, ScriptedBackend
ead/diagnostics/function_battery.py  SingleStepDiagnostic, CompositionDiagnostic
ead/diagnostics/rollout.py           RolloutDiagnostic
ead/diagnostics/effective_depth.py   EffectiveDepthDiagnostic (+ per-task depth probes)
ead/runner.py                      model discovery, budget tiers, orchestration, results IO
run_battery.py                     CLI wrapper around runner
report.py                          FINDINGS.md + figures from results/*.json
tests/test_<module>.py             one test file per module, same owner as the module
```

`ead/__init__.py` and `ead/diagnostics/__init__.py` are updated ONLY by the integrator,
never by module implementers. New imports must not break the existing torch-optional
guards (windows_spectrum must stay importable with no torch installed).

## Core design rule: items are pure, scoring consumes the backend

Every prompt-based diagnostic separates deterministic item generation from model calls:

```python
@dataclass
class Item:
    prompt: str            # full user-turn text (backend applies its own chat template)
    answer: str            # canonical correct answer, already normalized (see normalize())
    candidates: list[str] | None   # for logit scoring; None => generation scoring
    meta: dict             # task/diagnostic fields (difficulty, k, d, state, ...)

class SingleStepDiagnostic:
    def make_items(self, task, n, rng) -> list[Item]        # PURE: no backend, seeded rng
    def score(self, backend, items) -> dict                  # calls backend, returns results
    def run(self, backend, task, n=60, seed=0) -> dict       # make_items + score
```

This makes every diagnostic unit-testable with a `ScriptedBackend` and keeps sampling
budgets explicit. All rngs are `random.Random(seed)` or `np.random.default_rng(seed)`
passed in — no global seeding, no calls to time or os randomness.

## Answer normalization (shared; put `normalize_answer` in ead/backends.py)

`normalize_answer(text)`: strip `<think>...</think>` blocks (non-greedy, dotall; also an
unclosed trailing `<think>...` block), take the first non-empty line of what remains, strip
whitespace, strip surrounding quotes/backticks, collapse internal runs of spaces to one.
Scoring is exact string match on normalized text. Prompts must always end with an explicit
output-format instruction ("Answer with only X, nothing else.").

## Task contract (`ead/tasks.py`)

A Task bundles a ground-truth finite-state (or stack) machine with text renderings:

```python
class Task:
    name: str                     # "parity" | "dyck2" | "kv"
    rule_class: str               # "finite-state" | "stack" | "key-value"
    def init_state(self, difficulty: int, rng) -> State
    def update(self, state, symbol) -> State                 # pure; raises on illegal symbol
    def random_symbol(self, state, rng) -> str               # legal next symbol (uniform-ish)
    def render_state(self, state) -> str                     # human-readable, unambiguous
    def render_symbol(self, symbol) -> str
    def state_answer(self, state) -> str                     # canonical short answer form
    def single_step_item(self, difficulty, rng) -> Item      # state + 1 symbol -> new state
    def composition_item(self, k, difficulty, rng) -> Item   # state + k symbols -> final state
    def rollout_prompt(self, prefix_chars, rng) -> tuple[str, State]  # (prompt, state after prefix)
    def verify(self, text, state) -> tuple[int, int, State]  # (violations, chars_checked, end_state)
    def depth_probe(self) -> DepthProbe | None               # logit probe (see effective_depth)
```

### ParityTask (rule class: finite-state; the 1-bit update)
Strings over {0,1} under the rule "every maximal run of 1s has even length". State: parity
of the current trailing run of 1s (even/odd). Update: symbol 1 flips parity; symbol 0 is
legal only at even parity and resets it.
- single_step prompt: states the rule; gives current run parity in words
  ("The current run of 1s has EVEN length"), gives next symbol, asks for new parity.
  Answer ∈ {"even","odd"}; candidates ["even","odd"].
- composition: initial parity + a k-symbol string, ask final parity. Answer even/odd.
- rollout_prompt: rule statement + a valid prefix (~prefix_chars chars, sampled from the
  machine) + "continue this string for N more characters; output only 0s and 1s."
- verify: scan text chars; a '0' arriving at odd parity = one violation (then reset run —
  count-and-continue, so one bad char = one violation, not a cascade); ignore non-01 chars
  but stop at the first line that contains no 0/1 at all. difficulty = length of the
  described run context (unused beyond prompt phrasing variety).

### Dyck2Task (rule class: stack)
Balanced brackets over ()[]. State: the open-bracket stack, capped for prompts at
difficulty d = stack depth. Update: open pushes; close must match top, pops.
- single_step: "Stack from bottom to top: ( [ (. Next character: ). What is the new stack?"
  Answer: space-separated stack from bottom to top, or "empty". difficulty = current depth.
- composition: initial stack (possibly empty) + k characters (legal sequence), ask final
  stack. Generation keeps intermediate depth ≤ difficulty+2 and ends at modest depth so
  answers stay short.
- rollout_prompt: rule + valid prefix with some open depth + "continue for N characters,
  brackets only; keep the string valid (it need not end balanced)."
- verify: char scan; a close that mismatches top-of-stack or arrives on empty stack = one
  violation, and the offending char is DROPPED (stack unchanged — count-and-continue);
  opens always push. Non-bracket chars ignored; stop at first line with no brackets.

### KVTask (rule class: key-value; entity-attribute consistency)
State: dict of 3–6 single-letter keys → small ints. Update: "set k=v".
- single_step: render full state ("x=3, y=7, z=2"), one update, ask value of the updated
  key (difficulty = number of keys). Answer: the int as string.
- composition: initial state + k sequential updates (some keys repeat!), ask final value of
  one key that was updated at least twice or shadowed. Answer: int string.
- rollout: none (return None from rollout_prompt) — KV is battery-only. depth_probe: None.

All three tasks: `verify` must satisfy round-trip property — text sampled from the
ground-truth machine verifies with 0 violations; every single injected illegal char adds
exactly 1.

## Backend contract (`ead/backends.py`)

```python
class Backend:
    name: str
    supports_logits: bool
    def generate(self, prompt, max_tokens=64, temperature=0.0, seed=0) -> str
    def next_token_probs(self, prompt, candidates) -> np.ndarray   # renormalized over
        # candidates' first tokens; raise NotImplementedError if not supports_logits
    def count_tokens(self, s) -> int
    def close(self) -> None       # free model memory (mlx: del + gc)
```

- `MLXBackend(model_name)`: mlx_lm.load; chat template with add_generation_prompt (the
  pattern in `ead/diagnostics/window_spectrum.py:MLXChatBackend` is the reference — reuse
  its logic, including first-token candidate renormalization). generate: mlx_lm
  `generate()` with temperature via sampler (mlx_lm.sample_utils.make_sampler), and mx.random.seed(seed).
  supports_logits=True.
- `OllamaBackend(model_name, host="http://localhost:11434")`: POST /api/chat, stream=False,
  options={temperature, seed, num_predict: max_tokens}. If the response exposes
  `message.thinking`, discard it; normalize handles inline <think>. supports_logits=False.
  Use urllib (no requests dependency). Timeout generous (600 s).
- `ScriptedBackend(fn)` for tests: `fn(prompt) -> str`; also `OracleBackend(items)` mapping
  prompt -> its Item.answer (dict lookup), for perfect-model tests; and
  `NoisyOracleBackend(items, error_rate, rng)` returning a wrong-but-plausible answer with
  fixed probability, for scoring-math tests.

## Diagnostics

### SingleStepDiagnostic (`function_battery.py`)
n items per difficulty tier (task-appropriate, e.g. parity: trivial; dyck2 depths {1,3,6};
kv sizes {3,6}). Scoring: generation at temperature 0, exact match after normalize; if
backend.supports_logits and item.candidates, ALSO record logit-argmax accuracy (report
both; generation accuracy is primary). Result dict: overall accuracy, by-difficulty, n,
item-level records (prompt hash, correct bool) for audit.

### CompositionDiagnostic (`function_battery.py`)
k ∈ {1, 2, 4, 8, 16, 32} (configurable), n per k. Prompt forbids intermediate steps:
"Answer with only the final X, nothing else." Fit: accuracy(k) modeled as
`c * f^k + b` with b = chance floor for the task (parity: 0.5; dyck2/kv: computed from
candidate space; use b from task property `chance_level(difficulty)`), fit per-step
fidelity f by least squares on the k-grid (scipy absent — implement tiny grid+refine or
closed-form on log((acc-b)/(1-b)); guard acc<=b -> f=0). Report acc-vs-k curve, f, and
k_half = steps until accuracy falls halfway to chance.

### EffectiveDepthDiagnostic (`effective_depth.py`)
Logit-based; requires supports_logits (skip with a recorded "skipped" marker otherwise).
Probes:
- CopyProbe (control, from window_spectrum's CopyReachProbe idea): planted "KEY = <digit>"
  at distance d in random binary filler; score = renormalized p(correct digit); chance 0.1.
- ParityDepthProbe: prefix whose trailing run of 1s has length ~d; score =
  p(1 | odd run) − p(1 | even run); chance 0.
- Dyck2DepthProbe: prefix whose innermost unclosed bracket was opened d chars back with
  only closed clutter since; score = p(matching closer) − p(mismatched closer),
  renormalized over the two closers; chance 0.
Depths: copy {32..4096 geometric}, parity/dyck {4, 8, 16, 32, 64, 128, 256}. samples per
depth: 6 default. W_eff rule: reuse the halfway-to-plateau rule from
`window_spectrum.WindowSpectrumDiagnostic._w_eff` (import or copy it, one source of truth).
Report per-probe curve + W_eff + ratio W_eff(copy)/W_eff(rule probes).

### RolloutDiagnostic (`rollout.py`)
For tasks with rollout_prompt (parity, dyck2): s samples (default 3) × max_tokens (default
600) at temperature 0.7, seeds {0,1,2}. Extract the generated constrained text (alphabet
chars only, as task.verify already tolerates), verify incrementally from the prompt's end
state. Report: total chars checked, violations, rate per char, median clean prefix length
(chars before first violation, per sample), and the raw generations (for audit) trimmed to
2k chars. If a sample produces < 20 constrained chars, record it as "non-compliant" and
exclude from rate (report compliance fraction — a model that won't play is a finding, not
a crash).

## Runner (`ead/runner.py`, `run_battery.py`)

- `discover_models()` -> list of ModelSpec(name, backend_type, params_b, tier):
  mlx specs hardcoded roster + present-in-HF-cache check
  (`huggingface_hub.scan_cache_dir` or path glob), ollama via `GET /api/tags`.
  Roster (params_b from name):
    mlx: Qwen2.5-Instruct-4bit at 0.5B, 1.5B, 3B, 7B, 14B (mlx-community/...)
    ollama: whatever `ollama list` returns (params from name heuristic; unknown -> None).
- Budget tiers by params_b: small (<4B): full budgets; medium (4–15B): full battery,
  depth samples 4, rollout 3×600; large (>15B): single-step n=30/tier, k ⊆ {1,4,16},
  comp n=20, skip depth (no logits via ollama anyway), rollout 2×400.
- `run_model(spec, tasks, out_dir)`: builds backend, runs all diagnostics with tier
  budgets, writes `results/<safe_name>.json` incrementally (after each diagnostic, atomic
  temp+rename), closes backend. Wrap each diagnostic in try/except: record
  {"error": traceback} and continue — one bad diagnostic must not lose a model's run.
- CLI: `run_battery.py [--models substr ...] [--tasks ...] [--out results] [--smoke]`
  --smoke: n=4, k={1,4}, depths minimal, rollout 1×100 — end-to-end in ~2 min on 0.5B.
- Results JSON schema (one file per model):

```json
{"model": "...", "backend": "mlx|ollama", "params_b": 1.5, "tier": "small",
 "config": {...actual budgets...}, "started": null,
 "single_step": {"parity": {...}, "dyck2": {...}, "kv": {...}},
 "composition": {"parity": {"k": [...], "accuracy": [...], "fidelity": 0.93, "k_half": 11}, ...},
 "effective_depth": {"copy": {...}, "parity": {...}, "dyck2": {...}} ,
 "rollout": {"parity": {...}, "dyck2": {...}},
 "errors": {}}
```
(started stays null — runner stamps wall-clock only via time.time() which IS allowed in
library code; just never in item generation.)

## report.py

Reads all results/*.json → writes FINDINGS.md (tables: single-step by model×task,
fidelity f by model×task, W_eff spectrum, rollout rates; short prose per section stating
what the numbers show, including the memorizing-vs-modeling reading: single-step pass +
rollout floor = ability capped by context, not knowledge) and figures/ (matplotlib, Agg):
fig_single_step.png (grouped bars), fig_composition.png (acc vs k per model, per task),
fig_depth_spectrum.png (W_eff copy vs rule probes), fig_rollout.png (violation rate vs
params, log-log). Colorblind-safe palette, no seaborn, 150 dpi, every axis labeled with
units. Must run cleanly when some models lack some sections (skip gracefully).

## Testing bar (every module)

- Tasks: machine round-trips (sampled valid strings verify clean); injected single illegal
  chars each add exactly 1 violation; update() raises on illegal symbol; items
  deterministic under fixed seed (same items twice); answers already normalized.
- Diagnostics: OracleBackend scores 1.0; NoisyOracleBackend(error_rate=0.3) scores ≈0.7
  (±0.1 with n=200); composition fit recovers f from synthetic curves (f=0.9, b=0.5,
  within 0.05); depth W_eff rule reproduces window_spectrum mock behavior.
- Rollout: ScriptedBackend emitting a known-violation string yields exact expected counts;
  non-compliant output handled.
- Runner: --smoke with a ScriptedBackend-backed fake spec writes valid JSON matching schema.
- No test may load a real model or hit the network. All tests < 60 s total.
