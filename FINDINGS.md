# Function battery — findings

Generated 2026-07-11 23:02 from 5 model result file(s).

| model | backend | params (B) | tier |
|---|---|---|---|
| mlx-community/Qwen2.5-0.5B-Instruct-4bit | mlx | 0.5 | small |
| radenadri/Qwen3.5-0.8B-Claude-4.6-Opus-Reasoning-Distilled-GGUF:latest | ollama | 0.8 | small |
| mlx-community/Qwen2.5-1.5B-Instruct-4bit | mlx | 1.5 | small |
| mlx-community/Qwen2.5-3B-Instruct-4bit | mlx | 3.0 | small |
| mlx-community/Qwen2.5-7B-Instruct-4bit | mlx | 7.0 | medium |

## Single-step execution

Accuracy applying the task's state-update rule once, state given explicitly (exact match, temperature 0). This measures whether the update function exists in the model at all.

| model | parity | dyck2 | kv |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct-4bit | 0.52 | 0.00 | 0.77 |
| Qwen3.5-0.8B-Claude-4.6-Opus-Reasoning-Distilled-GGUF:latest | 0.00 | — | — |
| Qwen2.5-1.5B-Instruct-4bit | 0.52 | 0.07 | 0.72 |
| Qwen2.5-3B-Instruct-4bit | 0.75 | 0.12 | 0.89 |
| Qwen2.5-7B-Instruct-4bit | 0.75 | 0.45 | 1.00 |

![single-step accuracy](figures/fig_single_step.png)

## Composition fidelity

Accuracy after k folded updates with no intermediate output, modeled as c·f^k + chance floor. f is the per-step fidelity; k_half is the number of steps until accuracy falls halfway to chance.

| model | parity | dyck2 | kv |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct-4bit | f=0.00, k½=0.0 | f=0.00, k½=0.0 | f=0.11, k½=0.3 |
| Qwen3.5-0.8B-Claude-4.6-Opus-Reasoning-Distilled-GGUF:latest | — | — | — |
| Qwen2.5-1.5B-Instruct-4bit | f=0.00, k½=0.0 | f=0.00, k½=0.0 | f=0.95, k½=12.3 |
| Qwen2.5-3B-Instruct-4bit | f=0.33, k½=0.6 | f=0.08, k½=0.3 | f=0.93, k½=9.9 |
| Qwen2.5-7B-Instruct-4bit | f=0.41, k½=0.8 | f=0.53, k½=1.1 | f=0.97, k½=20.3 |

![accuracy vs composition length](figures/fig_composition.png)

## Effective depth

Largest lookback distance d (tokens) at which the next-token distribution still tracks the state implied by the last d symbols (logit read). The copy probe is the retrieval control; the gap between copy and the rule probes is context that participates in retrieval but not in state updates.

| model | copy (control) | parity | dyck2 | copy/rule ratio |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct-4bit | 0 | 0 | 0 | — |
| Qwen3.5-0.8B-Claude-4.6-Opus-Reasoning-Distilled-GGUF:latest | — | — | — | — |
| Qwen2.5-1.5B-Instruct-4bit | 4096 | 0 | 0 | — |
| Qwen2.5-3B-Instruct-4bit | 4096 | 0 | 0 | — |
| Qwen2.5-7B-Instruct-4bit | 4096 | 0 | 16 | 256.0x |

![effective depth spectrum](figures/fig_depth_spectrum.png)

## Rollout violation rate

Free generation at temperature 0.7 under the task's hard constraint: violations per generated character, median clean run before the first violation, and the fraction of samples that produced enough constrained text to score (compliance). rep is a degeneracy check (1 − distinct/total 4-grams, worst sample): a low violation rate with rep near 1 is a legal-but-degenerate loop such as '()()()…', which tracks no state — read those rates as vacuous, not skilled.

| model | parity | dyck2 |
|---|---|---|
| Qwen2.5-0.5B-Instruct-4bit | 0.0367/char, clean=6, compl=1.00, rep=0.98 | 0.9068/char, clean=67, compl=0.67, rep=0.97 |
| Qwen3.5-0.8B-Claude-4.6-Opus-Reasoning-Distilled-GGUF:latest | — | — |
| Qwen2.5-1.5B-Instruct-4bit | 0.0101/char, clean=1, compl=1.00, rep=0.98 | 0.0000/char, clean=1207, compl=1.00, rep=0.97 |
| Qwen2.5-3B-Instruct-4bit | 0.0047/char, clean=4, compl=1.00, rep=0.98 | 0.0174/char, clean=49, compl=1.00, rep=0.71 |
| Qwen2.5-7B-Instruct-4bit | 0.0072/char, clean=600, compl=1.00, rep=0.98 | 0.0106/char, clean=187, compl=1.00, rep=0.96 |

![rollout violation rate vs parameters](figures/fig_rollout.png)

## Reading

- **Memorizing vs modeling.** A model that passes single-step but keeps a nonzero rollout violation floor knows the rule yet cannot carry its state across generation: the ability is capped by context, not by knowledge. No model in this run sits cleanly in that regime.
- **Composition fidelity** turns the accuracy-vs-k curve into a per-step fidelity f: how much of the function survives each fold. f close to 1 with a small effective depth means the bottleneck is reach, not the update itself.
- **Effective depth** separates retrieval reach from computational reach: a large copy/rule ratio means most of the advertised context window serves lookup, not state tracking.
