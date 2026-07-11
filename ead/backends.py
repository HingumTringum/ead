"""Model backends for the function battery. A Backend adapts one chat model
(local mlx, ollama HTTP, or a scripted stand-in for tests) to two calls:

    generate(prompt, max_tokens, temperature, seed) -> str    completion text
    next_token_probs(prompt, candidates) -> np.ndarray        probabilities over
        the candidates' first tokens, renormalized; only where supports_logits.

Plus count_tokens(s) for budget bookkeeping and close() to free model memory.
Scoring everywhere is exact string match after normalize_answer(), which turns
raw chat output (think blocks, quotes, trailing chatter) into a canonical
one-line answer."""
import gc
import json
import random
import re
import numpy as np

# --------------------------- answer normalization ---------------------------

_THINK_CLOSED = re.compile(r"<think>.*?</think>", re.DOTALL)
_THINK_OPEN = re.compile(r"<think>.*\Z", re.DOTALL)


def normalize_answer(text):
    """Canonical answer form of raw model output: drop <think>...</think>
    blocks (including an unclosed trailing one), take the first non-empty
    line, strip whitespace and surrounding quotes/backticks, collapse runs
    of spaces to one. Returns "" if nothing remains."""
    t = _THINK_CLOSED.sub("", text)
    t = _THINK_OPEN.sub("", t)
    line = next((l.strip() for l in t.splitlines() if l.strip()), "")
    line = line.strip("\"'`")
    return re.sub(r"\s+", " ", line).strip()


# --------------------------------- base -------------------------------------

class Backend:
    """One chat model behind a generate/logit-read interface."""
    name = "backend"
    supports_logits = False

    def generate(self, prompt, max_tokens=64, temperature=0.0, seed=0):
        raise NotImplementedError

    def next_token_probs(self, prompt, candidates):
        raise NotImplementedError(f"{self.name}: no logit access")

    def count_tokens(self, s):
        return max(1, len(s) // 4)          # rough chars-per-token heuristic

    def close(self):
        pass


# ---------------------------------- mlx -------------------------------------

class MLXBackend(Backend):
    """Local mlx-lm chat model. Prompts go through the model's own chat
    template with add_generation_prompt; next_token_probs renormalizes the
    next-token distribution over the candidates' first tokens (the pattern
    from diagnostics/window_spectrum.MLXChatBackend)."""
    supports_logits = True

    def __init__(self, model_name):
        from mlx_lm import load           # lazy: module imports without mlx
        self.name = model_name
        self.model, self.tok = load(model_name)

    def _chat(self, prompt):
        msgs = [{"role": "user", "content": prompt}]
        return self.tok.apply_chat_template(msgs, add_generation_prompt=True,
                                            tokenize=False)

    def generate(self, prompt, max_tokens=64, temperature=0.0, seed=0):
        import mlx.core as mx
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler
        mx.random.seed(seed)
        return generate(self.model, self.tok, prompt=self._chat(prompt),
                        max_tokens=max_tokens,
                        sampler=make_sampler(temp=temperature), verbose=False)

    def next_token_probs(self, prompt, candidates):
        import mlx.core as mx
        ids = self.tok.encode(self._chat(prompt))
        logits = self.model(mx.array(ids)[None])[0, -1]
        logp = logits - mx.logsumexp(logits)
        cand_ids = [self.tok.encode(c)[0] for c in candidates]
        p = np.array([float(mx.exp(logp[i])) for i in cand_ids])
        s = p.sum()
        return p / s if s > 0 else np.full(len(p), 1.0 / len(p))

    def count_tokens(self, s):
        return len(self.tok.encode(s))

    def close(self):
        self.model = self.tok = None
        gc.collect()


# --------------------------------- ollama -----------------------------------

class OllamaBackend(Backend):
    """Ollama chat model over the local HTTP API (POST /api/chat, stream off).
    Generation only — no logit access. Any structured `message.thinking`
    field is discarded; inline <think> blocks are left to normalize_answer."""
    supports_logits = False

    def __init__(self, model_name, host="http://localhost:11434", timeout=600):
        self.name = model_name
        self.host = host.rstrip("/")
        self.timeout = timeout

    def generate(self, prompt, max_tokens=64, temperature=0.0, seed=0):
        import urllib.request               # lazy: no module-level network deps
        payload = {"model": self.name,
                   "messages": [{"role": "user", "content": prompt}],
                   "stream": False,
                   "options": {"temperature": temperature, "seed": seed,
                               "num_predict": max_tokens}}
        req = urllib.request.Request(self.host + "/api/chat",
                                     data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body.get("message", {}).get("content", "")


# ------------------------------ test backends -------------------------------

class ScriptedBackend(Backend):
    """Deterministic test backend: generate(prompt) returns fn(prompt).
    count_tokens counts characters (stable, tokenizer-free)."""
    supports_logits = False

    def __init__(self, fn, name="scripted"):
        self.fn, self.name = fn, name

    def generate(self, prompt, max_tokens=64, temperature=0.0, seed=0):
        return self.fn(prompt)

    def count_tokens(self, s):
        return len(s)


class OracleBackend(ScriptedBackend):
    """Perfect model over a fixed item set: maps each item's prompt to its
    canonical answer. next_token_probs puts all mass on the correct
    candidate (uniform if the answer is not among the candidates)."""
    supports_logits = True

    def __init__(self, items, name="oracle"):
        self._answers = {it.prompt: it.answer for it in items}
        super().__init__(self._answers.__getitem__, name)

    def next_token_probs(self, prompt, candidates):
        ans = self._answers.get(prompt)
        if ans not in candidates:
            return np.full(len(candidates), 1.0 / len(candidates))
        p = np.zeros(len(candidates))
        p[candidates.index(ans)] = 1.0
        return p


class NoisyOracleBackend(Backend):
    """Oracle that answers wrongly with fixed probability, for scoring-math
    tests. A wrong answer is plausible: a different candidate when the item
    has candidates, a perturbed integer when the answer parses as one, else
    the answer with a marker suffix — never normalizing back to correct."""
    supports_logits = True
    name = "noisy-oracle"

    def __init__(self, items, error_rate, rng=None):
        self._items = {it.prompt: it for it in items}
        self.error_rate = error_rate
        self.rng = rng if rng is not None else random.Random(0)

    def _wrong(self, item):
        cands = getattr(item, "candidates", None)
        alts = [c for c in cands if c != item.answer] if cands else []
        if alts:
            return self.rng.choice(alts)
        try:
            return str(int(item.answer) + self.rng.choice([-2, -1, 1, 2]))
        except ValueError:
            return item.answer + " WRONG"

    def generate(self, prompt, max_tokens=64, temperature=0.0, seed=0):
        item = self._items[prompt]
        if self.rng.random() < self.error_rate:
            return self._wrong(item)
        return item.answer

    def next_token_probs(self, prompt, candidates):
        item = self._items.get(prompt)
        if item is None or item.answer not in candidates:
            return np.full(len(candidates), 1.0 / len(candidates))
        e, m = self.error_rate, len(candidates)
        p = np.full(m, e / (m - 1) if m > 1 else 0.0)
        p[candidates.index(item.answer)] = 1.0 - e
        return p / p.sum()

    def count_tokens(self, s):
        return len(s)
