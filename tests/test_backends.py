"""Tests for ead/backends.py: normalize_answer edge cases, scripted/oracle
backends, and Ollama request construction against a stubbed urlopen. No real
model loads, no network."""
import json
import random
import urllib.request
from dataclasses import dataclass, field

import numpy as np
import pytest

from ead.backends import (Backend, MLXBackend, NoisyOracleBackend,
                          OllamaBackend, OracleBackend, ScriptedBackend,
                          normalize_answer)


# ----------------------------- normalize_answer -----------------------------

def test_normalize_plain():
    assert normalize_answer("even") == "even"
    assert normalize_answer("  odd \n") == "odd"

def test_normalize_think_block():
    assert normalize_answer("<think>run is odd\nso flip</think>\nodd") == "odd"
    assert normalize_answer("<think>a</think><think>b</think>even") == "even"

def test_normalize_unclosed_trailing_think():
    assert normalize_answer("even\n<think>and now I keep ramb") == "even"
    assert normalize_answer("<think>never closes anything") == ""

def test_normalize_first_nonempty_line():
    assert normalize_answer("\n\n  ( [\nexplanation follows") == "( ["
    assert normalize_answer("42\n43\n44") == "42"

def test_normalize_quotes_and_backticks():
    assert normalize_answer('"even"') == "even"
    assert normalize_answer("`42`") == "42"
    assert normalize_answer("'`odd`'") == "odd"

def test_normalize_space_collapse():
    assert normalize_answer("( [   (") == "( [ ("
    assert normalize_answer("x =  3") == "x = 3"

def test_normalize_empty():
    assert normalize_answer("") == ""
    assert normalize_answer("  \n\t\n") == ""
    assert normalize_answer("<think>all thinking</think>") == ""


# --------------------------------- base -------------------------------------

def test_base_backend_contract():
    b = Backend()
    with pytest.raises(NotImplementedError):
        b.generate("p")
    with pytest.raises(NotImplementedError):
        b.next_token_probs("p", ["a", "b"])
    assert b.count_tokens("abcdefgh") >= 1
    b.close()                                       # no-op, must not raise

def test_mlx_backend_class_flags():
    # class-level contract only — instantiation would load a model
    assert MLXBackend.supports_logits is True


# ------------------------------ scripted/oracle ------------------------------

@dataclass
class _Item:
    prompt: str
    answer: str
    candidates: list | None = None
    meta: dict = field(default_factory=dict)


def test_scripted_backend():
    b = ScriptedBackend(lambda p: p.upper())
    assert b.generate("abc") == "ABC"
    assert b.supports_logits is False
    assert b.count_tokens("abcd") == 4
    with pytest.raises(NotImplementedError):
        b.next_token_probs("abc", ["A", "B"])

def test_oracle_backend():
    items = [_Item("p1", "even", ["even", "odd"]), _Item("p2", "7")]
    b = OracleBackend(items)
    assert b.generate("p1") == "even"
    assert b.generate("p2") == "7"
    probs = b.next_token_probs("p1", ["even", "odd"])
    assert np.allclose(probs, [1.0, 0.0])
    # answer absent from candidates -> uniform
    assert np.allclose(b.next_token_probs("p2", ["a", "b"]), [0.5, 0.5])
    with pytest.raises(KeyError):
        b.generate("unknown prompt")

def test_noisy_oracle_error_rate():
    n = 500
    items = [_Item(f"p{i}", "even", ["even", "odd"]) for i in range(n)]
    b = NoisyOracleBackend(items, error_rate=0.3, rng=random.Random(1))
    outs = [b.generate(it.prompt) for it in items]
    wrong = sum(o != "even" for o in outs)
    assert abs(wrong / n - 0.3) < 0.06
    assert all(o in ("even", "odd") for o in outs)   # wrong answers plausible

def test_noisy_oracle_wrong_forms():
    b = NoisyOracleBackend([_Item("pi", "7"), _Item("pt", "abc")],
                           error_rate=1.0, rng=random.Random(0))
    w = b.generate("pi")
    assert w != "7" and int(w) != 7                  # perturbed integer
    w = b.generate("pt")
    assert normalize_answer(w) != "abc"              # marked text stays wrong

def test_noisy_oracle_deterministic():
    items = [_Item(f"p{i}", "even", ["even", "odd"]) for i in range(50)]
    a = [NoisyOracleBackend(items, 0.4, random.Random(7)).generate(it.prompt)
         for it in items]
    c = [NoisyOracleBackend(items, 0.4, random.Random(7)).generate(it.prompt)
         for it in items]
    assert a == c

def test_noisy_oracle_probs():
    items = [_Item("p", "even", ["even", "odd"])]
    b = NoisyOracleBackend(items, error_rate=0.3)
    probs = b.next_token_probs("p", ["even", "odd"])
    assert np.allclose(probs, [0.7, 0.3])
    assert np.allclose(b.next_token_probs("??", ["a", "b"]), [0.5, 0.5])


# --------------------------------- ollama -----------------------------------

class _Resp:
    def __init__(self, body):
        self._b = json.dumps(body).encode()
    def read(self):
        return self._b
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False


def test_ollama_payload_and_thinking_discard(monkeypatch):
    seen = {}
    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        seen["timeout"] = timeout
        seen["payload"] = json.loads(req.data.decode())
        seen["content_type"] = req.get_header("Content-type")
        return _Resp({"message": {"role": "assistant",
                                  "thinking": "secret chain of thought",
                                  "content": "odd"}})
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    b = OllamaBackend("qwen2.5:3b", host="http://localhost:11434/")
    out = b.generate("What parity?", max_tokens=32, temperature=0.7, seed=3)
    assert out == "odd"                              # thinking field discarded
    assert seen["url"] == "http://localhost:11434/api/chat"
    assert seen["timeout"] == 600
    assert seen["content_type"] == "application/json"
    p = seen["payload"]
    assert p["model"] == "qwen2.5:3b"
    assert p["stream"] is False
    assert p["messages"] == [{"role": "user", "content": "What parity?"}]
    assert p["options"] == {"temperature": 0.7, "seed": 3, "num_predict": 32}

def test_ollama_no_logits_and_missing_content(monkeypatch):
    b = OllamaBackend("m")
    assert b.supports_logits is False
    with pytest.raises(NotImplementedError):
        b.next_token_probs("p", ["a"])
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: _Resp({"done": True}))
    assert b.generate("p") == ""                     # malformed reply -> ""
