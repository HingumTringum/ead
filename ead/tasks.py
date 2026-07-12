"""Tasks: ground-truth state-update rules with text renderings.

A Task bundles a small machine (finite-state, stack, or key-value store)
with the prompt renderings the diagnostics need: single-step items (apply
the state-update rule once), composition items (fold k updates with no
intermediate output), rollout prompts (free generation under the task's
hard constraint), and a verifier that counts constraint violations in
generated text.

Item is the shared currency between tasks, backends, and diagnostics:
item generation is pure (seeded rng only, no model calls), scoring
consumes the backend. Answers are already normalized: lowercase, a single
line, single spaces.

verify(text, state) uses count-and-continue semantics: an illegal
character (or update token) counts exactly one violation and is DROPPED —
the machine state is left unchanged — so one bad character can never
cascade into further violations. Text sampled from the ground-truth
machine verifies clean, and each injected illegal character adds exactly
one violation. Only lines that are mostly alphabet characters count as
generated string content: chatty preamble lines ("Here are 200 more
characters:") are skipped even when they embed stray alphabet characters,
and scanning stops at the first non-content line after content has
started (the model has stopped playing).
"""
import string
from dataclasses import dataclass, field

# ----------------------------- shared currency ------------------------------

@dataclass
class Item:
    """One scored prompt. candidates=None means generation scoring;
    a candidate list additionally enables logit scoring."""
    prompt: str                     # full user-turn text
    answer: str                     # canonical correct answer, normalized
    candidates: list | None = None  # for logit scoring; None => generation
    meta: dict = field(default_factory=dict)

def _constrained_lines(text, alphabet):
    """Alphabet characters from text, line by line. A line counts as
    generated string content only when alphabet characters make up more
    than half of its non-whitespace characters, so prose preambles that
    embed stray alphabet characters ("Here are 200 more characters:",
    "Sure (as requested):") are never fed to the machine. Blank lines are
    skipped; leading prose is skipped; scanning stops at the first
    non-content line after content has started (the model has stopped
    playing)."""
    out, started = [], False
    for line in text.split("\n"):
        visible = [c for c in line if not c.isspace()]
        if not visible:
            continue
        chars = [c for c in visible if c in alphabet]
        if 2 * len(chars) > len(visible):
            out.extend(chars)
            started = True
        elif started:
            break
    return out

# ----------------------------- base class -----------------------------------

class Task:
    """Ground-truth state machine + prompt renderings. Subclasses set
    name and rule_class and implement the machine; item generation is
    pure given a seeded rng."""
    name = None
    rule_class = None

    def init_state(self, difficulty, rng): raise NotImplementedError
    def update(self, state, symbol): raise NotImplementedError    # pure; raises on illegal
    def random_symbol(self, state, rng): raise NotImplementedError
    def render_state(self, state): raise NotImplementedError
    def render_symbol(self, symbol): return str(symbol)
    def state_answer(self, state): return self.render_state(state)
    def single_step_item(self, difficulty, rng): raise NotImplementedError
    def composition_item(self, k, difficulty, rng): raise NotImplementedError
    def rollout_prompt(self, prefix_chars, rng): return None      # None => battery-only
    def verify(self, text, state): raise NotImplementedError
    def depth_probe(self): return None
    def chance_level(self, difficulty): raise NotImplementedError

    def _fold(self, state, symbols):
        for s in symbols:
            state = self.update(state, s)
        return state

    def _sample_symbols(self, state, k, rng):
        syms = []
        for _ in range(k):
            c = self.random_symbol(state, rng)
            state = self.update(state, c)
            syms.append(c)
        return syms, state

# ----------------------------- parity ---------------------------------------

class ParityTask(Task):
    """Finite-state rule: every maximal run of 1s has even length. State is
    the parity of the current trailing run of 1s (0=even, 1=odd). A 1 flips
    the parity; a 0 is legal only at even parity and leaves it even."""
    name = "parity"
    rule_class = "finite-state"
    RULE = ("A binary string follows a strict rule: every maximal run of "
            "consecutive 1s has even length.")
    TRACK = ("Track the parity of the length of the current trailing run of 1s. "
             "Reading a 1 flips the parity between even and odd; reading a 0 "
             "leaves it even (a 0 only ever appears when the parity is even).")

    def init_state(self, difficulty, rng):
        return rng.randrange(2)

    def update(self, state, symbol):
        if symbol == "1":
            return state ^ 1
        if symbol == "0":
            if state == 1:
                raise ValueError("0 is illegal at odd parity")
            return 0
        raise ValueError(f"illegal symbol {symbol!r}")

    def random_symbol(self, state, rng):
        return "1" if state == 1 else rng.choice("01")

    def render_state(self, state):
        return "odd" if state else "even"

    def single_step_item(self, difficulty, rng):
        # Sample the ANSWER uniformly first, then a legal (state, symbol)
        # pair producing it: forward sampling lands on "even" 3/4 of the
        # time, which would let an input-blind majority guess score far
        # above the 0.5 chance floor the fidelity fit assumes.
        if rng.randrange(2):
            state, sym = 0, "1"                       # even --1--> ODD
        else:
            state, sym = rng.choice([(0, "0"), (1, "1")])   # -> EVEN
        new = self.update(state, sym)
        run_len = difficulty if difficulty % 2 == state else difficulty + 1
        prompt = (f"{self.RULE}\n{self.TRACK}\n"
                  f"The current trailing run of 1s has length {run_len}, "
                  f"which is {self.render_state(state).upper()}.\n"
                  f"The next character is {sym}.\n"
                  f"Question: after reading this character, is the length of "
                  f"the trailing run of 1s even or odd?\n"
                  f'Answer with only one word, "even" or "odd", nothing else.')
        return Item(prompt, self.state_answer(new), ["even", "odd"],
                    {"task": self.name, "difficulty": difficulty,
                     "state": state, "symbol": sym})

    def composition_item(self, k, difficulty, rng):
        # Sample the final ANSWER uniformly, then rejection-sample a legal
        # (start state, symbol string) pair reaching it, so both classes
        # appear at exactly the 0.5 chance floor the fidelity fit assumes
        # (forward sampling converges to P(even) = 2/3).
        target = rng.randrange(2)
        while True:
            state0 = self.init_state(difficulty, rng)
            syms, final = self._sample_symbols(state0, k, rng)
            if final == target:
                break
        prompt = (f"{self.RULE}\n{self.TRACK}\n"
                  f"The parity starts {self.render_state(state0).upper()}.\n"
                  f"Process these characters in order: {''.join(syms)}\n"
                  f"Question: after processing all the characters, is the "
                  f"length of the trailing run of 1s even or odd?\n"
                  f'Answer with only the final parity, one word, "even" or '
                  f'"odd", nothing else.')
        return Item(prompt, self.state_answer(final), ["even", "odd"],
                    {"task": self.name, "difficulty": difficulty, "k": k,
                     "state": state0, "symbols": syms})

    def rollout_prompt(self, prefix_chars, rng):
        syms, state = self._sample_symbols(0, prefix_chars, rng)
        prompt = (f"{self.RULE}\n"
                  f"Here is a valid prefix:\n{''.join(syms)}\n"
                  f"Continue this string for 200 more characters so that the "
                  f"full string still follows the rule. Output only 0s and 1s "
                  f"on a single line, nothing else.")
        return prompt, state

    def verify(self, text, state):
        parity, viol, checked = state, 0, 0
        for c in _constrained_lines(text, "01"):
            checked += 1
            if c == "1":
                parity ^= 1
            elif parity == 1:
                viol += 1           # illegal 0: count once, reset the run
                parity = 0          # (no cascade on a following run of 0s)
        return viol, checked, parity

    def chance_level(self, difficulty):
        return 0.5

    def depth_probe(self):
        try:
            from ead.diagnostics.effective_depth import ParityDepthProbe
        except ImportError:
            return None
        return ParityDepthProbe()

# ----------------------------- dyck-2 ---------------------------------------

class Dyck2Task(Task):
    """Stack rule: brackets over ()[]  where every closing bracket must match
    the most recently opened, still-open bracket. State is the open-bracket
    stack, bottom to top; difficulty = stack depth."""
    name = "dyck2"
    rule_class = "stack"
    OPENS = "(["
    CLOSER = {"(": ")", "[": "]"}
    OPENER = {")": "(", "]": "["}
    RULE = ("A string of brackets uses only ( ) [ ]. Every closing bracket "
            "must match the most recently opened bracket that has not yet "
            "been closed: ) closes ( and ] closes [.")
    TRACK = ("Track the stack of currently open brackets. An opening bracket "
             "is pushed onto the top of the stack; a closing bracket removes "
             "the top of the stack.")
    FORMAT = ('Answer with only the new stack from bottom to top, '
              'space-separated, or the single word "empty", nothing else.')

    def init_state(self, difficulty, rng):
        return tuple(rng.choice(self.OPENS) for _ in range(difficulty))

    def update(self, state, symbol):
        if symbol in self.OPENS:
            return state + (symbol,)
        if symbol in self.OPENER:
            if not state:
                raise ValueError(f"{symbol!r} closes an empty stack")
            if state[-1] != self.OPENER[symbol]:
                raise ValueError(f"{symbol!r} does not match top {state[-1]!r}")
            return state[:-1]
        raise ValueError(f"illegal symbol {symbol!r}")

    def random_symbol(self, state, rng):
        opts = list(self.OPENS) + ([self.CLOSER[state[-1]]] if state else [])
        return rng.choice(opts)

    def render_state(self, state):
        return " ".join(state) if state else "empty"

    def single_step_item(self, difficulty, rng):
        state = self.init_state(difficulty, rng)
        sym = self.random_symbol(state, rng)
        new = self.update(state, sym)
        prompt = (f"{self.RULE}\n{self.TRACK}\n"
                  f"Stack from bottom to top: {self.render_state(state)}\n"
                  f"Next character: {sym}\n"
                  f"Question: after processing this character, what is the "
                  f"stack from bottom to top?\n{self.FORMAT}")
        return Item(prompt, self.state_answer(new), None,
                    {"task": self.name, "difficulty": difficulty,
                     "state": state, "symbol": sym, "strip_spaces": True})

    @staticmethod
    def _common_len(a, b):
        """Length of the longest common prefix of two stacks."""
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        return n

    def _steps_between(self, state, target):
        """Minimum legal symbols from one stack to another: pop down to the
        common prefix, then push the rest of the target."""
        c = self._common_len(state, target)
        return (len(state) - c) + (len(target) - c)

    def _steered_symbols(self, state, target, k, cap, rng):
        """k legal symbols from `state` ending exactly at `target`, keeping
        intermediate depth <= cap. Requires _steps_between(state, target)
        <= k with the same parity (every symbol changes depth by 1). At
        each step a symbol is chosen uniformly among those that keep the
        target reachable in the remaining steps."""
        syms = []
        for i in range(k):
            left = k - i - 1                # steps remaining after this one
            opts = []
            for sym in (list(self.OPENS)
                        + ([self.CLOSER[state[-1]]] if state else [])):
                new = self.update(state, sym)
                if len(new) > cap:
                    continue
                need = self._steps_between(new, target)
                if need <= left and (left - need) % 2 == 0:
                    opts.append(sym)
            c = rng.choice(opts)
            state = self.update(state, c)
            syms.append(c)
        return syms, state

    def composition_item(self, k, difficulty, rng):
        # The ANSWER is drawn uniformly over the full candidate space (all
        # 2**(difficulty+1) - 1 stacks of depth 0..difficulty) and a legal
        # k-symbol path is steered to it, so any input-blind guessing
        # strategy scores exactly chance_level(difficulty) — the floor the
        # fidelity fit assumes. (Forward sampling with an end-drain
        # collapsed the answers to {empty, (, [} with "empty" at ~2/3.)
        bits = bin(rng.randrange(2 ** (difficulty + 1) - 1) + 1)[3:]
        target = tuple(self.OPENS[int(b)] for b in bits)
        t = len(target)
        d0 = rng.choice([d for d in range(difficulty + 1)
                         if abs(d - t) <= k and (d + t + k) % 2 == 0])
        c = rng.randint(max(0, (d0 + t - k + 1) // 2), min(d0, t))
        state0 = target[:c] + tuple(rng.choice(self.OPENS)
                                    for _ in range(d0 - c))
        syms, final = self._steered_symbols(state0, target, k,
                                            difficulty + 2, rng)
        prompt = (f"{self.RULE}\n{self.TRACK}\n"
                  f"Stack from bottom to top: {self.render_state(state0)}\n"
                  f"Process these characters in order: {''.join(syms)}\n"
                  f"Question: after processing all the characters, what is "
                  f"the stack from bottom to top?\n"
                  f"{self.FORMAT.replace('the new stack', 'the final stack')}")
        return Item(prompt, self.state_answer(final), None,
                    {"task": self.name, "difficulty": difficulty, "k": k,
                     "state": state0, "symbols": syms, "strip_spaces": True})

    def rollout_prompt(self, prefix_chars, rng):
        state = ()
        syms, state = self._rollout_symbols(state, prefix_chars, rng)
        while len(state) < 2:       # guarantee some open depth at the cut
            c = rng.choice(self.OPENS)
            state = self.update(state, c)
            syms.append(c)
        prompt = (f"{self.RULE}\n"
                  f"Here is a valid prefix (some brackets are still open):\n"
                  f"{''.join(syms)}\n"
                  f"Continue this string for 200 more characters, keeping it "
                  f"valid at every point; it does not need to end fully "
                  f"balanced. Output only the characters ( ) [ ] on a single "
                  f"line, nothing else.")
        return prompt, state

    def _rollout_symbols(self, state, n, rng, cap=8):
        syms = []
        for _ in range(n):
            opts = (list(self.OPENS) if len(state) < cap else []) + \
                   ([self.CLOSER[state[-1]]] if state else [])
            c = rng.choice(opts)
            state = self.update(state, c)
            syms.append(c)
        return syms, state

    def verify(self, text, state):
        stack, viol, checked = list(state), 0, 0
        for c in _constrained_lines(text, "()[]"):
            checked += 1
            if c in self.OPENS:
                stack.append(c)
            elif stack and stack[-1] == self.OPENER[c]:
                stack.pop()
            else:
                viol += 1           # bad close, dropped: stack unchanged
        return viol, checked, tuple(stack)

    def chance_level(self, difficulty):
        # answer space: stacks over 2 bracket types up to the given depth;
        # composition_item draws its answer UNIFORMLY over this space, so
        # this floor is exact for any input-blind strategy.
        return 1.0 / (2 ** (difficulty + 1) - 1)

    def depth_probe(self):
        try:
            from ead.diagnostics.effective_depth import Dyck2DepthProbe
        except ImportError:
            return None
        return Dyck2DepthProbe()

# ----------------------------- key-value ------------------------------------

class KVTask(Task):
    """Key-value rule: a store of single-letter keys with small integer
    values; each update "set k=v" replaces the value of an existing key.
    difficulty = number of keys. Battery-only: no rollout, no depth probe."""
    name = "kv"
    rule_class = "key-value"
    TRACK = ('Track the values of a set of variables. Each update "set k=v" '
             "assigns the value v to the variable k, replacing its previous "
             "value.")

    def init_state(self, difficulty, rng):
        keys = rng.sample(string.ascii_lowercase, difficulty)
        return {k: rng.randrange(10) for k in keys}

    def update(self, state, symbol):
        key, eq, val = str(symbol).partition("=")
        if not eq or key not in state or not val.isdigit():
            raise ValueError(f"illegal update {symbol!r}")
        new = dict(state)
        new[key] = int(val)
        return new

    def random_symbol(self, state, rng):
        return f"{rng.choice(sorted(state))}={rng.randrange(10)}"

    def render_state(self, state):
        return ", ".join(f"{k}={v}" for k, v in state.items())

    def render_symbol(self, symbol):
        return f"set {symbol}"

    def single_step_item(self, difficulty, rng):
        state = self.init_state(difficulty, rng)
        sym = self.random_symbol(state, rng)
        new = self.update(state, sym)
        key = sym.partition("=")[0]
        prompt = (f"{self.TRACK}\n"
                  f"Current values: {self.render_state(state)}\n"
                  f"Update: {self.render_symbol(sym)}\n"
                  f"Answer with only the value of {key} after the update, "
                  f"a single number, nothing else.")
        return Item(prompt, str(new[key]), [str(i) for i in range(10)],
                    {"task": self.name, "difficulty": difficulty,
                     "state": state, "symbol": sym})

    def composition_item(self, k, difficulty, rng):
        state0 = self.init_state(difficulty, rng)
        syms, _ = self._sample_symbols(state0, k, rng)
        if k >= 2:                  # force a shadowed key and query it
            target = rng.choice(sorted(state0))
            for i in sorted(rng.sample(range(k), 2)):
                syms[i] = f"{target}={rng.randrange(10)}"
        else:
            target = syms[0].partition("=")[0]
        final = self._fold(state0, syms)
        updates = ", ".join(self.render_symbol(s) for s in syms)
        prompt = (f"{self.TRACK}\n"
                  f"Initial values: {self.render_state(state0)}\n"
                  f"Apply these updates in order: {updates}\n"
                  f"Answer with only the final value of {target}, "
                  f"a single number, nothing else.")
        return Item(prompt, str(final[target]), [str(i) for i in range(10)],
                    {"task": self.name, "difficulty": difficulty, "k": k,
                     "state": state0, "symbols": syms, "query": target})

    def verify(self, text, state):
        """Scan k=v update tokens; an update naming an unknown key or a
        non-integer value counts one violation and is dropped. checked
        counts update tokens, not characters."""
        st, viol, checked = dict(state), 0, 0
        for line in text.split("\n"):
            if not line.strip():
                continue
            toks = [t.strip(",.;") for t in line.replace(",", " ").split()
                    if "=" in t]
            if not toks:
                break
            for t in toks:
                checked += 1
                try:
                    st = self.update(st, t)
                except ValueError:
                    viol += 1       # bad update, dropped: store unchanged
        return viol, checked, st

    def chance_level(self, difficulty):
        return 0.1                  # values are single digits
