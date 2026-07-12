"""Tests for ead/tasks.py: machine round-trips, injected-violation counting,
illegal-symbol errors, item determinism, answer normalization. No models,
no network; all rngs seeded."""
import random

import pytest

from ead.tasks import Item, ParityTask, Dyck2Task, KVTask

PARITY, DYCK, KV = ParityTask(), Dyck2Task(), KVTask()
ALL = [PARITY, DYCK, KV]
DIFF = {"parity": 2, "dyck2": 3, "kv": 4}

def sample_text(task, state, n, rng):
    syms, end = [], state
    for _ in range(n):
        c = task.random_symbol(end, rng)
        end = task.update(end, c)
        syms.append(c)
    sep = " " if task.name == "kv" else ""
    return sep.join(syms), syms, end

# ----------------------------- round trips ----------------------------------

@pytest.mark.parametrize("task", ALL, ids=lambda t: t.name)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_verify_round_trip_clean(task, seed):
    rng = random.Random(seed)
    state = task.init_state(DIFF[task.name], rng)
    text, syms, end = sample_text(task, state, 100, rng)
    viol, checked, out = task.verify(text, state)
    assert viol == 0
    assert checked == len(syms)
    assert out == end

def parity_injections(syms, state0):
    """(position, char) injections illegal for the parity machine."""
    out, s = [], state0
    for i, c in enumerate(syms):
        if s == 1:
            out.append((i, "0"))            # 0 at odd parity
        s = PARITY.update(s, c)
    if s == 1:
        out.append((len(syms), "0"))
    return out

def dyck_injections(syms, state0):
    """(position, char) injections illegal for the stack machine."""
    out, s = [], state0
    for i in range(len(syms) + 1):
        if not s:
            out += [(i, ")"), (i, "]")]     # close on empty stack
        else:
            out.append((i, "]" if s[-1] == "(" else ")"))  # mismatched close
        if i < len(syms):
            s = DYCK.update(s, syms[i])
    return out

@pytest.mark.parametrize("task,inject", [(PARITY, parity_injections),
                                         (DYCK, dyck_injections)],
                         ids=["parity", "dyck2"])
def test_injected_illegal_char_adds_exactly_one(task, inject):
    rng = random.Random(5)
    state = task.init_state(DIFF[task.name], rng)
    text, syms, end = sample_text(task, state, 80, rng)
    cases = inject(syms, state)
    assert cases, "sampled string admits no injection sites"
    for pos, bad in cases:
        # Truncate at the injection: the bad char itself must cost exactly 1.
        # (The suffix is not re-checked — parity recovers by count-and-reset,
        # which re-phases the run, so ORIGINAL suffix chars may disagree with
        # the reset state; that is recovery, not a scoring error. The
        # no-cascade property lives in test_audit_regressions.)
        corrupted = text[:pos] + bad
        viol, checked, out = task.verify(corrupted, state)
        assert viol == 1, (pos, bad)
        assert checked == pos + 1

def test_kv_injected_illegal_token_adds_exactly_one():
    rng = random.Random(5)
    state = KV.init_state(4, rng)
    text, syms, end = sample_text(KV, state, 30, rng)
    for bad in ["zz=5", "q=", "a=x9"]:       # unknown key / no value / non-int
        for pos in [0, 10, 30]:
            toks = list(syms)
            toks.insert(pos, bad)
            viol, checked, out = KV.verify(" ".join(toks), state)
            assert viol == 1, (bad, pos)
            assert checked == len(syms) + 1
            assert out == end

def test_multiple_injections_count_independently():
    rng = random.Random(9)
    text, syms, end = sample_text(DYCK, (), 60, rng)
    cases = dyck_injections(syms, ())[:3]
    corrupted = text
    for pos, bad in sorted(cases, reverse=True):
        corrupted = corrupted[:pos] + bad + corrupted[pos:]
    viol, checked, out = DYCK.verify(corrupted, ())
    assert viol == len(cases)
    assert out == end

# ----------------------------- answer-class balance -------------------------
# Regression: forward-sampled items were class-imbalanced (parity: "even" at
# 3/4 single-step and ~2/3 composed; dyck2: answers collapsed to {empty, (, [}
# with "empty" at ~2/3), so an input-blind majority guess scored far above the
# chance floor chance_level() feeds to the fidelity fit.

def test_parity_single_step_answers_balanced():
    rng = random.Random(0)
    n = 2000
    evens = sum(PARITY.single_step_item(1, rng).answer == "even"
                for _ in range(n))
    assert abs(evens / n - 0.5) < 0.05      # majority guess scores ~chance

def test_parity_composition_answers_balanced_at_every_k():
    for k in (1, 2, 4, 8, 16, 32):
        rng = random.Random(k)
        n = 600
        evens = sum(PARITY.composition_item(k, 1, rng).answer == "even"
                    for _ in range(n))
        assert abs(evens / n - 0.5) < 0.07, k

def test_dyck_composition_answers_uniform_over_candidate_space():
    from collections import Counter
    difficulty = 2                           # the battery's dyck2 difficulty
    space = 2 ** (difficulty + 1) - 1        # 7 stacks: chance_level = 1/7
    for k in (1, 2, 8, 32):
        rng = random.Random(k)
        n = 700
        counts = Counter(DYCK.composition_item(k, difficulty, rng).answer
                         for _ in range(n))
        assert len(counts) == space, k       # no answer collapse
        assert max(counts.values()) / n < 1 / space + 0.05, k
        assert min(counts.values()) / n > 1 / space - 0.05, k

# ----------------------------- verify scanning ------------------------------

def test_verify_ignores_noise_and_stops_at_offrule_line():
    viol, checked, out = PARITY.verify("\n 0 11 0\nno digits here\n0110", 0)
    assert (viol, checked, out) == (0, 4, 0)
    viol, checked, out = DYCK.verify("( [ ] )\ndone.\n((", ())
    assert (viol, checked, out) == (0, 4, ())
    viol, checked, out = KV.verify("set a=3, set b=4\nall done\na=9",
                                   {"a": 0, "b": 0})
    assert (viol, checked, out) == (0, 2, {"a": 3, "b": 4})

def test_verify_skips_prose_preamble_with_embedded_alphabet_chars():
    """Regression: digits/brackets inside chatty preamble lines ("Here are
    200 more characters:") were fed to the machines, charging violations to
    rollouts that continued the string perfectly."""
    # legal parity continuation from odd state: preamble digits must not count
    assert PARITY.verify("Here are 200 more characters:\n1001100", 1) == (0, 7, 0)
    assert PARITY.verify("Here are 100 more characters following the rule:"
                         "\n0110110", 0) == (0, 7, 0)
    # prose brackets must not count either (nor corrupt the stack)
    assert DYCK.verify("Sure (as requested):\n()[]", ("[",)) == (0, 4, ("[",))
    assert DYCK.verify("Sure (here you go:\n[]()", ()) == (0, 4, ())

def test_verify_counts_real_violations_after_prose_preamble():
    # the '0' at odd parity is a genuine violation and must still be charged;
    # count-and-reset makes the following '1' open a fresh (odd) run
    assert PARITY.verify("Here are 200 more characters:\n01", 1) == (1, 2, 1)
    assert DYCK.verify("Sure (as requested):\n)]", ("[",)) == (1, 2, ())

def test_verify_empty_and_noncompliant_text():
    for task, state in [(PARITY, 0), (DYCK, ()), (KV, {"a": 1})]:
        assert task.verify("", state) == (0, 0, state)
        assert task.verify("I cannot continue this string.", state) == \
            (0, 0, state)

# ----------------------------- update legality ------------------------------

def test_update_raises_on_illegal_symbol():
    with pytest.raises(ValueError):
        PARITY.update(1, "0")                # 0 at odd parity
    with pytest.raises(ValueError):
        PARITY.update(0, "2")
    assert PARITY.update(0, "1") == 1 and PARITY.update(1, "1") == 0

    with pytest.raises(ValueError):
        DYCK.update((), ")")                 # close on empty
    with pytest.raises(ValueError):
        DYCK.update(("(",), "]")             # mismatched close
    with pytest.raises(ValueError):
        DYCK.update(("(",), "x")
    assert DYCK.update(("(",), "[") == ("(", "[")
    assert DYCK.update(("(", "["), "]") == ("(",)

    with pytest.raises(ValueError):
        KV.update({"a": 1}, "b=2")           # unknown key
    with pytest.raises(ValueError):
        KV.update({"a": 1}, "a=x")
    with pytest.raises(ValueError):
        KV.update({"a": 1}, "a5")
    st = {"a": 1}
    assert KV.update(st, "a=7") == {"a": 7} and st == {"a": 1}  # pure

def test_random_symbol_is_legal():
    for task in ALL:
        rng = random.Random(3)
        state = task.init_state(DIFF[task.name], rng)
        for _ in range(200):
            state = task.update(state, task.random_symbol(state, rng))

# ----------------------------- items -----------------------------------------

def items_for(task, seed):
    rng = random.Random(seed)
    d = DIFF[task.name]
    out = [task.single_step_item(d, rng) for _ in range(10)]
    out += [task.composition_item(k, d, rng) for k in (1, 2, 4, 8, 16)]
    return out

@pytest.mark.parametrize("task", ALL, ids=lambda t: t.name)
def test_items_deterministic_under_fixed_seed(task):
    assert items_for(task, 7) == items_for(task, 7)
    assert items_for(task, 7) != items_for(task, 8)

@pytest.mark.parametrize("task", ALL, ids=lambda t: t.name)
def test_items_well_formed_and_answers_normalized(task):
    for it in items_for(task, 11):
        assert isinstance(it, Item)
        a = it.answer
        assert a and a == a.strip().lower() and "\n" not in a and "  " not in a
        assert it.prompt.rstrip().endswith("nothing else.")
        if it.candidates is not None:
            assert a in it.candidates
        assert it.meta["task"] == task.name

@pytest.mark.parametrize("task", ALL, ids=lambda t: t.name)
def test_single_step_answer_matches_machine(task):
    rng = random.Random(4)
    for _ in range(20):
        it = task.single_step_item(DIFF[task.name], rng)
        new = task.update(it.meta["state"], it.meta["symbol"])
        if task.name == "kv":
            key = it.meta["symbol"].partition("=")[0]
            assert it.answer == str(new[key])
        else:
            assert it.answer == task.state_answer(new)

@pytest.mark.parametrize("task", ALL, ids=lambda t: t.name)
def test_composition_answer_matches_folded_machine(task):
    rng = random.Random(6)
    for k in (1, 2, 4, 8, 16, 32):
        it = task.composition_item(k, DIFF[task.name], rng)
        state = it.meta["state"]
        for s in it.meta["symbols"]:
            state = task.update(state, s)    # legality checked by update
        if task.name == "kv":
            assert it.answer == str(state[it.meta["query"]])
        else:
            assert it.answer == task.state_answer(state)

def test_dyck_composition_depth_bounded_and_answer_short():
    rng = random.Random(2)
    for k in (8, 16, 32):
        it = DYCK.composition_item(k, 3, rng)
        depth = len(it.meta["state"])
        assert depth <= 3
        for s in it.meta["symbols"]:
            depth += 1 if s in "([" else -1
            assert 0 <= depth <= 5           # difficulty + 2
        assert depth <= 3                    # ends at modest depth

def test_kv_composition_queries_shadowed_key():
    rng = random.Random(1)
    for k in (2, 4, 8, 16):
        it = KV.composition_item(k, 4, rng)
        target = it.meta["query"]
        hits = sum(s.partition("=")[0] == target for s in it.meta["symbols"])
        assert hits >= 2

# ----------------------------- rollout ---------------------------------------

@pytest.mark.parametrize("task,init", [(PARITY, 0), (DYCK, ())],
                         ids=["parity", "dyck2"])
def test_rollout_prompt_prefix_valid_and_state_consistent(task, init):
    prompt, state = task.rollout_prompt(60, random.Random(3))
    assert prompt.rstrip().endswith("nothing else.")
    alphabet = "01" if task.name == "parity" else "()[]"
    prefix = [l for l in prompt.split("\n") if l and set(l) <= set(alphabet)]
    assert len(prefix) == 1 and len(prefix[0]) >= 60
    viol, checked, end = task.verify(prefix[0], init)
    assert viol == 0 and checked == len(prefix[0]) and end == state
    # deterministic under fixed seed
    assert task.rollout_prompt(60, random.Random(3)) == (prompt, state)

def test_dyck_rollout_leaves_open_depth():
    for seed in range(5):
        _, state = DYCK.rollout_prompt(40, random.Random(seed))
        assert len(state) >= 2

def test_kv_is_battery_only():
    assert KV.rollout_prompt(60, random.Random(0)) is None
    assert KV.depth_probe() is None

# ----------------------------- misc contract ---------------------------------

def test_chance_levels():
    assert PARITY.chance_level(2) == 0.5
    assert DYCK.chance_level(3) == pytest.approx(1 / 15)
    assert DYCK.chance_level(1) == pytest.approx(1 / 3)
    assert KV.chance_level(4) == 0.1

def test_task_metadata():
    assert (PARITY.name, PARITY.rule_class) == ("parity", "finite-state")
    assert (DYCK.name, DYCK.rule_class) == ("dyck2", "stack")
    assert (KV.name, KV.rule_class) == ("kv", "key-value")
    for task in (PARITY, DYCK):
        task.depth_probe()                   # None or a probe; must not raise

def test_render_state():
    assert PARITY.render_state(0) == "even" and PARITY.render_state(1) == "odd"
    assert DYCK.render_state(()) == "empty"
    assert DYCK.render_state(("(", "[")) == "( ["
    assert KV.render_state({"x": 3, "y": 7}) == "x=3, y=7"
    assert KV.render_symbol("x=5") == "set x=5"
