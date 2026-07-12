"""Build FINDINGS.md and figures/ from results/*.json.

Reads every per-model results file tolerantly — missing sections, skipped
markers, and {"error": ...} entries are all displayed as gaps, never crashes —
then writes four figures (grouped bars, accuracy-vs-k curves, depth spectrum,
log-log rollout rates) and a Markdown report with one table + short reading per
measurement. Colorblind-safe palette, 150 dpi, labeled axes throughout.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = ["#0173B2", "#DE8F05", "#029E73", "#D55E00", "#CC78BC"]
TASKS = ["parity", "dyck2", "kv"]
PROBES = ["copy", "parity", "dyck2"]
DPI = 150

# ----------------------------- tolerant readers ------------------------------

def load_results(results_dir):
    """All parseable results JSONs, sorted by params then name (stable colors)."""
    out = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        try:
            with open(path) as f:
                data = json.load(f)
        except Exception:
            continue
        if isinstance(data, dict):     # tolerate stray valid-JSON non-dict files
            out.append(data)
    out.sort(key=lambda r: (r.get("params_b") is None,
                            r.get("params_b") or 0.0, r.get("model", "")))
    return out

def _ok(d):
    """A usable section entry: a dict that is neither an error nor a skip marker."""
    return isinstance(d, dict) and "error" not in d and "skipped" not in d

def _get(d, *keys):
    """First present key among aliases (section shapes vary across versions)."""
    if not isinstance(d, dict):
        return None
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None

def _entry(res, section, key):
    d = res.get(section)
    e = d.get(key) if isinstance(d, dict) else None
    return e if _ok(e) else None

def single_step_acc(res, task):
    return _get(_entry(res, "single_step", task),
                "accuracy", "overall_accuracy", "generation_accuracy", "acc")

def composition_curve(res, task):
    e = _entry(res, "composition", task)
    ks, acc = _get(e, "k", "ks"), _get(e, "accuracy", "acc")
    return (list(ks), list(acc)) if ks and acc and len(ks) == len(acc) else None

def composition_fit(res, task):
    e = _entry(res, "composition", task)
    return _get(e, "fidelity", "f"), _get(e, "k_half", "khalf")

def depth_w_eff(res, probe):
    return _get(_entry(res, "effective_depth", probe), "w_eff", "W_eff")

def depth_curve(res, probe):
    e = _entry(res, "effective_depth", probe)
    curve = _get(e, "curve")
    if curve:
        return [d for d, _ in curve], [s for _, s in curve]
    ds, ss = _get(e, "depths", "d"), _get(e, "scores", "score")
    return (list(ds), list(ss)) if ds and ss and len(ds) == len(ss) else None

def _repetition(text, n=4):
    """1 - distinct/total n-grams over the constrained characters: 0 = fully
    varied, ~1 = a degenerate loop. A model emitting '()()()...' forever is
    legal at every step (zero violations) while tracking no state — the rate
    alone rewards that, so it is reported with this alongside."""
    grams = [text[i:i + n] for i in range(len(text) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else None

def rollout_stats(res, task):
    e = _entry(res, "rollout", task)
    if e is None:
        return None
    reps = [r for r in (_repetition("".join(ch for ch in s.get("generation", "")
                                            if ch in "01()[]"))
                        for s in e.get("samples", []) if s.get("compliant", True))
            if r is not None]
    # real RolloutDiagnostic keys first; older/alternate spellings as fallbacks
    return {"rate": _get(e, "violation_rate", "rate_per_char", "rate"),
            "clean": _get(e, "median_clean_prefix", "median_clean_length",
                          "median_clean_run", "clean_median"),
            "compliance": _get(e, "compliance", "compliance_fraction"),
            "violations": _get(e, "violations"),
            "chars": _get(e, "total_chars", "chars_checked", "chars"),
            "repetition": max(reps) if reps else None}

def short_name(res):
    return res.get("model", "?").split("/")[-1]

def _fmt(x, spec=".2f"):
    return format(x, spec) if isinstance(x, (int, float)) else "—"

# ----------------------------- figures ---------------------------------------

def _style(ax):
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

def fig_single_step(results, path):
    """Grouped bars: single-step accuracy by model x task (color = task)."""
    rows = [(short_name(r), [single_step_acc(r, t) for t in TASKS])
            for r in results]
    rows = [(m, a) for m, a in rows if any(v is not None for v in a)]
    if not rows:
        return False
    fig, ax = plt.subplots(figsize=(1.6 + 1.5 * len(rows), 4.2))
    x, w = np.arange(len(rows)), 0.26
    for j, t in enumerate(TASKS):
        vals = [a[j] if a[j] is not None else 0.0 for _, a in rows]
        bars = ax.bar(x + (j - 1) * (w + 0.02), vals, w, color=PALETTE[j],
                      label=t, edgecolor="white", linewidth=1)
        for b, (_, a) in zip(bars, rows):
            if a[j] is not None:
                ax.annotate(f"{a[j]:.2f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                            ha="center", va="bottom", fontsize=7, color="#444444")
    ax.set_xticks(x, [m for m, _ in rows], rotation=15, ha="right", fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("single-step accuracy (fraction correct)")
    ax.set_xlabel("model")
    ax.set_title("Single-step execution of the state-update rule")
    ax.legend(title="task", frameon=False)
    _style(ax)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return True

def fig_composition(results, path):
    """Accuracy vs composition length k, one panel per task, color = model."""
    panels = [(t, [(r, composition_curve(r, t)) for r in results]) for t in TASKS]
    panels = [(t, [(r, c) for r, c in rs if c]) for t, rs in panels]
    panels = [(t, rs) for t, rs in panels if rs]
    if not panels:
        return False
    fig, axes = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 3.8),
                             sharey=True, squeeze=False)
    colors = {short_name(r): PALETTE[i % len(PALETTE)]
              for i, r in enumerate(results)}
    for ax, (t, rs) in zip(axes[0], panels):
        for r, (ks, acc) in rs:
            m = short_name(r)
            ax.plot(ks, acc, marker="o", markersize=4, linewidth=2,
                    color=colors[m], label=m)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("composition length k (state updates)")
        ax.set_title(t)
        ax.set_ylim(0, 1.05)
        _style(ax)
    axes[0][0].set_ylabel("accuracy (fraction correct)")
    handles, labels = {}, []
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in handles:
                handles[l] = h
    fig.legend(handles.values(), handles.keys(), title="model", frameon=False,
               loc="upper center", ncol=min(len(handles), 4),
               bbox_to_anchor=(0.5, 1.12))
    fig.suptitle("Composition fidelity: k folded updates, no intermediate output",
                 y=1.22)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return True

def fig_depth_spectrum(results, path):
    """Grouped bars of effective depth W_eff per probe (copy = retrieval control)."""
    rows = [(short_name(r), [depth_w_eff(r, p) for p in PROBES]) for r in results]
    rows = [(m, w) for m, w in rows if any(v is not None for v in w)]
    if not rows:
        return False
    fig, ax = plt.subplots(figsize=(1.6 + 1.5 * len(rows), 4.2))
    x, w = np.arange(len(rows)), 0.26
    for j, p in enumerate(PROBES):
        vals = [max(v, 0.8) if v is not None else 0.0 for _, ws in rows
                for v in [ws[j]]]
        bars = ax.bar(x + (j - 1) * (w + 0.02), vals, w, color=PALETTE[j],
                      label=f"{p} probe", edgecolor="white", linewidth=1)
        for b, (_, ws) in zip(bars, rows):
            if ws[j] is not None:
                ax.annotate(str(ws[j]), (b.get_x() + b.get_width() / 2, b.get_height()),
                            ha="center", va="bottom", fontsize=7, color="#444444")
    ax.set_yscale("log")
    ax.set_xticks(x, [m for m, _ in rows], rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("effective depth W_eff (tokens of lookback)")
    ax.set_xlabel("model")
    ax.set_title("Effective depth: retrieval (copy) vs state-update probes")
    ax.legend(frameon=False)
    _style(ax)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return True

def fig_rollout(results, path, floor=1e-6):
    """Rollout violation rate vs parameter count, log-log, color = task.
    Zero rates are clipped to the plot floor (marked as <= floor)."""
    series = {t: [] for t in TASKS}
    for r in results:
        p = r.get("params_b")
        if p is None:
            continue
        for t in TASKS:
            st = rollout_stats(r, t)
            if st and isinstance(st["rate"], (int, float)):
                series[t].append((p, max(st["rate"], floor)))
    series = {t: sorted(v) for t, v in series.items() if v}
    if not series:
        return False
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    markers = {"parity": "o", "dyck2": "s", "kv": "^"}
    for j, (t, pts) in enumerate(series.items()):
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker=markers.get(t, "o"), markersize=7, linewidth=2,
                color=PALETTE[TASKS.index(t)], label=t)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("parameters (billions)")
    ax.set_ylabel("rollout violations per generated character")
    ax.set_title(f"Constraint violations under free generation "
                 f"(rates of 0 clipped to {floor:g})")
    ax.legend(title="task", frameon=False)
    _style(ax)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return True

# ----------------------------- FINDINGS.md -----------------------------------

def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)

def build_findings(results, fig_dir, made):
    L = ["# Function battery — findings", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} from {len(results)} model "
         f"result file(s).", ""]
    L.append(_table(["model", "backend", "params (B)", "tier"],
                    [[r.get("model", "?"), r.get("backend", "?"),
                      _fmt(r.get("params_b"), ".1f"), r.get("tier", "?")]
                     for r in results]))
    rel = os.path.basename(fig_dir.rstrip("/"))

    # -- single-step ----------------------------------------------------------
    L += ["", "## Single-step execution", "",
          "Accuracy applying the task's state-update rule once, state given "
          "explicitly (exact match, temperature 0). This measures whether the "
          "update function exists in the model at all.", ""]
    L.append(_table(["model"] + TASKS,
                    [[short_name(r)] + [_fmt(single_step_acc(r, t)) for t in TASKS]
                     for r in results]))
    if made.get("single_step"):
        L += ["", f"![single-step accuracy]({rel}/fig_single_step.png)"]

    # -- composition ----------------------------------------------------------
    L += ["", "## Composition fidelity", "",
          "Accuracy after k folded updates with no intermediate output, modeled "
          "as c·f^k + chance floor. f is the per-step fidelity; k_half is the "
          "number of steps until accuracy falls halfway to chance.", ""]
    comp_rows = []
    for r in results:
        row = [short_name(r)]
        for t in TASKS:
            f, kh = composition_fit(r, t)
            row.append(f"f={_fmt(f)}, k½={_fmt(kh, '.1f')}" if f is not None else "—")
        comp_rows.append(row)
    L.append(_table(["model"] + TASKS, comp_rows))
    if made.get("composition"):
        L += ["", f"![accuracy vs composition length]({rel}/fig_composition.png)"]

    # -- effective depth -------------------------------------------------------
    L += ["", "## Effective depth", "",
          "Largest lookback distance d (tokens) at which the next-token "
          "distribution still tracks the state implied by the last d symbols "
          "(logit read). The copy probe is the retrieval control; the gap "
          "between copy and the rule probes is context that participates in "
          "retrieval but not in state updates.", ""]
    depth_rows = []
    for r in results:
        ws = [depth_w_eff(r, p) for p in PROBES]
        rule = [w for w in ws[1:] if w]
        ratio = (_fmt(ws[0] / max(rule), ".1f") + "x"
                 if ws[0] and rule else "—")
        depth_rows.append([short_name(r)] + [_fmt(w, ".0f") for w in ws] + [ratio])
    L.append(_table(["model", "copy (control)", "parity", "dyck2", "copy/rule ratio"],
                    depth_rows))
    if made.get("depth"):
        L += ["", f"![effective depth spectrum]({rel}/fig_depth_spectrum.png)"]

    # -- rollout ----------------------------------------------------------------
    L += ["", "## Rollout violation rate", "",
          "Free generation at temperature 0.7 under the task's hard constraint: "
          "violations per generated character, median clean run before the first "
          "violation, and the fraction of samples that produced enough "
          "constrained text to score (compliance). rep is a degeneracy check "
          "(1 − distinct/total 4-grams, worst sample): a low violation rate "
          "with rep near 1 is a legal-but-degenerate loop such as '()()()…', "
          "which tracks no state — read those rates as vacuous, not skilled.", ""]
    roll_rows = []
    for r in results:
        row = [short_name(r)]
        for t in ("parity", "dyck2"):
            st = rollout_stats(r, t)
            row.append(f"{_fmt(st['rate'], '.4f')}/char, clean={_fmt(st['clean'], '.0f')}, "
                       f"compl={_fmt(st['compliance'])}, rep={_fmt(st['repetition'])}"
                       if st else "—")
        roll_rows.append(row)
    L.append(_table(["model", "parity", "dyck2"], roll_rows))
    if made.get("rollout"):
        L += ["", f"![rollout violation rate vs parameters]({rel}/fig_rollout.png)"]

    # -- reading -----------------------------------------------------------------
    L += ["", "## Reading", ""]
    capped = [short_name(r) for r in results
              if any((single_step_acc(r, t) or 0) >= 0.9 and
                     (rollout_stats(r, t) or {}).get("rate") not in (None, 0) and
                     (rollout_stats(r, t) or {"rate": 0})["rate"] > 1e-3
                     for t in ("parity", "dyck2"))]
    L += ["- **Memorizing vs modeling.** A model that passes single-step but "
          "keeps a nonzero rollout violation floor knows the rule yet cannot "
          "carry its state across generation: the ability is capped by context, "
          "not by knowledge." +
          (f" Models in that regime here: {', '.join(capped)}." if capped else
           " No model in this run sits cleanly in that regime."),
          "- **Composition fidelity** turns the accuracy-vs-k curve into a "
          "per-step fidelity f: how much of the function survives each fold. "
          "f close to 1 with a small effective depth means the bottleneck is "
          "reach, not the update itself.",
          "- **Effective depth** separates retrieval reach from computational "
          "reach: a large copy/rule ratio means most of the advertised context "
          "window serves lookup, not state tracking.", ""]
    errs = {r.get("model", "?"): sorted(r.get("errors", {}))
            for r in results if r.get("errors")}
    if errs:
        L += ["## Errors during runs", ""]
        L += [f"- `{m}`: {', '.join(ks)}" for m, ks in errs.items()]
        L.append("")
    return "\n".join(L)

# ----------------------------- entry point ------------------------------------

def main(results_dir="results", findings="FINDINGS.md", fig_dir="figures"):
    results = load_results(results_dir)
    os.makedirs(fig_dir, exist_ok=True)
    made = {
        "single_step": fig_single_step(results, os.path.join(fig_dir, "fig_single_step.png")),
        "composition": fig_composition(results, os.path.join(fig_dir, "fig_composition.png")),
        "depth": fig_depth_spectrum(results, os.path.join(fig_dir, "fig_depth_spectrum.png")),
        "rollout": fig_rollout(results, os.path.join(fig_dir, "fig_rollout.png")),
    }
    with open(findings, "w", encoding="utf-8") as f:   # report text contains — and ½
        f.write(build_findings(results, fig_dir, made))
    print(f"wrote {findings} and {sum(made.values())} figure(s) in {fig_dir}/")
    return made

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build FINDINGS.md + figures from results/*.json")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="FINDINGS.md")
    ap.add_argument("--figdir", default="figures")
    a = ap.parse_args()
    main(a.results, a.out, a.figdir)
