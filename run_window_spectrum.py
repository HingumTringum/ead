"""Driver for Diagnostic 3 (window spectrum): effective context reach per
rule class, read from logits.

    python run_window_spectrum.py --backend mock                  # harness self-test
    python run_window_spectrum.py --backend mlx \
        --model mlx-community/Qwen2.5-3B-Instruct-4bit

Writes fig_window_spectrum.png and window_spectrum.json.
"""
import argparse, json
from ead.diagnostics.window_spectrum import (WindowSpectrumDiagnostic,
                                             MLXChatBackend, WindowedMockBackend)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["mlx", "mock"], default="mock")
    ap.add_argument("--model", default="mlx-community/Qwen2.5-3B-Instruct-4bit")
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--max-copy", type=int, default=8192,
                    help="largest copy-probe depth in tokens")
    args = ap.parse_args()

    backend = (MLXChatBackend(args.model) if args.backend == "mlx"
               else WindowedMockBackend())
    copy_depths = [d for d in (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
                   if d <= args.max_copy]
    diag = WindowSpectrumDiagnostic(copy_depths=copy_depths, samples=args.samples)
    result = diag.run(backend, progress=lambda s: print(s, flush=True))

    print("\n" + result["verdict"])
    tag = args.model.split("/")[-1] if args.backend == "mlx" else "mock"
    with open("window_spectrum.json", "w") as f:
        json.dump({"model": tag, **result}, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    styles = {"copy": ("tab:blue", "o-"), "parity": ("tab:orange", "s-")}
    for name, curve in result["curves"].items():
        ds, ss = zip(*curve)
        color, fmt = styles.get(name, ("k", "x-"))
        ax.plot(ds, ss, fmt, color=color,
                label=f"{name} (W_eff~{result['w_eff'][name]})")
        if result["w_eff"][name]:
            ax.axvline(result["w_eff"][name], color=color, ls=":", alpha=0.5)
    ax.set_xscale("log")
    ax.set_xlabel("distance d (tokens back)")
    ax.set_ylabel("probe score")
    ax.set_title(f"window spectrum: {tag}\nretrieval reach vs computational reach")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig("fig_window_spectrum.png", dpi=150)
    print("wrote window_spectrum.json and fig_window_spectrum.png")

if __name__ == "__main__":
    main()
