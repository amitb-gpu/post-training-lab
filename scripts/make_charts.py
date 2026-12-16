"""Draw the README figures from committed results files. No number is typed in by hand.

Usage: python scripts/make_charts.py [--results results]
Writes <results>/figures/<name>-{light,dark}.svg
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ARMS = [("base", "Base"), ("sft", "LoRA SFT"), ("grpo", "SFT + GRPO"), ("sftx", "SFT-extra (control)")]
TYPES = ["persons", "organizations", "locations", "misc"]
ERRORS = [("missed", "Missed"), ("hallucinated", "Extra entity"), ("wrong_type", "Wrong type"),
          ("wrong_span", "Wrong span"), ("broken_json", "Broken JSON")]

# Validated palette (colour-blind safe); colour follows the model across every chart.
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  base="#a3a3a3", sft="#257de0", grpo="#f47230", sftx="#00b894",
                  series=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]),
    "dark": dict(surface="#0d1117", ink="#efefef", ink2="#9c9c9c", grid="#262c36", axis="#474747",
                 base="#6e7681", sft="#338ced", grpo="#e76624", sftx="#00a888",
                 series=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]),
}


def style(t):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "svg.hashsalt": "post-training-lab",
        "figure.facecolor": t["surface"], "axes.facecolor": t["surface"], "savefig.facecolor": t["surface"],
        "text.color": t["ink"], "axes.labelcolor": t["ink2"], "xtick.color": t["ink2"], "ytick.color": t["ink2"],
        "axes.edgecolor": t["axis"], "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": t["grid"],
        "grid.linewidth": 1, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
    })


def heading(fig, t, title, subtitle):
    fig.text(0.02, 0.985, title, ha="left", va="top", fontsize=15, fontweight="bold")
    fig.text(0.02, 0.985 - 0.36 / fig.get_figheight(), subtitle, ha="left", va="top", fontsize=10.5, color=t["ink2"])


def hero(s, t):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    arms = s["arms"]
    for i, (key, label) in enumerate(ARMS):
        m = arms[key]["micro_f1"]
        mean, lo, hi = 100 * m["mean"], 100 * m["min"], 100 * m["max"]
        ax.bar(i, mean, 0.56, color=t[key], linewidth=0)
        if len(m["per_seed"]) > 1:
            ax.errorbar(i, mean, yerr=[[mean - lo], [hi - mean]], color=t["ink"], capsize=4, linewidth=1.2)
        ax.text(i, hi + 1.8, f"{mean:.1f}", ha="center", va="bottom", fontsize=21, fontweight="bold")
    ax.set_xticks(range(len(ARMS)), [label for _, label in ARMS], color=t["ink"])
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    sft_gain = s["H2_sft_over_base"]["delta_points"]
    grpo_gain = s["H1_grpo_over_sft"]["delta_points"]
    heading(fig, t, f"SFT: {sft_gain:+.1f} F1 points over base.  GRPO on top: {grpo_gain:+.1f}.",
            f"Micro F1 on {s['test_examples']:,} held-out sentences. Mean of 3 seeds; whiskers show lowest and highest.")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.09)
    return fig


def deltas(s, t):
    c = s["comparisons_f1_points"]
    rows = [("grpo_minus_sft", "GRPO over SFT\n(the preregistered test)", t["grpo"]),
            ("sftx_minus_sft", "More labelled data over SFT\n(control)", t["sftx"]),
            ("grpo_minus_sftx", "GRPO over the control", t["grpo"])]
    fig, ax = plt.subplots(figsize=(9, 3.9))
    lows = [c[k]["lo"] for k, _, _ in rows] + [0]
    highs = [c[k]["hi"] for k, _, _ in rows] + [2]
    pad = 0.12 * (max(highs) - min(lows))
    ax.set_xlim(min(lows) - pad, max(highs) + 2 * pad)
    for y, (key, _, colour) in enumerate(rows):
        v = c[key]
        ax.plot([v["lo"], v["hi"]], [y, y], color=colour, linewidth=3, solid_capstyle="round")
        ax.plot(v["delta"], y, "o", color=colour, markersize=11, markeredgecolor=t["surface"], markeredgewidth=2)
        ax.text(v["delta"], y - 0.22, f"{v['delta']:+.2f}", ha="center", va="bottom", fontsize=12, fontweight="bold",
                zorder=5, bbox=dict(facecolor=t["surface"], edgecolor="none", pad=1.5))
    ax.axvline(0, color=t["axis"], linewidth=1.5)
    ax.axvline(2, color=t["ink2"], linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(2, 2.62, " pass line +2.0", color=t["ink2"], va="center", fontsize=10)
    ax.set_yticks(range(len(rows)), [label for _, label, _ in rows], color=t["ink"])
    ax.set_ylim(2.8, -0.6)
    ax.grid(axis="y", visible=False)
    verdict = "PASSED" if s["H1_grpo_over_sft"]["pass"] else "FAILED"
    heading(fig, t, f"Preregistered hypothesis {verdict}",
            "Change in micro F1 (points) on the test set, with 95% paired bootstrap intervals.")
    fig.subplots_adjust(left=0.3, right=0.97, top=0.8, bottom=0.1)
    return fig


def per_type(s, t):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    width = 0.19
    for j, (key, label) in enumerate(ARMS):
        for i, kind in enumerate(TYPES):
            value = 100 * s["arms"][key][f"f1_{kind}"]["mean"]
            x = i + (j - 1.5) * (width + 0.015)
            ax.bar(x, value, width, color=t[key], linewidth=0, label=label if i == 0 else None)
            ax.text(x, value + 1.2, f"{value:.0f}", ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks(range(len(TYPES)), TYPES, color=t["ink"])
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=4, fontsize=10, handlelength=1.1)
    heading(fig, t, "F1 by entity type", "Test set, mean of 3 seeds (base: one deterministic run).")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.8, bottom=0.08)
    return fig


def errors(failures, t):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    totals = [sum(failures[k]["by_error_item"].values()) for k, _ in ARMS]
    biggest = max(totals)
    for y, (key, _) in enumerate(ARMS):
        left = 0
        for (name, label), colour in zip(ERRORS, t["series"]):
            count = failures[key]["by_error_item"].get(name, 0)
            ax.barh(y, count, 0.56, left=left, color=colour, edgecolor=t["surface"], linewidth=1.5,
                    label=label if y == 0 else None)
            if count > 0.07 * biggest:
                ax.text(left + count / 2, y, f"{count:,}", ha="center", va="center", fontsize=9.5,
                        color="#0b0b0b" if name in ("hallucinated", "wrong_type", "wrong_span") else "#ffffff")
            left += count
        ax.text(left + 0.01 * biggest, y, f"{left:,}", va="center", fontsize=11, fontweight="bold")
    ax.set_yticks(range(len(ARMS)), [label for _, label in ARMS], color=t["ink"])
    ax.invert_yaxis()
    ax.set_xlim(0, biggest * 1.1)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=5, fontsize=10, handlelength=1.1)
    heading(fig, t, "What goes wrong", "Count of individual errors on the test set, seed 0 of each model.")
    fig.subplots_adjust(left=0.2, right=0.97, top=0.78, bottom=0.09)
    return fig


def smooth(values, window=25):
    out, total = [], 0.0
    for i, v in enumerate(values):
        total += v
        if i >= window:
            total -= values[i - window]
        out.append(total / min(i + 1, window))
    return out


def curves(logs, t):
    panels = [("reward", "Reward (0 to 1)"), ("kl", "KL from the SFT model (nats per token)"),
              ("completions/mean_length", "Answer length (tokens)"),
              ("frac_reward_zero_std", "Share of prompts with no signal")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    for ax, (key, title) in zip(axes.flat, panels):
        series = []
        for log in logs:
            rows = [r for r in log if key in r]
            steps = [r["step"] for r in rows]
            series.append(smooth([float(r[key]) for r in rows]))
            ax.plot(steps, series[-1], color=t["grpo"], linewidth=1, alpha=0.45)
        ax.plot(steps, [sum(v) / len(v) for v in zip(*series)], color=t["grpo"], linewidth=2.4)
        ax.set_title(title, loc="left", fontsize=11, color=t["ink"])
        ax.grid(axis="x", visible=False)
    for ax in axes[1]:
        ax.set_xlabel("GRPO step")
    heading(fig, t, "Inside GRPO training",
            "Thin lines: 3 seeds. Thick line: their mean. 25-step rolling average, on training prompts.")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.09, hspace=0.34, wspace=0.18)
    return fig


def tiles(s, facts, t):
    """A row of headline numbers."""
    fig = plt.figure(figsize=(9, 1.75))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 1)
    base, final = 100 * s["arms"]["base"]["micro_f1"]["mean"], 100 * s["arms"]["grpo"]["micro_f1"]["mean"]
    valid = 100 * s["arms"]["grpo"]["json_validity"]["mean"]
    cards = [(f"{base:.0f} → {final:.0f}", "micro F1, base → final", t["grpo"]),
             (f"{valid:.2f}%", "answers that are valid JSON", t["sft"]),
             (f"{facts['trainable_share']:.1f}%", "of weights trained (LoRA)", t["sftx"]),
             (f"{facts['train_hours']:.1f} h", "SFT + GRPO training time", t["series"][3])]
    for i, (number, label, colour) in enumerate(cards):
        ax.add_patch(FancyBboxPatch((i + 0.06, 0.1), 0.88, 0.8, boxstyle="round,pad=0,rounding_size=0.06",
                                    facecolor="none", edgecolor=t["grid"], linewidth=1.5))
        ax.plot([i + 0.18, i + 0.42], [0.82, 0.82], color=colour, linewidth=4, solid_capstyle="round")
        ax.text(i + 0.5, 0.52, number, ha="center", va="center", fontsize=24, fontweight="bold")
        ax.text(i + 0.5, 0.25, label, ha="center", va="center", fontsize=9.5, color=t["ink2"])
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    results = Path(p.parse_args().results)

    def load(path):
        return json.loads((results / path).read_text())

    s, failures = load("summary.json"), load("failures.json")
    grpo = [load(f"train/grpo_s{i}.json") for i in range(3)]
    epochs = load("selection.json")["sft_epochs"]["chosen"]
    sft0 = load(f"train/sft_e{epochs}_s0.json")
    facts = {
        "trainable_share": 100 * sft0["trainable_parameters"] / sft0["total_parameters"],
        "train_hours": (sft0["train_seconds"] + grpo[0]["train_seconds"]) / 3600,
    }
    out = results / "figures"
    out.mkdir(exist_ok=True)
    for mode, theme in THEMES.items():
        style(theme)
        figures = {
            "tiles": tiles(s, facts, theme),
            "f1": hero(s, theme),
            "hypothesis": deltas(s, theme),
            "per_type": per_type(s, theme),
            "errors": errors(failures, theme),
            "grpo_curves": curves([g["log"] for g in grpo], theme),
        }
        for name, fig in figures.items():
            fig.savefig(out / f"{name}-{mode}.svg", metadata={"Date": None})
            plt.close(fig)
    print(f"wrote {len(figures) * len(THEMES)} figures to {out}")


if __name__ == "__main__":
    main()
