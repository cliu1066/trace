#!/usr/bin/env python3
"""Plot target size against latency and visibility, one PNG per Jetson latency run.

    python3 scripts/plot_target_size.py      # -> results/target_size/<run>.png, and cutoffs on stdout

Reads results/jetson/latency_<run>.csv. Target size is the box as a % of the original picture, without
the padding that `latency --frame` adds: the same % as the visibility report's labels.

Cutoffs (largest measured sizes, not guarantees for new targets):
  worst case   every person up to this size stays within the budget on every frame
  pooled p99   the p99 of all frames from people up to this size is within the budget. Up to 1% of
               those frames can still miss it, so it depends on how many smaller people are included.
"""
import csv
import math
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "images/people_gray"
OUT = ROOT / "results/target_size"
RUNS = {"cpu_reference": "Reference CPU", "gpu_reference": "Reference GPU",
        "cpu_fast": "Fast CPU", "gpu_fast": "Fast GPU"}
BUDGET = 20.0  # ms

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#898781"


def p99(values):
    """Nearest-rank p99, as in apps/latency.cpp."""
    v = sorted(values)
    return v[math.ceil(0.99 * len(v)) - 1]


def load(run, areas):
    people = {}
    with open(ROOT / f"results/jetson/latency_{run}.csv") as f:
        for r in csv.DictReader(f):
            key = (r["scene"], r["x"], r["y"], r["w"], r["h"])
            p = people.setdefault(key, {"ms": []})
            if r["frame"] == "best":  # untimed: the controller's best setting
                p["before"], p["after"] = float(r["pre_score"]), float(r["post_score"])
            else:
                p["ms"].append(float(r["total_ms"]))
    for (scene, _, _, w, h), p in people.items():
        if scene not in areas:
            img = cv2.imread(str(IMAGES / scene), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise SystemExit(f"cannot read {IMAGES / scene}")
            areas[scene] = img.size
        p["w"], p["h"] = int(w), int(h)
        p["pct"] = 100 * p["w"] * p["h"] / areas[scene]
        p["max"] = max(p["ms"])
    return sorted(people.values(), key=lambda p: p["pct"])


def running(people):
    """(size, pooled p99, worst frame) over everyone up to each size. People of equal size count together."""
    out, ms = [], []
    for i, p in enumerate(people):
        ms += p["ms"]
        if i + 1 == len(people) or people[i + 1]["pct"] > p["pct"]:
            out.append((p["pct"], p99(ms), max(ms), i + 1))
    return out


def cutoff(run, col):
    """Last size before the pooled p99 (col 1) or worst frame (col 2) first goes over the budget."""
    last = None
    for row in run:
        if row[col] > BUDGET:
            return last, row
        last = row
    return last, None


def plot(name, title, people, run, ylim, xlim):
    fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(10, 8.6), facecolor=SURFACE,
                               gridspec_kw={"height_ratios": [1.15, 1], "hspace": 0.2})
    x = [p["pct"] for p in people]

    a.scatter(x, [p["max"] for p in people], s=38, color=BLUE, edgecolor=SURFACE, linewidth=0.8,
              zorder=3, label="Worst frame for each person")
    a.plot([r[0] for r in run], [r[1] for r in run], color=ORANGE, lw=2, zorder=4,
           label="p99 of all frames up to this size")
    a.axhline(BUDGET, color=INK, lw=1.2, zorder=2)
    a.text(xlim[1] * 0.97, BUDGET * 1.06, "20 ms limit", ha="right", va="bottom", color=INK, fontsize=10)
    a.set_yscale("log")
    a.set_ylim(*ylim)
    a.yaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100, 200, 500, 1000]))
    a.yaxis.set_minor_locator(NullLocator())
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_ylabel("Total latency per frame (ms, log scale)")

    for col, label, side in ((2, "Worst case", "right"), (1, "Pooled p99", "left")):
        last, first_over = cutoff(run, col)
        if last and first_over:  # only where this run has a cutoff
            for ax in (a, b):
                ax.axvline(last[0], color=MUTED, lw=1.2, ls="--" if col == 2 else ":", zorder=1)
            a.text(last[0] * (0.97 if side == "right" else 1.03), ylim[1] * 0.8,
                   f"{label}\n{last[0]:.2f}%", ha=side, va="top", color=INK, fontsize=10)

    b.vlines(x, [p["before"] for p in people], [p["after"] for p in people], color=GRID, lw=1.5, zorder=1)
    b.scatter(x, [p["before"] for p in people], s=26, color=GRAY, edgecolor=SURFACE, linewidth=0.6,
              zorder=2, label="Before")
    b.scatter(x, [p["after"] for p in people], s=38, marker="D", color=AQUA, edgecolor=SURFACE,
              linewidth=0.6, zorder=3, label="After (best setting or original)")
    b.set_ylim(-3, 103)
    b.set_ylabel("Visibility score (0-100)")
    b.set_xlabel("Target size (% of picture, log scale)")
    b.set_xscale("log")
    b.set_xlim(*xlim)
    b.xaxis.set_major_locator(FixedLocator([0.03, 0.1, 0.2, 0.5, 1, 2, 5, 10]))
    b.xaxis.set_minor_locator(NullLocator())
    b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))

    for ax in (a, b):
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        ax.yaxis.label.set_color(MUTED)
        ax.xaxis.label.set_color(MUTED)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, labelcolor=MUTED,
                  borderaxespad=0.2, handletextpad=0.5)
    fig.suptitle(f"{title}: target size, latency and visibility", x=0.125, y=0.965, ha="left",
                 color=INK, fontsize=15, fontweight="bold")
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main():
    areas = {}
    data = {name: load(name, areas) for name in RUNS}
    OUT.mkdir(parents=True, exist_ok=True)
    # Shared axes, so the four graphs can be compared directly.
    every = [p for people in data.values() for p in people]
    ylim = (0.8 * min(p["max"] for p in every), 1.7 * max(p["max"] for p in every))
    xlim = (0.85 * min(p["pct"] for p in every), 1.15 * max(p["pct"] for p in every))
    for name, title in RUNS.items():
        people, run = data[name], running(data[name])
        plot(name, title, people, run, ylim, xlim)
        print(f"\n{title}: {len(people)} people, p99 {run[-1][1]:.2f} ms, max {run[-1][2]:.2f} ms")
        for col, label in ((2, "worst case"), (1, "pooled p99")):
            last, over = cutoff(run, col)
            if last is None:
                print(f"  {label}: no cutoff, over {BUDGET:g} ms from the smallest size")
            elif over is None:
                print(f"  {label}: no cutoff needed, every measured size passes")
            else:
                print(f"  {label}: up to {last[0]:.3f}% ({last[3]} people, p99 {last[1]:.2f}, max {last[2]:.2f} ms)"
                      f"; over the budget at {over[0]:.3f}% (p99 {over[1]:.2f}, max {over[2]:.2f} ms)")
    print(f"\ngraphs: {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
