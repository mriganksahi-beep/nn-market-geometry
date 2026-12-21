"""Draw the README's summary figures from the numbers in the lessons' RESULTS.md files.

Every number below is copied from a results file named beside it; nothing is estimated.
Run from the repository root:  python scripts/make_figures.py
"""
import os

import matplotlib.pyplot as plt

OUT = "docs/figures"
BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666"

plt.rcParams.update({
    "font.size": 10.5, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


def save(fig, name):
    fig.savefig(f"{OUT}/{name}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def skill_by_idea():
    # Mean daily rank correlation, top 200, 2016-2023.
    rows = [  # (label, value, group)
        ("Ten-factor checklist (weighted sum)", 0.0457, "base"),               # lesson4 ridge-10
        ("Library of 158 characteristics", 0.0386, "info"),                    # lesson4 ridge-lib
        ("Chart reader (recurrent network)", 0.0465, "info"),                  # lesson4 gru-seq
        ("Transparent summary of the chart", 0.0427, "info"),                  # lesson8 sig-ridge
        ("Average of chart reader and checklist", 0.0531, "both"),             # lesson4c combo
        ("One network reading both", 0.0550, "both"),                          # lesson4c hybrid
        ("  + attention to peers and overseas markets", 0.0587, "more"),       # lesson5b attention-v2
        ("  + learning from all Nifty 500 stocks", 0.0578, "more"),            # lesson7 tuned
        ("  + averaging three such networks", 0.0593, "more"),                 # lesson10 stack
    ]
    heads = {"info": "A different kind of information", "both": "Two views of each stock",
             "more": "Refinements of the two-view network"}
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    y, ticks, labels, seen = 0, [], [], set()
    for label, v, g in rows:
        if g in heads and g not in seen:
            seen.add(g); y += 0.55
            ax.text(0.0005, -y, heads[g], fontsize=9.5, color=INK2, style="italic", va="center")
            y += 0.75
        c = GRAY if g == "base" else BLUE
        ax.plot([0, v], [-y, -y], color=c, lw=2, solid_capstyle="round")
        ax.plot(v, -y, "o", color=c, ms=8, mec="white", mew=1.5)
        ax.text(v + 0.0012, -y, f"{v + 1e-9:.3f}", va="center", fontsize=9.5, color=INK)
        ticks.append(-y); labels.append(label); y += 1
    ax.axvline(0.0457, color=GRAY, lw=1, ls=(0, (3, 3)))
    ax.set_yticks(ticks, labels); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 0.068); ax.set_ylim(-y + 0.4, 0.3)
    ax.set_xlabel("Ranking skill: average daily rank correlation with the next week's returns")
    ax.spines["left"].set_visible(False)
    save(fig, "skill_by_idea.png")


def costs():
    # Annualised return over the universe: before costs, costs paid, after costs.
    panels = [
        ("Development years, 2016–2023", [                  # lesson9 Portfolios
            ("Simple weekly\nportfolio", 0.0802, 0.0891, -0.0089),
            ("No-trade band", 0.0914, 0.0378, 0.0537),
            ("Cost-aware\nfinal layer", 0.0684, 0.0188, 0.0496)]),
        ("Unseen years, 2024–2026", [                       # final_holdout Portfolios
            ("Simple weekly\nportfolio", 0.0516, 0.0991, -0.0475),
            ("No-trade band", 0.0280, 0.0348, -0.0068),
            ("Cost-aware\nfinal layer", 0.0500, 0.0156, 0.0345)]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), sharey=True)
    w = 0.26
    for ax, (title, data) in zip(axes, panels):
        for i, (lab, gross, cost, net) in enumerate(data):
            for j, (val, col) in enumerate([(gross, BLUE), (-cost, ORANGE), (net, INK)]):
                ax.bar(i + (j - 1) * (w + 0.02), val * 100, w, color=col, edgecolor="white", lw=0)
                ax.text(i + (j - 1) * (w + 0.02), val * 100 + (0.35 if val >= 0 else -0.35),
                        f"{val * 100:+.1f}", ha="center", va="bottom" if val >= 0 else "top", fontsize=8.5, color=INK)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(range(3), [d[0] for d in data]); ax.tick_params(axis="x", length=0)
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
    axes[0].set_ylabel("% a year, over the universe")
    axes[0].set_ylim(-12.5, 12)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE, INK)]
    fig.legend(handles, ["Before costs", "Costs paid", "After costs"], loc="lower center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "costs.png")


def unseen_years():
    # Mean daily rank correlation, top 200: checklist (ridge-10) and the frozen network average (stack).
    periods = ["2016–2023\n(development)", "2024", "2025", "2026"]
    checklist = [0.0457, 0.0425, 0.0460, 0.0284]   # lesson10 / final_holdout IC by year
    network = [0.0593, 0.0638, 0.0566, 0.0367]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.36
    for k, (vals, col, name) in enumerate([(checklist, GRAY, "Ten-factor checklist"), (network, BLUE, "Frozen network")]):
        xs = [i + (k - 0.5) * (w + 0.03) for i in range(4)]
        ax.bar(xs, vals, w, color=col, label=name, lw=0)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.0012, f"{v:.3f}", ha="center", fontsize=8.5, color=INK)
    ax.axvline(0.5, color="#cccccc", lw=1)
    ax.set_xticks(range(4), periods); ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Ranking skill (rank correlation)")
    ax.set_ylim(0, 0.07)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    save(fig, "unseen_years.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    skill_by_idea(); costs(); unseen_years()
