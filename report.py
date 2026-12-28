"""The two figures in the README, drawn from reports/*.json.

    python report.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
REPORTS = ROOT / "reports"

INK = "#12100e"
MUTED = "#6b6357"
LINE = "#e2dbd0"
FORMAL = "#0f766e"
CHAT = "#b45309"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": LINE,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def load(register: str) -> dict:
    return json.loads((REPORTS / f"{register}.json").read_text())


def saved_by_register(formal: dict, chat: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    labels = ["formal\n(20k lines of prose)", "chat\n(103k tweets)"]
    frequency_only = [formal["unigram_only"]["keystrokes_saved"] * 100,
                      chat["unigram_only"]["keystrokes_saved"] * 100]
    with_context = [formal["with_context"]["keystrokes_saved"] * 100,
                    chat["with_context"]["keystrokes_saved"] * 100]
    x = range(len(labels))
    width = 0.34
    bars1 = ax.bar([i - width / 2 for i in x], frequency_only, width,
                   color="#d9d2c6", label="most frequent words only")
    bars2 = ax.bar([i + width / 2 for i in x], with_context, width,
                   color=FORMAL, label="this model (trigram, with backoff)")
    for bars in (bars1, bars2):
        for bar in bars:
            ax.annotate(f"{bar.get_height():.1f}%",
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        textcoords="offset points", xytext=(0, 4),
                        ha="center", fontsize=9, color=INK)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("keystrokes saved (%)")
    ax.set_ylim(0, max(with_context) * 1.35)
    ax.set_title("Context doubles what a frequency list gets", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS / "keystrokes_saved.png")
    plt.close(fig)


def saved_by_length(formal: dict, chat: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    for data, color, label in ((formal, FORMAL, "formal"), (chat, CHAT, "chat")):
        lengths = sorted(int(k) for k in data["with_context"]["by_word_length"])
        values = [data["with_context"]["by_word_length"][str(n)]["saved"] * 100 for n in lengths]
        ax.plot(lengths, values, marker="o", color=color, linewidth=2, markersize=4, label=label)
    ax.set_xlabel("word length in letters (10 = 10 or more)")
    ax.set_ylabel("keystrokes saved (%)")
    ax.set_xticks(range(1, 11))
    ax.set_ylim(0, 50)
    ax.set_title("The help lands on short words, not on the long ones", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", color=LINE, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS / "saved_by_length.png")
    plt.close(fig)


def main() -> None:
    formal, chat = load("prose"), load("tweets")
    saved_by_register(formal, chat)
    saved_by_length(formal, chat)
    print("wrote reports/keystrokes_saved.png and reports/saved_by_length.png")


if __name__ == "__main__":
    main()
