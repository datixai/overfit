"""Draws the README images from benchmark/results.json. Needs matplotlib.

Run after the benchmark: python scripts/make_images.py
"""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets"
FONTS = Path(os.environ.get("OVERFIT_FONTS", ROOT / "assets" / "fonts"))  # optional Inter fonts; default font otherwise

BG, INK, MUTED, RED, GREEN, LINE = "#0f1115", "#f2efe8", "#8b8d93", "#ff5a4e", "#5fd39a", "#2a2d34"


def setup_fonts():
    if FONTS.exists():
        for f in FONTS.glob("*.ttf"):
            font_manager.fontManager.addfont(str(f))
        plt.rcParams["font.family"] = "Inter"


def hero(rows):
    leaky = [r for r in rows if r["expected"] != "TRUSTWORTHY" and r["reported"] - r["honest"] > 0.02]
    leaky.sort(key=lambda r: r["reported"] - r["honest"])
    fig = plt.figure(figsize=(12, 6.6), dpi=160, facecolor=BG)
    fig.text(0.05, 0.9, "Your 99% is lying.", color=INK, fontsize=34, fontweight="800")
    fig.text(0.05, 0.835, "Reported score of each leaky demo project, and the honest score after the fix Overfit gives.",
             color=MUTED, fontsize=13)
    ax = fig.add_axes([0.33, 0.1, 0.62, 0.68], facecolor=BG)
    for i, r in enumerate(leaky):
        lo = max(r["honest"], 0)
        ax.plot([lo, r["reported"]], [i, i], color=LINE, lw=6, solid_capstyle="round", zorder=1)
        ax.scatter([r["reported"]], [i], s=130, color=RED, zorder=3)
        ax.scatter([lo], [i], s=130, color=GREEN, zorder=3)
        ax.text(r["reported"] + 0.02, i, f"{r['reported']:.2f}", color=RED, va="center", fontsize=11, fontweight="600")
        ax.text(lo - 0.02, i, f"{r['honest']:.2f}", color=GREEN, va="center", ha="right", fontsize=11, fontweight="600")
        fig.text(0.05, 0.1 + 0.68 * (i + 0.5) / len(leaky), r["title"], color=INK, fontsize=11, va="center")
    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(-0.5, len(leaky) - 0.5)
    ax.axis("off")
    fig.text(0.33, 0.045, "red: what the project reports     green: honest score     (accuracy, F1 or R squared, see benchmark)",
             color=MUTED, fontsize=10)
    fig.text(0.05, 0.045, "Overfit by Datix AI  |  datixai.com", color=INK, fontsize=10, fontweight="600")
    fig.savefig(OUT / "hero.png", facecolor=BG)
    plt.close(fig)


def verdict_card():
    # real output of benchmark case 04_target_proxy, lightly shortened
    lines = [
        ("$ python overfit_scan.py --train train.csv --test test.csv --target churned --code train.py", MUTED, "400"),
        ("", INK, "400"),
        ("Overfit verdict: LEAKING", RED, "800"),
        ("", INK, "400"),
        ("1. [HIGH] 'retention_offer_sent' alone predicts 'churned' (lift over baseline 0.91 on test)", INK, "600"),
        ("   Why: a single column that nearly answers the question is almost always the answer leaking in.", MUTED, "400"),
        ("   Fix: confirm when 'retention_offer_sent' becomes known. Not available at prediction time? Drop it.", MUTED, "400"),
        ("", INK, "400"),
        ("2. [LOW] 2096 train rows (99.8%) are dated after the first test row (signup_date)", INK, "600"),
        ("   Only a problem if this is a forecasting task; pass --time to make it a hard check.", MUTED, "400"),
        ("", INK, "400"),
        ("Checked: duplicate rows, single-column proxies, time order on signup_date, code in train.py", GREEN, "500"),
        ("Not checked: entity overlap as a hard check (pass --group if rows share an entity)", MUTED, "500"),
    ]
    fig = plt.figure(figsize=(12, 5.2), dpi=160, facecolor=BG)
    for i, (t, c, w) in enumerate(lines):
        fig.text(0.04, 0.9 - i * 0.066, t, color=c, fontsize=12.5, fontweight=w, family="monospace" if i == 0 else None)
    fig.savefig(OUT / "verdict.png", facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    setup_fonts()
    OUT.mkdir(exist_ok=True)
    rows = json.loads((ROOT / "benchmark" / "results.json").read_text(encoding="utf-8"))
    hero(rows)
    verdict_card()
    print("wrote", OUT / "hero.png", OUT / "verdict.png")
