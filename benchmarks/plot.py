"""Render the two charts in the report with Matplotlib and a Japanese font."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as ticker  # noqa: E402
from matplotlib.font_manager import FontProperties, findfont  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402


def plot(directory, out):
    families = ["Meiryo", "Noto Sans CJK JP", "Hiragino Sans", "Yu Gothic"]
    font = findfont(FontProperties(family=families), fallback_to_default=False)
    plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    data = {}
    for filename in ("summary.csv", "classification_summary.csv"):
        with (directory / filename).open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                data[row["dataset"], row["method"]] = row
    names = {
        "features128": "人工特徴量  128次元",
        "digits-hidden128": "分類器の特徴量  128次元",
        "digits": "手書き数字の画素  64次元",
        "noise128": "独立な乱数  128次元",
    }
    colors = {"cae": "#ae4b21", "cae-bounded": "#007469"}
    navy, muted = "#142f3f", "#4f6572"
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.9))
    fig.subplots_adjust(left=0.228, bottom=0.20, top=0.718, right=0.967, wspace=0.19)
    fig.text(0.035, 0.89, "チャート AE の圧縮率と復元誤差", color=navy, size=21, weight="bold")
    fig.text(
        0.035,
        0.81,
        "各条件とも5試行の平均。保存容量には復元用の重みを含む。",
        color=muted,
        size=11.5,
    )
    labels = ["上限なし", "各数値の絶対誤差を0.01以内に補正"]
    legend = [
        Line2D([0], [0], marker=marker, color=color, markersize=8, linestyle="")
        for marker, color in zip(("o", "s"), colors.values(), strict=True)
    ]
    fig.legend(
        legend,
        labels,
        ncol=2,
        loc="upper right",
        bbox_to_anchor=(0.975, 0.935),
        frameon=False,
        fontsize=11,
        handletextpad=0.3,
        columnspacing=1.0,
        labelcolor=navy,
    )
    for j, ax in enumerate(axes):
        ax.set_ylim(-0.53, 3.53)
        ax.set_xlim((0, 25) if j == 0 else (0.012, 400))
        if j:
            ax.set_xscale("log")
            ax.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
            ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.set_yticks([])
        ax.tick_params(labelsize=10, length=0, pad=10, labelcolor=muted)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#e1e9ea", lw=1)
        ax.set_axisbelow(True)
        title = "圧縮率（倍）" if j == 0 else "相対 L2 誤差（%・対数軸）"
        ax.set_title(title, size=13, color=navy, weight="bold", loc="left", pad=11)
        for i, (key, name) in enumerate(names.items()):
            y = 3 - i
            if not j:
                fig.text(
                    0.035,
                    0.20 + 0.518 * (y + 0.53) / 4.06,
                    name,
                    color=navy,
                    size=11.5,
                    va="center",
                )
            scores = [
                float(data[key, m]["relative_l2_mean"]) * 100
                if j
                else float(data[key, m]["ratio_mean"])
                for m in colors
            ]
            ax.plot(scores, [y, y], lw=3.5, color="#c3d3d5", solid_capstyle="round")
            for k, color in enumerate(colors.values()):
                x = scores[k]
                ax.plot(
                    x, y, marker=("o", "s")[k], color=color, ms=8, zorder=4, markeredgecolor="white"
                )
                ax.annotate(
                    f"{x:.2f}",
                    (x, y),
                    xytext=(-9 if k else 9, 0),
                    textcoords="offset points",
                    ha="right" if k else "left",
                    va="center",
                    size=11,
                    color=color,
                    weight="bold",
                    bbox=dict(fc="white", ec="none", pad=0.5),
                )
    fig.text(
        0.035,
        0.05,
        "圧縮率は元の配列容量を保存容量で割った値。右図では左にあるほど復元誤差が小さい。",
        size=11,
        color=muted,
    )
    with out.open("xb") as f:
        fig.savefig(f, format="png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path(__file__).parent)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    plot(args.directory, args.out)
