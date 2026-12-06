#!/usr/bin/env python
"""Figures for the final report that compare_runs.py does not draw.

    python scripts/report_figures.py        # after routing_analysis.py and cost_subjects_errors.py

Writes docs/reports/figures/{dev_loss,thresholds,cost}.png. CPU only.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cascade.config import load_config, repo_path  # noqa: E402

BASE, FT, FT_LIGHT, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#f6b392", "#1d1d1d", "#6b6b6b", "#e4e4e4"
SEEDS = ["ft_s1", "ft_s2", "ft_s3"]
plt.rcParams.update({"font.family": ["Carlito", "DejaVu Sans"], "font.size": 9.5, "axes.edgecolor": "#8a8a8a",
                     "axes.linewidth": 0.6, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False})


def _legend(ax, n=3):
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=n, fontsize=8.5, handlelength=2.2)


def dev_loss(results: Path, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    shades = [FT, "#c2501f", FT_LIGHT]
    for s, c, mk in zip(SEEDS, shades, ("o", "s", "^")):
        h = json.loads((results / "checkpoints_meta" / s / "log_history.json").read_text())
        ev = [(x["step"], next(v for k, v in x.items() if k.startswith("eval") and k.endswith("loss")))
              for x in h if any(k.startswith("eval") and k.endswith("loss") for k in x)]
        st, lo = zip(*ev)
        ax.plot(st, lo, color=c, lw=1.8, marker=mk, ms=3.2, label=f"seed {s[-1]}")
    ax.axvline(938, color=MUTED, lw=0.8, ls="--")
    ax.text(930, ax.get_ylim()[0] + 0.003, "end of epoch 1 ", color=MUTED, fontsize=8, va="bottom", ha="right")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("dev loss (answer tokens)")
    _legend(ax)
    fig.savefig(out / "dev_loss.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def thresholds(results: Path, out: Path) -> None:
    rt = pd.DataFrame(json.loads((results / "compare/routing/test/routing.json").read_text())["tuned"])
    rm = pd.DataFrame(json.loads((results / "compare/routing/medqa_test/routing.json").read_text())["tuned"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for df, ax, split in ((rt, a, "test"), (rm, b, "medqa")):
        d = df[df["score"] == "raw"]
        tg = sorted(d["target"].unique())
        base = d[d["run"] == "base_nf4"].set_index("target")
        ft = d[d["run"].isin(SEEDS)].groupby("target")
        if split == "test":
            ax.plot(tg, base.loc[tg, "call_rate"], color=BASE, lw=2, marker="o", ms=4, label="base (4-bit)")
            ax.plot(tg, ft["call_rate"].mean().loc[tg], color=FT, lw=2, marker="o", ms=4, label="fine-tuned (3 seeds)")
            ax.set_ylabel("share escalated (MedMCQA test)")
            ax.set_ylim(0, 1)
            ax.set_title("Escalation needed to meet the target", fontsize=9.5, color=INK)
        else:
            ax.plot(tg, tg, color=MUTED, lw=0.9, ls=":", label="target met exactly")
            ax.plot(tg, base.loc[tg, "kept_accuracy"], color=BASE, lw=2, marker="o", ms=4, label="base")
            ax.plot(tg, ft["kept_accuracy"].mean().loc[tg], color=FT, lw=2, marker="o", ms=4, label="fine-tuned")
            ax.set_ylabel("kept-answer accuracy (MedQA)")
            ax.set_title("Thresholds transferred to MedQA", fontsize=9.5, color=INK)
        ax.set_xlabel("target kept-answer accuracy (tuned on calibration)")
        ax.set_xticks(tg)
        _legend(ax, 3 if split != "test" else 2)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(out / "thresholds.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def cost(results: Path, out: Path) -> None:
    spec = importlib.util.spec_from_file_location("cse", ROOT / "scripts" / "cost_subjects_errors.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    fr = pd.read_parquet(results / "frontier" / "test.parquet")
    fr["cost"] = (fr["input_tokens"] * 4.0 + fr["output_tokens"] * 20.0) / 1e6
    curves = {r: m.curve(m.load(results, r, "test", fr)) for r in ["base_nf4"] + SEEDS}
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    b = curves["base_nf4"]
    f = pd.concat([curves[s] for s in SEEDS]).groupby(level=0).mean()
    ax.plot(b["cost_per_item"] * 1000, b["accuracy"], color=BASE, lw=2, label="base cascade")
    ax.plot(f["cost_per_item"] * 1000, f["accuracy"], color=FT, lw=2, label="fine-tuned cascade (3 seeds)")
    n = len(b) - 1
    for r in (0.1, 0.2, 0.3, 0.5):
        i = int(round(r * n))
        ax.plot(b["cost_per_item"].iloc[i] * 1000, b["accuracy"].iloc[i], "o", color=BASE, ms=4.5, mec="white", mew=0.8)
        ax.plot(f["cost_per_item"].iloc[i] * 1000, f["accuracy"].iloc[i], "o", color=FT, ms=4.5, mec="white", mew=0.8)
        ax.annotate(f"{int(r * 100)}%", (f["cost_per_item"].iloc[i] * 1000, f["accuracy"].iloc[i]),
                    textcoords="offset points", xytext=(-14, 5), fontsize=7.5, color=MUTED)
    fa, fc = fr["frontier_correct"].mean(), fr["cost"].mean() * 1000
    ax.plot(fc, fa, "s", color=INK, ms=5, label="frontier alone")
    ax.set_xlabel("frontier API cost per 1,000 queries (USD)")
    ax.set_ylabel("accuracy (MedMCQA test)")
    _legend(ax)
    fig.savefig(out / "cost.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    results = repo_path(load_config()["paths"]["results"])
    out = ROOT / "docs" / "reports" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    dev_loss(results, out)
    thresholds(results, out)
    cost(results, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
