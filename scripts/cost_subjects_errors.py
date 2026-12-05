#!/usr/bin/env python
"""Inference cost at matched accuracy, per-subject results and a short error analysis.

    python scripts/cost_subjects_errors.py --base base_nf4 --ft ft_s1 ft_s2 ft_s3 --split test

CPU only; reads results/<run>/<split>.parquet, results/<run>/<split>.meta.json and
results/frontier/<split>.parquet. Writes results/compare/extras/<split>/report.md + extras.json.

Cost model. Frontier cost per item = input_tokens x price_in + output_tokens x price_out, from
the cached per-item token counts (output includes the model's brief reasoning). Prices are the
pinned model's published standard rates, passed as arguments (defaults: claude-opus-5-5,
$4 / $20 per million input / output tokens). The small model's cost is reported as H100
GPU-seconds per item, measured during scoring; it is not priced because LARCC time is not billed.
Escalation follows the budget regime with option-probability log-odds (least confident first).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cascade.config import load_config, repo_path  # noqa: E402
from cascade.signals import item_signals  # noqa: E402


def load(results: Path, run: str, split: str, frontier: pd.DataFrame) -> pd.DataFrame:
    s = item_signals(pd.read_parquet(results / run / f"{split}.parquet")).set_index("item_id").sort_index()
    f = frontier.set_index("item_id").reindex(s.index)
    s["frontier_correct"] = f["frontier_correct"].astype(float)
    s["frontier_cost"] = f["cost"]
    return s


def escalation_order(s: pd.DataFrame, seed: int = 0) -> np.ndarray:
    """Least confident first; exact ties (rare for log-odds) broken at random, reproducibly."""
    rng = np.random.default_rng(seed)
    return np.lexsort((rng.random(len(s)), s["msp_logodds"].to_numpy()))


def curve(s: pd.DataFrame) -> pd.DataFrame:
    """Accuracy and frontier cost per item for every number of escalated items m = 0..n."""
    o = escalation_order(s)
    c, f, cost = (s[k].to_numpy(float)[o] for k in ("correct", "frontier_correct", "frontier_cost"))
    n = len(c)
    m = np.arange(n + 1)
    acc = (c.sum() - np.r_[0, np.cumsum(c)] + np.r_[0, np.cumsum(f)]) / n
    return pd.DataFrame({"call_rate": m / n, "accuracy": acc, "cost_per_item": np.r_[0, np.cumsum(cost)] / n})


def cheapest_for(cv: pd.DataFrame, target: float):
    ok = cv[cv["accuracy"] >= target]
    return None if ok.empty else ok.iloc[0]


def _t(header, rows):
    s = ["| " + " | ".join(header) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|"]
    return "\n".join(s + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="base_nf4")
    ap.add_argument("--ft", nargs="+", default=["ft_s1", "ft_s2", "ft_s3"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--price-in", type=float, default=4.0, help="USD per million input tokens")
    ap.add_argument("--price-out", type=float, default=20.0, help="USD per million output tokens")
    ap.add_argument("--rates", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.5])
    ap.add_argument("--targets", nargs="+", type=float, default=[0.70, 0.75, 0.80, 0.85])
    ap.add_argument("--confident", type=float, default=0.9, help="raw confidence for 'confidently wrong'")
    args = ap.parse_args()

    cfg = load_config()
    results = repo_path(cfg["paths"]["results"])
    fr = pd.read_parquet(results / "frontier" / f"{args.split}.parquet")
    fr["cost"] = (fr["input_tokens"] * args.price_in + fr["output_tokens"] * args.price_out) / 1e6
    runs = {r: load(results, r, args.split, fr) for r in [args.base] + args.ft}
    gpu = {r: json.loads((results / r / f"{args.split}.meta.json").read_text()).get("gpu_seconds_per_item")
           for r in runs}
    n = len(runs[args.base])
    k1 = 1000  # report per 1,000 queries
    frontier_cost = fr["cost"].mean()
    out = {"split": args.split, "n": n, "prices": [args.price_in, args.price_out]}
    L = [f"# Cost, subjects and errors on `{args.split}` (n = {n})", "",
         f"Base: {args.base}. Fine-tuned: {', '.join(args.ft)} (mean over seeds where shown). Frontier prices "
         f"${args.price_in:g} / ${args.price_out:g} per million input / output tokens.", ""]

    # ---- 1. cost ---------------------------------------------------------------------
    curves = {r: curve(s) for r, s in runs.items()}
    rows = [["frontier alone", "100%", f"{fr['frontier_correct'].mean():.3f}", f"${frontier_cost * k1:.2f}"]]
    for r in args.rates:
        b = curves[args.base].iloc[int(round(r * n))]
        f_acc = np.mean([curves[x].iloc[int(round(r * n))]["accuracy"] for x in args.ft])
        f_cost = np.mean([curves[x].iloc[int(round(r * n))]["cost_per_item"] for x in args.ft])
        rows.append([f"cascade at {int(r * 100)}%", f"{int(r * 100)}%",
                     f"base {b['accuracy']:.3f} · fine-tuned {f_acc:.3f}",
                     f"base ${b['cost_per_item'] * k1:.2f} · fine-tuned ${f_cost * k1:.2f}"])
    L += ["## 1. Inference cost", "",
          f"Frontier cost per 1,000 queries; the small model adds about "
          + ", ".join(f"{r} {v:.3f}" for r, v in gpu.items() if v) + " H100-seconds per item for all 10 "
          "orderings (one ordering, enough for option probability alone, is a tenth of that).", "",
          _t(["operating point", "escalated", "accuracy", "frontier cost / 1,000 queries"], rows), ""]

    rows, matched = [], []
    for t in args.targets:
        b = cheapest_for(curves[args.base], t)
        fs = [cheapest_for(curves[x], t) for x in args.ft]
        fe = [x for x in fs if x is not None]
        row = {"target": t,
               "base_call_rate": None if b is None else float(b["call_rate"]),
               "base_cost": None if b is None else float(b["cost_per_item"] * k1),
               "ft_call_rate": float(np.mean([x["call_rate"] for x in fe])) if fe else None,
               "ft_cost": float(np.mean([x["cost_per_item"] * k1 for x in fe])) if fe else None}
        matched.append(row)
        sav = (1 - row["ft_cost"] / row["base_cost"]) if row["base_cost"] and row["ft_cost"] is not None else None
        rows.append([f"{t:.2f}",
                     "—" if b is None else f"{row['base_call_rate']:.0%} · ${row['base_cost']:.2f}",
                     "—" if not fe else f"{row['ft_call_rate']:.0%} · ${row['ft_cost']:.2f}",
                     "—" if sav is None else f"{sav:.0%}",
                     f"{1 - (row['ft_cost'] or 0) / (frontier_cost * k1):.0%}" if fe else "—"])
    L += ["### Matched accuracy: cheapest operating point that reaches each cascade accuracy", "",
          _t(["cascade accuracy ≥", "base: escalated · cost/1k", "fine-tuned: escalated · cost/1k",
              "fine-tuned saving vs base", "fine-tuned saving vs frontier alone"], rows), ""]
    out["cost"] = {"frontier_per_1k": frontier_cost * k1, "matched": matched, "gpu_seconds_per_item": gpu}

    # ---- 2. per subject ----------------------------------------------------------------
    base = runs[args.base]
    ft_acc = pd.concat([runs[x]["correct"].astype(float) for x in args.ft], axis=1).mean(axis=1)
    esc = []
    for x in args.ft:
        s = runs[x]
        flag = np.zeros(len(s), bool)
        flag[escalation_order(s)[: int(round(0.3 * len(s)))]] = True
        esc.append(pd.Series(flag, index=s.index))
    esc30 = pd.concat(esc, axis=1).mean(axis=1)
    df = pd.DataFrame({"subject": base["subject"], "base": base["correct"].astype(float), "ft": ft_acc,
                       "frontier": base["frontier_correct"], "esc30": esc30})
    g = df.groupby("subject").agg(n=("base", "size"), base=("base", "mean"), ft=("ft", "mean"),
                                  frontier=("frontier", "mean"), esc30=("esc30", "mean")).sort_values("n", ascending=False)
    g["delta"] = g["ft"] - g["base"]
    if g.empty or (g.index.astype(str) == "None").all():
        L += ["## 2. Per subject", "", "This split has no subject labels.", ""]
    else:
        L += ["## 2. Per subject", "",
              "Accuracy by subject (fine-tuned = mean over seeds) and the share of each subject's items "
              "escalated by the fine-tuned cascade at a 30% budget. Subjects with few items are noisy.", "",
              _t(["subject", "n", "base", "fine-tuned", "change", "frontier", "escalated at 30%"],
                 [[s, int(r.n), f"{r.base:.3f}", f"{r.ft:.3f}", f"{r.delta:+.3f}", f"{r.frontier:.3f}",
                   f"{r.esc30:.0%}"] for s, r in g.iterrows()]), ""]
    out["subjects"] = g.reset_index().to_dict(orient="records")

    # ---- 3. errors ---------------------------------------------------------------------
    rows, err = [], []
    for x in args.ft:
        s = runs[x]
        b, f = base["correct"].to_numpy(bool), s["correct"].to_numpy(bool)
        fr_ok = s["frontier_correct"].to_numpy(bool)
        cw = (~f) & (s["msp"].to_numpy() >= args.confident)
        pw = (~f) & (s["perm_agreement"].to_numpy() >= 1.0)
        e = {"run": x, "fixed": int((~b & f).sum()), "broken": int((b & ~f).sum()),
             "wrong": int((~f).sum()), "confidently_wrong": int(cw.sum()),
             "confidently_wrong_frontier_right": int((cw & fr_ok).sum()),
             "consistent_wrong": int(pw.sum()), "both_wrong": int(((~f) & ~fr_ok).sum())}
        err.append(e)
        rows.append([x, e["fixed"], e["broken"], e["wrong"], f"{e['confidently_wrong']} ({e['confidently_wrong'] / e['wrong']:.0%})",
                     f"{e['confidently_wrong_frontier_right'] / max(e['confidently_wrong'], 1):.0%}",
                     f"{e['consistent_wrong']} ({e['consistent_wrong'] / e['wrong']:.0%})",
                     f"{e['both_wrong']} ({e['both_wrong'] / e['wrong']:.0%})"])
    bw = (~base["correct"].to_numpy(bool))
    bcw = bw & (base["msp"].to_numpy() >= args.confident)
    rows.insert(0, [args.base, "—", "—", int(bw.sum()), f"{int(bcw.sum())} ({bcw.sum() / bw.sum():.0%})",
                    f"{(bcw & base['frontier_correct'].to_numpy(bool)).sum() / max(bcw.sum(), 1):.0%}",
                    f"{int((bw & (base['perm_agreement'].to_numpy() >= 1)).sum())} "
                    f"({(bw & (base['perm_agreement'].to_numpy() >= 1)).sum() / bw.sum():.0%})",
                    f"{int((bw & ~base['frontier_correct'].to_numpy(bool)).sum())} "
                    f"({(bw & ~base['frontier_correct'].to_numpy(bool)).sum() / bw.sum():.0%})"])
    L += ["## 3. Errors", "",
          f"*Fixed* / *broken*: items the base model got wrong / right that the fine-tuned model gets right / "
          f"wrong. *Confidently wrong*: wrong with raw confidence ≥ {args.confident:g}; the next column is the "
          "share of those the frontier answers correctly (errors a threshold at that level would never "
          "escalate). *Consistently wrong*: the same wrong answer in all 10 orderings. *Both wrong*: the "
          "frontier also errs, so escalation cannot help.", "",
          _t(["run", "fixed", "broken", "wrong", "confidently wrong", "of which frontier right",
              "consistently wrong", "both wrong"], rows), ""]
    cw_sub = pd.concat([((~runs[x]["correct"]) & (runs[x]["msp"] >= args.confident)).astype(float) for x in args.ft],
                       axis=1).mean(axis=1).groupby(base["subject"]).sum().sort_values(ascending=False)
    L += ["Confidently wrong answers by subject (fine-tuned, mean over seeds): "
          + ", ".join(f"{s} {v:.0f}" for s, v in cw_sub.head(6).items()) + ".", ""]
    out["errors"] = err

    dst = results / "compare" / "extras" / args.split
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "report.md").write_text("\n".join(L) + "\n")
    (dst / "extras.json").write_text(json.dumps(out, indent=1, default=float))
    print("\n".join(L))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
