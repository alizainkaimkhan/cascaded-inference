#!/usr/bin/env python
"""Escalation rules fit on the calibration split: risk-controlled thresholds (including
threshold reuse and transfer) and the two-feature logistic combiner.

    python scripts/routing_analysis.py --runs base_nf4 ft_s1 ft_s2 ft_s3 --split test
    python scripts/routing_analysis.py --runs base_nf4 ft_s1 ft_s2 ft_s3 --split medqa_test   # transfer

Everything is fit on `--calib-split` (MedMCQA calibration) and applied unchanged to `--split`,
so with --split medqa_test every threshold is a threshold TRANSFERRED across sources.
CPU only; reads results/<run>/<split>.parquet and results/frontier/<split>.parquet.

Sections of the report
  1. Risk-controlled threshold: per run and score, the most permissive cut-off whose kept
     answers reach each target accuracy on calibration, applied to the evaluation split.
     CIs come from a joint bootstrap that re-tunes the cut-off on resampled calibration
     items and evaluates it on resampled evaluation items; "met" is the share of resamples
     in which the evaluation split reached the target. An empirical target, not a guarantee.
  2. Threshold reuse: the reference run's tuned cut-off applied unchanged to every other run
     (a deployment that fine-tunes its model without re-tuning the threshold).
  3. Face value: escalate when the stated probability is below a fixed level, for raw,
     temperature-scaled and combiner probabilities.
  4. Two-feature combiner: ranking quality and budget-regime cascade accuracy against each
     signal alone, with paired bootstrap differences (combiner fixed, test items resampled).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cascade.cascade import budget_curve  # noqa: E402
from cascade.config import load_config, repo_path  # noqa: E402
from cascade.metrics import aurc, aurc_optimal, auroc, ece_equal_mass  # noqa: E402
from cascade.recalibrate import fit_temperature  # noqa: E402
from cascade.routing import LogisticCombiner, apply_threshold, tune_threshold  # noqa: E402
from cascade.signals import LOGIT_COLS, item_signals  # noqa: E402

SCORES = {"raw": "option probability, raw", "ts": "option probability, temperature-scaled",
          "combo": "two-feature combiner"}


def _signals(table: pd.DataFrame, T: float) -> dict:
    raw = item_signals(table, 1.0).set_index("item_id").sort_index()
    ts = item_signals(table, T).set_index("item_id").sort_index()
    return {"item_ids": raw.index.to_numpy(), "correct": raw["correct"].to_numpy(float),
            "lo_raw": raw["msp_logodds"].to_numpy(float), "lo_ts": ts["msp_logodds"].to_numpy(float),
            "p_raw": raw["msp"].to_numpy(float), "p_ts": ts["msp"].to_numpy(float),
            "perm": raw["perm_agreement"].to_numpy(float), "subject": raw["subject"].to_numpy()}


def features(s: dict, idx=slice(None)) -> np.ndarray:
    return np.column_stack([s["lo_raw"][idx], s["perm"][idx]])


def load(results: Path, run: str, split: str, calib: str, frontier: pd.DataFrame) -> dict:
    cal_t = pd.read_parquet(results / run / f"{calib}.parquet")
    p0 = cal_t[cal_t["presentation"] == 0].sort_values("item_id")
    T = fit_temperature(p0[LOGIT_COLS].to_numpy(float), p0["gold_idx"].to_numpy(int))
    cal = _signals(cal_t, T)
    ev = _signals(pd.read_parquet(results / run / f"{split}.parquet"), T)
    f = frontier.set_index("item_id").reindex(ev["item_ids"])["frontier_correct"]
    if f.isna().any():
        raise SystemExit(f"{run}/{split}: items without frontier answers")
    ev["frontier"] = f.to_numpy(float)
    comb = LogisticCombiner().fit(features(cal), cal["correct"])
    cal["combo"], ev["combo"] = comb.predict_proba(features(cal)), comb.predict_proba(features(ev))
    return {"run": run, "T": T, "cal": cal, "ev": ev, "coef": comb.coef_.tolist()}


def score(s: dict, name: str) -> np.ndarray:
    """Threshold scale for each score: log-odds for option probability (orders like the
    probability but never ties at 1.0), the fitted probability for the combiner."""
    return {"raw": s["lo_raw"], "ts": s["lo_ts"], "combo": s["combo"]}[name]


def to_prob(name: str, c: float) -> float:
    if not np.isfinite(c):
        return c
    return float(c) if name == "combo" else float(1 / (1 + np.exp(-c)))


def _ci(v) -> tuple[float, float]:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return tuple(np.quantile(v, [0.025, 0.975])) if len(v) else (np.nan, np.nan)


# ---------------------------------------------------------------------------
# 1-2. Tuned thresholds with a joint (calibration x evaluation) bootstrap
# ---------------------------------------------------------------------------

def tuned_thresholds(src: dict, dst: dict, targets, n_boot: int, rng, refit_combo: bool) -> list[dict]:
    """Tune on src's calibration split, evaluate on dst's evaluation split. src is dst for
    ordinary tuning, or the reference run for threshold reuse."""
    out = []
    ncal, nev = len(src["cal"]["correct"]), len(dst["ev"]["correct"])
    boot = {(s, t): [] for s in SCORES for t in targets}
    for _ in range(n_boot):
        ic, ie = rng.integers(0, ncal, ncal), rng.integers(0, nev, nev)
        cal = {k: v[ic] for k, v in src["cal"].items() if isinstance(v, np.ndarray)}
        ev = {k: v[ie] for k, v in dst["ev"].items() if isinstance(v, np.ndarray)}
        if refit_combo:
            m = LogisticCombiner().fit(features(cal), cal["correct"])
            cal["combo"], ev["combo"] = m.predict_proba(features(cal)), m.predict_proba(features(ev))
        for s in SCORES:
            for t in targets:
                c = tune_threshold(score(cal, s), cal["correct"], t)
                boot[(s, t)].append(apply_threshold(score(ev, s), ev["correct"], ev["frontier"], c))
    for s in SCORES:
        for t in targets:
            c = tune_threshold(score(src["cal"], s), src["cal"]["correct"], t)
            cal_pt = apply_threshold(score(src["cal"], s), src["cal"]["correct"], src["cal"]["correct"], c)
            pt = apply_threshold(score(dst["ev"], s), dst["ev"]["correct"], dst["ev"]["frontier"], c)
            b = pd.DataFrame(boot[(s, t)])
            row = {"tuned_on": src["run"], "run": dst["run"], "score": s, "target": t,
                   "threshold_prob": to_prob(s, c), "threshold_score": float(c), "cal_call_rate": cal_pt["call_rate"],
                   "cal_kept_accuracy": cal_pt["kept_accuracy"]}
            for k in ("call_rate", "kept_accuracy", "system_accuracy"):
                lo, hi = _ci(b[k])
                row |= {k: pt[k], f"{k}_lo": lo, f"{k}_hi": hi}
            row["met_share"] = float((b["kept_accuracy"].fillna(1.0) >= t).mean())
            out.append(row)
    return out


# ---------------------------------------------------------------------------
# 4. Combiner vs single signals (combiner fixed; evaluation items resampled)
# ---------------------------------------------------------------------------

def rank_stats(ev: dict, idx, rates) -> dict:
    c, f = ev["correct"][idx], ev["frontier"][idx]
    opt = aurc_optimal(c)
    out = {}
    for name, conf in (("p", ev["lo_raw"]), ("perm", ev["perm"]), ("combo", ev["combo"])):
        conf = conf[idx]
        out[f"auroc_{name}"] = auroc(conf, c)
        out[f"eaurc_{name}"] = aurc(conf, c) - opt
        for r, a in zip(rates, budget_curve(conf, c, f, rates)["accuracy"]):
            out[f"cascade_{name}@{r:g}"] = float(a)
    out["ece_combo"] = ece_equal_mass(ev["combo"][idx], c)
    return out


def combo_deltas(ev: dict, rates, n_boot: int, rng) -> dict:
    n = len(ev["correct"])
    keys = ["auroc", "eaurc"] + [f"cascade@{r:g}" for r in rates]
    full = rank_stats(ev, np.arange(n), rates)
    d = {f"{k}|{b}": [] for k in keys for b in ("p", "perm")}
    for _ in range(n_boot):
        s = rank_stats(ev, rng.integers(0, n, n), rates)
        for k in keys:
            pre, _, post = k.partition("@")
            ck = (lambda nm: f"{pre}_{nm}" + (f"@{post}" if post else ""))
            for b in ("p", "perm"):
                d[f"{k}|{b}"].append(s[ck("combo")] - s[ck(b)])
    out = {}
    for k in keys:
        pre, _, post = k.partition("@")
        ck = (lambda nm: f"{pre}_{nm}" + (f"@{post}" if post else ""))
        for b in ("p", "perm"):
            lo, hi = _ci(d[f"{k}|{b}"])
            out[f"{k}|{b}"] = {"delta": full[ck("combo")] - full[ck(b)], "lo": lo, "hi": hi}
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _t(header, rows):
    s = ["| " + " | ".join(header) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|"]
    return "\n".join(s + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def _p(x, nd=3):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def _thr(r):
    """Cut-off in probability units; saturated option probabilities are shown as 1 − ε,
    computed from the log-odds so they keep their precision."""
    x = r["threshold_prob"]
    if not np.isfinite(x):
        return "escalate all"
    if x < 0.9999:
        return f"{x:.4f}"
    return f"1 − {1 / (1 + np.exp(r['threshold_score'])):.0e}"


def _ci_s(r, k):
    return f"{_p(r[k])} [{_p(r[k + '_lo'])}, {_p(r[k + '_hi'])}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="first run is the reference for threshold reuse")
    ap.add_argument("--split", default="test")
    ap.add_argument("--calib-split", default="calibration")
    ap.add_argument("--targets", nargs="+", type=float, default=[0.75, 0.80, 0.85, 0.90])
    ap.add_argument("--face-value", type=float, default=0.9)
    ap.add_argument("--rates", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.5])
    ap.add_argument("--aggregate-prefix", default="ft_s")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config()
    results = repo_path(cfg["paths"]["results"])
    frontier = pd.read_parquet(results / "frontier" / f"{args.split}.parquet")
    runs = [load(results, r, args.split, args.calib_split, frontier) for r in args.runs]
    ref, rng = runs[0], np.random.default_rng(args.seed)

    tuned = [r for d in runs for r in tuned_thresholds(d, d, args.targets, args.boot, rng, True)]
    reuse = [r for d in runs[1:] for r in tuned_thresholds(ref, d, args.targets, args.boot, rng, False)
             if r["score"] != "combo"]
    face = []
    for d in runs:
        ev = d["ev"]
        for s, conf in (("raw", ev["p_raw"]), ("ts", ev["p_ts"]), ("combo", ev["combo"])):
            face.append({"run": d["run"], "score": s} |
                        apply_threshold(conf, ev["correct"], ev["frontier"], args.face_value))
    combo = {d["run"]: {"coef": d["coef"], "T": d["T"],
                        "stats": rank_stats(d["ev"], np.arange(len(d["ev"]["correct"])), args.rates),
                        "deltas": combo_deltas(d["ev"], args.rates, args.boot, rng)} for d in runs}

    tag = args.tag or "routing_" + "_vs_".join(args.runs)
    out = results / "compare" / tag / args.split
    out.mkdir(parents=True, exist_ok=True)
    transfer = args.split != "test"
    n = len(ref["ev"]["correct"])
    L = [f"# Escalation rules fit on `{args.calib_split}`, evaluated on `{args.split}` (n = {n})", "",
         f"Runs: {', '.join(args.runs)}. Frontier accuracy {ref['ev']['frontier'].mean():.3f}. "
         f"Bootstrap: {args.boot} joint resamples of calibration and evaluation items."
         + (" **Every threshold here is transferred from MedMCQA calibration to this split.**" if transfer else ""), ""]

    rows = [[r["run"], SCORES[r["score"]], f"{r['target']:.2f}", _thr(r),
             _p(r["cal_call_rate"]), _ci_s(r, "call_rate"), _ci_s(r, "kept_accuracy"),
             f"{r['met_share']:.0%}", _ci_s(r, "system_accuracy")] for r in tuned]
    L += ["## 1. Risk-controlled threshold (tuned per run on calibration)", "",
          "The cut-off is the most permissive one whose kept answers reach the target accuracy on the "
          "calibration split; it is then applied unchanged. *Met* = share of bootstrap resamples (cut-off "
          "re-tuned each time) in which the evaluation split's kept answers reached the target. This is an "
          "empirical target, not a formal statistical guarantee.", "",
          _t(["run", "score", "target", "cut-off (prob.)", "escalated (cal)", "escalated (eval) [95% CI]",
              "kept accuracy [95% CI]", "met", "cascade accuracy [95% CI]"], rows), ""]

    rows = [[r["run"], SCORES[r["score"]], f"{r['target']:.2f}", _thr(r),
             _ci_s(r, "call_rate"), _ci_s(r, "kept_accuracy"), f"{r['met_share']:.0%}",
             _ci_s(r, "system_accuracy")] for r in reuse]
    L += [f"## 2. Threshold reuse: {ref['run']}'s tuned cut-off applied unchanged to each run", "",
          "Models a deployment that fine-tunes the small model without re-tuning its threshold. Compare with "
          "each run's own tuned cut-off in section 1.", "",
          _t(["run", "score", "target", "cut-off (prob.)", "escalated [95% CI]", "kept accuracy [95% CI]",
              "met", "cascade accuracy [95% CI]"], rows), ""]

    rows = [[r["run"], SCORES[r["score"]], _p(r["call_rate"]), _p(r["kept_accuracy"]), _p(r["system_accuracy"])]
            for r in face]
    L += [f"## 3. Face value: escalate when the stated probability is below {args.face_value:g}", "",
          _t(["run", "probability", "escalated", "kept accuracy", "cascade accuracy"], rows), ""]

    rows = []
    for d in runs:
        s, c = combo[d["run"]]["stats"], combo[d["run"]]["coef"]
        for nm, lab in (("p", "option probability"), ("perm", "permutation agreement"), ("combo", "combiner")):
            rows.append([d["run"], lab, _p(s[f"auroc_{nm}"]), _p(s[f"eaurc_{nm}"])]
                        + [_p(s[f"cascade_{nm}@{r:g}"]) for r in args.rates])
    L += ["## 4. Two-feature combiner (fit on calibration)", "",
          "Logistic regression of correctness on standardised option-probability log-odds and permutation "
          "agreement. Coefficients (intercept, log-odds, agreement): "
          + "; ".join(f"{d['run']} " + ", ".join(f"{x:+.2f}" for x in combo[d['run']]['coef']) for d in runs)
          + ". Combiner ECE on this split: "
          + ", ".join(f"{d['run']} {combo[d['run']]['stats']['ece_combo']:.3f}" for d in runs) + ".", "",
          _t(["run", "score", "AUROC", "E-AURC"] + [f"cascade {int(r * 100)}%" for r in args.rates], rows), ""]

    for d in runs:
        dd = combo[d["run"]]["deltas"]
        rows = [[k.split("|")[0], f"combiner − {'option probability' if k.endswith('|p') else 'permutation agreement'}",
                 f"{v['delta']:+.3f}", f"[{v['lo']:+.3f}, {v['hi']:+.3f}]"] for k, v in dd.items()]
        L += [f"### {d['run']}: paired differences (95% bootstrap CI)", "", _t(["metric", "comparison", "difference", "95% CI"], rows), ""]

    seeds = [d["run"] for d in runs if d["run"].startswith(args.aggregate_prefix)]
    if len(seeds) >= 2:
        keys = [f"{m}_{nm}" for m in ("auroc", "eaurc") for nm in ("p", "perm", "combo")] + \
               [f"cascade_{nm}@{r:g}" for nm in ("p", "perm", "combo") for r in args.rates]
        rows = []
        for k in keys:
            v = np.array([combo[s]["stats"][k] for s in seeds])
            rows.append([k, f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"])
        L += [f"### Across seeds ({', '.join(seeds)})", "", _t(["metric", "mean ± sd"], rows), ""]

    (out / "report.md").write_text("\n".join(L) + "\n")
    (out / "routing.json").write_text(json.dumps({"tuned": tuned, "reuse": reuse, "face_value": face,
                                                  "combiner": combo, "targets": args.targets,
                                                  "rates": args.rates, "split": args.split}, indent=1, default=float))
    print("\n".join(L))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
