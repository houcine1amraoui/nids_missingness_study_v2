#!/usr/bin/env python
"""WP4b: does masked validation pick the right imputer without test labels?

Inputs
  --val-dir   output folder of the `select` preset (missingness injected into the VALIDATION split)
  --test-dir  output folder of the `strong` preset (same scenarios, TEST split)

For each selection rule, the imputer is chosen on validation results only and then scored with the
test results that already exist:

  global      one imputer per dataset           (best mean validation macro-F1 over everything)
  per_model   one imputer per model
  per_cell    one imputer per (model, scenario) (scenario family: feature:* pooled)
  recon       one imputer per scenario, lowest validation imputation error (imp_nrmse), model-free

Scores (test macro-F1, averaged over the cells the rule covers, all test seeds):
  chosen, oracle (best imputer on test at the same granularity), always-KNN, always-MissForest,
  regret = oracle - chosen, gain_vs_knn = chosen - always-KNN.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def fam(s: str) -> str:
    return "feature:*" if s.startswith("feature:") else s


def load(d: str, rates=None) -> pd.DataFrame:
    r = pd.read_csv(Path(d) / "results.csv")
    r = r[(r.inject == "test") & (r.rate > 0)].copy()
    if rates is not None:
        r = r[r.rate.isin(rates)]
    r["family"] = r.scenario.map(fam)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--out", help="markdown report (default <val-dir>/SELECTION_REPORT.md)")
    a = ap.parse_args()

    v = load(a.val_dir)
    t = load(a.test_dir, rates=sorted(v.rate.unique()))
    cand = sorted(set(v.strategy) & set(t.strategy))
    v, t = v[v.strategy.isin(cand)], t[t.strategy.isin(cand)]
    # test cell = (model, family, scenario, rate); averaged over seeds
    tc = t.groupby(["model", "family", "scenario", "rate", "strategy"]).macro_f1.mean().unstack("strategy")

    rows, picks = [], []

    def score(rule, keys, choice_of):
        """choice_of(key tuple) -> strategy; evaluate on test cells grouped by keys."""
        g = tc.reset_index()
        for kv, sub in g.groupby(keys) if keys else [((), g)]:
            kv = kv if isinstance(kv, tuple) else (kv,)
            ch = choice_of(kv)
            if ch is None:
                continue
            means = sub[cand].mean()
            rows.append({"rule": rule, "group": " / ".join(map(str, kv)) or "all", "chosen": ch,
                         "test_best": means.idxmax(), "chosen_f1": means[ch], "oracle_f1": means.max(),
                         "knn_f1": means.get("knn"), "missforest_f1": means.get("missforest"),
                         "n_cells": len(sub)})

    # global
    gch = v.groupby("strategy").macro_f1.mean().idxmax()
    picks.append(("global", "all", gch))
    score("global", [], lambda kv: gch)
    # per model
    pm = v.groupby(["model", "strategy"]).macro_f1.mean().unstack().idxmax(axis=1)
    picks += [("per_model", m, s) for m, s in pm.items()]
    score("per_model", ["model"], lambda kv: pm.get(kv[0]))
    # per (model, family)
    pc = v.groupby(["model", "family", "strategy"]).macro_f1.mean().unstack().idxmax(axis=1)
    score("per_cell", ["model", "family"], lambda kv: pc.get(kv))
    # reconstruction error (model-free), per family
    if "imp_nrmse" in v and v.imp_nrmse.notna().any():
        rv = v.dropna(subset=["imp_nrmse"]).drop_duplicates(["seed", "scenario", "rate", "strategy"])
        rc = rv.groupby(["family", "strategy"]).imp_nrmse.mean().unstack().idxmin(axis=1)
        picks += [("recon", f, s) for f, s in rc.items()]
        score("recon", ["family"], lambda kv: rc.get(kv[0]))
        recon_tab = rv.groupby(["family", "strategy"]).imp_nrmse.mean().unstack().round(3)
    else:
        recon_tab = None

    R = pd.DataFrame(rows)
    summ = R.groupby("rule").apply(lambda d: pd.Series({
        "groups": len(d), "correct_pick_%": 100 * (d.chosen == d.test_best).mean(),
        "chosen_f1": d.chosen_f1.mean(), "oracle_f1": d.oracle_f1.mean(), "knn_f1": d.knn_f1.mean(),
        "missforest_f1": d.missforest_f1.mean(),
        "regret": (d.oracle_f1 - d.chosen_f1).mean(), "max_regret": (d.oracle_f1 - d.chosen_f1).max(),
        "gain_vs_knn": (d.chosen_f1 - d.knn_f1).mean()}), include_groups=False).round(4)

    out = Path(a.out) if a.out else Path(a.val_dir) / "SELECTION_REPORT.md"
    md = ["# Imputer selection by masked validation (WP4b)",
          f"Validation runs: {len(v):,} ({a.val_dir}); test runs used for scoring: {len(t):,} ({a.test_dir}).",
          f"Candidates: {', '.join(cand)}. Rates: {sorted(v.rate.unique())}. "
          "Choices use validation results only; test macro-F1 is averaged over all test seeds.\n",
          "## Summary per rule", summ.to_markdown(), "",
          "## Choices", pd.DataFrame(picks, columns=["rule", "group", "chosen"]).to_markdown(index=False), "",
          "## Per group", R.round(4).to_markdown(index=False)]
    if recon_tab is not None:
        md += ["", "## Validation imputation error (imp_nrmse, lower = better)", recon_tab.to_markdown()]
    out.write_text("\n".join(md) + "\n")
    R.to_csv(out.with_suffix(".csv"), index=False)
    print(summ.to_string())
    print(f"Written {out}")


if __name__ == "__main__":
    main()
