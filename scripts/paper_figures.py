#!/usr/bin/env python
"""WP7: paper figures, tables and statistical tests from the experiment outputs.

Usage
    python scripts/paper_figures.py --outputs <outputs root> --out <folder>

<outputs root> is the study's outputs folder as written by the notebooks:
    <root>/toniot/exp_strong/results.csv, <root>/unswnb15/exp_adv/results.csv, ...
    <root>/<dataset>/<name>.meta.json (dataset build metadata)
Datasets: toniot (TON_IoT), unswnb15 (UNSW-NB15), cic_iot_diad24 (CIC IoT-DIAD).

Figures (PNG, 7.2 in = full page width):
    fig1_degradation      macro-F1 vs missing rate, MCAR / MNAR / primary-group loss, 5 imputers
    fig2_imputer_vs_knn   paired difference of MissForest / DAE / MICE to KNN, per model
    fig3_selection        imputer selection by masked validation: regret and test macro-F1 per rule
    fig4_training         clean training vs training with 30% missing cells (all rows / half the rows)
    fig5_security         attack recall vs normal false-positive rate at MCAR 40%
    fig6_attack           attacker-added evasion by suppressed target x recovery strategy
    fig7_defence          evasion under three training regimes; log-gap alarm cost
Tables (CSV + one Markdown file): datasets, clean baselines, statistical tests, random-split
inflation, imputer selection, training regimes, attack and defence summaries, run manifest.

Statistics: Friedman test across the five imputers per dataset (blocks = model x seed x
scenario x rate > 0), Wilcoxon signed-rank tests of each imputer against KNN with Holm
correction across all comparisons of a table, bootstrap 95% CIs (2,000 resamples of the paired
differences, seed 0) for the mean differences.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import friedmanchisquare, wilcoxon  # noqa: E402

DATASETS = {"toniot": "TON_IoT", "unswnb15": "UNSW-NB15", "cic_iot_diad24": "CIC IoT-DIAD"}
MODELS = ["dt", "rf", "hgb", "xgb", "mlp"]
MODEL_NAMES = {"dt": "DT", "rf": "RF", "hgb": "HGB", "xgb": "XGB", "mlp": "MLP"}
IMPUTERS = ["median", "knn", "mice", "missforest", "dae"]
STRAT_NAMES = {"median": "Median", "knn": "KNN", "mice": "MICE", "missforest": "MissForest",
               "dae": "DAE", "indicator": "Indicator", "native": "Native"}
# Okabe-Ito colours, one per strategy, used in every figure (median = neutral grey)
COLORS = {"median": "#7F7F7F", "knn": "#0072B2", "mice": "#E69F00", "missforest": "#D55E00",
          "dae": "#CC79A7", "indicator": "#009E73", "native": "#56B4E9"}
FULL_W = 7.2


# ---------------------------------------------------------------- loading
def load(root: Path, ds: str, exp: str) -> pd.DataFrame | None:
    f = root / ds / exp / "results.csv"
    return pd.read_csv(f) if f.exists() else None


def meta(root: Path, ds: str) -> dict:
    f = sorted((root / ds).glob("*.meta.json"))
    return json.loads(f[0].read_text()) if f else {}


def audit_of(root, ds) -> dict:
    """Leakage audit of a dataset: from its build metadata, else from a rebuild kept for the audit
    (e.g. <root>/toniot/audit_rebuild/*.meta.json; TON_IoT's original build predates the audit)."""
    m = meta(root, ds)
    if m.get("audit"):
        return m["audit"]
    for f in sorted((root / ds).glob("*/*.meta.json")):
        a = json.loads(f.read_text()).get("audit")
        if a:
            return a
    return {}


def primary_group(root, ds) -> str:
    """Primary feature group from the build metadata (older TON_IoT builds predate the field: conn)."""
    return meta(root, ds).get("primary_group") or "conn"


def scen_kind(s: str, primary: str) -> str:
    if s == f"group:{primary}":
        return "group"
    if s == f"burst:{primary}":
        return "burst"
    if s.startswith("feature:"):
        return "feature"
    return s


def boot_ci(d, n=2000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


def cluster_boot_ci(d, clusters, n=4000, seed=0):
    """Bootstrap 95% CI of the mean of d, resampling whole clusters (e.g. scenarios),
    so that rows sharing a scenario (rates, seeds, models) are not treated as independent."""
    d = np.asarray(d, float); clusters = np.asarray(clusters)
    keys = pd.unique(clusters)
    sums = np.array([d[clusters == k].sum() for k in keys]); cnts = np.array([(clusters == k).sum() for k in keys])
    idx = np.random.default_rng(seed).integers(0, len(keys), (n, len(keys)))
    return np.percentile(sums[idx].sum(1) / cnts[idx].sum(1), [2.5, 97.5])


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def fmt_p(p):
    return "<1e-300" if p == 0 else f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


# ---------------------------------------------------------------- figures
def fig1_degradation(root):
    """Rows = datasets, columns = MCAR / MNAR / primary-group loss; mean over 5 models x 3 seeds."""
    cols = [("mcar", "Random cells (MCAR)"), ("mnar", "Largest values (MNAR)"),
            ("group", "Primary group lost in a share of flows")]
    fig, axes = plt.subplots(3, 3, figsize=(FULL_W, 6.6), sharex=True)
    for r, ds in enumerate(DATASETS):
        s = load(root, ds, "exp_strong")
        prim = primary_group(root, ds)
        s["kind"] = s.scenario.map(lambda x: scen_kind(x, prim))
        for c, (kind, title) in enumerate(cols):
            ax = axes[r, c]
            x = s[(s.kind == kind) & (s.rate <= 0.6)]
            g = x.groupby(["strategy", "rate"]).macro_f1.mean().unstack(0)
            for st in IMPUTERS:
                ax.plot(g.index * 100, g[st], marker="o", ms=3, lw=1.6 if st in ("knn", "missforest") else 1.1,
                        color=COLORS[st], label=STRAT_NAMES[st], zorder=3 if st in ("knn", "missforest") else 2)
            ax.margins(0.04)
            if r == 0:
                ax.set_title(title)
            if c == 0:
                ax.set_ylabel(f"{DATASETS[ds]}\nmacro-F1")
            if r == 2:
                ax.set_xlabel("missing rate (%)")
        # share y within a row
        lo = min(a.get_ylim()[0] for a in axes[r]); hi = max(a.get_ylim()[1] for a in axes[r])
        for a in axes[r]:
            a.set_ylim(lo, hi)
        for a in axes[r, 1:]:
            a.tick_params(labelleft=False)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(bottom=0.12, hspace=0.25, wspace=0.08)
    return fig


def paired_vs_knn(s, others=("missforest", "dae", "mice")):
    piv = s[s.rate > 0].pivot_table(index=["model", "seed", "scenario", "rate"], columns="strategy",
                                    values="macro_f1")
    rows = []
    for mdl in MODELS:
        if mdl not in piv.index.get_level_values(0):
            continue
        q = piv.loc[mdl]
        for st in others:
            dd = (q[st] - q["knn"]).dropna()
            d = dd.to_numpy(); sc = dd.index.get_level_values("scenario")
            lo, hi = cluster_boot_ci(d, sc)          # clusters = scenarios
            dc = dd.groupby(level="scenario").mean().to_numpy()
            p = wilcoxon(dc).pvalue if np.any(dc != 0) else 1.0
            rows.append(dict(model=mdl, strategy=st, n=len(d), n_clusters=len(dc), mean=d.mean(), ci_lo=lo,
                             ci_hi=hi, win_pct=100 * np.mean(d > 0), p=p))
    return pd.DataFrame(rows)


def fig2_imputer_vs_knn(root):
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.6), sharey=True)
    tabs = {}
    offs = {"missforest": -0.22, "dae": 0.0, "mice": 0.22}
    for ax, ds in zip(axes, DATASETS):
        t = paired_vs_knn(load(root, ds, "exp_strong"))
        tabs[ds] = t
        ax.axhline(0, color="#BBBBBB", lw=0.8, zorder=1)
        for st, off in offs.items():
            q = t[t.strategy == st].set_index("model").reindex(MODELS)
            x = np.arange(len(MODELS)) + off
            ax.errorbar(x, q["mean"], yerr=[q["mean"] - q.ci_lo, q.ci_hi - q["mean"]], fmt="o", ms=3.5,
                        color=COLORS[st], lw=1, capsize=0, label=STRAT_NAMES[st], zorder=3)
        ax.set_xticks(range(len(MODELS)), [MODEL_NAMES[m] for m in MODELS])
        ax.set_title(DATASETS[ds])
        ax.margins(x=0.06)
    axes[0].set_ylabel("macro-F1 difference to KNN")
    lo = min(a.get_ylim()[0] for a in axes); hi = max(a.get_ylim()[1] for a in axes)
    for a in axes:
        a.set_ylim(lo, hi)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
    fig.subplots_adjust(wspace=0.06, bottom=0.2)
    return fig, tabs


def selection_table(root):
    out = []
    for ds in DATASETS:
        v = load(root, ds, "exp_select"); t = load(root, ds, "exp_strong")
        if v is None:
            continue
        v = v[(v.rate > 0)]; t = t[t.rate.isin(sorted(v.rate.unique()))]
        cand = sorted(set(v.strategy) & set(t.strategy))
        tc = t[t.strategy.isin(cand)].groupby(["model", "scenario", "rate", "strategy"]).macro_f1.mean().unstack()
        test_mean = tc.mean()  # all test cells, all models
        glob_pick = v.groupby("strategy").macro_f1.mean().idxmax()
        pm = v.groupby(["model", "strategy"]).macro_f1.mean().unstack().idxmax(axis=1)
        per_model = np.mean([tc.loc[m][pm[m]].mean() for m in pm.index])
        per_model_oracle = np.mean([tc.loc[m].mean().max() for m in pm.index])
        rv = v.dropna(subset=["imp_nrmse"]).drop_duplicates(["scenario", "rate", "strategy"])
        fam = lambda s: "feature" if s.startswith("feature:") else s  # noqa: E731
        rv = rv.assign(f=rv.scenario.map(fam))
        rc = rv.groupby(["f", "strategy"]).imp_nrmse.mean().unstack().idxmin(axis=1)
        tcf = tc.reset_index().assign(f=lambda d: d.scenario.map(fam))
        recon = np.mean([tcf[tcf.f == f][rc[f]].mean() for f in rc.index])
        recon_oracle = np.mean([tcf[tcf.f == f][cand].mean().max() for f in rc.index])
        recon_knn = np.mean([tcf[tcf.f == f]["knn"].mean() for f in rc.index])
        out.append(dict(dataset=DATASETS[ds], global_pick=glob_pick, test_best=test_mean.idxmax(),
                        always_median=test_mean["median"], always_knn=test_mean["knn"],
                        validation_global=test_mean[glob_pick], oracle_global=test_mean.max(),
                        regret_global=test_mean.max() - test_mean[glob_pick],
                        regret_per_model=per_model_oracle - per_model,
                        regret_recon=recon_oracle - recon, recon_vs_knn=recon - recon_knn,
                        recon_test_f1=recon))
    return pd.DataFrame(out)


def fig3_selection(sel):
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_W, 2.6), gridspec_kw={"width_ratios": [1, 1.25]})
    rules = [("regret_global", "validation, one per dataset"), ("regret_per_model", "validation, one per model"),
             ("regret_recon", "lowest imputation error")]
    y = np.arange(len(sel))
    mk = {"regret_global": "o", "regret_per_model": "s", "regret_recon": "D"}
    col = {"regret_global": "#000000", "regret_per_model": "#7F7F7F", "regret_recon": "#D55E00"}
    for i, (k, lab) in enumerate(rules):
        a.scatter(sel[k], y + (i - 1) * 0.18, marker=mk[k], s=22, color=col[k], label=lab, zorder=3)
    a.set_yticks(y, sel.dataset); a.invert_yaxis()
    a.axvline(0, color="#BBBBBB", lw=0.8, zorder=1)
    a.set_xlabel("regret (test macro-F1 lost)")
    a.set_title("Validation picks the right imputer")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
    a.margins(x=0.08, y=0.15)
    # b: test macro-F1 of each choice, relative to always-KNN
    keys = [("always_median", "always median", "#7F7F7F", "v"), ("recon_test_f1", "lowest imputation error", "#D55E00", "D"),
            ("validation_global", "validation choice", "#000000", "o")]
    for i, (k, lab, c, m) in enumerate(keys):
        b.scatter(sel[k] - sel.always_knn, y + (i - 1) * 0.18, color=c, marker=m, s=22, label=lab, zorder=3)
    b.axvline(0, color="#0072B2", lw=1, zorder=1)
    from matplotlib.transforms import blended_transform_factory
    b.text(0.003, 0.03, "always KNN", color="#0072B2", fontsize=matplotlib.rcParams["legend.fontsize"], va="bottom",
           transform=blended_transform_factory(b.transData, b.transAxes))
    b.set_yticks(y, [""] * len(y)); b.invert_yaxis()
    b.set_xlabel("test macro-F1 relative to always KNN")
    b.set_title("Imputation accuracy is the wrong criterion")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
    b.margins(x=0.08, y=0.15)
    fig.subplots_adjust(wspace=0.08)
    return fig


def training_table(root):
    rows = []
    for ds in DATASETS:
        c = load(root, ds, "exp_strong"); a = load(root, ds, "exp_strong_train30"); h = load(root, ds, "exp_strong_train30_rows")
        mods = ["dt", "hgb", "xgb"]
        f = lambda df, st: df[(df.scenario == "mcar") & df.model.isin(mods) & (df.strategy == st) & (df.rate <= 0.6)].groupby("rate").macro_f1.mean()  # noqa: E731
        for lab, df, st in [("clean training + KNN", c, "knn"), ("clean training + MissForest", c, "missforest"),
                            ("30% missing, all rows + MissForest", a, "missforest"),
                            ("30% missing, half the rows + MissForest", h, "missforest")]:
            for r, v in f(df, st).items():
                rows.append(dict(dataset=DATASETS[ds], regime=lab, rate=r, macro_f1=v))
    return pd.DataFrame(rows)


def fig4_training(tr):
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.7))
    sty = {"clean training + KNN": ("#0072B2", "--", "o"), "clean training + MissForest": ("#D55E00", "--", "o"),
           "30% missing, all rows + MissForest": ("#D55E00", ":", "s"),
           "30% missing, half the rows + MissForest": ("#D55E00", "-", "^")}
    for ax, ds in zip(axes, DATASETS.values()):
        x = tr[tr.dataset == ds]
        for reg, (c, ls, m) in sty.items():
            q = x[x.regime == reg].sort_values("rate")
            ax.plot(q.rate * 100, q.macro_f1, color=c, ls=ls, marker=m, ms=3, lw=1.3, label=reg)
        ax.set_title(ds); ax.set_xlabel("test missing rate, MCAR (%)")
        ax.margins(0.04)
    axes[0].set_ylabel("macro-F1")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.33, wspace=0.28)
    return fig


def fig5_security(root):
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.6))
    rows = []
    for ax, ds in zip(axes, DATASETS):
        s = load(root, ds, "exp_strong")
        x = s[(s.scenario == "mcar") & (s.rate == 0.4)]
        c0 = s[(s.scenario == "mcar") & (s.rate == 0)]
        for st in IMPUTERS:
            pm = x[x.strategy == st].groupby("model")[["attack_recall", "normal_fpr"]].mean()
            ax.scatter(100 * pm.normal_fpr, 100 * (1 - pm.attack_recall), s=9, color=COLORS[st], alpha=0.35,
                       lw=0, zorder=2)
            mm = pm.mean()
            ax.scatter(100 * mm.normal_fpr, 100 * (1 - mm.attack_recall), s=34, color=COLORS[st],
                       edgecolor="white", lw=0.6, zorder=3, label=STRAT_NAMES[st])
            rows.append(dict(dataset=DATASETS[ds], strategy=st, missed_attacks_pct=100 * (1 - mm.attack_recall),
                             normal_fpr_pct=100 * mm.normal_fpr))
        cm = c0.groupby("model")[["attack_recall", "normal_fpr"]].mean().mean()
        ax.scatter(100 * cm.normal_fpr, 100 * (1 - cm.attack_recall), s=40, marker="*", color="black", zorder=4,
                   label="no missing data")
        rows.append(dict(dataset=DATASETS[ds], strategy="no missing data", missed_attacks_pct=100 * (1 - cm.attack_recall),
                         normal_fpr_pct=100 * cm.normal_fpr))
        ax.set_title(DATASETS[ds]); ax.set_xlabel("normal flows flagged (%)")
        ax.margins(0.08)
    axes[0].set_ylabel("attacks missed (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.3, wspace=0.28)
    return fig, pd.DataFrame(rows)


ADV_S = ["median", "knn", "missforest", "dae", "indicator", "native"]
ADV_T = [("top1", "top 1 feature"), ("top3", "top 3"), ("top5", "top 5"), ("group", "primary group"),
         ("rand30", "random 30%"), ("all", "all features")]


def adv_target(sc):
    t = sc.split(":")[1]
    base, _, bg = t.partition("+")
    base = base if base in ("top1", "top3", "top5", "all", "rand30") else "group"
    return base + ("+bg" if bg else "")


def attack_table(root):
    rows = []
    for ds in DATASETS:
        a = load(root, ds, "exp_adv")
        a["target"] = a.scenario.map(adv_target)
        base = 100 * (1 - a[(a.rate == 0) & ~a.target.str.contains("bg")].groupby(["model", "strategy"]).attack_recall.mean())
        x = a[(a.rate == 1.0) & ~a.target.str.contains("bg")].groupby(["target", "model", "strategy"]).adv_evasion_pct.mean()
        x = x.reset_index().merge(base.rename("clean_miss").reset_index(), on=["model", "strategy"])
        x["added"] = x.adv_evasion_pct - x.clean_miss
        x["dataset"] = DATASETS[ds]
        rows.append(x)
    return pd.concat(rows, ignore_index=True)


def fig6_attack(at):
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W - 0.3, 3.0), sharey=True)
    vmax = 60
    for k, (ax, ds) in enumerate(zip(axes, DATASETS.values())):
        m = at[at.dataset == ds].groupby(["target", "strategy"]).added.mean().unstack()
        m = m.reindex([t for t, _ in ADV_T])[ADV_S]
        im = ax.imshow(m.clip(lower=0).to_numpy(), cmap="YlOrRd", vmin=0, vmax=vmax, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.iat[i, j]
                if np.isnan(v):
                    ax.text(j, i, "n.d.", ha="center", va="center", fontsize=7, color="#555555")
                    continue
                ax.text(j, i, "0" if abs(v) < 0.5 else f"{v:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.55 * vmax else "black")
        ax.set_xticks(range(len(ADV_S)), [STRAT_NAMES[s] for s in ADV_S], rotation=45, ha="right",
                      rotation_mode="anchor")
        ax.set_yticks(range(len(ADV_T)), [lab for _, lab in ADV_T])
        ax.set_title(ds)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("attacker-added evasion (pp)\nnegative values coloured as 0")
    axes[0].set_ylabel("features suppressed")
    return fig


def defence_table(root):
    rows = []
    CS = ["median", "missforest", "dae", "indicator", "native"]
    for ds in DATASETS:
        a = load(root, ds, "exp_adv"); d = load(root, ds, "exp_adv_defence")
        a = a[a.model.isin(["dt", "hgb", "xgb"]) & a.strategy.isin(CS)].assign(inject="clean")
        x = pd.concat([a, d[d.strategy.isin(CS)]])
        x["target"] = x.scenario.map(adv_target)
        lab = {"clean": "clean training", "train@0.3/rows0.5/mcar": "random gaps in training",
               "train@0.5": "attack pattern in training"}
        for inj, g in x.groupby("inject"):
            tg = g[(g.rate == 1.0) & g.target.isin(["top3", "group"])]
            for (mdl,), q in tg.groupby(["model"]):
                rows.append(dict(dataset=DATASETS[ds], training=lab[inj], model=mdl,
                                 evasion_pct=q.adv_evasion_pct.mean()))
    return pd.DataFrame(rows)


def alarm_table(root):
    rows = []
    for ds in DATASETS:
        a = load(root, ds, "exp_adv"); a["target"] = a.scenario.map(adv_target)
        for bg in (False, True):
            x = a[(a.rate == 1.0) & a.target.isin(["top3+bg", "group+bg"] if bg else ["top3", "group"])]
            rows.append(dict(dataset=DATASETS[ds], benign_gaps="10% of flows" if bg else "none",
                             model_fpr_pct=100 * x.normal_fpr.mean(), alarm_fpr_pct=100 * x.alarm_normal_fpr.mean(),
                             model_recall=x.attack_recall.mean(), alarm_recall=x.alarm_attack_recall.mean()))
    return pd.DataFrame(rows)


def fig7_defence(dt, al):
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_W, 2.6), gridspec_kw={"width_ratios": [1.4, 1]})
    regs = ["clean training", "random gaps in training", "attack pattern in training"]
    col = {"clean training": "#7F7F7F", "random gaps in training": "#D55E00", "attack pattern in training": "#000000"}
    dsn = list(DATASETS.values())
    rng = np.random.default_rng(0)
    for i, ds in enumerate(dsn):
        for k, r in enumerate(regs):
            q = dt[(dt.dataset == ds) & (dt.training == r)]
            x0 = i + (k - 1) * 0.25
            a.bar(x0, q.evasion_pct.mean(), width=0.22, color=col[r], alpha=0.85, label=r if i == 0 else None)
            a.scatter(x0 + rng.uniform(-0.05, 0.05, len(q)), q.evasion_pct, s=8, color="white", edgecolor=col[r],
                      lw=0.6, zorder=3)
    a.set_xticks(range(3), dsn)
    a.set_ylabel("evasion of manipulated attacks (%)")
    a.set_title("Random gaps in training cut evasion\non TON_IoT and UNSW-NB15")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1)
    a.margins(x=0.04)
    a.set_ylim(bottom=0)
    q = al[al.benign_gaps == "10% of flows"].set_index("dataset").reindex(dsn)
    y = np.arange(3)
    for yy, (_, r) in zip(y, q.iterrows()):
        b.plot([r.model_fpr_pct, r.alarm_fpr_pct], [yy, yy], color="#BBBBBB", lw=1.5, zorder=1)
    b.scatter(q.model_fpr_pct, y, color="#0072B2", s=26, zorder=3, label="model alone")
    b.scatter(q.alarm_fpr_pct, y, color="#000000", s=26, zorder=3, label="model + log-gap alarm")
    b.set_yticks(y, dsn); b.invert_yaxis()
    b.set_xlabel("normal flows flagged (%)")
    b.set_title("Alarm cost with 10% benign gaps")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1)
    b.margins(x=0.1, y=0.2)
    fig.subplots_adjust(wspace=0.45)
    return fig


# ---------------------------------------------------------------- tables
def table_datasets(root):
    rows = []
    for ds, name in DATASETS.items():
        m = meta(root, ds)
        sp = m.get("split_sizes", {}).get("split_chrono", {})
        pr = audit_of(root, ds).get("probes", {})
        diag = root / ds / "exp_strong" / "diagnostics.json"
        clus = json.loads(diag.read_text()).get("eval_pct_flows_whose_previous_flow_has_same_class") if diag.exists() else None
        rows.append(dict(dataset=name, classes=len(m.get("final_rows_per_class", {})),
                         primary=primary_group(root, ds),
                         features=len(m.get("numeric_features", [])) + len(m.get("categorical_features", [])),
                         train=sp.get("train"), val=sp.get("val"), test=sp.get("test"),
                         id_only_macro_f1=pr.get("id_only", {}).get("macro_f1"),
                         time_only_macro_f1=pr.get("time_only", {}).get("macro_f1"),
                         behaviour_random_cv=pr.get("behaviour (model features)", {}).get("macro_f1"),
                         behaviour_chronological=pr.get("behaviour, per-class chronological 70/30", {}).get("macro_f1"),
                         same_class_predecessor_pct=clus))
    return pd.DataFrame(rows)


def table_baselines(root):
    rows = []
    for ds, name in DATASETS.items():
        s = load(root, ds, "exp_strong")
        c = s[(s.rate == 0) & (s.strategy == "median") & (s.scenario == "mcar")]
        for mdl, g in c.groupby("model"):
            rows.append(dict(dataset=name, model=MODEL_NAMES[mdl], n_seeds=len(g),
                             macro_f1=g.macro_f1.mean(), macro_f1_sd=g.macro_f1.std(), binary_f1=g.binary_f1.mean(),
                             attack_recall=g.attack_recall.mean(), normal_fpr_pct=100 * g.normal_fpr.mean()))
    return pd.DataFrame(rows)


def table_stats(root, tabs2):
    """Friedman over (model, scenario) blocks (means over seeds and rates) and pooled paired
    differences to KNN with scenario-cluster bootstrap CIs and Wilcoxon tests on (model, scenario) means."""
    rows = []
    for ds, name in DATASETS.items():
        s = load(root, ds, "exp_strong")
        piv = s[s.rate > 0].pivot_table(index=["model", "seed", "scenario", "rate"], columns="strategy",
                                        values="macro_f1")[IMPUTERS].dropna()
        cl = piv.groupby(level=["model", "scenario"]).mean()
        fr = friedmanchisquare(*[cl[c] for c in IMPUTERS])
        rk = cl.rank(axis=1, ascending=False).mean()
        rows.append(dict(dataset=name, test="Friedman, 5 imputers", n_blocks=len(cl), statistic=fr.statistic,
                         p=fr.pvalue, **{f"rank_{k}": rk[k] for k in IMPUTERS}))
    fried = pd.DataFrame(rows)
    pw = []
    for ds, name in DATASETS.items():
        t = tabs2[ds].copy(); t["dataset"] = name; pw.append(t)
        s = load(root, ds, "exp_strong")
        piv = s[s.rate > 0].pivot_table(index=["model", "seed", "scenario", "rate"], columns="strategy",
                                        values="macro_f1")
        for st in ("missforest", "dae", "mice"):
            dd = (piv[st] - piv["knn"]).dropna()
            lo, hi = cluster_boot_ci(dd.to_numpy(), dd.index.get_level_values("scenario"))
            dc = dd.groupby(level=["model", "scenario"]).mean().to_numpy()
            pw.append(pd.DataFrame([dict(dataset=name, model="all", strategy=st, n=len(dd), n_clusters=len(dc),
                                         mean=dd.mean(), ci_lo=lo, ci_hi=hi, win_pct=100 * np.mean(dc > 0),
                                         p=wilcoxon(dc).pvalue)]))
    pw = pd.concat(pw, ignore_index=True)
    pooled = pw.model == "all"
    pw["p_holm"] = np.nan
    pw.loc[pooled, "p_holm"] = holm(pw.loc[pooled, "p"])      # family: the 9 pooled comparisons
    pw.loc[~pooled, "p_holm"] = holm(pw.loc[~pooled, "p"])    # family: the 45 per-model comparisons
    return fried, pw


def table_rows_vs_all(root):
    out = []
    for ds, name in DATASETS.items():
        a = load(root, ds, "exp_strong_train30"); b = load(root, ds, "exp_strong_train30_rows")
        k = ["model", "seed", "scenario", "rate", "strategy"]
        j = a.merge(b, on=k, suffixes=("_all", "_half"))
        for lab, sel, clu in [("clean test traffic", j.rate == 0, ["model", "strategy"]),
                              ("test missing 40-60%", j.rate >= 0.4, ["model", "scenario"])]:
            q = j[sel]
            d = (q.macro_f1_half - q.macro_f1_all).to_numpy()
            cl = q[clu].astype(str).agg("|".join, axis=1).to_numpy()
            lo, hi = cluster_boot_ci(d, cl)
            dc = pd.Series(d).groupby(cl).mean().to_numpy()
            out.append(dict(dataset=name, test_condition=lab, n=len(d), n_clusters=len(dc), mean_diff=d.mean(),
                            ci_lo=lo, ci_hi=hi, half_better_pct=100 * np.mean(d > 0),
                            p=wilcoxon(dc[dc != 0]).pvalue))
    t = pd.DataFrame(out)
    t["p_holm"] = holm(t.p)
    return t


def table_random_split(root):
    """Clean macro-F1, random vs chronological split. Prefers `exp_random_clean` (5 models x 3 seeds, random
    split) against `exp_strong` at 0% missing (same models and seeds, chronological split); falls back to
    `exp_main_random` vs `exp_main`."""
    out = []
    for ds, name in DATASETS.items():
        r, c, src = load(root, ds, "exp_random_clean"), load(root, ds, "exp_strong"), "exp_random_clean vs exp_strong"
        if r is None:
            r, c, src = load(root, ds, "exp_main_random"), load(root, ds, "exp_main"), "exp_main_random vs exp_main"
        if r is None or c is None:
            continue
        rc = r[(r.rate == 0) & (r.strategy == "median") & (r.scenario == "mcar")]
        cc = c[(c.rate == 0) & (c.strategy == "median") & (c.scenario == "mcar")]
        k = ["model", "seed"]
        j = rc[k + ["macro_f1"]].merge(cc[k + ["macro_f1"]], on=k, suffixes=("_random", "_chrono"))
        for mdl, g in j.groupby("model"):
            out.append(dict(dataset=name, model=MODEL_NAMES[mdl], n_seeds=len(g), random_split=g.macro_f1_random.mean(),
                            chronological=g.macro_f1_chrono.mean(),
                            inflation=(g.macro_f1_random - g.macro_f1_chrono).mean(), source=src))
    return pd.DataFrame(out)


def manifest(root):
    rows = []
    for ds, name in DATASETS.items():
        for f in sorted((root / ds).glob("*/results.csv")):
            n = sum(1 for _ in open(f)) - 1
            rows.append(dict(dataset=name, experiment=f.parent.name, runs=n))
    return pd.DataFrame(rows)


def md_table(df, floatfmt=3):
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else fmt_p(v) if c.startswith("p") else f"{v:.{floatfmt}f}")
    d = d.astype(str).replace({r"\|": r"\\|"}, regex=True)
    head = "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns)
    return head + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in d.to_numpy())


def build_tables(root, out: Path, tabs2=None):
    out.mkdir(parents=True, exist_ok=True)
    if tabs2 is None:
        tabs2 = {ds: paired_vs_knn(load(root, ds, "exp_strong")) for ds in DATASETS}
    fried, pw = table_stats(root, tabs2)
    T = {"table1_datasets": table_datasets(root), "table2_clean_baselines": table_baselines(root),
         "table3a_friedman": fried, "table3b_imputers_vs_knn": pw,
         "table4_random_split_inflation": table_random_split(root), "table5_selection": selection_table(root),
         "table6_training_regimes": training_table(root), "table6b_half_vs_all_rows": table_rows_vs_all(root),
         "table7_attack_added_evasion": attack_table(root).groupby(["dataset", "target", "strategy"]).added.mean().unstack().reset_index(),
         "table8_defence": defence_table(root).groupby(["dataset", "training"]).evasion_pct.agg(["mean", "min", "max"]).reset_index(),
         "table9_alarm": alarm_table(root), "table10_run_manifest": manifest(root)}
    md = ["# Paper tables (generated by scripts/paper_figures.py)\n"]
    for k, df in T.items():
        df.to_csv(out / f"{k}.csv", index=False)
        md += [f"## {k}", md_table(df), ""]
    (out / "TABLES.md").write_text("\n".join(md) + "\n")
    return T


def build_figures(root, out: Path, save=True):
    out.mkdir(parents=True, exist_ok=True)
    figs = {}
    figs["fig1_degradation"] = fig1_degradation(root)
    f2, tabs2 = fig2_imputer_vs_knn(root); figs["fig2_imputer_vs_knn"] = f2
    figs["fig3_selection"] = fig3_selection(selection_table(root))
    figs["fig4_training"] = fig4_training(training_table(root))
    f5, _ = fig5_security(root); figs["fig5_security"] = f5
    figs["fig6_attack"] = fig6_attack(attack_table(root))
    figs["fig7_defence"] = fig7_defence(defence_table(root), alarm_table(root))
    if save:
        for k, f in figs.items():
            f.savefig(out / f"{k}.png")
    return figs, tabs2


def default_style():
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    default_style()
    _, tabs2 = build_figures(a.outputs, a.out)
    build_tables(a.outputs, a.out, tabs2)
    print(f"Written to {a.out}")


if __name__ == "__main__":
    main()
