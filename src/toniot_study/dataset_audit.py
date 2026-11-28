"""Leakage / signal audit run by the dataset builder on the de-duplicated sample.

Answers, for any dataset spec, the same questions the TON_IoT network audit answered:
  - do identifiers (IPs/ports) or time alone predict the class?  -> must be excluded
  - do flagged groups (e.g. UNSW-NB15 TTL / context counts) act as shortcuts?
  - how much signal do the behavioural features carry, also on later traffic?
  - which group carries the signal (-> @primary) and which features matter most (-> @k1..)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .network_audit import cv_scores, encode, per_class_chrono

TARGET = "type"


def _subsample(df, per_class, seed):
    sh = df.sample(frac=1.0, random_state=seed)
    return sh[sh.groupby(TARGET, observed=True).cumcount() < per_class]


def audit_sample(sample: pd.DataFrame, model_groups: dict[str, list[str]],
                 audit_groups: dict[str, list[str]], seed: int = 42,
                 per_class: int = 20_000) -> dict:
    s = _subsample(sample, per_class, seed).reset_index(drop=True)
    y = s[TARGET].astype(str)
    all_cols = sorted({c for g in list(model_groups.values()) + list(audit_groups.values()) for c in g})
    X, kinds = encode(s, all_cols + ["ts"])
    behav = [c for g in model_groups.values() for c in g]
    sets = {"id_only": audit_groups.get("id", []), "time_only": ["ts"],
            "behaviour (model features)": behav}
    for g, cs in model_groups.items():
        sets[f"only:{g}"] = cs
    for g, cs in audit_groups.items():
        if g != "id":
            sets[f"only:{g} (flagged)"] = cs
            sets[f"behaviour + {g} (flagged)"] = behav + cs
    probes, imp = {}, None
    for name, cs in sets.items():
        if not cs:
            continue
        r = cv_scores(X[cs], y, seed)
        if name == "behaviour (model features)":
            imp = r.get("_importance")
        r.pop("_importance", None)
        probes[name] = r
    ts = pd.to_numeric(s["ts"], errors="coerce")
    probes["behaviour, per-class chronological 70/30"] = per_class_chrono(X[behav], y, ts, seed)
    for g, cs in audit_groups.items():
        if g != "id" and cs:
            probes[f"behaviour + {g} (flagged), per-class chronological 70/30"] = \
                per_class_chrono(X[behav + cs], y, ts, seed)
    base = probes["behaviour (model features)"]["macro_f1"]
    ablation = []
    for g, cs in model_groups.items():
        keep = [c for c in behav if c not in cs]
        r = cv_scores(X[keep], y, seed) if keep else {"macro_f1": np.nan, "binary_f1": np.nan}
        ablation.append({"group_removed": g, "n_features": len(cs), "macro_f1": r["macro_f1"],
                         "binary_f1": r.get("binary_f1"), "delta_macro_f1": round(r["macro_f1"] - base, 4)
                         if pd.notna(r["macro_f1"]) else np.nan})
    group_of = {c: g for g, cs in model_groups.items() for c in cs}
    imp_df = (imp.sort_values(ascending=False).rename("importance").reset_index()
              .rename(columns={"index": "feature"}))
    imp_df["group"] = imp_df.feature.map(group_of)
    gsum = imp_df.groupby("group").importance.sum().sort_values(ascending=False)
    # leakage checks
    checks = []

    def chk(cid, crit, ok, ev):
        checks.append({"check": cid, "criterion": crit, "status": "PASS" if ok else "WARN", "evidence": ev})
    i = probes.get("id_only", {}).get("macro_f1", np.nan)
    chk("L1", "Identifiers alone do not predict the class (macro-F1 < 0.8)", not (i >= 0.8),
        f"id-only macro-F1={i} (identifiers are excluded from models either way)")
    t = probes["time_only"]["macro_f1"]
    chk("L2", "Time alone does not predict the class (macro-F1 < 0.8)", not (t >= 0.8),
        f"time-only macro-F1={t} -> per-class chronological split; LOCF results are suspect"
        if t >= 0.8 else f"time-only={t}")
    chk("L3", "Behavioural features carry signal (macro-F1 >= 0.6)", base >= 0.6, f"behaviour macro-F1={base}")
    ch = probes["behaviour, per-class chronological 70/30"]["macro_f1"]
    chk("L4", "Signal holds on later traffic (chronological macro-F1 >= 0.6)", ch >= 0.6,
        f"chronological macro-F1={ch} vs random CV {base}")
    for g in audit_groups:
        if g == "id":
            continue
        only = probes.get(f"only:{g} (flagged)", {}).get("macro_f1", np.nan)
        plus = probes.get(f"behaviour + {g} (flagged)", {}).get("macro_f1", np.nan)
        chk(f"F-{g}", f"Flagged group '{g}' is not a shortcut (alone < 0.8 and adds < 0.03)",
            not (only >= 0.8 or (plus - base) >= 0.03),
            f"{g} alone macro-F1={only}; behaviour+{g}={plus} (behaviour {base})")
    return {"n_rows": int(len(s)), "per_class_cap": per_class, "probes": probes,
            "ablation": ablation, "importance": imp_df.to_dict(orient="records"),
            "group_importance": gsum.round(4).to_dict(),
            "primary_group": gsum.index[0], "second_group": gsum.index[1] if len(gsum) > 1 else gsum.index[0],
            "key_features_computed": imp_df.feature.head(5).tolist(), "checks": checks}


def audit_markdown(name: str, a: dict, meta: dict) -> str:
    from .report import md_table
    pr = pd.DataFrame(a["probes"]).T.reset_index().rename(columns={"index": "feature set"})
    win = pd.DataFrame(meta.get("class_time_windows", {})).T
    L = [f"# Dataset audit — {name}",
         f"Rows (all files): {meta['global']['rows_total']:,}; distinct (features+class) vectors: "
         f"{meta['global']['distinct_vectors_total']:,}; vectors shared by several classes: "
         f"{meta['global']['conflicting_vectors']:,} ({meta['global']['rows_in_conflicting_vectors']:,} rows)\n",
         f"Label/type inconsistencies: {meta.get('label_type_inconsistent_rows')}\n",
         "## Leakage and signal checks", md_table(pd.DataFrame(a["checks"])),
         f"## Probes (decision tree, 3-fold CV, ≤{a['per_class_cap']:,} flows per class)", md_table(pr),
         "## Remove one model group", md_table(pd.DataFrame(a["ablation"])),
         f"## Group importance (primary group → `@primary` = **{a['primary_group']}**, "
         f"second → `@second` = **{a['second_group']}**)",
         md_table(pd.Series(a["group_importance"]).rename("importance").reset_index()),
         "## Top features", md_table(pd.DataFrame(a["importance"]).head(15)),
         "## Rows per class (raw / distinct / kept)",
         md_table(pd.DataFrame({"raw": meta["global"]["rows_per_class"],
                                "distinct": meta["global"]["distinct_vectors_per_class"],
                                "kept": meta["final_rows_per_class"]}).fillna(0).astype(int)
                  .sort_values("raw", ascending=False).reset_index().rename(columns={"index": "class"})),
         "## Class time windows (kept sample)", md_table(win.reset_index().rename(columns={"index": "class"}))]
    return "\n".join(L) + "\n"
