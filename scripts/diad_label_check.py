#!/usr/bin/env python
"""CIC IoT-DIAD 2024: how much of each 'attack' folder is really attack traffic?

The flow CSVs carry no labels (Label = NeedManualLabel); the class comes from the folder.
Attack captures usually also contain background traffic of the same testbed. This script
reads IPs / ports / protocol / timestamps only and reports, per class:
  - flows, files, time range (both MM/DD and DD/MM readings of the timestamp)
  - top source / destination IPs and destination ports with their shares
  - share of flows whose (src IP, dst IP, dst port, protocol) tuple also occurs in benign files
    (= looks like background) and share involving at least one IP never seen in benign traffic
Output: <out>.md and <out>.json. Usage (Colab):
  python scripts/diad_label_check.py --data-root "$DIAD_ROOT" --out "$STUDY3/diad_label_check"
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from toniot_study.datasets import (DIAD_GROUPS, DIAD_IDS, _diad_files, diad_class_from_path,  # noqa: E402
                                   diad_columns, diad_layout)

NEED = ["srcip", "dstip", "dstport", "protocol", "timestamp"]
EXPECTED = set(DIAD_IDS) | {"timestamp", "label"} | {c for g in DIAD_GROUPS.values() for c in g["num"] + g["cat"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True, help="output path prefix (.md / .json added)")
    ap.add_argument("--level", choices=["category", "subtype"], default="subtype")
    ap.add_argument("--max-rows-per-file", type=int, default=300_000,
                    help="read at most this many rows per file (0 = all)")
    a = ap.parse_args()
    root = Path(a.data_root)
    files = _diad_files(root)
    print(f"{len(files)} non-empty CSV files")
    st = defaultdict(lambda: {"flows": 0, "files": 0, "src": Counter(), "dst": Counter(),
                              "dport": Counter(), "proto": Counter(), "tuples": Counter(),
                              "ts_first": None, "ts_last": None, "ts_alt_first": None, "ts_alt_last": None})
    schemas, issues = Counter(), []
    schema_files = defaultdict(list)
    for f in files:
        cls = diad_class_from_path(f.relative_to(root), a.level)
        rel = str(f.relative_to(root))
        kind, raw_cols = diad_layout(f)
        if kind == "empty":
            issues.append({"file": rel, "problem": "empty file", "columns": ""}); continue
        if kind == "noheader":
            issues.append({"file": rel, "problem": "no header row - read with the standard 84 column names "
                           "(included)", "columns": ""})
        cols = diad_columns(raw_cols)
        sig = tuple(cols)
        missing = [c for c in NEED if c not in cols]
        if not missing:
            schemas[sig] += 1
            schema_files[sig].append(rel)
        if missing:
            issues.append({"file": rel, "problem": f"missing {missing}",
                           "columns": " | ".join(map(str, raw_cols[:12])) + (" ..." if len(raw_cols) > 12 else "")})
            print(f"  SKIPPED {rel}: missing {missing}; first columns: {raw_cols[:8]}")
            continue
        keep = [raw_cols[i] for i, c in enumerate(cols) if c in NEED]
        s = st[cls]
        s["files"] += 1
        n = 0
        try:
            hk = dict(header=None, names=raw_cols) if kind == "noheader" else {}
            it = pd.read_csv(f, dtype=str, keep_default_na=False, chunksize=200_000, usecols=keep,
                             encoding="utf-8-sig", encoding_errors="replace", low_memory=False, **hk)
            for ch in it:
                ch.columns = diad_columns(ch.columns)
                ch = ch[ch["srcip"].str.strip().str.lower() != "src ip"]
                if a.max_rows_per_file and n + len(ch) > a.max_rows_per_file:
                    ch = ch.iloc[: a.max_rows_per_file - n]
                n += len(ch)
                s["flows"] += len(ch)
                s["src"].update(ch.srcip.value_counts().to_dict())
                s["dst"].update(ch.dstip.value_counts().to_dict())
                s["dport"].update(ch.dstport.value_counts().to_dict())
                s["proto"].update(ch.protocol.value_counts().to_dict())
                s["tuples"].update((ch.srcip + "|" + ch.dstip + "|" + ch.dstport + "|" + ch.protocol)
                                   .value_counts().to_dict())
                for key, fmt in (("ts", "%m/%d/%Y %I:%M:%S %p"), ("ts_alt", "%d/%m/%Y %I:%M:%S %p")):
                    t = pd.to_datetime(ch.timestamp.str.strip(), format=fmt, errors="coerce").dropna()
                    if len(t):
                        lo, hi = t.min(), t.max()
                        s[key + "_first"] = lo if s[key + "_first"] is None else min(s[key + "_first"], lo)
                        s[key + "_last"] = hi if s[key + "_last"] is None else max(s[key + "_last"], hi)
                if a.max_rows_per_file and n >= a.max_rows_per_file:
                    break
        except pd.errors.EmptyDataError:
            pass
        print(f"  {cls:40s} {f.name}: {n:,} rows read")
    benign = st.get("normal")
    benign_ips = set(benign["src"]) | set(benign["dst"]) if benign else set()
    benign_tuples = set(benign["tuples"]) if benign else set()
    rows, js = [], {}
    for cls, s in sorted(st.items(), key=lambda kv: -kv[1]["flows"]):
        tot = max(s["flows"], 1)
        bg = sum(v for k, v in s["tuples"].items() if k in benign_tuples)
        new_ip = sum(v for k, v in s["tuples"].items()
                     if k.split("|")[0] not in benign_ips or k.split("|")[1] not in benign_ips)
        top = lambda c, k=3: "; ".join(f"{ip} {100 * v / tot:.0f}%" for ip, v in c.most_common(k))
        rec = {"class": cls, "files": s["files"], "flows_read": s["flows"],
               "first (MM/DD)": str(s["ts_first"]), "last (MM/DD)": str(s["ts_last"]),
               "first (DD/MM)": str(s["ts_alt_first"]), "last (DD/MM)": str(s["ts_alt_last"]),
               "pct_tuple_seen_in_benign": round(100 * bg / tot, 1),
               "pct_involving_ip_not_in_benign": round(100 * new_ip / tot, 1),
               "top_src": top(s["src"]), "top_dst": top(s["dst"]), "top_dport": top(s["dport"]),
               "protocols": top(s["proto"], 4)}
        rows.append(rec)
        js[cls] = rec
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from toniot_study.report import md_table
    md = ["# CIC IoT-DIAD 2024 — label check (folder classes)",
          f"Files: {len(files)}; rows read per file capped at {a.max_rows_per_file or 'all'}.\n",
          "`pct_tuple_seen_in_benign`: flows whose (src IP, dst IP, dst port, protocol) also occurs in the benign "
          "files → likely background traffic. `pct_involving_ip_not_in_benign`: flows touching a host never seen "
          "in benign traffic → likely attacker/victim traffic.\n",
          md_table(df[["class", "files", "flows_read", "pct_tuple_seen_in_benign",
                       "pct_involving_ip_not_in_benign", "protocols"]]),
          "## Top hosts and ports", md_table(df[["class", "top_src", "top_dst", "top_dport"]]),
          "## Time ranges (two readings of the timestamp format)",
          md_table(df[["class", "first (MM/DD)", "last (MM/DD)", "first (DD/MM)", "last (DD/MM)"]])]
    # schema report
    ref = max(schemas, key=schemas.get) if schemas else ()
    sch_rows = []
    for i, (sig, nfiles) in enumerate(schemas.most_common()):
        sch_rows.append({"schema": i + 1, "files": nfiles, "n_columns": len(sig),
                         "not_in_adapter": ", ".join(c for c in sig if c not in EXPECTED) or "-",
                         "adapter_columns_missing": ", ".join(sorted(c for c in EXPECTED - set(sig))) or "-",
                         "example_file": schema_files[sig][0]})
    md += ["## Column layouts (after name normalisation)",
           f"{len(schemas)} distinct layout(s). The build needs every adapter column; layouts with missing "
           "columns must be mapped before building.\n", md_table(pd.DataFrame(sch_rows))]
    if issues:
        md += ["## Files skipped or read specially", md_table(pd.DataFrame(issues))]
    js["_schemas"] = sch_rows
    js["_skipped"] = issues
    Path(a.out + ".json").write_text(json.dumps(js, indent=2, default=str))
    Path(a.out + ".md").write_text("\n".join(md) + "\n")
    print(f"\nWritten {a.out}.md and {a.out}.json")


if __name__ == "__main__":
    main()
