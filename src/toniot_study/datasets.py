"""Dataset specifications: how to read each NIDS dataset into the common internal schema.

Internal schema (all strings until typing):
  model features (grouped)  +  audit-only columns (ids, excluded groups)  +  ts, type, label

Each spec defines:
  groups          {group: {"num": [...], "cat": [...]}} of candidate behavioural features
  id_cols         identifiers (IPs, ports, ...) -> never model features, probed for leakage
  extra_excluded  other columns never used as features (e.g. a second timestamp)
  flagged_groups  groups kept out of the model by default because they are suspected
                  shortcuts; still probed in the audit (override with --include-groups)
  primary_group / key_features  defaults for scenario placeholders (@primary, @k1..)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import pandas as pd

from .features import GROUPS as TON_GROUPS, KEY_FEATURES as TON_KEY, TEXT_COLS as TON_TEXT


def norm_cols(cols):
    return [re.sub(r"\s+", "", str(c).replace("﻿", "")).strip().lower() for c in cols]


@dataclass
class DatasetSpec:
    name: str
    groups: dict
    id_cols: list
    find_files: Callable[[Path], list]
    read_chunks: Callable[[Path, int], Iterator[pd.DataFrame]]
    target_col: str
    label_col: str | None
    ts_col: str
    normalize_target: Callable[[pd.Series], pd.Series]
    extra_excluded: list = field(default_factory=list)
    flagged_groups: list = field(default_factory=list)
    text_cols: dict = field(default_factory=dict)
    primary_group: str | None = None
    key_features: list | None = None
    notes: str = ""

    def feature_lists(self, include_text=False, include_groups=()):
        num, cat, group_of = [], [], {}
        for g, d in self.groups.items():
            if g in self.flagged_groups and g not in include_groups:
                continue
            for c in d.get("num", []):
                num.append(c); group_of[c] = g
            for c in d.get("cat", []) + (self.text_cols.get(g, []) if include_text else []):
                cat.append(c); group_of[c] = g
        return num, cat, group_of

    def audit_only_cols(self, include_groups=()):
        """Columns kept in the sample only for leakage probes."""
        cols, group_of = list(self.id_cols), {c: "id" for c in self.id_cols}
        for g in self.flagged_groups:
            if g in include_groups:
                continue
            for c in self.groups[g].get("num", []) + self.groups[g].get("cat", []):
                cols.append(c); group_of[c] = g
        return cols, group_of


# ---------------------------------------------------------------------------
# TON_IoT network flows (Zeek)
# ---------------------------------------------------------------------------
def _ton_files(root: Path):
    files = [p for p in Path(root).rglob("*.csv")
             if re.match(r"network_dataset_\d+\.csv$", p.name.lower())
             and "train_test" not in str(p).lower()]
    return sorted(files, key=lambda p: int(re.findall(r"\d+", p.name)[-1]))


def _ton_read(path: Path, chunksize: int):
    for ch in pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[], chunksize=chunksize,
                          encoding="utf-8-sig", encoding_errors="replace", low_memory=False):
        ch.columns = norm_cols(ch.columns)
        yield ch


TONIOT = DatasetSpec(
    name="toniot", groups=TON_GROUPS, text_cols=TON_TEXT,
    id_cols=["src_ip", "src_port", "dst_ip", "dst_port"], extra_excluded=["uid", "http_referrer"],
    find_files=_ton_files, read_chunks=_ton_read,
    target_col="type", label_col="label", ts_col="ts",
    normalize_target=lambda s: s.str.strip().str.lower(),
    primary_group="conn", key_features=TON_KEY,
    notes="TON_IoT Processed_Network_dataset (Zeek); 23 CSVs with header.")


# ---------------------------------------------------------------------------
# UNSW-NB15 (Argus + Bro), the 4 full CSVs (no header, 49 columns)
# ---------------------------------------------------------------------------
UNSW_COLUMNS = [
    "srcip", "sport", "dstip", "dsport", "proto", "state", "dur", "sbytes", "dbytes", "sttl", "dttl",
    "sloss", "dloss", "service", "sload", "dload", "spkts", "dpkts", "swin", "dwin", "stcpb", "dtcpb",
    "smeansz", "dmeansz", "trans_depth", "res_bdy_len", "sjit", "djit", "stime", "ltime", "sintpkt",
    "dintpkt", "tcprtt", "synack", "ackdat", "is_sm_ips_ports", "ct_state_ttl", "ct_flw_http_mthd",
    "is_ftp_login", "ct_ftp_cmd", "ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm",
    "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm", "attack_cat", "label"]

UNSW_GROUPS = {
    # flow-level basics (Argus): the analogue of TON_IoT's conn group
    "basic": {"num": ["dur", "sbytes", "dbytes", "sloss", "dloss", "sload", "dload", "spkts", "dpkts"],
              "cat": ["proto", "state", "service"]},
    "content": {"num": ["swin", "dwin", "stcpb", "dtcpb", "smeansz", "dmeansz", "trans_depth",
                        "res_bdy_len"], "cat": []},
    "timing": {"num": ["sjit", "djit", "sintpkt", "dintpkt", "tcprtt", "synack", "ackdat"], "cat": []},
    "app": {"num": ["ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd"], "cat": []},
    # suspected shortcut: attack hosts in the testbed have characteristic TTLs
    "ttl": {"num": ["sttl", "dttl", "ct_state_ttl"], "cat": []},
    # counts over the previous 100 connections (time order): context from neighbouring flows,
    # the same kind of artefact as LOCF on class-clustered data
    "context": {"num": ["ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm",
                        "ct_dst_sport_ltm", "ct_dst_src_ltm"], "cat": []},
}


def _unsw_files(root: Path):
    files = [p for p in Path(root).rglob("*.csv") if re.fullmatch(r"unsw-nb15_[1-4]\.csv", p.name.lower())]
    return sorted(files, key=lambda p: p.name.lower())


def _unsw_names(root_hint: Path) -> list[str]:
    """Column names from NUSW-NB15_features.csv if present, else the documented list."""
    for p in Path(root_hint).rglob("*features*.csv"):
        if "nb15" in p.name.lower():
            try:
                f = pd.read_csv(p, encoding="latin-1")
                col = [c for c in f.columns if c.strip().lower() == "name"]
                if col:
                    names = norm_cols(f[col[0]].tolist())
                    if len(names) == 49:
                        return names
            except Exception:
                pass
    return UNSW_COLUMNS


def _unsw_read(path: Path, chunksize: int):
    names = _unsw_names(path.parent)
    for ch in pd.read_csv(path, header=None, names=names, dtype=str, keep_default_na=False,
                          na_values=[], chunksize=chunksize, encoding="latin-1", low_memory=False):
        if ch.shape[1] != 49:
            raise ValueError(f"{path.name}: expected 49 columns, got {ch.shape[1]}")
        yield ch


def _unsw_target(s: pd.Series) -> pd.Series:
    t = s.str.strip().str.lower()
    t = t.where(t != "", "normal")
    return t.replace({"backdoors": "backdoor"})


UNSW_NB15 = DatasetSpec(
    name="unsw_nb15", groups=UNSW_GROUPS,
    id_cols=["srcip", "sport", "dstip", "dsport", "is_sm_ips_ports"], extra_excluded=["ltime"],
    flagged_groups=["ttl", "context"],
    find_files=_unsw_files, read_chunks=_unsw_read,
    target_col="attack_cat", label_col="label", ts_col="stime",
    normalize_target=_unsw_target,
    primary_group=None, key_features=None,  # both chosen by the builder audit (most important group)
    notes="UNSW-NB15 full CSVs UNSW-NB15_1..4.csv (no header, 49 columns); empty attack_cat = normal.")

SPECS = {s.name: s for s in (TONIOT, UNSW_NB15)}


def get_spec(name: str) -> DatasetSpec:
    if name not in SPECS:
        raise ValueError(f"unknown dataset {name!r}; available: {list(SPECS)}")
    return SPECS[name]
