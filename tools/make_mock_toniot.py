"""Create a small fake TON_IoT folder tree (same layout & quirks) to test the code
without the real data:  python tools/make_mock_toniot.py /tmp/mock_toniot"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
ATTACKS = ["backdoor", "ddos", "injection", "password", "ransomware", "scanning", "xss"]


def stamps(n):
    t0 = pd.Timestamp("2019-03-31 12:00:00")
    dt = rng.choice([1, 2, 5, 13], size=n).cumsum()
    dt[n // 2:] += 3 * 3600  # one natural gap
    t = t0 + pd.to_timedelta(dt, unit="s")
    return t.strftime("%d-%b-%y"), (" " + t.strftime("%H:%M:%S") + " ")


def types(n):
    ty = np.array(["normal"] * n, dtype=object)
    blocks = np.array_split(np.arange(int(n * 0.35), n), len(ATTACKS))
    for a, b in zip(ATTACKS, blocks):   # attacks in contiguous time windows
        ty[b] = np.where(rng.random(len(b)) < 0.7, a, "normal")
    return ty


def device(n, cols):
    d, t = stamps(n)
    ty = types(n)
    df = pd.DataFrame({"date": d, "time": t})
    att = ty != "normal"
    for c, kind in cols.items():
        if kind == "num":
            x = rng.normal(20, 5, n) + att * rng.normal(4, 2, n)
            df[c] = np.round(x, 3).astype(str)
        elif kind == "onoff":
            df[c] = np.where(rng.random(n) < 0.5 + 0.2 * att, " on", "off")
        elif kind == "bool_mixed":
            v = rng.random(n) < 0.5
            df[c] = np.where(rng.random(n) < 0.5, np.where(v, "true", "false"), np.where(v, "1", "0"))
    df.iloc[rng.choice(n, 20, replace=False), 2] = ""  # some empty sensor cells
    df["label"] = att.astype(int).astype(str)
    df["type"] = ty
    return df


def main(root):
    root = Path(root)
    specs = {
        "IoT_Fridge": {"fridge_temperature": "num", "temp_condition": "onoff"},
        "IoT_Garage_Door": {"door_state": "onoff", "sphone_signal": "bool_mixed"},
        "IoT_Thermostat": {"current_temperature": "num", "thermostat_status": "onoff"},
        "IoT_Weather": {"temperature": "num", "pressure": "num", "humidity": "num"},
    }
    p = root / "Processed_datasets" / "Processed_IoT_dataset"
    tt = root / "Train_Test_datasets" / "Train_Test_IoT_dataset"
    net = root / "Train_Test_datasets" / "Train_Test_Network_dataset"
    for d in (p, tt, net):
        d.mkdir(parents=True, exist_ok=True)
    for name, cols in specs.items():
        df = device(8000, cols)
        df.to_csv(p / f"{name}.csv", index=False)
        df.sample(3000, random_state=1).to_csv(tt / f"Train_Test_{name}.csv", index=False)
    pd.DataFrame({"src_ip": ["1.1.1.1"] * 100, "label": [0, 1] * 50,
                  "type": ["normal", "ddos"] * 50}).to_csv(net / "train_test_network.csv", index=False)
    (root / "Description_stats_datasets").mkdir(exist_ok=True)
    (root / "Description_stats_datasets" / "readme.txt").write_text("mock")
    (root / "Raw_datasets.zip").write_bytes(b"PK")
    print("mock written to", root)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/mock_toniot")


# ---------------------------------------------------------------- network ---
NET_COLS = ("ts,src_ip,src_port,dst_ip,dst_port,proto,service,duration,src_bytes,dst_bytes,conn_state,"
            "missed_bytes,src_pkts,src_ip_bytes,dst_pkts,dst_ip_bytes,dns_query,dns_qclass,dns_qtype,"
            "dns_rcode,dns_AA,dns_RD,dns_RA,dns_rejected,ssl_version,ssl_cipher,ssl_resumed,"
            "ssl_established,ssl_subject,ssl_issuer,http_trans_depth,http_method,http_uri,http_referrer,"
            "http_version,http_request_body_len,http_response_body_len,http_status_code,http_user_agent,"
            "http_orig_mime_types,http_resp_mime_types,weird_name,weird_addl,weird_notice,label,type").split(",")
NET_TYPES = ["normal", "backdoor", "ddos", "dos", "injection", "password", "ransomware", "scanning", "xss", "mitm"]


def net_rows(n, t0):
    ty = rng.choice(NET_TYPES, n, p=[.5, .06, .08, .08, .06, .06, .04, .08, .03, .01])
    att = ty != "normal"
    d = {c: np.array(["-"] * n, dtype=object) for c in NET_COLS}
    order = {t: i for i, t in enumerate(NET_TYPES)}
    d["ts"] = (t0 + np.array([order[t] for t in ty]) * 3600 * 6 * att + rng.integers(0, 20000, n)).astype(str)
    d["src_ip"] = np.where(att, "192.168.1." + pd.Series(ty).map(order).astype(str), "10.0.0." + rng.integers(1, 20, n).astype(str))
    d["src_port"] = rng.integers(1024, 65000, n).astype(str)
    d["dst_ip"] = "192.168.1." + rng.integers(1, 30, n).astype(str)
    svc = np.where(ty == "scanning", "-", rng.choice(["dns", "http", "ssl", "-"], n))
    d["dst_port"] = pd.Series(svc).map({"dns": "53", "http": "80", "ssl": "443", "-": "0"}).fillna("0").to_numpy()
    d["proto"] = np.where(svc == "dns", "udp", "tcp")
    d["service"] = svc
    base = pd.Series(ty).map(order).to_numpy()
    for c in ["duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts", "src_ip_bytes", "dst_ip_bytes"]:
        d[c] = np.round(rng.exponential(1 + base * 3, n), 3).astype(str)
    d["missed_bytes"] = np.zeros(n, int).astype(str)
    d["conn_state"] = np.where(ty == "scanning", "REJ", rng.choice(["SF", "S0", "OTH"], n))
    dns = svc == "dns"
    d["dns_query"] = np.where(dns, rng.choice(["a.com", "b.org", "evil.x"], n), "-")
    for c in ["dns_qclass", "dns_qtype", "dns_rcode"]:
        d[c] = np.where(dns, rng.integers(0, 3, n).astype(str), "0")
    for c in ["dns_AA", "dns_RD", "dns_RA", "dns_rejected"]:
        d[c] = np.where(dns, rng.choice(["T", "F"], n), "-")
    ssl = svc == "ssl"
    d["ssl_version"] = np.where(ssl, "TLSv12", "-")
    d["ssl_cipher"] = np.where(ssl, rng.choice(["A", "B"], n), "-")
    http = svc == "http"
    d["http_method"] = np.where(http, np.where(ty == "xss", "POST", "GET"), "-")
    d["http_uri"] = np.where(http, np.where(ty == "injection", "/q?id=1'", "/"), "-")
    for c in ["http_trans_depth", "http_request_body_len", "http_response_body_len", "http_status_code"]:
        d[c] = np.where(http, rng.integers(0, 500, n).astype(str), "0")
    d["label"] = att.astype(int).astype(str)
    d["type"] = ty
    return pd.DataFrame(d)[NET_COLS]


def make_network(root, n_files=3, rows=40000):
    root = Path(root)
    p = root / "Processed_datasets" / "Processed_Network_dataset"
    p.mkdir(parents=True, exist_ok=True)
    t0 = 1554000000
    for i in range(1, n_files + 1):
        df = net_rows(rows, t0 + i * 86400)
        if i == 2:
            df["extra_col"] = "x"  # mimic Network_dataset_6 extra column
        df.to_csv(p / f"Network_dataset_{i}.csv", index=False, encoding="utf-8-sig")
    tt = root / "Train_Test_datasets" / "Train_Test_Network_dataset"
    tt.mkdir(parents=True, exist_ok=True)
    src = pd.read_csv(p / "Network_dataset_1.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    src.drop(columns=["ts", "http_referrer"]).sample(5000, random_state=0).to_csv(
        tt / "train_test_network.csv", index=False, encoding="utf-8-sig")
    print("mock network written to", root)


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "--network":
    make_network(sys.argv[1])


# ------------------------------------------------------------------ UNSW-NB15 ---
UNSW_TYPES = ["", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance", "Analysis", "Backdoors",
              "Shellcode", "Worms"]


def make_unsw(root, n_files=4, rows=15000):
    """Headerless 49-column CSVs like UNSW-NB15_1..4.csv (+ NUSW-NB15_features.csv)."""
    import sys as _s
    _s.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from toniot_study.datasets import UNSW_COLUMNS
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    feat = pd.DataFrame({"No.": range(1, 50), "Name": [c if c != "ct_src_ltm" else "ct_src_ ltm"
                                                       for c in UNSW_COLUMNS], "Type ": "x"})
    feat.loc[feat.Name == "label", "Name"] = "Label"
    feat.to_csv(root / "NUSW-NB15_features.csv", index=False, encoding="latin-1")
    t0 = 1421927414
    for i in range(1, n_files + 1):
        n = rows
        ty = rng.choice(UNSW_TYPES, n, p=[.6, .12, .07, .06, .04, .04, .02, .02, .02, .01])
        k = pd.Series(ty).map({t: j for j, t in enumerate(UNSW_TYPES)}).to_numpy()
        att = ty != ""
        d = {}
        d["srcip"] = np.where(att, "175.45.176." + (k % 4).astype(str), "59.166.0." + rng.integers(0, 9, n).astype(str))
        d["sport"] = rng.integers(1024, 65000, n).astype(str)
        d["dstip"] = "149.171.126." + rng.integers(0, 19, n).astype(str)
        d["dsport"] = np.where(rng.random(n) < 0.02, "0x000b", rng.choice(["80", "53", "21", "111"], n))
        d["proto"] = rng.choice(["tcp", "udp", "unas"], n, p=[.6, .35, .05])
        d["state"] = np.where(k == 1, "INT", rng.choice(["FIN", "CON", "INT"], n))
        for c in ["dur", "sbytes", "dbytes", "sload", "dload", "sjit", "djit", "sintpkt", "dintpkt",
                  "tcprtt", "synack", "ackdat", "smeansz", "dmeansz"]:
            d[c] = np.round(rng.exponential(1 + k * 2, n), 4).astype(str)
        for c in ["sloss", "dloss", "spkts", "dpkts", "swin", "dwin", "stcpb", "dtcpb", "trans_depth",
                  "res_bdy_len"]:
            d[c] = rng.integers(0, 10 + k * 5, n).astype(str)
        d["sttl"] = np.where(att, "254", "31"); d["dttl"] = np.where(att, "252", "29")
        d["service"] = rng.choice(["-", "dns", "http", "ftp"], n)
        d["stime"] = (t0 + i * 3600 + k * 600 + rng.integers(0, 3000, n)).astype(str)
        d["ltime"] = d["stime"]
        d["is_sm_ips_ports"] = "0"
        d["ct_state_ttl"] = np.where(att, "2", "0")
        d["ct_flw_http_mthd"] = np.where(d["service"] == "http", "1", "")
        d["is_ftp_login"] = np.where(d["service"] == "ftp", "0", " ")
        d["ct_ftp_cmd"] = "0"
        for c in ["ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm",
                  "ct_dst_sport_ltm", "ct_dst_src_ltm"]:
            d[c] = rng.integers(1, 5 + k * 3, n).astype(str)
        d["attack_cat"] = np.where(rng.random(n) < 0.1, pd.Series(ty).str.pad(10), ty)  # padded variants
        d["label"] = att.astype(int).astype(str)
        df = pd.DataFrame(d)[UNSW_COLUMNS]
        df = pd.concat([df, df.sample(n // 5, random_state=i)])  # duplicates
        df.to_csv(root / f"UNSW-NB15_{i}.csv", index=False, header=False, encoding="latin-1")
    print("mock UNSW-NB15 written to", root)


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "--unsw":
    make_unsw(sys.argv[1])


# ---------------------------------------------------------------- CIC IoT-DIAD ---
DIAD_HDR = ['Flow ID', 'Src IP', 'Src Port', 'Dst IP', 'Dst Port', 'Protocol', 'Timestamp', 'Flow Duration', 'Total Fwd Packet', 'Total Bwd packets', 'Total Length of Fwd Packet', 'Total Length of Bwd Packet', 'Fwd Packet Length Max', 'Fwd Packet Length Min', 'Fwd Packet Length Mean', 'Fwd Packet Length Std', 'Bwd Packet Length Max', 'Bwd Packet Length Min', 'Bwd Packet Length Mean', 'Bwd Packet Length Std', 'Flow Bytes/s', 'Flow Packets/s', 'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min', 'Fwd IAT Total', 'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min', 'Bwd IAT Total', 'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min', 'Fwd PSH Flags', 'Bwd PSH Flags', 'Fwd URG Flags', 'Bwd URG Flags', 'Fwd Header Length', 'Bwd Header Length', 'Fwd Packets/s', 'Bwd Packets/s', 'Packet Length Min', 'Packet Length Max', 'Packet Length Mean', 'Packet Length Std', 'Packet Length Variance', 'FIN Flag Count', 'SYN Flag Count', 'RST Flag Count', 'PSH Flag Count', 'ACK Flag Count', 'URG Flag Count', 'CWR Flag Count', 'ECE Flag Count', 'Down/Up Ratio', 'Average Packet Size', 'Fwd Segment Size Avg', 'Bwd Segment Size Avg', 'Fwd Bytes/Bulk Avg', 'Fwd Packet/Bulk Avg', 'Fwd Bulk Rate Avg', 'Bwd Bytes/Bulk Avg', 'Bwd Packet/Bulk Avg', 'Bwd Bulk Rate Avg', 'Subflow Fwd Packets', 'Subflow Fwd Bytes', 'Subflow Bwd Packets', 'Subflow Bwd Bytes', 'FWD Init Win Bytes', 'Bwd Init Win Bytes', 'Fwd Act Data Pkts', 'Fwd Seg Size Min', 'Active Mean', 'Active Std', 'Active Max', 'Active Min', 'Idle Mean', 'Idle Std', 'Idle Max', 'Idle Min', 'Label']
DIAD_TREE = {"benign": ["BenignTraffic{}.pcap_Flow.csv"] * 2, "Mirai": ["Mirai-greeth_flood{}.pcap_Flow.csv"] * 3,
             "Recon/VulnerabilityScan": ["VulnerabilityScan{}.pcap_Flow.csv"], "brute_forece": ["DictionaryBruteForce{}.pcap_Flow.csv"],
             "ddos/DDoS ICMP Flood": ["DDoS-ICMP_Flood{}.pcap_Flow.csv"] * 2, "dos/DoS SYN Flood": ["DoS-SYN_Flood{}.pcap_Flow.csv"] * 2,
             "dos/DoS-TCP_Flood": ["DoS-TCP_Flood{}.pcap_Flow.csv"], "spoofing/ARP Spoofing": ["MITM-ArpSpoofing{}.pcap_Flow.csv"],
             "web_based/XSS": ["XSS{}.pcap_Flow.csv"]}


def make_diad(root, rows=3000):
    root = Path(root)
    t0 = pd.Timestamp("2023-12-01 09:00:00")
    for ci, (folder, names) in enumerate(DIAD_TREE.items()):
        d = root / folder; d.mkdir(parents=True, exist_ok=True)
        for j, nm in enumerate(names):
            p = d / nm.format(j if j else "")
            if folder == "dos/DoS-TCP_Flood":
                p.write_bytes(b""); continue  # empty file like the real one
            n = rows
            bg = rng.random(n) < (0.0 if folder == "benign" else 0.3)  # background in attack captures
            src = np.where(bg | (folder == "benign"), "192.168.137." + rng.integers(2, 40, n).astype(str), f"192.168.137.{200 + ci}")
            dst = np.where(bg | (folder == "benign"), "69.168.130." + rng.integers(1, 9, n).astype(str), "192.168.137.10")
            df = pd.DataFrame({c: np.round(rng.exponential(1 + ci * (~bg), n), 3).astype(str) for c in DIAD_HDR})
            df["Src IP"], df["Dst IP"] = src, dst
            df["Src Port"] = rng.integers(1024, 65000, n).astype(str)
            df["Dst Port"] = np.where(bg | (folder == "benign"), "443", rng.choice(["80", "22", "0"], n))
            df["Protocol"] = np.where(folder.startswith("ddos/DDoS ICMP"), "1", rng.choice(["6", "17"], n))
            df["Flow ID"] = df["Src IP"] + "-" + df["Dst IP"] + "-" + df["Src Port"] + "-" + df["Dst Port"] + "-" + df["Protocol"]
            ts = t0 + pd.Timedelta(hours=ci) + pd.to_timedelta(rng.integers(0, 3000, n), unit="s")
            df["Timestamp"] = ts.strftime("%m/%d/%Y %I:%M:%S %p")
            df.loc[df.sample(frac=0.02, random_state=j).index, "Flow Bytes/s"] = "Infinity"
            df.loc[df.sample(frac=0.01, random_state=j + 1).index, "Flow Packets/s"] = "NaN"
            df["Label"] = "NeedManualLabel"
            df = pd.concat([df, df.sample(n // 4, random_state=j)])  # CICFlowMeter-style duplicates
            df.to_csv(p, index=False)
    print("mock CIC IoT-DIAD written to", root)


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "--diad":
    make_diad(sys.argv[1])
