"""Chạy mô hình XSMB miễn phí trên GitHub Actions.
1. Tải kết quả XSMB (bộ dữ liệu công khai khiemdoan/vietnam-lottery-xsmb-analysis + tab KQ_tudong của Sheet "Về Đích").
2. Chạy đúng các script Random Forest và LSTM cũ của trang Sổ Kết Quả (không sửa).
3. Tính các cột của Cầu 4 giống trang (2 con đầu, chống lặp 5 kỳ, ngẫu nhiên đối chứng)
   và ghi ra docs/models.json để Apps Script trong Google Sheet đọc.
"""
import csv, io, json, os, subprocess, sys, urllib.request, datetime

DATA_URL = "https://raw.githubusercontent.com/khiemdoan/vietnam-lottery-xsmb-analysis/main/data/xsmb.csv"
FROM = os.environ.get("XSMB_FROM", "2024-01-01")   # dữ liệu dùng để học
KEEP = os.environ.get("XSMB_KEEP", "2026-10-01")   # số ngày ghi ra models.json
W_ANTI = 5
ROOT = os.path.dirname(os.path.abspath(__file__))
WK = os.path.join(ROOT, "work"); KQ = os.path.join(WK, "ketqua"); LS = os.path.join(WK, "lichsu")
ST = os.path.join(ROOT, "state"); OUT = os.path.join(ROOT, "docs")
for d in (KQ, LS, ST, OUT): os.makedirs(d, exist_ok=True)


SHEET_URL = ("https://docs.google.com/spreadsheets/d/17bmlxyBYSpb6SMvMRdR8AHwFamiyIS-rYiTNly7vhig"
             "/export?format=csv&gid=286909367")   # tab KQ_tudong của Sheet "Về Đích" (có ngay tối hôm quay)
LEN = [5] * 10 + [4] * 10 + [3] * 3 + [2] * 4


def _get(url):
    try:
        return urllib.request.urlopen(url, timeout=60).read().decode("utf-8")
    except Exception as e:
        print("không đọc được", url, e, flush=True)
        return ""


def load_rows():
    src = os.environ.get("XSMB_CSV")
    texts = [open(src, encoding="utf-8").read() if src else _get(DATA_URL)]
    if not src: texts.append(_get(SHEET_URL))           # Sheet ghi đè/bổ sung kỳ mới nhất
    M = {}
    for raw in texts:
        for r in csv.reader(io.StringIO(raw)):
            if len(r) < 28 or len(r[0]) != 10 or r[0][4] != "-" or r[0] < FROM: continue
            v = [x.strip() for x in r[1:28]]
            if not all(x.isdigit() for x in v): continue
            v = [x.zfill(LEN[k]) for k, x in enumerate(v)]
            M[r[0]] = {"date": r[0], "db": [v[0]], "g1": [v[1]], "g2": v[2:4], "g3": v[4:10],
                       "g4": v[10:14], "g5": v[14:20], "g6": v[20:23], "g7": v[23:27]}
    return [M[d] for d in sorted(M)]


def run(script, *args):
    cmd = [sys.executable, "-I", os.path.join(ROOT, "scripts", script), KQ, LS, *args]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


# ---- ngẫu nhiên đối chứng: giống hệt ssHash/ssRng/ssPick2 trên trang ----
def ss_hash(s):
    h = 2166136261
    for ch in s:
        h ^= ord(ch); h = (h * 16777619) & 0xFFFFFFFF
    return h

def ss_rng(seed):
    a = [seed & 0xFFFFFFFF]
    def imul(x, y): return ((x & 0xFFFFFFFF) * (y & 0xFFFFFFFF)) & 0xFFFFFFFF
    def nxt():
        a[0] = (a[0] + 0x6D2B79F5) & 0xFFFFFFFF
        t = a[0]
        t = imul(t ^ (t >> 15), t | 1)
        t ^= (t + imul(t ^ (t >> 7), t | 61)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296
    return nxt

def ss_pick2(r):
    a = int(r() * 100); b = int(r() * 99)
    if b >= a: b += 1
    return [f"{a:02d}", f"{b:02d}"]


def anti(dates, src):
    """Chống lặp W kỳ: theo thứ hạng top 10, bỏ số đã chọn trong W kỳ trước (giống trang)."""
    P, hist = {}, []
    for d in dates:
        L = src.get(d)
        if not (isinstance(L, list) and len(L) >= 2): continue
        L = [f"{int(x):02d}" for x in L[:10]]
        used = {x for pk in hist[-W_ANTI:] for x in pk}
        pk = [x for x in L if x not in used][:2]
        if len(pk) < 2: pk = (pk + [x for x in L if x not in pk])[:2]
        P[d] = pk; hist.append(pk)
    return P


def main():
    rows = load_rows()
    mj = os.path.join(OUT, "models.json")
    if os.path.exists(mj) and os.environ.get("XSMB_FORCE") != "1":
        old = json.load(open(mj))
        if old.get("last") == rows[-1]["date"] and old.get("lstm_ok"):
            print("Chưa có kỳ mới (mới nhất", rows[-1]["date"], ") — không cần chạy lại."); return
    for f in os.listdir(KQ): os.remove(os.path.join(KQ, f))
    for r in rows: json.dump(r, open(os.path.join(KQ, r["date"] + ".json"), "w"))
    print("kết quả:", len(rows), "kỳ, mới nhất", rows[-1]["date"], flush=True)

    rf_doc, ls_doc = os.path.join(ST, "rf.json"), os.path.join(ST, "lstm.json")
    run("rf_xsmb.py", rf_doc if os.path.exists(rf_doc) else "-", rf_doc)
    if os.environ.get("XSMB_NO_LSTM") != "1":
        run("lstm_xsmb.py", ls_doc if os.path.exists(ls_doc) else "-", ls_doc)
    rf = json.load(open(rf_doc)).get("days", {})
    ls = json.load(open(ls_doc)).get("days", {}) if os.path.exists(ls_doc) else {}

    nxt = (datetime.date.fromisoformat(rows[-1]["date"]) + datetime.timedelta(days=1)).isoformat()
    dates = [r["date"] for r in rows] + [nxt]
    rfa, lsa = anti(dates, rf), anti(dates, ls)
    two = lambda L: [f"{int(x):02d}" for x in L[:2]] if isinstance(L, list) and len(L) >= 2 else None
    days = {}
    for d in dates:
        if d < KEEP: continue
        e = {}
        if two(rf.get(d)): e["rf"] = two(rf[d]); e["rf10"] = rf[d][:10]; e["rfa"] = rfa[d]
        if two(ls.get(d)): e["ls"] = two(ls[d]); e["ls10"] = ls[d][:10]; e["lsa"] = lsa[d]
        if "rf" in e: e["rnd"] = ss_pick2(ss_rng(ss_hash("ctl|" + d)))
        if e: days[d] = e
    out = {"updated": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "last": rows[-1]["date"], "next": nxt, "lstm_ok": bool(ls), "anti_window": W_ANTI, "days": days}
    json.dump(out, open(os.path.join(OUT, "models.json"), "w"), ensure_ascii=False, indent=0)
    print("ghi docs/models.json:", len(days), "ngày; kỳ tới", nxt, days.get(nxt))


if __name__ == "__main__":
    main()
