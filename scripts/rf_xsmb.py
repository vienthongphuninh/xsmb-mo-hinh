"""Random Forest cho lô XSMB, walk-forward (chỉ học từ các kỳ TRƯỚC ngày đoán).
Dùng: python3 rf_xsmb.py <thư mục ketqua> <thư mục lichsu> <rf.json hiện có | -> <file ra> [full] [sig8]
- Đọc kết quả từ các file JSON xuất bởi ArtifactData (ketqua/<date>.json, lichsu/<YYYY-MM>.json).
- Mặc định chỉ tính các ngày (từ START) chưa có trong doc và kỳ tới; thêm "full" để tính lại toàn bộ.
- Thêm "sig8" để chỉ dùng 8 tín hiệu cơ bản (bản demo so sánh, lưu ở doc "rf8").
- Mỗi ngày lưu 10 số xếp theo xác suất (trang dùng 4 số đầu, 3 con lô dùng 3 số đầu).
- Ghi file ra: {"days":{date:[10 số]}, "last", "next", "model", "updated"}
"""
import json, glob, os, sys, datetime
import numpy as np
from sklearn.ensemble import RandomForestClassifier

START, RETRAIN, WIN, MIN_T = "2024-10-31", 30, 365, 130
kq_dir, ls_dir, doc_path, out_path = sys.argv[1:5]
full = "full" in sys.argv[5:]
SIG8 = "sig8" in sys.argv[5:]
# 8 tín hiệu cơ bản: tần suất 7/30/60 kỳ, gan, nháy hôm qua, đầu số, đuôi số, Markov
COLS = [0, 2, 3, 5, 6, 8, 9, 10] if SIG8 else list(range(16))

M = {}
for f in glob.glob(os.path.join(ls_dir, "*.json")):
    for r in json.load(open(f)).get("days", []):
        if r.get("date"): M[r["date"]] = r
for f in glob.glob(os.path.join(kq_dir, "*.json")):
    r = json.load(open(f))
    if r.get("date"): M[r["date"]] = r
dates = sorted(M)
T = len(dates)
K = ["db", "g1", "g2", "g3", "g4", "g5", "g6", "g7"]
C = np.zeros((T, 100), np.float32)          # số nháy mỗi số mỗi kỳ
DB = np.full(T, -1)
for t, d in enumerate(dates):
    for k in K:
        for x in M[d].get(k, []):
            C[t, int(str(x)[-2:])] += 1
    if M[d].get("db"): DB[t] = int(str(M[d]["db"][0])[-2:])
Y = (C > 0).astype(np.int8)
wday = [datetime.date.fromisoformat(d).weekday() for d in dates]
N = np.arange(100); REV = (N % 10) * 10 + N // 10


def feats(t):
    """16 tín hiệu cho 100 số, chỉ dùng các kỳ < t."""
    s = lambda w: C[max(0, t - w):t].sum(0) / (0.27 * min(w, t))
    gap = np.full(100, 60.0)
    for n in range(100):
        nz = np.nonzero(Y[max(0, t - 60):t, n])[0]
        if len(nz): gap[n] = t - (max(0, t - 60) + nz[-1]) - 1
    f30 = C[t - 30:t].sum(0)
    head = np.array([f30[(N // 10) == h].sum() for h in range(10)])[N // 10] / 81
    tail = np.array([f30[(N % 10) == u].sum() for u in range(10)])[N % 10] / 81
    prev = Y[t - 1].astype(bool)              # Markov: số nào hay về sau các lô hôm trước
    lo, hi = max(1, t - 240), t - 1
    if prev.any() and hi > lo:
        A = Y[lo - 1:hi - 1][:, prev].astype(np.float32); B = Y[lo:hi].astype(np.float32)
        mk = (A.T @ B).sum(0) / max(1.0, A.sum()) / 0.238
    else:
        mk = np.ones(100)
    wd = (wday[t] if t < T else (wday[T - 1] + 1) % 7)
    same = [i for i in range(t - 1, -1, -1) if wday[i] == wd][:8]
    sw = C[same].sum(0) / (0.27 * max(1, len(same)))
    dbh = np.zeros(100); d60 = DB[max(0, t - 60):t]
    for v in d60[d60 >= 0]: dbh[v // 10 * 10:(v // 10 + 1) * 10] += 1; dbh[N % 10 == v % 10] += 1
    nb = (np.roll(f30, 1) + np.roll(f30, -1)) / 16.2
    return np.stack([s(7), s(14), s(30), s(60), s(120), gap / 30, C[t - 1], C[t - 2], head, tail,
                     mk, sw, f30[REV] / 8.1, dbh / 12, nb, (gap == 0) & (C[t - 2] > 0)], 1).astype(np.float32)


cache = {}
def F(t):
    if t not in cache: cache[t] = feats(t)[:, COLS]
    return cache[t]

def train(end):
    t0 = max(MIN_T - 60, end - WIN)
    X = np.concatenate([F(t) for t in range(t0, end)]); y = np.concatenate([Y[t] for t in range(t0, end)])
    m = RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=50, n_jobs=-1, random_state=0)
    return m.fit(X, y)

doc = {"days": {}}
if not full and doc_path != "-" and os.path.exists(doc_path):
    doc = json.load(open(doc_path)); doc.setdefault("days", {})
targets = [t for t in range(T) if dates[t] >= START and t >= MIN_T and dates[t] not in doc["days"]]
nxt = (datetime.date.fromisoformat(dates[-1]) + datetime.timedelta(days=1)).isoformat()
doc["days"].pop(nxt, None)
model, last = None, -10 ** 9
for t in targets + [T]:
    if model is None or t - last >= RETRAIN or t == T:
        model, last = train(t), t
    p = model.predict_proba(F(t))[:, 1]
    top = [f"{n:02d}" for n in np.argsort(-p, kind="stable")[:10]]
    d = dates[t] if t < T else nxt
    doc["days"][d] = top
    print(d, " ".join(top[:4]), flush=True)

doc["days"] = dict(sorted(doc["days"].items()))
doc["last"], doc["next"] = dates[-1], nxt
doc["model"] = f"RandomForest 200 cây, {len(COLS)} tín hiệu, học lại mỗi 30 kỳ (walk-forward)"
doc["updated"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
json.dump(doc, open(out_path, "w"), ensure_ascii=False)
print("ok", len(doc["days"]), "ngày")
