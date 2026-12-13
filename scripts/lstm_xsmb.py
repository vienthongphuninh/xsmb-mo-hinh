"""LSTM kiểu GitHub (YuValeryc/XSMB-Prediction) cho XSMB, walk-forward.
Dùng: python3 lstm_xsmb.py <thư mục ketqua> <thư mục lichsu> <lstm.json hiện có hoặc -> <file ra> [ngày bắt đầu]
- Đọc kết quả từ các file JSON xuất bởi ArtifactData (ketqua/<date>.json, lichsu/<YYYY-MM>.json).
- Với mỗi ngày (có kết quả, từ ngày bắt đầu) chưa có trong doc và cho kỳ tới: học từ các kỳ TRƯỚC ngày đó rồi đoán.
- Ghi file ra: {"days":{date:[10 số, xếp theo điểm]}}, "model":..., "updated_at":...}
"""
import json, glob, os, sys, datetime
import numpy as np, torch, torch.nn as nn

W, RETRAIN = 30, 30
kq_dir, ls_dir, doc_path, out_path = sys.argv[1:5]
start = sys.argv[5] if len(sys.argv) > 5 else "2025-01-01"

M = {}
for f in glob.glob(os.path.join(ls_dir, "*.json")):
    for r in json.load(open(f)).get("days", []):
        if r.get("date"): M[r["date"]] = r
for f in glob.glob(os.path.join(kq_dir, "*.json")):
    r = json.load(open(f))
    if r.get("date"): M[r["date"]] = r
dates = sorted(M)
T = len(dates)
X = np.zeros((T, 100), np.float32)
for t, d in enumerate(dates):
    for k in ["db", "g1", "g2", "g3", "g4", "g5", "g6", "g7"]:
        for x in M[d].get(k, []):
            X[t, int(str(x)[-2:])] = 1

doc = {"days": {}}
if doc_path != "-" and os.path.exists(doc_path):
    doc = json.load(open(doc_path))
    doc.setdefault("days", {})


class L(nn.Module):  # 2 tầng LSTM 128-64, dropout 0.3, Dense 32 ReLU, Dense 100 sigmoid
    def __init__(s):
        super().__init__()
        s.l1 = nn.LSTM(100, 128, batch_first=True); s.l2 = nn.LSTM(128, 64, batch_first=True)
        s.d = nn.Dropout(.3); s.f = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 100))
    def forward(s, x):
        x, _ = s.l1(x); x = s.d(x); x, _ = s.l2(x); return s.f(s.d(x[:, -1]))


def train(end):  # học từ các kỳ 0..end-1, 50 epoch, batch 32, 10% kiểm định, dừng sớm sau 5 epoch
    torch.manual_seed(0); np.random.seed(0)
    idx = np.arange(W, end)
    xs = torch.tensor(np.stack([X[i - W:i] for i in idx])); ys = torch.tensor(X[idx])
    v = int(len(idx) * .9); m = L(); opt = torch.optim.Adam(m.parameters(), 1e-3); lf = nn.BCEWithLogitsLoss()
    best, bad, bs = 9e9, 0, None
    for ep in range(50):
        m.train(); p = torch.randperm(v)
        for b in range(0, v, 32):
            j = p[b:b + 32]; opt.zero_grad(); lf(m(xs[j]), ys[j]).backward(); opt.step()
        m.eval()
        with torch.no_grad(): vl = lf(m(xs[v:]), ys[v:]).item()
        if vl < best - 1e-4: best, bad, bs = vl, 0, {k: x.clone() for k, x in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 5: break
    m.load_state_dict(bs); m.eval(); return m


def next_day(d):
    return (datetime.date.fromisoformat(d) + datetime.timedelta(days=1)).isoformat()

targets = [t for t in range(T) if dates[t] >= start and dates[t] not in doc["days"] and t > 200]
need_next = next_day(dates[-1])
model, last = None, -10**9
for t in targets + [T]:
    if model is None or t - last >= RETRAIN or t == T:
        model, last = train(t), t
    with torch.no_grad():
        s = torch.sigmoid(model(torch.tensor(X[t - W:t][None])))[0].numpy()
    top = [f"{n:02d}" for n in np.argsort(-s, kind="stable")[:10]]
    d = dates[t] if t < T else need_next
    doc["days"][d] = top
    print(d, " ".join(top), flush=True)

doc["model"] = "LSTM 2 tầng (128-64), cửa sổ 30 kỳ, như YuValeryc/XSMB-Prediction; học lại mỗi 30 kỳ, chỉ dùng dữ liệu trước ngày đoán"
doc["updated_at"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
doc["days"] = dict(sorted(doc["days"].items()))
json.dump(doc, open(out_path, "w"), ensure_ascii=False)
print("ok", len(doc["days"]), "ngày")
