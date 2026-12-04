"""Song-level teacher for distillation (cluster only): pretrained models -> song embeddings -> genre probe -> soft labels.

  python ml/teacher.py embed    GPU: MERT-v1-95M (12+1 layers, mean over time) and AST (AudioSet) embeddings, mean over
                                up to 8 x 10 s chunks spread over each song. Full songs are streamed again (~67 GB, not kept).
  python ml/teacher.py probe    softmax / MLP probes on the embeddings. Training songs get OUT-OF-FOLD logits (5 folds,
                                grouped by FMA artist; GTZAN has no artist ids so its folds are by song), so the soft label
                                of a song never comes from a probe trained on that song or artist. The probe is chosen by
                                validation score. Writes <cache>/teacher/logits.npz and ml/results/teacher.json.

MERT: m-a-p/MERT-v1-95M (CC BY-NC 4.0: non-commercial), loaded as a plain HubertModel (no remote code).
AST: MIT/ast-finetuned-audioset-10-10-0.4593. Both downloaded to node-local disk (HF_HOME).
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ML = Path(__file__).resolve().parent
sys.path.insert(0, str(ML))
MERT_REPO, MERT_REV = "m-a-p/MERT-v1-95M", "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5"
AST_REPO = "MIT/ast-finetuned-audioset-10-10-0.4593"
PART = 256


def tdir():
    from aieq.config import WORK_DIR
    return Path(os.environ.get("AIEQ_TEACHER_DIR", Path(WORK_DIR) / "cache" / "teacher"))   # shared disk, not the node-local copy


def catalog():
    """Every song: dict(id, kind, path or track_id, label, split, group)."""
    from aieq import fullsong
    from aieq.config import GENRES
    from aieq.data import make_splits
    from aieq.fma import FMA_DIR
    out = []
    for split, items in make_splits("filtered").items():
        for path, label in items:
            k = f"{path.parent.name}/{path.name}"
            out.append(dict(id=f"gtzan:{k}", kind="gtzan", path=str(path), label=int(label), split=split, group=f"gtzan:{k}"))
    for s in json.loads((FMA_DIR / "selection.json").read_text()):
        if fullsong.artist_split(s["artist"]) != "train":
            continue
        out.append(dict(id=f"fma30:{s['track_id']:06d}", kind="fma30", path=str(FMA_DIR / "audio" / f"{s['track_id']:06d}.mp3"),
                        label=GENRES.index(s["genre"]), split="train", group=f"a{s['artist']}"))
    for s in fullsong.load_index():
        out.append(dict(id=f"full:{s['track_id']:06d}", kind="full", track_id=s["track_id"], label=s["label"],
                        split=s["split"], group=f"a{s['artist']}"))
    return out


class Audio:
    """Map-style dataset: song -> (index, chunks at 24 kHz, AST features) or None on failure."""

    def __init__(self, items, infos, tmp, chunk_s=10, max_chunks=8):
        self.items, self.infos, self.tmp, self.cs, self.mc = items, infos, tmp, chunk_s, max_chunks
        self.fe = None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import librosa
        from transformers import ASTFeatureExtractor
        if self.fe is None:
            self.fe = ASTFeatureExtractor()
        it, path, tmp = self.items[i], None, None
        try:
            path = it.get("path")
            if it["kind"] == "full":
                from aieq.fullsong import FULL_URL
                from aieq.remotezip import fetch_member
                tid = it["track_id"]
                data, _ = fetch_member(FULL_URL, self.infos[f"fma_full/{tid // 1000:03d}/{tid:06d}.mp3"])
                fd, tmp = tempfile.mkstemp(suffix=".mp3", dir=self.tmp)
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                path = tmp
            y, _ = librosa.load(path, sr=24000, mono=True)
            n = self.cs * 24000
            if len(y) < n:
                y = np.pad(y, (0, n - len(y)))
            k = min(self.mc, max(1, len(y) // n))
            st = np.linspace(0, len(y) - n, k).astype(int)
            ch = np.stack([y[s:s + n] for s in st])
            ast = self.fe([librosa.resample(c, orig_sr=24000, target_sr=16000) for c in ch], sampling_rate=16000,
                          return_tensors="np")["input_values"].astype(np.float32)
            ch = (ch - ch.mean(1, keepdims=True)) / (ch.std(1, keepdims=True) + 1e-7)      # Wav2Vec2FeatureExtractor normalization
            return i, ch.astype(np.float32), ast
        except Exception as e:
            print(f"  skip {it['id']}: {type(e).__name__}: {e}", flush=True)
            return i, None, None
        finally:
            if tmp and os.path.exists(tmp):
                os.unlink(tmp)


def load_mert(device):
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import HubertConfig, HubertModel
    c = json.load(open(hf_hub_download(MERT_REPO, "config.json", revision=MERT_REV)))
    cfg = HubertConfig(**{k: v for k, v in c.items() if k not in ("architectures", "auto_map", "model_type", "torch_dtype", "transformers_version")})
    sd = torch.load(hf_hub_download(MERT_REPO, "pytorch_model.bin", revision=MERT_REV), map_location="cpu", weights_only=True)
    sd = {k.replace("conv.weight_g", "conv.parametrizations.weight.original0")
           .replace("conv.weight_v", "conv.parametrizations.weight.original1"): v for k, v in sd.items()}
    m = HubertModel(cfg)
    m.load_state_dict(sd, strict=True)
    return m.eval().to(device)


def embed(a):
    import torch
    from transformers import ASTModel
    from aieq.fullsong import FULL_URL
    from aieq.remotezip import open_remote_zip
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    items = catalog()
    if a.limit:                                          # smoke test: a few songs of each kind (use AIEQ_TEACHER_DIR=<tmp>)
        items = [c for k in ("gtzan", "fma30", "full") for c in [x for x in items if x["kind"] == k][:a.limit]]
    tdir().mkdir(parents=True, exist_ok=True)
    z, _ = open_remote_zip(FULL_URL, block=1 << 22)
    infos = {i.filename: i for i in z.infolist() if i.filename.endswith(".mp3")}
    mert, ast = load_mert(dev), ASTModel.from_pretrained(AST_REPO).eval().to(dev)
    print(f"{len(items)} songs on {dev}", flush=True)
    for p0 in range(0, len(items), PART):
        f = tdir() / f"emb_{p0 // PART:03d}.npz"
        if f.exists():
            continue
        part = items[p0:p0 + PART]
        dl = torch.utils.data.DataLoader(Audio(part, infos, a.tmp), batch_size=None, num_workers=a.workers)
        ids, M, A = [], [], []
        for i, ch, af in dl:
            if ch is None:
                continue
            with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                hs = mert(torch.as_tensor(ch).to(dev), output_hidden_states=True).hidden_states
                m = torch.stack([h.float().mean((0, 1)) for h in hs])                         # (13, 768)
                q = ast(torch.as_tensor(af).to(dev)).pooler_output.float().mean(0)
            ids.append(part[i]["id"]); M.append(m.cpu().numpy().astype(np.float32)); A.append(q.cpu().numpy())
        np.savez(f.with_suffix(".tmp.npz"), ids=np.array(ids), mert=np.stack(M), ast=np.stack(A))
        f.with_suffix(".tmp.npz").rename(f)
        print(f"  {min(p0 + PART, len(items))}/{len(items)} songs", flush=True)


def fit_probe(X, y, seed=0, hidden=256, epochs=40, wd=1e-2, lr=1e-3):
    """Class-balanced MLP probe (hidden=0: linear). Returns a function X -> logits."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from aieq.guard import require_fit
    require_fit("fit the teacher probe")
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mu, sd = X.mean(0), X.std(0) + 1e-6
    T = lambda Z: torch.as_tensor((Z - mu) / sd, dtype=torch.float32, device=dev)
    xt, yt = T(X), torch.as_tensor(y, device=dev)
    w = 1.0 / torch.bincount(yt, minlength=10).clamp(min=1).float(); w = w / w[yt].mean()
    net = nn.Sequential(nn.Dropout(0.2), nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Dropout(0.5), nn.Linear(hidden, 10)) if hidden \
        else nn.Linear(X.shape[1], 10)
    net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * (len(xt) // 256 + 1)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        b = torch.randint(len(xt), (256,), device=dev)
        loss = F.cross_entropy(net(xt[b]), yt[b], weight=w, label_smoothing=0.1)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval()
    def predict(Z):
        with torch.no_grad():
            return net(T(Z)).cpu().numpy()
    return predict


def probe(a):
    from aieq.guard import require_fit
    require_fit("fit the teacher probe")
    cat = {c["id"]: c for c in catalog()}
    ids, M, A = [], [], []
    for f in sorted(tdir().glob("emb_*.npz")):
        if ".tmp" in f.name:
            continue
        d = np.load(f); ids += [str(x) for x in d["ids"]]; M.append(d["mert"]); A.append(d["ast"])
    M, A = np.concatenate(M), np.concatenate(A)
    keep = [i for i, x in enumerate(ids) if x in cat]
    ids, M, A = [ids[i] for i in keep], M[keep], A[keep]
    C = [cat[x] for x in ids]
    y = np.array([c["label"] for c in C]); split = np.array([c["split"] for c in C]); kind = np.array([c["kind"] for c in C])
    grp = np.unique([c["group"] for c in C], return_inverse=True)[1]
    feats = {"mert_mean": M.mean(1), "mert_L5": M[:, 5], "mert_L8": M[:, 8], "mert_L11": M[:, 11], "ast": A,
             "mert_mean+ast": np.concatenate([M.mean(1), A], 1),
             "mert_L5+L8+L11+ast": np.concatenate([M[:, 5], M[:, 8], M[:, 11], A], 1)}
    tr = split == "train"
    def score(L):
        r = {}
        for k in ("gtzan", "full"):
            for s in ("val", "test"):
                m = (kind == k) & (split == s)
                p = L[m].argmax(1); yy = y[m]
                r[f"{k}_{s}_acc"] = float((p == yy).mean())
                r[f"{k}_{s}_bal"] = float(np.mean([(p[yy == c] == c).mean() for c in np.unique(yy)]))
        r["val_score"] = (r["gtzan_val_acc"] + r["full_val_bal"]) / 2
        return r
    res, logits = {}, {}
    for name, X in feats.items():
        for hidden in (0, 256):
            L = np.mean([fit_probe(X[tr], y[tr], seed=s, hidden=hidden)(X) for s in range(3)], 0)
            key = f"{name}/{'mlp' if hidden else 'linear'}"
            res[key] = score(L); logits[key] = (X, hidden, L)
            print(key, {k: round(v, 3) for k, v in res[key].items() if "test" not in k}, flush=True)
    best = max(res, key=lambda k: res[k]["val_score"])
    X, hidden, L = logits[best]
    L = L.copy()
    fold = np.random.default_rng(0).permutation(grp.max() + 1)[grp] % 5
    oof = np.zeros_like(L)
    for f in range(5):
        te = fold == f
        oof[te] = np.mean([fit_probe(X[tr & ~te], y[tr & ~te], seed=s, hidden=hidden)(X[te]) for s in range(3)], 0)
    L[tr] = oof[tr]
    info = {"best": best, "probes": res, "songs": len(ids),
            "oof_train_acc": {k: float((oof[tr & (kind == k)].argmax(1) == y[tr & (kind == k)]).mean()) for k in ("gtzan", "fma30", "full")}}
    np.savez(tdir() / "logits.npz", ids=np.array(ids), logits=L.astype(np.float32))
    (ML / "results").mkdir(exist_ok=True)
    (ML / "results" / "teacher.json").write_text(json.dumps(info, indent=1))
    print("best by validation:", best, {k: round(v, 3) for k, v in res[best].items()}, "| OOF train acc", info["oof_train_acc"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["embed", "probe"])
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    {"embed": embed, "probe": probe}[a.cmd](a)
