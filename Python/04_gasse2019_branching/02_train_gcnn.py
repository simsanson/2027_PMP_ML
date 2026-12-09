# -*- coding: utf-8 -*-
"""
02_train_gcnn.py - imitation learning of the Gasse (2019) GCNN branching policy.

Settings (as in Gasse 2019)
  - loss: softmax cross-entropy over the candidate set, target = best strong-branching candidate
  - Adam lr 1e-3, batch 32, 312 batches per epoch (random draw), lr x 0.2 after 10 epochs without validation
    improvement, early stop after 20, at most 500 epochs
  - validation metrics: acc@1, acc@5 (ties allowed: correct if the top k contain a candidate with the best SB score)
Input: samples/train/*.pkl.gz, samples/valid/*.pkl.gz  (01_collect_samples.py)
Output: checkpoints/gcnn_<tag>.pt, checkpoints/train_log_<tag>.csv
Usage
  python 02_train_gcnn.py --smoke          # 2 epochs on the smoke samples (functional check)
  python 02_train_gcnn.py                  # full training (one model for A+B+C, tag=all)
  python 02_train_gcnn.py --cls C --tag C  # per-class model (optional)
"""
import argparse
import glob
import gzip
import os
import pickle
import random
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from gasse_common import CKPT, SAMPLES, Normalizer, make_gcnn  # noqa: E402


def load_split(folder, cls=None):
    S = []
    for f in sorted(glob.glob(os.path.join(folder, "*.pkl.gz"))):
        name = os.path.basename(f)
        if cls and not name.startswith("gen" + cls.lower()):
            continue
        with gzip.open(f, "rb") as h:
            for s in pickle.load(h):
                if len(s["cand"]) >= 2:          # a single candidate gives no learning signal
                    S.append(s)
    return S


def collate(batch, norm, dev):
    import torch
    Cs, Rs, eis, evs, cands, best, scores = [], [], [], [], [], [], []
    co = ro = 0
    for s in batch:
        C, R, ev = norm(s["C"], s["R"], s["ev"])
        Cs.append(C); Rs.append(R); evs.append(ev)
        eis.append(s["ei"].astype(np.int64) + np.array([[ro], [co]]))
        cands.append(s["cand"] + co)
        best.append(s["best"]); scores.append(s["scores"])
        co += C.shape[0]; ro += R.shape[0]
    C = torch.as_tensor(np.concatenate(Cs, 0), dtype=torch.float32, device=dev)
    R = torch.as_tensor(np.concatenate(Rs, 0), dtype=torch.float32, device=dev)
    ev = torch.as_tensor(np.concatenate(evs, 0), dtype=torch.float32, device=dev)
    ei = torch.as_tensor(np.concatenate(eis, axis=1), dtype=torch.long, device=dev)
    nc = [len(c) for c in cands]
    K = max(nc)
    idx = np.zeros((len(batch), K), dtype=np.int64)
    mask = np.zeros((len(batch), K), dtype=bool)
    for b, c in enumerate(cands):
        idx[b, :len(c)] = c
        mask[b, :len(c)] = True
    return C, R, ei, ev, torch.as_tensor(idx, device=dev), torch.as_tensor(mask, device=dev), \
        torch.as_tensor(best, device=dev), scores


def run_batches(model, data, norm, dev, bs, opt=None):
    import torch
    import torch.nn.functional as F
    tot = n = a1 = a5 = 0.0
    for i in range(0, len(data), bs):
        batch = data[i:i + bs]
        C, R, ei, ev, idx, mask, best, scores = collate(batch, norm, dev)
        with torch.set_grad_enabled(opt is not None):
            out = model(C, R, ei, ev)
            logit = out[idx].masked_fill(~mask, -1e9)
            loss = F.cross_entropy(logit, best)
            if opt is not None:
                opt.zero_grad()
                loss.backward()
                opt.step()
        tot += loss.item() * len(batch)
        n += len(batch)
        if opt is None:
            top = torch.topk(logit, k=min(5, logit.shape[1]), dim=1).indices.cpu().numpy()
            for b, sc in enumerate(scores):
                good = sc >= sc.max() - 1e-9 * max(1.0, abs(sc.max()))
                t = [j for j in top[b] if j < len(sc)]
                a1 += float(good[t[0]])
                a5 += float(any(good[j] for j in t[:5]))
    return tot / n, a1 / n, a5 / n


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", default=None, help="train on one class A/B/C only (default: all)")
    ap.add_argument("--tag", default="all")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--epoch-batches", type=int, default=312)
    ap.add_argument("--max-epochs", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = os.path.join(SAMPLES, "smoke") if a.smoke else SAMPLES
    tr = load_split(os.path.join(root, "train"), a.cls)
    va = tr[: max(1, len(tr) // 5)] if a.smoke else load_split(os.path.join(root, "valid"), a.cls)
    if a.smoke:
        a.max_epochs, a.epoch_batches, a.tag = 2, 3, "smoke"
    print(f"{len(tr)} training samples, {len(va)} validation samples, device {dev}, mean candidates "
          f"{np.mean([len(s['cand']) for s in tr]):.1f}", flush=True)
    norm = Normalizer.fit(random.sample(tr, min(len(tr), 3000)))
    fc, fr = tr[0]["C"].shape[1], tr[0]["R"].shape[1]
    model = make_gcnn(fc, fr).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.2, patience=10)
    os.makedirs(CKPT, exist_ok=True)
    ck = os.path.join(CKPT, f"gcnn_{a.tag}.pt")
    logf = os.path.join(CKPT, f"train_log_{a.tag}.csv")
    if os.path.exists(logf):
        os.remove(logf)

    best, bad, t0 = np.inf, 0, time.time()
    for ep in range(1, a.max_epochs + 1):
        model.train()
        ep_data = random.sample(tr, min(len(tr), a.epoch_batches * a.bs))
        tl_, _, _ = run_batches(model, ep_data, norm, dev, a.bs, opt)
        model.eval()
        vl, v1, v5 = run_batches(model, va, norm, dev, 128)
        sched.step(vl)
        lr = opt.param_groups[0]["lr"]
        row = dict(epoch=ep, train_loss=tl_, valid_loss=vl, acc1=v1, acc5=v5, lr=lr, min=(time.time() - t0) / 60)
        pd.DataFrame([row]).to_csv(logf, mode="a", header=not os.path.exists(logf), index=False)
        flag = ""
        if vl < best - 1e-4:
            best, bad, flag = vl, 0, " *"
            torch.save(dict(state=model.state_dict(), fc=fc, fr=fr, norm=norm.s, args=vars(a), epoch=ep,
                            valid_loss=vl, acc1=v1, acc5=v5), ck)
        else:
            bad += 1
        print(f"epoch {ep:3d} train {tl_:.4f} valid {vl:.4f} acc@1 {v1:.3f} acc@5 {v5:.3f} lr {lr:.1e} "
              f"{row['min']:.1f} min{flag}", flush=True)
        if bad >= 20:
            print("early stop (no improvement for 20 epochs)")
            break
    print(f"=== done: best validation loss {best:.4f} -> {ck} ===")


if __name__ == "__main__":
    main()
