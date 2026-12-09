"""
01_quick_compare.py - compares two decoders on (100,15) with the same short training budget (~15 min).

Usage:
    python 01_quick_compare.py
Comparison (both 50 epochs x 50 batches x 256, per-batch lr decay as in the paper):
    literal     : eqs. (11)-(15) of the paper as written (context = mean embedding of the unselected nodes)
    state_aware : the same model + state s_t=(C_t,F_t,OBJ_t) (nearest-facility distance of every node, current objective)
Output: results/quick_compare.csv
"""
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from wang_gat import train  # noqa: E402
from train_all import evaluate_A, DEVICE, RES, log  # noqa: E402

rows = []
for name, kw in (("literal", dict(state_aware=False)), ("state_aware", dict(state_aware=True))):
    t0 = time.time()
    model, hist = train(100, 15, 20, epochs=50, batches_per_epoch=50, batch_size=256, device=DEVICE,
                        ckpt_dir=None, tag=f"Q_{name}", log=log, model_kwargs=kw, decay_every_batches=500)
    df = evaluate_A(model, 100, 15, 20)
    rows.append(dict(variant=name, train_min=round((time.time() - t0) / 60, 1),
                     val_greedy_ep10=round(hist[9]["val_greedy"], 3), val_greedy_ep25=round(hist[24]["val_greedy"], 3),
                     val_best=round(hist[-1]["baseline_val"], 3), random_gap=round(df.random_gap.mean(), 2),
                     greedy_gap=round(df.greedy_gap.mean(), 2), sample_gap=round(df.sample_gap.mean(), 2)))
    log(f"[quick] {rows[-1]}")
out = pd.DataFrame(rows)
out.to_csv(os.path.join(RES, "quick_compare.csv"), index=False)
print(out.to_string(index=False))
