"""
02_ablation_literal.py - trains the literal decoder under the same conditions as state_aware (100 x 250, per-batch lr decay).

Purpose: isolate the effect of the state_aware decoder from the change of the lr-decay schedule (ablation).
Targets: (100,15) - comparable with Table 2 of the paper, (100,33) - the size with the largest difference. About 2 h 10 min.
Usage:
    python 02_ablation_literal.py
Output: results/ablation_literal.csv, checkpoints/wang_<tag>_LIT.pt
"""
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from wang_gat import train  # noqa: E402
from train_all import evaluate_A, DEVICE, RES, CKPT, EPOCHS, BATCHES, BATCH_SIZE, DECAY_EVERY, log  # noqa: E402

rows = []
for stage, n, p in (("A", 100, 15), ("B", 100, 33)):
    tag = f"{stage}_n{n}_p{p}_LIT"
    t0 = time.time()
    model, hist = train(n, p, 20, epochs=EPOCHS, batches_per_epoch=BATCHES, batch_size=BATCH_SIZE, device=DEVICE,
                        ckpt_dir=CKPT, tag=tag, log=log, model_kwargs=dict(state_aware=False),
                        decay_every_batches=DECAY_EVERY)
    pd.DataFrame(hist).to_csv(os.path.join(RES, f"train_{tag}.csv"), index=False)
    row = dict(tag=tag, n=n, p=p, train_min=round((time.time() - t0) / 60, 1),
               val_best=round(hist[-1]["baseline_val"], 4))
    if p == 15:
        df = evaluate_A(model, n, p, 20)
        df.to_csv(os.path.join(RES, f"eval_{tag}.csv"), index=False)
        row.update(greedy_gap=round(df.greedy_gap.mean(), 2), sample_gap=round(df.sample_gap.mean(), 2))
    rows.append(row)
    log(f"[ablation] {row}")
pd.DataFrame(rows).to_csv(os.path.join(RES, "ablation_literal.csv"), index=False)
log("=== ablation_literal finished ===")
