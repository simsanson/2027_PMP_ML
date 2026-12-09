# -*- coding: utf-8 -*-
"""
03_export_numpy.py - checkpoints/gcnn_<tag>.pt -> gcnn_<tag>.npz (evaluation runs without torch, in numpy)
  python 03_export_numpy.py            # tag=all
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from gasse_common import CKPT, NumpyGCNN, make_gcnn  # noqa: E402

tag = sys.argv[1] if len(sys.argv) > 1 else "all"
ck = torch.load(os.path.join(CKPT, f"gcnn_{tag}.pt"), map_location="cpu", weights_only=False)
net = make_gcnn(ck["fc"], ck["fr"])
net.load_state_dict(ck["state"])
out = os.path.join(CKPT, f"gcnn_{tag}.npz")
NumpyGCNN.save_npz(out, net, ck["norm"])
print(f"=== saved: {out} (epoch {ck['epoch']}, valid acc@1 {ck['acc1']:.3f}) ===")
