# -*- coding: utf-8 -*-
"""
00_train_all.py - trains the seven Wang (2023) GAT-RL models (stage A reproduction, stage B benchmark models)
The implementation lives in common/train_all.py (it is also imported by other steps);
this numbered file only runs it. All command-line options are those of common/train_all.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from train_all import main  # noqa: E402

if __name__ == "__main__":
    main()
